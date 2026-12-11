"""NVFP4 group-16 weights and linear operations.

The checkpoint representation is low-nibble-first E2M1, E4M3FN scale *bytes*,
then a separate FP32 scalar: ``w = e2m1 * block_scale * global_scale``.
``native`` is W4A4 on SM120; ``reference`` (alias ``w4a16``) leaves activations
unquantized and decodes bounded weight tiles, never a resident BF16 matrix.

Prepare weights and warm each input shape on the capture stream before CUDA
Graph capture. Temporary activations/output use PyTorch's graph memory pool;
there is no shared mutable activation workspace between calls or streams.
Prepared weights are immutable: re-prepare after modifying checkpoint tensors.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch

GROUP_SIZE = 16
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_SCALE_MIN = 2.0 ** -9  # Smallest positive E4M3FN subnormal.


@dataclass
class NVFP4Weight:
    packed: torch.Tensor
    block_scale: torch.Tensor | None
    global_scale: torch.Tensor
    # Backend caches contain compressed data only, never dequantized weights.
    backend_packed: torch.Tensor | None = field(default=None, repr=False)
    backend_scale: torch.Tensor | None = field(default=None, repr=False)
    hadamard_block: int = 0

    @property
    def shape(self) -> tuple[int, int]:
        return self.packed.shape[0], self.packed.shape[1] * 2

    def storage_nbytes(self) -> dict[str, int]:
        """Logical resident bytes, including any retained backend scale layout.

        Aligned weights reuse packed storage. When ``release_block_scale=True``
        in native mode, canonical ``block_scale`` is released once the swizzled
        ``backend_scale`` is materialized (saving ~288 MiB on 9B checkpoints).
        """
        sizes = {
            "packed": self.packed.numel(),
            "block_scale": 0 if self.block_scale is None else self.block_scale.numel(),
            "global_scale": self.global_scale.numel() * self.global_scale.element_size(),
            "backend_packed_extra": 0,
            "backend_scale": 0,
        }
        if self.backend_packed is not None and self.backend_packed.data_ptr() != self.packed.data_ptr():
            sizes["backend_packed_extra"] = self.backend_packed.numel()
        if self.backend_scale is not None:
            sizes["backend_scale"] = self.backend_scale.numel() * self.backend_scale.element_size()
        sizes["total"] = sum(sizes.values())
        return sizes


def _validate_weight(weight: NVFP4Weight) -> None:
    p, s, g = weight.packed, weight.block_scale, weight.global_scale
    if p.dtype != torch.uint8 or p.ndim != 2 or min(p.shape) <= 0 or p.shape[1] % 8:
        raise ValueError("NVFP4 packed must be uint8 [N, K/2], N > 0 and K a positive multiple of 16")
    if g.dtype != torch.float32 or g.shape != (1,):
        raise ValueError("NVFP4 global_scale must be float32 [1]")
    if s is None:
        bs = weight.backend_scale
        if bs is None or bs.dtype != torch.float8_e4m3fn or not bs.is_contiguous():
            raise ValueError("NVFP4 block_scale may be None only when contiguous float8_e4m3fn backend_scale is present")
        if not (p.device == bs.device == g.device):
            raise ValueError("NVFP4 tensors must be on the same device")
        if not (p.is_contiguous() and g.is_contiguous()):
            raise ValueError("NVFP4 checkpoint tensors must be contiguous")
    else:
        if s.dtype != torch.uint8 or s.shape != (p.shape[0], p.shape[1] // 8):
            raise ValueError("NVFP4 block_scale must be uint8 [N, K/16] E4M3FN bytes")
        if not (p.device == s.device == g.device):
            raise ValueError("NVFP4 tensors must be on the same device")
        if not all(t.is_contiguous() for t in (p, s, g)):
            raise ValueError("NVFP4 checkpoint tensors must be contiguous")
    if weight.hadamard_block not in (0, 16):
        raise ValueError(f"Unsupported NVFP4 hadamard_block={weight.hadamard_block!r}; expected 0 or 16")
    # Value validation belongs to the checkpoint loader; never synchronize the
    # GPU to inspect scales here (this also keeps the execution API capturable).


def _canonical_block_scale(weight: NVFP4Weight) -> torch.Tensor:
    """Return canonical uint8 [N, K/16] scales, unswizzling backend_scale on demand."""
    if weight.block_scale is not None:
        return weight.block_scale
    from . import sm120_nvfp4
    n, k = weight.shape
    return sm120_nvfp4.unswizzle_scales(weight.backend_scale, n, k // GROUP_SIZE)


_H16_CACHE: dict[torch.device, torch.Tensor] = {}


def _sylvester_h16(device: torch.device) -> torch.Tensor:
    mat = _H16_CACHE.get(device)
    if mat is None:
        h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
        for _ in range(4):
            h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
        mat = (h * 0.25).contiguous()
        _H16_CACHE[device] = mat
    return mat


def fwht16(x: torch.Tensor) -> torch.Tensor:
    """Apply block-16 normalized Sylvester Walsh-Hadamard transform along the last axis."""
    if x.shape[-1] % 16:
        raise ValueError("fwht16 requires the last dimension to be divisible by 16")
    if x.is_cuda and x.dtype == torch.bfloat16:
        from . import sm120_nvfp4
        if sm120_nvfp4.triton is not None:
            return sm120_nvfp4.fwht16_bf16(x)
    h16 = _sylvester_h16(x.device)
    y = x.float().reshape(*x.shape[:-1], -1, 16) @ h16
    return y.reshape_as(x).to(x.dtype)


def prepare_nvfp4_weight(
    packed: torch.Tensor, block_scale: torch.Tensor, global_scale: torch.Tensor, *,
    native: bool = True, release_block_scale: bool = False, hadamard_block: int = 0,
) -> NVFP4Weight:
    """Wrap checkpoint tensors and preconvert SM120 scales without dequantizing.

    Tensors remain owned by the caller; no copies are made unless padding or a
    backend scale layout is needed. When ``release_block_scale=True`` in native
    mode, the canonical ``block_scale`` reference is dropped once the lossless
    swizzled ``backend_scale`` is built, avoiding a duplicate scale copy in VRAM.
    """
    weight = NVFP4Weight(packed, block_scale, global_scale, hadamard_block=int(hadamard_block or 0))
    _validate_weight(weight)
    if native and packed.is_cuda and torch.cuda.get_device_capability(packed.device) == (12, 0):
        from . import sm120_nvfp4
        sm120_nvfp4.prepare(weight)
        if release_block_scale and weight.backend_scale is not None:
            weight.block_scale = None
    return weight


def unpack_e2m1(packed: torch.Tensor) -> torch.Tensor:
    """Decode all 16 E2M1 codes to FP32, including signed zero."""
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    table = torch.tensor(_E2M1, dtype=torch.float32, device=packed.device)
    magnitude = table[(codes & 7).long()]
    return torch.where((codes & 8) != 0, -magnitude, magnitude)


def pack_e2m1(values: torch.Tensor) -> torch.Tensor:
    """Round to nearest, ties to even E2M1; saturate at +/-6, low nibble first.

    Input must be finite with an even last dimension (checkpoint validation is
    intentionally separate from these arithmetic helpers).
    """
    if values.shape[-1] % 2:
        raise ValueError("E2M1 packing requires an even last dimension")
    a = values.float().abs()
    # Even code wins at every midpoint; uniform rounding is incorrect for E2M1.
    code = ((a > .25).to(torch.uint8) + (a >= .75).to(torch.uint8)
            + (a > 1.25).to(torch.uint8) + (a >= 1.75).to(torch.uint8)
            + (a > 2.5).to(torch.uint8) + (a >= 3.5).to(torch.uint8)
            + (a > 5.0).to(torch.uint8))
    code = code | (torch.signbit(values).to(torch.uint8) << 3)
    return (code[..., ::2] | (code[..., 1::2] << 4)).contiguous()


def quantize_nvfp4(x: torch.Tensor) -> NVFP4Weight:
    """Quantize a finite [M,K] tensor using global amax/(448*6), group16.

    The global scale is floored at FP32's smallest normal; block scales are
    rounded to E4M3FN and floored at its smallest positive subnormal. Zero and
    tiny groups therefore never divide by a zero scale. Global is a dequant
    multiplier, not its reciprocal. This function also serves as a CPU oracle.
    """
    if x.ndim != 2 or min(x.shape) <= 0 or x.shape[1] % GROUP_SIZE:
        raise ValueError("NVFP4 quantization requires positive [M,K] with K % 16 == 0")
    xf = x.float()
    global_scale = (xf.abs().amax().reshape(1) * (1.0 / (448.0 * 6.0))).clamp_min(torch.finfo(torch.float32).tiny)
    groups = (xf / global_scale).reshape(x.shape[0], -1, GROUP_SIZE)
    scale = (groups.abs().amax(-1) / 6.0).clamp(_SCALE_MIN, 448.0).to(torch.float8_e4m3fn)
    packed = pack_e2m1((groups / scale.float().unsqueeze(-1)).reshape_as(xf))
    return NVFP4Weight(packed, scale.view(torch.uint8), global_scale)


def dequantize_nvfp4(weight: NVFP4Weight) -> torch.Tensor:
    """FP32 mathematical reference; allocates a full matrix, for small tests only."""
    _validate_weight(weight)
    n, k = weight.shape
    q = unpack_e2m1(weight.packed).reshape(n, k // GROUP_SIZE, GROUP_SIZE)
    block_scale = _canonical_block_scale(weight)
    return (q * block_scale.view(torch.float8_e4m3fn).float().unsqueeze(-1)
            * weight.global_scale).reshape(n, k)


def _check_input(x: torch.Tensor, weight: NVFP4Weight) -> tuple[int, int]:
    _validate_weight(weight)
    if x.dtype != torch.bfloat16 or x.ndim < 1 or x.shape[-1] != weight.shape[1]:
        raise ValueError("NVFP4 linear expects BF16 (..., K) matching the weight")
    if x.device != weight.packed.device:
        raise ValueError("NVFP4 input and weight must be on the same device")
    return math.prod(x.shape[:-1]), x.shape[-1]


def _reference_linear(x: torch.Tensor, weight: NVFP4Weight, *, apply_hadamard: bool = True) -> torch.Tensor:
    """W4A16 BF16 weight tiles, FP32 accumulation and final BF16 rounding."""
    m, k = _check_input(x, weight)
    n = weight.shape[0]
    x2 = x.reshape(m, k)
    if apply_hadamard and weight.hadamard_block == 16 and m:
        x2 = fwht16(x2)
    if x.is_cuda:
        from . import sm120_nvfp4
        return sm120_nvfp4.reference_linear(x2, weight).reshape(*x.shape[:-1], n)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    block_scale = _canonical_block_scale(weight)
    # Bound weight expansion to 128 KiB FP32, independent of projection size.
    for ni in range(0, n, 128):
        end = min(ni + 128, n)
        acc = torch.zeros((m, end - ni), dtype=torch.float32, device=x.device)
        for ki in range(0, k, 256):
            kend = min(ki + 256, k)
            q = unpack_e2m1(weight.packed[ni:end, ki // 2:kend // 2])
            scales = block_scale[ni:end, ki // 16:kend // 16].contiguous().view(torch.float8_e4m3fn).float()
            w = ((q.reshape(end - ni, -1, 16) * scales.unsqueeze(-1)) * weight.global_scale).reshape(end - ni, kend - ki).to(torch.bfloat16)
            acc = acc + x2[:, ki:kend].float() @ w.float().t()
        out[:, ni:end] = acc.to(torch.bfloat16)
    return out.reshape(*x.shape[:-1], n)


def _nvfp4_linear_impl(x_bf16: torch.Tensor, weight: NVFP4Weight, *, mode: str, apply_hadamard: bool) -> torch.Tensor:
    m, k = _check_input(x_bf16, weight)
    if mode == "w4a16":
        if x_bf16.is_cuda:
            from . import portable_nvfp4
            return portable_nvfp4.portable_nvfp4_linear(x_bf16, weight, apply_hadamard=apply_hadamard)
        return _reference_linear(x_bf16, weight, apply_hadamard=apply_hadamard)
    if mode == "reference":
        return _reference_linear(x_bf16, weight, apply_hadamard=apply_hadamard)
    if mode not in ("native", "decode_w4a16"):
        raise ValueError(f"Unknown NVFP4 mode {mode!r}; expected native, decode_w4a16, reference or w4a16")
    if m == 0:
        return torch.empty((*x_bf16.shape[:-1], weight.shape[0]), device=x_bf16.device, dtype=torch.bfloat16)
    if mode == "decode_w4a16" and not x_bf16.is_cuda:
        return _reference_linear(x_bf16, weight, apply_hadamard=apply_hadamard)
    from . import sm120_nvfp4
    sm120_nvfp4.require_native(x_bf16.device)
    if mode == "decode_w4a16" and m <= 16:
        x_in = fwht16(x_bf16) if (apply_hadamard and weight.hadamard_block == 16) else x_bf16
        return sm120_nvfp4.decode_w4a16_linear(x_in.reshape(m, k), weight).reshape(*x_bf16.shape[:-1], weight.shape[0])
    if apply_hadamard and weight.hadamard_block == 16:
        x_in, amax = sm120_nvfp4.fwht16_bf16_with_amax(x_bf16.reshape(m, k))
    else:
        x_in, amax = x_bf16.reshape(m, k), None
    activation = sm120_nvfp4.quantize_activation(x_in, amax=amax)
    return sm120_nvfp4.linear_quantized(activation, weight).reshape(*x_bf16.shape[:-1], weight.shape[0])


def nvfp4_linear(x_bf16: torch.Tensor, weight: NVFP4Weight, *, mode: str = "native") -> torch.Tensor:
    """BF16 (...,N) projection. Native never silently falls back to W4A16."""
    return _nvfp4_linear_impl(x_bf16, weight, mode=mode, apply_hadamard=True)


def nvfp4_gate_up_split(
    x: torch.Tensor, gate: NVFP4Weight, up: NVFP4Weight, *, mode: str = "native",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute separate (gate, up) projections without concatenating outputs.

    Native quantizes x once and launches two native GEMMs. Different projection
    globals are not merged or baked into FP8 block scales. When Hadamard-16 is
    enabled, x is rotated once (fusing absmax on the native path) and shared
    across gate and up.
    """
    m, k = _check_input(x, gate)
    _check_input(x, up)
    if gate.shape != up.shape:
        raise ValueError("NVFP4 gate and up must have identical [N,K] shapes")
    if gate.hadamard_block != up.hadamard_block:
        raise ValueError("NVFP4 gate and up must use the same hadamard_block")
    out_shape = (*x.shape[:-1], gate.shape[0])
    if m == 0:
        empty = torch.empty(out_shape, device=x.device, dtype=torch.bfloat16)
        return empty, torch.empty_like(empty)
    use_native = (mode == "native") or (mode == "decode_w4a16" and m > 16 and x.is_cuda)
    if not use_native:
        x_in = fwht16(x) if gate.hadamard_block == 16 else x
        g = _nvfp4_linear_impl(x_in, gate, mode=mode, apply_hadamard=False)
        u = _nvfp4_linear_impl(x_in, up, mode=mode, apply_hadamard=False)
        return g, u
    from . import sm120_nvfp4
    sm120_nvfp4.require_native(x.device)
    if gate.hadamard_block == 16:
        x_in, amax = sm120_nvfp4.fwht16_bf16_with_amax(x.reshape(m, k))
    else:
        x_in, amax = x.reshape(m, k), None
    activation = sm120_nvfp4.quantize_activation(x_in, amax=amax)
    g = sm120_nvfp4.linear_quantized(activation, gate).reshape(out_shape)
    u = sm120_nvfp4.linear_quantized(activation, up).reshape(out_shape)
    return g, u


def nvfp4_gate_up(
    x: torch.Tensor, gate: NVFP4Weight, up: NVFP4Weight, *, mode: str = "native",
) -> torch.Tensor:
    """Concatenate [gate, up] in the last axis, preserving both global scales."""
    g, u = nvfp4_gate_up_split(x, gate, up, mode=mode)
    return torch.cat((g, u), dim=-1)
