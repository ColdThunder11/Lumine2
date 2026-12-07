"""Opt-in, model-free SM120 integration through the unmodified engine.

PowerShell (server venv)::

    $env:RUN_NVFP4_RUNTIME_TESTS='1'
    server/.venv/Scripts/python.exe -m unittest discover -s server/tests -p test_nvfp4_runtime.py -v

Each fused-decode setting runs in a fresh process: engine imports, environment,
CUDA graphs and allocations never leak into CPU test discovery. No model download,
GPU mocks, or engine/kernel patches. Peak allocator reservation is capped at
400 MiB; the fixture uses hidden=256, intermediate=512 and just two trunk layers.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SERVER = Path(__file__).resolve().parents[1]
BUDGET = 400 * 2**20


def _make_checkpoint(root):
    # All quantization and checkpoint construction happen on CPU.
    import torch
    from safetensors.torch import save_file
    from sash.kernels.nvfp4 import quantize_nvfp4
    from sash.quant_checkpoint import NVFP4_CONFIG, NVFP4_FORMAT

    generator = torch.Generator(device="cpu").manual_seed(5070120)
    weights = {}

    def norm(key, n=256, value=0.):
        weights[key] = torch.full((n,), value, dtype=torch.bfloat16)

    def random(shape, std=.02):
        return torch.randn(shape, generator=generator) * std

    def fp8(prefix, n, k, *, row=False, std=.02):
        value = random((n, k), std)
        scale = (value.abs().amax(dim=1) if row else value.abs().amax().reshape(1)) / 448
        data = (value / (scale[:, None] if row else scale)).clamp(-448, 448)
        weights[prefix + ".qweight"] = data.to(torch.float8_e4m3fn).view(torch.uint8)
        weights[prefix + ".scale"] = scale.float()

    def attention(prefix):
        # Qwen's Q projection includes a per-head gate: Q has 2*QH*D rows.
        for proj, n, k, std in (("q_proj", 512, 256, .02),
                                ("k_proj", 128, 256, .025),
                                ("v_proj", 128, 256, .03),
                                ("o_proj", 256, 256, .015)):
            fp8(prefix + proj, n, k, std=std)
        norm(prefix + "q_norm.weight", 128)
        norm(prefix + "k_norm.weight", 128)

    fp8("model.language_model.embed_tokens", 1024, 256, row=True)
    fp8("lm_head", 1024, 256)
    norm("model.language_model.norm.weight")
    for i in range(2):
        prefix = f"model.language_model.layers.{i}."
        norm(prefix + "input_layernorm.weight")
        norm(prefix + "post_attention_layernorm.weight")
        for proj, n, k, std in (("gate_proj", 512, 256, .02),
                                ("up_proj", 512, 256, .03),
                                ("down_proj", 256, 512, .01)):
            q = quantize_nvfp4(random((n, k), std))
            base = prefix + "mlp." + proj
            weights[base + ".qweight"] = q.packed
            weights[base + ".weight_scale"] = q.block_scale
            weights[base + ".weight_scale_2"] = q.global_scale
        if i == 1:
            attention(prefix + "self_attn.")
        else:
            dp = prefix + "linear_attn."
            # Eight value heads keep the fused FP8 projection N=2320
            # divisible by 16, as in the real model (two heads yield N=772).
            weights[dp + "conv1d.weight"] = random((1280, 1, 4), .1).bfloat16()
            norm(dp + "A_log", 8, -1.)
            norm(dp + "dt_bias", 8)
            norm(dp + "norm.weight", 128, 1.)
            for proj, n, k, std in (("in_proj_qkv", 1280, 256, .02),
                                    ("in_proj_z", 1024, 256, .025),
                                    ("in_proj_b", 8, 256, .03),
                                    ("in_proj_a", 8, 256, .035),
                                    ("out_proj", 256, 1024, .015)):
                fp8(dp + proj, n, k, std=std)

    # load_weights requires the complete FP8 MTP head even without setup_graph.
    for key in ("pre_fc_norm_hidden.weight", "pre_fc_norm_embedding.weight",
                "layers.0.input_layernorm.weight", "layers.0.post_attention_layernorm.weight",
                "norm.weight"):
        norm("mtp." + key)
    fp8("mtp.fc", 256, 512)
    attention("mtp.layers.0.self_attn.")
    for proj, n, k in (("gate_proj", 512, 256), ("up_proj", 512, 256),
                       ("down_proj", 256, 512)):
        fp8("mtp.layers.0.mlp." + proj, n, k)

    cfg = {"text_config": {
        "hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 2,
        "vocab_size": 1024, "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128,
        "linear_num_key_heads": 1, "linear_num_value_heads": 8,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4, "max_position_embeddings": 512,
        "rope_parameters": {"rope_theta": 10000000., "partial_rotary_factor": .25},
    }}
    # Same marker/schema as the notebook export, with the synthetic layer count.
    meta = {
        "format": NVFP4_FORMAT,
        "runtime_status": "research_export_requires_new_sash_loader_and_sm120_kernel",
        "base_model": "synthetic-runtime-test",
        "activation_format": "bfloat16_weight_only_evaluation_not_w4a4",
        "mlp_quant": {
            "data": "fp4_e2m1_packed_low_nibble_first", "group_size": 16,
            "block_scale": "fp8_e4m3fn_as_uint8_linear_N_by_K_over_16_not_cutlass_swizzled",
            "global_scale": "float32", "method": "gptq_cholesky_dynamic_nvfp4_groups",
            "layers": 2, "projections": ["gate_proj", "up_proj", "down_proj"],
        },
        "sensitive_linear_quant": {"data": "fp8_e4m3fn_as_uint8", "scale": "float32_per_tensor"},
        "embedding_quant": {"data": "fp8_e4m3fn_as_uint8", "scale": "float32_per_row"},
        "calib_sequences": 0, "mean_mlp_sqnr_db": 0.,
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / NVFP4_CONFIG).write_text(json.dumps(meta), encoding="utf-8")
    save_file(weights, str(root / "model.safetensors"))
    return weights


def _run_child(fused):
    sys.path.insert(0, str(SERVER))
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise unittest.SkipTest("actual SM120 CUDA device required")
    free, total = torch.cuda.mem_get_info()
    if free < BUDGET + 256 * 2**20:
        raise unittest.SkipTest(f"need 656 MiB free before runtime test; have {free / 2**20:.1f} MiB")
    torch.cuda.set_per_process_memory_fraction(BUDGET / total)
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(5070120)
    stage = "CPU fixture"
    try:
        with tempfile.TemporaryDirectory(prefix="lumine2-nvfp4-runtime-") as directory:
            root = Path(directory)
            saved = _make_checkpoint(root)
            os.environ["MODEL_PATH"] = str(root)
            stage = "engine import"
            from sash import engine
            from sash.kernels.pinned_fp8 import PinnedFP8Embedding

            assert engine.HIDDEN == 256 and engine.INTER == 512
            assert engine.ATTN_LAYERS == {1} and engine.VOCAB == 1024
            assert engine.is_fused_fp8_decode_enabled(torch.device("cuda")) == bool(fused)
            stage = "load_weights"
            w = engine.load_weights(root)
            assert w.use_nvfp4 and not w.use_ampere_quant
            assert isinstance(w.embed_fp8, PinnedFP8Embedding), "pinned embedding silently fell back to CUDA"
            assert w.vit is None
            from sash.kernels.sm120_nvfp4 import unswizzle_scales
            for i, lw in enumerate(w.layers):
                prefix = f"model.language_model.layers.{i}.mlp."
                assert not hasattr(lw, "gateup_fp8")
                for proj in ("gate", "up", "down"):
                    packed = getattr(lw, proj + "_nvfp4")
                    base = prefix + proj + "_proj"
                    for actual, key in ((packed.packed, ".qweight"),
                                        (packed.global_scale, ".weight_scale_2")):
                        torch.testing.assert_close(actual.cpu(), saved[base + key], rtol=0, atol=0)
                    # Native mode releases canonical block_scale once backend_scale is built.
                    assert packed.block_scale is None
                    n_rows, k_cols = packed.shape
                    recovered = unswizzle_scales(packed.backend_scale, n_rows, k_cols // 16)
                    torch.testing.assert_close(recovered.cpu(), saved[base + ".weight_scale"], rtol=0, atol=0)
                    assert packed.backend_packed.data_ptr() == packed.packed.data_ptr()
                assert not torch.equal(lw.gate_nvfp4.global_scale, lw.up_nvfp4.global_scale)
            for actual, prefix, projections, rows in (
                (w.layers[0].in_s, "model.language_model.layers.0.linear_attn.",
                 ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"), (1280, 1024, 8, 8)),
                (w.layers[1].qkv_s, "model.language_model.layers.1.self_attn.",
                 ("q_proj", "k_proj", "v_proj"), (512, 128, 128)),
            ):
                expected = torch.cat([saved[prefix + p + ".scale"].expand(n)
                                      for p, n in zip(projections, rows)]).reshape(1, -1)
                torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
            torch.testing.assert_close(w.lm_fp8.view(torch.uint8).cpu(), saved["lm_head.qweight"], rtol=0, atol=0)
            torch.testing.assert_close(w.lm_s.cpu(), saved["lm_head.scale"].expand(1, 1024), rtol=0, atol=0)
            stage = "GraphExecutor allocation"
            ex = engine.GraphExecutor(w, run_setup_graph=False)
            assert ex.kv_backend.kind == "paged_fp8"
            assert all(t.dtype == torch.float8_e4m3fn for t in ex.kv[1])
            print(f"LOADED fused={fused}: pinned FP8 embedding, saved row scales, packed MLP, FP8 KV; "
                  f"allocated={torch.cuda.memory_allocated() / 2**20:.2f} MiB", flush=True)

            def finite(x):
                assert torch.isfinite(x).all().item(), f"nonfinite output at {stage}"

            def compare(actual, expected, limit=.08):
                finite(actual)
                finite(expected)
                error = ((actual.float() - expected.float()).square().mean().sqrt()
                         / expected.float().square().mean().sqrt().clamp_min(1e-6)).item()
                assert error < limit, f"{stage}: normalized RMS error {error:.6f} >= {limit}"
                return error

            with torch.inference_mode():
                stage = "MLP layout/native-reference"
                probe = torch.randn(1, 4, 256, device="cuda", dtype=torch.bfloat16)
                # Independent CPU FP32 oracle checks that real FP8 GEMMs apply
                # every saved output-row scale, including unequal Q/K/V and
                # GDN segment scales; native/reference MLP comparisons alone
                # would share and conceal an FP8 scale bug.
                stage = "saved FP8 scales in actual CUDA kernels"
                embedded = engine._embed(w, torch.tensor([[3, 7, 11, 23]], device="cuda"))
                rows = torch.tensor([3, 7, 11, 23])
                expected_embedding = (saved["model.language_model.embed_tokens.qweight"]
                                      [rows].view(torch.float8_e4m3fn).float()
                                      * saved["model.language_model.embed_tokens.scale"][rows, None])
                torch.testing.assert_close(embedded.cpu().reshape(4, 256), expected_embedding.bfloat16(), rtol=0, atol=0)
                for weight, scale in ((w.layers[0].in_fp8, w.layers[0].in_s),
                                      (w.layers[1].qkv_fp8, w.layers[1].qkv_s)):
                    if fused:
                        activation, activation_scale = engine.gemma_rms_norm_fp8_row(probe, w.layers[0].norm1)
                        actual = engine.fp8a_decode_gemm(activation, activation_scale, weight, scale)
                        oracle_input = activation.cpu().float() * activation_scale.cpu().reshape(-1, 1)
                    else:
                        actual = engine.fp8w_bf16a_gemm(probe, weight, scale).reshape(4, -1)
                        oracle_input = probe.cpu().reshape(4, 256).float()
                    expected = oracle_input @ (weight.cpu().float() * scale.cpu().reshape(-1, 1)).t()
                    compare(actual.cpu(), expected.bfloat16(), .01)
                print(f"PASS fused={fused}: pinned FP8 row scales and actual FP8 GEMM CPU oracle", flush=True)
                stage = "MLP layout/native-reference"
                for lw in w.layers:
                    native = engine._nvfp4_mlp(probe, lw, "native")
                    reference = engine._nvfp4_mlp(probe, lw, "reference")
                    assert native.abs().max().item() > 1e-4
                    compare(native, reference, .2)  # W4A4 versus W4A16 activation quantization.
                print(f"PASS fused={fused}: real native/reference NVFP4 MLP", flush=True)

                ids = torch.tensor([[3, 7, 11, 23, 31, 47, 59, 71]], device="cuda")
                prefill = {}
                for mode in ("reference", "native"):
                    stage = f"{mode} GraphExecutor.prefill"
                    ex.reset()
                    req = engine.Req()
                    w.nvfp4_mode = mode
                    logits, draft = ex.prefill(req, ids)
                    torch.cuda.synchronize()
                    assert draft is None and logits.shape == (1, 1, 1024)
                    finite(logits)
                    assert req.pos == req.rope_pos == ids.shape[1]
                    assert ex.kv_seq.item() == ids.shape[1]
                    assert ex.mtp_seq.item() == ids.shape[1] - 1
                    assert ex.dn[0][1].abs().max().item() > 0
                    prefill[mode] = logits.clone()
                error = compare(prefill["native"], prefill["reference"], .2)
                print(f"PASS fused={fused}: actual prefill + MTP cache, native/reference NRMS={error:.6f}", flush=True)

                # Snapshot every mutated buffer, including FP8 KV bytes. Restore in
                # place so graphs keep the same pointers and see identical history.
                state_tensors = [ex.kv_seq, ex.dn[0][0], ex.dn[0][1], *ex.kv[1],
                                 ex.dn[0][6], ex.dn[0][7], ex.dn[0][8]]
                state = [t.clone() for t in state_tensors]

                def restore():
                    for dst, src in zip(state_tensors, state):
                        dst.copy_(src)

                rc, rs = ex._rope_at(req.rope_pos, 4)
                cos, sin = rc.clone(), rs.clone()
                static = engine._embed(w, torch.tensor([[83, 97, 101, 113]], device="cuda"))
                initial = static.clone()
                decode = {}
                for mode in ("reference", "native"):
                    stage = f"{mode} decode_trunk_forward"
                    restore()
                    w.nvfp4_mode = mode
                    decode[mode] = engine.decode_trunk_forward(initial.clone(), w, ex, cos, sin).clone()
                    torch.cuda.synchronize()
                    assert decode[mode].shape == (1, 4, 256)
                    finite(decode[mode])
                error = compare(decode["native"], decode["reference"], .2)
                print(f"PASS fused={fused}: T4 GDN/attention decode NRMS={error:.6f}", flush=True)

                for mode in ("native", "reference"):
                    stage = f"{mode} decode graph warmup"
                    w.nvfp4_mode = mode
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            restore()
                            static.copy_(initial)
                            engine.decode_trunk_forward(static, w, ex, cos, sin)
                    torch.cuda.current_stream().wait_stream(stream)
                    torch.cuda.synchronize()
                    stage = f"{mode} decode graph capture"
                    graph = torch.cuda.CUDAGraph()
                    ex.capturing = True
                    try:
                        with torch.cuda.graph(graph, stream=stream):
                            captured = engine.decode_trunk_forward(static, w, ex, cos, sin)
                    finally:
                        ex.capturing = False
                    first = None
                    for offset, token_ids in ((0, [127, 139, 149, 163]), (4, [173, 181, 193, 211])):
                        stage = f"{mode} decode graph changed-input replay"
                        changed = engine._embed(w, torch.tensor([token_ids], device="cuda"))
                        rc, rs = ex._rope_at(req.rope_pos + offset, 4)
                        cos.copy_(rc)
                        sin.copy_(rs)
                        restore()
                        static.copy_(changed)
                        graph.replay()
                        actual = captured.clone()
                        graph_state = [t.clone() for t in state_tensors]
                        restore()
                        eager = engine.decode_trunk_forward(changed.clone(), w, ex, cos, sin)
                        torch.cuda.synchronize()
                        finite(actual)
                        torch.testing.assert_close(actual, eager, rtol=.008, atol=.003)
                        for result, tensor in zip(graph_state, state_tensors):
                            if tensor.dtype == torch.float8_e4m3fn:
                                torch.testing.assert_close(result.view(torch.uint8), tensor.view(torch.uint8), rtol=0, atol=0)
                            else:
                                torch.testing.assert_close(result, tensor, rtol=.008, atol=.003)
                        if first is not None:
                            assert not torch.equal(first, actual), "graph ignored changed embeddings/RoPE"
                        first = actual.clone()
                    print(f"PASS fused={fused}: {mode} CUDA Graph, changed embeddings/RoPE and cache state", flush=True)
                    del graph, captured, graph_state
    except BaseException:
        print(f"BLOCKER fused={fused} stage={stage}", flush=True)
        raise
    finally:
        allocated = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        print(f"MEMORY fused={fused} peak_allocated={allocated / 2**20:.2f} MiB "
              f"peak_reserved={reserved / 2**20:.2f} MiB budget=400 MiB", flush=True)
        assert allocated <= BUDGET and reserved <= BUDGET, "400 MiB CUDA allocator budget exceeded"


@unittest.skipUnless(os.environ.get("RUN_NVFP4_RUNTIME_TESTS") == "1",
                     "opt in with RUN_NVFP4_RUNTIME_TESTS=1 (actual SM120 GPU, <=400 MiB)")
class NVFP4RuntimeTests(unittest.TestCase):
    def test_mixed_checkpoint_prefill_decode_and_cuda_graph(self):
        env = os.environ.copy()
        # Triton's autotuner uses a 256 MiB cache-flush allocation. Keep its
        # freed slab intact across different GEMM shapes instead of splitting
        # it for tiny model buffers and then requiring a second 256 MiB slab.
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        env["PYTORCH_ALLOC_CONF"] = "max_split_size_mb:128"
        env.update({
            "MAX_LEN": "256", "TRAIN_LEN": "256", "MTP_KV_LEN": "256", "PREFILL_CHUNK": "128",
            "KV_CACHE_DTYPE": "fp8", "PINNED_EMBED_OFFLOAD": "1", "NVFP4_MODE": "native",
            "ACTION_GRAMMAR": "0", "GRAMMAR_SPARSE_HEAD": "0", "DRAFT_VOCAB": "0",
            "REASONING_DRAFT_VOCAB": "0", "PHASE_ADAPTIVE_DRAFT": "0", "MTP_ACTION_GRAMMAR": "0",
            "MTP_LOCAL_PREFILL": "1", "MTP_LOCAL_MAX_CHUNK": "128",
            "TP_SIZE": "1", "TP_RANK": "0", "PYTHONUNBUFFERED": "1",
        })
        for fused in (0, 1):
            env["FUSED_FP8_DECODE"] = str(fused)
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--runtime-child", str(fused)],
                                    cwd=str(SERVER), env=env, capture_output=True, text=True, timeout=300)
            output = result.stdout + result.stderr
            print(output, end="", flush=True)
            if result.returncode == 77:
                self.skipTest(output.strip())
            # Stop on the first error; never continue launching GPU work after a
            # possibly unsafe CUDA failure. A runtime blocker must remain a failure.
            self.assertEqual(result.returncode, 0, output)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--runtime-child":
        try:
            _run_child(int(sys.argv[2]))
        except unittest.SkipTest as exc:
            print(f"SKIP: {exc}", flush=True)
            sys.exit(77)
    else:
        unittest.main()
