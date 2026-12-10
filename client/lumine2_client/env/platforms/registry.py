"""Platform backend registry and resolution helpers."""

from __future__ import annotations

import sys
from typing import Callable

from lumine2_client.env.platforms.base import (
    BackendConfig,
    PlatformBackend,
    PlatformCapabilities,
)

AUTO_PLATFORM = "auto"

_REGISTRY: dict[str, type[PlatformBackend]] = {}
_BUILTINS_LOADED = False


def _ensure_builtins_loaded() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    from lumine2_client.env.platforms.windows import WindowsPlatformBackend
    from lumine2_client.env.platforms.macos import MacOSPlatformBackend
    from lumine2_client.env.platforms.android import AndroidAdbPlatformBackend
    from lumine2_client.env.platforms.browser import BrowserCdpPlatformBackend

    for cls in (
        WindowsPlatformBackend,
        MacOSPlatformBackend,
        AndroidAdbPlatformBackend,
        BrowserCdpPlatformBackend,
    ):
        name = cls.capabilities().name
        _REGISTRY.setdefault(name, cls)


def register_platform(
    backend_cls: type[PlatformBackend],
    *,
    name: str | None = None,
    overwrite: bool = True,
) -> type[PlatformBackend]:
    """Register a ``PlatformBackend`` subclass so CLI, config, and Web UI can select it."""
    _ensure_builtins_loaded()
    key = (name or backend_cls.capabilities().name).strip().lower()
    if not key or key == AUTO_PLATFORM:
        raise ValueError(f"Invalid platform backend name: {key!r}")
    if not overwrite and key in _REGISTRY:
        raise ValueError(f"Platform backend already registered: {key!r}")
    _REGISTRY[key] = backend_cls
    return backend_cls


def unregister_platform(name: str) -> None:
    """Remove a registered platform backend (primarily useful in unit tests)."""
    _ensure_builtins_loaded()
    _REGISTRY.pop(name.strip().lower(), None)


def default_platform_name(*, sys_platform: str | None = None) -> str:
    """Resolve the default platform backend for the current host OS."""
    plat = (sys_platform or sys.platform).lower()
    if plat == "win32":
        return "windows"
    if plat == "darwin":
        return "macos"
    # On Linux/other hosts, fall back to android (ADB remote) if available or windows as metadata fallback.
    _ensure_builtins_loaded()
    if "android" in _REGISTRY:
        return "android"
    return next(iter(_REGISTRY))


def resolve_platform_name(platform: str | None = None, *, sys_platform: str | None = None) -> str:
    """Normalize a requested platform name (supporting ``None`` or ``'auto'``)."""
    _ensure_builtins_loaded()
    if platform is None:
        return default_platform_name(sys_platform=sys_platform)
    cleaned = str(platform).strip().lower()
    if not cleaned or cleaned == AUTO_PLATFORM:
        return default_platform_name(sys_platform=sys_platform)
    if cleaned not in _REGISTRY:
        choices = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"Unsupported platform {platform!r}; must be '{AUTO_PLATFORM}' or one of: {choices}")
    return cleaned


def get_platform_class(platform: str | None = None, *, sys_platform: str | None = None) -> type[PlatformBackend]:
    """Return the ``PlatformBackend`` subclass for ``platform``."""
    resolved = resolve_platform_name(platform, sys_platform=sys_platform)
    return _REGISTRY[resolved]


def list_platforms() -> tuple[str, ...]:
    """Return registered platform backend names."""
    _ensure_builtins_loaded()
    return tuple(_REGISTRY.keys())


def list_platform_choices() -> tuple[str, ...]:
    """Return valid CLI/config values for ``platform`` (including ``'auto'``)."""
    return (AUTO_PLATFORM, *list_platforms())


def list_platform_capabilities() -> dict[str, PlatformCapabilities]:
    """Return ``{platform_name: PlatformCapabilities}`` for all registered backends."""
    _ensure_builtins_loaded()
    return {name: cls.capabilities() for name, cls in _REGISTRY.items()}


def all_input_methods() -> tuple[str, ...]:
    """Return the deduplicated union of input methods across all registered platforms."""
    _ensure_builtins_loaded()
    seen: list[str] = []
    for cls in _REGISTRY.values():
        for method in cls.capabilities().input_methods:
            if method not in seen:
                seen.append(method)
    return tuple(seen)


def all_capture_methods() -> tuple[str, ...]:
    """Return the deduplicated union of capture methods across all registered platforms."""
    _ensure_builtins_loaded()
    seen: list[str] = []
    for cls in _REGISTRY.values():
        for method in cls.capabilities().capture_methods:
            if method not in seen:
                seen.append(method)
    return tuple(seen)


def create_platform_backend(
    *,
    platform: str | None = None,
    input_method: str | None = None,
    capture_method: str | None = None,
    process_name: str | None = None,
    monitor_index: int = 1,
    crop_to_window: bool = True,
    mouse_scale: float | None = None,
    options: dict | None = None,
    game_name: str | None = None,
    sys_platform: str | None = None,
) -> PlatformBackend:
    """Resolve, validate, and instantiate a ``PlatformBackend``."""
    backend_cls = get_platform_class(platform, sys_platform=sys_platform)
    caps = backend_cls.capabilities()
    resolved_input = input_method or caps.default_input_method
    resolved_capture = capture_method or backend_cls.default_capture_method_for(resolved_input)
    cfg = BackendConfig(
        platform=caps.name,
        input_method=resolved_input,
        capture_method=resolved_capture,
        process_name=process_name,
        monitor_index=monitor_index,
        crop_to_window=crop_to_window,
        mouse_scale=mouse_scale,
        options=dict(options) if options else {},
    )
    backend_cls.validate_config(cfg, game_name=game_name)
    return backend_cls(cfg)
