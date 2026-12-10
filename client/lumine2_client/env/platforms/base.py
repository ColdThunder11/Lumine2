"""Platform-agnostic contracts for game observation capture, target control, and action execution.

The model server protocol stays unchanged: the server still receives frames and
emits canonical keyboard/mouse action slices ``((dx, dy, wheel), [keys])``.
Platform backends translate those canonical actions into OS- or emulator-native
operations (Windows SendInput/PostMessage, macOS CGEvent, Android ADB touch/key,
etc.) and supply matching screen capture, window/device lifecycle, takeover
guard, and high-resolution timer implementations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import nullcontext
from dataclasses import dataclass, field
import math
import threading
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class PlatformCapabilities:
    """Static capability descriptor advertised by a platform backend class."""

    name: str
    display_name: str
    input_methods: tuple[str, ...]
    capture_methods: tuple[str, ...]
    default_input_method: str
    default_capture_method: str
    requires_process_name_for: frozenset[str] = frozenset()
    supports_window_crop: bool = True
    supports_user_takeover_guard: bool = False
    supports_global_hotkey: bool = False
    supports_privilege_check: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "input_methods": list(self.input_methods),
            "capture_methods": list(self.capture_methods),
            "default_input_method": self.default_input_method,
            "default_capture_method": self.default_capture_method,
            "requires_process_name_for": sorted(self.requires_process_name_for),
            "supports_window_crop": self.supports_window_crop,
            "supports_user_takeover_guard": self.supports_user_takeover_guard,
            "supports_global_hotkey": self.supports_global_hotkey,
            "supports_privilege_check": self.supports_privilege_check,
        }


@dataclass(frozen=True)
class BackendConfig:
    """Resolved runtime configuration passed to a platform backend."""

    platform: str
    input_method: str
    capture_method: str
    process_name: str | None = None
    monitor_index: int = 1
    crop_to_window: bool = True
    mouse_scale: float | None = None
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class TargetInfo:
    """Platform-neutral descriptor of the attached game window or device."""

    target_id: Any = None
    pid: int | None = None
    title: str = ""
    client_rect: tuple[int, int, int, int] | None = None  # (left, top, width, height)
    dpi_scale: float = 1.0


@dataclass(frozen=True)
class CursorState:
    """Snapshot of the OS pointer state used for UI vs. 3D-camera mouse mapping."""

    visible: bool = False
    position: tuple[int, int] | None = None
    clipped_to_point: bool = False


class CaptureHandle(ABC):
    """Handle returned by an active capture stream."""

    @abstractmethod
    def stop(self) -> None:
        """Stop capturing frames and release native resources."""


class PrecisionTimer(ABC):
    """Event.wait-compatible, single-waiter timer owned by the environment."""

    @abstractmethod
    def wait(self, seconds: float, stop_event: threading.Event) -> bool:
        """Sleep up to ``seconds``, returning True if ``stop_event`` was set."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying OS timer resources."""


class EventActionTimer(PrecisionTimer):
    """Cross-platform fallback timer backed by ``threading.Event.wait``."""

    def __init__(self) -> None:
        self._closed = False
        self._lock = threading.Lock()

    def wait(self, seconds: float, stop_event: threading.Event) -> bool:
        if not math.isfinite(seconds):
            raise ValueError("Action wait must be finite")
        with self._lock:
            if self._closed:
                raise RuntimeError("Action timer is closed")
            if stop_event.is_set() or seconds <= 0:
                return stop_event.is_set()
            return bool(stop_event.wait(seconds))

    def close(self) -> None:
        with self._lock:
            self._closed = True


class UserTakeoverGuard(ABC):
    """Contract for detecting physical human input to pause AI control."""

    @abstractmethod
    def is_paused(self) -> bool:
        """Return True while human takeover is active or in its idle grace period."""

    @abstractmethod
    def remaining(self) -> float:
        """Seconds remaining before takeover pause expires."""

    @abstractmethod
    def held_env_keys(self) -> frozenset[str]:
        """Env key/button names currently physically held by the human operator."""

    @abstractmethod
    def clear(self) -> None:
        """Reset takeover pause state."""

    def suppress_synthetic(self, grace_seconds: float = 0.03):
        """Optional context manager suppressing synthetic SetCursorPos hook false positives."""
        return nullcontext()

    def __enter__(self) -> "UserTakeoverGuard":
        return self

    def __exit__(self, *_: object) -> None:
        return None


class NullTakeoverGuard(UserTakeoverGuard):
    """No-op takeover guard for platforms without local physical input hooks."""

    def __init__(self, pause_seconds: float = 0.0) -> None:
        self.pause_seconds = max(0.0, float(pause_seconds))

    def is_paused(self) -> bool:
        return False

    def remaining(self) -> float:
        return 0.0

    def held_env_keys(self) -> frozenset[str]:
        return frozenset()

    def clear(self) -> None:
        return None


class InputActuator(ABC):
    """Platform-specific action delivery interface.

    Keyboard/mouse backends implement the four primitive operations
    (``set_key``, ``set_mouse_button``, ``move_mouse``, ``scroll`` and
    optionally ``move_mouse_absolute``).

    Non-keyboard/mouse backends (such as Android touch-emulation or gamepad
    bridges) may additionally override ``apply_slice`` and ``release_all`` to
    translate the full canonical slice ``(desired_keys, (dx, dy, wheel))`` into
    composite gestures such as virtual joysticks and camera swipes.
    """

    @abstractmethod
    def set_key(self, key: str, pressed: bool) -> bool:
        """Press or release a canonical key name (e.g. ``'w'``, ``'space'``)."""

    @abstractmethod
    def set_mouse_button(self, button: str, pressed: bool) -> bool:
        """Press or release ``'left'``, ``'middle'``, or ``'right'``."""

    @abstractmethod
    def move_mouse(self, dx: int, dy: int) -> bool:
        """Apply a relative pointer/camera delta."""

    def move_mouse_absolute(self, x: int, y: int) -> bool:
        """Move the pointer to absolute screen pixel ``(x, y)`` when supported."""
        raise NotImplementedError(f"{type(self).__name__} does not support absolute pointer movement")

    @abstractmethod
    def scroll(self, clicks: int) -> bool:
        """Apply a vertical scroll wheel delta."""

    def apply_slice(
        self,
        desired_keys: set[str],
        active_keys: set[str],
        mouse: tuple[int, int, int],
        *,
        realtime: bool = False,
        target: TargetInfo | None = None,
    ) -> bool | None:
        """Optional full-slice hook for non-PC backends (e.g. touch/gamepad).

        Return ``None`` to let ``GeneralGameEnv`` execute standard incremental
        keyboard/mouse diffing via ``set_key`` / ``set_mouse_button`` /
        ``move_mouse`` / ``scroll``. Return ``True`` when the actuator handled
        the entire slice directly (and updated ``active_keys`` accordingly).
        """
        return None

    def release_all(self, active_keys: set[str]) -> bool:
        """Optional bulk release hook; return True if handled, False for per-key fallback."""
        return False


FrameCallback = Callable[[np.ndarray], None]
ErrorCallback = Callable[[BaseException], None]
ClosedCallback = Callable[[], None]


class PlatformBackend(ABC):
    """Facade composing all platform-specific operations for ``GeneralGameEnv``."""

    def __init__(self, config: BackendConfig) -> None:
        self.config = config
        self.actuator: Any = self.create_input_actuator()

    @classmethod
    @abstractmethod
    def capabilities(cls) -> PlatformCapabilities:
        """Return static capabilities supported by this platform backend."""

    @classmethod
    def default_capture_method_for(cls, input_method: str) -> str:
        """Return default capture method for a chosen ``input_method``."""
        return cls.capabilities().default_capture_method

    @classmethod
    def validate_config(
        cls,
        config: BackendConfig,
        *,
        game_name: str | None = None,
    ) -> None:
        """Validate ``config`` against this backend's supported methods and constraints."""
        caps = cls.capabilities()
        if config.input_method not in caps.input_methods:
            raise ValueError(
                f"input_method {config.input_method!r} is not supported on platform {caps.name!r}; "
                f"must be one of: {', '.join(caps.input_methods)}"
            )
        if config.capture_method not in caps.capture_methods:
            raise ValueError(
                f"capture_method {config.capture_method!r} is not supported on platform {caps.name!r}; "
                f"must be one of: {', '.join(caps.capture_methods)}"
            )
        if config.input_method in caps.requires_process_name_for and not config.process_name:
            if game_name:
                raise ValueError(
                    f"input_method {config.input_method} requires process_name: "
                    f"set games.{game_name}.process_name in config.json or pass --process-name"
                )
            raise ValueError(
                f"{config.input_method} input requires process_name: "
                "targeted input must identify the game window"
            )

    @classmethod
    def check_privileges(cls, process_name: str | None) -> None:
        """Optional pre-flight permission/privilege check before session start."""
        return None

    def check_target_privileges(self, target: TargetInfo) -> None:
        """Optional privilege check once a concrete target (e.g. PID) is attached."""
        return None

    def enable_dpi_awareness(self) -> None:
        """Optional per-process DPI awareness setup."""
        return None

    def create_timer(self) -> PrecisionTimer:
        """Create a timing primitive for 30 Hz action slice pacing."""
        return EventActionTimer()

    def create_takeover_guard(self, pause_seconds: float) -> UserTakeoverGuard:
        """Create a human takeover detector appropriate for this platform."""
        return NullTakeoverGuard(pause_seconds=pause_seconds)

    @abstractmethod
    def create_input_actuator(self) -> Any:
        """Create the input actuator for ``self.config.input_method``."""

    def should_clamp_cursor_to_client(self) -> bool:
        """Whether UI cursor mapping should clamp movement to the target client rect."""
        return False

    def create_mouse_mapper(self):
        """Optionally create a ``MouseMapper`` calibrated for this backend."""
        return None

    def uses_deferred_target_capture(self) -> bool:
        """Return True when capture starts only after ``attach_target()`` resolves a target."""
        return False

    @abstractmethod
    def attach_target(self) -> TargetInfo:
        """Locate and bind the running game window, app, or emulator device."""

    def on_target_bound(self, target: TargetInfo) -> None:
        """Hook invoked after ``target`` is attached (e.g. bind HWND or screen size)."""
        return None

    def prepare_reset_inputs(self, target: TargetInfo, env: Any) -> None:
        """Platform-specific input initialization during ``env.reset()``."""
        return None

    def should_discard_pre_reset_frame(self) -> bool:
        """Whether buffered frames captured before ``reset()`` focus should be dropped."""
        return bool(self.config.process_name)

    @abstractmethod
    def start_initial_capture(
        self,
        on_frame: FrameCallback,
        on_error: ErrorCallback,
        on_closed: ClosedCallback,
    ) -> CaptureHandle | None:
        """Start capture during ``GeneralGameEnv.__init__`` (if not deferred)."""

    def start_target_capture(
        self,
        target: TargetInfo,
        on_frame: FrameCallback,
        on_error: ErrorCallback,
        on_closed: ClosedCallback,
    ) -> CaptureHandle | None:
        """Start capture after ``attach_target()`` when capture is target-bound."""
        return None

    def crop_frame(self, frame: np.ndarray, target: TargetInfo | None) -> np.ndarray:
        """Optionally crop a captured frame to the game viewport/client area."""
        return frame

    def postprocess_observation_frame(
        self, frame: np.ndarray, target: TargetInfo | None
    ) -> np.ndarray:
        """Optional final transform applied to observation frames returned by ``observe()``."""
        return frame

    def get_client_rect(self, target: TargetInfo | None) -> tuple[int, int, int, int] | None:
        """Return ``(left, top, width, height)`` of the target client viewport if known."""
        return target.client_rect if target is not None else None

    def get_dpi_scale(self, target: TargetInfo | None) -> float:
        """Return display DPI scale factor for the target."""
        return target.dpi_scale if target is not None else 1.0

    def is_target_alive(self, target: TargetInfo | None) -> bool:
        """Return True if the attached target still exists."""
        return True

    def requires_foreground_focus(self) -> bool:
        """Return True if sending input requires the target to be in the foreground."""
        return False

    def refocus_target(self, target: TargetInfo | None, env: Any) -> bool:
        """Ensure target can receive input; return True if focus/visibility changed."""
        return False

    def assert_target_focus(self, target: TargetInfo | None, env: Any) -> bool:
        """Verify target focus during observation/execution; return True if restored."""
        return False

    def continuity_focus_token(self, target: TargetInfo | None) -> Any:
        """Return a stable focus token for ``ActionContinuity`` (or None if unfocused)."""
        return target.target_id if target is not None else "default"

    def is_ui_cursor_active(self, target: TargetInfo | None, mapper: Any) -> bool:
        """Return True when the target is currently in free-cursor UI mode."""
        return False

    def ui_cursor_sync_settings(self) -> tuple[float, float, bool]:
        """Return ``(move_timeout_s, click_timeout_s, wait_for_change_on_click)``.

        Local desktop backends wait briefly for a post-action frame; remote/cloud
        backends may extend click/scroll wait with pixel-change early exit.
        """
        return (0.06, 0.10, False)

    def ui_cursor_sync_min_waits(self) -> tuple[float, float]:
        """Return ``(move_min_wait_s, click_min_wait_s)`` floor before accepting a post-action frame.

        Remote/cloud backends set a non-zero floor matching typical stream RTT so animated
        backgrounds or buffered frames rendered before the input arrived cannot short-circuit
        closed-loop UI sync.
        """
        return (0.0, 0.0)

    def ui_click_hover_slices(self) -> int:
        """Stationary hover slices to insert between cursor movement and UI click."""
        return 0

    def ui_click_pre_delay_seconds(self) -> float:
        """Optional settle delay (seconds) inserted after cursor move right before a UI click."""
        return 0.0

    def ensure_cursor_in_client(
        self,
        target: TargetInfo | None,
        mapper: Any,
        actuator: Any,
        *,
        env: Any = None,
    ) -> bool:
        """If a visible UI cursor sits outside the game client area, move it inside and return True."""
        return False

    def initialize_cursor_position(
        self,
        target: TargetInfo | None,
        mapper: Any,
        actuator: Any,
        *,
        env: Any = None,
    ) -> bool:
        """Center a free UI cursor inside the game client area on focus/resume (no-op in 3D mode)."""
        return False

    def on_pause(self, target: TargetInfo | None, env: Any) -> None:
        """Hook called when manual pause or human takeover pause begins."""
        return None

    def on_resume(self, target: TargetInfo | None, env: Any) -> None:
        """Hook called after manual pause or human takeover pause ends."""
        return None

    def recover_from_error(
        self,
        exc: BaseException,
        target: TargetInfo | None,
        env: Any,
    ) -> bool:
        """Attempt backend recovery after a transient runtime error; return True to continue."""
        return False

    def move_mouse_mapped(
        self,
        dx: int,
        dy: int,
        target: TargetInfo | None,
        mapper: Any,
        actuator: Any,
    ) -> None:
        """Execute a relative mouse delta, applying backend-appropriate mapping."""
        result = actuator.move_mouse(dx, dy)
        if result is False or result is None:
            raise RuntimeError("Input mouse movement failed")

    def describe_startup(self) -> tuple[str, str]:
        """Return ``(input_description, capture_description)`` for startup logs."""
        caps = self.capabilities()
        return (
            f"{caps.name}:{self.config.input_method}",
            f"{caps.name}:{self.config.capture_method}",
        )

    def close(self) -> None:
        """Release any backend-owned state."""
        return None
