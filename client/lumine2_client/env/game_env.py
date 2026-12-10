"""Platform-decoupled Gymnasium environment for real-time game control.

``GeneralGameEnv`` owns the platform-agnostic runtime contract:
- frame buffering, freshness checks, and continuity observation snapshots,
- 30 Hz action slice pacing, stop/pause/human-takeover suppression,
- active-key tracking and safe input release.

All OS-, windowing-, capture-, and actuator-specific behavior (Windows
SendInput/PostMessage/WGC, macOS Quartz CGEvent, Android ADB touch/key, etc.)
is delegated to a ``PlatformBackend`` under ``lumine2_client.env.platforms``.
"""

from __future__ import annotations

from numbers import Integral
import threading
import time
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from lumine2_client.env.action_continuity import Observation
from lumine2_client.env.mouse_mapping import parse_mouse_scale
from lumine2_client.env.platforms.base import (
    EventActionTimer,
    NullTakeoverGuard,
    PlatformBackend,
    TargetInfo,
)
from lumine2_client.env.platforms.registry import create_platform_backend
from lumine2_client.env.platforms.windows import (
    WINDOW_CAPTURE_HINT,
    Win32WaitableTimer,
)

# Backwards-compatible alias used by recorder/capture_session.py and tests.
ActionTimer = Win32WaitableTimer

MOUSE_BUTTON_MAPPING = {"LMB": "left", "MMB": "middle", "RMB": "right"}
MAX_FRAME_AGE_SECONDS = 2


def _env_input_suppressed(env) -> bool:
    pause_ev = getattr(env, "pause_event", None)
    if pause_ev is not None and pause_ev.is_set():
        return True
    guard = getattr(env, "input_guard", None)
    return bool(guard is not None and guard.is_paused())


def _env_wait_slice(env, seconds: float) -> None:
    """Sleep for the slice duration, breaking within ~5ms if user input takes over."""
    if seconds <= 0:
        return
    deadline = time.monotonic() + seconds
    while True:
        env._check_stop()
        if _env_input_suppressed(env):
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        env._wait(min(0.005, remaining))


class GeneralGameEnv(gym.Env):
    """Real-time game environment backed by a pluggable ``PlatformBackend``."""

    def __init__(
        self,
        obs_fps=5,
        action_fps=30,
        monitor_index=1,
        *,
        stop_event=None,
        pause_event=None,
        process_name=None,
        crop_to_window=True,
        input_method=None,
        capture_method=None,
        mouse_scale=None,
        platform=None,
        platform_options=None,
        backend: PlatformBackend | None = None,
    ):
        super().__init__()
        if obs_fps <= 0 or action_fps < obs_fps:
            raise ValueError("Expected action_fps >= obs_fps > 0")
        parsed_mouse_scale = parse_mouse_scale(mouse_scale)

        if backend is None:
            backend = create_platform_backend(
                platform=platform,
                input_method=input_method,
                capture_method=capture_method,
                process_name=process_name,
                monitor_index=monitor_index,
                crop_to_window=crop_to_window,
                mouse_scale=parsed_mouse_scale,
                options=platform_options,
            )

        self.backend: PlatformBackend = backend
        self.platform = backend.capabilities().name
        self.platform_options = dict(backend.config.options)
        self.backend.enable_dpi_awareness()

        self.obs_fps = obs_fps
        self.action_fps = action_fps
        self.action_duration = 1 / action_fps
        self.max_frame_age_seconds = MAX_FRAME_AGE_SECONDS
        self._executing_realtime = False
        self._focus_wait_seconds = 0.0
        self._action_timer = None
        self.monitor_index = backend.config.monitor_index
        self.crop_to_window = crop_to_window
        self.input_method = backend.config.input_method
        self.capture_method = backend.config.capture_method
        self.mouse_scale = parsed_mouse_scale
        self._mouse_mapper = backend.create_mouse_mapper()
        self._inputs = backend.actuator
        self._target = TargetInfo()
        self.observation_space = spaces.Box(low=0, high=255, shape=(1080, 1920, 3), dtype=np.uint8)
        self.active_keys = set()
        self.frame_buffer = None
        self.frame_num = 0
        self.frame_captured_monotonic = None
        self.frame_captured_at_unix = None
        self.frame_lock = threading.Lock()
        self.running = True
        self.stop_event = stop_event if stop_event is not None else threading.Event()
        self.pause_event = pause_event if pause_event is not None else threading.Event()
        bind_stop = getattr(self.backend, "bind_stop_event", None)
        if callable(bind_stop):
            bind_stop(self.stop_event)
        self.capture_closed = threading.Event()
        self.capture_error = None
        self.capture_control = None
        self.process_name = backend.config.process_name
        try:
            self._init_capture()
        except BaseException:
            self.close()
            raise

    @property
    def target(self) -> TargetInfo:
        target = getattr(self, "_target", None)
        if target is None:
            target = TargetInfo()
            self._target = target
        return target

    @property
    def game_hwnd(self):
        return self.target.target_id

    @game_hwnd.setter
    def game_hwnd(self, value):
        self.target.target_id = value

    @property
    def game_pid(self):
        return self.target.pid

    @game_pid.setter
    def game_pid(self, value):
        self.target.pid = value

    @property
    def _foreground(self):
        backend = getattr(self, "backend", None)
        return getattr(backend, "_foreground", None) if backend is not None else None

    @_foreground.setter
    def _foreground(self, value):
        backend = getattr(self, "backend", None)
        if backend is not None:
            backend._foreground = value

    def create_takeover_guard(self, pause_seconds: float):
        """Create a platform-appropriate physical human input takeover guard."""
        backend = getattr(self, "backend", None)
        if backend is not None:
            return backend.create_takeover_guard(pause_seconds)
        return NullTakeoverGuard(pause_seconds=pause_seconds)

    def _is_input_suppressed(self) -> bool:
        return _env_input_suppressed(self)

    def _clear_frame_buffer(self) -> None:
        with self.frame_lock:
            self.frame_buffer = None

    def _check_stop(self):
        if self.stop_event.is_set():
            raise KeyboardInterrupt
        if not self.running:
            raise RuntimeError("Environment is closed")

    def _wait(self, seconds):
        if self._executing_realtime and seconds > 0 and not self.stop_event.is_set():
            if self._action_timer is None:
                backend = getattr(self, "backend", None)
                self._action_timer = (
                    backend.create_timer() if backend is not None else EventActionTimer()
                )
            stopped = self._action_timer.wait(seconds, self.stop_event)
        else:
            stopped = self.stop_event.wait(max(0, seconds))
        if stopped:
            raise KeyboardInterrupt

    def _crop_frame_to_window(self, frame):
        if not self.crop_to_window:
            return frame
        backend = getattr(self, "backend", None)
        if backend is not None and hasattr(backend, "crop_monitor_frame"):
            return backend.crop_monitor_frame(frame, self.target)
        return frame

    def _crop_window_frame(self, frame):
        """Crop a captured game window frame to its client area, like the monitor crop."""
        if not self.crop_to_window:
            return frame
        backend = getattr(self, "backend", None)
        if backend is not None and hasattr(backend, "crop_window_frame"):
            return backend.crop_window_frame(frame, self.target)
        return frame

    def _crop_frame(self, frame):
        if not self.crop_to_window:
            return frame
        backend = getattr(self, "backend", None)
        if backend is None:
            return frame
        return backend.crop_frame(frame, self.target)

    def _start_capture(self, **target):
        """Start a capture stream via the backend (preserved as a hook for Windows capture tests)."""
        if hasattr(self.backend, "start_capture_with_kwargs"):
            self.capture_control = self.backend.start_capture_with_kwargs(
                self._store_frame,
                self._capture_failed,
                self.capture_closed.set,
                pause_event=self.pause_event,
                **target,
            )
            return
        self.capture_control = self.backend.start_initial_capture(
            self._store_frame,
            self._capture_failed,
            self.capture_closed.set,
        )

    def _init_capture(self):
        if self.backend.uses_deferred_target_capture():
            return  # The game target is only known once reset() has attached to it.
        if hasattr(self.backend, "start_capture_with_kwargs"):
            self._start_capture(monitor_index=self.monitor_index)
            return
        self.capture_control = self.backend.start_initial_capture(
            self._store_frame,
            self._capture_failed,
            self.capture_closed.set,
        )

    def _restart_monitor_capture(self, monitor_index: int) -> None:
        """Switch active monitor capture stream when the game window resides on another display."""
        if not hasattr(self.backend, "start_capture_with_kwargs"):
            return
        old = self.capture_control
        self.capture_control = None
        if old is not None:
            try:
                old.stop()
            except Exception:
                pass
        self.capture_closed.clear()
        self.capture_error = None
        self._clear_frame_buffer()
        self.monitor_index = int(monitor_index)
        self._start_capture(monitor_index=self.monitor_index)

    def _start_window_capture(self):
        """Start target-bound capture after ``reset()`` resolves the game window/target."""
        self._clear_frame_buffer()
        if hasattr(self.backend, "start_capture_with_kwargs") and self.platform == "windows":
            try:
                self._start_capture(window_hwnd=self.game_hwnd)
            except Exception as exc:
                raise RuntimeError(
                    f"Window capture failed for the game window "
                    f"(HWND {self.game_hwnd:#x}): {exc}. {WINDOW_CAPTURE_HINT}"
                ) from exc
            return
        self.capture_control = self.backend.start_target_capture(
            self.target,
            self._store_frame,
            self._capture_failed,
            self.capture_closed.set,
        )

    def _restart_target_capture(self) -> None:
        """Stop and restart target-bound capture during automatic error recovery."""
        old = self.capture_control
        self.capture_control = None
        if old is not None:
            try:
                old.stop()
            except Exception:
                pass
        self.capture_closed.clear()
        self.capture_error = None
        self._clear_frame_buffer()
        self._start_window_capture()

    def _store_frame(self, frame):
        captured_monotonic, captured_at_unix = time.monotonic(), time.time()
        snapshot = frame.copy()
        with self.frame_lock:
            self.frame_buffer = snapshot
            self.frame_num += 1
            self.frame_captured_monotonic = captured_monotonic
            self.frame_captured_at_unix = captured_at_unix

    def _capture_failed(self, error):
        self.capture_error = error
        self.capture_closed.set()

    def _get_obs(self):
        return self._read_observation()[0]

    def _read_observation(
        self,
        *,
        check_age=True,
        after_frame_id=None,
        captured_after=None,
        on_stale=None,
    ):
        self._check_stop()
        timeout = 10 if after_frame_id is None else self.max_frame_age_seconds
        deadline = time.monotonic() + timeout
        stale_reported = False
        while True:
            self._check_stop()
            if self.capture_error is not None:
                raise RuntimeError(f"Screen capture failed: {self.capture_error}") from self.capture_error
            if self.capture_closed.is_set():
                raise RuntimeError("Screen capture closed")
            stale_age = None
            with self.frame_lock:
                if (
                    self.frame_buffer is not None
                    and (after_frame_id is None or self.frame_num > after_frame_id)
                    and (
                        captured_after is None
                        or (
                            self.frame_captured_monotonic is not None
                            and self.frame_captured_monotonic >= captured_after
                        )
                    )
                ):
                    captured = self.frame_captured_monotonic
                    if captured is None or self.frame_captured_at_unix is None:
                        raise RuntimeError("Screen capture frame has no capture timestamp")
                    age = max(0, time.monotonic() - captured)
                    if check_age and age > self.max_frame_age_seconds:
                        stale_age = age
                    else:
                        frame = self._crop_frame(self.frame_buffer.copy())
                        backend = getattr(self, "backend", None)
                        postprocess = getattr(backend, "postprocess_observation_frame", None)
                        if callable(postprocess):
                            frame = postprocess(frame, self.target)
                        return frame, {
                            "observation_captured_at_unix": self.frame_captured_at_unix,
                            "observation_frame_id": self.frame_num,
                            "observation_age_ms": age * 1000,
                        }
            if stale_age is not None and not stale_reported:
                stale_reported = True
                if on_stale is not None:
                    on_stale()
                print(
                    f"Screen capture frame is stale ({stale_age:.3f}s old); "
                    f"waiting up to {timeout:g}s for a fresh frame",
                    flush=True,
                )
            if time.monotonic() >= deadline:
                raise RuntimeError(f"No fresh screenshot received within {timeout:g} seconds")
            self._wait(0.01)

    def is_ui_cursor_active(self) -> bool:
        """Return True when the attached game is currently in free-cursor UI mode."""
        backend = getattr(self, "backend", None)
        if backend is None:
            return False
        check = getattr(backend, "is_ui_cursor_active", None)
        if not callable(check):
            return False
        return bool(check(self.target, getattr(self, "_mouse_mapper", None)))

    def ui_cursor_sync_settings(self) -> tuple[float, float, bool]:
        """Return backend-tuned ``(move_timeout_s, click_timeout_s, wait_for_change_on_click)``."""
        backend = getattr(self, "backend", None)
        fn = getattr(backend, "ui_cursor_sync_settings", None)
        if callable(fn):
            return fn()
        return (0.06, 0.10, False)

    def ui_cursor_sync_min_waits(self) -> tuple[float, float]:
        """Return backend-tuned ``(move_min_wait_s, click_min_wait_s)`` floor."""
        backend = getattr(self, "backend", None)
        fn = getattr(backend, "ui_cursor_sync_min_waits", None)
        if callable(fn):
            return fn()
        return (0.0, 0.0)

    def ui_click_hover_slices(self) -> int:
        """Return stationary hover slices to insert between cursor move and UI click."""
        backend = getattr(self, "backend", None)
        fn = getattr(backend, "ui_click_hover_slices", None)
        if callable(fn):
            return max(0, int(fn()))
        return 0

    def ui_click_pre_delay_seconds(self) -> float:
        """Return settle delay (seconds) inserted after cursor move before pressing a UI click."""
        backend = getattr(self, "backend", None)
        fn = getattr(backend, "ui_click_pre_delay_seconds", None)
        if callable(fn):
            return max(0.0, float(fn()))
        return 0.0

    def wait_for_fresh_frame(
        self,
        after_monotonic: float,
        timeout: float = 0.06,
        *,
        min_wait: float = 0.0,
        wait_for_change: bool = False,
        change_threshold: float = 1.8,
    ) -> bool:
        """Best-effort short wait for a frame captured after ``after_monotonic + min_wait``.

        Used by UI cursor closed-loop sync so the next observation reflects the
        cursor's post-move / post-click state without risking a timeout on
        completely static windows. When ``min_wait > 0`` (cloud gaming RTT buffer),
        buffered frames captured before ``after_monotonic + min_wait`` are skipped
        even on menus with animated backgrounds. When ``wait_for_change`` is True,
        continues polling up to ``timeout`` until a post-floor frame exhibits visible
        pixel change, returning early as soon as the remote UI response arrives.
        """
        eff_timeout = max(0.0, float(timeout))
        eff_min_wait = max(0.0, min(eff_timeout, float(min_wait)))
        min_capture_monotonic = float(after_monotonic) + eff_min_wait
        deadline = time.monotonic() + eff_timeout
        baseline = None
        seen_frame_num = -1
        got_post_frame = False
        if wait_for_change:
            with self.frame_lock:
                if self.frame_buffer is not None and self.frame_buffer.ndim >= 2:
                    baseline = self.frame_buffer[::8, ::8].astype(np.int16)
                    seen_frame_num = self.frame_num
        while True:
            self._check_stop()
            now = time.monotonic()
            with self.frame_lock:
                if (
                    self.frame_captured_monotonic is not None
                    and self.frame_captured_monotonic >= min_capture_monotonic
                ):
                    if not wait_for_change:
                        return True
                    got_post_frame = True
                    if self.frame_num > seen_frame_num and self.frame_buffer is not None:
                        seen_frame_num = self.frame_num
                        if baseline is None:
                            return True
                        thumb = self.frame_buffer[::8, ::8].astype(np.int16)
                        if thumb.shape != baseline.shape:
                            return True
                        if float(np.abs(thumb - baseline).mean()) >= change_threshold:
                            return True
            remaining = deadline - now
            if remaining <= 0:
                return got_post_frame
            self._wait(min(0.005, remaining))

    def observe(self):
        """Return the newest healthy game frame and its capture timestamps."""
        self._check_stop()
        focus_changed = self.refocus_game_window() is True
        while True:
            focus_changed = (self._assert_game_focus() is True) or focus_changed
            after_frame_id = None
            captured_after = None
            if focus_changed:
                captured_after = time.monotonic()
                with self.frame_lock:
                    after_frame_id = self.frame_num
            observation = self._read_observation(
                after_frame_id=after_frame_id,
                captured_after=captured_after,
                on_stale=self._execute_no_op_action,
            )
            if self._assert_game_focus() is not True:
                return observation
            # A frame taken before a manual switch back may show another app.
            focus_changed = True

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._check_stop()
        self._execute_no_op_action()
        self._attach_game()
        self.backend.check_target_privileges(self.target)
        if self.process_name:
            self.refocus_game_window()
        self._bind_input_window()
        if self.backend.uses_deferred_target_capture():
            self._start_window_capture()
        self.backend.prepare_reset_inputs(self.target, self)
        if self.backend.should_discard_pre_reset_frame():
            # Discard frames captured before focusing the game.
            self._clear_frame_buffer()
        return self._get_obs()

    def _attach_game(self):
        self._target = self.backend.attach_target()

    def _bind_input_window(self):
        """Bind the attached target (window/device) to the backend's actuator."""
        self.backend.on_target_bound(self.target)

    def _game_client_rect(self):
        """Return (left, top, width, height) of the target client area if available."""
        backend = getattr(self, "backend", None)
        return backend.get_client_rect(self.target) if backend is not None else None

    def refocus_game_window(self):
        self._check_stop()
        backend = getattr(self, "backend", None)
        if backend is None:
            return False
        return bool(backend.refocus_target(self.target, self))

    def on_pause(self):
        """Notify backend when manual pause or human takeover begins."""
        backend = getattr(self, "backend", None)
        if backend is None:
            return
        hook = getattr(backend, "on_pause", None)
        if callable(hook):
            hook(self.target, self)

    def on_resume_from_pause(self):
        """Re-initialize cursor & capture alignment after manual pause or human takeover ends."""
        self._check_stop()
        backend = getattr(self, "backend", None)
        if backend is None:
            return
        hook = getattr(backend, "on_resume", None)
        if callable(hook):
            hook(self.target, self)
        discard_fn = getattr(backend, "should_discard_pre_reset_frame", None)
        if callable(discard_fn) and discard_fn():
            # Discard frames captured before hooks/viewport finished re-aligning on resume.
            self._clear_frame_buffer()

    def recover_from_error(self, exc: BaseException) -> bool:
        """Attempt backend-assisted recovery after a transient runtime/capture/input error."""
        if isinstance(exc, KeyboardInterrupt) or self.stop_event.is_set():
            return False
        backend = getattr(self, "backend", None)
        if backend is None:
            return False
        hook = getattr(backend, "recover_from_error", None)
        if not callable(hook):
            return False
        try:
            recovered = bool(hook(exc, self.target, self))
        except KeyboardInterrupt:
            raise
        except Exception as rec_exc:
            print(f"[Recovery] Backend recovery failed: {rec_exc}", flush=True)
            return False
        if not recovered:
            return False
        try:
            self._execute_no_op_action()
        except Exception:
            self.active_keys.clear()
        if self.capture_error is not None or self.capture_closed.is_set():
            if self.backend.uses_deferred_target_capture():
                self._restart_target_capture()
            else:
                old = self.capture_control
                self.capture_control = None
                if old is not None:
                    try:
                        old.stop()
                    except Exception:
                        pass
                self.capture_error = None
                self.capture_closed.clear()
                self._clear_frame_buffer()
                self._init_capture()
        return True

    def _assert_game_focus(self):
        self._check_stop()
        backend = getattr(self, "backend", None)
        if backend is None:
            return False
        return bool(backend.assert_target_focus(self.target, self))

    def continuity_focus(self):
        """Identify the focused target without waiting or restoring any input."""
        backend = getattr(self, "backend", None)
        if backend is None:
            return self.game_hwnd
        return backend.continuity_focus_token(self.target)

    def continuity_observation(self, visual_feedback):
        """Read an immutable capture snapshot without refocusing or waiting."""
        if self.capture_closed.is_set() or self.capture_error is not None:
            return None
        with self.frame_lock:
            frame, frame_id, captured = (
                self.frame_buffer,
                self.frame_num,
                self.frame_captured_monotonic,
            )
        if frame is None or captured is None:
            return None
        signature = ()
        if visual_feedback:
            import cv2

            thumb = cv2.resize(frame[:, :, :3], (20, 12), interpolation=cv2.INTER_AREA)
            signature = tuple(map(int, thumb.mean(axis=2).ravel()))
        return Observation(frame_id, captured, signature, frame.shape[:2])

    def step(self, action, *, keep_inputs=None, on_slice=None, on_batch_complete=None):
        """Execute every slice of one batch, optionally keeping inputs held.

        No observation is captured here; the coordinator in run.py takes its
        own frames. Only the action worker owns input state while a batch is
        executing. on_batch_complete runs after the last slice, before any
        handoff checks or waiting. The handoff callback handles focus checks
        while it owns the inputs. If absent or false, all inputs are released.
        """
        retain_inputs = False
        try:
            if _env_input_suppressed(self):
                return
            self._assert_game_focus()
            self._executing_realtime = True
            for slice_action in action:
                if _env_input_suppressed(self):
                    break
                self._execute_one_step(slice_action)
                if _env_input_suppressed(self):
                    break
                if on_slice is not None:
                    on_slice(slice_action)
            if on_batch_complete is not None:
                on_batch_complete()
            if _env_input_suppressed(self):
                retain_inputs = False
            elif keep_inputs is None:
                self._check_realtime_input()
            else:
                retain_inputs = bool(keep_inputs())
        finally:
            self._executing_realtime = False
            mapper = getattr(self, "_mouse_mapper", None)
            if mapper is not None:
                mapper.reset_residuals()
            if not retain_inputs:
                self._execute_no_op_action()

    def _set_key(self, key, pressed):
        if key in MOUSE_BUTTON_MAPPING:
            result = self._inputs.set_mouse_button(MOUSE_BUTTON_MAPPING[key], pressed)
        else:
            result = self._inputs.set_key(key.lower(), pressed)
        if result is False or result is None:
            raise RuntimeError(f"Input {'press' if pressed else 'release'} failed for {key!r}")
        return result

    def _check_realtime_input(self):
        self._check_stop()
        if self._executing_realtime:
            self._assert_game_focus()

    def _execute_one_step(self, action):
        self._check_realtime_input()
        mouse, keys = action
        if (
            len(mouse) != 3
            or any(isinstance(value, bool) or not isinstance(value, Integral) for value in mouse)
            or abs(mouse[0]) > 10_000
            or abs(mouse[1]) > 10_000
            or abs(mouse[2]) > 120
        ):
            raise ValueError("Action mouse values must be bounded integers: dx/dy <= 10000, wheel <= 120")
        started = time.monotonic()
        focus_wait_before = self._focus_wait_seconds
        desired = {key if key in MOUSE_BUTTON_MAPPING else key.lower() for key in keys}
        # Reserve the pause/resume chord for the operator.
        if desired & {"ctrl", "ctrlleft", "ctrlright"}:
            desired.discard("f12")
        if _env_input_suppressed(self):
            return

        # Allow non-PC actuators (e.g. Android touch-emulation or gamepad bridges)
        # to translate the complete canonical slice atomically.
        apply_slice = getattr(self._inputs, "apply_slice", None)
        handled = (
            apply_slice(
                desired,
                self.active_keys,
                (int(mouse[0]), int(mouse[1]), int(mouse[2])),
                realtime=self._executing_realtime,
                target=getattr(self, "_target", None),
            )
            if callable(apply_slice)
            else None
        )
        if handled is None:
            self._release_keys(self.active_keys - desired)
            # Real-time handoffs preserve held keys/buttons without sending a new
            # down event. Paused callers retain their existing repeat behavior.
            press_keys = desired - self.active_keys if self._executing_realtime else desired
            for key in press_keys:
                if _env_input_suppressed(self):
                    return
                self._check_realtime_input()
                if key in MOUSE_BUTTON_MAPPING:
                    backend = getattr(self, "backend", None)
                    ensure_in = getattr(backend, "ensure_cursor_in_client", None)
                    if callable(ensure_in) and ensure_in(
                        self.target, getattr(self, "_mouse_mapper", None), self._inputs, env=self,
                    ):
                        # Cursor was outside the game window and has just been recentered inside;
                        # skip this stray click so we neither click outside nor misfire at center.
                        continue
                self.active_keys.add(key)
                self._set_key(key, True)
            x, y, wheel = mouse
            if _env_input_suppressed(self):
                return
            self._check_realtime_input()
            if x or y:
                self._move_mouse_mapped(x, y)
            if wheel:
                if _env_input_suppressed(self):
                    return
                self._check_realtime_input()
                result = self._inputs.scroll(clicks=int(wheel))
                if result is False or result is None:
                    raise RuntimeError("Input mouse wheel failed")

        # Each slice gets its own duration. Scheduler lateness must not abort
        # the batch or squeeze its remaining slices into an expired deadline.
        deadline = (
            started + self.action_duration + self._focus_wait_seconds - focus_wait_before
        )
        _env_wait_slice(self, deadline - time.monotonic())

    def _move_mouse_mapped(self, x, y):
        backend = getattr(self, "backend", None)
        mapper = getattr(self, "_mouse_mapper", None)
        if backend is not None:
            try:
                backend.move_mouse_mapped(x, y, self.target, mapper, self._inputs, env=self)
            except TypeError:
                backend.move_mouse_mapped(x, y, self.target, mapper, self._inputs)
            return
        result = self._inputs.move_mouse(x, y)
        if result is False or result is None:
            raise RuntimeError("Input mouse movement failed")

    def _release_keys(self, keys):
        failures = {}
        for key in list(keys):
            for _ in range(3):
                try:
                    if self._set_key(key, False) is False:
                        raise RuntimeError(f"Input release failed for {key!r}")
                except Exception as exc:
                    failures[key] = exc
                else:
                    self.active_keys.discard(key)
                    failures.pop(key, None)
                    break
        if failures:
            raise RuntimeError(
                f"Failed to release inputs: {', '.join(sorted(failures))}"
            ) from next(iter(failures.values()))

    def _execute_no_op_action(self):
        guard = getattr(self, "input_guard", None)
        user_held = guard.held_env_keys() if (guard is not None and guard.is_paused()) else frozenset()
        if user_held:
            # Never synthesize KEYUP for a key/button the user is physically holding right now.
            self.active_keys.difference_update(user_held)
        release_all = getattr(self._inputs, "release_all", None)
        if callable(release_all) and release_all(self.active_keys):
            return
        self._release_keys(self.active_keys)

    def close(self):
        self.running = False
        try:
            try:
                self._execute_no_op_action()
            finally:
                if self._action_timer is not None:
                    self._action_timer.close()
                    self._action_timer = None
        finally:
            try:
                if self.capture_control is not None:
                    self.capture_control.stop()
                    self.capture_control = None
            finally:
                backend = getattr(self, "backend", None)
                if backend is not None:
                    backend.close()
