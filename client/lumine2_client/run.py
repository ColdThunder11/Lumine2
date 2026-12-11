"""Real-time evaluation: send a fresh frame once the reply and action are complete."""

from collections import deque
from dataclasses import dataclass
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import time

from lumine2_client.step_log import StepLogger
from lumine2_client.cli import build_system_prompt, prompt_language, run_evaluation
from lumine2_client.model.advisor import compose_staged_instruction

_HUMAN_TAKEOVER_RESUME_NOTE_ZH = (
    "[系统提示：刚才已暂停并由人类玩家接管操作了一段时间，当前游戏画面、角色位置、视角或界面状态可能已经发生改变。"
    "请以当前最新画面为准重新评估局势，再决定接下来的行动。]"
)
_HUMAN_TAKEOVER_RESUME_NOTE_EN = (
    "[System notice: Control was just paused and taken over by a human player temporarily, so the game screen, "
    "character position, camera, or UI state may have changed. Re-evaluate the situation from this latest frame before acting.]"
)

DEFAULT_USER_GUIDANCE_TTL_SECONDS = 120.0
USER_GUIDANCE_REMINDER_INTERVAL_STEPS = 35
USER_GUIDANCE_MAX_REMINDERS = 2


def _format_user_guidance_note(guidance: str, *, language: str = "zh", is_reminder: bool = False) -> str:
    text = guidance.strip()
    if language == "en":
        prefix = "Live user guidance reminder" if is_reminder else "Updated live user guidance"
        return f"[{prefix}: {text}. Follow this immediately based on the current screenshot.]"
    prefix = "用户实时引导提醒" if is_reminder else "最新用户实时引导"
    return f"[{prefix}：{text} 请直接结合当前画面立刻执行下一步操作，不要忽略也不要原地发呆。]"


RETRY_BACKOFF_SECONDS = 0.25
MAX_RETRY_BACKOFF_SECONDS = 2.0
INVALID_ACTION_RESET_THRESHOLD = 5
# Grace window to hold non-movement inputs across a batch boundary while the
# next inference finishes (movement keys in release_keys still stop at 200ms).
INPUT_HANDOFF_GRACE_SECONDS = 0.700
# Mouse-button holds (e.g. UI drag-and-drop) stay stationary during waits and
# must survive slower action or reasoning turns so dragged items are not dropped.
MOUSE_HOLD_HANDOFF_GRACE_SECONDS = 2.500
_MOUSE_HOLD_KEYS = frozenset({"LMB", "RMB", "MMB"})
# UI closed-loop cursor sync: wait for UI mouse moves/clicks to finish and capture a fresh
# post-action frame before querying the next model step (avoids 1-step stale-cursor overshoot).
UI_CURSOR_SYNC_MIN_DELTA = 4
UI_CURSOR_SYNC_FRESH_FRAME_TIMEOUT_SECONDS = 0.06
UI_CURSOR_SYNC_CLICK_FRESH_FRAME_TIMEOUT_SECONDS = 0.10
_UI_SYNC_MOUSE_BUTTONS = frozenset({"LMB", "RMB", "MMB", "LB", "RB", "MB"})


def _split_total_delta(total_dx: int, total_dy: int, count: int) -> list[tuple[int, int]]:
    """Split ``(total_dx, total_dy)`` evenly across ``count`` slices with exact integer sum."""
    if count <= 0:
        return []
    out: list[tuple[int, int]] = []
    prev_x = 0
    prev_y = 0
    for i in range(1, count + 1):
        cur_x = int(round(total_dx * i / count))
        cur_y = int(round(total_dy * i / count))
        out.append((cur_x - prev_x, cur_y - prev_y))
        prev_x, prev_y = cur_x, cur_y
    return out


def _batch_has_mouse_click(action) -> bool:
    return bool(action and any(_UI_SYNC_MOUSE_BUTTONS.intersection(keys) for _, keys in action))


def _batch_has_mouse_click_or_scroll(action) -> bool:
    return bool(
        action
        and any(
            int(mouse[2]) != 0 or _UI_SYNC_MOUSE_BUTTONS.intersection(keys)
            for mouse, keys in action
        )
    )


def _normalize_ui_click_batch(action, active_keys=(), *, hover_slices: int = 0):
    """In UI cursor mode, finish moving the cursor BEFORE clicking so clicks never fire mid-move.

    Lumine 2 emits a single batch-level ``(dx, dy)`` that is split uniformly across all 6 slices.
    When a UI batch combines cursor movement with a discrete click (e.g. ``LMB`` on slices 0..2
    while ``dx=+127`` spans slices 0..5), executing slices verbatim presses ``LMB`` at the old
    position and drags across the UI instead of clicking the destination button.

    For non-drag UI clicks (button not already held in ``active_keys`` and not held across every
    slice), this moves the entire ``(dx, dy)`` first, then performs a stationary click (with at
    least 2 hold slices and a trailing release slice when room permits) while preserving all
    keyboard keys and scroll wheel values.
    """
    if not action or len(action) < 3 or _is_continuous_mouse_drag(action):
        return action, False

    held_mouse = _UI_SYNC_MOUSE_BUTTONS.intersection(active_keys or ())
    if held_mouse:
        return action, False

    n = len(action)
    click_buttons_seen: list[str] = []
    click_slice_indices: list[int] = []
    total_dx = 0
    total_dy = 0
    for idx, ((dx, dy, _), keys) in enumerate(action):
        total_dx += int(dx)
        total_dy += int(dy)
        mkeys = [k for k in keys if k in _UI_SYNC_MOUSE_BUTTONS]
        if mkeys:
            click_slice_indices.append(idx)
            for k in mkeys:
                if k not in click_buttons_seen:
                    click_buttons_seen.append(k)

    if not click_slice_indices:
        return action, False

    first_click = click_slice_indices[0]
    click_count = len(click_slice_indices)
    has_move = (total_dx != 0 or total_dy != 0)
    move_at_or_after_click = any(
        (int(action[i][0][0]) != 0 or int(action[i][0][1]) != 0)
        for i in range(first_click, n)
    )
    single_trailing_slice_click = (click_count == 1 and first_click == n - 1)
    lacks_hover_gap = (
        int(hover_slices) > 0
        and has_move
        and first_click > 0
        and (int(action[first_click - 1][0][0]) != 0 or int(action[first_click - 1][0][1]) != 0)
    )

    if not ((has_move and move_at_or_after_click) or single_trailing_slice_click or lacks_hover_gap):
        return action, False

    if has_move:
        # Finish 100% of cursor movement before pressing the mouse button, optionally insert
        # stationary hover slice(s) (e.g. for cloud-gaming UI hover activation), keep click
        # stationary, and leave a trailing release slice whenever room permits.
        hold_slices = max(2, min(click_count, n - 1))
        if hold_slices <= n - 3:
            avail_before_click = n - hold_slices - 1
            eff_hover = min(max(0, int(hover_slices)), max(0, avail_before_click - 1))
            move_slices = avail_before_click - eff_hover
            click_start = move_slices + eff_hover
            click_end = click_start + hold_slices  # exclusive; last slice releases cleanly
        else:
            avail_before_click = max(1, n - hold_slices)
            eff_hover = min(max(0, int(hover_slices)), max(0, avail_before_click - 1))
            move_slices = avail_before_click - eff_hover
            click_start = move_slices + eff_hover
            click_end = n
        move_deltas = _split_total_delta(total_dx, total_dy, move_slices)
    else:
        # Stationary 1-slice click on the final slice (33ms): widen to 2 slices (66ms) with
        # a trailing release slice so games reliably register the click before next observation.
        move_slices = 0
        move_deltas = []
        click_start = max(0, n - 3)
        click_end = n - 1

    rebuilt = []
    for idx, ((_, _, wheel), keys) in enumerate(action):
        non_mouse_keys = [k for k in keys if k not in _UI_SYNC_MOUSE_BUTTONS]
        if idx < move_slices:
            sx, sy = move_deltas[idx]
        else:
            sx, sy = 0, 0
        if click_start <= idx < click_end:
            slice_keys = non_mouse_keys + list(click_buttons_seen)
        else:
            slice_keys = non_mouse_keys
        rebuilt.append(((sx, sy, int(wheel)), slice_keys))
    return rebuilt, True


def _is_continuous_mouse_drag(action) -> bool:
    """Return True when the same mouse button is held continuously across every slice."""
    if not action or len(action) < 2:
        return False
    held = set(action[0][1]) & _UI_SYNC_MOUSE_BUTTONS
    if not held:
        return False
    for _, keys in action[1:]:
        held &= set(keys)
        if not held:
            return False
    return True


def _action_needs_ui_sync(action) -> bool:
    """Return True when a batch moves the pointer, clicks, or scrolls (excluding continuous drags)."""
    if not action or _is_continuous_mouse_drag(action):
        return False
    abs_dx = 0
    abs_dy = 0
    for (dx, dy, wheel), keys in action:
        abs_dx += abs(int(dx))
        abs_dy += abs(int(dy))
        if wheel:
            return True
        if _UI_SYNC_MOUSE_BUTTONS.intersection(keys):
            return True
    return abs_dx >= UI_CURSOR_SYNC_MIN_DELTA or abs_dy >= UI_CURSOR_SYNC_MIN_DELTA


def _should_sync_ui_action(game, action) -> bool:
    """Return True when ``action`` should finish before capturing the next UI observation."""
    if not _action_needs_ui_sync(action):
        return False
    check = getattr(game, "is_ui_cursor_active", None)
    if not callable(check):
        return False
    try:
        return bool(check())
    except Exception:
        return False


@dataclass
class RetryBackoff:
    delay: float = 0.0
    deadline: float = 0.0

    def defer(self):
        self.delay = min(max(RETRY_BACKOFF_SECONDS, self.delay * 2), MAX_RETRY_BACKOFF_SECONDS)
        self.deadline = time.perf_counter() + self.delay
        return self.delay

    def reset(self):
        self.delay = self.deadline = 0.0

    def remaining(self):
        return max(0.0, self.deadline - time.perf_counter())


def _find_ui_pre_click_pause_slice(action, active_keys=()) -> int | None:
    """Return the last cursor-move slice index before a non-drag UI click, or None."""
    if not action or _is_continuous_mouse_drag(action):
        return None
    if _UI_SYNC_MOUSE_BUTTONS.intersection(active_keys or ()):
        return None
    first_click = None
    for idx, (_, keys) in enumerate(action):
        if _UI_SYNC_MOUSE_BUTTONS.intersection(keys):
            first_click = idx
            break
    if first_click is None or first_click <= 0:
        return None
    has_prior_move = any(
        (int(action[i][0][0]) != 0 or int(action[i][0][1]) != 0)
        for i in range(first_click)
    )
    if not has_prior_move:
        return None
    return first_click - 1


def _execute_batch(game, action, timing, release_keys, next_response=None, *, continuity=None,
                   next_requested_at=0.0, predicted_latency=0.0, abort_wait=None,
                   pre_click_delay_at: tuple[int, float] | None = None):
    def successor_ready():
        game._check_realtime_input()
        # While the next batch is still being inferred, release_keys (movement,
        # from config.json) stop at the boundary. Other held inputs may bridge a
        # short inference delay, without replaying mouse movement or actions.
        if next_response is not None and not next_response.done():
            game._release_keys(game.active_keys & release_keys)
            if game.active_keys:
                grace_secs = (
                    MOUSE_HOLD_HANDOFF_GRACE_SECONDS
                    if (game.active_keys & _MOUSE_HOLD_KEYS)
                    else INPUT_HANDOFF_GRACE_SECONDS
                )
                started = time.perf_counter()
                deadline = started + grace_secs
                try:
                    while not next_response.done():
                        game._check_realtime_input()
                        if abort_wait is not None and abort_wait():
                            return False
                        remaining = deadline - time.perf_counter()
                        if remaining <= 0:
                            return False
                        wait((next_response,), timeout=min(0.005, remaining))
                    game._check_realtime_input()
                finally:
                    timing["action_input_grace_ms"] = (time.perf_counter() - started) * 1000
        # Inspect the immutable inference result at the action boundary. A
        # merely submitted request (or a failed/empty reply) cannot hold keys.
        if abort_wait is not None and abort_wait():
            return False
        if next_response is None or not next_response.done() or next_response.cancelled():
            return False
        if next_response.exception() is not None:
            return False
        _, next_action, record = next_response.result()
        return bool(next_action) and "error" not in record and not game.stop_event.is_set()

    batch_finished_at = None

    def batch_completed():
        nonlocal batch_finished_at
        batch_finished_at = time.monotonic()
        finished = time.perf_counter()
        duration_ms = (finished - timing["action_started_monotonic"]) * 1000
        timing.update(action_slices_finished_at_unix=time.time(), action_slices_finished_monotonic=finished,
                      action_slices_duration_ms=duration_ms,
                      action_overrun_ms=max(0.0, duration_ms - timing["action_target_duration_ms"]))

    handoff = successor_ready
    on_slice = None
    if continuity is not None:
        focus = game.continuity_focus()
        observation = game.continuity_observation(continuity.settings.visual_feedback)
        trace = {"model_frames": action, "executed_frames": [], "extension": None,
                 "predicted_latency_ms": predicted_latency * 1000,
                 "next_request_monotonic": next_requested_at if next_response is not None else None,
                 "observation_monotonic": observation.captured_at if observation is not None else None,
                 "reason": "action_interrupted"}
        timing["action_continuity"] = trace
        on_slice = trace["executed_frames"].append

        def adaptive_handoff():
            return continuity.handoff(game, action, next_response, next_requested_at, predicted_latency,
                                      focus, observation, trace, batch_finished_at=batch_finished_at)

        handoff = adaptive_handoff

    base_on_slice = on_slice
    if pre_click_delay_at is not None:
        pause_after_idx, pause_seconds = pre_click_delay_at
        if pause_seconds > 0 and pause_after_idx >= 0:
            slice_counter = [0]

            def on_slice_with_pre_click_delay(slice_action):
                idx = slice_counter[0]
                slice_counter[0] = idx + 1
                if base_on_slice is not None:
                    base_on_slice(slice_action)
                if idx == pause_after_idx:
                    game._wait(pause_seconds)

            on_slice = on_slice_with_pre_click_delay

    timing.update(action_started_at_unix=time.time(), action_started_monotonic=time.perf_counter(),
                  action_target_duration_ms=len(action) * game.action_duration * 1000)
    try:
        game.step(action, keep_inputs=handoff, on_slice=on_slice, on_batch_complete=batch_completed)
    finally:
        timing.update(action_finished_at_unix=time.time(), action_finished_monotonic=time.perf_counter())


@dataclass
class RuntimeHooks:
    """Optional non-blocking callbacks connecting run_loop to external UIs (e.g. Web mode)."""

    on_frame: object = None
    on_step: object = None
    on_active_keys: object = None
    on_pause_change: object = None
    on_advisor_triggered: object = None
    on_advisor_event: object = None
    on_instruction_change: object = None
    poll_instruction: object = None
    poll_guidance: object = None
    on_guidance_change: object = None


def _emit_hook(hooks, name, *args, **kwargs):
    if hooks is None:
        return None
    fn = getattr(hooks, name, None)
    if fn is None:
        return None
    return fn(*args, **kwargs)


def run_loop(game, model_client, args, fout, *, system_prompt,
             prompt_template=None, reasoning_history_rounds=None,
             advisor=None, advisor_event=None, runtime_hooks=None):
    from lumine2_client.env.action_continuity import ActionContinuity, ContinuitySettings, LatencyEstimate
    from lumine2_client.env.mouse_guard import UserMouseGuard
    from lumine2_client.model.action_protocol import parse_output
    from lumine2_client.model.inference import infer_action, error_details, process_frame, cancelled_record

    instruction = args.instruction
    current_system_prompt = system_prompt
    advisor_enabled = bool(advisor is not None and advisor.enabled)
    is_2d_game = str(getattr(args, "game_type", "3d") or "3d").strip().lower() == "2d"
    ui_cursor_sync = False if is_2d_game else bool(getattr(args, "ui_cursor_sync", False))
    sync_cfg_fn = getattr(game, "ui_cursor_sync_settings", None)
    if callable(sync_cfg_fn):
        ui_move_timeout, ui_click_timeout, ui_click_wait_change = sync_cfg_fn()
    else:
        ui_move_timeout = UI_CURSOR_SYNC_FRESH_FRAME_TIMEOUT_SECONDS
        ui_click_timeout = UI_CURSOR_SYNC_CLICK_FRESH_FRAME_TIMEOUT_SECONDS
        ui_click_wait_change = False
    min_waits_fn = getattr(game, "ui_cursor_sync_min_waits", None)
    if callable(min_waits_fn):
        ui_move_min_wait, ui_click_min_wait = min_waits_fn()
    else:
        ui_move_min_wait, ui_click_min_wait = (0.0, 0.0)
    hover_fn = getattr(game, "ui_click_hover_slices", None)
    ui_hover_slices = max(0, int(hover_fn())) if callable(hover_fn) else 0
    pre_delay_fn = getattr(game, "ui_click_pre_delay_seconds", None)
    ui_click_pre_delay = max(0.0, float(pre_delay_fn())) if callable(pre_delay_fn) else 0.0
    user_mouse_pause_secs = max(0.0, float(getattr(args, "user_mouse_pause_ms", 0.0)) / 1000.0)
    settings = getattr(args, "action_continuity", ContinuitySettings())
    continuity = ActionContinuity(settings, args.action_profile) if settings.mode == "adaptive" else None
    latency = LatencyEstimate() if continuity is not None else None
    requested_at = 0.0

    inference_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="general-game-inference")
    action_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="general-game-action")
    advisor_executor = (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="general-game-advisor")
        if advisor_enabled else None
    )
    logger = StepLogger(fout)
    pending = executing = queued = None
    await_fresh_frame_after_executing = False
    await_fresh_frame_timeout = ui_move_timeout
    await_fresh_frame_min_wait = ui_move_min_wait
    await_fresh_frame_wait_change = False
    wait_fresh_after_monotonic = None
    wait_fresh_timeout = ui_move_timeout
    wait_fresh_min_wait = ui_move_min_wait
    wait_fresh_change = False
    advisor_future = None
    advisor_submitted_at = None
    advisor_trigger_reason = None
    advisor_trigger_signals = ()
    advisor_expires_at_unix = None
    pending_advisor_log = None
    active_record = None
    active_timing = {}
    records = deque()
    observations = {}
    observation_frames = {}
    requests = 0
    invalid_actions = 0
    recovery_record = None
    retry = RetryBackoff()
    started = time.perf_counter()
    lang = prompt_language(getattr(args, "game", "") or "")
    resume_notice_text = _HUMAN_TAKEOVER_RESUME_NOTE_EN if lang == "en" else _HUMAN_TAKEOVER_RESUME_NOTE_ZH
    pending_resume_note = None
    manual_guidance_text = None
    manual_guidance_applied_at = None
    manual_guidance_ttl = DEFAULT_USER_GUIDANCE_TTL_SECONDS
    manual_guidance_expires_at_unix = None
    manual_guidance_pending_note = None
    manual_guidance_steps_since_note = 0
    manual_guidance_reminders_sent = 0

    def active_subgoal_info():
        if manual_guidance_text:
            return manual_guidance_text, "user", manual_guidance_expires_at_unix
        if advisor_enabled and advisor.active_subgoal:
            return advisor.active_subgoal, "advisor", advisor_expires_at_unix
        return None, None, None

    def clear_manual_guidance(*, reset_advisor_subgoal: bool = False):
        nonlocal manual_guidance_text, manual_guidance_applied_at, manual_guidance_ttl
        nonlocal manual_guidance_expires_at_unix, manual_guidance_pending_note
        nonlocal manual_guidance_steps_since_note, manual_guidance_reminders_sent
        nonlocal advisor_expires_at_unix
        manual_guidance_text = None
        manual_guidance_applied_at = None
        manual_guidance_ttl = DEFAULT_USER_GUIDANCE_TTL_SECONDS
        manual_guidance_expires_at_unix = None
        manual_guidance_pending_note = None
        manual_guidance_steps_since_note = 0
        manual_guidance_reminders_sent = 0
        if reset_advisor_subgoal and advisor_enabled:
            advisor.active_subgoal = None
            advisor.subgoal_applied_at = None
            if hasattr(advisor, "_pending_user_note"):
                advisor._pending_user_note = None
            if hasattr(advisor, "_steps_since_subgoal_note"):
                advisor._steps_since_subgoal_note = 0
            if hasattr(advisor, "_subgoal_reminders_sent"):
                advisor._subgoal_reminders_sent = 0
            advisor.reset_tracking()
            advisor_expires_at_unix = None

    def apply_instruction(new_instruction):
        nonlocal instruction, current_system_prompt
        instruction = new_instruction
        if prompt_template is not None:
            current_system_prompt = build_system_prompt(
                prompt_template, new_instruction, reasoning_history_rounds,
            )
        elif args.instruction and args.instruction in system_prompt:
            current_system_prompt = system_prompt.replace(args.instruction, new_instruction, 1)
        else:
            current_system_prompt = system_prompt
        subgoal, source, expires_at = active_subgoal_info()
        _emit_hook(
            runtime_hooks,
            "on_instruction_change",
            args.instruction,
            instruction,
            subgoal,
        )
        _emit_hook(
            runtime_hooks,
            "on_guidance_change",
            subgoal,
            source,
            expires_at,
        )

    def apply_pending_base_instruction():
        nonlocal advisor_expires_at_unix
        new_base = _emit_hook(runtime_hooks, "poll_instruction")
        if not isinstance(new_base, str):
            return
        cleaned = new_base.strip()
        if not cleaned or cleaned == args.instruction:
            return
        args.instruction = cleaned
        clear_manual_guidance()
        advisor_expires_at_unix = None
        if advisor_enabled:
            effective = advisor.update_base_instruction(cleaned)
            apply_instruction(effective)
        else:
            apply_instruction(cleaned)
        print(f"[Instruction] Updated task instruction: {cleaned}", flush=True)

    def apply_pending_guidance():
        nonlocal manual_guidance_text, manual_guidance_applied_at, manual_guidance_ttl
        nonlocal manual_guidance_expires_at_unix, manual_guidance_pending_note
        nonlocal manual_guidance_steps_since_note, manual_guidance_reminders_sent
        polled = _emit_hook(runtime_hooks, "poll_guidance")
        if polled is None:
            return
        raw_ttl = None
        if isinstance(polled, (tuple, list)) and len(polled) >= 2:
            raw_text, raw_ttl = polled[0], polled[1]
        elif isinstance(polled, str):
            raw_text = polled
        else:
            return
        cleaned = str(raw_text or "").strip()
        if not cleaned:
            had_active = bool(manual_guidance_text or (advisor_enabled and advisor.active_subgoal))
            clear_manual_guidance(reset_advisor_subgoal=True)
            apply_instruction(args.instruction)
            if had_active:
                print("[Guidance] Active guidance cleared; resuming main objective.", flush=True)
            return
        ttl = DEFAULT_USER_GUIDANCE_TTL_SECONDS
        if raw_ttl is not None:
            try:
                parsed_ttl = float(raw_ttl)
                if parsed_ttl > 0:
                    ttl = parsed_ttl
            except (TypeError, ValueError):
                pass
        # User real-time guidance supersedes any active cloud advisor sub-goal.
        clear_manual_guidance(reset_advisor_subgoal=True)
        now_mono = time.monotonic()
        manual_guidance_text = cleaned
        manual_guidance_applied_at = now_mono
        manual_guidance_ttl = ttl
        manual_guidance_expires_at_unix = round(time.time() + ttl, 3)
        manual_guidance_pending_note = _format_user_guidance_note(cleaned, language=lang, is_reminder=False)
        manual_guidance_steps_since_note = 0
        manual_guidance_reminders_sent = 0
        effective = compose_staged_instruction(args.instruction, cleaned, language=lang)
        apply_instruction(effective)
        print(f"[Guidance] Applied live user guidance ({ttl:g}s): {cleaned}", flush=True)

    def check_manual_guidance_expiry() -> bool:
        if (
            manual_guidance_text
            and manual_guidance_applied_at is not None
            and manual_guidance_ttl > 0
            and (time.monotonic() - manual_guidance_applied_at) >= manual_guidance_ttl
        ):
            clear_manual_guidance()
            apply_instruction(args.instruction)
            print("[Guidance] Live user guidance expired; resuming main objective.", flush=True)
            return True
        return False

    def consume_manual_guidance_note() -> tuple[str | None, bool]:
        nonlocal manual_guidance_pending_note, manual_guidance_steps_since_note, manual_guidance_reminders_sent
        if manual_guidance_pending_note:
            note = manual_guidance_pending_note
            manual_guidance_pending_note = None
            manual_guidance_steps_since_note = 0
            return note, True
        if manual_guidance_text:
            manual_guidance_steps_since_note += 1
            if (
                USER_GUIDANCE_REMINDER_INTERVAL_STEPS > 0
                and manual_guidance_steps_since_note >= USER_GUIDANCE_REMINDER_INTERVAL_STEPS
                and manual_guidance_reminders_sent < USER_GUIDANCE_MAX_REMINDERS
            ):
                manual_guidance_steps_since_note = 0
                manual_guidance_reminders_sent += 1
                return _format_user_guidance_note(manual_guidance_text, language=lang, is_reminder=True), True
        return None, False

    def flush_records():
        # Preserve observation order for history/video readers, including an
        # inference error received before the preceding action finishes.
        while records and records[0]["action_status"] not in {"queued", "executing"}:
            if records[0].get("context_recovery_status") in {"pending", "retrying"}:
                break
            record = records[0]
            action_index = (record["observation_index"]
                            if "action_started_elapsed_ms" in record else None)
            logger.submit(record, record["observation_index"] + 1, action_index)
            records.popleft()

    def submit_observation():
        nonlocal requests, requested_at, pending_advisor_log, pending_resume_note, advisor_expires_at_unix
        nonlocal wait_fresh_after_monotonic, wait_fresh_timeout, wait_fresh_min_wait, wait_fresh_change
        game._check_stop()
        apply_pending_base_instruction()
        apply_pending_guidance()
        check_manual_guidance_expiry()
        if wait_fresh_after_monotonic is not None:
            wait_fn = getattr(game, "wait_for_fresh_frame", None)
            if callable(wait_fn):
                try:
                    wait_fn(
                        wait_fresh_after_monotonic,
                        timeout=wait_fresh_timeout,
                        min_wait=wait_fresh_min_wait,
                        wait_for_change=wait_fresh_change,
                    )
                except TypeError:
                    wait_fn(wait_fresh_after_monotonic, timeout=wait_fresh_timeout)
            wait_fresh_after_monotonic = None
            wait_fresh_timeout = ui_move_timeout
            wait_fresh_min_wait = ui_move_min_wait
            wait_fresh_change = False
        obs, metadata = game.observe()
        _emit_hook(runtime_hooks, "on_frame", obs, metadata)
        if advisor_enabled:
            if advisor.observe_frame(obs):
                advisor_expires_at_unix = None
                if not manual_guidance_text:
                    apply_instruction(advisor.current_instruction)
                    print("[Advisor] Staged guidance expired after progress; resuming main objective.", flush=True)
        if continuity is not None:
            requested_at = time.monotonic()
        obs_meta = dict(metadata, request_queued_at_unix=time.time(), instruction=instruction)
        active_sg, active_sg_source, _ = active_subgoal_info()
        if active_sg:
            obs_meta["active_subgoal"] = active_sg
            obs_meta["subgoal_source"] = active_sg_source
        if pending_advisor_log is not None:
            obs_meta["advisor_event"] = pending_advisor_log
            pending_advisor_log = None
        observations[requests] = obs_meta
        if advisor_enabled:
            observation_frames[requests] = obs
        note_parts = []
        force_thinking = False
        if pending_resume_note:
            note_parts.append(pending_resume_note)
            pending_resume_note = None
            force_thinking = True
        manual_note, manual_force = consume_manual_guidance_note()
        if manual_note:
            note_parts.append(manual_note)
        if manual_force:
            force_thinking = True
        elif advisor_enabled and not manual_guidance_text:
            consume_note = getattr(advisor, "consume_user_note", None)
            if callable(consume_note):
                advisor_note, advisor_force = consume_note()
                if advisor_note:
                    note_parts.append(advisor_note)
                if advisor_force:
                    force_thinking = True
            else:
                advisor_note = advisor.pop_user_note()
                if advisor_note:
                    note_parts.append(advisor_note)
        note = "\n".join(note_parts) if note_parts else None
        future = inference_executor.submit(
            infer_action, model_client, obs,
            instruction, {"role": "system", "content": current_system_prompt},
            requests, process_frame, parse_output,
            user_note=note, force_thinking=force_thinking,
        )
        requests += 1
        return future

    MAX_CONSECUTIVE_ENV_RECOVERIES = 5
    consecutive_env_recoveries = 0

    def try_recover_env(exc: BaseException, phase: str) -> bool:
        nonlocal consecutive_env_recoveries, queued, pending_resume_note
        nonlocal await_fresh_frame_after_executing, wait_fresh_after_monotonic, await_fresh_frame_wait_change
        if isinstance(exc, KeyboardInterrupt):
            return False
        if consecutive_env_recoveries >= MAX_CONSECUTIVE_ENV_RECOVERIES:
            return False
        recover_fn = getattr(game, "recover_from_error", None)
        if not callable(recover_fn):
            return False
        if not recover_fn(exc):
            return False
        consecutive_env_recoveries += 1
        if queued is not None:
            _, qrec = queued
            qrec["action_status"] = "discarded"
            queued = None
        await_fresh_frame_after_executing = False
        await_fresh_frame_wait_change = False
        wait_fresh_after_monotonic = None
        pending_resume_note = resume_notice_text
        _emit_hook(runtime_hooks, "on_active_keys", sorted(getattr(game, "active_keys", ())))
        print(
            f"[Recovery {consecutive_env_recoveries}/{MAX_CONSECUTIVE_ENV_RECOVERIES}] "
            f"{phase.capitalize()} error ({type(exc).__name__}: {exc}) recovered; continuing session.",
            flush=True,
        )
        return True

    def collect_action(*, allow_recovery: bool = True):
        nonlocal consecutive_env_recoveries
        recovered = False
        try:
            executing.result()
        except BaseException as exc:
            active_record.update(action_status="interrupted",
                                 action_error=f"{type(exc).__name__}: {exc}")
            if allow_recovery and try_recover_env(exc, "action"):
                active_record["recovery_status"] = "recovered"
                recovered = True
            else:
                raise
        finally:
            active_record.update(active_timing)
            if "action_started_monotonic" in active_timing:
                active_record["action_started_elapsed_ms"] = (active_timing["action_started_monotonic"] - started) * 1000
            if "action_slices_finished_monotonic" in active_timing:
                active_record["action_slices_finished_elapsed_ms"] = (
                    active_timing["action_slices_finished_monotonic"] - started) * 1000
            if "action_finished_monotonic" in active_timing:
                active_record["action_finished_elapsed_ms"] = (active_timing["action_finished_monotonic"] - started) * 1000
        if recovered:
            return
        consecutive_env_recoveries = 0
        active_record.update(action_status="executed",
                             action_completed_at_unix=active_timing["action_finished_at_unix"],
                             action_completed_elapsed_ms=active_record["action_finished_elapsed_ms"])
        _emit_hook(runtime_hooks, "on_active_keys", sorted(getattr(game, "active_keys", ())))

    def collect_response(future):
        thought, action, record = future.result()
        received_at = record.get("response_received_monotonic")
        if received_at is None:
            received_at = record["inference_finished_monotonic"]
        record.update(observations.pop(record["observation_index"], {}))
        if latency is not None and action and "error" not in record:
            latency.observe(record.get("inference_latency_ms", 0.0) / 1000,
                            reasoning_emitted=record.get("reasoning_emitted", False))
        record.update(
            response_elapsed_ms=(received_at - started) * 1000,
            action_status="inference_error" if "error" in record else "empty_action",
        )
        obs_frame = observation_frames.pop(record["observation_index"], None)
        if advisor_enabled and "error" not in record:
            advisor.observe_step_result(thought, action, frame=obs_frame)
        records.append(record)
        _emit_hook(runtime_hooks, "on_step", record, action, sorted(getattr(game, "active_keys", ())))
        return thought, action, record

    prev_input_guard = getattr(game, "input_guard", None)
    try:
        model_client.reset()
        game.reset()
        create_guard = getattr(game, "create_takeover_guard", None)
        guard_ctx = (
            create_guard(user_mouse_pause_secs)
            if callable(create_guard)
            else UserMouseGuard(pause_seconds=user_mouse_pause_secs)
        )
        with guard_ctx as mouse_guard:
            game.input_guard = mouse_guard
            pause_event = getattr(game, "pause_event", None)

            def is_manual_paused() -> bool:
                return bool(pause_event is not None and pause_event.is_set())

            def is_any_paused() -> bool:
                return is_manual_paused() or mouse_guard.is_paused()

            manual_paused = False
            mouse_paused = False
            backend_paused = False
            while True:
                game._check_stop()
                logger.check()
                apply_pending_base_instruction()
                apply_pending_guidance()
                check_manual_guidance_expiry()
                manual_now = is_manual_paused()
                if manual_paused and not manual_now:
                    manual_paused = False
                    backend_paused = False
                    # Clear pre-resume mouse/keyboard activity (e.g. clicking WebUI Resume or Ctrl+F12)
                    # before refocusing and initializing cursor position so centering is not aborted.
                    mouse_guard.clear()
                    refocus = getattr(game, "refocus_game_window", None)
                    if callable(refocus):
                        refocus()
                    on_resume = getattr(game, "on_resume_from_pause", None)
                    if callable(on_resume):
                        on_resume()
                    pending_resume_note = resume_notice_text
                    if advisor_enabled:
                        advisor.reset_tracking()
                    _emit_hook(runtime_hooks, "on_pause_change", False, False)
                    print("[Resumed: Ctrl+F12] Refocused game window; resuming capture and control.", flush=True)
                mouse_now = (not manual_now) and mouse_guard.is_paused()
                if manual_now or mouse_now:
                    if manual_now and not manual_paused:
                        manual_paused = True
                        mouse_paused = False
                        _emit_hook(runtime_hooks, "on_pause_change", True, False)
                        print("[Paused: Ctrl+F12] Capture and control paused; releasing inputs. "
                              "Press Ctrl+F12 again to resume (Ctrl+C to stop).", flush=True)
                    elif mouse_now and not mouse_paused:
                        mouse_paused = True
                        _emit_hook(runtime_hooks, "on_pause_change", False, True)
                        pause_ms = int(round(user_mouse_pause_secs * 1000))
                        print(f"[Paused: user keyboard/mouse takeover ({pause_ms}ms idle wait)] "
                              "Suppressing AI inputs until user stops...", flush=True)
                    if executing is not None:
                        wait((executing,), timeout=0.3)
                        if executing.done():
                            collect_action()
                            executing = None
                            active_record = None
                            await_fresh_frame_after_executing = False
                            wait_fresh_after_monotonic = None
                    if executing is None:
                        game._execute_no_op_action()
                        _emit_hook(runtime_hooks, "on_active_keys", [])
                        if not backend_paused:
                            backend_paused = True
                            on_pause = getattr(game, "on_pause", None)
                            if callable(on_pause):
                                on_pause()
                    if queued is not None:
                        _, qrec = queued
                        qrec["action_status"] = "discarded"
                        queued = None
                    if pending is not None and pending.done():
                        _, _, prec = collect_response(pending)
                        prec["action_status"] = "discarded"
                        pending = None
                    flush_records()
                    game._wait(0.02)
                    continue
                elif mouse_paused:
                    mouse_paused = False
                    backend_paused = False
                    mouse_guard.clear()
                    refocus = getattr(game, "refocus_game_window", None)
                    if callable(refocus):
                        refocus()
                    on_resume = getattr(game, "on_resume_from_pause", None)
                    if callable(on_resume):
                        on_resume()
                    pending_resume_note = resume_notice_text
                    _emit_hook(runtime_hooks, "on_pause_change", False, False)
                    print("[Resumed] User keyboard/mouse idle; refocused game window and resuming AI control.", flush=True)

                if executing is not None and executing.done():
                    collect_action()
                    executing = None
                    active_record = None
                    if await_fresh_frame_after_executing:
                        wait_fresh_after_monotonic = time.monotonic()
                        wait_fresh_timeout = await_fresh_frame_timeout
                        wait_fresh_min_wait = await_fresh_frame_min_wait
                        wait_fresh_change = await_fresh_frame_wait_change
                        await_fresh_frame_after_executing = False
                        await_fresh_frame_wait_change = False

                if advisor_future is not None and advisor_future.done():
                    reason = advisor_trigger_reason or "unknown"
                    try:
                        advice = advisor_future.result()
                    except Exception as exc:
                        retry_backoff = advisor.mark_request_failed(reason)
                        pending_advisor_log = {
                            "trigger": reason,
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                            "retry_after_seconds": round(retry_backoff, 1),
                        }
                        if advisor_trigger_signals:
                            pending_advisor_log["matched_signals"] = list(advisor_trigger_signals)
                        print(f"[Advisor ({reason})] Request failed (retry in {retry_backoff:g}s): {exc}", flush=True)
                    else:
                        superseded_by_user = bool(
                            manual_guidance_text
                            and manual_guidance_applied_at is not None
                            and advisor_submitted_at is not None
                            and manual_guidance_applied_at >= advisor_submitted_at
                        )
                        if superseded_by_user:
                            pending_advisor_log = {
                                "trigger": reason,
                                "status": "superseded",
                                "latency_ms": advice.latency_ms,
                                "stuck": advice.stuck,
                                "diagnosis": advice.diagnosis,
                                "subgoal": advice.subgoal,
                                "resume_main_goal": advice.resume_main_goal,
                                "instruction_changed": False,
                            }
                            if advisor_trigger_signals:
                                pending_advisor_log["matched_signals"] = list(advisor_trigger_signals)
                            print(
                                f"[Advisor ({reason}, {advice.latency_ms:.0f}ms)] "
                                "Skipped applying stale advice because newer live user guidance is active.",
                                flush=True,
                            )
                        else:
                            if advice.subgoal:
                                clear_manual_guidance()
                                ttl_s = float(getattr(advisor.settings, "subgoal_ttl_seconds", 0.0) or 0.0)
                                advisor_expires_at_unix = round(time.time() + ttl_s, 3) if ttl_s > 0 else None
                            else:
                                advisor_expires_at_unix = None
                            changed, new_inst = advisor.apply_advice(advice)
                            if changed:
                                apply_instruction(new_inst)
                            elif advice.subgoal:
                                subgoal, source, expires_at = active_subgoal_info()
                                _emit_hook(runtime_hooks, "on_guidance_change", subgoal, source, expires_at)
                            pending_advisor_log = {
                                "trigger": reason,
                                "status": "applied",
                                "latency_ms": advice.latency_ms,
                                "stuck": advice.stuck,
                                "diagnosis": advice.diagnosis,
                                "subgoal": advice.subgoal,
                                "resume_main_goal": advice.resume_main_goal,
                                "instruction_changed": changed,
                            }
                            if advisor_trigger_signals:
                                pending_advisor_log["matched_signals"] = list(advisor_trigger_signals)
                            if advice.subgoal:
                                print(
                                    f"[Advisor ({reason}, {advice.latency_ms:.0f}ms)] "
                                    f"{advice.diagnosis or 'Stuck detected'} -> 阶段指引: {advice.subgoal}",
                                    flush=True,
                                )
                            else:
                                print(
                                    f"[Advisor ({reason}, {advice.latency_ms:.0f}ms)] "
                                    f"{advice.diagnosis or 'Progress OK'} -> 恢复主目标",
                                    flush=True,
                                )
                    finally:
                        if pending_advisor_log is not None:
                            _emit_hook(runtime_hooks, "on_advisor_event", dict(pending_advisor_log))
                        advisor_future = None
                        advisor_submitted_at = None
                        advisor_trigger_reason = None
                        advisor_trigger_signals = ()

                # Collect completed model inference BEFORE checking advisor triggers so that
                # if this thought triggers the advisor (with pause_while_waiting), its movement/camera
                # action is immediately discarded instead of executing and turning the camera away.
                if pending is not None and pending.done():
                    _, action, record = collect_response(pending)
                    pending = None
                    if advisor_future is not None and advisor.settings.pause_while_waiting:
                        record["action_status"] = "discarded"
                    elif "error" not in record and action:
                        invalid_actions = 0
                        retry.reset()
                        record["action_status"] = "queued"
                        queued = (action, record)
                    else:
                        invalid_output = ("error" not in record or
                                          (record.get("error_phase") == "parse"
                                           and record.get("retryable", False)))
                        if not record.get("retryable", True):
                            raise RuntimeError(f"Inference stopped for a non-retryable error: "
                                               f"{record.get('error', 'Model returned no action frames')}")
                        if invalid_output:
                            invalid_actions += 1
                            record["consecutive_invalid_actions"] = invalid_actions
                            if invalid_actions >= INVALID_ACTION_RESET_THRESHOLD:
                                recovery_record = record
                                record.update(context_recovery_status="pending",
                                              context_recovery_attempts=[])
                        record["retry_delay_seconds"] = retry.defer()
                        failure_kind = "invalid model action" if invalid_output else "inference request failed"
                        print(f"Observation {record['observation_index']}: {failure_kind}; "
                              f"discarding and retrying in {retry.delay:g}s: "
                              f"{record.get('error', 'Model returned no action frames')}", flush=True)

                if advisor_executor is not None and advisor_future is None:
                    manual_advisor = bool(advisor_event is not None and advisor_event.is_set())
                    reason = advisor.should_trigger(manual_requested=manual_advisor)
                    if reason is not None:
                        if manual_advisor and advisor_event is not None:
                            advisor_event.clear()
                        advisor.mark_triggered(reason)
                        advisor_trigger_signals = advisor.last_trigger_signals
                        images_b64, context_text = advisor.prepare_request(reason)
                        advisor_trigger_reason = reason
                        advisor_submitted_at = time.monotonic()
                        _emit_hook(runtime_hooks, "on_advisor_triggered", reason, advisor_trigger_signals)
                        advisor_future = advisor_executor.submit(
                            advisor.request_advice, images_b64, context_text,
                        )
                        signal_note = f": {', '.join(advisor_trigger_signals)}" if advisor_trigger_signals else ""
                        wait_note = " (pausing local actions while waiting)" if advisor.settings.pause_while_waiting else ""
                        print(
                            f"[Advisor] Triggered ({reason}{signal_note}); calling OpenAI Responses API "
                            f"({advisor.settings.model}, {len(images_b64)} frame(s)){wait_note}...",
                            flush=True,
                        )

                if advisor_future is not None and advisor.settings.pause_while_waiting:
                    if executing is None:
                        game._execute_no_op_action()
                        _emit_hook(runtime_hooks, "on_active_keys", [])
                    if queued is not None:
                        _, qrec = queued
                        qrec["action_status"] = "discarded"
                        queued = None
                    flush_records()
                    wait([f for f in (advisor_future, executing) if f is not None],
                         timeout=0.02, return_when=FIRST_COMPLETED)
                    continue

                defer_obs_for_ui_sync = (
                    ui_cursor_sync
                    and pending is None
                    and executing is None
                    and queued is not None
                    and recovery_record is None
                    and _should_sync_ui_action(game, queued[0])
                )
                if pending is None and executing is None and not defer_obs_for_ui_sync:
                    # An early reply waits for the current batch to finish. A late
                    # reply ends the idle wait immediately. In both cases sample
                    # NOW, before dispatching the returned action, not at reply
                    # arrival or batch completion if the other is still pending.
                    # Exception: when UI cursor closed-loop sync is enabled and a
                    # free-cursor UI move/click is queued, execute that action first
                    # so the next observation shows the updated cursor/UI state.
                    if (args.max_steps == 0 or requests < args.max_steps) and retry.remaining() == 0:
                        if recovery_record is not None:
                            # Both workers are idle; no request or action can race
                            # the server reset. Capture a new frame only afterwards.
                            game._execute_no_op_action()
                            attempt = {"started_at_unix": time.time()}
                            recovery_record["context_recovery_attempts"].append(attempt)
                            print("Repeated invalid actions; clearing model history and KV cache.", flush=True)
                            try:
                                model_client.reset_context()
                            except Exception as exc:
                                details = error_details(exc, "request")
                                attempt.update(error=str(exc), **details)
                                recovery_record["context_recovery_status"] = (
                                    "retrying" if details["retryable"] else "failed")
                                if not details["retryable"]:
                                    raise
                                retry.defer()
                                print(f"Model context reset failed; retrying in {retry.delay:g}s: {exc}", flush=True)
                            else:
                                recovery_record["context_recovery_status"] = "completed"
                                recovery_record = None
                                invalid_actions = 0
                                if manual_guidance_text:
                                    apply_instruction(
                                        compose_staged_instruction(args.instruction, manual_guidance_text, language=lang)
                                    )
                                elif advisor_enabled:
                                    advisor.reset_tracking()
                                    apply_instruction(advisor.current_instruction)
                                else:
                                    apply_instruction(args.instruction)
                                retry.reset()
                                print("Model context reset; capturing a new frame and continuing.", flush=True)
                            finally:
                                attempt["finished_at_unix"] = time.time()
                        if recovery_record is None:
                            try:
                                pending = submit_observation()
                            except Exception as exc:
                                if not try_recover_env(exc, "observation"):
                                    raise
                                retry.defer()

                if executing is None and queued is not None:
                    action, active_record = queued
                    queued = None
                    game._check_stop()
                    active_timing = {}
                    pre_click_delay_at = None
                    if defer_obs_for_ui_sync:
                        held_before = getattr(game, "active_keys", ())
                        action, reordered = _normalize_ui_click_batch(
                            action,
                            held_before,
                            hover_slices=ui_hover_slices,
                        )
                        active_record["ui_cursor_sync"] = True
                        if reordered:
                            active_record["ui_click_reordered"] = True
                        if ui_click_pre_delay > 0:
                            pause_idx = _find_ui_pre_click_pause_slice(action, held_before)
                            if pause_idx is not None:
                                pre_click_delay_at = (pause_idx, ui_click_pre_delay)
                        has_click_or_scroll = _batch_has_mouse_click_or_scroll(action)
                        await_fresh_frame_after_executing = True
                        await_fresh_frame_timeout = (
                            ui_click_timeout if has_click_or_scroll else ui_move_timeout
                        )
                        await_fresh_frame_min_wait = (
                            ui_click_min_wait if has_click_or_scroll else ui_move_min_wait
                        )
                        await_fresh_frame_wait_change = bool(
                            ui_click_wait_change and has_click_or_scroll
                        )
                    handoff = {} if latency is None else dict(continuity=continuity, next_requested_at=requested_at,
                                                             predicted_latency=latency.seconds)
                    executing = action_executor.submit(_execute_batch, game, action, active_timing,
                                                        args.handoff_release_keys, pending,
                                                        abort_wait=is_any_paused,
                                                        pre_click_delay_at=pre_click_delay_at, **handoff)
                    active_record["action_status"] = "executing"

                flush_records()
                futures = [future for future in (pending, executing, advisor_future) if future is not None]
                if futures:
                    # Future completion wakes this immediately; the timeout only
                    # bounds stop checks while both workers are still busy.
                    wait(futures, timeout=0.02, return_when=FIRST_COMPLETED)
                elif args.max_steps and requests >= args.max_steps:
                    break
                else:
                    # Only consecutive inference failures take this backoff path.
                    # A normal late response still hands off immediately.
                    game._wait(min(0.02, retry.remaining()))
    finally:
        if recovery_record is not None and recovery_record.get("context_recovery_status") in {"pending", "retrying"}:
            recovery_record["context_recovery_status"] = "cancelled"
        # Both workers share this event. Never release keys on the coordinator
        # while the action worker can still press them.
        game.stop_event.set()
        if advisor_future is not None:
            advisor_future.cancel()
        if advisor_executor is not None:
            advisor_executor.shutdown(wait=False, cancel_futures=True)
        if pending is not None:
            pending.cancel()
        action_executor.shutdown(wait=True, cancel_futures=True)
        game.input_guard = prev_input_guard
        if active_record is not None and active_record["action_status"] == "executing":
            # Stop can race with a successfully completed batch. Read its real
            # outcome after the input worker has drained instead of guessing.
            try:
                collect_action(allow_recovery=False)
            except BaseException:
                pass  # Status/error are logged; preserve the original exit.
        try:
            try:
                game._execute_no_op_action()
            finally:
                inference_executor.shutdown(wait=True, cancel_futures=True)
                if pending is not None and not pending.cancelled() and pending.exception() is None:
                    # Retain an already-completed late reply without executing it.
                    _, action, record = collect_response(pending)
                    if action and "error" not in record:
                        record["action_status"] = "discarded"
                elif pending is not None:
                    # An interrupted HTTP wait is still a requested step. Keep
                    # its identity and known times without inventing a reply.
                    index = requests - 1
                    record = cancelled_record(
                        model_client, index, observations.pop(index, {}),
                        cancelled=pending.cancelled())
                    records.append(record)
                for record in records:
                    if record["action_status"] == "queued":
                        record["action_status"] = "discarded"
                flush_records()
        finally:
            logger.close()


def main(argv=None):
    run_evaluation(run_loop, argv)


if __name__ == "__main__":
    main()
