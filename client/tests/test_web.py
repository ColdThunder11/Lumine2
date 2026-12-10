"""Tests for Web control console mode, hot instruction updates, and Windows elevation checks."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np
import requests

from lumine2_client.cli import parse_args
from lumine2_client.env.elevation import PrivilegeMismatchError, assert_privilege_for_pid
from lumine2_client.env.stop_hotkey import StopController
from lumine2_client.model.advisor import AdvisorAdvice, AdvisorCoordinator, AdvisorSettings
from lumine2_client.run import RuntimeHooks, run_loop
from lumine2_client.web.controller import (
    DEFAULT_HEALTH_MONITOR_INTERVAL,
    DEFAULT_SYSTEM_MONITOR_INTERVAL,
    WebSessionController,
    WebSessionError,
)
from lumine2_client.web.monitors import (
    ServerHealthMonitor,
    SystemMonitor,
    detect_wddm_vram_paging,
    parse_server_health,
)
from lumine2_client.web.server import LumineWebHTTPServer
from lumine2_client.web.telemetry import TelemetryHub


class FakeGameEnv:
    def __init__(self, stop_event, pause_event):
        self.stop_event = stop_event
        self.pause_event = pause_event
        self.action_duration = 0.005
        self.active_keys = set()
        self.closed = False
        self._frame_idx = 0

    def _check_stop(self):
        if self.stop_event.is_set():
            raise KeyboardInterrupt

    def _wait(self, seconds):
        if self.stop_event.wait(max(0.0, seconds)):
            raise KeyboardInterrupt

    def _check_realtime_input(self):
        self._check_stop()

    def _release_keys(self, keys):
        self.active_keys.difference_update(keys)

    def _execute_no_op_action(self):
        self.active_keys.clear()

    def reset(self):
        return np.zeros((64, 96, 3), dtype=np.uint8)

    def observe(self):
        self._check_stop()
        self._frame_idx += 1
        frame = np.full((64, 96, 3), min(255, self._frame_idx * 10), dtype=np.uint8)
        return frame, {"frame_id": self._frame_idx, "captured_at_unix": time.time()}

    def step(self, action, *, keep_inputs=None, on_slice=None, on_batch_complete=None):
        for sl in action:
            self._check_stop()
            _, keys = sl
            self.active_keys = set(keys)
            if on_slice is not None:
                on_slice(sl)
        if on_batch_complete is not None:
            on_batch_complete()
        if keep_inputs is None or not keep_inputs():
            self.active_keys.clear()

    def close(self):
        self.closed = True

    def continuity_focus(self):
        return 1

    def continuity_observation(self, visual_feedback):
        from lumine2_client.env.action_continuity import Observation

        return Observation(self._frame_idx, time.monotonic(), (self._frame_idx,) if visual_feedback else (), (64, 96))


class FakeModelClient:
    def __init__(self):
        self.mode = "reasoning"
        self.seen_system_prompts = []
        self.seen_user_notes = []
        self.seen_force_thinking = []
        self.last_reasoning_context = None
        self.last_request_timing = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def check_server_config(self, *, log_path):
        return {
            "reasoning": True,
            "force_thinking_steps": 15,
            "action_window_frames": 4,
            "max_len": 8192,
            "reasoning_history_rounds": 4,
        }

    def reset(self):
        pass

    def complete(self, messages, model=None, *, observation_index=None, force_thinking=False):
        self.seen_system_prompts.append(messages[0]["content"])
        user_content = messages[1]["content"] if len(messages) > 1 else []
        texts = [
            item.get("text", "")
            for item in (user_content if isinstance(user_content, list) else [])
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        self.seen_user_notes.append("\n".join(texts) if texts else None)
        self.seen_force_thinking.append(bool(force_thinking))
        self.last_request_timing = {
            "request_bytes": 12345,
            "response_bytes": 456,
            "server_timing": {
                "server_total_ms": 118.5,
                "preprocess_ms": 4.2,
                "prefill_ms": 88.1,
                "decode_ms": 24.3,
                "close_ms": 0.4,
                "gpu_wall_ms": 112.4,
                "prompt_tokens": 920,
                "completion_tokens": 18,
                "emitted_tokens": 18,
                "decode_steps": 6,
                "accept_rate": 3.0,
                "prefill_tok_s": 10442.7,
                "decode_tok_s": 740.7,
            },
        }
        return (
            "<|thought_start|>观察前方路径并前进<|thought_end|>"
            "<|action_start|>15 -5 0<|action_sep|>W<|action_sep|>W<|action_sep|>W"
            "<|action_sep|>W<|action_sep|>W<|action_sep|>W<|action_end|>"
        )


def _wait_until(predicate, timeout=5.0, interval=0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


class TestWebCliAndElevation(unittest.TestCase):
    def test_web_cli_defaults(self):
        args = parse_args(["--web"])
        self.assertTrue(args.web)
        self.assertEqual(args.web_host, "0.0.0.0")
        self.assertEqual(args.web_port, 8004)
        self.assertFalse(args.no_browser)

    def test_web_cli_invalid_port(self):
        with self.assertRaises(SystemExit):
            parse_args(["--web", "--web-port", "70000"])

    def test_elevation_mismatch_raises(self):
        with self.assertRaises(PrivilegeMismatchError) as ctx:
            assert_privilege_for_pid(
                1234,
                process_name="Endfield.exe",
                current_elevated_fn=lambda: False,
                pid_elevated_fn=lambda pid: True,
            )
        self.assertIn("管理员权限", str(ctx.exception))
        self.assertIn("Endfield.exe", str(ctx.exception))

    def test_elevation_passes_when_client_admin_or_game_standard(self):
        assert_privilege_for_pid(
            1234,
            process_name="Endfield.exe",
            current_elevated_fn=lambda: True,
            pid_elevated_fn=lambda pid: True,
        )
        assert_privilege_for_pid(
            1234,
            process_name="Endfield.exe",
            current_elevated_fn=lambda: False,
            pid_elevated_fn=lambda pid: False,
        )


class TestTelemetryAndMonitors(unittest.TestCase):
    def test_telemetry_step_metrics_and_frame_cache(self):
        hub = TelemetryHub()
        sub = hub.subscribe()
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        hub.update_frame(frame, {"frame_id": 1})
        seq1, jpg1 = hub.get_jpeg_frame()
        seq2, jpg2 = hub.get_jpeg_frame()
        self.assertEqual(seq1, seq2)
        self.assertIsNotNone(jpg1)
        self.assertEqual(jpg1, jpg2)
        self.assertTrue(jpg1.startswith(b"\xff\xd8"))

        action = [((10, -5, 0), ["w", "shift"]), ((5, 0, 1), ["w"])]
        record = {
            "observation_index": 0,
            "thought": "绕开障碍继续前进",
            "reasoning_emitted": True,
            "inference_latency_ms": 125.0,
            "transport_timing": {
                "request_bytes": 1000,
                "response_bytes": 200,
                "server_timing": {
                    "server_total_ms": 110.0,
                    "prefill_ms": 80.0,
                    "decode_ms": 25.0,
                    "gpu_wall_ms": 105.0,
                    "prompt_tokens": 900,
                    "completion_tokens": 20,
                    "accept_rate": 2.5,
                    "prefill_tok_s": 11250.0,
                    "decode_tok_s": 800.0,
                },
            },
        }
        hub.record_step(record, action, ["w"])
        ev_type, ev_data = sub.get(timeout=1.0)
        self.assertEqual(ev_type, "step")
        self.assertEqual(ev_data["action"]["total_dx"], 15)
        self.assertEqual(ev_data["action"]["total_dy"], -5)
        self.assertEqual(ev_data["action"]["total_wheel"], 1)
        self.assertEqual(ev_data["metric"]["prefill_ms"], 80.0)
        self.assertEqual(ev_data["metric"]["decode_tok_s"], 800.0)
        self.assertEqual(ev_data["metrics_summary"]["avg_prefill_ms"], 80.0)
        hub.unsubscribe(sub)

    def test_parse_server_health_and_system_monitor(self):
        parsed = parse_server_health(
            "http://127.0.0.1:8003/health",
            {
                "status": "ok",
                "engine": "sash",
                "busy": False,
                "reasoning": True,
                "gpu_name": "RTX 5090",
                "kv_seq": 2048,
                "max_len": 8192,
                "cached_turns": 5,
            },
            3.2,
        )
        self.assertTrue(parsed["reachable"])
        self.assertEqual(parsed["mode"], "reasoning")
        self.assertEqual(parsed["kv_util_pct"], 25.0)
        self.assertEqual(parsed["gpu_name"], "RTX 5090")

        hub = TelemetryHub()
        mon = SystemMonitor(hub, interval_seconds=5.0, process_name="NonExistentGame12345.exe")
        sample = mon.sample_once()
        self.assertIn("cpu_percent", sample)
        self.assertIn("client_elevated", sample)
        self.assertEqual(sample["interval_seconds"], 5.0)
        self.assertFalse(sample["game_process"]["running"])
        self.assertFalse(sample["game_process"]["privilege_mismatch"])
        self.assertIn("wddm_paging", sample)
        self.assertIn(sample["wddm_paging"]["level"], ("ok", "pressure", "paging"))

    def test_detect_wddm_vram_paging_levels_and_background_consumers(self):
        # 1. Normal operation with PINNED_EMBED_OFFLOAD + PINNED_VIT_OFFLOAD constant shared baseline -> OK (no false alarm)
        ok_res = detect_wddm_vram_paging(
            gpus=[{"index": 0, "memory_used_mb": 12200.0, "memory_total_mb": 16303.0, "memory_percent": 74.8}],
            server_proc={
                "local": True, "running": True, "pid": 100, "pids": [100],
                "vram_mb": 7700.0, "local_vram_mb": 7700.0, "shared_vram_mb": 1652.0,
            },
            game_proc={
                "running": True, "pid": 200, "pids": [200],
                "vram_mb": 4400.0, "local_vram_mb": 4400.0, "shared_vram_mb": 156.0,
            },
            server_shared_baseline_mb=1650.0,
        )
        self.assertFalse(ok_res["active"])
        self.assertEqual(ok_res["level"], "ok")
        self.assertEqual(ok_res["reasons"], [])

        # 2. High VRAM pressure (>=92.5% / <1024 MB free) without confirmed eviction -> pressure + top other consumers
        fake_names = {100: "python.exe", 200: "Endfield.exe", 300: "GameViewerServer.exe", 1092: "dwm.exe", 400: "chrome.exe"}
        pres_res = detect_wddm_vram_paging(
            gpus=[{"index": 0, "memory_used_mb": 15450.0, "memory_total_mb": 16303.0, "memory_percent": 94.8}],
            server_proc={
                "local": True, "running": True, "pid": 100, "pids": [100],
                "vram_mb": 7700.0, "local_vram_mb": 7700.0, "shared_vram_mb": 1660.0,
            },
            game_proc={
                "running": True, "pid": 200, "pids": [200],
                "vram_mb": 5600.0, "local_vram_mb": 5600.0, "shared_vram_mb": 180.0,
            },
            dedicated_by_pid={100: 7700.0, 200: 5600.0, 300: 1780.3, 1092: 69622.7, 400: 420.0},
            local_by_pid={100: 7700.0, 200: 5600.0, 1092: 1416.8},
            server_shared_baseline_mb=1650.0,
            process_name_fn=lambda pid: fake_names.get(pid),
        )
        self.assertTrue(pres_res["active"])
        self.assertEqual(pres_res["level"], "pressure")
        self.assertEqual([c["name"] for c in pres_res["top_other_consumers"]], ["GameViewerServer.exe", "chrome.exe"])

        # 3. Confirmed WDDM eviction (dedicated - local >= 128 MB) -> paging
        evict_res = detect_wddm_vram_paging(
            gpus=[{"index": 0, "memory_used_mb": 15600.0, "memory_total_mb": 16303.0, "memory_percent": 95.7}],
            server_proc={
                "local": True, "running": True, "pid": 100, "pids": [100],
                "vram_mb": 7700.0, "local_vram_mb": 7150.0, "shared_vram_mb": 2150.0,
            },
            game_proc={
                "running": True, "pid": 200, "pids": [200],
                "vram_mb": 5800.0, "local_vram_mb": 5800.0, "shared_vram_mb": 620.0,
            },
            server_shared_baseline_mb=1650.0,
        )
        self.assertTrue(evict_res["active"])
        self.assertEqual(evict_res["level"], "paging")
        self.assertEqual(evict_res["server_evicted_mb"], 550.0)
        self.assertEqual(evict_res["server_shared_delta_mb"], 500.0)
        self.assertGreaterEqual(len(evict_res["reasons"]), 3)

        # 4. UI HTML contains WDDM paging warning banner and handler
        ui_html = (Path(__file__).resolve().parents[1] / "lumine2_client" / "web" / "ui.html").read_text(encoding="utf-8")
        self.assertIn('id="wddmPagingBanner"', ui_html)
        self.assertIn("updateWddmPagingBanner", ui_html)
        self.assertIn("dismissWddmPagingBanner", ui_html)

    def test_monitor_default_intervals_and_wakeup(self):
        hub = TelemetryHub()
        sys_mon = SystemMonitor(hub)
        health_mon = ServerHealthMonitor(hub, model_api_url="http://127.0.0.1:8003/v1/chat/completions")
        self.assertGreaterEqual(sys_mon._interval, 4.0)
        self.assertGreaterEqual(health_mon._interval, 4.0)
        self.assertEqual(DEFAULT_SYSTEM_MONITOR_INTERVAL, 5.0)
        self.assertEqual(DEFAULT_HEALTH_MONITOR_INTERVAL, 5.0)

        # Changing target process wakes SystemMonitor immediately rather than waiting 5s.
        sys_mon._wake.clear()
        sys_mon.set_process_name("Endfield.exe")
        self.assertTrue(sys_mon._wake.is_set())
        health_mon.stop()


class TestHotInstructionAndAdvisor(unittest.TestCase):
    def test_advisor_update_base_instruction_clears_subgoal(self):
        settings = AdvisorSettings(enabled=True, model="gpt-5-mini")
        coord = AdvisorCoordinator(settings, base_instruction="初始目标", game_name="arknights_endfield_cn", client=mock.MagicMock())
        coord.apply_advice(AdvisorAdvice(stuck=True, diagnosis="卡墙", subgoal="向右绕行", resume_main_goal=False))
        self.assertIn("向右绕行", coord.current_instruction)
        updated = coord.update_base_instruction("前往下一个任务点")
        self.assertEqual(updated, "前往下一个任务点")
        self.assertIsNone(coord.active_subgoal)

    def test_run_loop_hot_updates_instruction(self):
        stop = StopController(get_key_state=lambda _: 0)
        game = FakeGameEnv(stop.event, stop.pause_event)
        model = FakeModelClient()
        args = parse_args(["--game", "arknights_endfield_cn", "--instruction", "初始任务", "--max-steps", "3"])
        args.handoff_release_keys = frozenset({"w"})
        args.action_profile = {}

        pending_update = {"value": None}
        step_seen = []

        def on_step(record, action, active_keys):
            step_seen.append(record["observation_index"])
            if len(step_seen) == 1:
                pending_update["value"] = "热更新后的新目标"

        def poll_instruction():
            val = pending_update["value"]
            pending_update["value"] = None
            return val

        hooks = RuntimeHooks(on_step=on_step, poll_instruction=poll_instruction)
        fout = io.StringIO()
        run_loop(
            game,
            model,
            args,
            fout,
            system_prompt="任务：初始任务",
            prompt_template="任务：<instruction>",
            reasoning_history_rounds=4,
            runtime_hooks=hooks,
        )
        self.assertGreaterEqual(len(model.seen_system_prompts), 2)
        self.assertIn("初始任务", model.seen_system_prompts[0])
        self.assertTrue(any("热更新后的新目标" in p for p in model.seen_system_prompts[1:]))

    def test_run_loop_live_user_guidance_without_advisor_and_ttl_expiry(self):
        stop = threading.Event()
        pause = threading.Event()
        game = FakeGameEnv(stop, pause)
        model = FakeModelClient()
        args = parse_args(["--game", "arknights_endfield_cn", "--max-steps", "4", "--user-mouse-pause-ms", "0"])
        args.instruction = "主线任务"
        args.handoff_release_keys = frozenset()

        pending_guidance = []
        guidance_events = []
        step_counter = {"n": 0}
        injected = {"done": False}

        def poll_guidance():
            return pending_guidance.pop(0) if pending_guidance else None

        def on_guidance_change(subgoal, source, expires_at):
            guidance_events.append((subgoal, source, expires_at))

        def on_step(record, action, keys):
            step_counter["n"] += 1
            if step_counter["n"] == 1 and not injected["done"]:
                injected["done"] = True
                pending_guidance.append(("先右转上楼梯", 0.08))
            elif step_counter["n"] == 2:
                # Let the short TTL expire before the next observation.
                time.sleep(0.11)

        hooks = RuntimeHooks(
            poll_guidance=poll_guidance,
            on_guidance_change=on_guidance_change,
            on_step=on_step,
        )
        fout = io.StringIO()
        run_loop(
            game,
            model,
            args,
            fout,
            system_prompt="任务：主线任务",
            prompt_template="任务：<instruction>",
            reasoning_history_rounds=4,
            advisor=None,
            runtime_hooks=hooks,
        )
        self.assertEqual(len(model.seen_system_prompts), 4)
        self.assertEqual(model.seen_system_prompts[0], "任务：主线任务")
        # Step 2 (index 1) must have received the staged live user guidance + immediate force_thinking note.
        guided_indices = [
            i for i, prompt in enumerate(model.seen_system_prompts)
            if "先右转上楼梯" in prompt and "主线任务" in prompt
        ]
        self.assertTrue(guided_indices)
        first_guided = guided_indices[0]
        self.assertIsNotNone(model.seen_user_notes[first_guided])
        self.assertIn("最新用户实时引导：先右转上楼梯", model.seen_user_notes[first_guided])
        self.assertTrue(model.seen_force_thinking[first_guided])
        # After TTL expiration, the final step must have reverted cleanly to the base main objective.
        self.assertEqual(model.seen_system_prompts[-1], "任务：主线任务")
        # Guidance change events must record activation ("user") and expiration (None).
        self.assertTrue(any(sg == "先右转上楼梯" and src == "user" and isinstance(exp, float) for sg, src, exp in guidance_events))
        self.assertEqual(guidance_events[-1], (None, None, None))


class TestWebServerEndToEnd(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.log_path = Path(self._tmpdir.name) / "web_test.jsonl"
        self.fake_model = FakeModelClient()
        self.base_args = parse_args([
            "--web", "--no-browser", "--start-delay", "0", "--user-mouse-pause-ms", "0",
            "--execution-data-path", str(self.log_path),
        ])
        self.privilege_should_fail = False

        def priv_check(process_name):
            if self.privilege_should_fail:
                raise PrivilegeMismatchError(f"权限不匹配: {process_name} 需要管理员权限")

        self.controller = WebSessionController(
            self.base_args,
            run_loop,
            start_monitors=False,
            env_factory=lambda sargs, stop: FakeGameEnv(stop.event, stop.pause_event),
            model_client_factory=lambda url: self.fake_model,
            stop_factory=lambda: StopController(get_key_state=lambda _: 0),
            privilege_check_fn=priv_check,
        )
        self.server = LumineWebHTTPServer(("127.0.0.1", 0), self.controller)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.controller.shutdown()
        self.thread.join(timeout=2.0)
        self._tmpdir.cleanup()

    def test_bootstrap_and_html_ui(self):
        r_html = requests.get(f"{self.base_url}/", timeout=3)
        self.assertEqual(r_html.status_code, 200)
        self.assertIn("Lumine 2 控制台", r_html.text)
        self.assertNotIn("privCmdVal", r_html.text)
        self.assertIn("privBanner", r_html.text)
        mission_idx = r_html.text.index("游戏启动与任务目标")
        feed_idx = r_html.text.index("实时画面与输入遥测")
        telemetry_idx = r_html.text.index("本机性能与进程状态")
        self.assertLess(mission_idx, feed_idx)
        self.assertLess(mission_idx, telemetry_idx)

        r_boot = requests.get(f"{self.base_url}/api/bootstrap", timeout=3)
        self.assertEqual(r_boot.status_code, 200)
        data = r_boot.json()
        game_names = [g["name"] for g in data["games"]]
        self.assertIn("arknights_endfield_cn", game_names)
        self.assertEqual(data["state"]["status"], "idle")

    def test_privilege_mismatch_returns_403(self):
        self.privilege_should_fail = True
        r = requests.post(
            f"{self.base_url}/api/session/start",
            json={
                "game": "arknights_endfield_cn",
                "instruction": "推进主线",
                "process_name": "Endfield.exe",
                "start_delay": 0,
            },
            timeout=3,
        )
        self.assertEqual(r.status_code, 403)
        self.assertIn("管理员权限", r.json()["error"])

    def test_session_lifecycle_hot_instruction_frame_and_sse(self):
        r_start = requests.post(
            f"{self.base_url}/api/session/start",
            json={
                "game": "arknights_endfield_cn",
                "instruction": "初始探索任务",
                "process_name": "Endfield.exe",
                "input_method": "sendinput",
                "capture_method": "monitor",
                "start_delay": 0,
                "advisor_enabled": False,
            },
            timeout=3,
        )
        self.assertEqual(r_start.status_code, 200)

        self.assertTrue(_wait_until(lambda: self.controller.hub.snapshot()["state"]["step_count"] >= 2, timeout=5.0))

        # Verify JPEG frame endpoint works while running.
        r_jpg = requests.get(f"{self.base_url}/api/frame.jpg", timeout=3)
        self.assertEqual(r_jpg.status_code, 200)
        self.assertTrue(r_jpg.content.startswith(b"\xff\xd8"))

        # Verify hot instruction update works without stopping.
        r_inst = requests.post(
            f"{self.base_url}/api/session/instruction",
            json={"instruction": "改为寻找附近宝箱"},
            timeout=3,
        )
        self.assertEqual(r_inst.status_code, 200)
        self.assertTrue(
            _wait_until(lambda: any("改为寻找附近宝箱" in p for p in self.fake_model.seen_system_prompts), timeout=4.0)
        )

        # Verify advisor trigger returns 400 when advisor is disabled.
        r_adv = requests.post(f"{self.base_url}/api/advisor/trigger", json={}, timeout=3)
        self.assertEqual(r_adv.status_code, 400)

        # Verify pause & resume.
        r_pause = requests.post(f"{self.base_url}/api/session/pause", json={}, timeout=3)
        self.assertEqual(r_pause.status_code, 200)
        self.assertTrue(_wait_until(lambda: self.controller.hub.snapshot()["state"]["status"] == "paused", timeout=3.0))

        r_resume = requests.post(f"{self.base_url}/api/session/resume", json={}, timeout=3)
        self.assertEqual(r_resume.status_code, 200)
        self.assertTrue(_wait_until(lambda: self.controller.hub.snapshot()["state"]["status"] == "running", timeout=3.0))

        # Verify SSE delivers snapshot event.
        with requests.get(f"{self.base_url}/api/events", stream=True, timeout=3) as sse_resp:
            self.assertEqual(sse_resp.status_code, 200)
            lines = []
            for raw_line in sse_resp.iter_lines(decode_unicode=True):
                if raw_line:
                    lines.append(raw_line)
                if len(lines) >= 2:
                    break
            self.assertEqual(lines[0], "event: snapshot")
            snap_obj = json.loads(lines[1].removeprefix("data: "))
            self.assertGreaterEqual(snap_obj["state"]["step_count"], 2)
            self.assertEqual(snap_obj["latest_action"]["total_dx"], 15)
            self.assertEqual(snap_obj["latest_action"]["total_dy"], -5)
            self.assertIn("w", snap_obj["latest_action"]["all_keys"])
            self.assertEqual(snap_obj["metrics_summary"]["avg_prefill_ms"], 88.1)
            self.assertEqual(snap_obj["metrics_summary"]["avg_decode_tok_s"], 740.7)

        # Verify stop returns cleanly to idle and REST responses set Connection: close.
        r_stop = requests.post(f"{self.base_url}/api/session/stop", json={}, timeout=3)
        self.assertEqual(r_stop.status_code, 200)
        self.assertEqual(r_stop.headers.get("Connection", "").lower(), "close")
        self.assertTrue(_wait_until(lambda: self.controller.hub.snapshot()["state"]["status"] == "idle", timeout=5.0))

    def test_advisor_pending_state_and_ui_banner(self):
        hub = self.controller.hub
        hub.record_advisor_triggered("puzzle_task", ("寻找打开大门", "发光图案"))
        st = hub.snapshot()["state"]
        self.assertTrue(st["advisor_busy"])
        self.assertIsNotNone(st["advisor_started_at"])
        self.assertEqual(st["advisor_trigger_reason"], "puzzle_task")
        self.assertEqual(st["advisor_trigger_signals"], ["寻找打开大门", "发光图案"])

        hub.record_advisor_event({"status": "applied", "trigger": "puzzle_task", "subgoal": "按顺序交互"})
        st2 = hub.snapshot()["state"]
        self.assertFalse(st2["advisor_busy"])
        self.assertIsNone(st2["advisor_started_at"])
        self.assertIsNone(st2["advisor_trigger_reason"])
        self.assertEqual(st2["advisor_trigger_signals"], [])

        r_html = requests.get(f"{self.base_url}/", timeout=3)
        self.assertEqual(r_html.status_code, 200)
        self.assertIn("advisorPendingBanner", r_html.text)
        self.assertIn("正在向大模型寻求建议", r_html.text)

    def test_last_session_persists_and_restores_across_restart(self):
        state_file = Path(self._tmpdir.name) / ".last_session.json"
        base_args = parse_args(["--web", "--no-browser"])
        base_args.execution_data_path = Path(self._tmpdir.name) / "persist.jsonl"

        ctrl1 = WebSessionController(
            base_args,
            run_loop,
            start_monitors=False,
            env_factory=lambda s_args, stop: FakeGameEnv(stop.event, stop.pause_event),
            model_client_factory=lambda url: FakeModelClient(),
            stop_factory=lambda: StopController(get_key_state=lambda _: 0),
            privilege_check_fn=lambda proc_name: None,
            state_file=state_file,
        )
        try:
            ctrl1.start_session({
                "game": "arknights_endfield_cn",
                "instruction": "去采矿点收集源石",
                "platform": "browser",
                "input_method": "cdp",
                "capture_method": "cdp_video",
                "frame_size": "960x540",
                "start_delay": 1.5,
                "ui_cursor_sync": False,
                "advisor_enabled": False,
                "platform_options": {"browser": {"cdp_url": "http://127.0.0.1:9333", "target_id": "TAB_ABC"}},
            })
            self.assertTrue(_wait_until(lambda: ctrl1.hub.snapshot()["state"]["step_count"] >= 1, timeout=4.0))
            ctrl1.update_instruction("热更新后的长期目标")
            ctrl1.stop_session()
            self.assertTrue(_wait_until(lambda: ctrl1.hub.snapshot()["state"]["status"] == "idle", timeout=4.0))
        finally:
            ctrl1.shutdown()

        self.assertTrue(state_file.is_file())

        # Simulate client restart with a brand-new controller pointing at the same state_file.
        ctrl2 = WebSessionController(
            parse_args(["--web", "--no-browser"]),
            run_loop,
            start_monitors=False,
            state_file=state_file,
        )
        try:
            boot = ctrl2.get_bootstrap_payload()
            last = boot["last_session"]
            self.assertIsNotNone(last)
            self.assertEqual(last["game"], "arknights_endfield_cn")
            self.assertEqual(last["instruction"], "热更新后的长期目标")
            self.assertEqual(last["platform"], "browser")
            self.assertEqual(last["input_method"], "cdp")
            self.assertEqual(last["capture_method"], "cdp_video")
            self.assertEqual(last["frame_size"], "960x540")
            self.assertEqual(last["start_delay"], 1.5)
            self.assertFalse(last["ui_cursor_sync"])
            self.assertEqual(last["browser_cdp_url"], "http://127.0.0.1:9333")
            self.assertEqual(last["browser_target_id"], "TAB_ABC")
            self.assertEqual(boot["defaults"]["platform"], "browser")
            self.assertEqual(boot["defaults"]["frame_size"], "960x540")
            self.assertEqual(ctrl2.system_monitor._platform, "browser")
            self.assertEqual(ctrl2.system_monitor._browser_cdp_url, "http://127.0.0.1:9333")
        finally:
            ctrl2.shutdown()

        # Corrupt JSON must not break startup.
        state_file.write_text("{corrupt json", encoding="utf-8")
        ctrl3 = WebSessionController(
            parse_args(["--web", "--no-browser"]),
            run_loop,
            start_monitors=False,
            state_file=state_file,
        )
        try:
            self.assertIsNone(ctrl3.get_bootstrap_payload()["last_session"])
        finally:
            ctrl3.shutdown()

    def test_webui_advisor_config_validation_and_persistence_without_key_leak(self):
        state_file = Path(self._tmpdir.name) / ".last_session_advisor.json"
        base_args = parse_args(["--web", "--no-browser"])
        ctrl = WebSessionController(
            base_args,
            run_loop,
            start_monitors=False,
            env_factory=lambda s_args, stop: FakeGameEnv(stop.event, stop.pause_event),
            model_client_factory=lambda url: FakeModelClient(),
            stop_factory=lambda: StopController(get_key_state=lambda _: 0),
            privilege_check_fn=lambda proc_name: None,
            state_file=state_file,
        )
        try:
            # Missing model / key for remote URL must fail validation when enabling.
            with self.assertRaises(WebSessionError) as cm:
                ctrl._build_session_args({
                    "game": "arknights_endfield_cn",
                    "instruction": "test",
                    "advisor_enabled": True,
                    "advisor_api_url": "https://api.example.com/v1",
                    "advisor_model": "",
                    "advisor_clear_api_key": True,
                })
            self.assertEqual(cm.exception.status_code, 400)
            self.assertIn("模型名", str(cm.exception))
            self.assertIn("API Key", str(cm.exception))

            # Loopback URL allows enabling without API key.
            s_local = ctrl._build_session_args({
                "game": "arknights_endfield_cn",
                "instruction": "test",
                "advisor_enabled": True,
                "advisor_api_url": "http://127.0.0.1:9001/v1",
                "advisor_model": "local-vlm",
                "advisor_clear_api_key": True,
            })
            self.assertTrue(s_local.advisor.enabled)
            self.assertEqual(s_local.advisor.api_url, "http://127.0.0.1:9001/v1/responses")
            self.assertEqual(s_local.advisor.model, "local-vlm")

            # Full remote config saves and restores without exposing plaintext key in bootstrap.
            s_remote = ctrl._build_session_args({
                "game": "arknights_endfield_cn",
                "instruction": "test",
                "advisor_enabled": True,
                "advisor_api_url": "https://api.example.com/v1",
                "advisor_model": "gpt-5.4",
                "advisor_api_key": "sk-secret-test-key",
                "advisor_reasoning_effort": "low",
            })
            self.assertTrue(s_remote.advisor.enabled)
            self.assertEqual(s_remote.advisor.api_key, "sk-secret-test-key")
            self.assertEqual(s_remote.advisor.reasoning_effort, "low")
            ctrl._save_last_session(ctrl._extract_last_session_record(s_remote))
        finally:
            ctrl.shutdown()

        # Reload in a new controller: bootstrap exposes advisor_has_api_key=True, never the raw key.
        ctrl2 = WebSessionController(
            parse_args(["--web", "--no-browser"]),
            run_loop,
            start_monitors=False,
            state_file=state_file,
        )
        try:
            boot = ctrl2.get_bootstrap_payload()
            self.assertTrue(boot["defaults"]["advisor_has_api_key"])
            self.assertEqual(boot["defaults"]["advisor_model"], "gpt-5.4")
            self.assertEqual(boot["defaults"]["advisor_api_url"], "https://api.example.com/v1/responses")
            self.assertEqual(boot["defaults"]["advisor_reasoning_effort"], "low")
            self.assertNotIn("sk-secret-test-key", json.dumps(boot))

            # Starting again without re-typing advisor_api_key reuses saved key cleanly.
            s_reuse = ctrl2._build_session_args({
                "game": "arknights_endfield_cn",
                "instruction": "test",
                "advisor_enabled": True,
                "advisor_api_url": "https://api.example.com/v1/responses",
                "advisor_model": "gpt-5.4",
            })
            self.assertTrue(s_reuse.advisor.enabled)
            self.assertEqual(s_reuse.advisor.api_key, "sk-secret-test-key")
        finally:
            ctrl2.shutdown()

    def test_web_live_guidance_endpoints_validation_set_and_clear(self):
        # UI must expose the real-time guidance controls & clearable banner.
        r_html = requests.get(f"{self.base_url}/", timeout=3)
        self.assertEqual(r_html.status_code, 200)
        for elem_id in ("guidanceInput", "guidanceTtlSelect", "sendGuidanceBtn", "clearSubgoalBtn", "subgoalBannerFlag"):
            self.assertIn(elem_id, r_html.text)

        # Idle session rejects guidance submission.
        r_idle = requests.post(
            f"{self.base_url}/api/session/guidance",
            json={"guidance": "向右转", "ttl_seconds": 120},
            timeout=3,
        )
        self.assertEqual(r_idle.status_code, 409)

        # Start session without Cloud Advisor enabled.
        r_start = requests.post(
            f"{self.base_url}/api/session/start",
            json={
                "game": "arknights_endfield_cn",
                "instruction": "长期主线任务",
                "process_name": "Endfield.exe",
                "input_method": "sendinput",
                "capture_method": "monitor",
                "frame_size": "640x360",
                "start_delay": 0,
                "advisor_enabled": False,
            },
            timeout=3,
        )
        self.assertEqual(r_start.status_code, 200)
        self.assertTrue(_wait_until(lambda: len(self.fake_model.seen_system_prompts) >= 1, timeout=4.0))

        # Validation checks.
        self.assertEqual(
            requests.post(f"{self.base_url}/api/session/guidance", json={"guidance": "   "}, timeout=3).status_code,
            400,
        )
        self.assertEqual(
            requests.post(
                f"{self.base_url}/api/session/guidance",
                json={"guidance": "向右走", "ttl_seconds": 5},
                timeout=3,
            ).status_code,
            400,
        )
        self.assertEqual(
            requests.post(
                f"{self.base_url}/api/session/guidance",
                json={"guidance": "向右走", "ttl_seconds": 999},
                timeout=3,
            ).status_code,
            400,
        )

        # Send valid real-time guidance with 180s TTL.
        before = time.time()
        r_guide = requests.post(
            f"{self.base_url}/api/session/guidance",
            json={"guidance": "先向右走跳过小怪", "ttl_seconds": 180},
            timeout=3,
        )
        self.assertEqual(r_guide.status_code, 200)
        st = r_guide.json()["state"]
        self.assertEqual(st["base_instruction"], "长期主线任务")
        self.assertEqual(st["active_subgoal"], "先向右走跳过小怪")
        self.assertEqual(st["subgoal_source"], "user")
        self.assertIn("长期主线任务", st["effective_instruction"])
        self.assertIn("先向右走跳过小怪", st["effective_instruction"])
        self.assertGreaterEqual(st["subgoal_expires_at"], before + 170)

        self.assertTrue(
            _wait_until(
                lambda: any("先向右走跳过小怪" in p for p in self.fake_model.seen_system_prompts),
                timeout=4.0,
            )
        )
        self.assertTrue(
            any(
                note and "最新用户实时引导：先向右走跳过小怪" in note
                for note in self.fake_model.seen_user_notes
            )
        )

        # Clear guidance and verify restoration of base_instruction.
        seen_before_clear = len(self.fake_model.seen_system_prompts)
        r_clear = requests.post(f"{self.base_url}/api/session/guidance/clear", json={}, timeout=3)
        self.assertEqual(r_clear.status_code, 200)
        st_cleared = r_clear.json()["state"]
        self.assertIsNone(st_cleared["active_subgoal"])
        self.assertIsNone(st_cleared["subgoal_source"])
        self.assertIsNone(st_cleared["subgoal_expires_at"])
        self.assertEqual(st_cleared["effective_instruction"], "长期主线任务")

        self.assertTrue(
            _wait_until(
                lambda: any(
                    "先向右走跳过小怪" not in p
                    for p in self.fake_model.seen_system_prompts[seen_before_clear:]
                ),
                timeout=4.0,
            )
        )

        # Stop cleanly.
        r_stop = requests.post(f"{self.base_url}/api/session/stop", json={}, timeout=3)
        self.assertEqual(r_stop.status_code, 200)
        self.assertTrue(
            _wait_until(
                lambda: requests.get(f"{self.base_url}/api/state", timeout=2).json()["state"]["status"] == "idle",
                timeout=4.0,
            )
        )


if __name__ == "__main__":
    unittest.main()
