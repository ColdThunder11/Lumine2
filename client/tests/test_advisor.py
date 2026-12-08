"""Unit tests for the OpenAI Responses API cloud advisor and staged instruction updates."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

from lumine2_client import cli, config
from lumine2_client.env.stop_hotkey import StopController, VK_CONTROL, VK_F11
from lumine2_client.model.advisor import (
    AdvisorAdvice,
    AdvisorCoordinator,
    AdvisorSettings,
    ResponsesAdvisorClient,
    compose_staged_instruction,
    match_impasse_signals,
    match_uncertainty_signals,
    normalize_responses_endpoint,
)
from lumine2_client.run import run_loop


class ResponsesEndpointAndSettingsTests(unittest.TestCase):
    def test_normalize_responses_endpoint_variants(self):
        self.assertEqual(
            normalize_responses_endpoint("https://api.openai.com"),
            "https://api.openai.com/v1/responses",
        )
        self.assertEqual(
            normalize_responses_endpoint("https://api.openai.com/v1/"),
            "https://api.openai.com/v1/responses",
        )
        self.assertEqual(
            normalize_responses_endpoint("https://proxy.example.com/openai/v1/responses"),
            "https://proxy.example.com/openai/v1/responses",
        )
        for bad in ("", "ftp://example.com", "https://user:pass@example.com/v1", "https://example.com?a=1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_responses_endpoint(bad)

    def test_config_env_and_cli_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg_path = Path(directory) / "config.json"
            cfg_path.write_text(json.dumps({
                "default_instruction": "推进主线",
                "default_handoff_release_keys": ["W"],
                "advisor": {
                    "api_url": "https://gateway.example.com/v1",
                    "model": "gpt-4.1-mini",
                    "thought_repeat_threshold": 4,
                    "reasoning_effort": "low",
                },
                "games": {
                    "neverness_to_everness_cn": {
                        "advisor": {
                            "model": "gpt-4.1",
                            "cooldown_seconds": 15,
                            "uncertainty_threshold": 3,
                            "difficulty_threshold": 4,
                        }
                    }
                },
            }), encoding="utf-8")

            games = cli.list_games()
            with patch.dict("os.environ", {"ADVISOR_API_KEY": "sk-test-env"}, clear=False):
                args = cli.parse_args(["--game", "neverness_to_everness_cn", "--config", str(cfg_path)])
                config.apply_config(args, games)
                self.assertTrue(args.advisor.enabled)
                self.assertEqual(args.advisor.model, "gpt-4.1")
                self.assertEqual(args.advisor.api_key, "sk-test-env")
                self.assertEqual(args.advisor.cooldown_seconds, 15.0)
                self.assertEqual(args.advisor.uncertainty_threshold, 3)
                self.assertEqual(args.advisor.difficulty_threshold, 4)

                args_cli = cli.parse_args([
                    "--game", "neverness_to_everness_cn",
                    "--config", str(cfg_path),
                    "--advisor-api-url", "https://cli.example.com",
                    "--advisor-model", "gpt-5",
                    "--advisor-thought-repeat", "5",
                    "--advisor-uncertainty-threshold", "1",
                    "--advisor-difficulty-threshold", "2",
                    "--advisor-pause-while-waiting",
                ])
                config.apply_config(args_cli, games)
                self.assertEqual(args_cli.advisor.api_url, "https://cli.example.com/v1/responses")
                self.assertEqual(args_cli.advisor.model, "gpt-5")
                self.assertEqual(args_cli.advisor.thought_repeat_threshold, 5)
                self.assertEqual(args_cli.advisor.uncertainty_threshold, 1)
                self.assertEqual(args_cli.advisor.difficulty_threshold, 2)
                self.assertTrue(args_cli.advisor.pause_while_waiting)

    def test_resolve_auto_enables_from_env_and_respects_explicit_disable(self):
        resolved = AdvisorSettings.resolve(
            None,
            environ={"ADVISOR_MODEL": "gpt-4.1", "ADVISOR_API_URL": "https://api.example.com", "OPENAI_API_KEY": "k"},
        )
        self.assertTrue(resolved.enabled)
        self.assertEqual(resolved.model, "gpt-4.1")
        self.assertEqual(resolved.api_url, "https://api.example.com/v1/responses")
        self.assertEqual(resolved.api_key, "k")

        disabled_cfg = AdvisorSettings.read({"enabled": False, "model": "gpt-4.1"})
        resolved_disabled = AdvisorSettings.resolve(disabled_cfg, environ={"ADVISOR_MODEL": "gpt-4.1"})
        self.assertFalse(resolved_disabled.enabled)


class ResponsesAdvisorClientTests(unittest.TestCase):
    def test_payload_and_response_parsing_with_schema_fallback(self):
        settings = AdvisorSettings(
            enabled=True,
            api_url="https://api.openai.com/v1/responses",
            model="gpt-5",
            api_key="sk-secret",
            reasoning_effort="low",
        )
        client = ResponsesAdvisorClient(settings)
        self.addCleanup(client.close)

        sent_payloads = []

        def fake_post(payload):
            sent_payloads.append(payload)
            if len(sent_payloads) == 1:
                # Simulate a third-party gateway rejecting strict json_schema with HTTP 400.
                return type("Resp", (), {"status_code": 400, "text": "unsupported text.format", "content": b""})()
            body = {
                "id": "resp_123",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps({
                                    "stuck": True,
                                    "diagnosis": "角色对着电梯门正中站立，未对准右侧呼叫开关",
                                    "subgoal": "向右平移贴近电梯右侧墙面，对准呼叫开关出现F提示后按F开门",
                                    "resume_main_goal": False,
                                }, ensure_ascii=False),
                            }
                        ],
                    }
                ],
            }
            return type("Resp", (), {"status_code": 200, "text": "", "content": json.dumps(body).encode("utf-8")})()

        with patch.object(client, "_post", side_effect=fake_post):
            advice = client.advise(images_b64=["AAAA", "BBBB"], context_text="测试上下文", language="zh")

        self.assertEqual(len(sent_payloads), 2)
        first, second = sent_payloads
        self.assertEqual(first["model"], "gpt-5")
        self.assertEqual(first["reasoning"], {"effort": "low"})
        self.assertEqual(first["text"]["format"]["type"], "json_schema")
        self.assertEqual(first["input"][0]["content"][0]["type"], "input_text")
        self.assertEqual(first["input"][0]["content"][1]["type"], "input_image")
        self.assertTrue(first["input"][0]["content"][1]["image_url"].startswith("data:image/jpeg;base64,"))
        self.assertNotIn("text", second)

        self.assertTrue(advice.stuck)
        self.assertIn("呼叫开关", advice.subgoal)
        self.assertFalse(advice.resume_main_goal)


class AdvisorCoordinatorTests(unittest.TestCase):
    def _make_coordinator(self, **overrides):
        now = [100.0]
        params = {
            "enabled": True,
            "model": "gpt-4.1",
            "cooldown_seconds": 20.0,
            "frame_sample_interval_seconds": 3.0,
            "max_images": 3,
            "thought_repeat_threshold": 3,
            "subgoal_ttl_seconds": 15.0,
        }
        params.update(overrides)
        settings = AdvisorSettings(**params)
        fake_client = type("FakeClient", (), {"close": lambda self: None})()
        coord = AdvisorCoordinator(
            settings,
            base_instruction="推进游戏主线剧情",
            game_name="neverness_to_everness_cn",
            language="zh",
            client=fake_client,
            clock=lambda: now[0],
        )
        return coord, now

    def test_still_frames_do_not_auto_trigger_only_manual_or_repeated_thoughts(self):
        coord, now = self._make_coordinator()
        still_frame = np.full((360, 640, 3), 80, dtype=np.uint8)
        coord.observe_frame(still_frame)
        self.assertIsNone(coord.should_trigger())

        # Even after a long static period, visual stagnation alone never triggers the advisor.
        now[0] += 60.0
        coord.observe_frame(still_frame)
        self.assertIsNone(coord.should_trigger())

        # Manual Ctrl+F11 triggers immediately and snapshots keyframes.
        self.assertEqual(coord.should_trigger(manual_requested=True), "manual_hotkey")
        images, text = coord.prepare_request("manual_hotkey")
        self.assertLessEqual(len(images), 3)
        self.assertGreaterEqual(len(images), 2)
        self.assertIn("推进游戏主线剧情", text)

        coord.mark_triggered()
        # Cooldown blocks automatic repeated-thought triggers, but manual hotkey overrides cooldown.
        for _ in range(3):
            coord.observe_step_result("电梯门前没有交互提示，我准备按F尝试交互。", [((0, 0, 0), ["f"])])
        self.assertIsNone(coord.should_trigger())
        self.assertEqual(coord.should_trigger(manual_requested=True), "manual_hotkey")
        now[0] += 21.0
        self.assertEqual(coord.should_trigger(), "repeated_thought")

    def test_repeated_thought_triggers_and_subgoal_expires_after_ttl(self):
        coord, now = self._make_coordinator()
        frame_a = np.full((360, 640, 3), 30, dtype=np.uint8)
        coord.observe_frame(frame_a)

        coord.observe_step_result("电梯门前没有交互提示，我准备按F尝试交互。", [((0, 0, 0), ["f"])])
        coord.observe_step_result("电梯门前没有交互提示，我准备再次按F尝试交互。", [((0, 0, 0), ["f"])])
        self.assertIsNone(coord.should_trigger())
        coord.observe_step_result("电梯门前依旧没有交互提示，我准备再按F尝试交互。", [((0, 0, 0), ["f"])])
        self.assertEqual(coord.should_trigger(), "repeated_thought")

        changed, inst = coord.apply_advice(AdvisorAdvice(
            stuck=True,
            diagnosis="卡在电梯门口",
            subgoal="转向电梯门右侧墙面按F呼叫电梯",
            resume_main_goal=False,
        ))
        self.assertTrue(changed)
        self.assertIn("转向电梯门右侧墙面按F呼叫电梯", inst)
        self.assertEqual(inst, compose_staged_instruction("推进游戏主线剧情", "转向电梯门右侧墙面按F呼叫电梯"))

        # After TTL passes, revert automatically to base instruction.
        now[0] += 16.0
        expired = coord.observe_frame(frame_a)
        self.assertTrue(expired)
        self.assertEqual(coord.current_instruction, "推进游戏主线剧情")

    def test_consecutive_uncertainty_thoughts_trigger_and_pass_cues(self):
        coord, now = self._make_coordinator(uncertainty_threshold=2)
        frame = np.full((360, 640, 3), 40, dtype=np.uint8)
        coord.observe_frame(frame)

        # Single isolated uncertainty thought during normal gameplay does not trigger.
        coord.observe_step_result("剧情中出现了红光，目前还不确定会发生什么，我先观察一下。", None)
        self.assertIsNone(coord.should_trigger())
        # A normal progress thought resets the uncertainty streak.
        coord.observe_step_result("红光消退了，我继续沿着金色指引向前跑。", None)
        self.assertIsNone(coord.should_trigger())

        # Consecutive confusion / uncertainty thoughts proactively trigger help.
        coord.observe_step_result("我不太明白为什么按R键总是打开拍照界面而不是扫描。", None)
        self.assertIsNone(coord.should_trigger())
        coord.observe_step_result("现在依然不确定该如何关闭这个模式，只好先退一步想想。", None)
        self.assertEqual(coord.should_trigger(), "thought_uncertainty")

        coord.mark_triggered("thought_uncertainty")
        self.assertIn("不太明白", coord.last_trigger_signals)
        self.assertIn("不确定", coord.last_trigger_signals)
        _, context_text = coord.prepare_request("thought_uncertainty")
        self.assertIn("thought_uncertainty", context_text)
        self.assertIn("不太明白", context_text)
        self.assertIn("不确定", context_text)

        # Cooldown + streak reset prevent immediate re-trigger.
        self.assertIsNone(coord.should_trigger())
        now[0] += 25.0
        self.assertIsNone(coord.should_trigger())

    def test_consecutive_impasse_thoughts_and_oscillating_ab_loop_trigger(self):
        # 1) Varied wording but consecutive unresolved failure/impasse cues trigger thought_difficulty.
        coord, _ = self._make_coordinator(difficulty_threshold=3)
        frame = np.full((360, 640, 3), 60, dtype=np.uint8)
        coord.observe_frame(frame)

        coord.observe_step_result("按下F键后没有任何效果，看来没触发机关。", None)
        coord.observe_step_result("绕到右侧再次尝试后，门依旧没有打开。", None)
        self.assertIsNone(coord.should_trigger())
        coord.observe_step_result("多次尝试后我还是没能穿过这堵墙，只好先看看四周。", None)
        self.assertEqual(coord.should_trigger(), "thought_difficulty")
        coord.mark_triggered("thought_difficulty")
        _, ctx = coord.prepare_request("thought_difficulty")
        self.assertIn("thought_difficulty", ctx)
        self.assertIn("没有任何效果", ctx)

        # 2) Alternating A-B-A-B loop triggers repeated_thought without needing identical adjacent turns.
        coord_ab, _ = self._make_coordinator(thought_repeat_threshold=3)
        coord_ab.observe_frame(frame)
        coord_ab.observe_step_result("等待了片刻，火焰看起来快要喷完了，现在立刻冲刺通过这片区域。", None)
        coord_ab.observe_step_result("这次的时机把握得太早，被火焰击中损失生命值，准备重新等待。", None)
        coord_ab.observe_step_result("再次等待后，火焰看起来快要喷完了，现在立刻冲刺通过这片区域。", None)
        self.assertIsNone(coord_ab.should_trigger())
        coord_ab.observe_step_result("这次的时机把握得还是太早，被火焰击中损失生命值，准备重新等待。", None)
        self.assertEqual(coord_ab.should_trigger(), "repeated_thought")

    def test_english_uncertainty_and_impasse_signals(self):
        self.assertTrue(match_uncertainty_signals("I'm not sure why the door won't open."))
        self.assertTrue(match_uncertainty_signals("Still confused about what to do next."))
        self.assertTrue(match_impasse_signals("Pressed F again but nothing happened."))
        self.assertTrue(match_impasse_signals("Still unable to climb onto the ledge."))

        coord, _ = self._make_coordinator(uncertainty_threshold=2)
        coord.language = "en"
        coord.observe_frame(np.full((360, 640, 3), 50, dtype=np.uint8))
        coord.observe_step_result("I am not sure how to activate this console.", None)
        coord.observe_step_result("Still unclear what to do here.", None)
        self.assertEqual(coord.should_trigger(), "thought_uncertainty")
        coord.mark_triggered("thought_uncertainty")
        _, ctx = coord.prepare_request("thought_uncertainty")
        self.assertIn("matched cues:", ctx)
        self.assertIn("not sure", ctx.lower())

    def test_interleaved_cliff_fall_respawn_loop_triggers_loop_regression(self):
        coord, _ = self._make_coordinator()
        frame = np.full((360, 640, 3), 50, dtype=np.uint8)
        coord.observe_frame(frame)

        # Interleaved A->B->C->A->B cycle (normal walking thoughts in between must not erase loop memory).
        coord.observe_step_result("从刚才的入口离开后，我再次掉入了一个类似陷阱的区域，画面黑屏。", None)
        coord.observe_step_result("回头后，我发现金色指引位于下一层，准备沿楼梯下去。", None)
        coord.observe_step_result("在尝试前往金色指引位置的过程中，我又掉了一次，画面进入黑屏。", None)
        self.assertIsNone(coord.should_trigger())
        coord.observe_step_result("画面已恢复，我发现自己又回到了刚才那片蓝色空间，金色指引在左后方。", None)
        self.assertEqual(coord.should_trigger(), "loop_regression")
        coord.mark_triggered("loop_regression")
        self.assertTrue(any("又掉了" in s or "又回到了刚才" in s for s in coord.last_trigger_signals))
        _, ctx = coord.prepare_request("loop_regression")
        self.assertIn("loop_regression", ctx)

    def test_request_failure_uses_short_backoff_and_preserves_stuck_retry(self):
        coord, now = self._make_coordinator(cooldown_seconds=30.0, difficulty_threshold=3)
        frame = np.full((360, 640, 3), 50, dtype=np.uint8)
        coord.observe_frame(frame)

        coord.observe_step_result("来到第一处缺口，发现依旧没有任何互动选项。", None)
        coord.observe_step_result("来到第二处缺口，仍然没有触发任何剧情。", None)
        coord.observe_step_result("来到第三处缺口，再次尝试后仍然失败。", None)
        self.assertEqual(coord.should_trigger(), "thought_difficulty")

        coord.mark_triggered("thought_difficulty")
        saved_signals = coord.last_trigger_signals
        self.assertTrue(saved_signals)

        # Simulate upstream HTTP 429 failure -> short 8s backoff instead of full 30s + rebuilding streak.
        backoff1 = coord.mark_request_failed("thought_difficulty")
        self.assertEqual(backoff1, 8.0)
        now[0] += 5.0
        self.assertIsNone(coord.should_trigger())
        now[0] += 3.5
        self.assertEqual(coord.should_trigger(), "thought_difficulty")

        # Retrying preserves the original matched signals, and a 2nd failure backs off to 16s.
        coord.mark_triggered("thought_difficulty")
        self.assertEqual(coord.last_trigger_signals, saved_signals)
        backoff2 = coord.mark_request_failed("thought_difficulty")
        self.assertEqual(backoff2, 16.0)
        now[0] += 10.0
        self.assertIsNone(coord.should_trigger())
        now[0] += 6.5
        self.assertEqual(coord.should_trigger(), "thought_difficulty")

        # Once advice succeeds, retry state resets cleanly.
        coord.mark_triggered("thought_difficulty")
        coord.apply_advice(AdvisorAdvice(stuck=True, diagnosis="ok", subgoal="去课桌切换幻灯片", resume_main_goal=False))
        now[0] += 10.0
        self.assertIsNone(coord.should_trigger())

    def test_periodic_loop_sliding_window_catches_interleaved_puzzle_cycle(self):
        coord, _ = self._make_coordinator()
        frame = np.full((360, 640, 3), 50, dtype=np.uint8)
        coord.observe_frame(frame)

        coord.observe_step_result("前往第一处缺口尝试收集时，我一直按着前进键，似乎自动跑过了太快，直接越过了缺口。我准备回头重新穿过缺口，再靠近墙边的拼图缺口，尝试收集拼图。", None)
        coord.observe_step_result("来到第一处缺口后，我尝试冲刺穿过缺口，但未能触发任何剧情。看来这道题可能需要以特定顺序互动，或者存在时间窗口，我准备先去最后一处缺口尝试收集。", None)
        coord.observe_step_result("刚刚前往第一处缺口时，我一直按着前进键，似乎自动跑过了太快，再次越过了缺口。看来不能直接快速跑过去，我准备慢走前往第一处缺口，再靠近墙边的拼图缺口，尝试收集拼图。", None)
        coord.observe_step_result("刚刚按下冲刺键后，我好像又不小心自动跑过了头，直接越过了缺口。看来不能直接快速跑过去，我准备慢走前往第一处缺口，再靠近墙边的拼图缺口，尝试收集拼图。", None)
        self.assertIsNone(coord.should_trigger())
        coord.observe_step_result("我来到第一处缺口，再次尝试互动，但没有触发任何剧情或选项。看来这道题可能需要以特定顺序互动，或者存在时间窗口，我准备先去最后一处缺口尝试收集。", None)
        self.assertEqual(coord.should_trigger(), "periodic_loop")

    def test_ctrl_f11_triggers_advisor_event(self):
        state = {VK_CONTROL: 0, VK_F11: 0}
        with StopController(get_key_state=lambda vk: state.get(vk, 0), poll_interval=0.002,
                            pause_debounce_seconds=0.0) as ctrl:
            self.assertFalse(ctrl.advisor_event.is_set())
            state[VK_CONTROL] = 0x8000
            state[VK_F11] = 0x8000
            self.assertTrue(ctrl.advisor_event.wait(0.5))


class RunLoopAdvisorIntegrationTests(unittest.TestCase):
    def test_run_loop_updates_system_prompt_only_and_logs_advisor_event(self):
        prompt_template = "游戏说明\n目标：<instruction>\n历史：<history_rounds>"
        system_prompt = cli.build_system_prompt(prompt_template, "推进主线", 5)

        seen_system_prompts = []
        executed_actions = []

        class FakeGame:
            action_duration = 0.001
            stop_event = threading.Event()
            pause_event = threading.Event()

            def __init__(self):
                self.obs_count = 0

            def _check_stop(self):
                if self.stop_event.is_set():
                    raise KeyboardInterrupt

            def _wait(self, secs):
                pass

            def reset(self):
                pass

            def observe(self):
                self.obs_count += 1
                return np.full((180, 320, 3), 50, dtype=np.uint8), {"observation_frame_id": self.obs_count}

            def step(self, action, **kwargs):
                executed_actions.append(action)
                if kwargs.get("on_batch_complete"):
                    kwargs["on_batch_complete"]()

            def _execute_no_op_action(self):
                pass

        class FakeModelClient:
            mode = "reasoning"
            last_request_timing = None
            last_reasoning_context = None

            def reset(self):
                pass

            def complete(self, messages, observation_index=None):
                seen_system_prompts.append(messages[0]["content"])
                return "<|thought_start|>卡在门口<|thought_end|><|action_start|>0 0 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|>"

        class FakeAdvisorClient:
            def advise(self, *, images_b64, context_text, language="zh"):
                return AdvisorAdvice(
                    stuck=True,
                    diagnosis="未按门旁开关",
                    subgoal="先看向电梯右侧开关按F开门",
                    resume_main_goal=False,
                    latency_ms=12.0,
                )

            def close(self):
                pass

        advisor_event = threading.Event()
        advisor_event.set()  # Trigger immediately after first frame is observed.
        advisor = AdvisorCoordinator(
            AdvisorSettings(enabled=True, model="gpt-5", pause_while_waiting=True),
            base_instruction="推进主线",
            game_name="neverness_to_everness_cn",
            language="zh",
            client=FakeAdvisorClient(),
        )
        args = type("Args", (), {
            "instruction": "推进主线",
            "max_steps": 3,
            "handoff_release_keys": frozenset(),
            "action_profile": {},
            "user_mouse_pause_ms": 0.0,
        })()

        out_buf = io.StringIO()
        with redirect_stdout(io.StringIO()):
            run_loop(
                FakeGame(), FakeModelClient(), args, out_buf,
                system_prompt=system_prompt,
                prompt_template=prompt_template,
                reasoning_history_rounds=5,
                advisor=advisor,
                advisor_event=advisor_event,
            )

        # First request used original prompt; subsequent request received staged guidance in system_prompt.
        self.assertGreaterEqual(len(seen_system_prompts), 2)
        self.assertIn("目标：推进主线\n", seen_system_prompts[0])
        self.assertTrue(any("先看向电梯右侧开关按F开门" in p for p in seen_system_prompts[1:]))
        # Advisor never injected synthetic key presses: all executed actions came from FakeModelClient (empty).
        for batch in executed_actions:
            self.assertEqual([k for _, k in batch], [[], [], [], [], [], []])

        logged = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
        events = [rec["advisor_event"] for rec in logged if "advisor_event" in rec]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["status"], "applied")
        self.assertEqual(events[0]["subgoal"], "先看向电梯右侧开关按F开门")


if __name__ == "__main__":
    unittest.main()
