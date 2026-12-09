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
    match_puzzle_signals,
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
                            "puzzle_threshold": 3,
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
                self.assertEqual(args.advisor.puzzle_threshold, 3)
                self.assertTrue(args.advisor.pause_while_waiting)

                args_cli = cli.parse_args([
                    "--game", "neverness_to_everness_cn",
                    "--config", str(cfg_path),
                    "--advisor-api-url", "https://cli.example.com",
                    "--advisor-model", "gpt-5",
                    "--advisor-thought-repeat", "5",
                    "--advisor-uncertainty-threshold", "1",
                    "--advisor-difficulty-threshold", "2",
                    "--advisor-puzzle-threshold", "1",
                    "--no-advisor-pause-while-waiting",
                ])
                config.apply_config(args_cli, games)
                self.assertEqual(args_cli.advisor.api_url, "https://cli.example.com/v1/responses")
                self.assertEqual(args_cli.advisor.model, "gpt-5")
                self.assertEqual(args_cli.advisor.thought_repeat_threshold, 5)
                self.assertEqual(args_cli.advisor.uncertainty_threshold, 1)
                self.assertEqual(args_cli.advisor.difficulty_threshold, 2)
                self.assertEqual(args_cli.advisor.puzzle_threshold, 1)
                self.assertFalse(args_cli.advisor.pause_while_waiting)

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

    def test_puzzle_task_triggers_on_endfield_puzzles_without_combat_false_positives(self):
        self.assertTrue(match_puzzle_signals("对话提到这些标记像是某种暗号，看看这些标记是否藏着解谜线索。"))
        self.assertTrue(match_puzzle_signals("我正站在墙边的几台装置前，任务仍提示寻找打开大门的方法，观察机关的排列。"))
        self.assertFalse(match_puzzle_signals("附近几名30级敌人贴得很近，主线仍要求击败裂地者，准备释放一号位技能。"))
        self.assertFalse(match_puzzle_signals("狼卫告诉我营地入口就在附近，我准备推进剧情对话。"))
        self.assertTrue(match_impasse_signals("我已经和墙上的装置交互，但附近没看到明显变化，任务也还没完成。"))

        coord, now = self._make_coordinator(puzzle_threshold=2, cooldown_seconds=20.0)
        frame = np.full((360, 640, 3), 50, dtype=np.uint8)
        coord.observe_frame(frame)

        # Combat and exploration thoughts must never trigger puzzle_task.
        coord.observe_step_result("附近几名敌人贴得很近，主线要求击败裂地者，我先释放技能压制。", None)
        coord.observe_step_result("我正贴身围攻左前方的裂地者，准备衔接连携技继续输出。", None)
        self.assertIsNone(coord.should_trigger())

        # Puzzle cues trigger cleanly even with an interleaved movement thought.
        coord.observe_step_result("我和同伴停在带有壁龛图案的墙边，任务已更新为寻找打开大门的方法。", None)
        self.assertIsNone(coord.should_trigger())
        coord.observe_step_result("我先向右挪动两步调整视角看清整个房间。", None)
        self.assertIsNone(coord.should_trigger())
        coord.observe_step_result("我正站在墙边的几台机关前，墙上有醒目的图案和符号标记，准备确认机关的排列。", None)
        self.assertEqual(coord.should_trigger(), "puzzle_task")

        coord.mark_triggered("puzzle_task")
        self.assertTrue(coord.last_trigger_signals)
        _, ctx = coord.prepare_request("puzzle_task")
        self.assertIn("puzzle_task", ctx)
        self.assertIn("解谜求解重点", ctx)

        # Cooldown prevents immediate re-trigger, and streaks were cleared.
        self.assertIsNone(coord.should_trigger())
        now[0] += 21.0
        self.assertIsNone(coord.should_trigger())

    def test_pinned_clue_frames_and_extended_context_survive_long_puzzle_gap(self):
        coord, now = self._make_coordinator(max_images=6, puzzle_threshold=2, cooldown_seconds=20.0)
        clue_frame = np.full((360, 640, 3), 210, dtype=np.uint8)
        normal_frame = np.full((360, 640, 3), 60, dtype=np.uint8)

        # At t=100s, NPC explains the ordered puzzle clue -> frame must be pinned!
        coord.observe_frame(clue_frame)
        coord.observe_step_result("狼卫正在讲解这些硬骨标志的含义并提示操作顺序。", None)

        # 65 seconds of normal frames & thoughts pass (way past the old 9-second ring buffer!).
        for i in range(1, 22):
            now[0] += 3.0
            coord.observe_frame(normal_frame)
            if i == 10:
                # A second dialogue/clue frame mid-way so both slots 5 & 6 fill cleanly!
                coord.observe_step_result("对话中再次提到需要按照标志顺序触发装置。", None)
            elif i <= 8:
                coord.observe_step_result(f"我沿着斜坡和楼梯向目标区域移动第{i}步。", None)

        # Now at t=163s, puzzle thoughts trigger advisor.
        coord.observe_step_result("我已经走到墙边，看到壁龛图案和五个控制面板，任务提示寻找打开大门的方法。", None)
        coord.observe_step_result("我站在墙边的几台机关前，准备确认机关的排列顺序。", None)
        self.assertEqual(coord.should_trigger(), "puzzle_task")
        coord.mark_triggered("puzzle_task")
        images, ctx = coord.prepare_request("puzzle_task")

        self.assertEqual(len(images), 6)
        self.assertIn("图1(当前帧)", ctx)
        self.assertIn("图2(前一帧", ctx)
        self.assertIn("图3(约1秒前", ctx)
        self.assertIn("图4(约2秒前", ctx)
        self.assertIn("对话/线索帧", ctx)
        self.assertIn("狼卫正在讲解这些硬骨标志", ctx)
        self.assertIn("严禁无依据地盲目试错", ctx)

        # Long multi-step subgoal (> 240 chars) must not be truncated prematurely.
        long_seq = (
            "按游戏内狼卫给出的硬骨标志顺序依次操作墙面五个控制面板，切勿盲目从左到右乱试："
            "1) 先走到左起第3个[狼头图案]下方控制面板，贴近墙面出现白色F交互提示后按F交互并等待面板指示灯亮起；"
            "2) 再向右或向左移动到左起第1个[太阳图案]下方控制面板按F交互并确认指示灯保持点亮；"
            "3) 接着移动到左起第4个[脚印图案]下方控制面板按F交互并确认面板指示灯亮起；"
            "4) 再移动到左起第2个[弯月图案]下方控制面板按F交互；"
            "5) 最后走到左起第5个[利爪图案]下方控制面板按F完成整套开门机关，确认大门开启后穿过通道继续主线。"
        )
        self.assertGreater(len(long_seq), 240)
        from lumine2_client.model.advisor import _parse_advice_json
        advice = _parse_advice_json(json.dumps({
            "stuck": True,
            "diagnosis": "需要按狼卫给出的顺序交互五个面板",
            "subgoal": long_seq,
            "resume_main_goal": False,
        }, ensure_ascii=False), 50.0)
        self.assertEqual(advice.subgoal, long_seq)

    def test_exact_six_frame_slots_current_prev_1s_2s_plus_dialogue_and_thought(self):
        coord, now = self._make_coordinator(max_images=6, puzzle_threshold=2, cooldown_seconds=20.0)
        # Pin an early NPC dialogue clue frame at t=100s.
        coord.observe_frame(np.full((180, 320, 3), 240, dtype=np.uint8))
        coord.observe_step_result("NPC 正在对话中提示机关的正确顺序。", None)

        # Simulate 5 Hz frames from t=120.0s to t=123.0s (16 frames, 0.2s apart).
        now[0] = 120.0
        for step in range(16):
            coord.observe_frame(np.full((180, 320, 3), 20 + step * 5, dtype=np.uint8))
            if step == 10:  # t=122.0s (1.0s before latest)
                coord.observe_step_result("看到前方有多台装置，需要寻找打开大门的方法。", None)
            if step < 15:
                now[0] += 0.2

        # Latest frame is at t=123.0s; trigger on a 2nd puzzle thought.
        coord.observe_step_result("正在查看面前的机关排列准备解谜。", None)
        self.assertEqual(coord.should_trigger(), "puzzle_task")
        coord.mark_triggered("puzzle_task")
        images, ctx = coord.prepare_request("puzzle_task")

        self.assertEqual(len(images), 5)  # 4 dense recent frames + 1 early NPC dialogue frame (122.0s already in -1s slot)
        self.assertIn("图1(当前帧)", ctx)
        self.assertIn("图2(前一帧 -0.2s)", ctx)
        self.assertIn("图3(约1秒前 -1.0s)", ctx)
        self.assertIn("图4(约2秒前 -2.0s)", ctx)
        self.assertIn("图5(对话/线索帧 -23s)", ctx)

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

    def test_triggering_thought_action_is_discarded_immediately_when_pause_while_waiting(self):
        executed_actions = []
        prompt_template = "系统提示\n目标：<instruction>\n历史：<history_rounds>"
        system_prompt = "系统提示\n目标：推进主线\n历史：5"

        class FakeGame:
            action_duration = 0.001
            stop_event = threading.Event()
            pause_event = threading.Event()
            active_keys = set()

            def reset(self):
                pass

            def _check_stop(self):
                pass

            def _wait(self, s):
                pass

            def observe(self):
                return np.full((180, 320, 3), 90, dtype=np.uint8), {"observation_index": 0}

            def step(self, action, keep_inputs=None, on_slice=None, on_batch_complete=None):
                executed_actions.append(action)
                if on_batch_complete:
                    on_batch_complete()

            def _execute_no_op_action(self):
                pass

        class FakeModelClient:
            mode = "reasoning"
            last_request_timing = None
            last_reasoning_context = None

            def __init__(self):
                self.calls = 0

            def reset(self):
                pass

            def complete(self, messages, observation_index=None):
                self.calls += 1
                if self.calls == 1:
                    # Thought triggers puzzle_task immediately (puzzle_threshold=1), with camera turn + W move
                    return "<|thought_start|>看到面前的机关排列，需要解谜打开大门。<|thought_end|><|action_start|>120 0 0<|action_sep|>W<|action_sep|>W<|action_sep|>W<|action_sep|>W<|action_sep|>W<|action_sep|>W<|action_end|>"
                return "<|action_start|>0 0 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|>"

        class FakeAdvisorClient:
            def advise(self, *, images_b64, context_text, language="zh"):
                return AdvisorAdvice(
                    stuck=True,
                    diagnosis="需要解谜",
                    subgoal="先观察线索再按顺序交互",
                    resume_main_goal=False,
                    latency_ms=5.0,
                )

            def close(self):
                pass

        advisor = AdvisorCoordinator(
            AdvisorSettings(enabled=True, model="gpt-5", puzzle_threshold=1, pause_while_waiting=True),
            base_instruction="推进主线",
            game_name="arknights_endfield_cn",
            language="zh",
            client=FakeAdvisorClient(),
        )
        args = type("Args", (), {
            "instruction": "推进主线",
            "max_steps": 2,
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
            )

        # The triggering thought's dx=120 / W move MUST be discarded, never executed!
        for batch in executed_actions:
            self.assertEqual(sum(m[0] for m, _ in batch), 0)
            self.assertEqual([k for _, k in batch], [[], [], [], [], [], []])
        logged = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(logged[0]["action_status"], "discarded")

    def test_advisor_anti_spam_cooldown_anchor_backoff_and_active_puzzle_guard(self):
        now = [100.0]
        settings = AdvisorSettings(
            enabled=True,
            model="gpt-5",
            cooldown_seconds=20.0,
            thought_repeat_threshold=3,
            puzzle_threshold=2,
            subgoal_ttl_seconds=90.0,
        )
        fake_client = type("FakeClient", (), {"close": lambda self: None})()
        coord = AdvisorCoordinator(
            settings,
            base_instruction="推进主线",
            game_name="arknights_endfield_cn",
            language="zh",
            client=fake_client,
            clock=lambda: now[0],
        )
        frame = np.full((360, 640, 3), 50, dtype=np.uint8)
        coord.observe_frame(frame)

        # 1) First puzzle trigger succeeds, then API takes 70s (> 20s cooldown).
        coord.observe_step_result("任务提示寻找打开大门的方法，面前墙上有发光图案。", None)
        coord.observe_step_result("我先观察墙上的装置和机关，寻找打开大门的方法。", None)
        self.assertEqual(coord.should_trigger(), "puzzle_task")
        coord.mark_triggered("puzzle_task")

        now[0] += 70.0  # Simulate slow 70s cloud advisor latency.
        coord.apply_advice(AdvisorAdvice(
            stuck=True,
            diagnosis="需按线索操作装置",
            subgoal="先走向右侧第二个装置按F交互",
            resume_main_goal=False,
        ))
        # Immediate user_note is queued for the next local frame.
        note = coord.pop_user_note(reminder_interval_steps=3)
        self.assertIsNotNone(note)
        self.assertIn("先走向右侧第二个装置按F交互", note)
        # Periodic reminder fires after reminder_interval_steps.
        self.assertIsNone(coord.pop_user_note(reminder_interval_steps=3))
        self.assertIsNone(coord.pop_user_note(reminder_interval_steps=3))
        rem = coord.pop_user_note(reminder_interval_steps=3)
        self.assertIsNotNone(rem)
        self.assertIn("先走向右侧第二个装置按F交互", rem)

        # 2) Cooldown MUST be anchored at apply_advice() (t=170s), NOT request start (t=100s).
        now[0] += 5.0
        coord.observe_step_result("任务仍提示寻找打开大门的方法，我正靠近墙上的发光图案。", None)
        coord.observe_step_result("我停在墙边的装置前，继续寻找打开大门的方法。", None)
        self.assertIsNone(coord.should_trigger())

        # 3) Even after 25s (> base 20s cooldown), active puzzle subgoal blocks self-retrigger
        #    when no new dialogue/clue frame arrived, and repeated similar thoughts back off to 2x cooldown (40s).
        now[0] += 20.0  # 25s since apply_advice
        coord.observe_step_result("我停在墙边的装置前，继续寻找打开大门的方法。", None)
        coord.observe_step_result("我停在墙边的装置前，继续寻找打开大门的方法。", None)
        self.assertIsNone(coord.should_trigger())

        # 4) Once a brand-new NPC dialogue/clue frame arrives after apply_advice, puzzle_task CAN trigger!
        now[0] += 2.0
        coord.observe_step_result("同伴对话提示了机关的正确操作顺序。", None, frame=frame)
        self.assertEqual(coord.should_trigger(), "puzzle_task")

    def test_repeated_similar_thoughts_apply_progressive_backoff_and_reset_on_new_topic(self):
        now = [100.0]
        settings = AdvisorSettings(
            enabled=True,
            model="gpt-5",
            cooldown_seconds=20.0,
            thought_repeat_threshold=3,
            subgoal_ttl_seconds=10.0,
        )
        fake_client = type("FakeClient", (), {"close": lambda self: None})()
        coord = AdvisorCoordinator(
            settings,
            base_instruction="推进主线",
            game_name="neverness_to_everness_cn",
            language="zh",
            client=fake_client,
            clock=lambda: now[0],
        )
        frame = np.full((360, 640, 3), 70, dtype=np.uint8)
        coord.observe_frame(frame)

        # First repeated_thought trigger.
        for _ in range(3):
            coord.observe_step_result("我停在走廊尽头，看不到明显的路标，准备左右张望。", None)
        self.assertEqual(coord.should_trigger(), "repeated_thought")
        coord.mark_triggered("repeated_thought")
        coord.apply_advice(AdvisorAdvice(
            stuck=True, diagnosis="走廊死路", subgoal="转身向后走下楼梯", resume_main_goal=False,
        ))

        # Expire subgoal, then repeat the EXACT same thought again.
        now[0] += 25.0  # > 20s base cooldown, but < 40s (2x backoff for same thought!).
        coord.observe_frame(frame)
        for _ in range(3):
            coord.observe_step_result("我停在走廊尽头，看不到明显的路标，准备左右张望。", None)
        self.assertIsNone(coord.should_trigger())

        # At 41s (>= 40s backed-off cooldown), it may trigger again.
        now[0] += 16.0
        self.assertEqual(coord.should_trigger(), "repeated_thought")

        # Switching to a completely different topic resets backoff immediately.
        coord.mark_triggered("repeated_thought")
        now[0] += 21.0
        for _ in range(3):
            coord.observe_step_result("电梯按钮按下后毫无反应，大厅灯光闪烁。", None)
        self.assertEqual(coord.should_trigger(), "repeated_thought")

    def test_run_loop_delivers_advisor_subgoal_in_user_note(self):
        prompt_template = "系统提示\n目标：<instruction>\n历史：<history_rounds>"
        system_prompt = "系统提示\n目标：推进主线\n历史：5"
        seen_user_contents = []

        class FakeGame:
            action_duration = 0.001
            stop_event = threading.Event()
            pause_event = threading.Event()

            def reset(self): pass
            def _check_stop(self): pass
            def _wait(self, s): pass
            def observe(self):
                return np.full((180, 320, 3), 40, dtype=np.uint8), {"observation_frame_id": 1}
            def step(self, action, **kwargs):
                if kwargs.get("on_batch_complete"):
                    kwargs["on_batch_complete"]()
            def _execute_no_op_action(self): pass

        class FakeModelClient:
            mode = "reasoning"
            last_request_timing = None
            last_reasoning_context = None
            def reset(self): pass
            def complete(self, messages, observation_index=None):
                seen_user_contents.append(messages[-1]["content"])
                return "<|action_start|>0 0 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|>"

        class FakeAdvisorClient:
            def advise(self, *, images_b64, context_text, language="zh"):
                return AdvisorAdvice(
                    stuck=True,
                    diagnosis="需交互",
                    subgoal="立刻向右走到二号面板按F",
                    resume_main_goal=False,
                    latency_ms=5.0,
                )
            def close(self): pass

        advisor_event = threading.Event()
        advisor_event.set()
        advisor = AdvisorCoordinator(
            AdvisorSettings(enabled=True, model="gpt-5", pause_while_waiting=True),
            base_instruction="推进主线",
            game_name="arknights_endfield_cn",
            language="zh",
            client=FakeAdvisorClient(),
        )
        args = type("Args", (), {
            "instruction": "推进主线",
            "max_steps": 2,
            "handoff_release_keys": frozenset(),
            "action_profile": {},
            "user_mouse_pause_ms": 0.0,
            "ui_cursor_sync": False,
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

        self.assertGreaterEqual(len(seen_user_contents), 2)
        second_texts = [
            part.get("text", "")
            for part in seen_user_contents[1]
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        self.assertTrue(any("立刻向右走到二号面板按F" in t for t in second_texts), f"Got {seen_user_contents}")

    def test_dialogue_subtitle_frame_survives_generic_clue_spam_and_triggers_in_one_turn(self):
        now = [100.0]
        settings = AdvisorSettings(
            enabled=True,
            model="gpt-5",
            cooldown_seconds=20.0,
            puzzle_threshold=2,
            max_images=6,
            subgoal_ttl_seconds=90.0,
        )
        fake_client = type("FakeClient", (), {"close": lambda self: None})()
        coord = AdvisorCoordinator(
            settings,
            base_instruction="推进主线",
            game_name="arknights_endfield_cn",
            language="zh",
            client=fake_client,
            clock=lambda: now[0],
        )
        base_frame = np.full((180, 320, 3), 40, dtype=np.uint8)
        coord.observe_frame(base_frame)

        # Active puzzle subgoal from an earlier no-clue consultation.
        coord.mark_triggered("puzzle_task")
        coord.apply_advice(AdvisorAdvice(
            stuck=True,
            diagnosis="缺少顺序线索",
            subgoal="先寻找附近线索，暂不拨动机关",
            resume_main_goal=False,
        ))

        # Generic wall-wandering thoughts containing "线索" pollute _clue_keyframes BEFORE and AFTER dialogue.
        now[0] += 10.0
        coord.observe_frame(np.full((180, 320, 3), 50, dtype=np.uint8))
        coord.observe_step_result("沿着岩壁绕路，寻找推进任务的线索。", None)

        # Golden NPC subtitle frame at t=115s (distinct pixel intensity = 210) while still in cooldown.
        now[0] += 5.0
        dialogue_frame = np.full((180, 320, 3), 210, dtype=np.uint8)
        coord.observe_frame(dialogue_frame)
        coord.observe_step_result("画面底部出现了同伴的台词，留意后续与开门有关的线索。", None, frame=dialogue_frame)

        # Later generic wall-walking thought containing "线索" at t=125s.
        now[0] += 10.0
        coord.observe_frame(np.full((180, 320, 3), 60, dtype=np.uint8))
        coord.observe_step_result("继续向右走，看看左边有没有通路或线索。", None)

        # Now at t=126s (>20s cooldown), single puzzle+dialogue thought (like [1538]) triggers immediately!
        now[0] += 1.0
        for dt in (0.2, 0.2, 0.8, 1.0):
            now[0] += dt
            coord.observe_frame(np.full((180, 320, 3), 70, dtype=np.uint8))
        self.assertEqual(coord.should_trigger(), "puzzle_task")
        coord.mark_triggered("puzzle_task")
        images, ctx = coord.prepare_request("puzzle_task")
        self.assertGreaterEqual(len(images), 5)
        # Slot 5 MUST carry the golden NPC dialogue frame (~13s old), NOT only the generic wall frames!
        self.assertIn("图5(对话/线索帧", ctx)
        self.assertIn("-13s)", ctx)

    def test_run_loop_passes_force_thinking_on_advisor_subgoal_frame(self):
        prompt_template = "系统提示\n目标：<instruction>\n历史：<history_rounds>"
        system_prompt = "系统提示\n目标：推进主线\n历史：5"
        seen_force_flags = []

        class FakeGame:
            action_duration = 0.001
            stop_event = threading.Event()
            pause_event = threading.Event()

            def reset(self): pass
            def _check_stop(self): pass
            def _wait(self, s): pass
            def observe(self):
                return np.full((180, 320, 3), 40, dtype=np.uint8), {"observation_frame_id": 1}
            def step(self, action, **kwargs):
                if kwargs.get("on_batch_complete"):
                    kwargs["on_batch_complete"]()
            def _execute_no_op_action(self): pass

        class FakeModelClient:
            mode = "reasoning"
            last_request_timing = None
            last_reasoning_context = None
            def reset(self): pass
            def complete(self, messages, observation_index=None, *, force_thinking=False):
                seen_force_flags.append(bool(force_thinking))
                return "<|thought_start|>按照阶段指引行动<|thought_end|><|action_start|>0 0 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|>"

        class FakeAdvisorClient:
            def advise(self, *, images_b64, context_text, language="zh"):
                return AdvisorAdvice(
                    stuck=True,
                    diagnosis="需操作装置",
                    subgoal="立刻向右走到二号面板按F",
                    resume_main_goal=False,
                    latency_ms=5.0,
                )
            def close(self): pass

        advisor_event = threading.Event()
        advisor_event.set()
        advisor = AdvisorCoordinator(
            AdvisorSettings(enabled=True, model="gpt-5", pause_while_waiting=True),
            base_instruction="推进主线",
            game_name="arknights_endfield_cn",
            language="zh",
            client=FakeAdvisorClient(),
        )
        args = type("Args", (), {
            "instruction": "推进主线",
            "max_steps": 3,
            "handoff_release_keys": frozenset(),
            "action_profile": {},
            "user_mouse_pause_ms": 0.0,
            "ui_cursor_sync": False,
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

        # Turn 0: normal (False); Turn 1 (first frame after Advisor advice): force_thinking=True; Turn 2: normal (False).
        self.assertGreaterEqual(len(seen_force_flags), 3)
        self.assertEqual(seen_force_flags[0], False)
        self.assertEqual(seen_force_flags[1], True)
        self.assertEqual(seen_force_flags[2], False)

    def test_explicit_help_request_triggers_immediately_and_respects_backoff(self):
        now = [100.0]
        settings = AdvisorSettings(enabled=True, model="gpt-5", cooldown_seconds=20.0)
        fake_client = type("FakeClient", (), {"close": lambda self: None})()
        coord = AdvisorCoordinator(
            settings,
            base_instruction="推进主线",
            game_name="arknights_endfield_cn",
            language="zh",
            client=fake_client,
            clock=lambda: now[0],
        )
        frame = np.full((180, 320, 3), 55, dtype=np.uint8)
        coord.observe_frame(frame)

        coord.observe_step_result("连续两次掉下悬崖且附近找不到通路，【求助顾问】判断正确绕行方向。", None)
        self.assertEqual(coord.should_trigger(), "explicit_help_request")
        coord.mark_triggered("explicit_help_request")
        _, ctx = coord.prepare_request("explicit_help_request")
        self.assertIn("explicit_help_request", ctx)
        self.assertIn("【求助顾问】", ctx)

        # Immediately after applying advice, even another explicit help request must respect cooldown & backoff.
        coord.apply_advice(AdvisorAdvice(
            stuck=True, diagnosis="靠边坠崖", subgoal="先按S后退再找左侧楼梯", resume_main_goal=False,
        ))
        now[0] += 25.0  # > 20s base cooldown, but < 40s (2x backoff while active/same reason).
        coord.observe_step_result("连续两次掉下悬崖且附近找不到通路，【求助顾问】判断正确绕行方向。", None)
        self.assertIsNone(coord.should_trigger())

        # English [ASK_ADVISOR] cue also triggers cleanly.
        coord_en = AdvisorCoordinator(
            settings,
            base_instruction="Progress storyline",
            game_name="genshin_impact_en",
            language="en",
            client=fake_client,
            clock=lambda: now[0],
        )
        coord_en.observe_frame(frame)
        coord_en.observe_step_result("Tried climbing three times and fell off. [ASK_ADVISOR]", None)
        self.assertEqual(coord_en.should_trigger(), "explicit_help_request")

    def test_stalled_subgoal_pauses_reminders_allows_base_cooldown_retrigger_and_warns_advisor(self):
        now = [100.0]
        settings = AdvisorSettings(
            enabled=True,
            model="gpt-5",
            cooldown_seconds=20.0,
            thought_repeat_threshold=3,
            subgoal_ttl_seconds=120.0,
        )
        fake_client = type("FakeClient", (), {"close": lambda self: None})()
        coord = AdvisorCoordinator(
            settings,
            base_instruction="推进主线",
            game_name="arknights_endfield_cn",
            language="zh",
            client=fake_client,
            clock=lambda: now[0],
        )
        frame = np.full((180, 320, 3), 65, dtype=np.uint8)
        coord.observe_frame(frame)

        # Initial puzzle trigger & advice.
        coord.observe_step_result("狼卫刚说出了墙上机关的正确顺序，准备解开大门机关。", None)
        coord.mark_triggered("puzzle_task")
        coord.apply_advice(AdvisorAdvice(
            stuck=True,
            diagnosis="顺序已知",
            subgoal="向左靠近最左装置按F交互",
            resume_main_goal=False,
        ))
        # First immediate user_note is delivered with force_thinking=True.
        note0, force0 = coord.consume_user_note(reminder_interval_steps=2)
        self.assertIsNotNone(note0)
        self.assertTrue(force0)

        # While local model is NOT repeating, up to max_reminders=2 reminders fire, then stop.
        for expected_rem in range(2):
            self.assertEqual(coord.consume_user_note(reminder_interval_steps=2, max_reminders=2), (None, False))
            rem_note, rem_force = coord.consume_user_note(reminder_interval_steps=2, max_reminders=2)
            self.assertIsNotNone(rem_note, msg=f"Expected reminder #{expected_rem + 1}")
            self.assertTrue(rem_force)
        # 3rd reminder is capped out.
        self.assertEqual(coord.consume_user_note(reminder_interval_steps=2, max_reminders=2), (None, False))
        self.assertEqual(coord.consume_user_note(reminder_interval_steps=2, max_reminders=2), (None, False))

        # Apply fresh advice and simulate local model repeating a dead-end thought right away ->
        # reminders pause immediately so stale guidance is NOT re-hammered.
        now[0] += 5.0
        coord.apply_advice(AdvisorAdvice(
            stuck=True,
            diagnosis="再试一次",
            subgoal="靠近最左装置等待F提示",
            resume_main_goal=False,
        ))
        coord.consume_user_note(reminder_interval_steps=2, max_reminders=2)
        coord.observe_step_result("我停在墙边的装置前，画面没有交互提示，我先按F尝试交互并调整视角。", None)
        coord.observe_step_result("我停在墙边的装置前，画面没有交互提示，我先按F尝试交互并调整视角。", None)
        self.assertEqual(coord.consume_user_note(reminder_interval_steps=1, max_reminders=2), (None, False))

        # 3rd repeated dead-end thought after base cooldown (21s, NOT 2x=40s backoff!) re-triggers Advisor
        # and injects the 【上条指引执行受阻】 warning so the cloud model switches to a highlighted target.
        now[0] += 21.0
        coord.observe_step_result("我停在墙边的装置前，画面没有交互提示，我先按F尝试交互并调整视角。", None)
        self.assertEqual(coord.should_trigger(), "repeated_thought")
        _, ctx = coord.prepare_request("repeated_thought")
        self.assertIn("【上条指引执行受阻】", ctx)


if __name__ == "__main__":
    unittest.main()
