"""Unit tests for the standalone human recorder CLI and LoRA post-training pipeline."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

from lumine2_client.env.mouse_mapping import MouseMapper
from lumine2_client.model.action_protocol import parse_output
from lumine2_client.recorder import cli as recorder_cli
from lumine2_client.recorder.capture_session import verify_session
from lumine2_client.recorder.raw_input import (
    PROTOCOL_VK_MAP,
    KeyStatePoller,
    RawMouseAccumulator,
    RecordedMouseCalibrator,
    format_action_string,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import merge_lora
import pack_upload_bundle
import prepare_dataset
import train_lora


class TestRecorderComponents(unittest.TestCase):
    def test_format_action_string_roundtrips_parse_output(self):
        slices = [["W", "Shift"], ["W", "LB"], ["W"], [], ["One", "F"], ["Space"]]
        text = format_action_string(120, -45, 2, slices)
        thought, parsed = parse_output(text)
        self.assertEqual(thought, "")
        self.assertEqual(len(parsed), 6)
        self.assertEqual(sum(m[0] for m, _ in parsed), 120)
        self.assertEqual(sum(m[1] for m, _ in parsed), -45)
        self.assertEqual(sum(m[2] for m, _ in parsed), 2)
        self.assertEqual(set(parsed[0][1]), {"w", "shift"})
        self.assertEqual(set(parsed[1][1]), {"w", "LMB"})
        self.assertEqual(set(parsed[4][1]), {"1", "f"})
        self.assertEqual(set(parsed[5][1]), {"space"})

    def test_key_poller_and_mouse_accumulator(self):
        pressed_vks = {PROTOCOL_VK_MAP["W"], PROTOCOL_VK_MAP["LB"], PROTOCOL_VK_MAP["F12"]}
        poller = KeyStatePoller(get_key_state=lambda vk: 0x8000 if vk in pressed_vks else 0)
        keys = poller.sample_keys()
        self.assertIn("W", keys)
        self.assertIn("LB", keys)
        # F12 is excluded as the recorder pause hotkey.
        self.assertNotIn("F12", keys)

        mouse = RawMouseAccumulator()
        mouse.add_delta(15, -10, 1)
        mouse.add_delta(5, 2, 1)
        self.assertEqual(mouse.drain(), (20, -8, 2))
        self.assertEqual(mouse.drain(), (0, 0, 0))

        # High-precision scroll wheel (<120 per event) preserves sub-click remainder across slices,
        # and fast mouse button clicks are latched even if released before the next poll.
        mouse.add_delta(0, 0, wheel_raw=60, buttons_down=["LB"])
        self.assertEqual(mouse.drain_slice(), (0, 0, 0, {"LB"}))
        mouse.add_delta(0, 0, wheel_raw=60)
        self.assertEqual(mouse.drain_slice(), (0, 0, 1, set()))
        mouse.add_delta(0, 0, wheel_raw=-40)
        self.assertEqual(mouse.drain_slice(), (0, 0, 0, set()))
        mouse.add_delta(0, 0, wheel_raw=-80, buttons_down=["RB"])
        self.assertEqual(mouse.drain_slice(), (0, 0, -1, {"RB"}))

    def test_recorded_mouse_calibrator_ui_roundtrips_mouse_mapper_across_dpis(self):
        # Verify exact recorder <-> inference MouseMapper roundtrip on 4K@175%, 2K@150%, 720p@100%
        # even when Windows MouseSpeed != 10 and pointer acceleration is enabled.
        scenarios = [
            ((0, 0, 3840, 2160), 1.75, (12, 1.5, True), (1920, 1080), [(66, -130), (67, -130), (67, -130)]),
            ((320, 180, 2560, 1440), 1.50, (14, 2.0, False), (1000, 700), [(40, 30), (40, 30), (40, 30)]),
            ((100, 100, 1280, 720), 1.00, (6, 0.5, False), (400, 300), [(30, -20), (30, -20), (40, -20)]),
        ]
        for client_rect, dpi, mouse_cfg, start_pos, phys_steps in scenarios:
            with self.subTest(client_rect=client_rect, dpi=dpi):
                pos = [start_pos[0], start_pos[1]]
                cal = RecordedMouseCalibrator(
                    cursor_state_fn=lambda: (True, tuple(pos), False),
                    mouse_settings_fn=lambda c=mouse_cfg: c,
                )
                cal.prime()
                recorded_dx = 0
                recorded_dy = 0
                for step_px_x, step_px_y in phys_steps:
                    pos[0] += step_px_x
                    pos[1] += step_px_y
                    # Raw HID counts differ wildly due to DPI/speed/accel, yet UI mode uses exact physical pos.
                    dx, dy, mode = cal.map_slice(
                        int(round(step_px_x / (dpi * mouse_cfg[1]))),
                        int(round(step_px_y / (dpi * mouse_cfg[1]))),
                        client_rect,
                        dpi_scale=dpi,
                    )
                    self.assertEqual(mode, "ui")
                    recorded_dx += dx
                    recorded_dy += dy

                # Replay recorded (recorded_dx, recorded_dy) through MouseMapper from start_pos.
                replay_pos = [start_pos[0], start_pos[1]]
                mapper = MouseMapper(
                    clamp_to_client=True,
                    cursor_state_fn=lambda: (True, tuple(replay_pos), False),
                    mouse_settings_fn=lambda c=mouse_cfg: c,
                )
                plan = mapper.plan_move(recorded_dx, recorded_dy, client_rect, dpi_scale=dpi)
                self.assertEqual(plan.mode, "absolute")
                expected_end = (
                    start_pos[0] + sum(s[0] for s in phys_steps),
                    start_pos[1] + sum(s[1] for s in phys_steps),
                )
                self.assertAlmostEqual(plan.x, expected_end[0], delta=2)
                self.assertAlmostEqual(plan.y, expected_end[1], delta=2)

    def test_recorded_mouse_calibrator_3d_warp_transition_and_fallback(self):
        client = (0, 0, 3840, 2160)
        vrect = (0, 0, 3840, 2160)

        # 1) 3D locked-camera mode (hidden cursor) applies camera_scale / scale_override.
        cal_3d = RecordedMouseCalibrator(
            camera_scale=0.5,
            cursor_state_fn=lambda: (False, (1920, 1080), False),
            mouse_settings_fn=lambda: (12, 1.5, False),
        )
        cal_3d.prime()
        self.assertEqual(cal_3d.map_slice(40, -10, client, dpi_scale=1.75), (20, -5, "3d"))

        # 2) Software cursor-warp drag (visible cursor pinned at center while raw counts flow) -> 3D mode.
        cal_warp = RecordedMouseCalibrator(
            cursor_state_fn=lambda: (True, (1920, 1080), False),
            mouse_settings_fn=lambda: (10, 1.0, False),
        )
        cal_warp.prime()
        self.assertEqual(
            cal_warp.map_slice(45, -12, client, dpi_scale=1.75, virtual_rect=vrect),
            (45, -12, "3d"),
        )

        # 3) Edge-pinned UI cursor against right border stays UI (0, 0) instead of false 3D warp.
        cal_edge = RecordedMouseCalibrator(
            cursor_state_fn=lambda: (True, (3839, 1080), False),
            mouse_settings_fn=lambda: (10, 1.0, False),
        )
        cal_edge.prime()
        self.assertEqual(
            cal_edge.map_slice(40, 0, client, dpi_scale=1.75, virtual_rect=vrect),
            (0, 0, "ui"),
        )

        # 4) Transition 3D -> UI suppresses fake cursor-unlock teleport jump.
        states = iter([(False, (1920, 1080), False), (True, (2600, 1400), False)])
        cal_tr = RecordedMouseCalibrator(
            cursor_state_fn=lambda: next(states),
            mouse_settings_fn=lambda: (10, 1.0, False),
        )
        cal_tr.prime()
        dx, dy, mode = cal_tr.map_slice(0, 0, client, dpi_scale=1.75)
        self.assertEqual((dx, dy, mode), (0, 0, "transition"))

        # 5) UI fallback when cursor_pos is None inverts MouseMapper's speed * dpi_scale compensation.
        cal_fb = RecordedMouseCalibrator(
            cursor_state_fn=lambda: (True, None, False),
            mouse_settings_fn=lambda: (12, 1.5, False),
        )
        cal_fb.prime()
        # raw=100 * 1.5 * 1.75 = 262.5 physical px on 3840x2160 -> 262.5 * (1920/3840) = 131.25 -> 131
        dx, dy, mode = cal_fb.map_slice(100, 0, client, dpi_scale=1.75)
        self.assertEqual((dx, dy, mode), (131, 0, "ui"))

    def test_recorder_cli_mouse_and_camera_scale_parsing(self):
        args = recorder_cli.parse_args(["--game", "arknights_endfield_cn", "--mouse-scale", "auto", "--camera-scale", "0.5"])
        self.assertIsNone(args._mouse_scale_parsed)
        self.assertEqual(args.camera_scale, 0.5)

    def test_verify_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "arknights_endfield_cn" / "sess_001"
            (sdir / "frames").mkdir(parents=True)
            img = np.zeros((72, 128, 3), dtype=np.uint8)
            ok, buf = cv2.imencode(".jpg", img)
            self.assertTrue(ok)
            (sdir / "frames" / "000000.jpg").write_bytes(buf.tobytes())
            (sdir / "frames" / "000001.jpg").write_bytes(buf.tobytes())
            (sdir / "meta.json").write_text(json.dumps({"game": "arknights_endfield_cn"}), encoding="utf-8")
            rows = [
                {
                    "step": 0, "ts": 100.0, "frame": "frames/000000.jpg", "instruction": "探索",
                    "dx": 30, "dy": 0, "wheel": 0, "slices": [["W"], ["W"], ["W"], ["W"], ["W"], ["W"]],
                    "action_text": format_action_string(30, 0, 0, [["W"]] * 6), "bookmark": True,
                },
                {
                    "step": 1, "ts": 100.2, "frame": "frames/000001.jpg", "instruction": "探索",
                    "dx": 0, "dy": 0, "wheel": 0, "slices": [[], [], [], [], [], []],
                    "action_text": format_action_string(0, 0, 0, [[]] * 6), "bookmark": False,
                },
            ]
            (sdir / "events.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            report = verify_session(sdir)
            self.assertEqual(report["total_steps"], 2)
            self.assertEqual(report["parse_errors"], 0)
            self.assertEqual(report["missing_frames"], 0)
            self.assertEqual(report["idle_steps"], 1)
            self.assertEqual(report["bookmarks"], 1)


class TestTrainingPipeline(unittest.TestCase):
    def test_prepare_dataset_cleaning_pivots_replay_and_episode_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            datasets_dir = root / "datasets"
            out_dir = root / "prepared"
            sdir = datasets_dir / "arknights_endfield_cn" / "sess_a"
            (sdir / "frames").mkdir(parents=True)
            img = np.full((72, 128, 3), 120, dtype=np.uint8)
            _, jpg = cv2.imencode(".jpg", img)
            jpg_bytes = jpg.tobytes()

            events = []
            # Episode 1 (steps 0..29, with menu pivot at step 12) + pause gap + Episode 2 (steps 30..44)
            for i in range(45):
                frel = f"frames/{i:06d}.jpg"
                (sdir / frel).write_bytes(jpg_bytes)
                ts = 1000.0 + i * 0.2 + (5.0 if i >= 30 else 0.0)
                if i == 12:
                    slices = [["M"]] + [[]] * 5
                    dx = 0
                elif i == 22:
                    slices = [["W"]] * 6
                    dx = 420
                else:
                    slices = [["W"]] * 6
                    dx = 10
                events.append({
                    "step": i, "ts": ts, "frame": frel, "instruction": "推进游戏主线剧情",
                    "dx": dx, "dy": 0, "wheel": 0, "slices": slices,
                    "action_text": format_action_string(dx, 0, 0, slices), "bookmark": (i == 35),
                })
            (sdir / "meta.json").write_text(json.dumps({"game": "arknights_endfield_cn"}), encoding="utf-8")
            (sdir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

            # Also create a synthetic replay log from client execution_data format.
            replay_log = root / "replay.jsonl"
            b64_img = base64.b64encode(jpg_bytes).decode("utf-8")
            replay_rows = []
            for i in range(6):
                raw_out = (
                    "<|thought_start|>观察前方路径<|thought_end|>" if i == 0 else ""
                ) + format_action_string(15, 0, 0, [["W"]] * 6)
                replay_rows.append({
                    "observation_index": i,
                    "captured_at_unix": 2000.0 + i * 0.2,
                    "action_status": "executed",
                    "instruction": "推进游戏主线剧情",
                    "processed_frame": b64_img,
                    "raw_output": raw_out,
                    "system_message": {"role": "system", "content": "明日方舟：终末地\n..."},
                })
            replay_log.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in replay_rows) + "\n", encoding="utf-8")

            rc = prepare_dataset.main([
                "--datasets-dir", str(datasets_dir),
                "--output-dir", str(out_dir),
                "--replay-logs", str(replay_log),
                "--replay-ratio", "0.30",
                "--val-ratio", "0.33",
            ])
            self.assertEqual(rc, 0)
            stats = json.loads((out_dir / "stats.json").read_text(encoding="utf-8"))
            self.assertEqual(stats["human_episodes"], 2)
            self.assertGreaterEqual(stats["pivots_detected"], 4)
            self.assertGreater(stats["replay_samples"], 0)
            self.assertGreater(stats["train_samples"], 0)
            self.assertGreater(stats["val_samples"], 0)

            train_eps = {json.loads(l)["episode_key"] for l in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
            val_eps = {json.loads(l)["episode_key"] for l in (out_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
            self.assertTrue(train_eps.isdisjoint(val_eps))

            calib = json.loads((out_dir / "calib_frames.json").read_text(encoding="utf-8"))
            self.assertEqual(len(calib), 45)

    def test_prepare_dataset_filters_black_and_static_loading_keeps_dark_map_ui(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdir = root / "neverness_to_everness_cn" / "sess_load"
            (sdir / "frames").mkdir(parents=True)

            # Frame types: normal gameplay, dark-loading (solid dark top strip), dark-map UI (bright top HUD),
            # and static tip-card loading screen.
            normal_img = np.full((90, 160, 3), 120, dtype=np.uint8)
            normal_img[:, :80] = 80
            dark_load = np.full((90, 160, 3), 8, dtype=np.uint8)
            dark_load[70:, 130:] = 200  # spinning mascot in bottom-right, solid dark top strip
            dark_map = np.full((90, 160, 3), 6, dtype=np.uint8)
            dark_map[4:16, 10:150] = 220  # bright HUD icons in top strip -> must be KEPT!
            tip_load = np.full((90, 160, 3), 30, dtype=np.uint8)
            tip_load[5:20, 10:140] = 180

            def _enc(arr):
                ok, buf = cv2.imencode(".jpg", arr)
                self.assertTrue(ok)
                return buf.tobytes()

            b_norm, b_dload, b_dmap, b_tip = _enc(normal_img), _enc(dark_load), _enc(dark_map), _enc(tip_load)
            events = []
            step = 0

            def add_step(img_bytes, dx=10, keys=None):
                nonlocal step
                frel = f"frames/{step:06d}.jpg"
                (sdir / frel).write_bytes(img_bytes)
                slices = [keys or []] * 6
                events.append({
                    "step": step, "ts": 100.0 + step * 0.2, "frame": frel,
                    "instruction": "推进游戏主线剧情", "dx": dx, "dy": 0, "wheel": 0,
                    "mouse_mode": "3d", "slices": slices,
                    "action_text": format_action_string(dx, 0, 0, slices), "bookmark": False,
                })
                step += 1

            for _ in range(6):
                add_step(b_norm, dx=15, keys=["W"])
            for _ in range(5):  # dark map UI -> MUST be kept!
                add_step(b_dmap, dx=20, keys=[])
            for _ in range(8):  # black loading screen -> MUST be dropped & split episode!
                add_step(b_dload, dx=0, keys=[])
            for _ in range(6):
                add_step(b_norm, dx=12, keys=["W"])
            for _ in range(18):  # static-idle loading screen -> MUST be dropped & split episode!
                add_step(b_tip, dx=0, keys=[])
            for _ in range(6):
                add_step(b_norm, dx=10, keys=["D"])
            for _ in range(4):  # trailing stop-idle jitter -> MUST be trimmed!
                add_step(b_norm, dx=1, keys=[])

            (sdir / "meta.json").write_text(json.dumps({"game": "neverness_to_everness_cn"}), encoding="utf-8")
            (sdir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

            from collections import Counter
            cstats: Counter[str] = Counter()
            _, eps = prepare_dataset.load_recorded_episodes(sdir, cleaning_stats=cstats)
            self.assertEqual(len(eps), 3)
            self.assertEqual([len(ep) for ep in eps], [11, 6, 6])
            self.assertEqual(cstats["dropped_black_loading"], 8)
            self.assertGreaterEqual(cstats["dropped_static_loading"], 17)
            self.assertEqual(cstats["dropped_trailing_idle"], 4)

    def test_lora_target_discovery_and_action_eval(self):
        fake_paths = [
            "model.visual.blocks.0.attn.qkv",
            "model.visual.merger.linear_fc1",
            "model.language_model.layers.0.linear_attn.in_proj_qkvz",
            "model.language_model.layers.0.linear_attn.out_proj",
            "model.language_model.layers.0.mlp.gate_proj",
            "model.language_model.layers.3.self_attn.q_proj",
            "model.language_model.layers.3.self_attn.o_proj",
            "model.mtp.layers.0.mlp.gate_proj",
            "lm_head",
        ]
        targets = train_lora.discover_lora_targets(fake_paths, include_gdn=True, include_merger=False)
        self.assertIn("model.language_model.layers.0.linear_attn.in_proj_qkvz", targets)
        self.assertIn("model.language_model.layers.3.self_attn.q_proj", targets)
        self.assertNotIn("model.visual.blocks.0.attn.qkv", targets)
        self.assertNotIn("model.visual.merger.linear_fc1", targets)
        self.assertNotIn("model.mtp.layers.0.mlp.gate_proj", targets)
        self.assertNotIn("lm_head", targets)

        targets_with_merger = train_lora.discover_lora_targets(fake_paths, include_gdn=False, include_merger=True)
        self.assertIn("model.visual.merger.linear_fc1", targets_with_merger)
        self.assertNotIn("model.language_model.layers.0.linear_attn.in_proj_qkvz", targets_with_merger)

        ref = format_action_string(40, -10, 0, [["W", "Shift"]] * 6)
        pred_good = "<|thought_start|>继续前进<|thought_end|>" + format_action_string(50, -10, 0, [["W", "Shift"]] * 6)
        metrics = train_lora.evaluate_action_predictions([pred_good, "bad output"], [ref, ref])
        self.assertEqual(metrics["protocol_valid_rate"], 0.5)
        self.assertEqual(metrics["thought_rate"], 0.5)
        self.assertEqual(metrics["mouse_mae_dx"], 10.0)
        self.assertEqual(metrics["mouse_mae_dy"], 0.0)

    def test_merge_adapter_spec_parser(self):
        self.assertEqual(merge_lora.parse_adapter_spec(r"D:\models\lora_endfield:0.75"), (r"D:\models\lora_endfield", 0.75))
        self.assertEqual(merge_lora.parse_adapter_spec(r"D:\models\lora_endfield"), (r"D:\models\lora_endfield", 1.0))
        self.assertEqual(merge_lora.parse_adapter_spec("./lora_a:0.5"), ("./lora_a", 0.5))

    def test_merge_preserve_extra_base_assets_keeps_mtp_and_template(self):
        try:
            import torch
            from safetensors import safe_open
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("torch/safetensors not installed in this venv")

        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp) / "base"
            out_dir = Path(tmp) / "merged"
            base_dir.mkdir()
            out_dir.mkdir()

            save_file(
                {
                    "model.layers.0.weight": torch.ones((4, 4), dtype=torch.bfloat16),
                    "mtp.fc.weight": torch.full((4, 4), 2.0, dtype=torch.bfloat16),
                    "mtp.layers.0.input_layernorm.weight": torch.ones((4,), dtype=torch.bfloat16),
                },
                str(base_dir / "model-00001-of-00001.safetensors"),
            )
            (base_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")

            # Simulate HF save_pretrained omitting mtp.* and chat_template.jinja
            save_file(
                {"model.layers.0.weight": torch.full((4, 4), 3.0, dtype=torch.bfloat16)},
                str(out_dir / "model-00001-of-00001.safetensors"),
            )
            (out_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": 32}, "weight_map": {"model.layers.0.weight": "model-00001-of-00001.safetensors"}}),
                encoding="utf-8",
            )

            preserved = merge_lora.preserve_extra_base_assets(base_dir, out_dir)
            self.assertEqual(preserved, ["mtp.fc.weight", "mtp.layers.0.input_layernorm.weight"])
            self.assertTrue((out_dir / "chat_template.jinja").is_file())
            idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertEqual(idx["weight_map"]["mtp.fc.weight"], "model-extra-preserved.safetensors")
            with safe_open(str(out_dir / "model-extra-preserved.safetensors"), framework="pt", device="cpu") as f:
                self.assertTrue(torch.equal(f.get_tensor("mtp.fc.weight"), torch.full((4, 4), 2.0, dtype=torch.bfloat16)))

    def test_resolve_frame_path_and_portable_bundle_roundtrip(self):
        import zipfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s1 = root / "datasets" / "game_a" / "sess_a" / "frames"
            s2 = root / "datasets" / "game_b" / "sess_b" / "frames"
            s1.mkdir(parents=True)
            s2.mkdir(parents=True)

            # Two kept frames (same basename 000000.jpg in two sessions!) and one discarded frame
            f1 = s1 / "000000.jpg"
            f2 = s2 / "000000.jpg"
            f_discard = s1 / "000001.jpg"
            f1.write_bytes(b"\xff\xd8\xff\xe0keep_a")
            f2.write_bytes(b"\xff\xd8\xff\xe0keep_b")
            f_discard.write_bytes(b"\xff\xd8\xff\xe0discard")

            prep = root / "prepared"
            prep.mkdir()
            train_row = {
                "id": "ep0_s0",
                "game": "game_a",
                "system_prompt": "sys",
                "history": [{"frame_path": str(f1), "assistant": "<|action_start|>0 0 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|>"}],
                "current_frame": str(f2),
                "target": "<|action_start|>0 0 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|>",
            }
            val_row = dict(train_row, id="ep1_s0", history=[], current_frame=str(f1))
            (prep / "train.jsonl").write_text(json.dumps(train_row) + "\n", encoding="utf-8")
            (prep / "val.jsonl").write_text(json.dumps(val_row) + "\n", encoding="utf-8")
            (prep / "calib_frames.json").write_text(json.dumps([str(f1), str(f2)]), encoding="utf-8")
            (prep / "stats.json").write_text(json.dumps({"kept": 2}), encoding="utf-8")

            bundle_zip = root / "bundle.zip"
            summary = pack_upload_bundle.pack_bundle(prep, bundle_zip)
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["unique_frames_verified"], 2)
            self.assertEqual(summary["embedded_code_files"], len(pack_upload_bundle._EMBEDDED_CODE_FILES))

            # Extract into a brand-new simulated Linux/Colab directory and verify path resolution
            extracted = root / "colab_ssd"
            with zipfile.ZipFile(bundle_zip, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("frames/sess_a/000000.jpg", names)
                self.assertIn("frames/sess_b/000000.jpg", names)
                self.assertNotIn("frames/sess_a/000001.jpg", names)
                self.assertIn("repo/training/train_lora.py", names)
                self.assertIn("repo/training/merge_lora.py", names)
                self.assertIn("repo/client/lumine2_client/model/action_protocol.py", names)
                zf.extractall(extracted)

            # Verify embedded train_lora.py runs cleanly standalone from extracted/repo
            import subprocess
            proc = subprocess.run(
                [sys.executable, str(extracted / "repo" / "training" / "train_lora.py"), "--help"],
                capture_output=True,
                text=True,
                env={"PATH": "", "SYSTEMROOT": r"C:\Windows"},
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("--data-root", proc.stdout)

            # Delete original datasets dir to prove zero fallback to original Windows paths!
            f1.unlink()
            f2.unlink()

            ext_train = json.loads((extracted / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(ext_train["history"][0]["frame_path"], "frames/sess_a/000000.jpg")
            self.assertEqual(ext_train["current_frame"], "frames/sess_b/000000.jpg")
            resolved_a = train_lora.resolve_frame_path(ext_train["history"][0]["frame_path"], data_root=extracted)
            resolved_b = train_lora.resolve_frame_path(ext_train["current_frame"], data_root=extracted)
            self.assertEqual(resolved_a.read_bytes(), b"\xff\xd8\xff\xe0keep_a")
            self.assertEqual(resolved_b.read_bytes(), b"\xff\xd8\xff\xe0keep_b")

            # Also verify Windows absolute path remapping via --data-root onto the extracted directory!
            win_abs = r"D:\Code\Lumine2\datasets\game_a\sess_a\frames\000000.jpg"
            resolved_win = train_lora.resolve_frame_path(win_abs, data_root=extracted)
            self.assertEqual(resolved_win.read_bytes(), b"\xff\xd8\xff\xe0keep_a")

    def test_distillation_context_sampling_keybindings_and_quality_filter(self):
        # 1) Multi-scale teacher frame sampling (-6s, -3s, -1s, -0.2s, 0s) + +1.2s future frame.
        ep = [
            {
                "step": i,
                "ts": 100.0 + i * 0.2,
                "frame_abs": f"/frames/{i:06d}.jpg",
                "dx": 10,
                "dy": 0,
                "wheel": 0,
                "slices": [["RB", "W"]] * 6,
            }
            for i in range(45)
        ]
        past, future = prepare_dataset.select_teacher_context_frames(ep, 35)
        self.assertEqual([p for p, _ in past], [
            "/frames/000005.jpg",
            "/frames/000020.jpg",
            "/frames/000030.jpg",
            "/frames/000034.jpg",
            "/frames/000035.jpg",
        ])
        self.assertEqual([dt for _, dt in past], [-6.0, -3.0, -1.0, -0.2, 0.0])
        self.assertEqual(future, ("/frames/000041.jpg", 1.2))

        # Near end of episode -> no future frame.
        past_end, future_end = prepare_dataset.select_teacher_context_frames(ep, 44)
        self.assertIsNone(future_end)
        self.assertEqual(past_end[-1], ("/frames/000044.jpg", 0.0))

        # 2) Action summary annotates RB/LB as PC mouse buttons so teacher never hallucinates gamepad.
        summary_zh = prepare_dataset._summarize_upcoming_actions(ep, 0, horizon=5, language="zh")
        self.assertIn("RB(鼠标右键)", summary_zh)

        # 3) Keybinding extractor reads PC keybinding section cleanly.
        guide = prepare_dataset.extract_keybinding_guide("arknights_endfield_cn")
        self.assertIn("向前移动: W", guide)
        self.assertNotIn("严禁寻访", guide)

        # 4) Quality filter accepts clean thoughts and rejects gamepad/loading hallucinations & SKIP.
        good, err = prepare_dataset.validate_synthesized_thought(
            "<|thought_start|>前方平台右侧有楼梯，我按右键冲刺并调整视角上楼继续推进主线。<|thought_end|>"
        )
        self.assertIsNone(err)
        self.assertTrue(good and good.startswith("前方平台"))

        for bad_text, expected_prefix in [
            ("SKIP", "skipped_by_teacher"),
            ("我准备按住肩键并把光标移向左侧查看路线。", "forbidden:肩键"),
            ("当前仍是加载界面，底部进度条还没走完，我先不操作。", "forbidden:加载界面"),
            ("太短了", "too_short"),
        ]:
            cleaned, reject = prepare_dataset.validate_synthesized_thought(bad_text)
            self.assertIsNone(cleaned, msg=f"Expected rejection for {bad_text!r}")
            self.assertEqual(reject, expected_prefix)

    def test_train_lora_thought_weighting_and_oversampling(self):
        # Build 6 contiguous episode rows where row 2 has a distilled thought.
        rows = []
        act = format_action_string(10, 0, 0, [["W"]] * 6)
        ep_targets = [
            (f"<|thought_start|>前方有缺口先绕行<|thought_end|>{act}" if i == 2 else act)
            for i in range(6)
        ]
        for i in range(6):
            hist = [
                {"frame_path": f"frames/{j:06d}.jpg", "assistant": ep_targets[j], "has_thought": (j == 2)}
                for j in range(i)
            ]
            rows.append({
                "id": f"ep0_s{i}",
                "episode_key": "ep0",
                "history": hist,
                "current_frame": f"frames/{i:06d}.jpg",
                "target": ep_targets[i],
                "has_thought": (i == 2),
            })

        packed = train_lora.pack_episode_rows(rows, pack_turns=3)
        self.assertEqual(len(packed), 2)
        self.assertEqual(packed[0]["supervised_thought_count"], 1)
        self.assertEqual(packed[1]["supervised_thought_count"], 0)

        oversampled = train_lora.oversample_thought_rows(packed, factor=2)
        self.assertEqual(len(oversampled), 3)
        self.assertEqual(sum(1 for r in oversampled if r["supervised_thought_count"] > 0), 2)

        # Span token weights assign thought_loss_weight to <|thought_start|>.. before <|action_start|>,
        # and action_loss_weight to <|action_start|>..<|im_end|>.
        # Sequence: [prompt..., TH_START=900, 10, 11, ACT_START=901, 20, 21, IM_END=999,
        #            ..., ACT_START=901, 30, IM_END=999]
        seq = [1, 2, 900, 10, 11, 901, 20, 21, 999, 5, 901, 30, 999]
        spans = [(2, 8), (10, 12)]
        segs = train_lora.compute_span_token_weights(
            seq,
            spans,
            action_start_ids=[901],
            thought_start_ids=[900],
            action_loss_weight=1.25,
            thought_loss_weight=1.5,
        )
        self.assertEqual(segs, [
            (2, 4, 1.5),   # thought tokens
            (5, 8, 1.25),  # action tokens after thought
            (10, 12, 1.25),  # action-only turn
        ])

        # Selective gradient checkpointing layer selection & VRAM auto-resolution (80G+ focus).
        self.assertEqual(train_lora.resolve_grad_ckpt_ratio("auto", vram_gib=96.0), 0.65)
        self.assertEqual(train_lora.resolve_grad_ckpt_ratio("auto", vram_gib=80.0), 0.75)
        self.assertEqual(train_lora.resolve_grad_ckpt_ratio("auto", vram_gib=48.0), 1.0)
        self.assertEqual(train_lora.resolve_grad_ckpt_ratio("auto", vram_gib=24.0), 1.0)
        self.assertEqual(train_lora.resolve_grad_ckpt_ratio("0.0", vram_gib=80.0), 0.0)
        self.assertEqual(len(train_lora.select_checkpointed_layer_indices(32, 0.75)), 24)
        self.assertEqual(train_lora.select_checkpointed_layer_indices(32, 0.25), {0, 4, 8, 12, 16, 20, 24, 28})
        self.assertEqual(train_lora.select_checkpointed_layer_indices(32, 0.0), set())
        self.assertEqual(len(train_lora.select_checkpointed_layer_indices(32, 1.0)), 32)

    def test_train_lora_mtp_cli_and_bundle_inclusion(self):
        args = train_lora.parse_args([
            "--base-model", "LumineResearch/Lumine2",
            "--train-file", "train.jsonl",
            "--output-dir", "out_lora",
            "--train-mtp",
            "--mtp-lr", "4e-5",
            "--mtp-hops", "3",
            "--mtp-kl-weight", "0.85",
        ])
        self.assertTrue(args.train_mtp)
        self.assertAlmostEqual(args.mtp_lr, 4e-5)
        self.assertEqual(args.mtp_hops, 3)
        self.assertAlmostEqual(args.mtp_kl_weight, 0.85)
        self.assertIn("training/mtp_align.py", pack_upload_bundle._EMBEDDED_CODE_FILES)

    def test_mtp_align_forward_3hop_distillation_and_merge_override(self):
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
            from safetensors import safe_open
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("torch/safetensors not installed in this environment")

        import mtp_align

        torch.manual_seed(123)
        hidden, inter, qh, kvh, hd, vocab = 64, 128, 4, 2, 16, 96
        mtp = mtp_align.Qwen3_5MTPModule(
            hidden_size=hidden,
            intermediate_size=inter,
            num_attention_heads=qh,
            num_key_value_heads=kvh,
            head_dim=hd,
            partial_rotary_factor=0.25,
            rms_norm_eps=1e-6,
        )
        exported = mtp.export_state_dict_bf16()
        self.assertEqual(tuple(sorted(exported.keys())), mtp_align.MTP_TENSOR_KEYS)

        # Verify 3-hop alignment loss produces finite gradients on all 15 MTP tensors,
        # leaves trunk tensors untouched, and reduces loss over optimization steps.
        seq_len = 24
        embed = nn.Embedding(vocab, hidden)
        lm_head = nn.Linear(hidden, vocab, bias=False)
        for p in (*embed.parameters(), *lm_head.parameters()):
            p.requires_grad_(False)

        input_ids = torch.randint(0, vocab, (1, seq_len), dtype=torch.long)
        trunk_hidden = torch.randn(1, seq_len, hidden, requires_grad=True)
        # Supervised assistant spans: thought span [8..13] (2-hop, T=0.75) and action span [17..22] (3-hop, T=1.0).
        pred_indices = torch.tensor([8, 9, 10, 11, 12, 13, 17, 18, 19, 20, 21, 22], dtype=torch.long)
        target_labels = input_ids[0, pred_indices + 1]
        target_weights = torch.full((pred_indices.numel(),), 1.25, dtype=torch.float32)
        target_is_thought = torch.tensor([True] * 6 + [False] * 6, dtype=torch.bool)
        trunk_logits_sup = lm_head(trunk_hidden[0, pred_indices]).detach().requires_grad_(True)

        opt = torch.optim.AdamW(mtp.parameters(), lr=3e-3)
        losses = []
        for step_i in range(4):
            opt.zero_grad(set_to_none=True)
            loss, metrics = mtp_align.compute_mtp_alignment_loss(
                mtp,
                lm_head,
                embed,
                input_ids=input_ids,
                trunk_hidden=trunk_hidden,
                trunk_logits_sup=trunk_logits_sup,
                pred_indices=pred_indices,
                target_labels=target_labels,
                target_weights=target_weights,
                is_thought_mask=target_is_thought,
                mtp_hops=3,
                mtp_reasoning_hops=2,
                mtp_action_temp=1.0,
                mtp_reasoning_temp=0.75,
                kl_weight=0.8,
                kl_chunk_size=4,
            )
            self.assertTrue(torch.isfinite(loss).item())
            self.assertIn("hop1_top1", metrics)
            self.assertIn("hop2_top1", metrics)
            self.assertIn("hop3_top1", metrics)
            loss.backward()
            if step_i == 0:
                self.assertIsNone(trunk_hidden.grad)
                self.assertIsNone(trunk_logits_sup.grad)
                for name, p in mtp.named_parameters():
                    self.assertIsNotNone(p.grad, f"Missing gradient on mtp.{name}")
                    self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite gradient on mtp.{name}")
            opt.step()
            losses.append(float(loss.detach()))
        self.assertLess(losses[-1], losses[0], f"Expected MTP loss to decrease: {losses}")

        # Verify merge_lora overrides stale base mtp.* with aligned adapter mtp_weights.safetensors
        # (both single-adapter and weighted multi-adapter).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "base"
            out_dir = root / "merged"
            ad1 = root / "adapter1"
            ad2 = root / "adapter2"
            for d in (base_dir, out_dir, ad1, ad2):
                d.mkdir(parents=True, exist_ok=True)

            base_mtp = {k: torch.zeros_like(v) for k, v in exported.items()}
            save_file({"trunk.weight": torch.ones(4, 4, dtype=torch.bfloat16), **base_mtp}, str(base_dir / "model-00001-of-00001.safetensors"))
            save_file({"trunk.weight": torch.ones(4, 4, dtype=torch.bfloat16)}, str(out_dir / "model-00001-of-00001.safetensors"))
            (out_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": 32}, "weight_map": {"trunk.weight": "model-00001-of-00001.safetensors"}}),
                encoding="utf-8",
            )
            mtp_a1 = {k: torch.full_like(v, 2.0) for k, v in exported.items()}
            mtp_a2 = {k: torch.full_like(v, 6.0) for k, v in exported.items()}
            save_file(mtp_a1, str(ad1 / mtp_align.MTP_WEIGHTS_FILENAME))
            save_file(mtp_a2, str(ad2 / mtp_align.MTP_WEIGHTS_FILENAME))

            # Weighted average: 0.75 * 2.0 + 0.25 * 6.0 = 3.0
            combined = merge_lora.load_aligned_mtp_tensors([(str(ad1), 0.75), (str(ad2), 0.25)])
            self.assertEqual(set(combined.keys()), set(mtp_align.MTP_TENSOR_KEYS))
            self.assertTrue(torch.allclose(combined["mtp.fc.weight"].float(), torch.full_like(exported["mtp.fc.weight"], 3.0).float()))

            preserved = merge_lora.preserve_extra_base_assets(base_dir, out_dir, override_tensors=combined)
            self.assertEqual(tuple(preserved), mtp_align.MTP_TENSOR_KEYS)
            with safe_open(str(out_dir / "model-extra-preserved.safetensors"), framework="pt", device="cpu") as f:
                saved_fc = f.get_tensor("mtp.fc.weight")
                self.assertTrue(torch.allclose(saved_fc.float(), torch.full_like(saved_fc, 3.0).float()))
            idx_after = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertEqual(idx_after["weight_map"]["mtp.fc.weight"], "model-extra-preserved.safetensors")

            # Verify attenuated single-adapter weight (<1.0) interpolates against base_dir mtp.* tensors!
            base_mtp_ones = {k: torch.full_like(v, 10.0) for k, v in exported.items()}
            save_file(
                {"trunk.weight": torch.ones(4, 4, dtype=torch.bfloat16), **base_mtp_ones},
                str(base_dir / "model-00001-of-00001.safetensors"),
            )
            # 0.25 * 2.0 (ad1) + 0.75 * 10.0 (base) = 8.0
            interp_single = merge_lora.load_aligned_mtp_tensors([(str(ad1), 0.25)], base_dir=base_dir)
            self.assertTrue(
                torch.allclose(
                    interp_single["mtp.fc.weight"].float(),
                    torch.full_like(exported["mtp.fc.weight"], 8.0).float(),
                )
            )

    def test_sawtooth_context_burn_in_packing_budget_trim_and_token_norm(self):
        import ast

        act = format_action_string(12, 0, 0, [["W"]] * 6)
        # Episode of 20 steps: thoughts at s0 and s11; actions everywhere else.
        ep = []
        for i in range(20):
            ep.append({
                "step": i,
                "ts": 100.0 + i * 0.2,
                "frame_abs": f"/frames/{i:06d}.jpg",
                "instruction": "推进游戏主线剧情",
                "action_text": act,
                "thought": (f"第{i}步关键路线规划" if i in (0, 11) else ""),
                "game": "arknights_endfield_cn",
                "session_id": "sess_saw",
                "source": "human",
            })

        # 1) prepare_dataset.build_sft_samples matches SASH ReasoningHistory sawtooth compaction & <history_rounds>=15
        samples = prepare_dataset.build_sft_samples(
            [ep],
            action_window_frames=8,
            reasoning_history_rounds=6,
            prompt_history_rounds=15,
            sawtooth_context=True,
        )
        self.assertEqual(len(samples), 20)
        self.assertIn("最多 15 轮曾触发思考的历史记录", samples[0]["system_prompt"])
        # At s11 (thought turn): history has protected [s0] + sliding continuous actions [s4..s10] (7 frames -> 8 with s11)
        self.assertEqual(
            [h["frame_path"] for h in samples[11]["history"]],
            ["/frames/000000.jpg"] + [f"/frames/{j:06d}.jpg" for j in range(4, 11)],
        )
        # At s12 (immediately AFTER thought s11): SASH sawtooth clears s1..s10, leaving ONLY protected thoughts [s0, s11]!
        self.assertEqual(
            [h["frame_path"] for h in samples[12]["history"]],
            ["/frames/000000.jpg", "/frames/000011.jpg"],
        )
        # At s14: protected thoughts [s0, s11] + new continuous segment [s12, s13]
        self.assertEqual(
            [h["frame_path"] for h in samples[14]["history"]],
            ["/frames/000000.jpg", "/frames/000011.jpg", "/frames/000012.jpg", "/frames/000013.jpg"],
        )

        # 2) Even if fed legacy non-sawtooth samples (with <history_rounds>=6), train_lora.pack_episode_rows
        #    reconstructs exact sawtooth segments, prepends continuous burn-in frames, and rewrites prompt rounds -> 15!
        legacy_samples = prepare_dataset.build_sft_samples(
            [ep],
            action_window_frames=6,
            reasoning_history_rounds=6,
            prompt_history_rounds=6,
            sawtooth_context=False,
        )
        self.assertIn("最多 6 轮曾触发思考的历史记录", legacy_samples[0]["system_prompt"])

        packed = train_lora.pack_episode_rows(
            legacy_samples,
            pack_turns=4,
            sawtooth_context=True,
            context_prefix_frames=4,
            min_prefix_frames=None,
            reasoning_history_rounds=6,
            align_prompt_history_rounds=15,
            seed=42,
        )
        # Segments:
        # - Seg A [s0]: 1 chunk (s0, sup=1)
        # - Seg B [s1..s11] (11 turns): 3 chunks -> [s1..s4] (sup=4, burn=0), [s5..s8] (sup=4, burn=4: s1..s4), [s9..s11] (sup=3, burn=4: s5..s8)
        # - Seg C [s12..s19] (8 turns): 2 chunks -> [s12..s15] (sup=4, burn=0), [s16..s19] (sup=4, burn=4: s12..s15)
        self.assertEqual(len(packed), 6)
        self.assertEqual(sum(r["supervise_turns"] for r in packed), 20)
        self.assertIn("最多 15 轮曾触发思考的历史记录", packed[0]["system_prompt"])

        # Mid-segment chunk [s5..s8] MUST carry 4 continuous burn-in frames [s1..s4] after thought [s0] (zero blind gap!)
        chunk_b2 = packed[2]
        self.assertEqual(chunk_b2["current_frame"], "/frames/000008.jpg")
        self.assertEqual(chunk_b2["supervise_turns"], 4)
        self.assertEqual(chunk_b2["burn_in_turns"], 4)
        self.assertEqual(
            [h["frame_path"] for h in chunk_b2["history"]],
            ["/frames/000000.jpg"] + [f"/frames/{j:06d}.jpg" for j in range(1, 8)],
        )

        # Post-compaction chunk [s12..s15] MUST NOT leak s1..s10; sees only thoughts [s0, s11] + [s12..s14]
        chunk_c1 = packed[4]
        self.assertEqual(chunk_c1["current_frame"], "/frames/000015.jpg")
        self.assertEqual(chunk_c1["supervise_turns"], 4)
        self.assertEqual(chunk_c1["burn_in_turns"], 0)
        self.assertEqual(
            [h["frame_path"] for h in chunk_c1["history"]],
            ["/frames/000000.jpg", "/frames/000011.jpg", "/frames/000012.jpg", "/frames/000013.jpg", "/frames/000014.jpg"],
        )

        # Variable-window sampling varies burn-in length across seeds while keeping total packed count & supervised turns invariant.
        packed_var1 = train_lora.pack_episode_rows(
            legacy_samples, pack_turns=4, sawtooth_context=True,
            context_prefix_frames=6, min_prefix_frames=2, seed=7,
        )
        packed_var2 = train_lora.pack_episode_rows(
            legacy_samples, pack_turns=4, sawtooth_context=True,
            context_prefix_frames=6, min_prefix_frames=2, seed=99,
        )
        self.assertEqual(len(packed_var1), len(packed))
        self.assertEqual(len(packed_var2), len(packed))
        self.assertEqual(sum(r["supervise_turns"] for r in packed_var1), 20)
        for r in packed_var1:
            if r["burn_in_turns"] > 0:
                self.assertGreaterEqual(r["burn_in_turns"], 2)
                self.assertLessEqual(r["burn_in_turns"], 6)

        # 3) trim_history_to_budget protects newest 2 plan thoughts first, then slides oldest burn-in actions,
        #    and leaves supervised turns untouched until prefix is empty.
        hist_budget = [
            {"frame_path": "t0", "assistant": "<|thought_start|>old0<|thought_end|>", "has_thought": True},
            {"frame_path": "t1", "assistant": "<|thought_start|>old1<|thought_end|>", "has_thought": True},
            {"frame_path": "t2", "assistant": "<|thought_start|>plan<|thought_end|>", "has_thought": True},
            {"frame_path": "b0", "assistant": act, "has_thought": False},
            {"frame_path": "b1", "assistant": act, "has_thought": False},
            {"frame_path": "s0", "assistant": act, "has_thought": False},
            {"frame_path": "s1", "assistant": act, "has_thought": False},
        ]
        # supervise_turns=3 -> s0, s1 + current_frame are supervised (sup_hist=2).
        h1, sup1 = train_lora.trim_history_to_budget(hist_budget, supervise_turns=3, keep_recent_thoughts=2)
        self.assertEqual([x["frame_path"] for x in h1], ["t1", "t2", "b0", "b1", "s0", "s1"])
        self.assertEqual(sup1, 3)
        h2, sup2 = train_lora.trim_history_to_budget(h1, supervise_turns=sup1, keep_recent_thoughts=2)
        self.assertEqual([x["frame_path"] for x in h2], ["t1", "t2", "b1", "s0", "s1"])
        self.assertEqual(sup2, 3)
        h3, sup3 = train_lora.trim_history_to_budget(h2, supervise_turns=sup2, keep_recent_thoughts=2)
        self.assertEqual([x["frame_path"] for x in h3], ["t1", "t2", "s0", "s1"])
        self.assertEqual(sup3, 3)
        h4, sup4 = train_lora.trim_history_to_budget(h3, supervise_turns=sup3, keep_recent_thoughts=2)
        self.assertEqual([x["frame_path"] for x in h4], ["t2", "s0", "s1"])
        self.assertEqual(sup4, 3)

        # 4) Token-level grad_accum window denominator eliminates 10x tail inflation.
        fake_batches = [
            {"target_weights": [1.25] * 100},  # full 8-turn chunk (denom = 125.0)
            {"target_weights": [1.25] * 10},   # 1-turn tail chunk (denom = 12.5)
            {"target_weights": [2.0] * 20},    # leftover final micro-batch (denom = 40.0)
        ]
        windows = list(train_lora.iter_grad_accum_windows(fake_batches, grad_accum=2))
        self.assertEqual([len(w) for w in windows], [2, 1])
        self.assertAlmostEqual(train_lora.compute_window_token_denom(windows[0]), 137.5)
        self.assertAlmostEqual(train_lora.compute_window_token_denom(windows[1]), 40.0)

        # 5) Validate Lumine2_Colab_LoRA_SFT.ipynb JSON structure and Python AST of every code cell.
        nb_path = REPO_ROOT / "colab" / "Lumine2_Colab_LoRA_SFT.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 8)
        for ci, cell in enumerate(code_cells):
            lines = [
                ((ln[: len(ln) - len(ln.lstrip())] + "pass") if ln.lstrip().startswith("!") else ln)
                for ln in "".join(cell.get("source", [])).splitlines()
            ]
            ast.parse("\n".join(lines), filename=f"Lumine2_Colab_LoRA_SFT_cell_{ci}.py")

    def test_manual_thoughts_drop_ranges_categories_and_annotator_roundtrip(self):
        from unittest import mock
        import annotate_thoughts
        from lumine2_client.recorder import cli as rec_cli

        parsed = rec_cli.parse_args(["--game", "wuthering_waves_cn", "--category", "recovery"])
        self.assertEqual(parsed.category, "recovery")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            datasets_dir = root / "datasets"
            out_dir = root / "prepared"
            sdir = datasets_dir / "wuthering_waves_cn" / "ww_recovery_01"
            (sdir / "frames").mkdir(parents=True)

            img = np.full((72, 128, 3), 120, dtype=np.uint8)
            _, jpg = cv2.imencode(".jpg", img)
            jpg_bytes = jpg.tobytes()

            events = []
            for i in range(25):
                frel = f"frames/{i:06d}.jpg"
                (sdir / frel).write_bytes(jpg_bytes)
                slices = [["X"]] * 6 if i == 14 else [["W"]] * 6
                dx = 500 if i == 15 else 15
                events.append({
                    "step": i, "ts": 100.0 + i * 0.2, "frame": frel,
                    "instruction": "推进游戏主线剧情",
                    "dx": dx, "dy": 0, "wheel": 0, "slices": slices,
                    "action_text": format_action_string(dx, 0, 0, slices),
                    "bookmark": (i == 14),
                })
            (sdir / "meta.json").write_text(
                json.dumps({"game": "wuthering_waves_cn", "category": "quest", "total_steps": 25}),
                encoding="utf-8",
            )
            (sdir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

            # Use annotate_thoughts web backend helpers to save manual_thoughts.json
            sessions = annotate_thoughts.list_sessions(datasets_dir)
            self.assertEqual(len(sessions), 1)
            rel_id = sessions[0]["id"]

            manual_text = "前方岩壁死角封死，先按X松墙并大幅转身180度向后撤出夹道，到开阔处再绕行。"
            save_res = annotate_thoughts.save_session_annotations(
                datasets_dir,
                rel_id,
                {
                    "category": "recovery",
                    "instruction": "死胡同脱困并绕路前进",
                    "drop_ranges": [[7, 11]],  # drop stuck-fidgeting frames 7..11, splitting into 0..6 & 12..24
                    "thoughts": {
                        "0": "SKIP",            # suppress auto-pivot at step 0
                        "14": manual_text,      # force manual recovery thought at step 14
                    },
                },
            )
            self.assertEqual(save_res["thoughts_count"], 1)
            self.assertEqual(save_res["skips_count"], 1)
            self.assertEqual(save_res["drop_ranges_count"], 1)

            reloaded = annotate_thoughts.load_session_payload(datasets_dir, rel_id)
            self.assertEqual(reloaded["category"], "recovery")
            self.assertEqual(reloaded["instruction"], "死胡同脱困并绕路前进")
            self.assertEqual(reloaded["thoughts"]["14"], manual_text)
            self.assertEqual(reloaded["thoughts"]["0"], "SKIP")

            # Pre-seed a conflicting thought_cache entry for step 14 to prove manual_thoughts.json wins even with --force-resynth.
            out_dir.mkdir(parents=True)
            (out_dir / "thought_cache.jsonl").write_text(
                json.dumps({"key": "ww_recovery_01:14", "thought": "旧的自动缓存思考，不应覆盖手动标注"}) + "\n",
                encoding="utf-8",
            )

            rc = prepare_dataset.main([
                "--datasets-dir", str(datasets_dir),
                "--output-dir", str(out_dir),
                "--val-ratio", "0",
                "--manual-only-categories", "recovery",
            ])
            self.assertEqual(rc, 0)
            stats = json.loads((out_dir / "stats.json").read_text(encoding="utf-8"))
            self.assertEqual(stats["human_episodes"], 2)  # split cleanly across drop_ranges 7..11!
            self.assertEqual(stats["cleaning"]["dropped_manual_ranges"], 5)
            self.assertEqual(stats["manual_thoughts_applied"], 1)
            self.assertEqual(stats["manual_skips_applied"], 1)
            self.assertEqual(stats["categories"], {"recovery": 20})

            rows = [json.loads(l) for l in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            by_id = {r["id"]: r for r in rows}
            # Steps 7..11 must be absent.
            for dropped_s in range(7, 12):
                self.assertFalse(any(k.endswith(f"_s{dropped_s}") for k in by_id))
            # Step 0 must have no thought (manual SKIP).
            row0 = next(r for k, r in by_id.items() if k.endswith("_s0"))
            self.assertFalse(row0["has_thought"])
            self.assertEqual(row0["instruction"], "死胡同脱困并绕路前进")
            # Step 14 must have our exact manual recovery thought.
            row14 = next(r for k, r in by_id.items() if k.endswith("_s14"))
            self.assertTrue(row14["has_thought"])
            self.assertIn(f"<|thought_start|>{manual_text}<|thought_end|>", row14["target"])

            # Verify WebUI loads thought_cache.jsonl AND supports on-demand single-frame Teacher synthesis.
            cache_file = out_dir / "thought_cache.jsonl"
            tcache = annotate_thoughts.load_teacher_cache([cache_file])
            payload_with_cache = annotate_thoughts.load_session_payload(
                datasets_dir, rel_id, teacher_cache=tcache, synth_configured=True, synth_model="test-teacher",
            )
            self.assertEqual(payload_with_cache["teacher_thoughts"]["14"], "旧的自动缓存思考，不应覆盖手动标注")
            self.assertEqual(payload_with_cache["thoughts"]["14"], manual_text)

            captured_kwargs = {}
            def _fake_synth(**kwargs):
                captured_kwargs.update(kwargs)
                return "我正面对围墙死角无法前进，先按X松墙并大幅转身撤离到开阔通道再继续绕路。"

            with mock.patch.object(annotate_thoughts, "_synthesize_thought_via_api", side_effect=_fake_synth):
                synth_res = annotate_thoughts.synthesize_single_step(
                    datasets_dir=datasets_dir,
                    rel_session=rel_id,
                    step_id=20,
                    api_url="https://example.invalid/v1/responses",
                    model="test-teacher",
                    api_key="sk-test",
                    category="recovery",
                    instruction="死胡同脱困并绕路前进",
                    extra_hint="强调转身撤离",
                    teacher_cache=tcache,
                    write_cache_path=cache_file,
                )
            self.assertEqual(synth_res["step"], 20)
            self.assertIn("大幅转身撤离", synth_res["thought"])
            self.assertEqual(captured_kwargs["category"], "recovery")
            self.assertEqual(captured_kwargs["extra_hint"], "强调转身撤离")
            self.assertEqual(captured_kwargs["prev_thought"], manual_text)
            self.assertEqual(tcache["ww_recovery_01:20"], synth_res["thought"])
            reloaded_cache = annotate_thoughts.load_teacher_cache([cache_file])
            self.assertEqual(reloaded_cache["ww_recovery_01:20"], synth_res["thought"])

            # Verify mild category oversampling (fractional 1.5x + 2.0x) and causal-conv1d-aware grad_ckpt_ratio.
            factors = train_lora.parse_category_oversample("explore=1.5,recovery=2.0,quest=1.0")
            self.assertEqual(factors, {"explore": 1.5, "recovery": 2.0})
            sample_rows = [
                {"id": f"q{i}", "category": "quest", "supervised_thought_count": 0} for i in range(10)
            ] + [
                {"id": f"e{i}", "category": "explore", "supervised_thought_count": 1 if i == 0 else 0} for i in range(4)
            ] + [
                {"id": f"r{i}", "category": "recovery", "supervised_thought_count": 0} for i in range(3)
            ]
            over = train_lora.oversample_category_rows(sample_rows, factors, seed=42)
            # quest=10 (unchanged), explore=4 + 2 (1.5x), recovery=3 + 3 (2.0x) -> total 22
            self.assertEqual(len(over), 22)
            self.assertEqual(sum(1 for r in over if r["category"] == "quest"), 10)
            self.assertEqual(sum(1 for r in over if r["category"] == "explore"), 6)
            self.assertEqual(sum(1 for r in over if r["category"] == "recovery"), 6)
            # Thought-bearing explore row e0 is included in the fractional extra half.
            self.assertEqual(sum(1 for r in over if r["id"] == "e0"), 2)

            self.assertEqual(train_lora.resolve_grad_ckpt_ratio("auto", vram_gib=95.0, has_causal_conv1d=True), 0.50)
            self.assertEqual(train_lora.resolve_grad_ckpt_ratio("auto", vram_gib=95.0, has_causal_conv1d=False), 0.65)
            self.assertEqual(train_lora.resolve_grad_ckpt_ratio("auto", vram_gib=80.0, has_causal_conv1d=True), 0.65)
            self.assertEqual(train_lora.resolve_grad_ckpt_ratio("auto", vram_gib=80.0, has_causal_conv1d=False), 0.75)
            self.assertEqual(train_lora.resolve_grad_ckpt_ratio("auto", vram_gib=40.0, has_causal_conv1d=True), 1.0)


if __name__ == "__main__":
    unittest.main()
