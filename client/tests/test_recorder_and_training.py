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

from lumine2_client.model.action_protocol import parse_output
from lumine2_client.recorder.capture_session import verify_session
from lumine2_client.recorder.raw_input import (
    PROTOCOL_VK_MAP,
    KeyStatePoller,
    RawMouseAccumulator,
    format_action_string,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import merge_lora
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


if __name__ == "__main__":
    unittest.main()
