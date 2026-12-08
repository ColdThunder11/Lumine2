"""Unit tests for local SharedMemory raw RGB transport, Q90 JPEG fallback, and async StepLogger encoding."""

from __future__ import annotations

import base64
import io
import json
from multiprocessing import shared_memory
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

import numpy as np

from lumine2_client.model.action_protocol import parse_output
from lumine2_client.model.client import ModelClient
from lumine2_client.model.inference import infer_action, process_frame
from lumine2_client.model.shm_transport import LocalShmFrameTransport
from lumine2_client.step_log import StepLogger, format_record


class TestLocalShmTransport(unittest.TestCase):
    def test_write_bgr_frame_converts_to_rgb_in_double_buffer(self):
        transport = LocalShmFrameTransport(slots=2, max_width=128, max_height=96)
        try:
            bgr1 = np.full((48, 64, 3), [10, 20, 30], dtype=np.uint8)
            bgr2 = np.full((48, 64, 3), [40, 50, 60], dtype=np.uint8)
            url1 = transport.write_bgr_frame(bgr1)
            url2 = transport.write_bgr_frame(bgr2)
            self.assertIsNotNone(url1)
            self.assertIsNotNone(url2)

            p1 = urlsplit(url1)
            p2 = urlsplit(url2)
            q1 = parse_qs(p1.query)
            q2 = parse_qs(p2.query)
            self.assertEqual(p1.scheme, "shm")
            self.assertEqual(q1["offset"][0], "0")
            self.assertNotEqual(q1["offset"][0], q2["offset"][0])

            # Verify RGB byte order (BGR [10, 20, 30] -> RGB [30, 20, 10]) from consumer side.
            reader = shared_memory.SharedMemory(name=p1.netloc, create=False)
            try:
                rgb1 = np.ndarray((48, 64, 3), dtype=np.uint8, buffer=reader.buf, offset=int(q1["offset"][0]))
                self.assertEqual(rgb1[0, 0].tolist(), [30, 20, 10])
                rgb2 = np.ndarray((48, 64, 3), dtype=np.uint8, buffer=reader.buf, offset=int(q2["offset"][0]))
                self.assertEqual(rgb2[0, 0].tolist(), [60, 50, 40])
            finally:
                reader.close()
        finally:
            transport.close()

    def test_model_client_auto_enables_shm_only_on_loopback_with_server_support(self):
        health_payload = {
            "reasoning": True,
            "force_thinking_steps": 15,
            "action_window_frames": 4,
            "max_len": 8192,
            "reasoning_history_rounds": 4,
            "shm_transport": True,
        }
        fake_resp = MagicMock()
        fake_resp.json.return_value = health_payload
        fake_resp.raise_for_status.return_value = None

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "run.jsonl"

            # Loopback + shm_transport=True -> enables SHM.
            with ModelClient("http://127.0.0.1:8003/v1/chat/completions", "Lumine2") as client:
                with patch.object(client, "_request", return_value=fake_resp):
                    client.check_server_config(log_path=log_path)
                self.assertTrue(client.uses_shm_transport)

            # Remote host -> keeps JPEG Q90 even if server supports shm_transport.
            with ModelClient("http://192.168.1.50:8003/v1/chat/completions", "Lumine2") as remote:
                with patch.object(remote, "_request", return_value=fake_resp):
                    remote.check_server_config(log_path=log_path)
                self.assertFalse(remote.uses_shm_transport)

            # Explicit env disable -> falls back to JPEG Q90.
            with patch.dict(os.environ, {"LUMINE_SHM_TRANSPORT": "0"}):
                with ModelClient("http://127.0.0.1:8003/v1/chat/completions", "Lumine2") as disabled:
                    with patch.object(disabled, "_request", return_value=fake_resp):
                        disabled.check_server_config(log_path=log_path)
                    self.assertFalse(disabled.uses_shm_transport)

    def test_infer_action_uses_shm_on_hot_path_and_step_logger_encodes_async(self):
        transport = LocalShmFrameTransport(slots=2, max_width=256, max_height=256)
        seen_urls = []

        class FakeShmModel:
            mode = "instant"
            uses_shm_transport = True
            last_reasoning_context = None
            last_request_timing = None

            def encode_frame_url(self, resized_bgr):
                return transport.write_bgr_frame(resized_bgr)

            def complete(self, messages, observation_index=None):
                seen_urls.append(messages[-1]["content"][0]["image_url"])
                return "<|action_start|>0 0 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|>"

        try:
            frame = np.full((64, 96, 3), [15, 25, 35], dtype=np.uint8)
            _, _, record = infer_action(
                FakeShmModel(), frame, "测试", {"role": "system", "content": "sys"},
                0, process_frame, parse_output,
            )
            self.assertEqual(len(seen_urls), 1)
            self.assertTrue(seen_urls[0].startswith("shm://"))
            self.assertEqual(record["image_transport"], "shm")
            # Hot path did NOT JPEG-encode yet; raw frame is deferred for StepLogger.
            self.assertIsNone(record["processed_frame"])
            self.assertIsNotNone(record.get("_raw_frame_for_log"))

            # StepLogger / format_record encodes processed_frame to JPEG Q90 cleanly for JSONL.
            buf = io.StringIO()
            logger = StepLogger(buf, console_enabled=False)
            logger.submit(record, 1, 0)
            logger.close()
            logged = json.loads(buf.getvalue().strip())
            self.assertNotIn("_raw_frame_for_log", logged)
            self.assertIsInstance(logged["processed_frame"], str)
            raw_jpg = base64.b64decode(logged["processed_frame"])
            self.assertTrue(raw_jpg.startswith(b"\xff\xd8"))
        finally:
            transport.close()


if __name__ == "__main__":
    unittest.main()
