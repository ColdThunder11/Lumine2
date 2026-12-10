"""HTTP endpoints: request locking, SSE, finish_reason, async compaction and preprocessing.

server.py runs on CPU fakes (see server_harness); nothing loads model weights.
"""
import asyncio
import contextlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch
from torchvision.io import decode_jpeg as _tv_decode_jpeg

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.server_harness import load_server
from tests.test_decode_guard import ACTION, FakeRequest, Scalar

REPO = Path(__file__).resolve().parents[1]


class EndpointTests(unittest.TestCase):
    def _build_http_env(self):
        from fastapi import HTTPException
        state = SimpleNamespace(
            req=SimpleNamespace(pos=12, rope_pos=12),
            history=[],
            turn_kv_counts=[12], turn_rope_counts=[12], turn_mtp_counts=[2],
            system_prefix=0, total_turns=1, episode_turns=1, steps_since_thinking=0,
            reasoning_context=None, reasoning_prefix_turns=0,
            reasoning_new_thoughts=0, reasoning_boundary=None,
            pending_compact_fn=None, last_compact_error=None,
        )
        ex = SimpleNamespace(
            kv_seq=Scalar(12), mtp_seq=Scalar(2), _mtp_seq_cpu=2,
            max_len=1024, reasoning_temperature=1.0, reasoning_top_p=0.95,
            action_temperature=1.0, action_top_p=1.0, action_grammar=None,
            set_action_only=Mock(),
        )
        ns = load_server()
        ns.update({
            "_state": state, "_executor": ex,
            "_reasoning": True,
            "_force_thinking_steps": -1,
            "_reasoning_history_rounds": 15, "_action_window_frames": 120,
            "_async_context_compact_enabled": lambda: False,
            "_needs_mtp_trim": lambda: False,
            "_drain_pending_context_compact_locked": lambda: None,
            "_predecode_user_image_maybe_async": lambda u: asyncio.sleep(0, result=None),
            "_record_history": lambda u, r: state.history.extend([u, {"role": "assistant", "content": r}]),
            "_advance_context_window": lambda: False,
            "_do_reset": Mock(),
            "_emit": Mock(),
            "_current_cpu_id": lambda: None,
            "_inherit_hot_cpu_affinity": lambda c: None,
            "_restore_cpu_affinity": lambda p: None,
            "_cuda_sync": lambda: None,
        })
        return ns, state, ex, HTTPException

    def test_health_reports_the_executor_device_without_querying_cuda_per_request(self):
        ns, _, ex, _ = self._build_http_env()
        ex.kv_seq.device = torch.device("cuda:1")
        ex.tp_size, ex.tp_rank = 2, 0
        expected_uuid = "GPU-12345678-1234-5678-9abc-123456789abc"
        properties = SimpleNamespace(
            name="Selected NVIDIA GPU", uuid=expected_uuid.removeprefix("GPU-"),
            pci_domain_id=0, pci_bus_id=33, pci_device_id=0,
        )
        processor = SimpleNamespace(
            image_processor=SimpleNamespace(patch_size=16, merge_size=2, temporal_patch_size=2),
            tokenizer=object(),
        )
        ns.update(GraphExecutor=Mock(return_value=ex), _warmup_and_arm_executor=Mock())
        with (
            patch.object(ns["engine"], "load_weights"),
            patch.object(ns["AutoProcessor"], "from_pretrained", return_value=processor),
            patch.object(ns["special_tokens"], "validate"),
            patch.object(torch.cuda, "Event"),
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "get_device_properties", return_value=properties) as get_properties,
        ):
            ns["init_engine"]()
            get_properties.assert_called_once_with(1)
            report = asyncio.run(ns["health"]())
            self.assertEqual(report["gpu"], "Selected NVIDIA GPU")
            self.assertEqual(report["gpu_uuid"], expected_uuid)
            self.assertEqual(report["gpu_device_index"], 1)
            self.assertEqual(report["gpu_pci_address"], "0000:21:00")
            self.assertEqual((report["tp_size"], report["tp_rank"]), (2, 0))
            get_properties.assert_called_once_with(1)

    def test_device_metadata_accepts_missing_optional_properties(self):
        ns, _, _, _ = self._build_http_env()
        with (
            patch.object(torch.version, "hip", "7.0"),
            patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(name="AMD GPU")),
        ):
            report = ns["_describe_gpu"](torch.device("cuda:0"))
        self.assertEqual(report, {"gpu": "AMD GPU", "gpu_uuid": None, "gpu_device_index": 0,
                                  "gpu_pci_address": None})

    def test_concurrent_chat_reset_get_409_while_health_is_lock_free_during_sse(self):
        ns, state, ex, HTTPException = self._build_http_env()

        def fake_handle(messages, max_tokens, parse_ms=0.0, action_only=False):
            return ACTION, {
                "pos_before": 12, "kv_before": 12, "n_cached": 1, "image_wh": None,
                "n_prefill_tok": 10, "n_image_tok": 0, "n_generated": 8,
                "finish_reason": "stop", "tail_unbacked": False, "n_evicted": 0,
                "cold_start": False, "forced_thinking": False, "started_thinking": False,
                "steps_since_thinking": 1, "accept_rate": 0.9, "slot_accept_rates": [0.9],
                "n_steps": 3, "parse_ms": 0.1, "prepare_ms": 0.1, "preprocess_ms": 0.1,
                "prefill_ms": 1.0, "decode_ms": 1.0, "close_ms": 0.1,
            }

        ns["_handle_chat"] = fake_handle

        async def _scenario():
            # Start an SSE stream and advance one chunk so both slot & inference locks are held.
            resp = await ns["chat_completions"](FakeRequest({
                "messages": [{"role": "user", "content": "frame"}],
                "max_tokens": 32,
                "stream": True,
            }))
            gen = resp.body_iterator
            first_chunk = await gen.__anext__()
            self.assertIn(ACTION, first_chunk.decode())

            # /health must return immediately without deadlocking even while SSE holds locks!
            h = await asyncio.wait_for(ns["health"](), timeout=1.0)
            self.assertEqual(h["status"], "ok")
            self.assertTrue(h["busy"])
            self.assertTrue(h["action_only_supported"])
            self.assertTrue(h["action_format_guard_enabled"])

            # Concurrent /v1/chat/completions must fail fast with 409 Conflict!
            with self.assertRaises(HTTPException) as chat_exc:
                await asyncio.wait_for(ns["chat_completions"](FakeRequest({
                    "messages": [{"role": "user", "content": "concurrent"}],
                    "max_tokens": 32,
                })), timeout=1.0)
            self.assertEqual(chat_exc.exception.status_code, 409)

            # Concurrent /reset must fail fast with 409 Conflict!
            with self.assertRaises(HTTPException) as rst_exc:
                await asyncio.wait_for(ns["reset"](), timeout=1.0)
            self.assertEqual(rst_exc.exception.status_code, 409)

            # Simulate mid-stream client disconnect (GeneratorExit): locks must be released cleanly!
            await gen.aclose()
            self.assertFalse(ns["_request_slot_lock"].locked())
            h_after = await asyncio.wait_for(ns["health"](), timeout=1.0)
            self.assertFalse(h_after["busy"])

        asyncio.run(_scenario())

    def test_finish_reason_length_propagates_to_http_and_sse(self):
        ns, _, _, _ = self._build_http_env()

        def fake_handle(messages, max_tokens, parse_ms=0.0, action_only=False):
            return "<|action_start|>0 0 0", {
                "pos_before": 12, "kv_before": 12, "n_cached": 1, "image_wh": None,
                "n_prefill_tok": 10, "n_image_tok": 0, "n_generated": max_tokens,
                "finish_reason": "length", "tail_unbacked": True, "n_evicted": 0,
                "cold_start": False, "forced_thinking": False, "started_thinking": False,
                "steps_since_thinking": 1, "accept_rate": 0.5, "slot_accept_rates": [0.5],
                "n_steps": 3, "parse_ms": 0.1, "prepare_ms": 0.1, "preprocess_ms": 0.1,
                "prefill_ms": 1.0, "decode_ms": 1.0, "close_ms": 0.1,
            }

        ns["_handle_chat"] = fake_handle

        async def _scenario():
            resp = await ns["chat_completions"](FakeRequest({
                "messages": [{"role": "user", "content": "frame"}],
                "max_tokens": 4,
                "stream": False,
            }))
            body = json.loads(resp.body.decode())
            self.assertEqual(body["choices"][0]["finish_reason"], "length")
            timing = json.loads(resp.headers["X-Evaluation-Timing"])
            self.assertEqual(timing["prefill_ms"], 1.0)
            self.assertEqual(timing["decode_ms"], 1.0)
            self.assertEqual(timing["preprocess_ms"], 0.1)
            self.assertEqual(timing["prompt_tokens"], 10)
            self.assertEqual(timing["completion_tokens"], 4)
            self.assertEqual(timing["emitted_tokens"], 3)
            self.assertEqual(timing["accept_rate"], 0.5)
            self.assertEqual(timing["prefill_tok_s"], 10000.0)
            self.assertEqual(timing["decode_tok_s"], 3000.0)

            sresp = await ns["chat_completions"](FakeRequest({
                "messages": [{"role": "user", "content": "frame"}],
                "max_tokens": 4,
                "stream": True,
            }))
            chunks = [c async for c in sresp.body_iterator]
            final_chunk = json.loads(chunks[-2].decode()[6:])
            self.assertEqual(final_chunk["choices"][0]["finish_reason"], "length")

        asyncio.run(_scenario())

    def test_no_reasoning_makes_every_request_action_only_streaming_included(self):
        for reasoning in (True, False):
            for requested in (False, True):
                for stream in (False, True):
                    with self.subTest(reasoning=reasoning, requested=requested, stream=stream):
                        ns, _, ex, _ = self._build_http_env()
                        ns["_reasoning"] = reasoning
                        seen = []

                        def fake_handle(messages, max_tokens, parse_ms=0.0, action_only=False):
                            seen.append(action_only)
                            return ACTION, {
                                "pos_before": 12, "kv_before": 12, "n_cached": 1, "image_wh": None,
                                "n_prefill_tok": 10, "n_image_tok": 0, "n_generated": 8,
                                "finish_reason": "stop", "tail_unbacked": False, "n_evicted": 0,
                                "cold_start": False, "forced_thinking": False, "started_thinking": False,
                                "steps_since_thinking": 1, "accept_rate": 0.9, "slot_accept_rates": [0.9],
                                "n_steps": 3, "parse_ms": 0.1, "prepare_ms": 0.1, "preprocess_ms": 0.1,
                                "prefill_ms": 1.0, "decode_ms": 1.0, "close_ms": 0.1,
                            }

                        ns["_handle_chat"] = fake_handle

                        async def _scenario():
                            resp = await ns["chat_completions"](FakeRequest({
                                "messages": [{"role": "user", "content": "frame"}],
                                "max_tokens": 32, "stream": stream, "action_only": requested,
                            }))
                            if stream:
                                chunks = [c async for c in resp.body_iterator]
                                self.assertIn(ACTION, chunks[0].decode())
                            else:
                                self.assertEqual(resp.status_code, 200)

                        asyncio.run(_scenario())
                        self.assertEqual(seen, [requested or not reasoning])
                        # The decode-time switch is always cleared after the request.
                        self.assertEqual(ex.set_action_only.call_args.args, (False,))
                        self.assertFalse(ns["_request_slot_lock"].locked())

    def test_deferred_compact_logs_exception_and_restores_cpu_affinity(self):
        ns, state, _, _ = self._build_http_env()
        restored = []
        ns["_async_context_compact_enabled"] = lambda: True
        ns["_current_cpu_id"] = lambda: 7
        ns["_inherit_hot_cpu_affinity"] = lambda c: {0, 1, 7}
        ns["_restore_cpu_affinity"] = lambda prev: restored.append(prev)
        ns["_advance_context_window"] = Mock(side_effect=RuntimeError("compact boom"))

        def fake_handle(messages, max_tokens, parse_ms=0.0, action_only=False):
            state.reasoning_boundary = "reasoning_new_thought"
            return ACTION, {
                "pos_before": 12, "kv_before": 12, "n_cached": 1, "image_wh": None,
                "n_prefill_tok": 10, "n_image_tok": 0, "n_generated": 8,
                "finish_reason": "stop", "tail_unbacked": False, "n_evicted": 0,
                "cold_start": False, "forced_thinking": False, "started_thinking": False,
                "steps_since_thinking": 1, "accept_rate": 0.9, "slot_accept_rates": [0.9],
                "n_steps": 3, "parse_ms": 0.1, "prepare_ms": 0.1, "preprocess_ms": 0.1,
                "prefill_ms": 1.0, "decode_ms": 1.0, "close_ms": 0.1,
            }

        ns["_handle_chat"] = fake_handle
        ns["_schedule_context_compact"] = lambda: None

        resp = asyncio.run(ns["chat_completions"](FakeRequest({
            "messages": [{"role": "user", "content": "frame"}],
            "max_tokens": 32,
        })))
        self.assertEqual(resp.status_code, 200)
        self.assertIsNotNone(state.pending_compact_fn)
        # Execute deferred compact: exception must be caught, emitted, stored, and affinity restored.
        with contextlib.redirect_stderr(io.StringIO()):
            state.pending_compact_fn()
        self.assertEqual(restored, [{0, 1, 7}])
        self.assertEqual(state.last_compact_error["exc_type"], "RuntimeError")
        self.assertIn("compact boom", state.last_compact_error["msg"])
        err_events = [c.args[0] for c in ns["_emit"].call_args_list if c.args[0].get("event") == "async_compact_error"]
        self.assertEqual(len(err_events), 1)
        self.assertEqual(err_events[0]["exc_type"], "RuntimeError")

    def test_hot_cpu_affinity_inheritance_and_restore(self):
        calls = []
        state = {"allowed": {0, 1, 2, 3}}

        class _FakeOS:
            def sched_getaffinity(self, pid):
                return set(state["allowed"])

            def sched_setaffinity(self, pid, cpus):
                calls.append((pid, set(cpus)))
                state["allowed"] = set(cpus)

        ns = load_server()
        ns["os"] = _FakeOS()
        inherit = ns["_inherit_hot_cpu_affinity"]
        restore = ns["_restore_cpu_affinity"]

        # Pin to allowed hot CPU, then restore full mask
        prev = inherit(2)
        self.assertEqual(prev, {0, 1, 2, 3})
        self.assertEqual(state["allowed"], {2})
        restore(prev)
        self.assertEqual(state["allowed"], {0, 1, 2, 3})

        # Out-of-cpuset hot_cpu is a clean no-op
        calls.clear()
        self.assertIsNone(inherit(99))
        self.assertEqual(calls, [])

        # Restricted / non-Linux OSError & AttributeError fail open cleanly
        class _BrokenOS:
            def sched_getaffinity(self, pid):
                raise OSError("cpuset restricted")

            def sched_setaffinity(self, pid, cpus):
                raise OSError("cpuset restricted")

        ns_err = load_server()
        ns_err["os"] = _BrokenOS()
        self.assertIsNone(ns_err["_inherit_hot_cpu_affinity"](1))
        ns_err["_restore_cpu_affinity"]({0, 1})

        ns_noattr = load_server()
        ns_noattr["os"] = SimpleNamespace()
        self.assertIsNone(ns_noattr["_inherit_hot_cpu_affinity"](1))
        ns_noattr["_restore_cpu_affinity"]({0, 1})

    def test_full_reset_clears_runtime_shape_caches_while_reasoning_refresh_preserves_them(self):
        ns = load_server()
        vit_w = SimpleNamespace(_cuda_graph_cache={"old_shape": object()})
        ex = SimpleNamespace(
            kv_seq=Scalar(100), mtp_seq=Scalar(10),
            w=SimpleNamespace(vit=vit_w),
            reset=Mock(),
        )
        ns["_executor"] = ex
        ns["_emit"] = Mock()
        clear_mock = Mock()
        with patch.object(ns["engine"], "clear_runtime_shape_caches", clear_mock, create=True):
            ns["_do_reset"](source="reasoning_refresh")
            clear_mock.assert_not_called()
            ns["_do_reset"](source="stateless")
            clear_mock.assert_not_called()
            ns["_do_reset"](source="api")
            clear_mock.assert_called_once_with(vit_w)
            clear_mock.reset_mock()
            ns["_do_reset"](source="system_prompt_changed")
            clear_mock.assert_called_once_with(vit_w)

    def test_error_handler_emits_original_exception_even_when_cuda_kv_seq_item_fails(self):
        ns, state, ex, HTTPException = self._build_http_env()

        class PoisonedScalar:
            def item(self):
                raise RuntimeError("CUDA error: device-side assert triggered")

        ex.kv_seq = PoisonedScalar()
        ns["_handle_chat"] = Mock(side_effect=RuntimeError("root_cause_boom"))
        req = FakeRequest({"messages": [{"role": "user", "content": "hi"}], "stream": False})

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(HTTPException) as ctx:
                asyncio.run(ns["chat_completions"](req))

        self.assertEqual(ctx.exception.status_code, 500)
        self.assertIn("root_cause_boom", ctx.exception.detail)
        emitted = [c.args[0] for c in ns["_emit"].call_args_list if c.args and c.args[0].get("event") == "error"]
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0]["exc_type"], "RuntimeError")
        self.assertEqual(emitted[0]["msg"], "root_cause_boom")
        self.assertEqual(emitted[0]["kv_seq"], -1)


class ImageDecodeTests(unittest.TestCase):
    def test_torchvision_jpeg_decode_matches_pil(self):
        img_path = REPO / "tests" / "test_data" / "screenshots" / "corridor.png"
        pil = Image.open(img_path).convert("RGB").resize((1280, 720), Image.LANCZOS)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=90)
        raw = buf.getvalue()
        t_tv = _tv_decode_jpeg(torch.frombuffer(bytearray(raw), dtype=torch.uint8))
        t_pil = torch.from_numpy(np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).copy()).permute(2, 0, 1)
        self.assertTrue(torch.equal(t_tv, t_pil))

    def test_shm_raw_rgb_decode_and_history_snapshot(self):
        from multiprocessing import shared_memory

        ns = load_server()
        w, h = 64, 48
        shm = shared_memory.SharedMemory(create=True, size=w * h * 3 * 2)
        try:
            rgb1 = np.full((h, w, 3), [12, 34, 56], dtype=np.uint8)
            rgb2 = np.full((h, w, 3), [200, 150, 100], dtype=np.uint8)
            view0 = np.ndarray((h, w, 3), dtype=np.uint8, buffer=shm.buf, offset=0)
            np.copyto(view0, rgb1)
            url1 = f"shm://{shm.name}?w={w}&h={h}&c=3&offset=0&seq=1"

            raw1, is_jpeg1 = ns["_decode_image"](url1)
            self.assertFalse(is_jpeg1)
            self.assertEqual(ns["_raw_image_wh"](raw1), (w, h))
            t1 = ns["_raw_image_to_chw_tensor"](raw1, is_jpeg1)
            expected1 = torch.from_numpy(rgb1).permute(2, 0, 1).unsqueeze(0)
            self.assertTrue(torch.equal(t1, expected1))

            # Overwrite slot 0 with rgb2; re-decoding url1 must still return cached rgb1 snapshot!
            np.copyto(view0, rgb2)
            raw1_again, _ = ns["_decode_image"](url1)
            t1_again = ns["_raw_image_to_chw_tensor"](raw1_again, False)
            self.assertTrue(torch.equal(t1_again, expected1))

            # New seq=2 reads rgb2 from the same slot.
            url2 = f"shm://{shm.name}?w={w}&h={h}&c=3&offset=0&seq=2"
            raw2, _ = ns["_decode_image"](url2)
            t2 = ns["_raw_image_to_chw_tensor"](raw2, False)
            expected2 = torch.from_numpy(rgb2).permute(2, 0, 1).unsqueeze(0)
            self.assertTrue(torch.equal(t2, expected2))
        finally:
            ns["_clear_shm_caches"]()
            shm.close()
            shm.unlink()


if __name__ == "__main__":
    unittest.main()
