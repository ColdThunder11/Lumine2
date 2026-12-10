"""Per-step inference worker for the real-time evaluation loop."""

import base64
import copy
from http.client import IncompleteRead
import json
import os
import time

import cv2
import numpy as np
import requests

from lumine2_client.model.action_protocol import empty_action_batch


def error_details(exc, phase):
    """Keep transport failures distinct from permanent client/config errors."""
    causes = []
    current = exc
    while current is not None and all(current is not item for item in causes):
        causes.append(current)
        current = current.__cause__ or current.__context__
    for cause in causes:
        response = getattr(cause, "response", None)
        status = getattr(response, "status_code", None)
        if isinstance(status, int):
            body_text = ""
            try:
                body_text = (getattr(response, "text", "") or "").lower()
            except Exception:
                pass
            busy_409 = status == 409 and "slot is busy" in body_text
            return dict(error_type=type(cause).__name__, http_status=status,
                        retryable=status in {408, 429} or busy_409 or 500 <= status < 600)
    cause = causes[-1]
    invalid_request = any(isinstance(item, (
        requests.exceptions.InvalidURL, requests.exceptions.InvalidSchema,
        requests.exceptions.MissingSchema, requests.exceptions.InvalidHeader,
    )) for item in causes)
    # Requests wraps low-level errors (e.g. IncompleteRead) in transport
    # exceptions. Inspect the whole chain, not just its innermost cause.
    retryable = not invalid_request and any(isinstance(item, (
        requests.RequestException, TimeoutError, ConnectionError, json.JSONDecodeError,
        IncompleteRead,
    )) for item in causes)
    if phase == "parse" and isinstance(cause, ValueError):
        retryable = True
    return dict(error_type=type(cause).__name__, retryable=retryable)


DEFAULT_JPEG_QUALITY = 90


def infer_action(model_client, frame, instruction, system_message,
                 observation_index, process_frame, parse_output, *, user_note=None, force_thinking=False):
    """Return an action and its log record; only the caller writes the log."""
    started = time.perf_counter()
    record = {"observation_index": observation_index, "instruction": instruction,
              "processed_frame": None, "raw_output": None,
              "request_started_at_unix": None, "response_received_at_unix": None,
              "inference_started_monotonic": started,
              "inference_started_at_unix": time.time()}
    if user_note:
        record["user_note"] = user_note
    if force_thinking:
        record["force_thinking_requested"] = True
    phase = "preprocess"
    try:
        image_url = None
        if process_frame is _DEFAULT_PROCESS_FRAME and getattr(model_client, "uses_shm_transport", False):
            resized = resize_frame(frame)
            if resized is not None:
                image_url = model_client.encode_frame_url(resized)
                if image_url is not None:
                    # Defer JPEG Q90 encoding to the StepLogger background thread (0 ms on hot path).
                    record["_raw_frame_for_log"] = resized
                    record["image_transport"] = "shm"
        if image_url is None:
            processed = process_frame(frame)
            record["processed_frame"] = processed
            if processed:
                image_url = f"data:image/jpeg;base64,{processed}"
                record["image_transport"] = "jpeg_q90"
        content = ([{"type": "image_url", "image_url": image_url}] if image_url else [])
        if user_note:
            content.append({"type": "text", "text": user_note})
        phase = "request"
        record.update(request_started_at_unix=time.time(),
                      request_started_monotonic=time.perf_counter())
        try:
            req_messages = [system_message, {"role": "user", "content": content}]
            if force_thinking:
                try:
                    output = model_client.complete(
                        req_messages,
                        observation_index=observation_index,
                        force_thinking=True,
                    )
                except TypeError:
                    output = model_client.complete(req_messages, observation_index=observation_index)
            else:
                output = model_client.complete(req_messages, observation_index=observation_index)
        finally:
            # Stamp in the worker, before history parsing or coordinator waits.
            record.update(response_received_at_unix=time.time(),
                          response_received_monotonic=time.perf_counter())
            transport_timing = getattr(model_client, "last_request_timing", None)
            if isinstance(transport_timing, dict):
                record["transport_timing"] = copy.deepcopy(transport_timing)
                for key in ("request_started_at_unix", "response_received_at_unix",
                            "request_started_monotonic", "response_received_monotonic"):
                    value = transport_timing.get(key)
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        record[key] = value
        record["raw_output"] = output
        phase = "history"
        record["mode"] = getattr(model_client, "mode", None)
        context = getattr(model_client, "last_reasoning_context", None)
        if isinstance(context, dict):
            record["system_message"] = copy.deepcopy(system_message)
            record["reasoning_context"] = {key: value for key, value in context.items() if key != "history"}
            record["reasoning_history"] = [_history_result(pair, parse_output) for pair in context["history"]]
        phase = "parse"
        thought, action = parse_output(output)
    except Exception as exc:
        thought, action = "", empty_action_batch()
        record.update(error=str(exc), error_phase=phase, fallback="empty_action",
                      **error_details(exc, phase))
    finished = time.perf_counter()
    record.update(inference_finished_monotonic=finished,
                  inference_finished_at_unix=time.time())
    latency_start = record.get("request_started_monotonic", started)
    latency_end = record.get("response_received_monotonic", finished)
    raw_output = record["raw_output"]
    # A tagged thought can be empty after parsing but still took a reasoning turn.
    emitted = bool(thought) or (isinstance(raw_output, str)
                               and "<|thought_start|>" in raw_output.partition("<|action_start|>")[0])
    record.update(thought=thought, action_string=action,
                  inference_status="error" if "error" in record else "completed",
                  inference_latency_ms=(latency_end - latency_start) * 1000,
                  reasoning_emitted=emitted,
                  reasoning_received_at_unix=record["response_received_at_unix"] if emitted else None)
    return thought, action, record


from lumine2_client.model.frame_size import MAX_FRAME_HEIGHT, MAX_FRAME_WIDTH, parse_frame_size

_TARGET_FRAME_SIZE = (1280, 720)


def set_target_frame_size(spec):
    global _TARGET_FRAME_SIZE
    _TARGET_FRAME_SIZE = parse_frame_size(spec)
    return _TARGET_FRAME_SIZE


def get_target_frame_size():
    return _TARGET_FRAME_SIZE


if os.environ.get("LUMINE_FRAME_SIZE"):
    _TARGET_FRAME_SIZE = parse_frame_size(os.environ["LUMINE_FRAME_SIZE"])


def resize_frame(frame):
    if frame is None:
        return None
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
        frame = np.asarray(np.clip(frame, 0, 255), dtype=np.uint8)
    h, w = frame.shape[:2]
    max_w, max_h = _TARGET_FRAME_SIZE if _TARGET_FRAME_SIZE is not None else (MAX_FRAME_WIDTH, MAX_FRAME_HEIGHT)
    # Downscale larger captures to fit within the target budget, but never
    # upscale smaller cropped windows so smaller windows run faster automatically.
    scale = min(1.0, max_w / max(w, 1), max_h / max(h, 1))
    if scale < 1.0:
        tw = max(32, int(round(w * scale)))
        th = max(32, int(round(h * scale)))
        return cv2.resize(frame, (tw, th), interpolation=cv2.INTER_LINEAR)
    return frame


def encode_jpeg_b64(resized_bgr, *, quality: int = DEFAULT_JPEG_QUALITY):
    if resized_bgr is None:
        return None
    ok, encoded = cv2.imencode(".jpg", resized_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode captured frame")
    return base64.b64encode(encoded).decode("utf-8")


def process_frame(frame):
    resized = resize_frame(frame)
    return encode_jpeg_b64(resized, quality=DEFAULT_JPEG_QUALITY)


_DEFAULT_PROCESS_FRAME = process_frame


def cancelled_record(model_client, observation_index, metadata, *, cancelled):
    """Log an interrupted request without borrowing timing from an older request."""
    record = dict(metadata)
    transport = getattr(model_client, "last_request_timing", None)
    if (not cancelled and isinstance(transport, dict)
            and transport.get("request_started_at_unix", float("-inf"))
            >= metadata["request_queued_at_unix"]):
        record.update(transport)
    record.update(observation_index=observation_index, action_status="cancelled",
                  inference_status="cancelled", processed_frame=None, raw_output=None,
                  thought="", action_string=[], reasoning_emitted=False,
                  reasoning_received_at_unix=None, inference_finished_at_unix=time.time(),
                  error="Stopped before an inference result was collected")
    return record


def _history_result(pair, parse_output):
    """Reference local images while retaining the server's actual prior reply."""
    user, assistant = pair
    content = user["content"]
    user_text = "\n".join(part.get("text", "") for part in content if part.get("type") == "text")
    raw_output = assistant["content"]
    try:
        thought, action = parse_output(raw_output)
    except Exception:
        thought, action = "", raw_output
    record = {"observation_index": user.get("observation_index"),
              "user_text": user_text, "raw_output": raw_output,
              "thought": thought, "action_string": action}
    if not isinstance(user.get("observation_index"), int):
        image = next((part["image_url"] for part in content if part.get("type") == "image_url"), None)
        if image is None:
            return record
        image = image["url"] if isinstance(image, dict) else image
        record["processed_frame"] = image.split(",", 1)[1] if image.startswith("data:") else image
    return record
