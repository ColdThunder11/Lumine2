"""Cloud multimodal advisor using the OpenAI Responses API for staged instruction updates.

When the local fast model (Lumine 2) repeats/oscillates in similar reasoning,
repeatedly expresses confusion/uncertainty or unresolved difficulty in its
thoughts, or when the operator presses Ctrl+F11, the advisor sends recent
keyframe screenshots, the main objective, and recent local model context to a
stronger cloud multimodal model via ``POST /v1/responses``.

The advisor never injects direct keyboard/mouse inputs. It only returns a
concise, actionable staged sub-goal that updates ``<instruction>`` in the local
model's ``system_prompt``. Because SASH Server automatically resets KV history
when ``system_prompt`` changes, this cleanly breaks stuck loops while steering
the local model in-distribution.
"""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
import json
import logging
import math
import os
import re
import threading
import time
from typing import Any
from urllib.parse import urlsplit

import cv2
import numpy as np
import orjson
import requests

from lumine2_client.model.client import _is_loopback, _load_dotenv

DEFAULT_RESPONSES_URL = "https://api.openai.com/v1/responses"
_RESPONSES_PATH = "/responses"
_VALID_REASONING_EFFORTS = frozenset({"minimal", "low", "medium", "high"})

_ADVISOR_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "stuck": {"type": "boolean"},
        "diagnosis": {"type": "string"},
        "subgoal": {"type": "string"},
        "resume_main_goal": {"type": "boolean"},
    },
    "required": ["stuck", "diagnosis", "subgoal", "resume_main_goal"],
    "additionalProperties": False,
}

_ADVISOR_SYSTEM_PROMPT_ZH = (
    "你是实时游戏操作代理（本地小模型）的战略脱困顾问。"
    "本地小模型负责每200ms输出具体键鼠动作，但在复杂解谜、找路、开关/电梯交互、菜单操作或反复卡住时容易陷入死循环，"
    "也可能会在思考中连续表达“不明白/不确定/无法解决”等困惑并主动向你求助。"
    "你会收到按时间顺序排列的最近几张游戏截图、主任务目标、当前小模型使用的阶段指引、以及小模型最近的思考与按键摘要。"
    "你的职责：\n"
    "1. 仔细观察最新截图中的UI提示、任务标记、距离/上下箭头、门旁开关、菜单按钮或对话界面，直接解答小模型当前困惑的问题并判断卡点。\n"
    "2. 给出一条简短、明确、立刻可执行的中文阶段性指引（subgoal，建议20~80字），告诉小模型下一步先做什么、按什么键或往哪边走/看，直接引导它脱困或解惑。\n"
    "3. 只规划近期最关键的1~2步，不要输出长篇大论，不要虚构画面中不存在的按键；鼠标左键请用 LB、右键用 RB、中键用 MB、数字键用 One/Two/Three/Four 或直接说明对应操作。\n"
    "4. 如果画面显示小模型已经明显推进、不再卡住且无需额外指引，将 resume_main_goal 设为 true 并将 subgoal 留空。\n"
    "严格以 JSON 对象回复，包含字段：stuck (boolean), diagnosis (string), subgoal (string), resume_main_goal (boolean)。"
)

_ADVISOR_SYSTEM_PROMPT_EN = (
    "You are a strategic unstuck advisor for a real-time local game-playing agent. "
    "The local model outputs low-level keyboard/mouse actions every 200ms, but can get stuck in menus, "
    "navigation, elevators/doors, or repetitive loops, and may proactively request hints when it repeatedly "
    "expresses confusion or uncertainty. You will receive recent chronological screenshots, "
    "the main objective, the current staged instruction, and recent local thoughts/actions.\n"
    "1. Diagnose where the agent is stuck or confused from the latest screenshot (UI prompts, objective markers, switches, menus).\n"
    "2. Provide a concise, immediately actionable subgoal (1-2 sentences) telling the agent what to do next.\n"
    "3. If the agent is already making clear progress and no extra guidance is needed, set resume_main_goal=true and subgoal=''.\n"
    "Reply strictly as a JSON object with fields: stuck (boolean), diagnosis (string), subgoal (string), resume_main_goal (boolean)."
)

# Phrases indicating the local model explicitly does not understand or is uncertain how to proceed.
_UNCERTAINTY_SIGNAL_RE = re.compile(
    r"(?:"
    r"不[太很]?明白|不[太很]?清楚|不[太很]?确定|不[太很]?知道|"
    r"不知(?:为何|为什么|怎么|该怎么|所措)|"
    r"搞不懂|弄不清|看不懂|想不明白|想不通|无法理解|难以理解|不理解|没搞懂|不明确|"
    r"困惑|疑惑|迷茫|纳闷|有点奇怪|奇怪的是|莫名其妙|"
    r"无从下手|毫无头绪|没有头绪|无法判断|难以判断|难以解决|难解决|"
    r"该怎么办|怎么回事|怎么解决|如何解决|"
    r"not\s+sure|unsure|uncertain|don['’]t\s+know|do\s+not\s+know|unclear|confused|puzzled|"
    r"no\s+idea|can['’]t\s+figure|cannot\s+figure|don['’]t\s+understand|do\s+not\s+understand|"
    r"not\s+clear|hard\s+to\s+tell|hard\s+to\s+figure|at\s+a\s+loss|what\s+to\s+do"
    r")",
    re.IGNORECASE,
)

# Phrases indicating repeated failed attempts, no effect, or an unsolved obstacle.
_IMPASSE_SIGNAL_RE = re.compile(
    r"(?:"
    r"(?:还是|仍然|依然|依旧|始终)(?:没能|无法|没有|不能|不行|失败|没法|打不开|进不去|上不去|过不去|找不到|召唤不出|出不去)|"
    r"还是.{0,6}(?:不出来|打不开|进不去|上不去|过不去|找不到|没反应|没效果|失败)|"
    r"(?:并|都)?没(?:有|能)成功|(?:再次|还是|依然|依旧|仍然)失败|"
    r"没有(?:任何)?(?:反应|变化|效果|生效|起效|回应)|(?:并|仍)?没有生效|"
    r"(?:多次|连续|反复|屡次)(?:尝试|按了|点击|靠近|跳跃)|连续(?:几次|多次|好几次)|"
    r"卡住了?|卡在|行不通|走不通|理解错了|猜错了|点错了|找错了|走错了|方向错了|无法使用该功能|"
    r"没有(?:其他)?(?:通路|可走的路|出路|可用的交互)|"
    r"still\s+(?:can['’]t|cannot|unable|failed|no\s+|nothing|not\s+working)|"
    r"failed\s+again|didn['’]t\s+work|doesn['’]t\s+work|no\s+response|nothing\s+happened|"
    r"no\s+effect|stuck\s+(?:at|in|on|here)|can['’]t\s+(?:get|reach|open|enter|climb|interact|find)"
    r")",
    re.IGNORECASE,
)

# Phrases indicating falling/respawning/looping back to the same spot (often interleaved with
# normal movement thoughts in an A->B->C->A->B->C cycle, so tracked over a sliding window).
_LOOP_REGRESS_SIGNAL_RE = re.compile(
    r"(?:"
    r"(?:又|再次|再度|反复|还会再次|就会)(?:掉(?:了|入|落|下来|下去|一次)|坠(?:落|崖))|"
    r"每次掉落|反复掉落|掉落的困局|"
    r"(?:又|再次)回到(?:了)?(?:刚才|原地|同一个位置|起点|入口|这里)|回到同一个位置|"
    r"来回(?:探索|走动|绕|打转|折返)|原路返回|重新走一遍|"
    r"(?:掉|坠)(?:下|进)(?:悬崖|深渊|虚空|陷阱)|"
    r"fell\s+(?:again|off|down)|falling\s+again|respawned|back\s+(?:at|to)\s+the\s+(?:same|start|previous)|"
    r"going\s+in\s+circles|in\s+a\s+loop|no\s+way\s+(?:across|through|forward)"
    r")",
    re.IGNORECASE,
)


def _unique_matches(pattern: re.Pattern[str], text: str) -> list[str]:
    seen: set[str] = set()
    hits: list[str] = []
    for match in pattern.finditer(text):
        token = match.group(0).strip()
        key = token.lower()
        if token and key not in seen:
            seen.add(key)
            hits.append(token)
    return hits


def match_uncertainty_signals(text: str) -> list[str]:
    """Return distinct confusion/uncertainty phrases matched in a local thought."""
    return _unique_matches(_UNCERTAINTY_SIGNAL_RE, text or "")


def match_impasse_signals(text: str) -> list[str]:
    """Return distinct repeated-failure/impasse phrases matched in a local thought."""
    return _unique_matches(_IMPASSE_SIGNAL_RE, text or "")


def match_loop_regress_signals(text: str) -> list[str]:
    """Return distinct fall/respawn/looping phrases matched in a local thought."""
    return _unique_matches(_LOOP_REGRESS_SIGNAL_RE, text or "")


def normalize_responses_endpoint(value: str) -> str:
    """Normalize a base URL, /v1 URL, or full .../responses URL for OpenAI Responses API."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("advisor api_url must be a non-empty URL")
    raw = value.strip()
    parsed = urlsplit(raw)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or any(ch in raw for ch in "?#\\")
            or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in raw)):
        raise ValueError("expected an HTTP or HTTPS URL without credentials, query or fragment")
    port = parsed.port
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("advisor URL port is outside the supported range")
    path = parsed.path.rstrip("/")
    if not path.endswith(_RESPONSES_PATH):
        if not path.endswith("/v1"):
            path += "/v1"
        path += _RESPONSES_PATH
    return parsed._replace(path=path).geturl()


def _parse_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"1", "true", "yes", "on"}:
            return True
        if low in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"{name} must be a boolean")


def _parse_positive_float(value: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(num) or (num < 0 if allow_zero else num <= 0):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be finite and {bound}")
    return num


def _parse_positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{name} must be an integer")
    try:
        num = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if num < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return num


@dataclass(frozen=True)
class AdvisorSettings:
    """Validated configuration for the cloud Responses API advisor."""

    enabled: bool = False
    api_url: str = DEFAULT_RESPONSES_URL
    model: str | None = None
    api_key: str | None = None
    timeout_seconds: float = 45.0
    max_output_tokens: int = 2048
    reasoning_effort: str | None = None
    cooldown_seconds: float = 30.0
    frame_sample_interval_seconds: float = 3.0
    max_images: int = 4
    thought_repeat_threshold: int = 3
    uncertainty_threshold: int = 2
    difficulty_threshold: int = 3
    subgoal_ttl_seconds: float = 45.0
    pause_while_waiting: bool = False
    image_max_width: int = 960

    _ALLOWED_KEYS = frozenset({
        "enabled", "api_url", "model", "api_key", "timeout_seconds", "max_output_tokens",
        "reasoning_effort", "cooldown_seconds", "frame_sample_interval_seconds",
        "max_images", "thought_repeat_threshold", "uncertainty_threshold", "difficulty_threshold",
        "subgoal_ttl_seconds", "pause_while_waiting", "image_max_width",
    })

    @classmethod
    def read(cls, raw: dict[str, Any]) -> AdvisorSettings:
        if not isinstance(raw, dict):
            raise ValueError("advisor must be a JSON object")
        unknown = set(raw) - cls._ALLOWED_KEYS
        if unknown:
            raise ValueError(f"advisor has unknown settings: {', '.join(sorted(unknown))}")
        kwargs: dict[str, Any] = {}
        if "enabled" in raw:
            kwargs["enabled"] = _parse_bool(raw["enabled"], "enabled")
        if "api_url" in raw and raw["api_url"] is not None:
            kwargs["api_url"] = normalize_responses_endpoint(raw["api_url"])
        if "model" in raw and raw["model"] is not None:
            if not isinstance(raw["model"], str) or not raw["model"].strip():
                raise ValueError("model must be a non-empty string")
            kwargs["model"] = raw["model"].strip()
        if "api_key" in raw and raw["api_key"] is not None:
            if not isinstance(raw["api_key"], str):
                raise ValueError("api_key must be a string")
            kwargs["api_key"] = raw["api_key"].strip() or None
        if "timeout_seconds" in raw:
            kwargs["timeout_seconds"] = _parse_positive_float(raw["timeout_seconds"], "timeout_seconds")
        if "max_output_tokens" in raw:
            kwargs["max_output_tokens"] = _parse_positive_int(raw["max_output_tokens"], "max_output_tokens", minimum=32)
        if "reasoning_effort" in raw and raw["reasoning_effort"] is not None:
            if not isinstance(raw["reasoning_effort"], str):
                raise ValueError("reasoning_effort must be a string")
            effort = raw["reasoning_effort"].strip().lower()
            if effort not in _VALID_REASONING_EFFORTS:
                raise ValueError(f"reasoning_effort must be one of: {', '.join(sorted(_VALID_REASONING_EFFORTS))}")
            kwargs["reasoning_effort"] = effort
        if "cooldown_seconds" in raw:
            kwargs["cooldown_seconds"] = _parse_positive_float(raw["cooldown_seconds"], "cooldown_seconds", allow_zero=True)
        if "frame_sample_interval_seconds" in raw:
            kwargs["frame_sample_interval_seconds"] = _parse_positive_float(
                raw["frame_sample_interval_seconds"], "frame_sample_interval_seconds",
            )
        if "max_images" in raw:
            kwargs["max_images"] = _parse_positive_int(raw["max_images"], "max_images", minimum=1)
        if "thought_repeat_threshold" in raw:
            kwargs["thought_repeat_threshold"] = _parse_positive_int(
                raw["thought_repeat_threshold"], "thought_repeat_threshold", minimum=2,
            )
        if "uncertainty_threshold" in raw:
            kwargs["uncertainty_threshold"] = _parse_positive_int(
                raw["uncertainty_threshold"], "uncertainty_threshold", minimum=1,
            )
        if "difficulty_threshold" in raw:
            kwargs["difficulty_threshold"] = _parse_positive_int(
                raw["difficulty_threshold"], "difficulty_threshold", minimum=2,
            )
        if "subgoal_ttl_seconds" in raw:
            kwargs["subgoal_ttl_seconds"] = _parse_positive_float(
                raw["subgoal_ttl_seconds"], "subgoal_ttl_seconds", allow_zero=True,
            )
        if "pause_while_waiting" in raw:
            kwargs["pause_while_waiting"] = _parse_bool(raw["pause_while_waiting"], "pause_while_waiting")
        if "image_max_width" in raw:
            kwargs["image_max_width"] = _parse_positive_int(raw["image_max_width"], "image_max_width", minimum=256)
        if "enabled" not in raw and kwargs.get("model"):
            kwargs["enabled"] = True
        return cls(**kwargs)

    @classmethod
    def resolve(
        cls,
        base: AdvisorSettings | None = None,
        *,
        cli_api_url: str | None = None,
        cli_model: str | None = None,
        cli_thought_repeat: int | None = None,
        cli_uncertainty_threshold: int | None = None,
        cli_difficulty_threshold: int | None = None,
        cli_cooldown_seconds: float | None = None,
        cli_pause_while_waiting: bool | None = None,
        environ: dict[str, str] | None = None,
    ) -> AdvisorSettings:
        """Merge config.json settings, environment/.env defaults, and CLI overrides."""
        if environ is None:
            _load_dotenv()
            env = os.environ
        else:
            env = environ
        cur = base or cls()

        env_url = env.get("ADVISOR_API_URL") or env.get("ADVISOR_BASE_URL")
        env_model = env.get("ADVISOR_MODEL")
        env_key = env.get("ADVISOR_API_KEY") or env.get("OPENAI_API_KEY")
        env_effort = env.get("ADVISOR_REASONING_EFFORT")
        env_timeout = env.get("ADVISOR_TIMEOUT")
        env_repeat = env.get("ADVISOR_THOUGHT_REPEAT")
        env_uncertainty = env.get("ADVISOR_UNCERTAINTY_THRESHOLD")
        env_difficulty = env.get("ADVISOR_DIFFICULTY_THRESHOLD")
        env_cooldown = env.get("ADVISOR_COOLDOWN_SECONDS")

        api_url = cur.api_url
        if cli_api_url is not None:
            api_url = normalize_responses_endpoint(cli_api_url)
        elif cur.api_url == DEFAULT_RESPONSES_URL and env_url:
            api_url = normalize_responses_endpoint(env_url)

        model = cli_model.strip() if (cli_model and cli_model.strip()) else (cur.model or (env_model.strip() if env_model else None))
        api_key = cur.api_key or (env_key.strip() if env_key else None)

        reasoning_effort = cur.reasoning_effort
        if reasoning_effort is None and env_effort and env_effort.strip():
            effort = env_effort.strip().lower()
            if effort not in _VALID_REASONING_EFFORTS:
                raise ValueError(f"ADVISOR_REASONING_EFFORT must be one of: {', '.join(sorted(_VALID_REASONING_EFFORTS))}")
            reasoning_effort = effort

        timeout_seconds = cur.timeout_seconds
        if env_timeout and cur.timeout_seconds == cls.timeout_seconds:
            timeout_seconds = _parse_positive_float(env_timeout, "ADVISOR_TIMEOUT")

        max_output_tokens = cur.max_output_tokens
        env_max_tokens = env.get("ADVISOR_MAX_OUTPUT_TOKENS")
        if env_max_tokens and cur.max_output_tokens == cls.max_output_tokens:
            max_output_tokens = _parse_positive_int(env_max_tokens, "ADVISOR_MAX_OUTPUT_TOKENS", minimum=32)
        elif reasoning_effort in {"medium", "high"} and max_output_tokens == cls.max_output_tokens:
            # OpenAI Responses API counts reasoning tokens toward max_output_tokens.
            max_output_tokens = 4096

        thought_repeat_threshold = cur.thought_repeat_threshold
        if cli_thought_repeat is not None:
            thought_repeat_threshold = _parse_positive_int(cli_thought_repeat, "--advisor-thought-repeat", minimum=2)
        elif env_repeat and cur.thought_repeat_threshold == cls.thought_repeat_threshold:
            thought_repeat_threshold = _parse_positive_int(env_repeat, "ADVISOR_THOUGHT_REPEAT", minimum=2)

        uncertainty_threshold = cur.uncertainty_threshold
        if cli_uncertainty_threshold is not None:
            uncertainty_threshold = _parse_positive_int(
                cli_uncertainty_threshold, "--advisor-uncertainty-threshold", minimum=1,
            )
        elif env_uncertainty and cur.uncertainty_threshold == cls.uncertainty_threshold:
            uncertainty_threshold = _parse_positive_int(env_uncertainty, "ADVISOR_UNCERTAINTY_THRESHOLD", minimum=1)

        difficulty_threshold = cur.difficulty_threshold
        if cli_difficulty_threshold is not None:
            difficulty_threshold = _parse_positive_int(
                cli_difficulty_threshold, "--advisor-difficulty-threshold", minimum=2,
            )
        elif env_difficulty and cur.difficulty_threshold == cls.difficulty_threshold:
            difficulty_threshold = _parse_positive_int(env_difficulty, "ADVISOR_DIFFICULTY_THRESHOLD", minimum=2)

        cooldown_seconds = cur.cooldown_seconds
        if cli_cooldown_seconds is not None:
            cooldown_seconds = _parse_positive_float(cli_cooldown_seconds, "--advisor-cooldown-seconds", allow_zero=True)
        elif env_cooldown and cur.cooldown_seconds == cls.cooldown_seconds:
            cooldown_seconds = _parse_positive_float(env_cooldown, "ADVISOR_COOLDOWN_SECONDS", allow_zero=True)

        pause_while_waiting = cur.pause_while_waiting
        if cli_pause_while_waiting is not None:
            pause_while_waiting = bool(cli_pause_while_waiting)

        # Auto-enable when a model is configured via CLI or env, unless explicitly disabled in config.
        explicitly_disabled = (base is not None and not base.enabled and base.model is not None)
        enabled = cur.enabled or (bool(model) and not explicitly_disabled and (cli_model is not None or bool(env_model)))
        if cli_model is not None:
            enabled = True
        if enabled and not model:
            raise ValueError("Advisor is enabled but no model is configured; set advisor.model, ADVISOR_MODEL, or --advisor-model")

        return cls(
            enabled=enabled,
            api_url=api_url,
            model=model,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
            reasoning_effort=reasoning_effort,
            cooldown_seconds=cooldown_seconds,
            frame_sample_interval_seconds=cur.frame_sample_interval_seconds,
            max_images=cur.max_images,
            thought_repeat_threshold=thought_repeat_threshold,
            uncertainty_threshold=uncertainty_threshold,
            difficulty_threshold=difficulty_threshold,
            subgoal_ttl_seconds=cur.subgoal_ttl_seconds,
            pause_while_waiting=pause_while_waiting,
            image_max_width=cur.image_max_width,
        )


@dataclass(frozen=True)
class AdvisorAdvice:
    """Structured guidance returned by the cloud Responses API model."""

    stuck: bool
    diagnosis: str
    subgoal: str
    resume_main_goal: bool
    raw_text: str = ""
    latency_ms: float = 0.0


def _extract_sse_responses_text(raw_bytes: bytes) -> str:
    """Extract output text if a Responses proxy replies with SSE (text/event-stream)."""
    deltas: list[str] = []
    completed_body = None
    for line in raw_bytes.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            event = orjson.loads(data)
        except Exception:
            continue
        if not isinstance(event, dict):
            continue
        etype = event.get("type")
        if etype == "response.output_text.delta" and isinstance(event.get("delta"), str):
            deltas.append(event["delta"])
        elif etype == "response.completed" and isinstance(event.get("response"), dict):
            completed_body = event["response"]
    if deltas:
        return "".join(deltas).strip()
    if completed_body is not None:
        return _extract_responses_text(completed_body)
    raise ValueError("Responses API SSE stream contained no output text")


def _extract_responses_text(body: dict[str, Any]) -> str:
    """Extract assistant text from an OpenAI Responses API JSON body."""
    top_text = body.get("output_text")
    if isinstance(top_text, str) and top_text.strip():
        return top_text.strip()
    output = body.get("output")
    if not isinstance(output, list):
        raise ValueError(f"Unexpected Responses API payload (missing output): {json.dumps(body, ensure_ascii=False)[:400]}")
    parts: list[str] = []
    for item in output:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "output_text" and isinstance(item.get("text"), str):
            parts.append(item["text"])
            continue
        content = item.get("content")
        if isinstance(content, list):
            for chunk in content:
                if isinstance(chunk, dict) and chunk.get("type") in {"output_text", "text"}:
                    text = chunk.get("text")
                    if isinstance(text, str):
                        parts.append(text)
    combined = "".join(parts).strip()
    if not combined:
        raise ValueError(f"Responses API returned no output_text: {json.dumps(body, ensure_ascii=False)[:400]}")
    return combined


def _parse_advice_json(raw_text: str, latency_ms: float) -> AdvisorAdvice:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # Graceful fallback if a proxy ignored JSON instructions and returned plain text guidance.
        cleaned = re.sub(r"\s+", " ", raw_text).strip()
        return AdvisorAdvice(
            stuck=bool(cleaned),
            diagnosis="",
            subgoal=cleaned[:220],
            resume_main_goal=not bool(cleaned),
            raw_text=raw_text,
            latency_ms=latency_ms,
        )
    if not isinstance(parsed, dict):
        raise ValueError("Advisor JSON response must be an object")
    subgoal = str(parsed.get("subgoal") or "").strip()
    diagnosis = str(parsed.get("diagnosis") or "").strip()
    resume_main = bool(parsed.get("resume_main_goal", False)) or not subgoal
    stuck = bool(parsed.get("stuck", bool(subgoal)))
    return AdvisorAdvice(
        stuck=stuck,
        diagnosis=diagnosis,
        subgoal="" if resume_main else subgoal[:240],
        resume_main_goal=resume_main,
        raw_text=raw_text,
        latency_ms=latency_ms,
    )


class ResponsesAdvisorClient:
    """Thin OpenAI Responses API (POST /v1/responses) client for multimodal guidance."""

    def __init__(self, settings: AdvisorSettings):
        self.settings = settings
        self.api_url = normalize_responses_endpoint(settings.api_url)
        endpoint = urlsplit(self.api_url)
        if settings.api_key and endpoint.scheme == "http" and not _is_loopback(endpoint.hostname):
            logging.getLogger(__name__).warning(
                "ADVISOR_API_KEY will be sent over unencrypted HTTP to a non-loopback host. Use HTTPS to protect it."
            )
        self._session = requests.Session()
        self._session_lock = threading.Lock()
        self._active_requests = 0
        self._closing = False

    def close(self):
        with self._session_lock:
            if self._closing:
                return
            self._closing = True
            if self._active_requests == 0:
                self._session.close()

    def _post(self, payload: dict[str, Any]) -> requests.Response:
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        encoded = orjson.dumps(payload)
        with self._session_lock:
            if self._closing:
                raise RuntimeError("Advisor client is closed")
            self._active_requests += 1
        try:
            resp = self._session.post(
                self.api_url,
                data=encoded,
                headers=headers,
                timeout=self.settings.timeout_seconds,
                allow_redirects=False,
            )
            if 300 <= resp.status_code < 400:
                raise requests.HTTPError(
                    f"Advisor API returned HTTP {resp.status_code}. Redirects are disabled.",
                    response=resp,
                )
            return resp
        finally:
            with self._session_lock:
                self._active_requests -= 1
                if self._closing and self._active_requests == 0:
                    self._session.close()

    def build_payload(
        self,
        *,
        images_b64: list[str],
        context_text: str,
        language: str = "zh",
        use_json_schema: bool = True,
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "input_text", "text": context_text}]
        for b64 in images_b64:
            content.append({
                "type": "input_image",
                "image_url": f"data:image/jpeg;base64,{b64}",
            })
        payload: dict[str, Any] = {
            "model": self.settings.model,
            "instructions": _ADVISOR_SYSTEM_PROMPT_EN if language == "en" else _ADVISOR_SYSTEM_PROMPT_ZH,
            "input": [{"role": "user", "content": content}],
            "max_output_tokens": self.settings.max_output_tokens,
        }
        if self.settings.reasoning_effort:
            payload["reasoning"] = {"effort": self.settings.reasoning_effort}
        if use_json_schema:
            payload["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "advisor_guidance",
                    "strict": True,
                    "schema": _ADVISOR_JSON_SCHEMA,
                }
            }
        return payload

    def advise(
        self,
        *,
        images_b64: list[str],
        context_text: str,
        language: str = "zh",
    ) -> AdvisorAdvice:
        started = time.perf_counter()
        payload = self.build_payload(
            images_b64=images_b64,
            context_text=context_text,
            language=language,
            use_json_schema=True,
        )
        resp = self._post(payload)
        if resp.status_code in {429, 502, 503, 504}:
            time.sleep(1.0)
            resp = self._post(payload)
        if resp.status_code == 400:
            # Some OpenAI-compatible Responses gateways do not support strict json_schema.
            fallback_payload = self.build_payload(
                images_b64=images_b64,
                context_text=context_text,
                language=language,
                use_json_schema=False,
            )
            resp = self._post(fallback_payload)
            if resp.status_code in {429, 502, 503, 504}:
                time.sleep(1.0)
                resp = self._post(fallback_payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"Advisor Responses API HTTP {resp.status_code}: {resp.text[:500]}")
        content_type = (getattr(resp, "headers", None) or {}).get("Content-Type", "")
        if "text/event-stream" in content_type.lower() or resp.content.lstrip().startswith(b"event:") or resp.content.lstrip().startswith(b"data:"):
            raw_text = _extract_sse_responses_text(resp.content)
        else:
            body = orjson.loads(resp.content)
            raw_text = _extract_responses_text(body)
        latency_ms = (time.perf_counter() - started) * 1000
        return _parse_advice_json(raw_text, latency_ms)


def encode_advisor_frame(frame: np.ndarray, *, max_width: int = 960, quality: int = 80) -> str:
    """Encode an observed BGR frame to compact base64 JPEG for the cloud advisor."""
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
        frame = np.asarray(np.clip(frame, 0, 255), dtype=np.uint8)
    h, w = frame.shape[:2]
    if w > max_width > 0:
        scale = max_width / w
        tw = max(32, int(round(w * scale)))
        th = max(32, int(round(h * scale)))
        resized = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
    else:
        resized = frame
    ok, encoded = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode frame for advisor")
    return base64.b64encode(encoded).decode("utf-8")


def _text_similarity(a: str, b: str) -> float:
    """Character bigram Jaccard similarity — fast, dependency-free, works well for CJK and English."""
    sa = re.sub(r"\s+", "", a.lower())
    sb = re.sub(r"\s+", "", b.lower())
    if not sa or not sb:
        return 0.0
    if sa == sb:
        return 1.0
    if len(sa) < 2 or len(sb) < 2:
        return 1.0 if sa == sb else 0.0
    ga = {sa[i : i + 2] for i in range(len(sa) - 1)}
    gb = {sb[i : i + 2] for i in range(len(sb) - 1)}
    union = len(ga | gb)
    return (len(ga & gb) / union) if union else 0.0


def compose_staged_instruction(base_instruction: str, subgoal: str | None, *, language: str = "zh") -> str:
    """Combine the persistent main objective with a temporary staged sub-goal."""
    base = base_instruction.strip()
    step = (subgoal or "").strip()
    if not step:
        return base
    if language == "en":
        return f"{base}. Current staged guidance: {step} (resume the main goal once completed)"
    return f"{base}。当前阶段优先指引：{step}（完成此阶段后继续主目标）"


class AdvisorCoordinator:
    """Tracks local-agent stagnation, builds multimodal prompts, and manages staged instructions."""

    def __init__(
        self,
        settings: AdvisorSettings,
        *,
        base_instruction: str,
        game_name: str,
        language: str = "zh",
        client: ResponsesAdvisorClient | None = None,
        clock=time.monotonic,
    ):
        self.settings = settings
        self.base_instruction = base_instruction.strip()
        self.game_name = game_name
        self.language = language
        self.client = client if client is not None else (
            ResponsesAdvisorClient(settings) if settings.enabled else None
        )
        self._clock = clock

        self.active_subgoal: str | None = None
        self.subgoal_applied_at: float | None = None
        self._last_trigger_at: float | None = None
        self._last_keyframe_at: float = 0.0
        self._keyframes: deque[tuple[float, str]] = deque(maxlen=max(1, settings.max_images - 1))
        self._latest_frame: np.ndarray | None = None
        self._recent_thoughts: deque[str] = deque(maxlen=8)
        self._recent_actions: deque[str] = deque(maxlen=12)
        self._repeated_thoughts: int = 0
        self._periodic_window: deque[bool] = deque(maxlen=6)
        self._uncertainty_streak: int = 0
        self._difficulty_streak: int = 0
        self._uncertainty_signals: list[str] = []
        self._difficulty_signals: list[str] = []
        self._regress_window: deque[list[str]] = deque(maxlen=6)
        self._consecutive_failures: int = 0
        self._retry_after: float | None = None
        self._pending_retry_reason: str | None = None
        self._pending_retry_signals: tuple[str, ...] = ()
        self.last_trigger_signals: tuple[str, ...] = ()

    @property
    def enabled(self) -> bool:
        return bool(self.settings.enabled and self.client is not None)

    @property
    def current_instruction(self) -> str:
        return compose_staged_instruction(self.base_instruction, self.active_subgoal, language=self.language)

    def close(self):
        if self.client is not None:
            self.client.close()

    def _clear_streaks(self):
        self._repeated_thoughts = 0
        self._periodic_window.clear()
        self._uncertainty_streak = 0
        self._difficulty_streak = 0
        self._uncertainty_signals.clear()
        self._difficulty_signals.clear()
        self._regress_window.clear()

    def _clear_retry_state(self):
        self._consecutive_failures = 0
        self._retry_after = None
        self._pending_retry_reason = None
        self._pending_retry_signals = ()

    def reset_tracking(self):
        """Reset trigger counters after a pause, context reset, or new sub-goal."""
        self._clear_streaks()
        self._clear_retry_state()
        self.last_trigger_signals = ()

    def update_base_instruction(self, new_instruction: str) -> str:
        """Hot-update the main task objective and clear any stale staged sub-goal."""
        cleaned = (new_instruction or "").strip()
        if not cleaned:
            raise ValueError("instruction must not be empty")
        self.base_instruction = cleaned
        self.active_subgoal = None
        self.subgoal_applied_at = None
        self.reset_tracking()
        return self.current_instruction

    def observe_frame(self, frame: np.ndarray) -> bool:
        """Sample keyframes for multimodal context; return True if an expired sub-goal reverted."""
        if not self.enabled or frame is None:
            return False
        now = self._clock()
        self._latest_frame = frame
        if now - self._last_keyframe_at >= self.settings.frame_sample_interval_seconds:
            self._keyframes.append((now, encode_advisor_frame(frame, max_width=self.settings.image_max_width)))
            self._last_keyframe_at = now

        if (
            self.active_subgoal
            and self.settings.subgoal_ttl_seconds > 0
            and self.subgoal_applied_at is not None
            and (now - self.subgoal_applied_at) >= self.settings.subgoal_ttl_seconds
        ):
            self.active_subgoal = None
            self.subgoal_applied_at = None
            return True
        return False

    def observe_step_result(self, thought: str, action: list | None):
        """Track local model thoughts, uncertainty/impasse cues, and compact action summaries."""
        if not self.enabled:
            return
        cleaned = (thought or "").strip()
        if cleaned:
            recent_window = list(self._recent_thoughts)[-3:]
            if recent_window and any(_text_similarity(cleaned, prev) >= 0.72 for prev in recent_window):
                self._repeated_thoughts += 1
            else:
                self._repeated_thoughts = 1

            # Detect longer A->B->C->A->B->C periodic loops over a 6-turn sliding window (>= 0.52).
            periodic_window = list(self._recent_thoughts)[-6:]
            is_periodic_hit = bool(
                periodic_window and any(_text_similarity(cleaned, prev) >= 0.52 for prev in periodic_window)
            )
            self._periodic_window.append(is_periodic_hit)

            uncertainty_hits = match_uncertainty_signals(cleaned)
            impasse_hits = match_impasse_signals(cleaned)
            regress_hits = match_loop_regress_signals(cleaned)
            if uncertainty_hits:
                self._uncertainty_streak += 1
                for hit in uncertainty_hits:
                    if hit not in self._uncertainty_signals:
                        self._uncertainty_signals.append(hit)
            else:
                self._uncertainty_streak = 0
                self._uncertainty_signals.clear()

            combined_hits = uncertainty_hits + [
                h for h in (*impasse_hits, *regress_hits) if h not in uncertainty_hits
            ]
            if combined_hits:
                self._difficulty_streak += 1
                for hit in combined_hits:
                    if hit not in self._difficulty_signals:
                        self._difficulty_signals.append(hit)
            else:
                self._difficulty_streak = 0
                self._difficulty_signals.clear()

            self._regress_window.append(regress_hits)
            self._recent_thoughts.append(cleaned)
        if action:
            keys = sorted({k for _, ks in action for k in ks})
            dx = sum(m[0] for m, _ in action)
            dy = sum(m[1] for m, _ in action)
            summary = f"keys={keys or '[]'} mouse=({dx},{dy})"
            self._recent_actions.append(summary)

    def should_trigger(self, *, manual_requested: bool = False) -> str | None:
        """Return a trigger reason string if the advisor should be consulted now, else None."""
        if not self.enabled or self._latest_frame is None:
            return None
        now = self._clock()
        if manual_requested:
            return "manual_hotkey"
        if self._pending_retry_reason is not None:
            if self._retry_after is not None and now < self._retry_after:
                return None
            return self._pending_retry_reason
        if self._last_trigger_at is not None and (now - self._last_trigger_at) < self.settings.cooldown_seconds:
            return None
        if self._uncertainty_streak >= self.settings.uncertainty_threshold:
            return "thought_uncertainty"
        if self._repeated_thoughts >= self.settings.thought_repeat_threshold:
            return "repeated_thought"
        if self._difficulty_streak >= self.settings.difficulty_threshold:
            return "thought_difficulty"
        regress_turns = sum(1 for hits in self._regress_window if hits)
        if regress_turns >= 3:
            return "loop_regression"
        periodic_turns = sum(1 for hit in self._periodic_window if hit)
        if periodic_turns >= 3:
            return "periodic_loop"
        return None

    def mark_triggered(self, reason: str | None = None):
        self._last_trigger_at = self._clock()
        retrying = self._pending_retry_reason is not None and reason == self._pending_retry_reason
        prev_retry_signals = self._pending_retry_signals
        self._retry_after = None
        self._pending_retry_reason = None
        self._pending_retry_signals = ()

        if reason == "thought_uncertainty" and self._uncertainty_signals:
            self.last_trigger_signals = tuple(self._uncertainty_signals[:8])
        elif reason == "thought_difficulty" and self._difficulty_signals:
            self.last_trigger_signals = tuple(self._difficulty_signals[:8])
        elif reason == "loop_regression" and any(self._regress_window):
            uniq: list[str] = []
            for hits in self._regress_window:
                for h in hits:
                    if h not in uniq:
                        uniq.append(h)
            self.last_trigger_signals = tuple(uniq[:8])
        elif retrying and prev_retry_signals:
            self.last_trigger_signals = prev_retry_signals
        else:
            self.last_trigger_signals = ()
        self._clear_streaks()

    def mark_request_failed(self, reason: str | None = None) -> float:
        """Use a shorter backoff and preserve stuck state when an API call fails (e.g. HTTP 429/502)."""
        self._consecutive_failures += 1
        backoff = min(self.settings.cooldown_seconds, 8.0 * (2 ** min(self._consecutive_failures - 1, 2)))
        self._retry_after = self._clock() + backoff
        if reason and reason != "manual_hotkey" and self._consecutive_failures <= 3:
            self._pending_retry_reason = reason
            self._pending_retry_signals = self.last_trigger_signals
        else:
            self._pending_retry_reason = None
            self._pending_retry_signals = ()
        return backoff

    def prepare_request(self, reason: str) -> tuple[list[str], str]:
        """Snapshot recent keyframes + context text on the coordinator thread before calling the API."""
        images: list[str] = [b64 for _, b64 in self._keyframes]
        if self._latest_frame is not None:
            images.append(encode_advisor_frame(self._latest_frame, max_width=self.settings.image_max_width))
        images = images[-self.settings.max_images :]

        thoughts_block = "\n".join(f"- {t}" for t in list(self._recent_thoughts)[-5:]) or "- (无)"
        actions_block = ", ".join(list(self._recent_actions)[-6:]) or "(无)"

        signals = self.last_trigger_signals
        if not signals:
            if reason == "thought_uncertainty":
                signals = tuple(self._uncertainty_signals[:8])
            elif reason == "thought_difficulty":
                signals = tuple(self._difficulty_signals[:8])

        if self.language == "en":
            reason_desc = reason
            if signals:
                reason_desc = f"{reason} (matched cues: {', '.join(signals)})"
            context_text = (
                f"Game: {self.game_name}\n"
                f"Trigger reason: {reason_desc}\n"
                f"Main objective: {self.base_instruction}\n"
                f"Current staged guidance: {self.active_subgoal or '(none)'}\n"
                f"Recent local model thoughts:\n{thoughts_block}\n"
                f"Recent local actions: {actions_block}\n"
                f"Attached are {len(images)} chronological screenshots (oldest to latest). "
                "Analyze the latest screen and return JSON guidance."
            )
        else:
            reason_desc = reason
            if signals:
                reason_desc = f"{reason}（连续命中关键词：{'、'.join(signals)}）"
            context_text = (
                f"游戏：{self.game_name}\n"
                f"触发原因：{reason_desc}\n"
                f"主任务目标：{self.base_instruction}\n"
                f"当前阶段指引：{self.active_subgoal or '（无）'}\n"
                f"本地小模型最近思考：\n{thoughts_block}\n"
                f"本地小模型最近动作：{actions_block}\n"
                f"附带按时间从旧到新排列的 {len(images)} 张游戏截图（最后一张为最新画面）。"
                "请分析最新画面并严格按 JSON 输出阶段性脱困指引。"
            )
        return images, context_text

    def request_advice(self, images_b64: list[str], context_text: str) -> AdvisorAdvice:
        assert self.client is not None
        return self.client.advise(
            images_b64=images_b64,
            context_text=context_text,
            language=self.language,
        )

    def apply_advice(self, advice: AdvisorAdvice) -> tuple[bool, str]:
        """Apply parsed advice; return (instruction_changed, new_instruction)."""
        prev = self.current_instruction
        now = self._clock()
        if advice.resume_main_goal or not advice.subgoal:
            self.active_subgoal = None
            self.subgoal_applied_at = None
        else:
            self.active_subgoal = advice.subgoal
            self.subgoal_applied_at = now
        self._clear_streaks()
        self._clear_retry_state()
        new_inst = self.current_instruction
        return new_inst != prev, new_inst
