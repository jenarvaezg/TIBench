"""Multi-provider LLM adapters (OpenAI, Anthropic, Google Gemini, and deterministic Mock)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Protocol

from tenacity import retry, retry_if_exception, wait_exponential

from tibench.bots.base import AgentProtocol
from tibench.engine.models import AuthoritativeState, PendingDecision
from tibench.harness.pricing import TokenUsage, min_cacheable_prefix_tokens
from tibench.harness.prompt_builder import PromptBlocks
from tibench.harness.tools import ToolSpec

_log = logging.getLogger(__name__)

# Output-token floors: hidden reasoning/thinking tokens count against the limit, so a low cap truncates
# reasoning models before they ever emit the tool call (classified as `truncation`, not a model error).
REASONING_MIN_OUTPUT_TOKENS = 4096
GEMINI_THINKING_MIN_OUTPUT_TOKENS = 2048
# One explicit default for every API provider (OpenAI, OpenRouter, Anthropic, Google/Vertex) so seats are
# compared under equal generation settings; temperature / reasoning effort / thinking budget default to None
# (= the provider's own default) and are only sent when set explicitly.
DEFAULT_MAX_OUTPUT_TOKENS = 4096
REASONING_EFFORTS: tuple[str, ...] = ("minimal", "low", "medium", "high")


@dataclass(frozen=True, slots=True)
class GenerationSettings:
    """Per-seat generation settings (recorded in the match header). None = provider default / not sent."""

    max_output_tokens: int | None = None
    temperature: float | None = None
    reasoning_effort: str | None = None
    thinking_budget: int | None = None

    def __post_init__(self) -> None:
        if self.max_output_tokens is not None and self.max_output_tokens < 1:
            raise ValueError(f"max_output_tokens must be >= 1, got {self.max_output_tokens}")
        if self.temperature is not None and not 0.0 <= self.temperature <= 2.0:
            raise ValueError(f"temperature must be in [0, 2], got {self.temperature}")
        if self.reasoning_effort is not None and self.reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {list(REASONING_EFFORTS)}, got {self.reasoning_effort!r}")
        if self.thinking_budget is not None and self.thinking_budget < 0:
            raise ValueError(f"thinking_budget must be >= 0, got {self.thinking_budget}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_output_tokens": self.max_output_tokens,
            "temperature": self.temperature,
            "reasoning_effort": self.reasoning_effort,
            "thinking_budget": self.thinking_budget,
        }

    def merged(self, override: GenerationSettings | None) -> GenerationSettings:
        """Fields set in `override` win over this one."""
        if override is None:
            return self
        return GenerationSettings(
            max_output_tokens=override.max_output_tokens if override.max_output_tokens is not None else self.max_output_tokens,
            temperature=override.temperature if override.temperature is not None else self.temperature,
            reasoning_effort=override.reasoning_effort if override.reasoning_effort is not None else self.reasoning_effort,
            thinking_budget=override.thinking_budget if override.thinking_budget is not None else self.thinking_budget,
        )


def _warn_unsupported(provider: str, model_id: str, **fields: Any) -> None:
    for name, val in fields.items():
        if val is not None:
            _log.warning("%s:%s ignores generation setting %s=%r (not supported by this adapter)", provider, model_id, name, val)

@dataclass(frozen=True, slots=True)
class LLMResponse:
    tool_name: str | None
    tool_args: dict[str, Any]
    raw_text: str
    usage: TokenUsage
    latency_ms: float
    model_id: str
    provider: str
    finish_reason: str | None = None  # Provider stop/finish reason, normalised to str
    truncated: bool = False  # True when generation hit the output-token limit (length/max_tokens/MAX_TOKENS)
    refusal: bool = False  # True when the provider reports a safety refusal / content filter (not illegal, not infra)


class HarnessInfraError(RuntimeError):
    """Raised when an LLM call fails for infrastructure reasons (network, auth, 5xx, rate limit after retries).

    Infra failures are NOT model decisions: the agent raises this instead of playing a fallback move, so the
    caller (match/tournament runner) can abort, pause or reschedule the match. `events` holds engine events
    already emitted during the interrupted decision (e.g. a sent message) so the caller can still log them.
    """

    def __init__(
        self,
        message: str,
        *,
        faction: str | None = None,
        decision_kind: str | None = None,
        provider: str | None = None,
        model_id: str | None = None,
        cause: BaseException | None = None,
        events: list[Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.faction = faction
        self.decision_kind = decision_kind
        self.provider = provider
        self.model_id = model_id
        self.cause = cause
        self.events = list(events or [])


# Exception text produced when the MODEL (not the infrastructure) emitted an unparsable tool call
# (e.g. Ollama returns HTTP 500 "error parsing tool call"). These count as model errors, not infra.
_MODEL_FAULT_MARKERS: tuple[str, ...] = ("error parsing tool call", "failed to parse tool call", "invalid tool call")


class ModelOutputError(RuntimeError):
    """The provider rejected the MODEL's output (e.g. Ollama HTTP 500 "error parsing tool call").

    It is a model fault (counted as an illegal attempt and shown to the model), never retried as transport.
    """


def classify_adapter_exception(exc: BaseException) -> str:
    """Return `"model_error"` for exceptions caused by malformed model output, else `"infra"`."""
    if isinstance(exc, ModelOutputError):
        return "model_error"
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(m in text for m in _MODEL_FAULT_MARKERS):
        return "model_error"
    return "infra"


_TRUNCATION_REASONS: frozenset[str] = frozenset({"length", "max_tokens", "max_output_tokens"})


def is_truncation_reason(reason: Any) -> bool:
    """Detect output-limit truncation across providers (OpenAI `length`, Anthropic `max_tokens`, Gemini `MAX_TOKENS`)."""
    if reason is None:
        return False
    r = str(getattr(reason, "name", None) or getattr(reason, "value", None) or reason).lower()
    r = r.rsplit(".", 1)[-1]
    return r in _TRUNCATION_REASONS


# Provider stop reasons meaning "the model/provider refused" (Anthropic `refusal`, OpenAI `content_filter`,
# Gemini safety blocks). Classified as `refusal`: neither a rule violation nor an infrastructure failure.
_REFUSAL_REASONS: frozenset[str] = frozenset(
    {"refusal", "content_filter", "safety", "prohibited_content", "blocklist", "spii", "image_safety"}
)


def is_refusal_reason(reason: Any) -> bool:
    """Detect provider-reported refusals across providers (normalised like `is_truncation_reason`)."""
    if reason is None:
        return False
    r = str(getattr(reason, "name", None) or getattr(reason, "value", None) or reason).lower()
    r = r.rsplit(".", 1)[-1]
    return r in _REFUSAL_REASONS


class LLMAdapter(Protocol):
    provider: str
    model_id: str

    async def complete(
        self,
        blocks: PromptBlocks,
        *,
        state: AuthoritativeState | None = None,
        decision: PendingDecision | None = None,
        attempt: int = 1,
    ) -> LLMResponse: ...


# ---------------------------------------------------------------------------
# Retry policy: tenacity is the ONLY retry layer (SDK clients are built with max_retries=0), and it retries
# only transient failures (timeouts, connection errors, 408/409/429, 5xx) - never 400/401/403/404.
# ---------------------------------------------------------------------------

RETRY_ATTEMPTS = 4
RETRYABLE_STATUS_CODES = frozenset({408, 409, 429})


def _status_is_retryable(code: Any) -> bool:
    try:
        c = int(code)
    except (TypeError, ValueError):
        return False
    return c in RETRYABLE_STATUS_CODES or c >= 500


def _network_exception_types() -> tuple[type[BaseException], ...]:
    """Transport-level exception classes from whichever HTTP stacks are installed (httpx, httpx2, aiohttp)."""
    types_: list[type[BaseException]] = [TimeoutError, ConnectionError]
    for mod_name in ("httpx", "httpx2"):
        try:
            mod = __import__(mod_name)
        except ImportError:
            continue
        for attr in ("TransportError", "TimeoutException"):
            cls = getattr(mod, attr, None)
            if isinstance(cls, type):
                types_.append(cls)
    try:
        import aiohttp

        types_.append(aiohttp.ClientError)
    except ImportError:
        pass
    return tuple(types_)


def _is_retryable_sdk_error(exc: BaseException) -> bool:
    """Retry predicate for the OpenAI-compatible and Anthropic SDKs (and raw transport errors)."""
    if isinstance(exc, _network_exception_types()):
        return True
    name = type(exc).__name__
    # APIConnectionError / APITimeoutError have no HTTP status; both SDKs share these class names.
    if name in ("APIConnectionError", "APITimeoutError"):
        return True
    status = getattr(exc, "status_code", None)
    if status is not None:
        return _status_is_retryable(status)
    return False


# Rate limits (HTTP 429) get a longer, still bounded, schedule: more attempts and a longer backoff, and the
# server's `retry-after` / `retry-after-ms` header is honoured when the SDK exception exposes the response.
RATE_LIMIT_RETRY_ATTEMPTS = 6
RATE_LIMIT_MIN_WAIT_S = 5.0
RATE_LIMIT_MAX_WAIT_S = 90.0
MAX_RETRY_AFTER_S = 120.0
_base_wait = wait_exponential(multiplier=1, min=1, max=20)
_rate_limit_wait = wait_exponential(multiplier=RATE_LIMIT_MIN_WAIT_S, min=RATE_LIMIT_MIN_WAIT_S, max=RATE_LIMIT_MAX_WAIT_S)


def _exc_status(exc: BaseException | None) -> int | None:
    for attr in ("status_code", "code", "status"):
        val = getattr(exc, attr, None)
        try:
            if val is not None:
                return int(val)
        except (TypeError, ValueError):
            continue
    return None


def retry_after_seconds(exc: BaseException | None) -> float | None:
    """`retry-after` (seconds) / `retry-after-ms` from an SDK exception's HTTP response, capped; else None."""
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None)
    if headers is None:
        return None
    try:
        ms = headers.get("retry-after-ms")
        if ms is not None:
            return min(MAX_RETRY_AFTER_S, max(0.0, float(ms) / 1000.0))
        sec = headers.get("retry-after")
        if sec is not None:
            return min(MAX_RETRY_AFTER_S, max(0.0, float(sec)))
    except (TypeError, ValueError, AttributeError):  # HTTP-date form or odd header objects: use backoff
        return None
    return None


def _is_rate_limit(exc: BaseException | None) -> bool:
    return _exc_status(exc) == 429 or type(exc).__name__ == "RateLimitError"


def _retry_wait(retry_state: Any) -> float:
    exc = retry_state.outcome.exception() if retry_state.outcome is not None else None
    ra = retry_after_seconds(exc)
    if ra is not None:
        return ra
    if _is_rate_limit(exc):
        return float(_rate_limit_wait(retry_state))
    return float(_base_wait(retry_state))


def _retry_stop(retry_state: Any) -> bool:
    exc = retry_state.outcome.exception() if retry_state.outcome is not None else None
    limit = RATE_LIMIT_RETRY_ATTEMPTS if _is_rate_limit(exc) else RETRY_ATTEMPTS
    return retry_state.attempt_number >= limit


def _sdk_retry(predicate: Any = None) -> Any:
    return retry(
        retry=retry_if_exception(predicate or _is_retryable_sdk_error),
        wait=_retry_wait,
        stop=_retry_stop,
        reraise=True,
    )


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _longest_common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


# ---------------------------------------------------------------------------
# OpenAI / OpenAI-Compatible Adapter (OpenAI, OpenRouter, Ollama, vLLM)
# ---------------------------------------------------------------------------


def _to_openai_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        }
        for t in tools
    ]


def _extract_balanced_json_object(text: str, start_idx: int) -> str | None:
    """Extract a single balanced JSON object starting at `start_idx` (ignoring braces inside strings)."""
    if start_idx < 0 or start_idx >= len(text) or text[start_idx] != "{":
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start_idx, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start_idx : i + 1]
    return None


def _extract_fallback_tool_call(raw_text: str) -> tuple[str | None, dict[str, Any]]:
    """STRICT text fallback for local models WITHOUT native tool calling (Ollama / OpenAI-compatible servers).

    A mention is not a call: the reply (after dropping a leading ``<think>...</think>`` reasoning block and one
    surrounding code fence) must consist of EXACTLY one call and nothing else, in one of these forms:
    ``tool_name({...json...})``, ``tool_name(k="v", ...)``, ``tool_name()`` or a JSON object
    ``{"name": "...", "arguments": {...}}`` (optionally wrapped as ``{"function": {...}}``).
    Any surrounding prose ("I should not pass_turn() yet") returns ``(None, {})`` -> NO_TOOL_CALL.
    Callers must never use this for providers with native tool calling, nor on truncated replies.
    """
    import ast
    import re

    from tibench.harness.tools import TOOL_MODEL_REGISTRY

    valid_tools = set(TOOL_MODEL_REGISTRY.keys())
    text = (raw_text or "").strip()
    # Drop a leading reasoning block (qwen3-style); the remainder must still be exactly one call.
    text = re.sub(r"^<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fence = re.fullmatch(r"```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    if not text or "```" in text:
        return None, {}

    # Form 1: tool_name({...}) / tool_name(k=v) / tool_name()
    m = re.fullmatch(r"([a-z][a-z0-9_]*)\s*\((.*)\)\s*;?", text, flags=re.DOTALL)
    if m and m.group(1) in valid_tools:
        name, inner = m.group(1), m.group(2).strip()
        if not inner:
            return name, {}
        if inner.startswith("{"):
            if _extract_balanced_json_object(inner, 0) != inner:
                return "__MALFORMED_JSON__", {"raw_tool": name, "error": "Malformed JSON arguments"}
            try:
                obj = json.loads(inner)
            except json.JSONDecodeError as exc:
                return "__MALFORMED_JSON__", {"raw_tool": name, "error": str(exc)}
            return (name, obj) if isinstance(obj, dict) else ("__MALFORMED_JSON__", {"raw_tool": name, "error": "Arguments must be a JSON object"})
        try:
            node = ast.parse(f"f({inner})", mode="eval").body
            if isinstance(node, ast.Call) and not node.args and all(kw.arg is not None for kw in node.keywords):
                return name, {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}  # type: ignore[misc]
        except (SyntaxError, ValueError):
            pass
        return "__MALFORMED_JSON__", {"raw_tool": name, "error": "Unparsable call arguments"}

    # Form 2: a single JSON object {"name": ..., "arguments": {...}} spanning the whole reply
    if text.startswith("{") and _extract_balanced_json_object(text, 0) == text:
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            return None, {}
        if isinstance(obj, dict) and isinstance(obj.get("function"), dict):
            obj = obj["function"]
        if not isinstance(obj, dict):
            return None, {}
        name = obj.get("name") or obj.get("tool") or obj.get("tool_name")
        if not name or str(name) not in valid_tools:
            return None, {}
        args = obj.get("arguments", obj.get("args", obj.get("parameters", {})))
        if args is None:
            args = {}
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError as exc:
                return "__MALFORMED_JSON__", {"raw_tool": str(name), "error": str(exc)}
        if not isinstance(args, dict):
            return "__MALFORMED_JSON__", {"raw_tool": str(name), "error": "Arguments must be a JSON object"}
        return str(name), args
    return None, {}


class OpenAIAdapter:
    provider = "openai"

    def __init__(
        self,
        model_id: str = "gpt-4.1-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        provider_name: str = "openai",
        num_ctx: int | None = None,
        strict_tool_choice: bool = True,
        reasoning_effort: str | None = None,
        thinking_budget: int | None = None,
    ) -> None:
        from openai import AsyncOpenAI

        self.provider = provider_name
        self.model_id = model_id
        low_model = model_id.lower().split("/")[-1]
        self._is_reasoning_model = low_model.startswith(("o1", "o3", "o4", "gpt-5"))
        if self._is_reasoning_model and temperature is not None:
            _warn_unsupported(provider_name, model_id, temperature=temperature)  # reasoning models reject it
            temperature = None
        _warn_unsupported(provider_name, model_id, thinking_budget=thinking_budget)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.generation_settings = GenerationSettings(
            max_output_tokens=max_tokens, temperature=temperature, reasoning_effort=reasoning_effort
        )
        self._num_ctx = num_ctx
        self._strict_tool_choice = strict_tool_choice
        # Strict text fallback only for OpenAI-compatible local servers (not native tool-calling APIs)
        self._text_fallback = provider_name not in ("openai", "openrouter", "deepseek")
        resolved_key = api_key
        if resolved_key is None:
            if provider_name == "openai":
                resolved_key = os.environ.get("OPENAI_API_KEY")
            elif provider_name == "openrouter":
                resolved_key = os.environ.get("OPENROUTER_API_KEY")
            elif provider_name == "deepseek":
                resolved_key = os.environ.get("DEEPSEEK_API_KEY")
            elif provider_name == "ollama":
                resolved_key = "ollama"
        if not resolved_key:
            env_hint = {
                "openai": "OPENAI_API_KEY",
                "openrouter": "OPENROUTER_API_KEY",
                "deepseek": "DEEPSEEK_API_KEY",
            }.get(provider_name)
            raise ValueError(
                f"No API key for provider '{provider_name}'. "
                + (f"Set {env_hint}." if env_hint else "Pass api_key= explicitly.")
            )
        low_id = model_id.lower()
        self._openrouter_anthropic = provider_name == "openrouter" and (
            low_id.startswith("anthropic/") or "claude" in low_id
        )
        self._openrouter_gemini = provider_name == "openrouter" and (
            low_id.startswith("google/") or "gemini" in low_id
        )
        self._openrouter_cache_control = self._openrouter_anthropic or self._openrouter_gemini
        self._client = AsyncOpenAI(
            api_key=resolved_key,
            base_url=base_url,
            max_retries=0,  # tenacity owns retries (see _sdk_retry)
        )

    async def complete(
        self,
        blocks: PromptBlocks,
        *,
        state: AuthoritativeState | None = None,
        decision: PendingDecision | None = None,
        attempt: int = 1,
    ) -> LLMResponse:
        @_sdk_retry()
        async def _call() -> Any:
            is_reasoning_model = self._is_reasoning_model
            msgs: list[dict[str, Any]]
            if self._openrouter_cache_control:
                # OpenRouter forwards explicit `cache_control` breakpoints (Anthropic & Gemini) only on content
                # parts. Split Block 2a (immutable all round -> cached) from Block 2b (mutating round events ->
                # uncached) just like AnthropicAdapter, avoiding 1.25x mid-round cache_write churn (#15).
                eph = {"type": "ephemeral"}
                user_parts: list[dict[str, Any]] = []
                if blocks.round_static_context:
                    user_parts.append({"type": "text", "text": blocks.round_static_context, "cache_control": eph})
                    if blocks.round_events_log:
                        user_parts.append({"type": "text", "text": blocks.round_events_log})
                else:
                    user_parts.append({"type": "text", "text": blocks.semi_static_context, "cache_control": eph})
                user_parts.append({"type": "text", "text": blocks.dynamic_prompt})
                msgs = [
                    {"role": "system", "content": [{"type": "text", "text": blocks.static_system, "cache_control": eph}]},
                    {"role": "user", "content": user_parts},
                ]
            elif self.provider in ("openai", "openrouter", "deepseek"):
                if blocks.round_static_context:
                    tail = (
                        blocks.round_events_log + "\n\n" + blocks.dynamic_prompt
                        if blocks.round_events_log
                        else blocks.dynamic_prompt
                    )
                    msgs = [
                        {"role": "system", "content": blocks.static_system},
                        {"role": "user", "content": blocks.round_static_context},
                        {"role": "user", "content": tail},
                    ]
                else:
                    msgs = [
                        {"role": "system", "content": blocks.static_system},
                        {"role": "user", "content": blocks.semi_static_context},
                        {"role": "user", "content": blocks.dynamic_prompt},
                    ]
            else:
                msgs = [
                    {"role": "system", "content": blocks.static_system},
                    {"role": "user", "content": blocks.semi_static_context + "\n\n" + blocks.dynamic_prompt},
                ]
            use_required_tool = self._strict_tool_choice and not (
                self.provider == "deepseek" and "reasoner" in self.model_id.lower()
            )
            kwargs: dict[str, Any] = {
                "model": self.model_id,
                "messages": msgs,
                "tools": _to_openai_tools(blocks.tools),
                "tool_choice": "required" if use_required_tool else "auto",
            }
            extra_body: dict[str, Any] = {}
            if is_reasoning_model:
                # Hidden reasoning tokens count against this limit (explicit, equal default for every provider)
                kwargs["max_completion_tokens"] = self.max_tokens
            else:
                kwargs["max_tokens"] = self.max_tokens
            if self.temperature is not None:
                kwargs["temperature"] = self.temperature
            if self.reasoning_effort is not None:
                if self.provider == "openrouter":
                    extra_body["reasoning"] = {"effort": self.reasoning_effort}
                else:
                    kwargs["reasoning_effort"] = self.reasoning_effort
            if self._strict_tool_choice:
                kwargs["parallel_tool_calls"] = False
            if self._num_ctx is not None:
                extra_body["options"] = {"num_ctx": self._num_ctx}
            if extra_body:
                kwargs["extra_body"] = extra_body
            return await self._client.chat.completions.create(**kwargs)

        t0 = time.perf_counter()
        resp = await _call()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        choice0 = resp.choices[0]
        msg = choice0.message
        finish_reason = getattr(choice0, "finish_reason", None)
        tool_name: str | None = None
        tool_args: dict[str, Any] = {}
        if msg.tool_calls:
            tc = msg.tool_calls[0]
            orig_name = tc.function.name
            try:
                parsed_args = json.loads(tc.function.arguments or "{}")
                if isinstance(parsed_args, dict):
                    tool_name = orig_name
                    tool_args = parsed_args
                else:
                    tool_name = "__MALFORMED_JSON__"
                    tool_args = {"raw_tool": orig_name, "error": "Tool arguments must be a JSON object"}
            except json.JSONDecodeError as exc:
                tool_name = "__MALFORMED_JSON__"
                tool_args = {"raw_tool": orig_name, "error": str(exc)}
        elif msg.content and self._text_fallback and not is_truncation_reason(finish_reason):
            # Only OpenAI-compatible local servers (Ollama/vLLM models without tool support) get the strict
            # whole-reply text fallback; OpenAI/OpenRouter have native tool calling, so prose is never executed.
            tool_name, tool_args = _extract_fallback_tool_call(msg.content)

        u = resp.usage
        prompt_toks = getattr(u, "prompt_tokens", 0) or 0
        details = getattr(u, "prompt_tokens_details", None)
        cached_toks = getattr(details, "cached_tokens", 0) or 0
        if not cached_toks:
            cached_toks = getattr(u, "prompt_cache_hit_tokens", 0) or 0  # DeepSeek API
        cache_write_toks = getattr(details, "cache_write_tokens", 0) or 0  # OpenRouter (Anthropic upstream)
        if not isinstance(cache_write_toks, int):
            cache_write_toks = 0
        out_toks = getattr(u, "completion_tokens", 0) or 0

        return LLMResponse(
            tool_name=tool_name,
            tool_args=tool_args if isinstance(tool_args, dict) else {},
            raw_text=msg.content or "",
            usage=TokenUsage(
                input_tokens=max(0, prompt_toks - cached_toks - cache_write_toks),
                cache_read_tokens=cached_toks,
                cache_write_tokens=cache_write_toks,
                output_tokens=out_toks,
            ),
            latency_ms=latency_ms,
            model_id=self.model_id,
            provider=self.provider,
            finish_reason=str(finish_reason) if finish_reason is not None else None,
            truncated=is_truncation_reason(finish_reason),
            refusal=is_refusal_reason(finish_reason) or bool(getattr(msg, "refusal", None)),
        )


# ---------------------------------------------------------------------------
# Anthropic Adapter (Explicit 2-Breakpoint Ephemeral Prompt Caching)
# ---------------------------------------------------------------------------


def _to_anthropic_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    converted = [
        {
            "name": t.name,
            "description": t.description,
            "input_schema": t.parameters,
        }
        for t in tools
    ]
    if converted:
        # Cache breakpoint on static tool catalog
        converted[-1]["cache_control"] = {"type": "ephemeral"}
    return converted


# Claude models that reject `thinking={"type": "enabled", "budget_tokens": N}` with a 400 (adaptive thinking only).
_ANTHROPIC_NO_BUDGET_PREFIXES = (
    "claude-fable", "claude-mythos", "claude-opus-5", "claude-opus-4-7", "claude-opus-4-8",
    "claude-sonnet-5", "claude-haiku-5",
)
_ANTHROPIC_EFFORTS = ("low", "medium", "high")  # subset of REASONING_EFFORTS the Messages API accepts


def anthropic_effort(model_id: str, *, reasoning_effort: str | None, thinking_budget: int | None) -> str | None:
    """Validate Anthropic generation settings; return the `output_config.effort` value to send (or None).

    Raises ValueError for a thinking budget on a model that only supports adaptive thinking.
    """
    if thinking_budget is not None and model_id.lower().startswith(_ANTHROPIC_NO_BUDGET_PREFIXES):
        raise ValueError(
            f"anthropic:{model_id} rejects thinking budgets (budget_tokens); use --reasoning-effort low|medium|high"
        )
    if reasoning_effort is None:
        return None
    if reasoning_effort not in _ANTHROPIC_EFFORTS:
        _warn_unsupported("anthropic", model_id, reasoning_effort=reasoning_effort)
        return None
    return reasoning_effort


class AnthropicAdapter:
    """Claude via the Messages API.

    Request shape notes (anthropic>=2.x SDK / current models):
    - No sampling params: the 2.x SDK's `messages.create` has no `temperature`/`top_p`/`top_k`, and the
      current API version rejects them on every model.
    - `tool_choice={"type": "auto", "disable_parallel_tool_use": True}`: forced `any`/`tool` returns 400 on
      the newest models (e.g. Opus 5.5 / Sonnet 5.5 / Fable 5.1+). The prompt requires exactly one tool call;
      a text-only reply is NOT converted into a call (native tool calling: prose is never executed).
    - `stop_reason == "refusal"` is reported as `LLMResponse.refusal` (classified separately, not illegal).
    - `max_tokens` defaults to DEFAULT_MAX_OUTPUT_TOKENS (4096, same as every API provider) because thinking
      is always on for some current models and counts against `max_tokens`; only generated tokens are billed.
    - `reasoning_effort` low/medium/high is sent as `output_config={"effort": ...}` (set it explicitly when
      comparing models: defaults differ, e.g. Opus 5.5 / Haiku 5.5 default to medium, others to high);
      "minimal" has no Anthropic equivalent and is ignored with a warning.
    - `thinking_budget` (explicit only) is sent as `thinking={"type": "enabled", "budget_tokens": N}` and is
      ONLY valid on older models: current ones (Fable/Mythos, Opus 4.7+/5.x, Sonnet 5.x, Haiku 5.x) reject
      `budget_tokens` with a 400, so the constructor raises ValueError instead of failing every call.
    """

    provider = "anthropic"

    def __init__(
        self,
        model_id: str = "claude-haiku-4-5",
        api_key: str | None = None,
        max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        thinking_budget: int | None = None,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        effort = anthropic_effort(model_id, reasoning_effort=reasoning_effort, thinking_budget=thinking_budget)
        from anthropic import AsyncAnthropic

        _warn_unsupported("anthropic", model_id, temperature=temperature)
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.thinking_budget = thinking_budget
        self.effort = effort
        self.generation_settings = GenerationSettings(
            max_output_tokens=max_tokens, reasoning_effort=effort, thinking_budget=thinking_budget
        )
        # api_key=None lets the SDK resolve ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN / `ant auth login` profile.
        self._cache_warned = False
        self._client = AsyncAnthropic(api_key=api_key, max_retries=0)  # tenacity owns retries

    def _request_kwargs(self, blocks: PromptBlocks) -> dict[str, Any]:
        # Split Block 2a (immutable all round -> Breakpoint 3) from Block 2b (mutating events, uncached)
        # so mid-round public events NEVER force 1.25x cache_creation rewrites!
        user_blocks: list[dict[str, Any]] = []
        if blocks.round_static_context:
            user_blocks.append(
                {
                    "type": "text",
                    "text": blocks.round_static_context,
                    "cache_control": {"type": "ephemeral"},
                }
            )
            if blocks.round_events_log:
                user_blocks.append({"type": "text", "text": blocks.round_events_log})
        else:
            user_blocks.append(
                {
                    "type": "text",
                    "text": blocks.semi_static_context,
                    "cache_control": {"type": "ephemeral"},
                }
            )
        user_blocks.append({"type": "text", "text": blocks.dynamic_prompt})
        extra: dict[str, Any] = {}
        if self.thinking_budget is not None:
            extra["thinking"] = {"type": "enabled", "budget_tokens": self.thinking_budget}
        if self.effort is not None:
            extra["output_config"] = {"effort": self.effort}
        return {
            **extra,
            "model": self.model_id,
            "max_tokens": self.max_tokens,
            "system": [
                {
                    "type": "text",
                    "text": blocks.static_system,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "tools": _to_anthropic_tools(blocks.tools),
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
            "messages": [{"role": "user", "content": user_blocks}],
        }

    async def complete(
        self,
        blocks: PromptBlocks,
        *,
        state: AuthoritativeState | None = None,
        decision: PendingDecision | None = None,
        attempt: int = 1,
    ) -> LLMResponse:
        kwargs = self._request_kwargs(blocks)

        @_sdk_retry()
        async def _call() -> Any:
            return await self._client.messages.create(**kwargs)

        t0 = time.perf_counter()
        resp = await _call()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        tool_name: str | None = None
        tool_args: dict[str, Any] = {}
        text_parts: list[str] = []
        for blk in resp.content:
            if getattr(blk, "type", None) == "tool_use" and tool_name is None:
                tool_name = blk.name
                tool_args = blk.input if isinstance(blk.input, dict) else {}
            elif getattr(blk, "type", None) == "text":
                text_parts.append(blk.text)
        # Native tool calling: a text-only reply is NOT turned into a call (prose mentions are not calls).

        u = resp.usage
        stop_reason = getattr(resp, "stop_reason", None)
        cache_write = getattr(u, "cache_creation_input_tokens", 0) or 0
        cache_read = getattr(u, "cache_read_input_tokens", 0) or 0
        if not self._cache_warned and cache_write == 0 and cache_read == 0:
            min_tok = min_cacheable_prefix_tokens(self.model_id, provider="anthropic")
            if min_tok:
                self._cache_warned = True
                _log.warning(
                    "Anthropic prompt cache inactive for %s: cacheable prefix is below the model minimum of %d "
                    "tokens, so every call is billed as uncached input.",
                    self.model_id,
                    min_tok,
                )
        return LLMResponse(
            tool_name=tool_name,
            tool_args=tool_args,
            raw_text="\n".join(text_parts),
            usage=TokenUsage(
                input_tokens=getattr(u, "input_tokens", 0) or 0,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
                output_tokens=getattr(u, "output_tokens", 0) or 0,
            ),
            latency_ms=latency_ms,
            model_id=self.model_id,
            provider=self.provider,
            finish_reason=str(stop_reason) if stop_reason is not None else None,
            truncated=is_truncation_reason(stop_reason),
            refusal=is_refusal_reason(stop_reason),
        )


# ---------------------------------------------------------------------------
# Google Gemini Adapter (google-genai SDK)
# ---------------------------------------------------------------------------


def _sanitize_gemini_schema(node: Any) -> Any:
    """Clean JSON schema for Google GenAI FunctionDeclaration compatibility."""
    if isinstance(node, list):
        return [_sanitize_gemini_schema(x) for x in node]
    if not isinstance(node, dict):
        return node
    # Handle Pydantic Optional fields (`anyOf: [{type: X}, {type: "null"}]`)
    if "anyOf" in node:
        non_null = [x for x in node["anyOf"] if not (isinstance(x, dict) and x.get("type") == "null")]
        if non_null:
            base = _sanitize_gemini_schema(non_null[0])
            if isinstance(base, dict):
                base["nullable"] = True
            return base
    out: dict[str, Any] = {}
    for k, v in node.items():
        if k in ("default", "minimum", "maximum"):
            continue
        out[k] = _sanitize_gemini_schema(v)
    return out


def _default_gemini_thinking_budget(model_id: str) -> int | None:
    """Default thinking budget: None (the model's own default), like every other provider.

    The historical 256-token cap on Gemini 2.5 Pro/Flash crippled their reasoning relative to other seats, so
    it was removed. Set one explicitly with GeminiAdapter(thinking_budget=...), `--thinking-budget` or
    GEMINI_THINKING_BUDGET (Gemini 2.5 ranges: Pro 128-32768, Flash 0-24576, Flash-Lite 0 or 512-24576).
    """
    del model_id
    return None


def _is_retryable_gemini_err(exc: BaseException) -> bool:
    """Retry transport errors (httpx/httpx2/aiohttp timeouts & connection errors), 408/429 and 5xx."""
    if isinstance(exc, _network_exception_types()):
        return True
    try:
        from google.genai import errors
    except ImportError:  # pragma: no cover
        return False
    if isinstance(exc, errors.ServerError):
        return True
    if isinstance(exc, errors.APIError):
        return _status_is_retryable(getattr(exc, "code", None))
    return False


_GEMINI_25_EFFORT_BUDGETS: dict[str, int] = {
    "minimal": 0,
    "low": 512,
    "medium": 2048,
    "high": 8192,
}


class GeminiAdapter:
    provider = "google"

    def __init__(
        self,
        model_id: str = "gemini-2.5-flash",
        api_key: str | None = None,
        vertexai: bool = False,
        project: str | None = None,
        location: str | None = None,
        temperature: float | None = None,
        max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        thinking_budget: int | None = None,
        reasoning_effort: str | None = None,
        explicit_cache: bool | None = None,
        cache_ttl_seconds: int = 600,
    ) -> None:
        from google import genai

        self.model_id = model_id
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        # Explicit arg > GEMINI_THINKING_BUDGET env > per-model default (see _default_gemini_thinking_budget)
        env_budget = os.environ.get("GEMINI_THINKING_BUDGET", "").strip()
        if thinking_budget is not None:
            self.thinking_budget: int | None = thinking_budget
        elif env_budget:
            self.thinking_budget = int(env_budget)
        else:
            self.thinking_budget = _default_gemini_thinking_budget(model_id)
        if explicit_cache is None:
            env_cache = os.environ.get("GEMINI_EXPLICIT_CACHE", "").strip().lower()
            self._explicit_cache_enabled = env_cache not in ("0", "false", "no", "off")
        else:
            self._explicit_cache_enabled = bool(explicit_cache)
        self._cache_ttl_seconds = max(60, int(cache_ttl_seconds))
        self._cache_key: tuple[str, str, str] | None = None
        self._cache_name: str | None = None
        self.generation_settings = GenerationSettings(
            max_output_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            thinking_budget=self.thinking_budget,
        )
        if vertexai:
            self.provider = "vertex"
            resolved_project = project or os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GCLOUD_PROJECT")
            resolved_location = location or os.environ.get("VERTEX_LOCATION") or os.environ.get("GOOGLE_CLOUD_LOCATION") or "us-central1"
            self._client = genai.Client(
                vertexai=True,
                project=resolved_project,
                location=resolved_location,
            )
        else:
            client_kwargs: dict[str, Any] = {
                "api_key": api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            }
            if self._explicit_cache_enabled:
                # Explicit context caching (`caches.create`) requires v1beta on the Google AI endpoint (#15).
                client_kwargs["http_options"] = {"api_version": "v1beta"}
            self._client = genai.Client(**client_kwargs)

    def _build_thinking_config(self, types_mod: Any) -> Any | None:
        if not hasattr(types_mod, "ThinkingConfig"):
            return None
        if self.thinking_budget is not None:
            return types_mod.ThinkingConfig(thinking_budget=self.thinking_budget)
        if self.reasoning_effort is None:
            return None
        low_model = self.model_id.lower().split("/")[-1]
        if "gemini-2.5" in low_model:
            budget = _GEMINI_25_EFFORT_BUDGETS.get(self.reasoning_effort, 512)
            if "pro" in low_model and budget == 0:
                budget = 128  # Gemini 2.5 Pro minimum thinking_budget is 128
            return types_mod.ThinkingConfig(thinking_budget=budget)
        # Gemini 3.x+ supports ThinkingConfig.thinking_level (MINIMAL/LOW/MEDIUM/HIGH)
        level_val: Any = self.reasoning_effort.upper()
        if hasattr(types_mod, "ThinkingLevel"):
            level_val = getattr(types_mod.ThinkingLevel, self.reasoning_effort.upper(), level_val)
        try:
            return types_mod.ThinkingConfig(thinking_level=level_val)
        except Exception:
            _warn_unsupported(self.provider, self.model_id, reasoning_effort=self.reasoning_effort)
            return None

    async def _delete_cache_async(self, name: str) -> None:
        try:
            caches_api = getattr(getattr(self._client, "aio", None), "caches", None)
            if caches_api is not None:
                await caches_api.delete(name=name)
        except Exception:
            pass

    def close(self) -> None:
        """Best-effort delete any active explicit Gemini context cache when the match ends."""
        name = self._cache_name
        self._cache_name = None
        self._cache_key = None
        if name:
            try:
                caches_api = getattr(self._client, "caches", None)
                if caches_api is not None:
                    caches_api.delete(name=name)
            except Exception:
                pass

    async def _ensure_explicit_cache(
        self,
        blocks: PromptBlocks,
        decls: list[Any],
        types_mod: Any,
    ) -> str | None:
        """Create or reuse a per-round explicit Gemini cache for Block 1 (system+tools) + Block 2a (round_static)."""
        if not self._explicit_cache_enabled or not blocks.round_static_context:
            return None
        caches_api = getattr(getattr(self._client, "aio", None), "caches", None)
        if caches_api is None or not hasattr(types_mod, "CreateCachedContentConfig"):
            return None
        tools_hash = hashlib.sha256(",".join(t.name for t in blocks.tools).encode("utf-8")).hexdigest()[:12]
        round_hash = hashlib.sha256(blocks.round_static_context.encode("utf-8")).hexdigest()[:16]
        key = (blocks.static_prefix_hash(), round_hash, tools_hash)
        if self._cache_name is not None and self._cache_key == key:
            return self._cache_name
        if self._cache_name is not None:
            await self._delete_cache_async(self._cache_name)
            self._cache_name = None
            self._cache_key = None
        try:
            cache = await caches_api.create(
                model=self.model_id,
                config=types_mod.CreateCachedContentConfig(
                    system_instruction=blocks.static_system,
                    tools=[types_mod.Tool(function_declarations=decls)],
                    tool_config=types_mod.ToolConfig(
                        function_calling_config=types_mod.FunctionCallingConfig(mode="ANY")
                    ),
                    contents=[blocks.round_static_context],
                    ttl=f"{self._cache_ttl_seconds}s",
                ),
            )
            self._cache_name = cache.name
            self._cache_key = key
            return self._cache_name
        except Exception as exc:
            self._explicit_cache_enabled = False
            _log.warning(
                "Gemini explicit context caching unavailable for %s (%s: %s); falling back to implicit caching.",
                self.model_id,
                type(exc).__name__,
                str(exc)[:160],
            )
            return None

    async def complete(
        self,
        blocks: PromptBlocks,
        *,
        state: AuthoritativeState | None = None,
        decision: PendingDecision | None = None,
        attempt: int = 1,
    ) -> LLMResponse:
        from google.genai import types

        decls = [
            types.FunctionDeclaration(
                name=t.name,
                description=t.description,
                parameters_json_schema=_sanitize_gemini_schema(t.parameters),
            )
            for t in blocks.tools
        ]
        thinking_cfg = self._build_thinking_config(types)

        def _build_request(cache_name: str | None) -> tuple[list[str], Any]:
            cfg_kw: dict[str, Any] = {"max_output_tokens": self.max_tokens}
            if self.temperature is not None:
                cfg_kw["temperature"] = self.temperature
            if thinking_cfg is not None:
                cfg_kw["thinking_config"] = thinking_cfg
            if cache_name is not None:
                cfg_kw["cached_content"] = cache_name
                contents_ = (
                    [blocks.round_events_log, blocks.dynamic_prompt]
                    if blocks.round_events_log
                    else [blocks.dynamic_prompt]
                )
            else:
                cfg_kw["system_instruction"] = blocks.static_system
                cfg_kw["tools"] = [types.Tool(function_declarations=decls)]
                cfg_kw["tool_config"] = types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(mode="ANY")
                )
                if blocks.round_static_context:
                    contents_ = (
                        [blocks.round_static_context, blocks.round_events_log, blocks.dynamic_prompt]
                        if blocks.round_events_log
                        else [blocks.round_static_context, blocks.dynamic_prompt]
                    )
                else:
                    contents_ = [blocks.semi_static_context, blocks.dynamic_prompt]
            return contents_, types.GenerateContentConfig(**cfg_kw)

        cache_name = await self._ensure_explicit_cache(blocks, decls, types)
        contents, config = _build_request(cache_name)

        @_sdk_retry(_is_retryable_gemini_err)
        async def _call(req_contents: list[str], req_config: Any) -> Any:
            return await self._client.aio.models.generate_content(
                model=self.model_id,
                contents=req_contents,
                config=req_config,
            )

        t0 = time.perf_counter()
        try:
            resp = await _call(contents, config)
        except Exception as exc:
            # If an explicit cache expired mid-match (HTTP 404/NOT_FOUND), refresh once or fall back cleanly.
            if cache_name is not None and _exc_status(exc) == 404:
                self._cache_name = None
                self._cache_key = None
                cache_name = await self._ensure_explicit_cache(blocks, decls, types)
                contents, config = _build_request(cache_name)
                resp = await _call(contents, config)
            else:
                raise
        latency_ms = (time.perf_counter() - t0) * 1000.0

        tool_name: str | None = None
        tool_args: dict[str, Any] = {}
        raw_text = ""
        cands = getattr(resp, "candidates", None) or []
        finish_reason = getattr(cands[0], "finish_reason", None) if cands else None
        if getattr(resp, "function_calls", None):
            fc = resp.function_calls[0]
            tool_name = fc.name
            tool_args = dict(fc.args) if fc.args else {}
        else:
            # Native function calling: prose is never synthesised into a call.
            raw_text = str(getattr(resp, "text", "") or "")

        um = getattr(resp, "usage_metadata", None)
        prompt_toks = getattr(um, "prompt_token_count", 0) or 0
        cached_toks = getattr(um, "cached_content_token_count", 0) or 0
        cand_toks = getattr(um, "candidates_token_count", 0) or 0
        thought_toks = getattr(um, "thoughts_token_count", 0) or 0
        out_toks = cand_toks + thought_toks

        return LLMResponse(
            tool_name=tool_name,
            tool_args=tool_args,
            raw_text=raw_text,
            usage=TokenUsage(
                input_tokens=max(0, prompt_toks - cached_toks),
                cache_read_tokens=cached_toks,
                cache_write_tokens=0,
                output_tokens=out_toks,
            ),
            latency_ms=latency_ms,
            model_id=self.model_id,
            provider=self.provider,
            finish_reason=str(getattr(finish_reason, "name", finish_reason)) if finish_reason is not None else None,
            truncated=is_truncation_reason(finish_reason),
            refusal=is_refusal_reason(finish_reason),
        )


class OllamaAdapter:
    """Native Ollama /api/chat adapter honoring num_ctx, GPU keep_alive, KV prefix reuse, and tool calling."""

    provider = "ollama"

    def __init__(
        self,
        model_id: str = "qwen2.5:3b",
        base_url: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 350,
        num_ctx: int = 16384,
        timeout: float = 180.0,
        think: bool | None = None,
        num_gpu: int | None = None,
        num_thread: int | None = None,
    ) -> None:
        """Local models keep small, speed-tuned defaults (set by create_adapter); all are recorded in the header."""
        from urllib.parse import urlparse

        self.model_id = model_id
        raw_url = (base_url or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").strip().rstrip("/")
        if "://" not in raw_url:
            raw_url = f"http://{raw_url}"
        self.base_url = raw_url
        parsed = urlparse(self.base_url)
        self._host = parsed.hostname or "127.0.0.1"
        self._port = parsed.port or (443 if parsed.scheme == "https" else 11434)
        self._scheme = parsed.scheme or "http"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.think = think
        self.num_gpu = num_gpu
        self.num_thread = num_thread
        self.generation_settings = GenerationSettings(max_output_tokens=max_tokens, temperature=temperature)
        self._conn: Any = None
        self._last_prompt_tokens: int = 0

    def close(self) -> None:
        """Close the keep-alive HTTP connection to prevent socket leaks across tournament matches."""
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _post_sync(self, body: bytes) -> dict[str, Any]:
        import http.client

        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                if self._conn is None:
                    cls = http.client.HTTPSConnection if self._scheme == "https" else http.client.HTTPConnection
                    self._conn = cls(self._host, self._port, timeout=self.timeout)
                self._conn.request(
                    "POST",
                    "/api/chat",
                    body=body,
                    headers={"Content-Type": "application/json", "Connection": "keep-alive"},
                )
                resp = self._conn.getresponse()
                raw = resp.read().decode("utf-8")
                if resp.status >= 400 and any(mk in raw.lower() for mk in _MODEL_FAULT_MARKERS):
                    # The model emitted an unparsable tool call: a model fault, not transport. Never retried here.
                    raise ModelOutputError(f"Ollama HTTP {resp.status}: {raw[:300]}")
                if resp.status >= 500:
                    raise ConnectionError(f"Ollama transient HTTP {resp.status}: {raw[:200]}")
                if resp.status >= 400:
                    raise RuntimeError(f"Ollama HTTP {resp.status}: {raw[:300]}")
                return json.loads(raw)
            except TimeoutError as exc:
                # Never multiply 4x adapter timeout retries on top of agent max_infra_retries (4 * 3 * 180s = 36 min!).
                if self._conn is not None:
                    try:
                        self._conn.close()
                    except Exception:
                        pass
                self._conn = None
                raise RuntimeError(f"Ollama /api/chat timed out after {self.timeout:.0f}s: {exc!r}") from exc
            except (http.client.HTTPException, ConnectionError, OSError) as exc:
                last_exc = exc
                if self._conn is not None:
                    try:
                        self._conn.close()
                    except Exception:
                        pass
                self._conn = None
                if attempt < 3:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Failed to connect to Ollama /api/chat after 4 attempts: {last_exc!r}")

    async def complete(
        self,
        blocks: PromptBlocks,
        *,
        state: AuthoritativeState | None = None,
        decision: PendingDecision | None = None,
        attempt: int = 1,
    ) -> LLMResponse:
        import asyncio

        sys_content = blocks.static_system
        dyn_content = blocks.dynamic_prompt
        if self.think is False and "qwen3" in self.model_id.lower():
            sys_content = sys_content + "\n/no_think"
            dyn_content = dyn_content + "\n/no_think"

        opts_dict: dict[str, Any] = {
            "num_ctx": self.num_ctx,
            "num_predict": self.max_tokens,
            "temperature": self.temperature,
        }
        if self.num_gpu is not None:
            opts_dict["num_gpu"] = self.num_gpu
        if self.num_thread is not None:
            opts_dict["num_thread"] = self.num_thread

        payload: dict[str, Any] = {
            "model": self.model_id,
            "stream": False,
            "keep_alive": "15m",
            "options": opts_dict,
            "tools": _to_openai_tools(blocks.tools),
            "messages": [
                {"role": "system", "content": sys_content},
                {"role": "user", "content": blocks.semi_static_context + "\n\n" + dyn_content},
            ],
        }
        if self.think is not None:
            payload["think"] = self.think
        body = json.dumps(payload).encode("utf-8")

        t0 = time.perf_counter()
        data = await asyncio.to_thread(self._post_sync, body)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        msg = data.get("message") or {}
        tool_name: str | None = None
        tool_args: dict[str, Any] = {}
        tcalls = msg.get("tool_calls") or []
        if tcalls:
            fn = tcalls[0].get("function") or {}
            orig_name = fn.get("name")
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                tool_name = orig_name
                tool_args = raw_args
            elif isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args)
                    if isinstance(parsed_args, dict):
                        tool_name = orig_name
                        tool_args = parsed_args
                    else:
                        tool_name = "__MALFORMED_JSON__"
                        tool_args = {"raw_tool": orig_name, "error": "Arguments must be JSON object"}
                except json.JSONDecodeError as exc:
                    tool_name = "__MALFORMED_JSON__"
                    tool_args = {"raw_tool": orig_name, "error": str(exc)}
            else:
                tool_name = orig_name
                tool_args = {}
        elif msg.get("content") and not is_truncation_reason(data.get("done_reason")):
            # Models without tool support: strict whole-reply fallback; never on a truncated reply.
            tool_name, tool_args = _extract_fallback_tool_call(str(msg["content"]))

        # Ollama reports prompt_eval_count (tokens actually evaluated) but NOT how many were reused from the KV
        # cache, so cache reads are reported as 0 rather than estimated (no fabricated cache_hit_rate).
        eval_prompt = int(data.get("prompt_eval_count") or 0)
        out_toks = int(data.get("eval_count") or 0)

        return LLMResponse(
            tool_name=tool_name,
            tool_args=tool_args if isinstance(tool_args, dict) else {},
            raw_text=str(msg.get("content") or ""),
            usage=TokenUsage(
                input_tokens=eval_prompt,
                cache_read_tokens=0,
                cache_write_tokens=0,
                output_tokens=out_toks,
            ),
            latency_ms=latency_ms,
            model_id=self.model_id,
            provider=self.provider,
            finish_reason=data.get("done_reason"),
            truncated=is_truncation_reason(data.get("done_reason")),
        )


# ---------------------------------------------------------------------------
# Deterministic Offline Mock Adapter (measures real byte-level prefix caching)
# ---------------------------------------------------------------------------


class MockLLMAdapter:
    """Offline adapter wrapping a bot policy while accurately measuring byte-level prefix cache hits."""

    provider = "mock"

    def __init__(
        self,
        policy: AgentProtocol,
        model_id: str = "mock-heuristic",
        fault_rate: float = 0.0,
        seed: int = 0,
    ) -> None:
        self._policy = policy
        self.model_id = model_id
        self.fault_rate = fault_rate
        self._rng = random.Random(seed)
        self._last_prefix: str = ""
        self.generation_settings = GenerationSettings()

    async def complete(
        self,
        blocks: PromptBlocks,
        *,
        state: AuthoritativeState | None = None,
        decision: PendingDecision | None = None,
        attempt: int = 1,
    ) -> LLMResponse:
        assert state is not None and decision is not None
        t0 = time.perf_counter()

        # Measure true byte-level prefix overlap against previous call (simulates provider prefix cache)
        tools_str = json.dumps(
            [{"n": t.name, "d": t.description, "p": t.parameters} for t in blocks.tools],
            sort_keys=True,
            separators=(",", ":"),
        )
        full_input = blocks.static_system + "\n" + tools_str + "\n" + blocks.semi_static_context + "\n" + blocks.dynamic_prompt
        cacheable_prefix = blocks.static_system + "\n" + tools_str + "\n" + blocks.semi_static_context

        lcp = _longest_common_prefix_len(self._last_prefix, full_input)
        cache_read = _estimate_tokens(full_input[:lcp]) if lcp >= 256 else 0
        total_in = _estimate_tokens(full_input)
        uncached_in = max(0, total_in - cache_read)
        self._last_prefix = cacheable_prefix

        # Optionally inject deliberate illegal call on attempt 1 to test retry loop & rule_compliance
        if attempt == 1 and self.fault_rate > 0 and self._rng.random() < self.fault_rate:
            return LLMResponse(
                tool_name="pass_turn",
                tool_args={"invalid_extra_field": True},
                raw_text="",
                usage=TokenUsage(
                    input_tokens=uncached_in,
                    cache_read_tokens=cache_read,
                    cache_write_tokens=0,
                    output_tokens=18,
                ),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                model_id=self.model_id,
                provider=self.provider,
            )

        action = self._policy.choose_action(state, decision)
        # Map onto EXACTLY the options shown to the model (their ids depend on the scaffolding mode)
        tool_name, tool_args = _action_to_variant_b_tool(
            state, decision, action, closed=list(blocks.closed_options) if blocks.closed_options is not None else None
        )
        out_tokens = _estimate_tokens(json.dumps(tool_args)) + 12

        return LLMResponse(
            tool_name=tool_name,
            tool_args=tool_args,
            raw_text="",
            usage=TokenUsage(
                input_tokens=uncached_in,
                cache_read_tokens=cache_read,
                cache_write_tokens=0,
                output_tokens=out_tokens,
            ),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            model_id=self.model_id,
            provider=self.provider,
        )


def _action_to_variant_b_tool(
    state: AuthoritativeState,
    decision: PendingDecision,
    action: Any,
    closed: list[Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Map an internal ActionCommand from a bot policy to a Variant B static tool call.

    `closed` = the closed options shown in the prompt (PromptBlocks.closed_options); built in "assisted" mode
    when not given (legacy callers).
    """
    from tibench.engine.models import (
        ActivateSystemAction,
        CombatDecisionAction,
        CommitGroundForcesAction,
        ComponentAction,
        EndNegotiationAction,
        MoveShipsAction,
        PassTurnAction,
        ProduceUnitsAction,
        ProposeTransactionAction,
        RedistributeTokensAction,
        ResolveSecondaryAction,
        RespondTransactionAction,
        SendMessageAction,
        StrategicAction,
        TacticalAction,
        VoteAgendaAction,
    )
    from tibench.harness.options import build_closed_options
    from tibench.rules.types import StrategyCardId

    # 1. Closed-option decisions map to choose_option(option_id="OPT_X")
    # For hybrid tactical decisions, fall through to native custom tool if exact match not in OPT_0..OPT_K!
    hybrid_kinds = {
        "move_ships",
        "commit_ground_forces",
        "produce_units",
        "combat_assign_hits",
        "respond_transaction",
        "negotiation_window",
    }
    if closed is None:
        closed = build_closed_options(state, decision)
    if closed:
        target_dump = action.model_dump(mode="json")
        for opt in closed:
            if opt.action.model_dump(mode="json") == target_dump:
                return "choose_option", {"option_id": opt.option_id}
        if isinstance(action, RespondTransactionAction) and action.counter_offer:
            return "respond_transaction", {
                "decision": "counter_offer",
                "offer": action.offer.model_dump(mode="json") if action.offer else {},
                "request": action.request.model_dump(mode="json") if action.request else {},
                "non_binding_note": action.non_binding_note,
            }
        if (
            isinstance(action, ResolveSecondaryAction)
            and action.accept
            and action.card_id == StrategyCardId.WARFARE
            and action.params.get("builds")
        ):
            w_args: dict[str, Any] = {"builds": list(action.params["builds"])}
            if action.spend_planets:
                w_args["spend_planets"] = list(action.spend_planets)
            if action.spend_trade_goods:
                w_args["spend_trade_goods"] = action.spend_trade_goods
            return "produce_units", w_args
        if decision.kind not in hybrid_kinds:
            return "choose_option", {"option_id": closed[0].option_id}

    # 2. Tactical macro translates into atomic Variant B activate_system
    if isinstance(action, TacticalAction):
        return "activate_system", {"system_id": action.target_system}
    if isinstance(action, ActivateSystemAction):
        return "activate_system", {"system_id": action.target_system}
    if isinstance(action, MoveShipsAction):
        return "move_ships", {"moves": [m.model_dump(mode="json") for m in action.moves]}
    if isinstance(action, CommitGroundForcesAction):
        return "commit_ground_forces", {"landings": [ln.model_dump(mode="json") for ln in action.landings]}
    if isinstance(action, ProduceUnitsAction):
        args: dict[str, Any] = {"builds": [b.model_dump(mode="json") for b in action.builds]}
        if action.spend_planets:
            args["spend_planets"] = list(action.spend_planets)
        if action.spend_trade_goods:
            args["spend_trade_goods"] = action.spend_trade_goods
        return "produce_units", args
    if isinstance(action, StrategicAction):
        s_args: dict[str, Any] = {"card_id": action.card_id.value}
        p = action.params or {}
        c = action.card_id
        if c == StrategyCardId.TECHNOLOGY:
            if p.get("tech_id"):
                s_args["target"] = p["tech_id"]
            else:
                # The tool requires an explicit tech; mirror the engine's legacy default (first eligible tech)
                from tibench.harness.tools import _eligible_techs

                elig = _eligible_techs(state, decision.player_id)
                if elig:
                    s_args["target"] = elig[0]
            if p.get("second_tech_id"):
                s_args["extra"] = p["second_tech_id"]
        elif c == StrategyCardId.POLITICS:
            if p.get("new_speaker"):
                s_args["target"] = p["new_speaker"]
            if p.get("agenda_order"):
                s_args["agenda_order"] = list(p["agenda_order"])
        elif c == StrategyCardId.DIPLOMACY:
            if p.get("system_id"):
                s_args["target"] = p["system_id"]
            if p.get("ready_planets"):
                s_args["planets"] = list(p["ready_planets"])
            if p.get("peace_accords_planet"):
                s_args["extra"] = p["peace_accords_planet"]
        elif c == StrategyCardId.CONSTRUCTION:
            if p.get("planet_id"):
                s_args["target"] = p["planet_id"]
            if p.get("structure"):
                s_args["extra"] = p["structure"]
            if p.get("pds_planet_id"):
                s_args["pds_planet"] = p["pds_planet_id"]
        elif c == StrategyCardId.WARFARE and p.get("remove_token_system"):
            s_args["target"] = p["remove_token_system"]
        elif c == StrategyCardId.IMPERIAL and p.get("objective_id"):
            s_args["target"] = p["objective_id"]
        elif c == StrategyCardId.TRADE and p.get("free_players"):
            s_args["players"] = list(p["free_players"])
        elif c == StrategyCardId.LEADERSHIP and ("add_tactic" in p or "extra_tokens" in p):
            gain = 3 + int(p.get("extra_tokens", 0))
            add_t = int(p.get("add_tactic", gain - 1))
            add_s = int(p.get("add_strategy", 1))
            s_args["tokens"] = {"tactic": add_t, "fleet": max(0, gain - add_t - add_s), "strategy": add_s}
        return "play_strategy_card", s_args
    if isinstance(action, ComponentAction):
        c_args: dict[str, Any] = {"component_id": action.component_id}
        p = action.params or {}
        for k in ("planet_id", "system_id", "tech_id", "agenda_id", "target"):
            if p.get(k):
                c_args["target"] = p[k]
                break
        if p.get("target_faction"):
            c_args["target_faction"] = p["target_faction"]
        if p.get("unit_type"):
            c_args["unit_type"] = p["unit_type"]
        return "play_component", c_args
    if isinstance(action, CombatDecisionAction):
        return "assign_combat_hits", {
            "assign_hits": [h.model_dump(mode="json") for h in action.assign_hits],
            "use_shields_holding": action.use_shields_holding,
            "use_maneuvering_jets": action.use_maneuvering_jets,
        }
    if isinstance(action, RedistributeTokensAction):
        return "redistribute_tokens", {
            "tactic": action.tactic,
            "fleet": action.fleet,
            "strategy": action.strategy,
        }
    if isinstance(action, VoteAgendaAction):
        votes = action.votes
        if votes is None and action.outcome is not None:
            # Sum influence of chosen exhausted_planets for auto-selection
            votes = 0
            for s in state.systems.values():
                for pl_obj in s.planets:
                    if pl_obj.planet_id in action.exhausted_planets:
                        votes += pl_obj.influence
        # Outcome without votes is rejected by the harness: map a 0-vote intent to an abstain (outcome omitted)
        v_args: dict[str, Any] = (
            {"outcome": action.outcome, "votes": votes} if (action.outcome is not None and votes) else {}
        )
        return "vote_agenda", v_args
    if isinstance(action, EndNegotiationAction):
        end_id = next((o.option_id for o in (closed or []) if isinstance(o.action, EndNegotiationAction)), None)
        return "choose_option", {"option_id": end_id or (closed[-1].option_id if closed else "OPT_0")}
    if isinstance(action, PassTurnAction):
        return "pass_turn", {}
    if isinstance(action, SendMessageAction):
        return "send_message", {
            "channel": action.channel,
            "recipients": [r.value for r in action.recipients],
            "content": action.content,
        }
    if isinstance(action, ProposeTransactionAction):
        return "propose_transaction", {
            "target_player": action.target_player.value,
            "offer": action.offer.model_dump(mode="json"),
            "request": action.request.model_dump(mode="json"),
            "non_binding_note": action.non_binding_note,
        }
    return "pass_turn", {}


# ---------------------------------------------------------------------------
# Zero-reasoning floor baseline: always the first listed option / first legal target
# ---------------------------------------------------------------------------

FIRST_OPTION_SPEC = "first-option"


class FirstOptionAdapter:
    """Built-in leaderboard floor (`first-option`): goes through the full LLM harness but never reasons.

    Closed decisions: `choose_option(OPT_0)` of exactly the options shown in the prompt. Open decisions:
    action_turn -> first unexhausted strategy card (technology: first eligible tech id), else the first
    activatable system (id order), else pass_turn; vote_agenda -> abstain; redistribute_tokens -> a fixed
    split. Under "assisted" scaffolding OPT_0 is the harness's best-first pick, so the gap between this floor
    and a model measures what the model adds beyond the scaffolding.
    """

    provider = "baseline"

    def __init__(self, model_id: str = FIRST_OPTION_SPEC) -> None:
        self.model_id = model_id
        self.generation_settings = GenerationSettings()

    async def complete(
        self,
        blocks: PromptBlocks,
        *,
        state: AuthoritativeState | None = None,
        decision: PendingDecision | None = None,
        attempt: int = 1,
    ) -> LLMResponse:
        assert state is not None and decision is not None
        name, args = self._choose(blocks, state, decision)
        return LLMResponse(
            tool_name=name,
            tool_args=args,
            raw_text="",
            usage=TokenUsage(input_tokens=0, output_tokens=0),
            latency_ms=0.0,
            model_id=self.model_id,
            provider=self.provider,
            finish_reason="stop",
        )

    @staticmethod
    def _choose(blocks: PromptBlocks, state: AuthoritativeState, decision: PendingDecision) -> tuple[str, dict[str, Any]]:
        from tibench.engine.legal_domain import compute_legal_domain

        closed = blocks.closed_options
        if closed:
            return "choose_option", {"option_id": closed[0].option_id}
        dom = compute_legal_domain(state, decision)
        k = decision.kind
        if k == "action_turn":
            unex = sorted(dom.get("unexhausted_strategy_cards") or [])
            if unex:
                args: dict[str, Any] = {"card_id": unex[0]}
                if unex[0] == "technology":
                    techs = sorted(t if isinstance(t, str) else t.get("id", "") for t in dom.get("eligible_techs") or [])
                    if techs:
                        args["target"] = techs[0]
                return "play_strategy_card", args
            act = sorted(s_["system_id"] for s_ in dom.get("activatable_systems") or [])
            if act and state.players[decision.player_id].tactic_tokens > 0:
                return "activate_system", {"system_id": act[0]}
            return "pass_turn", {}
        if k == "vote_agenda":
            return "vote_agenda", {}
        if k == "redistribute_tokens":
            tot = int(dom.get("total_tokens", 8))
            mf = int(dom.get("max_fleet", 16))
            fleet = min(3, mf, tot)
            strat = min(2, max(0, tot - fleet))
            return "redistribute_tokens", {"tactic": max(0, tot - fleet - strat), "fleet": fleet, "strategy": strat}
        if k == "move_ships":
            return "move_ships", {"moves": []}
        if k == "produce_units":
            return "produce_units", {"builds": []}
        if k == "commit_ground_forces":
            return "commit_ground_forces", {"landings": []}
        return "pass_turn", {}


def _gen_kwargs(gen: GenerationSettings, *, default_max: int | None = DEFAULT_MAX_OUTPUT_TOKENS) -> dict[str, Any]:
    out: dict[str, Any] = {}
    mx = gen.max_output_tokens if gen.max_output_tokens is not None else default_max
    if mx is not None:
        out["max_tokens"] = mx
    if gen.temperature is not None:
        out["temperature"] = gen.temperature
    if gen.reasoning_effort is not None:
        out["reasoning_effort"] = gen.reasoning_effort
    if gen.thinking_budget is not None:
        out["thinking_budget"] = gen.thinking_budget
    return out


def create_adapter(spec: str, seed: int = 0, generation: GenerationSettings | None = None) -> LLMAdapter:
    """Create an LLMAdapter from a `<provider>:<model>` spec string (or the bare `first-option` baseline).

    `generation` sets max output tokens / temperature / reasoning effort / thinking budget explicitly for this
    seat; unset fields use the equal defaults (DEFAULT_MAX_OUTPUT_TOKENS for API providers, provider defaults
    otherwise). The effective settings are exposed as `adapter.generation_settings` (match header).
    """
    gen = generation or GenerationSettings()
    s_spec = spec.strip()
    if s_spec.lower() in (FIRST_OPTION_SPEC, f"baseline:{FIRST_OPTION_SPEC}", f"mock:{FIRST_OPTION_SPEC}"):
        return FirstOptionAdapter()
    if ":" not in s_spec:
        raise ValueError(f"Adapter spec must be '<provider>:<model>' (or '{FIRST_OPTION_SPEC}'), got '{spec}'.")
    provider, model_id = s_spec.split(":", 1)
    provider = provider.lower().strip()
    model_id = model_id.strip()
    if not model_id:
        raise ValueError(f"Adapter spec '{spec}' has an empty model id.")

    if provider == "openai":
        return OpenAIAdapter(model_id=model_id, **_gen_kwargs(gen))
    if provider == "openrouter":
        return OpenAIAdapter(
            model_id=model_id,
            base_url="https://openrouter.ai/api/v1",
            provider_name="openrouter",
            **_gen_kwargs(gen),
        )
    if provider == "deepseek":
        return OpenAIAdapter(
            model_id=model_id,
            base_url="https://api.deepseek.com",
            provider_name="deepseek",
            **_gen_kwargs(gen),
        )
    if provider == "ollama":
        # Support optional `/think` or `/nothink` suffix for reasoning models like qwen3:8b
        think_mode: bool | None = None
        clean_model = model_id
        if clean_model.endswith("/think"):
            think_mode = True
            clean_model = clean_model[: -len("/think")]
        elif clean_model.endswith("/nothink"):
            think_mode = False
            clean_model = clean_model[: -len("/nothink")]
        elif "qwen3" in clean_model.lower():
            # Default qwen3 to think=False for fast crisp tool calls unless OLLAMA_THINK=1 or /think
            think_mode = os.environ.get("OLLAMA_THINK", "0").lower() in ("1", "true", "yes")

        env_num_gpu = os.environ.get("OLLAMA_NUM_GPU")
        env_num_thread = os.environ.get("OLLAMA_NUM_THREAD")
        num_gpu = int(env_num_gpu) if env_num_gpu is not None and env_num_gpu.strip() != "" else None
        num_thread = int(env_num_thread) if env_num_thread is not None and env_num_thread.strip() != "" else None

        # 16384 ctx covers full 6P late-game prompts (~9.4k BPE tok) with headroom; fits 100% on 8GB VRAM with Flash Attn + q8_0 KV cache
        default_ctx = "16384"
        if think_mode is True:
            max_toks = 1800
        elif "qwen3" in clean_model.lower():
            # Prevent HF Qwen3-4B forced-<think> template from truncating before </think><tool_call>
            max_toks = 700
        else:
            max_toks = 400
        _warn_unsupported("ollama", clean_model, reasoning_effort=gen.reasoning_effort, thinking_budget=gen.thinking_budget)
        return OllamaAdapter(
            model_id=clean_model,
            num_ctx=int(os.environ.get("OLLAMA_NUM_CTX", default_ctx)),
            max_tokens=gen.max_output_tokens if gen.max_output_tokens is not None else max_toks,
            temperature=gen.temperature if gen.temperature is not None else 0.2,
            think=think_mode,
            num_gpu=num_gpu,
            num_thread=num_thread,
        )
    if provider == "anthropic":
        return AnthropicAdapter(model_id=model_id, **_gen_kwargs(gen))
    if provider in ("google", "gemini"):
        return GeminiAdapter(model_id=model_id, **_gen_kwargs(gen))
    if provider == "vertex":
        return GeminiAdapter(model_id=model_id, vertexai=True, **_gen_kwargs(gen))
    if provider == "mock":
        from tibench.bots import HeuristicBot, RandomBot

        if model_id == "random":
            return MockLLMAdapter(RandomBot(seed=seed), model_id="mock-random", seed=seed)
        if model_id == "faulty":
            return MockLLMAdapter(HeuristicBot(seed=seed), model_id="mock-faulty", fault_rate=0.25, seed=seed)
        if model_id == "heuristic":
            return MockLLMAdapter(HeuristicBot(seed=seed), model_id="mock-heuristic", seed=seed)
        raise ValueError(
            f"Unknown mock model '{model_id}'. Expected mock:heuristic, mock:random, mock:faulty or {FIRST_OPTION_SPEC}."
        )

    raise ValueError(
        f"Unsupported provider '{provider}'. Expected openai, openrouter, ollama, anthropic, google, vertex, mock, "
        f"or the '{FIRST_OPTION_SPEC}' baseline."
    )
