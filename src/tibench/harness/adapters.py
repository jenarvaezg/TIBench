"""Multi-provider LLM adapters (OpenAI, Anthropic, Google Gemini, and deterministic Mock)."""

from __future__ import annotations

import json
import logging
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Protocol

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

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


def classify_adapter_exception(exc: BaseException) -> str:
    """Return `"model_error"` for exceptions caused by malformed model output, else `"infra"`."""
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


def _sdk_retry() -> Any:
    return retry(
        retry=retry_if_exception(_is_retryable_sdk_error),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        stop=stop_after_attempt(RETRY_ATTEMPTS),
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
    """Fallback parser if a local model emits JSON, `tool_name({...})`, or kwargs inside text content.

    Safety rules (a mention is not a call):
    * If the reply has fenced code blocks, only calls inside the LAST code block that contains a call count.
    * If the considered region contains several DISTINCT calls (e.g. `choose_option({...}) ... I did not call
      pass_turn()`), the reply is ambiguous and `("__AMBIGUOUS__", {"tools": [...]})` is returned so the harness
      rejects it with a clear error instead of guessing.
    """
    import ast
    import re

    from tibench.harness.tools import TOOL_MODEL_REGISTRY

    valid_tools = set(TOOL_MODEL_REGISTRY.keys())
    text = raw_text.strip()
    if not text:
        return None, {}

    # (start, end, name, args) — args None marks a malformed JSON arguments string
    cands: list[tuple[int, int, str, dict[str, Any] | None]] = []

    # Pattern 1: `tool_name({...})`
    for fn_match in re.finditer(r"\b([a-z][a-z0-9_]+)\s*\(\s*\{", text):
        cand_name = fn_match.group(1)
        if cand_name not in valid_tools:
            continue
        brace_pos = text.find("{", fn_match.start())
        cand_json = _extract_balanced_json_object(text, brace_pos)
        if cand_json:
            try:
                args_obj = json.loads(cand_json)
            except json.JSONDecodeError:
                continue
            if isinstance(args_obj, dict):
                cands.append((fn_match.start(), brace_pos + len(cand_json), cand_name, args_obj))

    # Pattern 1b: Python kwargs `tool_name(k="v")` or empty `tool_name()`
    for kw_match in re.finditer(r"\b([a-z][a-z0-9_]+)\s*\(([^()\n]{0,260})\)", text):
        cand_name = kw_match.group(1)
        if cand_name not in valid_tools:
            continue
        inner = kw_match.group(2).strip()
        if not inner:
            cands.append((kw_match.start(), kw_match.end(), cand_name, {}))
            continue
        if "=" in inner and not inner.startswith("{"):
            try:
                node = ast.parse(f"f({inner})", mode="eval").body
                if isinstance(node, ast.Call):
                    parsed_kw = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords if kw.arg is not None}
                    cands.append((kw_match.start(), kw_match.end(), cand_name, parsed_kw))
            except Exception:
                pass

    # Pattern 2: JSON object `{"name": "...", "arguments": {...}}` or nested `{"function": {...}}`
    idx = text.find("{")
    while idx != -1:
        balanced = _extract_balanced_json_object(text, idx)
        if not balanced:
            break
        nxt = idx + len(balanced)
        try:
            obj = json.loads(balanced)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            if isinstance(obj.get("function"), dict):
                obj = obj["function"]
            name = obj.get("name") or obj.get("tool") or obj.get("tool_name")
            if name and str(name) in valid_tools:
                args = obj.get("arguments") or obj.get("args") or obj.get("parameters") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = None
                cands.append((idx, nxt, str(name), args if (args is None or isinstance(args, dict)) else {}))
                idx = text.find("{", nxt)
                continue
        idx = text.find("{", idx + 1)

    if not cands:
        return None, {}

    # Restrict to the last fenced code block that contains a call (prose mentions outside are ignored)
    if "```" in text:
        fences = [m.start() for m in re.finditer(r"```", text)]
        blocks = [(fences[i], fences[i + 1]) for i in range(0, len(fences) - 1, 2)]
        in_blocks = [b for b in blocks if any(b[0] <= c[0] and c[1] <= b[1] for c in cands)]
        if in_blocks:
            lo, hi = in_blocks[-1]
            cands = [c for c in cands if lo <= c[0] and c[1] <= hi]

    # Drop candidates nested inside another candidate (e.g. inner JSON of a `name({...})` call)
    outer = [c for c in cands if not any(o is not c and o[0] <= c[0] and c[1] <= o[1] and (o[0], o[1]) != (c[0], c[1]) for o in cands)]
    distinct: dict[str, tuple[str, dict[str, Any] | None]] = {}
    for _, _, name, args in sorted(outer, key=lambda c: c[0]):
        distinct.setdefault(json.dumps([name, args], sort_keys=True, default=str), (name, args))
    if len(distinct) > 1:
        return "__AMBIGUOUS__", {"tools": [n for n, _ in distinct.values()]}
    name, args = next(iter(distinct.values()))
    if args is None:
        return "__MALFORMED_JSON__", {"raw_tool": name, "error": "Malformed JSON arguments string"}
    return name, args


class OpenAIAdapter:
    provider = "openai"

    def __init__(
        self,
        model_id: str = "gpt-4.1-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 800,
        provider_name: str = "openai",
        num_ctx: int | None = None,
        strict_tool_choice: bool = True,
    ) -> None:
        from openai import AsyncOpenAI

        self.provider = provider_name
        self.model_id = model_id
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._num_ctx = num_ctx
        self._strict_tool_choice = strict_tool_choice
        resolved_key = api_key
        if resolved_key is None:
            if provider_name == "openai":
                resolved_key = os.environ.get("OPENAI_API_KEY")
            elif provider_name == "openrouter":
                resolved_key = os.environ.get("OPENROUTER_API_KEY")
            elif provider_name == "ollama":
                resolved_key = "ollama"
        if not resolved_key:
            env_hint = {"openai": "OPENAI_API_KEY", "openrouter": "OPENROUTER_API_KEY"}.get(provider_name)
            raise ValueError(
                f"No API key for provider '{provider_name}'. "
                + (f"Set {env_hint}." if env_hint else "Pass api_key= explicitly.")
            )
        low_id = model_id.lower()
        self._openrouter_anthropic = provider_name == "openrouter" and (
            low_id.startswith("anthropic/") or "claude" in low_id
        )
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
            low_model = self.model_id.lower().split("/")[-1]
            is_reasoning_model = low_model.startswith(("o1", "o3", "o4", "gpt-5"))
            msgs: list[dict[str, Any]]
            if self._openrouter_anthropic:
                # OpenRouter forwards Anthropic `cache_control` breakpoints only when given as content parts
                eph = {"type": "ephemeral"}
                msgs = [
                    {"role": "system", "content": [{"type": "text", "text": blocks.static_system, "cache_control": eph}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": blocks.semi_static_context, "cache_control": eph},
                            {"type": "text", "text": blocks.dynamic_prompt},
                        ],
                    },
                ]
            elif self.provider in ("openai", "openrouter"):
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
            kwargs: dict[str, Any] = {
                "model": self.model_id,
                "messages": msgs,
                "tools": _to_openai_tools(blocks.tools),
                "tool_choice": "required" if self._strict_tool_choice else "auto",
            }
            if is_reasoning_model:
                # Hidden reasoning tokens count against this limit; too low a cap truncates before the tool call
                kwargs["max_completion_tokens"] = max(self.max_tokens, REASONING_MIN_OUTPUT_TOKENS)
            else:
                kwargs["temperature"] = self.temperature
                kwargs["max_tokens"] = self.max_tokens
            if self._strict_tool_choice:
                kwargs["parallel_tool_calls"] = False
            if self._num_ctx is not None:
                kwargs["extra_body"] = {"options": {"num_ctx": self._num_ctx}}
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
        elif msg.content:
            tool_name, tool_args = _extract_fallback_tool_call(msg.content)

        u = resp.usage
        prompt_toks = getattr(u, "prompt_tokens", 0) or 0
        details = getattr(u, "prompt_tokens_details", None)
        cached_toks = getattr(details, "cached_tokens", 0) or 0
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


class AnthropicAdapter:
    """Claude via the Messages API.

    Request shape notes (anthropic>=2.x SDK / current models):
    - No sampling params: the 2.x SDK's `messages.create` has no `temperature`/`top_p`/`top_k`, and the
      current API version rejects them on every model.
    - `tool_choice={"type": "auto", "disable_parallel_tool_use": True}`: forced `any`/`tool` returns 400 on
      the newest models (e.g. Opus 5.5 / Sonnet 5.5 / Fable 5.1+). The prompt requires exactly one tool call
      and a text reply is still parsed with the same fallback extractor used for other providers.
    - `max_tokens` defaults to 4096 because thinking is always on for some current models and counts
      against `max_tokens`; only generated tokens are billed.
    """

    provider = "anthropic"

    def __init__(
        self,
        model_id: str = "claude-haiku-4-5",
        api_key: str | None = None,
        max_tokens: int = 4096,
    ) -> None:
        from anthropic import AsyncAnthropic

        self.model_id = model_id
        self.max_tokens = max_tokens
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
        return {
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
        if tool_name is None and text_parts:
            tool_name, tool_args = _extract_fallback_tool_call("\n".join(text_parts))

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
    """Per-model thinking budget that is valid for the model's allowed range.

    Gemini 2.5 ranges: Pro 128-32768 (cannot disable), Flash 0-24576 (0 disables),
    Flash-Lite 512-24576 or 0 (off by default). 256 keeps the historical cap for Pro/Flash; Flash-Lite
    would reject 256, so it is disabled (0) - its own default. Other models: leave the provider default.
    Override with GeminiAdapter(thinking_budget=...) or GEMINI_THINKING_BUDGET.
    """
    low = model_id.lower()
    if "gemini-2.5-flash-lite" in low:
        return 0
    if "gemini-2.5-flash" in low or "gemini-2.5-pro" in low:
        return 256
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


class GeminiAdapter:
    provider = "google"

    def __init__(
        self,
        model_id: str = "gemini-2.5-flash",
        api_key: str | None = None,
        vertexai: bool = False,
        project: str | None = None,
        location: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 800,
        thinking_budget: int | None = None,
    ) -> None:
        from google import genai

        self.model_id = model_id
        self.temperature = temperature
        self.max_tokens = max_tokens
        # Explicit arg > GEMINI_THINKING_BUDGET env > per-model default (see _default_gemini_thinking_budget)
        env_budget = os.environ.get("GEMINI_THINKING_BUDGET", "").strip()
        if thinking_budget is not None:
            self.thinking_budget: int | None = thinking_budget
        elif env_budget:
            self.thinking_budget = int(env_budget)
        else:
            self.thinking_budget = _default_gemini_thinking_budget(model_id)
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
            self._client = genai.Client(
                api_key=api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            )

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
        config_kwargs: dict[str, Any] = {
            "system_instruction": blocks.static_system,
            "temperature": self.temperature,
            "max_output_tokens": (
                self.max_tokens
                if any(v in self.model_id for v in ("1.5", "2.0"))
                else max(self.max_tokens, GEMINI_THINKING_MIN_OUTPUT_TOKENS)  # 2.5+/3.x think by default
            ),
            "tools": [types.Tool(function_declarations=decls)],
            "tool_config": types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY")
            ),
        }
        # Cap the thinking budget so thoughts never starve function_call output (None = model default)
        if self.thinking_budget is not None and hasattr(types, "ThinkingConfig"):
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=self.thinking_budget)
        config = types.GenerateContentConfig(**config_kwargs)

        @retry(
            retry=retry_if_exception(_is_retryable_gemini_err),
            wait=wait_exponential(multiplier=1, min=1, max=20),
            stop=stop_after_attempt(RETRY_ATTEMPTS),
            reraise=True,
        )
        async def _call() -> Any:
            return await self._client.aio.models.generate_content(
                model=self.model_id,
                contents=[blocks.semi_static_context, blocks.dynamic_prompt],
                config=config,
            )

        t0 = time.perf_counter()
        resp = await _call()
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
            raw_text = str(getattr(resp, "text", "") or "")
            if raw_text:
                tool_name, tool_args = _extract_fallback_tool_call(raw_text)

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
        num_ctx: int = 8192,
        timeout: float = 180.0,
        think: bool | None = None,
        num_gpu: int | None = None,
        num_thread: int | None = None,
    ) -> None:
        from urllib.parse import urlparse

        self.model_id = model_id
        self.base_url = (base_url or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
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
        self._conn: Any = None
        self._last_prompt_tokens: int = 0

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
                if resp.status >= 500:
                    raise ConnectionError(f"Ollama transient HTTP {resp.status}: {raw[:200]}")
                if resp.status >= 400:
                    raise RuntimeError(f"Ollama HTTP {resp.status}: {raw[:300]}")
                return json.loads(raw)
            except (http.client.HTTPException, ConnectionError, TimeoutError, OSError) as exc:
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
        elif msg.get("content"):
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
        tool_name, tool_args = _action_to_variant_b_tool(state, decision, action)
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
) -> tuple[str, dict[str, Any]]:
    """Map an internal ActionCommand from a bot policy to a Variant B static tool call."""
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
        for k in ("planet_id", "system_id", "tech_id", "target"):
            if p.get(k):
                c_args["target"] = p[k]
                break
        if p.get("target_faction"):
            c_args["target_faction"] = p["target_faction"]
        return "play_component", c_args
    if isinstance(action, CombatDecisionAction):
        return "assign_combat_hits", {
            "assign_hits": [h.model_dump(mode="json") for h in action.assign_hits],
            "use_shields_holding": action.use_shields_holding,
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
        # Outcome without votes is rejected by the harness: map a 0-vote intent to an explicit abstain
        v_args: dict[str, Any] = (
            {"outcome": action.outcome, "votes": votes} if (action.outcome is not None and votes) else {"outcome": None}
        )
        if action.play_imperial_rider:
            v_args["play_imperial_rider"] = action.play_imperial_rider
        return "vote_agenda", v_args
    if isinstance(action, EndNegotiationAction):
        return "choose_option", {"option_id": closed[-1].option_id if closed else "OPT_0"}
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


def create_adapter(spec: str, seed: int = 0) -> LLMAdapter:
    """Create an LLMAdapter from a `<provider>:<model>` spec string."""
    if ":" not in spec:
        raise ValueError(f"Adapter spec must be '<provider>:<model>', got '{spec}'.")
    provider, model_id = spec.split(":", 1)
    provider = provider.lower().strip()

    if provider == "openai":
        return OpenAIAdapter(model_id=model_id)
    if provider == "openrouter":
        return OpenAIAdapter(
            model_id=model_id,
            base_url="https://openrouter.ai/api/v1",
            provider_name="openrouter",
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

        # 8192 ctx fits 100% on 8GB VRAM for all GQA 3B-8B Q4_K_M models and prevents 6144 context-shift cliffs
        default_ctx = "8192"
        if think_mode is True:
            max_toks = 1600
        elif "qwen3" in clean_model.lower():
            # Prevent HF Qwen3-4B forced-<think> template from truncating before </think><tool_call>
            max_toks = 700
        else:
            max_toks = 400
        return OllamaAdapter(
            model_id=clean_model,
            num_ctx=int(os.environ.get("OLLAMA_NUM_CTX", default_ctx)),
            max_tokens=max_toks,
            think=think_mode,
            num_gpu=num_gpu,
            num_thread=num_thread,
        )
    if provider == "anthropic":
        return AnthropicAdapter(model_id=model_id)
    if provider in ("google", "gemini"):
        return GeminiAdapter(model_id=model_id)
    if provider == "vertex":
        return GeminiAdapter(model_id=model_id, vertexai=True)
    if provider == "mock":
        from tibench.bots import HeuristicBot, RandomBot

        if model_id == "random":
            return MockLLMAdapter(RandomBot(seed=seed), model_id="mock-random", seed=seed)
        if model_id == "faulty":
            return MockLLMAdapter(HeuristicBot(seed=seed), model_id="mock-faulty", fault_rate=0.25, seed=seed)
        return MockLLMAdapter(HeuristicBot(seed=seed), model_id="mock-heuristic", seed=seed)

    raise ValueError(
        f"Unsupported provider '{provider}'. Expected openai, openrouter, ollama, anthropic, google, vertex, or mock."
    )
