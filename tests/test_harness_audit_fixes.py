"""Regression tests for the harness audit fixes (adapters, retries, API-error metrics, pricing, legal options)."""

from __future__ import annotations

import importlib.util
import inspect
import json
import logging
from typing import Any

import pytest

from tibench.bots import HeuristicBot
from tibench.engine import GameEngine, compute_activatable_systems
from tibench.harness import (
    LLMAgent,
    LLMResponse,
    PlayerHarnessMetrics,
    ThreeBlockPromptBuilder,
    TokenUsage,
)
from tibench.harness import adapters as adapters_mod
from tibench.harness import pricing as pricing_mod
from tibench.harness.metrics import FALLBACK_RATE_WARN_THRESHOLD, HarnessMatchReport
from tibench.harness.options import build_closed_options
from tibench.harness.runner import run_harness_match
from tibench.rules import FactionId


def _missing(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is None
    except ModuleNotFoundError:  # parent package (e.g. `google`) absent
        return True


# Provider SDKs live in the optional `llm` extra (`uv sync --extra llm`).
needs_anthropic = pytest.mark.skipif(_missing("anthropic"), reason="requires the `llm` extra (anthropic)")
needs_openai = pytest.mark.skipif(_missing("openai"), reason="requires the `llm` extra (openai)")
needs_genai = pytest.mark.skipif(_missing("google.genai"), reason="requires the `llm` extra (google-genai)")

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _first_blocks(num_players: int = 4) -> tuple[GameEngine, Any, Any]:
    eng = GameEngine.create("audit", seed=1, num_players=num_players, max_rounds=2)
    dec = eng.get_pending_decision()
    assert dec is not None
    blocks = ThreeBlockPromptBuilder(dec.player_id, eng.state).build_blocks(eng.state, dec)
    return eng, dec, blocks


def _advance_to(eng: GameEngine, pred: Any, max_steps: int = 4000) -> Any:
    bots = {f: HeuristicBot(seed=i) for i, f in enumerate(eng.state.players)}
    for _ in range(max_steps):
        dec = eng.get_pending_decision()
        assert dec is not None
        if pred(eng, dec):
            return dec
        res = eng.step(dec.player_id, bots[dec.player_id].choose_action(eng.state, dec))
        assert res.ok
    raise AssertionError("decision not reached")


def _anthropic_mock_client(handler: Any) -> Any:
    import anthropic
    import httpx2

    return anthropic.AsyncAnthropic(
        api_key="test",
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
    )


def _anthropic_ok_body(content: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": content,
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 90, "cache_creation_input_tokens": 0},
    }


@pytest.fixture
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    from tenacity import wait_none

    # The wait strategies are module-level objects looked up at call time by `_retry_wait`.
    monkeypatch.setattr(adapters_mod, "_base_wait", wait_none())
    monkeypatch.setattr(adapters_mod, "_rate_limit_wait", wait_none())


# ---------------------------------------------------------------------------
# Bug 1: Anthropic request must be valid for the installed anthropic 2.x SDK / current models
# ---------------------------------------------------------------------------


@needs_anthropic
@pytest.mark.asyncio
async def test_anthropic_request_is_accepted_by_sdk_and_uses_auto_tool_choice() -> None:
    from anthropic.resources.messages import AsyncMessages

    _, _, blocks = _first_blocks()
    adapter = adapters_mod.AnthropicAdapter(model_id="claude-opus-5-5", api_key="test")
    assert adapter._client.max_retries == 0

    kwargs = adapter._request_kwargs(blocks)
    sdk_params = set(inspect.signature(AsyncMessages.create).parameters)
    assert set(kwargs) <= sdk_params, set(kwargs) - sdk_params
    assert "temperature" not in kwargs
    assert kwargs["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}

    seen: dict[str, Any] = {}

    def handler(req: Any) -> Any:
        import httpx2

        seen["body"] = json.loads(req.content)
        return httpx2.Response(
            200,
            json=_anthropic_ok_body(
                [{"type": "tool_use", "id": "tu_1", "name": "choose_option", "input": {"option_id": "OPT_0"}}]
            ),
        )

    adapter._client = _anthropic_mock_client(handler)
    resp = await adapter.complete(blocks)
    assert resp.tool_name == "choose_option" and resp.tool_args == {"option_id": "OPT_0"}
    assert resp.usage.cache_read_tokens == 90
    body = seen["body"]
    assert "temperature" not in body
    assert body["tool_choice"]["type"] == "auto"


@needs_anthropic
@pytest.mark.asyncio
async def test_anthropic_text_reply_is_never_executed_as_a_tool_call() -> None:
    # Anthropic has native tool calling: text that merely looks like a call is NO_TOOL_CALL, not a move.
    import httpx2

    _, _, blocks = _first_blocks()
    adapter = adapters_mod.AnthropicAdapter(api_key="test")
    adapter._client = _anthropic_mock_client(
        lambda req: httpx2.Response(
            200, json=_anthropic_ok_body([{"type": "text", "text": 'choose_option({"option_id": "OPT_3"})'}])
        )
    )
    resp = await adapter.complete(blocks)
    assert resp.tool_name is None and resp.tool_args == {}
    assert resp.raw_text == 'choose_option({"option_id": "OPT_3"})'


def test_default_anthropic_model_is_priced() -> None:
    default_model = inspect.signature(adapters_mod.AnthropicAdapter.__init__).parameters["model_id"].default
    assert pricing_mod.lookup_pricing(default_model, provider="anthropic") is not None


# ---------------------------------------------------------------------------
# Bug 6: one retry layer, only transient errors retried
# ---------------------------------------------------------------------------


@needs_anthropic
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "expected_requests"),
    [
        (400, 1),
        (401, 1),
        (404, 1),
        (429, adapters_mod.RATE_LIMIT_RETRY_ATTEMPTS),  # rate limits get the longer schedule
        (500, adapters_mod.RETRY_ATTEMPTS),
        (529, adapters_mod.RETRY_ATTEMPTS),
    ],
)
async def test_anthropic_retries_only_transient_status(no_backoff: None, status: int, expected_requests: int) -> None:
    import anthropic
    import httpx2

    _, _, blocks = _first_blocks()
    adapter = adapters_mod.AnthropicAdapter(api_key="test")
    calls = {"n": 0}

    def handler(req: Any) -> Any:
        calls["n"] += 1
        return httpx2.Response(status, json={"type": "error", "error": {"type": "x", "message": "boom"}})

    adapter._client = _anthropic_mock_client(handler)
    with pytest.raises(anthropic.APIStatusError):
        await adapter.complete(blocks)
    assert calls["n"] == expected_requests


@needs_openai
def test_openai_client_has_sdk_retries_disabled_and_predicate() -> None:
    import httpx2 as httpx
    import openai

    a = adapters_mod.OpenAIAdapter(model_id="gpt-4.1-mini", api_key="sk-test")
    assert a._client.max_retries == 0

    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")

    def status_err(cls: Any, code: int) -> Exception:
        return cls("x", response=httpx.Response(code, request=req), body=None)

    assert adapters_mod._is_retryable_sdk_error(status_err(openai.RateLimitError, 429))
    assert adapters_mod._is_retryable_sdk_error(status_err(openai.InternalServerError, 503))
    assert adapters_mod._is_retryable_sdk_error(openai.APIConnectionError(request=req))
    assert adapters_mod._is_retryable_sdk_error(openai.APITimeoutError(request=req))
    assert not adapters_mod._is_retryable_sdk_error(status_err(openai.BadRequestError, 400))
    assert not adapters_mod._is_retryable_sdk_error(status_err(openai.AuthenticationError, 401))
    assert not adapters_mod._is_retryable_sdk_error(status_err(openai.PermissionDeniedError, 403))
    assert not adapters_mod._is_retryable_sdk_error(status_err(openai.NotFoundError, 404))
    assert not adapters_mod._is_retryable_sdk_error(ValueError("bug"))


# ---------------------------------------------------------------------------
# Bug 2: API errors retried, counted separately, compliance undefined without responses
# ---------------------------------------------------------------------------


class _BrokenAdapter:
    provider = "anthropic"
    model_id = "claude-haiku-4-5"

    def __init__(self, fail_times: int = 10**9, inner: Any = None) -> None:
        self.calls = 0
        self.fail_times = fail_times
        self.inner = inner

    async def complete(self, blocks: Any, **kw: Any) -> LLMResponse:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("503 overloaded")
        assert self.inner is not None
        return await self.inner.complete(blocks, **kw)


@pytest.mark.asyncio
async def test_api_errors_are_retried_and_not_counted_as_illegal() -> None:
    eng = GameEngine.create("apierr", seed=17, num_players=4)
    dec = eng.get_pending_decision()
    assert dec is not None
    broken = _BrokenAdapter()
    # Legacy mode (second audit: the default now raises HarnessInfraError instead of making a fallback move)
    agent = LLMAgent(dec.player_id, broken, eng.state, max_retries=3, raise_on_infra_error=False)
    res, _ = await agent.act(eng, dec)
    assert res.ok
    m = agent.metrics
    assert broken.calls == 3  # retried up to max_retries instead of breaking after the first error
    assert m.api_errors == 3
    assert m.illegal_attempts == 0
    assert m.total_llm_calls == 0
    assert m.fallbacks_used == 1
    assert m.rule_compliance is None  # NOT a perfect 1.0
    assert m.api_error_rate == 1.0
    d = m.to_dict()
    assert d["rule_compliance"] is None and d["api_errors"] == 3 and d["valid"] is False
    json.dumps(d)


@pytest.mark.asyncio
async def test_transient_api_error_then_success_avoids_fallback() -> None:
    eng = GameEngine.create("apierr2", seed=17, num_players=4)
    dec = eng.get_pending_decision()
    assert dec is not None
    inner = adapters_mod.create_adapter("mock:heuristic", seed=1)
    broken = _BrokenAdapter(fail_times=1, inner=inner)
    agent = LLMAgent(dec.player_id, broken, eng.state, max_retries=3)
    res, _ = await agent.act(eng, dec)
    assert res.ok
    assert agent.metrics.fallbacks_used == 0
    assert agent.metrics.api_errors == 1
    assert agent.metrics.total_llm_calls == 1
    assert agent.metrics.rule_compliance == 1.0
    assert agent.metrics.api_error_rate == 0.5


@pytest.mark.asyncio
async def test_dead_adapter_match_is_flagged_invalid() -> None:
    eng = GameEngine.create("dead", seed=42, num_players=4, max_rounds=2)
    factions = list(eng.state.players)
    parts: dict[FactionId, Any] = {}
    for i, f in enumerate(factions):
        ad = _BrokenAdapter() if i == 0 else adapters_mod.create_adapter("mock:heuristic", seed=i)
        # Legacy fallback-on-infra mode: by default a dead adapter now aborts the match with HarnessInfraError
        parts[f] = LLMAgent(f, ad, eng.state, raise_on_infra_error=False)
    rep = await run_harness_match(eng, parts)
    dead = rep.per_player[factions[0]]
    assert dead.rule_compliance is None
    assert dead.fallback_rate == 1.0
    assert rep.valid is False
    assert any(factions[0].value in w for w in rep.warnings)
    d = rep.to_dict()
    assert d["valid"] is False and d["total_api_errors"] == dead.api_errors > 0
    assert d["players"][factions[0].value]["rule_compliance"] is None
    # mean only over seats that actually responded
    assert d["mean_rule_compliance"] is not None
    json.dumps(d)


def test_metrics_none_handling_and_threshold() -> None:
    m = PlayerHarnessMetrics(faction=FactionId.HACAN, provider="x", model_id="y")
    assert m.rule_compliance is None and m.api_error_rate is None and m.valid
    m.total_decisions = 10
    m.fallbacks_used = int(10 * FALLBACK_RATE_WARN_THRESHOLD)
    assert m.valid  # at the threshold is still valid
    m.fallbacks_used += 1
    assert not m.valid
    rep = HarnessMatchReport(
        match_id="m",
        seed=0,
        num_players=1,
        rounds_played=1,
        total_decisions=0,
        total_events=0,
        winner=FactionId.HACAN,
        final_rankings=[FactionId.HACAN],
        per_player={FactionId.HACAN: PlayerHarnessMetrics(faction=FactionId.HACAN, provider="x", model_id="y")},
    )
    assert rep.mean_rule_compliance is None
    assert rep.to_dict()["mean_rule_compliance"] is None


# ---------------------------------------------------------------------------
# Bug 3: engine exceptions inside the agent loop become retryable validation errors
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_engine_exception_is_treated_as_validation_error(monkeypatch: pytest.MonkeyPatch) -> None:
    eng = GameEngine.create("engexc", seed=17, num_players=4)
    dec = eng.get_pending_decision()
    assert dec is not None
    real_step = eng.step
    state_before = eng.state.model_dump(mode="json")
    calls = {"n": 0}

    def flaky_step(player: Any, action: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            eng.state.round = 99  # partial mutation must be rolled back
            raise KeyError("boom")
        return real_step(player, action)

    monkeypatch.setattr(eng, "step", flaky_step)
    agent = LLMAgent(dec.player_id, adapters_mod.create_adapter("mock:heuristic", seed=3), eng.state, max_retries=3)
    snapshot_round = state_before["round"]
    res, _ = await agent.act(eng, dec)
    assert res.ok
    assert eng.state.round == snapshot_round
    assert agent.metrics.error_histogram.get("ENGINE_EXCEPTION") == 1
    assert agent.metrics.illegal_attempts == 1
    assert agent.metrics.fallbacks_used == 0


# ---------------------------------------------------------------------------
# Bug 4: OpenRouter must not receive the OpenAI key and must be labelled openrouter
# ---------------------------------------------------------------------------


@needs_openai
def test_openrouter_does_not_leak_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-SECRET")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        adapters_mod.create_adapter("openrouter:anthropic/claude-sonnet-4-6")

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-123")
    a = adapters_mod.create_adapter("openrouter:anthropic/claude-sonnet-4-6")
    assert a.provider == "openrouter"
    assert a._client.api_key == "sk-or-123"
    assert "openrouter.ai" in str(a._client.base_url)


@needs_openai
def test_openai_key_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        adapters_mod.create_adapter("openai:gpt-4.1-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    a = adapters_mod.create_adapter("openai:gpt-4.1-mini")
    assert a.provider == "openai" and a._client.api_key == "sk-openai"
    # Custom OpenAI-compatible providers never silently borrow OPENAI_API_KEY
    with pytest.raises(ValueError):
        adapters_mod.OpenAIAdapter(model_id="m", base_url="http://localhost:8000/v1", provider_name="vllm")


# ---------------------------------------------------------------------------
# Bug 5: Gemini retries transport errors and 429/5xx, not 4xx
# ---------------------------------------------------------------------------


@needs_genai
def test_gemini_retry_predicate() -> None:
    from google.genai import errors

    pred = adapters_mod._is_retryable_gemini_err
    for mod_name in ("httpx", "httpx2"):
        try:
            mod = __import__(mod_name)
        except ImportError:
            continue
        req = mod.Request("POST", "https://generativelanguage.googleapis.com")
        assert pred(mod.ConnectError("refused", request=req))
        assert pred(mod.ReadTimeout("slow", request=req))
        assert pred(mod.RemoteProtocolError("reset", request=req))

    def api_err(cls: Any, code: int) -> Exception:
        return cls(code, {"error": {"code": code, "message": "m", "status": "S"}})

    assert pred(api_err(errors.ServerError, 503))
    assert pred(api_err(errors.ClientError, 429))
    assert not pred(api_err(errors.ClientError, 400))
    assert not pred(api_err(errors.ClientError, 403))
    assert not pred(ValueError("bug"))


# ---------------------------------------------------------------------------
# Bug 10: Gemini thinking budget - no hidden per-model cap, configurable explicitly
# ---------------------------------------------------------------------------


@needs_genai
def test_gemini_thinking_budget_defaults_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    f = adapters_mod._default_gemini_thinking_budget
    # No per-model cap any more: every model runs with its own default unless a budget is set explicitly.
    for model in ("gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro", "gemini-3-pro-preview"):
        assert f(model) is None
    monkeypatch.delenv("GEMINI_THINKING_BUDGET", raising=False)
    assert adapters_mod.GeminiAdapter("gemini-2.5-flash-lite", api_key="x").thinking_budget is None
    assert adapters_mod.GeminiAdapter("gemini-2.5-flash", api_key="x", thinking_budget=1024).thinking_budget == 1024
    monkeypatch.setenv("GEMINI_THINKING_BUDGET", "512")
    assert adapters_mod.GeminiAdapter("gemini-2.5-flash-lite", api_key="x").thinking_budget == 512


# ---------------------------------------------------------------------------
# Bug 7: pricing
# ---------------------------------------------------------------------------


def test_pricing_corrected_and_exact_matching(caplog: pytest.LogCaptureFixture) -> None:
    lp = pricing_mod.lookup_pricing
    opus46 = lp("claude-opus-4-6")
    assert opus46 is not None
    assert (opus46.input_per_m, opus46.output_per_m) == (5.0, 25.0)
    assert opus46.cache_read_per_m == pytest.approx(0.5)
    assert opus46.cache_write_per_m == pytest.approx(6.25)
    assert lp("claude-opus-4-1").input_per_m == 15.0  # type: ignore[union-attr]
    assert lp("claude-sonnet-4-5").output_per_m == 15.0  # type: ignore[union-attr]
    assert lp("claude-haiku-4-5-20251001") == lp("claude-haiku-4-5")
    assert lp("claude-haiku-4-5@20251001") == lp("claude-haiku-4-5")
    assert lp("gpt-4.1-mini-2025-04-14") == lp("gpt-4.1-mini")
    assert lp("anthropic/claude-haiku-4-5", provider="openrouter") == lp("claude-haiku-4-5")

    pricing_mod._warned_unknown_models.discard("gpt-5.2")
    with caplog.at_level(logging.WARNING, logger="tibench.harness.pricing"):
        assert lp("gpt-5.2") is None  # NOT gpt-5 via loose prefix
        assert lp("gpt-5.2") is None
    assert sum("gpt-5.2" in r.getMessage() for r in caplog.records) == 1  # warned once
    assert lp("claude-3-5-haiku-latest") is None  # retired, not priced
    assert lp("gpt-5-mini-turbo") is None
    assert pricing_mod.compute_cost_usd("totally-unknown-model", TokenUsage(input_tokens=1000)) is None

    for mid in ("mock-heuristic", "mock-random", "mock-faulty", "heuristic", "random"):
        assert pricing_mod.compute_cost_usd(mid, TokenUsage(input_tokens=10**6, output_tokens=10**6)) == 0.0


def test_unknown_price_propagates_as_none() -> None:
    m = PlayerHarnessMetrics(faction=FactionId.HACAN, provider="x", model_id="unknown", vp=5, cost_usd=0.2)
    m.unpriced_calls = 3
    assert m.vp_per_usd is None
    d = m.to_dict()
    assert d["cost_usd"] is None and d["vp_per_usd"] is None

    est = pricing_mod.estimate_tournament_cost(["claude-haiku-4-5", "some-new-model"], num_players=4, num_seeds=1)
    assert est.unpriced_models == ["some-new-model"]
    by = {p.model_spec: p for p in est.per_model}
    assert by["some-new-model"].est_cost_usd is None
    assert by["claude-haiku-4-5"].est_cost_usd and by["claude-haiku-4-5"].est_cost_usd > 0
    assert "unknown" in est.to_markdown()
    json.dumps(est.to_dict())


@pytest.mark.asyncio
async def test_agent_counts_unpriced_calls() -> None:
    class _Unpriced:
        provider = "openai"
        model_id = "brand-new-model"

        def __init__(self) -> None:
            self.inner = adapters_mod.create_adapter("mock:heuristic", seed=1)

        async def complete(self, blocks: Any, **kw: Any) -> LLMResponse:
            r = await self.inner.complete(blocks, **kw)
            return LLMResponse(r.tool_name, r.tool_args, r.raw_text, r.usage, r.latency_ms, self.model_id, self.provider)

    eng = GameEngine.create("unpriced", seed=17, num_players=4)
    dec = eng.get_pending_decision()
    assert dec is not None
    agent = LLMAgent(dec.player_id, _Unpriced(), eng.state)
    await agent.act(eng, dec)
    assert agent.metrics.unpriced_calls == 1
    assert agent.metrics.to_dict()["cost_usd"] is None


# ---------------------------------------------------------------------------
# Bug 8: Ollama must not fabricate cache reads
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ollama_reports_zero_cache_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, blocks = _first_blocks()
    a = adapters_mod.OllamaAdapter(model_id="qwen2.5:3b")
    monkeypatch.setattr(
        a,
        "_post_sync",
        lambda body: {
            "message": {"tool_calls": [{"function": {"name": "choose_option", "arguments": {"option_id": "OPT_1"}}}]},
            "prompt_eval_count": 40,  # tiny delta that used to imply ~thousands of "cached" tokens
            "eval_count": 12,
        },
    )
    r = await a.complete(blocks)
    assert r.usage.cache_read_tokens == 0
    assert r.usage.input_tokens == 40 and r.usage.output_tokens == 12


# ---------------------------------------------------------------------------
# Bug 9: all legal options are shown
# ---------------------------------------------------------------------------


def test_action_turn_prompt_lists_every_activatable_system() -> None:
    eng = GameEngine.create("act6", seed=42, num_players=6, max_rounds=4)
    dec = _advance_to(
        eng,
        lambda e, d: d.kind == "action_turn" and len(compute_activatable_systems(e.state, d.player_id)) > 14,
    )
    legal = [s["system_id"] for s in compute_activatable_systems(eng.state, dec.player_id)]
    blocks = ThreeBlockPromptBuilder(dec.player_id, eng.state).build_blocks(eng.state, dec)
    missing = [sid for sid in legal if f"{sid}[" not in blocks.dynamic_prompt]
    assert not missing, f"{len(missing)}/{len(legal)} legal systems hidden: {missing}"


def test_technology_secondary_offers_all_eligible_techs(monkeypatch: pytest.MonkeyPatch) -> None:
    import tibench.harness.options as options_mod
    from tibench.rules.rulesets import get_ruleset

    eng = GameEngine.create("tech", seed=42, num_players=6, max_rounds=4)
    dec = _advance_to(
        eng, lambda e, d: d.kind == "resolve_secondary" and str(d.context.get("card_id")) == "technology"
    )
    monkeypatch.setattr(options_mod, "can_research_tech", lambda *a, **k: True)
    monkeypatch.setattr(options_mod, "tech_research_payment", lambda *a, **k: ([], [], 0))
    opts = build_closed_options(eng.state, dec)
    assert opts is not None
    research = [o for o in opts if o.action.accept and o.action.params.get("tech_id")]
    expected_techs = get_ruleset(eng.state.ruleset).technologies
    assert len(research) == len(expected_techs) > 10


# ---------------------------------------------------------------------------
# Integration: closed production packages must respect the engine's capacity rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed,players", [(7, 6), (42, 4)])
def test_closed_production_options_never_exceed_capacity(tmp_path, capsys, seed: int, players: int) -> None:
    """Offered OPT_X production packages (incl. Warfare secondary) must be legal under the capacity check.

    Seed 7 / 6p reproduced 3 INSUFFICIENT_CAPACITY rejections of OPT_0 before the fix."""
    import json

    from tibench.cli import main

    log_path = tmp_path / "m.jsonl"
    assert main(["benchmark", "--players", str(players), "--seed", str(seed), "--default", "mock:heuristic", "--out", str(log_path)]) == 0
    capsys.readouterr()
    cap_errors = [
        rec
        for rec in map(json.loads, log_path.read_text().splitlines())
        if (rec.get("validation_error") or {}).get("error") == "INSUFFICIENT_CAPACITY"
    ]
    assert cap_errors == []
