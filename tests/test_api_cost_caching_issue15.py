"""Unit tests for Issue #15: prompt caching fixes, Gemini explicit caching/reasoning, forced-decision auto-resolve, and cost analytics."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tibench.bots import HeuristicBot
from tibench.engine.models import PendingDecision
from tibench.engine.replay import MatchLogger, verify_log
from tibench.engine.state_machine import GameEngine
from tibench.eval.match_analytics import (
    aggregate_match_analyses,
    analyze_match,
    format_multi_match_markdown,
)
from tibench.harness.adapters import GenerationSettings, LLMResponse, MockLLMAdapter
from tibench.harness.agent import LLMAgent
from tibench.harness.pricing import estimate_tournament_cost
from tibench.harness.prompt_builder import PromptBlocks, ThreeBlockPromptBuilder
from tibench.harness.runner import run_harness_match
from tibench.rules.rulebook import lookup_rule
from tibench.rules.types import FactionId


def _two_same_round_blocks() -> tuple[PromptBlocks, PromptBlocks]:
    eng = GameEngine.create("cache_u1", seed=42, num_players=4)
    dec1 = eng.get_pending_decision()
    assert dec1 is not None
    pb = ThreeBlockPromptBuilder(dec1.player_id, eng.state, scaffolding="neutral", context_profile="extended")
    b1 = pb.build_blocks(eng.state, dec1)
    res = eng.step(dec1.player_id, HeuristicBot(seed=42).choose_action(eng.state, dec1))
    assert res.ok
    pb.observe_events(res.events, eng.state)
    dec2 = eng.get_pending_decision()
    assert dec2 is not None
    b2 = pb.build_blocks(eng.state, dec2)
    assert b1.round_static_context == b2.round_static_context
    assert b1.round_events_log != b2.round_events_log
    return b1, b2


def test_openrouter_anthropic_and_gemini_split_round_static_from_mutating_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("openai")
    from tibench.harness.adapters import OpenAIAdapter

    b1, _ = _two_same_round_blocks()

    for model_id in ("anthropic/claude-haiku-5.5", "google/gemini-3.1-flash-lite"):
        captured: dict[str, Any] = {}

        class _FakeResp:
            choices = [SimpleNamespace(message=SimpleNamespace(tool_calls=None, content=""), finish_reason="stop")]
            usage = SimpleNamespace(
                prompt_tokens=6000,
                completion_tokens=20,
                prompt_tokens_details=SimpleNamespace(cached_tokens=4500, cache_write_tokens=0),
            )

        resp_obj = _FakeResp()

        async def fake_create(
            _cap: dict[str, Any] = captured, _resp: Any = resp_obj, **kwargs: Any
        ) -> Any:
            _cap.update(kwargs)
            return _resp

        ad = OpenAIAdapter(model_id=model_id, api_key="sk-test", provider_name="openrouter")
        monkeypatch.setattr(ad._client.chat.completions, "create", fake_create)
        out = asyncio.run(ad.complete(b1))

        assert out.usage.cache_read_tokens == 4500
        assert out.usage.input_tokens == 1500
        msgs = captured["messages"]
        assert msgs[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
        user_parts = msgs[1]["content"]
        # Block 2a is cached, Block 2b (mutating round events) and Block 3 (dynamic) are uncached!
        assert user_parts[0]["text"] == b1.round_static_context
        assert user_parts[0]["cache_control"] == {"type": "ephemeral"}
        assert user_parts[1]["text"] == b1.round_events_log
        assert "cache_control" not in user_parts[1]
        assert user_parts[2]["text"] == b1.dynamic_prompt
        assert "cache_control" not in user_parts[2]


def test_openai_adapter_separates_round_static_context(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("openai")
    from tibench.harness.adapters import OpenAIAdapter

    b1, _ = _two_same_round_blocks()
    captured: dict[str, Any] = {}

    class _FakeResp:
        choices = [SimpleNamespace(message=SimpleNamespace(tool_calls=None, content=""), finish_reason="stop")]
        usage = SimpleNamespace(prompt_tokens=4500, completion_tokens=15, prompt_tokens_details=None)

    async def fake_create(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return _FakeResp()

    ad = OpenAIAdapter(model_id="gpt-5-mini", api_key="sk-test", provider_name="openai")
    monkeypatch.setattr(ad._client.chat.completions, "create", fake_create)
    asyncio.run(ad.complete(b1))

    msgs = captured["messages"]
    assert len(msgs) == 3
    assert msgs[0]["content"] == b1.static_system
    assert msgs[1]["content"] == b1.round_static_context
    assert b1.round_events_log in msgs[2]["content"] and b1.dynamic_prompt in msgs[2]["content"]


def test_gemini_explicit_cache_lifecycle_and_reasoning_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("google.genai")
    from tibench.harness.adapters import GeminiAdapter

    b1, b2 = _two_same_round_blocks()
    created_caches: list[dict[str, Any]] = []
    deleted_caches: list[str] = []
    gen_calls: list[dict[str, Any]] = []

    class _FakeAsyncCaches:
        async def create(self, **kwargs: Any) -> Any:
            name = f"cachedContents/c_{len(created_caches) + 1}"
            created_caches.append({"name": name, **kwargs})
            return SimpleNamespace(name=name)

        async def delete(self, *, name: str) -> None:
            deleted_caches.append(name)

    class _FakeSyncCaches:
        def delete(self, *, name: str) -> None:
            deleted_caches.append(name)

    class _FakeAsyncModels:
        async def generate_content(self, **kwargs: Any) -> Any:
            gen_calls.append(kwargs)
            return SimpleNamespace(
                candidates=[SimpleNamespace(finish_reason="STOP")],
                function_calls=[SimpleNamespace(name="choose_option", args={"option_id": "OPT_0"})],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=5900,
                    cached_content_token_count=5100,
                    candidates_token_count=20,
                    thoughts_token_count=0,
                ),
            )

    ad = GeminiAdapter("gemini-3.8-flash", api_key="test-key", reasoning_effort="low")
    ad._client = SimpleNamespace(
        aio=SimpleNamespace(caches=_FakeAsyncCaches(), models=_FakeAsyncModels()),
        caches=_FakeSyncCaches(),
    )

    # Call 1 creates cache; Call 2 (same round_static_context, different round_events_log) reuses it!
    r1 = asyncio.run(ad.complete(b1))
    r2 = asyncio.run(ad.complete(b2))
    assert len(created_caches) == 1
    assert r1.usage.cache_read_tokens == 5100 and r1.usage.input_tokens == 800
    assert r2.usage.cache_read_tokens == 5100
    # cached_content passed, system_instruction & tools NOT duplicated in generate_content config!
    cfg1 = gen_calls[0]["config"]
    assert cfg1.cached_content == "cachedContents/c_1"
    assert cfg1.system_instruction is None
    assert cfg1.tools is None
    assert cfg1.thinking_config is not None
    assert "LOW" in str(cfg1.thinking_config.thinking_level).upper()

    # Round change rotates cache (deletes old, creates new)
    b3 = PromptBlocks(
        static_system=b1.static_system,
        semi_static_context="ROUND 2\n" + b1.round_events_log,
        dynamic_prompt=b1.dynamic_prompt,
        tools=b1.tools,
        round_static_context="=== ROUND 2 START ===",
        round_events_log=b1.round_events_log,
    )
    asyncio.run(ad.complete(b3))
    assert len(created_caches) == 2
    assert "cachedContents/c_1" in deleted_caches

    # close() deletes the final active cache
    ad.close()
    assert "cachedContents/c_2" in deleted_caches


def test_gemini_explicit_cache_fallback_on_create_error() -> None:
    pytest.importorskip("google.genai")
    from tibench.harness.adapters import GeminiAdapter

    b1, _ = _two_same_round_blocks()
    gen_calls: list[dict[str, Any]] = []

    class _BrokenCaches:
        async def create(self, **kwargs: Any) -> Any:
            raise RuntimeError("400 cached content too small")

    class _FakeAsyncModels:
        async def generate_content(self, **kwargs: Any) -> Any:
            gen_calls.append(kwargs)
            return SimpleNamespace(
                candidates=[SimpleNamespace(finish_reason="STOP")],
                function_calls=[SimpleNamespace(name="choose_option", args={"option_id": "OPT_0"})],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=5900,
                    cached_content_token_count=0,
                    candidates_token_count=20,
                    thoughts_token_count=0,
                ),
            )

    ad = GeminiAdapter("gemini-2.5-flash", api_key="test-key", reasoning_effort="low")
    ad._client = SimpleNamespace(aio=SimpleNamespace(caches=_BrokenCaches(), models=_FakeAsyncModels()))

    r1 = asyncio.run(ad.complete(b1))
    assert r1.tool_name == "choose_option"
    assert ad._explicit_cache_enabled is False
    # Fallback uses system_instruction + tools + split contents AND maps Gemini 2.5 reasoning_effort="low" -> 512 budget
    cfg = gen_calls[0]["config"]
    assert cfg.cached_content is None
    assert cfg.system_instruction == b1.static_system
    assert cfg.thinking_config.thinking_budget == 512
    assert gen_calls[0]["contents"] == [b1.round_static_context, b1.round_events_log, b1.dynamic_prompt]


def test_forced_single_choice_auto_resolved_without_llm_call_and_replay_valid(tmp_path: Path) -> None:
    eng = GameEngine.create("forced_test", seed=42, num_players=4)
    # Pick 7 strategy cards so only 1 card remains for the 8th pick!
    bot = HeuristicBot(seed=42)
    for _ in range(7):
        d = eng.get_pending_decision()
        assert d is not None and d.kind == "select_strategy_card"
        assert eng.step(d.player_id, bot.choose_action(eng.state, d)).ok

    dec8 = eng.get_pending_decision()
    assert dec8 is not None and dec8.kind == "select_strategy_card"
    assert len(dec8.context["available_cards"]) == 1

    class _BoomAdapter:
        provider = "mock"
        model_id = "mock-boom"
        generation_settings = GenerationSettings()

        async def complete(self, *args: Any, **kwargs: Any) -> LLMResponse:
            raise AssertionError("Adapter must NOT be called for a strictly forced 1-option decision!")

    log_path = tmp_path / "forced.jsonl"
    agent = LLMAgent(dec8.player_id, _BoomAdapter(), eng.state, scaffolding="neutral")
    with MatchLogger(log_path) as logger:
        logger.write_header(eng.state)
        res, _ = asyncio.run(agent.act(eng, dec8, logger=logger))
        logger.write_step(eng, res.events)

    assert res.ok
    assert agent.metrics.auto_resolved_decisions == 1
    assert agent.metrics.total_llm_calls == 0
    assert agent.metrics.rule_compliance is None

    rep = analyze_match(log_path)
    p = rep.per_player[dec8.player_id.value]
    assert p.auto_resolved == 1
    assert p.llm_calls == 0
    assert p.rule_compliance is None
    assert rep.total_auto_resolved == 1


def test_forced_auto_resolve_full_4p_match_passes_resimulate(tmp_path: Path) -> None:
    eng = GameEngine.create("forced_4p_full", seed=42, num_players=4, max_rounds=2)
    participants = {
        fid: LLMAgent(
            fid,
            MockLLMAdapter(HeuristicBot(seed=42 + i), model_id="mock-heuristic"),
            eng.state,
            scaffolding="neutral",
            auto_resolve_forced=True,
        )
        for i, fid in enumerate(eng.state.players)
    }
    log_path = tmp_path / "forced_4p.jsonl"
    with MatchLogger(log_path) as logger:
        report = asyncio.run(run_harness_match(eng, participants, logger=logger))

    assert report.total_auto_resolved_decisions >= 2  # at least 1 final strategy pick per round
    vrep = verify_log(log_path, verify_hashes=True, resimulate=True)
    assert vrep.resimulated and vrep.complete


def test_lookup_rule_status_phase_and_play_reactive_agenda_description() -> None:
    res = lookup_rule("status phase")
    assert res["matches"] and res["matches"][0]["id"] == "status_phase"

    eng = GameEngine.create("react_desc", seed=42, num_players=4)
    pb = ThreeBlockPromptBuilder(FactionId.SOL, eng.state, scaffolding="neutral")
    dec = PendingDecision(
        decision_id="d_react",
        player_id=FactionId.SOL,
        kind="play_reactive",
        context={
            "window_id": "w1",
            "window_type": "after_agenda_revealed",
            "options": ["imperial_rider"],
            "window_context": {"agenda_id": "mutiny"},
        },
    )
    blk = pb.build_blocks(eng.state, dec)
    assert "agenda_description" in blk.dynamic_prompt
    assert "Mutiny" in blk.dynamic_prompt or "FOR:" in blk.dynamic_prompt


def test_match_analytics_cost_tokens_and_decision_breakdown(tmp_path: Path) -> None:
    eng = GameEngine.create("cost_ana", seed=42, num_players=4)
    lp = tmp_path / "cost_ana.jsonl"
    with MatchLogger(lp) as logger:
        logger.write_header(eng.state, agent_labels={"sol": "google:gemini-2.5-flash", "hacan": "deepseek:deepseek-chat"})
        logger.write_llm_trace(
            {
                "decision_id": "d1",
                "decision_kind": "select_strategy_card",
                "player_id": "sol",
                "round": 1,
                "phase": "strategy",
                "provider": "google",
                "model_id": "gemini-2.5-flash",
                "attempt": 1,
                "input_tokens": 1000,
                "cache_read_tokens": 5000,
                "cache_write_tokens": 0,
                "output_tokens": 25,
                "cost_usd": 0.000738,
                "latency_ms": 420.0,
                "tool_name": "choose_option",
                "tool_args": {"option_id": "OPT_0"},
                "validation_error": None,
                "compliance": "legal",
                "fallback_used": False,
            }
        )
        logger.write_llm_trace(
            {
                "decision_id": "d2",
                "decision_kind": "action_turn",
                "player_id": "sol",
                "round": 1,
                "phase": "action",
                "provider": "google",
                "model_id": "gemini-2.5-flash",
                "attempt": 1,
                "input_tokens": 1500,
                "cache_read_tokens": 4500,
                "cache_write_tokens": 0,
                "output_tokens": 50,
                "cost_usd": 0.000913,
                "latency_ms": 580.0,
                "tool_name": "pass_turn",
                "tool_args": {},
                "validation_error": None,
                "compliance": "legal",
                "fallback_used": False,
            }
        )

    rep = analyze_match(lp)
    d = rep.to_dict()
    cs = d["cost_summary"]
    assert cs["total_llm_calls"] == 2
    assert cs["input_tokens"] == 2500
    assert cs["cache_read_tokens"] == 9500
    assert cs["total_input_tokens"] == 12000
    assert cs["output_tokens"] == 75
    assert cs["cache_hit_rate"] == pytest.approx(9500 / 12000, abs=1e-4)
    assert cs["duration_s"] == pytest.approx(1.0)
    assert "action_turn" in cs["by_decision"]
    assert "select_strategy_card" in cs["by_decision"]

    md = rep.to_markdown()
    assert "## Cost, Tokens & Prompt Caching" in md
    assert "### Calls & Cost by Decision Kind" in md

    agg = aggregate_match_analyses([rep])
    assert agg["per_agent"]["google:gemini-2.5-flash"]["cache_read_tokens"] == 9500
    multi_md = format_multi_match_markdown([rep])
    assert "## Cost, Tokens & Prompt Caching" in multi_md


def test_estimate_tournament_cost_4p_vs_6p_and_context_profile() -> None:
    est_4p_compact = estimate_tournament_cost(
        ["google:gemini-2.5-flash"] * 4, num_players=4, num_seeds=1, duplicate_bridge=True, context_profile="compact"
    )
    est_4p_ext = estimate_tournament_cost(
        ["google:gemini-2.5-flash"] * 4, num_players=4, num_seeds=1, duplicate_bridge=True, context_profile="extended"
    )
    est_6p_compact = estimate_tournament_cost(
        ["google:gemini-2.5-flash"] * 6, num_players=6, num_seeds=1, duplicate_bridge=True, context_profile="compact"
    )
    assert est_4p_ext.total_est_cost_usd > est_4p_compact.total_est_cost_usd
    # 6P duplicate bridge (6 matches x 6 seats) costs well over 2x 4P (4 matches x 4 seats)
    assert est_6p_compact.total_est_cost_usd > est_4p_compact.total_est_cost_usd * 2.2
