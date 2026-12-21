"""Regression tests for the second LLM-harness audit (unreachable legal moves, mid-round board, aux memory,
vote validation, fallback parser, infra/truncation classification, caching & pricing)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from tibench.engine import GameEngine, SelectStrategyCardAction
from tibench.engine.models import (
    ComponentAction,
    EventEnvelope,
    PendingDecision,
    PlayReactiveAction,
    ProduceUnitsAction,
    ResolveSecondaryAction,
    StrategicAction,
    VoteAgendaAction,
)
from tibench.harness import (
    HarnessInfraError,
    LLMAgent,
    LLMResponse,
    ThreeBlockPromptBuilder,
    TokenUsage,
    build_static_system_prompt,
    estimate_tournament_cost,
    get_game_tool_specs,
    lookup_pricing,
    min_cacheable_prefix_tokens,
    parse_tool_call,
)
from tibench.harness.adapters import (
    _extract_fallback_tool_call,
    classify_adapter_exception,
    is_truncation_reason,
)
from tibench.harness.options import build_closed_options
from tibench.harness.prompt_builder import _format_public_event_line
from tibench.rules import FactionId, Phase, StrategyCardId, UnitType

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _action_phase_engine(seed: int = 42) -> tuple[GameEngine, PendingDecision]:
    eng = GameEngine.create(f"audit2_{seed}", seed=seed, num_players=4)
    for pl in eng.state.players.values():
        pl.action_cards = []
    cards = list(StrategyCardId)
    i = 0
    while eng.state.phase == Phase.STRATEGY:
        dec = eng.get_pending_decision()
        assert dec is not None and dec.kind == "select_strategy_card"
        assert eng.step(dec.player_id, SelectStrategyCardAction(card_id=cards[i])).ok
        i += 1
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "action_turn"
    return eng, dec


def _give_card(eng: GameEngine, pid: FactionId, card: StrategyCardId) -> None:
    pl = eng.state.players[pid]
    if card not in pl.strategy_cards:
        pl.strategy_cards.append(card)
    if card in pl.exhausted_strategy_cards:
        pl.exhausted_strategy_cards.remove(card)


def _parse(eng: GameEngine, dec: PendingDecision, tool: str, args: dict[str, Any]) -> tuple[Any, Any, Any]:
    return parse_tool_call(
        tool,
        args,
        dec.kind,
        closed_options=build_closed_options(eng.state, dec),
        state=eng.state,
        decision=dec,
    )


class ScriptedAdapter:
    """Offline adapter that replays a scripted list of responses / exceptions."""

    provider = "scripted"
    model_id = "scripted-1"

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.prompts: list[str] = []

    async def complete(self, blocks: Any, *, state: Any = None, decision: Any = None, attempt: int = 1) -> LLMResponse:
        self.prompts.append(blocks.dynamic_prompt)
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, LLMResponse):
            return item
        name, args = item
        return _resp(name, args)


def _resp(name: str | None, args: dict[str, Any] | None = None, *, truncated: bool = False) -> LLMResponse:
    return LLMResponse(
        tool_name=name,
        tool_args=args or {},
        raw_text="",
        usage=TokenUsage(input_tokens=10, output_tokens=5),
        latency_ms=1.0,
        model_id="scripted-1",
        provider="scripted",
        finish_reason="length" if truncated else "stop",
        truncated=truncated,
    )


# ---------------------------------------------------------------------------
# 1. Legal moves reachable through the flat tools
# ---------------------------------------------------------------------------


def test_every_tool_parameter_is_described_and_catalog_stays_16() -> None:
    specs = get_game_tool_specs()
    assert len(specs) == 16
    for spec in specs:
        for prop, schema in spec.parameters.get("properties", {}).items():
            assert schema.get("description"), f"{spec.name}.{prop} lacks a schema description"
    # Compact enough for 8k-ctx local models (chars/4 heuristic)
    assert len(json.dumps([(t.name, t.description, t.parameters) for t in specs])) // 4 < 2600


def test_leadership_primary_extra_tokens_reach_engine_and_are_validated() -> None:
    eng, dec = _action_phase_engine()
    pid = dec.player_id
    _give_card(eng, pid, StrategyCardId.LEADERSHIP)
    pl = eng.state.players[pid]
    pl.trade_goods = 6  # pays for 2 extra tokens even if all planets are exhausted
    before = (pl.tactic_tokens, pl.fleet_tokens, pl.strategy_tokens)

    kind, act, err = _parse(
        eng, dec, "play_strategy_card", {"card_id": "leadership", "tokens": {"tactic": 2, "fleet": 2, "strategy": 1}}
    )
    assert err is None and isinstance(act, StrategicAction)
    assert act.params == {"extra_tokens": 2, "add_tactic": 2, "add_strategy": 1}
    assert eng.step(pid, act).ok
    pl = eng.state.players[pid]
    assert (pl.tactic_tokens, pl.fleet_tokens, pl.strategy_tokens) == (before[0] + 2, before[1] + 2, before[2] + 1)

    # Unaffordable extra tokens are rejected instead of being silently dropped by the engine
    eng2, dec2 = _action_phase_engine()
    _give_card(eng2, dec2.player_id, StrategyCardId.LEADERSHIP)
    eng2.state.players[dec2.player_id].trade_goods = 0
    _, _, err2 = _parse(
        eng2, dec2, "play_strategy_card", {"card_id": "leadership", "tokens": {"tactic": 30, "fleet": 0, "strategy": 0}}
    )
    assert err2 is not None and err2.error == "INVALID_TOOL_ARGS" and "influence" in err2.detail


def test_technology_requires_explicit_valid_target() -> None:
    eng, dec = _action_phase_engine()
    _give_card(eng, dec.player_id, StrategyCardId.TECHNOLOGY)
    _, _, err = _parse(eng, dec, "play_strategy_card", {"card_id": "technology"})
    assert err is not None and err.error == "INVALID_TOOL_ARGS" and "Eligible" in (err.hint or "")
    _, _, err_bad = _parse(eng, dec, "play_strategy_card", {"card_id": "technology", "target": "no_such_tech"})
    assert err_bad is not None and err_bad.error == "INVALID_TOOL_ARGS"


def test_per_card_args_translate_to_engine_params() -> None:
    eng, dec = _action_phase_engine()
    pid = dec.player_id
    st = eng.state
    others = sorted(f.value for f in st.players if f != pid)
    mine = [p for s in st.systems.values() for p in s.planets if p.owner == pid]
    assert mine
    for c in (StrategyCardId.POLITICS, StrategyCardId.CONSTRUCTION, StrategyCardId.TRADE, StrategyCardId.DIPLOMACY):
        _give_card(eng, pid, c)

    _, act, err = _parse(eng, dec, "play_strategy_card", {"card_id": "politics", "agenda_order": ["bottom", "top"]})
    assert err is None and act.params["agenda_order"] == ["bottom", "top"]

    _, act, err = _parse(
        eng,
        dec,
        "play_strategy_card",
        {"card_id": "construction", "target": mine[0].planet_id, "extra": "pds", "pds_planet": mine[-1].planet_id},
    )
    assert err is None and act.params == {
        "planet_id": mine[0].planet_id,
        "structure": "pds",
        "pds_planet_id": mine[-1].planet_id,
    }

    _, act, err = _parse(eng, dec, "play_strategy_card", {"card_id": "trade", "players": others[:2]})
    assert err is None and act.params == {"free_players": others[:2]}
    _, _, err = _parse(eng, dec, "play_strategy_card", {"card_id": "trade", "players": [pid.value]})
    assert err is not None and err.error == "INVALID_TOOL_ARGS"

    mine[0].exhausted = True
    _, act, err = _parse(eng, dec, "play_strategy_card", {"card_id": "diplomacy", "planets": [mine[0].planet_id]})
    assert err is None and act.params == {"ready_planets": [mine[0].planet_id]}


def test_signal_jamming_target_faction_and_produce_spend_trade_goods() -> None:
    eng, dec = _action_phase_engine()
    pid = dec.player_id
    rival = next(f for f in eng.state.players if f != pid)
    sid = next(s for s, sy in eng.state.systems.items() if sy.kind != "home")
    _, act, err = _parse(
        eng, dec, "play_component", {"component_id": "signal_jamming", "target": sid, "target_faction": rival.value}
    )
    assert err is None and isinstance(act, ComponentAction)
    assert act.params == {"system_id": sid, "target_faction": rival.value}
    _, _, err = _parse(eng, dec, "play_component", {"component_id": "signal_jamming", "target": sid})
    assert err is not None and "target_faction" in err.detail

    kind, act, err = parse_tool_call(
        "produce_units",
        {"builds": [{"planet_id": "p", "units": {"infantry": 2}}], "spend_planets": ["p"], "spend_trade_goods": 1},
        "produce_units",
        closed_options=[],
    )
    assert err is None and isinstance(act, ProduceUnitsAction)
    assert act.spend_trade_goods == 1 and act.spend_planets == ["p"]


def test_warfare_secondary_custom_build_and_wider_secondary_menus() -> None:
    eng, dec = _action_phase_engine()
    pid = dec.player_id
    war_dec = PendingDecision(decision_id="d_x", player_id=pid, kind="resolve_secondary", context={"card_id": "warfare"})
    kind, act, err = parse_tool_call(
        "produce_units",
        {"builds": [{"planet_id": "x", "units": {"cruiser": 1}}], "spend_trade_goods": 2},
        "resolve_secondary",
        closed_options=[],
        state=eng.state,
        decision=war_dec,
    )
    assert err is None and isinstance(act, ResolveSecondaryAction)
    assert act.card_id == StrategyCardId.WARFARE and act.accept and act.spend_trade_goods == 2
    assert act.params["builds"][0]["units"] == {"cruiser": 1}

    tech_dec = PendingDecision(decision_id="d_y", player_id=pid, kind="resolve_secondary", context={"card_id": "technology"})
    _, _, err = parse_tool_call(
        "produce_units", {"builds": []}, "resolve_secondary", closed_options=[], state=eng.state, decision=tech_dec
    )
    assert err is not None and err.error == "WRONG_PHASE"

    # Leadership secondary is no longer capped at 3 tokens, and respects LRR 20's 16-token cap
    eng.state.players[pid].trade_goods = 30
    pl_l = eng.state.players[pid]
    on_board = sum(1 for s in eng.state.systems.values() if pid in s.command_tokens)
    expected_room = 16 - (pl_l.tactic_tokens + pl_l.fleet_tokens + pl_l.strategy_tokens) - on_board
    lead_dec = PendingDecision(decision_id="d_z", player_id=pid, kind="resolve_secondary", context={"card_id": "leadership"})
    opts = build_closed_options(eng.state, lead_dec)
    assert opts is not None
    toks = [o.action.params.get("tokens", 0) for o in opts if isinstance(o.action, ResolveSecondaryAction) and o.action.accept]
    assert max(toks) == expected_room and max(toks) > 3

    # Bribery offers every amount 1..TG (up to 10, plus all-in)
    eng.state.players[pid].trade_goods = 5
    br_dec = PendingDecision(
        decision_id="d_b", player_id=pid, kind="play_reactive", context={"options": ["bribery"], "window_context": {}}
    )
    br_opts = build_closed_options(eng.state, br_dec)
    assert br_opts is not None
    amts = sorted(o.action.params["trade_goods"] for o in br_opts if isinstance(o.action, PlayReactiveAction) and o.action.play)
    assert amts == [1, 2, 3, 4, 5]


def test_propose_transaction_target_validated_against_match_players() -> None:
    eng, dec = _action_phase_engine()
    absent = next(f for f in FactionId if f not in eng.state.players)
    _, _, err = _parse(eng, dec, "propose_transaction", {"target_player": absent.value, "offer": {"trade_goods": 1}})
    assert err is not None and err.error == "INVALID_TOOL_ARGS"


# ---------------------------------------------------------------------------
# 4. vote_agenda never silently abstains
# ---------------------------------------------------------------------------


def test_vote_agenda_outcome_requires_votes() -> None:
    _, _, err = parse_tool_call("vote_agenda", {"outcome": "for"}, "vote_agenda")
    assert err is not None and err.error == "INVALID_TOOL_ARGS" and "votes" in err.detail
    _, _, err0 = parse_tool_call("vote_agenda", {"outcome": "for", "votes": 0}, "vote_agenda")
    assert err0 is not None
    kind, act, err = parse_tool_call("vote_agenda", {"outcome": "for", "votes": 3}, "vote_agenda")
    assert err is None and isinstance(act, VoteAgendaAction) and act.votes == 3
    kind, act, err = parse_tool_call("vote_agenda", {"outcome": None}, "vote_agenda")
    assert err is None and isinstance(act, VoteAgendaAction) and act.outcome is None
    _, _, err = parse_tool_call("vote_agenda", {"votes": 2}, "vote_agenda")
    assert err is not None and "outcome" in err.detail


# ---------------------------------------------------------------------------
# 5. Fallback text parser
# ---------------------------------------------------------------------------


def test_fallback_parser_rejects_mentions_and_prefers_last_code_block() -> None:
    # Third audit: the text fallback is STRICT - only a reply that consists of exactly one call is accepted.
    # Any prose around a call (mentions, reasoning, several calls) is never executed.
    name, args = _extract_fallback_tool_call('choose_option({"option_id":"OPT_1"}) ... I did not call pass_turn()')
    assert name != "choose_option" and name != "pass_turn"
    _, _, err = parse_tool_call(name, args, "action_turn")
    assert err is not None

    text = 'Option: pass_turn() is weak.\n```json\n{"name": "activate_system", "arguments": {"system_id": "27"}}\n```'
    assert _extract_fallback_tool_call(text) == (None, {})
    fenced = '```json\n{"name": "activate_system", "arguments": {"system_id": "27"}}\n```'
    assert _extract_fallback_tool_call(fenced) == ("activate_system", {"system_id": "27"})
    rep = 'I will call choose_option({"option_id": "OPT_0"}).\nchoose_option({"option_id": "OPT_0"})'
    assert _extract_fallback_tool_call(rep)[0] != "choose_option"


# ---------------------------------------------------------------------------
# 6. Error classification: infra / truncation / model_error
# ---------------------------------------------------------------------------


def test_infra_failure_raises_instead_of_playing_a_move() -> None:
    eng, dec = _action_phase_engine()
    seq_before = eng.state.event_seq
    agent = LLMAgent(dec.player_id, ScriptedAdapter([ConnectionError("upstream 503")] * 3), eng.state)  # type: ignore[arg-type]
    with pytest.raises(HarnessInfraError) as ei:
        asyncio.run(agent.act(eng, dec))
    assert ei.value.decision_kind == "action_turn" and ei.value.faction == dec.player_id.value
    assert eng.state.event_seq == seq_before  # no fallback PassTurn / move was made
    # retried max_retries times (adapter backoff already applied), then raised
    assert agent.metrics.api_errors == 3 and agent.metrics.illegal_attempts == 0 and agent.metrics.fallbacks_used == 0

    # Legacy flag keeps the old behaviour (safe fallback) but still classifies the failure as infra
    eng2, dec2 = _action_phase_engine()
    legacy = LLMAgent(
        dec2.player_id, ScriptedAdapter([ConnectionError("down")] * 3), eng2.state, raise_on_infra_error=False  # type: ignore[arg-type]
    )
    res, _ = asyncio.run(legacy.act(eng2, dec2))
    assert res.ok and legacy.metrics.fallbacks_used == 1 and legacy.metrics.illegal_attempts == 0


def test_truncation_and_model_errors_are_classified() -> None:
    assert is_truncation_reason("length") and is_truncation_reason("max_tokens") and is_truncation_reason("MAX_TOKENS")
    assert not is_truncation_reason("stop") and not is_truncation_reason(None)
    assert classify_adapter_exception(RuntimeError("Ollama HTTP 500: error parsing tool call: raw='{'")) == "model_error"
    assert classify_adapter_exception(TimeoutError("read timed out")) == "infra"

    eng, dec = _action_phase_engine()
    script = [
        _resp("__MALFORMED_JSON__", {"raw_tool": "pass_turn", "error": "EOF"}, truncated=True),
        RuntimeError("error parsing tool call"),
        ("activate_system", {"system_id": "18_mecatol"}),
    ]
    agent = LLMAgent(dec.player_id, ScriptedAdapter(script), eng.state)  # type: ignore[arg-type]
    asyncio.run(agent.act(eng, dec))
    m = agent.metrics
    assert m.truncated_outputs == 1 and m.error_histogram.get("OUTPUT_TRUNCATED") == 1
    assert m.illegal_attempts == 1 and m.error_histogram.get("MODEL_OUTPUT_ERROR") == 1
    assert m.api_errors == 0


# ---------------------------------------------------------------------------
# 3 & 8. Aux results survive sub-decisions; total_decisions not double-counted
# ---------------------------------------------------------------------------


def test_aux_results_persist_across_sub_decisions() -> None:
    eng, dec = _action_phase_engine()
    pid = dec.player_id
    adapter = ScriptedAdapter(
        [("inspect_system", {"system_id": "18_mecatol"}), ("activate_system", {"system_id": f"home_{pid.value}"})]
    )
    agent = LLMAgent(pid, adapter, eng.state)  # type: ignore[arg-type]
    res, budget = asyncio.run(agent.act(eng, dec))
    assert res.ok and budget == 3
    nxt = eng.get_pending_decision()
    assert nxt is not None and nxt.player_id == pid and nxt.kind in ("move_ships", "produce_units")
    adapter.script = [(nxt.kind, {"moves": []} if nxt.kind == "move_ships" else {"builds": []})]
    asyncio.run(agent.act(eng, nxt, aux_budget_remaining=budget))
    # The inspect result from the action_turn is still visible in the tactical sub-decision prompt
    assert '"aux_tool_results_this_turn"' in adapter.prompts[-1] and '"inspect_system"' in adapter.prompts[-1]
    assert agent.metrics.total_decisions == 2


def test_total_decisions_not_double_counted_on_propose_resume() -> None:
    eng, dec = _action_phase_engine()
    pid = dec.player_id
    partner = next(f for f in eng.state.players if f != pid)
    eng.state.players[pid].trade_goods = 3
    eng.state.players[partner].trade_goods = 3
    adapter = ScriptedAdapter(
        [("propose_transaction", {"target_player": partner.value, "offer": {"trade_goods": 1}, "request": {"trade_goods": 1}})]
    )
    agent = LLMAgent(pid, adapter, eng.state)  # type: ignore[arg-type]
    res, budget = asyncio.run(agent.act(eng, dec))
    assert res.ok and budget == 3 and agent.metrics.total_decisions == 1
    # Partner declines, then the proposer resumes the SAME action turn
    resp_dec = eng.get_pending_decision()
    assert resp_dec is not None and resp_dec.kind == "respond_transaction"
    from tibench.engine.models import RespondTransactionAction

    tx_id = resp_dec.context["transaction"]["transaction_id"]
    assert eng.step(partner, RespondTransactionAction(transaction_id=tx_id, accept=False)).ok
    resume = eng.get_pending_decision()
    assert resume is not None and resume.player_id == pid and resume.kind == "action_turn"
    adapter.script = [("activate_system", {"system_id": f"home_{pid.value}"})]
    asyncio.run(agent.act(eng, resume, aux_budget_remaining=budget))
    assert agent.metrics.total_decisions == 1
    # The proposal is remembered in the resumed prompt
    assert '"propose_transaction"' in adapter.prompts[-1]


# ---------------------------------------------------------------------------
# 2 & 9. Prompt visibility & Block 1 configuration
# ---------------------------------------------------------------------------


def test_board_delta_and_public_event_rendering() -> None:
    eng, dec = _action_phase_engine()
    pid = dec.player_id
    builders = {f: ThreeBlockPromptBuilder(f, eng.state) for f in eng.state.players}
    sid = next(s for s, sy in eng.state.systems.items() if sy.kind != "home" and not sy.space_units)
    eng.state.systems[sid].get_fleet(pid).units[UnitType.CRUISER] = 2  # board changes mid-round
    blocks = {f: b.build_blocks(eng.state, dec) for f, b in builders.items()}
    # Third audit: the changed system appears either in the seat's focus (home/decision/neighbours) or in the
    # bounded "other systems changed" list (key renamed from board_changed_since_round_start).
    payload = json.loads(blocks[pid].dynamic_prompt.split("\n")[2])
    delta = payload.get("other_systems_changed_since_round_start", []) + payload["board_now_focus"]
    assert any(d.startswith(f"{sid}:") and f"S:{pid.value}[2CR]" in d for d in delta)
    assert len({(b.static_system, b.semi_static_context) for b in blocks.values()}) == 1

    def ev(t: str, payload: dict[str, Any]) -> EventEnvelope:
        return EventEnvelope(match_id="m", state_hash="h", seq=7, round=1, phase=Phase.ACTION, event_type=t, actor=pid, payload=payload)

    moved = _format_public_event_line(
        ev("SHIPS_MOVED", {"faction": "sol", "to_system": "27", "moves": [{"from_system": "home_sol", "units": {"carrier": 1, "fighter": 2}, "pickup_infantry": {"jord": 2}}]})
    )
    assert moved == "#7 sol moved 1CA,2FF,2IN->[27] from home_sol"
    assert _format_public_event_line(ev("UNITS_DESTROYED", {"faction": "sol", "system_id": "27", "units": {"cruiser": 1}})) == "#7 sol lost 1CR@27"
    assert _format_public_event_line(
        ev("ACTION_CARD_PLAYED", {"faction": "sol", "card_id": "uprising", "params": {"system_id": "27"}})
    ) == "#7 sol played uprising(system_id=27)"
    assert _format_public_event_line(ev("AGENDA_VOTED", {"faction": "sol", "outcome": "for", "votes": 4})) == "#7 sol voted 4 for for"
    assert _format_public_event_line(ev("AGENDA_VOTED", {"faction": "sol", "outcome": None, "votes": 0})) == "#7 sol abstained"


def test_block1_aux_budget_is_configurable() -> None:
    assert "Up to 2 aux calls/turn" in build_static_system_prompt(max_aux_calls_per_turn=2)
    eng, dec = _action_phase_engine()
    b = ThreeBlockPromptBuilder(dec.player_id, eng.state, max_aux_calls_per_turn=6).build_blocks(eng.state, dec)
    assert "Up to 6 aux calls/turn" in b.static_system


# ---------------------------------------------------------------------------
# 7 & 8. Caching & pricing
# ---------------------------------------------------------------------------


def test_pricing_normalises_openrouter_ids_and_cache_minimums() -> None:
    assert lookup_pricing("anthropic/claude-haiku-4.5", provider="openrouter") == lookup_pricing("claude-haiku-4-5")
    assert lookup_pricing("anthropic/claude-sonnet-4.5") == lookup_pricing("claude-sonnet-4-5")
    assert lookup_pricing("claude-opus-4-6").input_per_m == 5.0
    assert min_cacheable_prefix_tokens("claude-haiku-4-5") == 4096
    assert min_cacheable_prefix_tokens("anthropic/claude-opus-4.5") == 4096
    assert min_cacheable_prefix_tokens("claude-sonnet-4-6") == 1024

    est = estimate_tournament_cost(
        models=["anthropic:claude-haiku-4-5", "anthropic:claude-sonnet-4-6"], num_players=4, num_seeds=1
    )
    by = {m.model_spec: m for m in est.per_model}
    haiku = by["anthropic:claude-haiku-4-5"]
    assert not haiku.cache_eligible and haiku.est_cost_usd == pytest.approx(haiku.est_cost_uncached_usd)
    assert by["anthropic:claude-sonnet-4-6"].cache_eligible and by["anthropic:claude-sonnet-4-6"].cache_savings_pct > 0.3
    assert "prefix < cache minimum" in est.to_markdown()


def test_openrouter_anthropic_requests_carry_cache_control(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("openai")
    from tibench.harness.adapters import OpenAIAdapter

    eng, dec = _action_phase_engine()
    blocks = ThreeBlockPromptBuilder(dec.player_id, eng.state).build_blocks(eng.state, dec)
    captured: dict[str, Any] = {}

    class _Msg:
        tool_calls = None
        content = 'pass_turn()'

    class _Choice:
        message = _Msg()
        finish_reason = "length"

    class _Resp:
        choices = [_Choice()]
        usage = None

    async def fake_create(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return _Resp()

    ad = OpenAIAdapter(model_id="anthropic/claude-haiku-4.5", api_key="x", provider_name="openrouter")
    monkeypatch.setattr(ad._client.chat.completions, "create", fake_create)
    out = asyncio.run(ad.complete(blocks))
    sys_msg = captured["messages"][0]
    assert sys_msg["content"][0]["cache_control"] == {"type": "ephemeral"}
    # Truncated reply from a provider with native tool calling: the text is never executed as a call.
    assert out.truncated and out.finish_reason == "length" and out.tool_name is None


# ---------------------------------------------------------------------------
# Engine follow-ups (76947ec): payable techs, Peace Accords, Direct Hit unit type, Space Cannon target
# ---------------------------------------------------------------------------


def test_technology_secondary_offers_only_payable_techs() -> None:
    eng, dec = _action_phase_engine()
    pid = next(f for f in eng.state.players if f != FactionId.JOL_NAR)
    pl = eng.state.players[pid]
    pl.trade_goods = 0
    for s in eng.state.systems.values():
        for p in s.planets:
            if p.owner == pid:
                p.exhausted = True
    tech_dec = PendingDecision(decision_id="d_t", player_id=pid, kind="resolve_secondary", context={"card_id": "technology"})
    opts = build_closed_options(eng.state, tech_dec)
    assert opts is not None
    assert not [o for o in opts if isinstance(o.action, ResolveSecondaryAction) and o.action.accept]


def test_xxcha_peace_accords_reachable_on_diplomacy_primary_and_secondary() -> None:
    factions = [FactionId.XXCHA] + [f for f in FactionId if f != FactionId.XXCHA][:3]
    eng = GameEngine.create("pa", seed=7, num_players=4, factions=factions)
    from tibench.harness.options import peace_accords_candidates

    cands = peace_accords_candidates(eng.state, FactionId.XXCHA)
    assert cands and cands == eng._peace_accords_candidates(FactionId.XXCHA)

    sec = PendingDecision(
        decision_id="d_pa", player_id=FactionId.XXCHA, kind="resolve_secondary", context={"card_id": "diplomacy"}
    )
    opts = build_closed_options(eng.state, sec)
    assert opts is not None
    offered = [o.action.params.get("peace_accords_planet") for o in opts if o.action.accept]
    assert offered == cands

    prim = PendingDecision(decision_id="d_pp", player_id=FactionId.XXCHA, kind="action_turn", context={})
    _give_card(eng, FactionId.XXCHA, StrategyCardId.DIPLOMACY)
    _, act, err = parse_tool_call(
        "play_strategy_card", {"card_id": "diplomacy", "extra": cands[-1]}, "action_turn",
        closed_options=[], state=eng.state, decision=prim,
    )
    assert err is None and act.params == {"peace_accords_planet": cands[-1]}
    _, _, err = parse_tool_call(
        "play_strategy_card", {"card_id": "diplomacy", "extra": "mecatol_rex"}, "action_turn",
        closed_options=[], state=eng.state, decision=prim,
    )
    assert err is not None and err.error == "INVALID_TOOL_ARGS"


def test_direct_hit_offers_each_sustained_unit_type() -> None:
    eng, dec = _action_phase_engine()
    dh = PendingDecision(
        decision_id="d_dh",
        player_id=dec.player_id,
        kind="play_reactive",
        context={
            "options": ["direct_hit"],
            "window_context": {
                "target_faction": "x", "system_id": "27", "unit_type": "war_sun", "unit_types": ["war_sun", "dreadnought"],
            },
        },
    )
    opts = build_closed_options(eng.state, dh)
    assert opts is not None
    types = sorted(o.action.params["unit_type"] for o in opts if isinstance(o.action, PlayReactiveAction) and o.action.play)
    assert types == ["dreadnought", "war_sun"]


def test_space_cannon_hit_prompt_does_not_assume_active_player() -> None:
    eng, dec = _action_phase_engine()
    defender = next(f for f in eng.state.players if f != dec.player_id)
    home = next(sid for sid, s in eng.state.systems.items() if defender in s.space_units)
    sc = PendingDecision(
        decision_id="d_sc",
        player_id=defender,
        kind="combat_assign_hits",
        context={"source": "space_cannon", "system_id": home, "hits": 1, "non_fighter_only": False},
    )
    opts = build_closed_options(eng.state, sc)
    assert opts
    blocks = ThreeBlockPromptBuilder(defender, eng.state).build_blocks(eng.state, sc)
    assert "Space Cannon" in blocks.dynamic_prompt and "you may not be the active player" in blocks.dynamic_prompt
