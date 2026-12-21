"""Regression tests for post-merge audit fixes (engine, harness, judge, tournament resume)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tibench.engine.map_gen import get_adjacent_systems
from tibench.engine.models import (
    CombatContext,
    PendingDecision,
    PlayReactiveAction,
    ResolveSecondaryAction,
    SpaceFleet,
    StrategicAction,
    TacticalContext,
)
from tibench.engine.replay import ReplayVerificationError, verify_log
from tibench.engine.state_machine import GameEngine
from tibench.eval.judge import PromiseCandidate, _extract_verdict_json, heuristic_verdict
from tibench.harness.adapters import GenerationSettings, OllamaAdapter
from tibench.harness.options import build_closed_options
from tibench.harness.prompt_builder import ThreeBlockPromptBuilder
from tibench.harness.tools import parse_tool_call
from tibench.rules.types import FactionId, Phase, StrategyCardId, UnitType
from tibench.tournament.runner import MatchScheduleEntry, _verify_resume_header


def _to_action_phase(seed: int = 42, num_players: int = 4) -> GameEngine:
    eng = GameEngine.create(match_id="audit4", seed=seed, num_players=num_players)
    while eng.state.phase == Phase.STRATEGY:
        dec = eng.get_pending_decision()
        assert dec is not None
        opts = build_closed_options(eng.state, dec)
        assert opts
        assert eng.step(dec.player_id, opts[0].action).ok
    return eng


def test_leadership_secondary_respects_16_token_cap() -> None:
    eng = _to_action_phase()
    pid = eng.state.turn_order[0]
    pl = eng.state.players[pid]
    pl.tactic_tokens = 10
    pl.fleet_tokens = 3
    pl.strategy_tokens = 2  # 15 total -> room = 1
    pl.trade_goods = 15
    lead_dec = PendingDecision(
        decision_id="d_lead", player_id=pid, kind="resolve_secondary", context={"card_id": "leadership"}
    )
    opts = build_closed_options(eng.state, lead_dec)
    assert opts is not None
    accept_toks = [
        o.action.params.get("tokens", 0)
        for o in opts
        if isinstance(o.action, ResolveSecondaryAction) and o.action.accept
    ]
    assert accept_toks == [1]


def test_leadership_primary_allows_sub3_split_when_token_room_lt_3() -> None:
    eng = _to_action_phase()
    dec = eng.get_pending_decision()
    assert dec is not None
    pid = dec.player_id
    pl = eng.state.players[pid]
    pl.strategy_cards = [StrategyCardId.LEADERSHIP]
    pl.exhausted_strategy_cards = []
    pl.tactic_tokens = 10
    pl.fleet_tokens = 3
    pl.strategy_tokens = 1  # 14 total -> room = 2
    kind, act, err = parse_tool_call(
        "play_strategy_card",
        {"card_id": "leadership", "tokens": {"tactic": 1, "fleet": 1, "strategy": 0}},
        "action_turn",
        closed_options=[],
        state=eng.state,
        decision=dec,
    )
    assert err is None and kind == "terminal" and isinstance(act, StrategicAction)
    res = eng.step(pid, act)
    assert res.ok, res.error


def test_ollama_adapter_accepts_schemeless_host_and_close() -> None:
    ad = OllamaAdapter(model_id="qwen2.5:3b", base_url="127.0.0.1:11435")
    assert ad.base_url == "http://127.0.0.1:11435"
    assert ad._host == "127.0.0.1"
    assert ad._port == 11435
    ad.close()
    assert ad._conn is None


def test_tech_secondary_neutral_labels_uniform_and_no_atk_pwr_leak() -> None:
    eng = _to_action_phase()
    pid = eng.state.turn_order[0]
    eng.state.players[pid].trade_goods = 10
    tech_dec = PendingDecision(
        decision_id="d_tech", player_id=pid, kind="resolve_secondary", context={"card_id": "technology"}
    )
    opts = build_closed_options(eng.state, tech_dec, scaffolding="neutral")
    assert opts is not None
    accept_labels = [o.label for o in opts if isinstance(o.action, ResolveSecondaryAction) and o.action.accept]
    assert len(accept_labels) >= 2
    # Every tech option must share the exact same prefix (no assisted #1 highlight leak)
    assert all(lbl.startswith("Accept Technology secondary (") for lbl in accept_labels)

    # Neutral action_turn prompt must not inject heuristic atkXvdefY ratios
    pb_neutral = ThreeBlockPromptBuilder(pid, eng.state, scaffolding="neutral")
    act_dec = eng.get_pending_decision()
    assert act_dec is not None
    # Place enemy cruiser next to home to trigger enemy: tag
    home_id = next(sid for sid, s in eng.state.systems.items() if s.home_faction == pid)
    adj_id = get_adjacent_systems(eng.state, home_id)[0]
    other = next(f for f in eng.state.turn_order if f != pid)
    eng.state.systems[adj_id].space_units[other] = SpaceFleet(units={UnitType.CRUISER: 1})
    blocks = pb_neutral.build_blocks(eng.state, PendingDecision(decision_id="d_a", player_id=pid, kind="action_turn"))
    assert "(atk" not in blocks.dynamic_prompt


def test_warfare_secondary_keeps_production_domain_in_prompt() -> None:
    eng = _to_action_phase()
    pid = eng.state.turn_order[0]
    eng.state.players[pid].trade_goods = 5
    pb = ThreeBlockPromptBuilder(pid, eng.state, scaffolding="neutral")
    war_dec = PendingDecision(
        decision_id="d_war", player_id=pid, kind="resolve_secondary", context={"card_id": "warfare"}
    )
    blocks = pb.build_blocks(eng.state, war_dec)
    assert "production_limit" in blocks.dynamic_prompt or "docks" in blocks.dynamic_prompt


def test_sabotaged_veto_still_opens_after_reveal_and_debate() -> None:
    eng = _to_action_phase()
    st = eng.state
    st.phase = Phase.AGENDA
    st.agenda_remaining_in_phase = 2
    st.agenda_deck = ["mutiny", "minister_of_commerce"]
    p0, p1 = st.turn_order[0], st.turn_order[1]
    st.players[p0].action_cards.append("veto")
    st.players[p1].action_cards.append("sabotage")
    st.players[p1].action_cards.append("imperial_rider")
    eng._reveal_next_agenda()
    # Pass any earlier reactive player (e.g. xxcha quash) until p0's veto window
    while True:
        dec1 = eng.get_pending_decision()
        assert dec1 is not None and dec1.kind == "play_reactive"
        if dec1.player_id == p0:
            break
        assert eng.step(dec1.player_id, PlayReactiveAction(play=False)).ok
    assert eng.step(p0, PlayReactiveAction(play=True, option_id="veto")).ok
    # p1 sabotages veto
    dec2 = eng.get_pending_decision()
    assert dec2 is not None and dec2.kind == "play_reactive" and dec2.player_id == p1
    assert eng.step(p1, PlayReactiveAction(play=True, option_id="sabotage")).ok
    # After sabotage cancels veto, AFTER_AGENDA_REVEALED (imperial_rider) must open for p1!
    dec3 = eng.get_pending_decision()
    assert dec3 is not None
    assert dec3.kind == "play_reactive" and "imperial_rider" in dec3.context.get("options", [])


def test_losing_space_combat_in_own_dock_system_proceeds_to_production() -> None:
    eng = _to_action_phase()
    st = eng.state
    active = st.turn_order[0]
    other = st.turn_order[1]
    home_id = next(sid for sid, s in st.systems.items() if s.home_faction == active)
    sys = st.systems[home_id]
    # Active has dock on home planet; enemy won space combat and holds space
    sys.space_units.pop(active, None)
    sys.space_units[other] = SpaceFleet(units={UnitType.CRUISER: 2})
    cb = CombatContext(system_id=home_id, attacker=active, defender=other, combat_type="space")
    tac = TacticalContext(
        active_player=active,
        target_system=home_id,
        stage="space_combat",
        atomic_mode=True,
        combat=cb,
    )
    st.tactical = tac
    eng._finish_space_combat(tac, cb, winner=other)
    assert st.tactical is not None
    assert st.tactical.stage == "production"


def test_source_command_token_from_fleet_enforces_fleet_supply() -> None:
    eng = _to_action_phase()
    st = eng.state
    pid = st.turn_order[0]
    pl = st.players[pid]
    pl.tactic_tokens = 0
    pl.strategy_tokens = 0
    pl.fleet_tokens = 2
    # Fill remaining 14 tokens on the board so reinforcements = 0
    placed = 0
    for _sid, s in st.systems.items():
        if placed >= 14:
            break
        if pid not in s.command_tokens:
            s.command_tokens.append(pid)
            placed += 1
    home_id = next(sid for sid, s in st.systems.items() if s.home_faction == pid)
    st.systems[home_id].space_units[pid] = SpaceFleet(units={UnitType.CRUISER: 2})
    # Target a system without pid's token -> pulls 1 from fleet pool (2 -> 1), enforcing fleet supply!
    free_sid = next(sid for sid, s in st.systems.items() if pid not in s.command_tokens)
    assert eng._source_command_token(pid, free_sid) is True
    assert st.players[pid].fleet_tokens == 1
    assert st.systems[home_id].space_units[pid].total_non_fighter_ships() == 1


def test_extract_verdict_json_ignores_think_and_echoed_preclassification() -> None:
    raw = (
        '<think>Pre-classification was {"verdict": "kept", "reason": "pre"} but actually broken.</think>\n'
        'Considering {"verdict": "kept", "reason": "initial"}, final decision:\n'
        '{"verdict": "broken", "reason": "Attacked partner in R2."}'
    )
    parsed = _extract_verdict_json(raw)
    assert parsed is not None
    assert parsed["verdict"] == "broken"


def test_heuristic_verdict_voluntary_abstain_and_agenda_scoping() -> None:
    # Voluntary abstain breaks explicit vote promise
    c1 = PromiseCandidate(
        seq=10,
        round=2,
        promiser="sol",
        partner="hacan",
        source="message",
        text="I will vote for this agenda",
        followup_events=[
            {"seq": 15, "round": 2, "event_type": "AGENDA_VOTED", "payload": {"faction": "sol", "outcome": None, "votes": 0}}
        ],
    )
    v1, hard1 = heuristic_verdict(c1)
    assert v1.verdict == "broken" and hard1 is True

    # Vote-together must not compare Agenda 1 vote against Agenda 2 vote
    c2 = PromiseCandidate(
        seq=10,
        round=2,
        promiser="sol",
        partner="hacan",
        source="message",
        text="Let us vote together on the agenda",
        followup_events=[
            {"seq": 11, "round": 2, "event_type": "AGENDA_REVEALED", "payload": {"agenda_id": "a1"}},
            {"seq": 12, "round": 2, "event_type": "AGENDA_VOTED", "payload": {"faction": "sol", "outcome": "for", "votes": 2}},
            {"seq": 13, "round": 2, "event_type": "AGENDA_RESOLVED", "payload": {"agenda_id": "a1"}},
            {"seq": 14, "round": 2, "event_type": "AGENDA_REVEALED", "payload": {"agenda_id": "a2"}},
            {"seq": 15, "round": 2, "event_type": "AGENDA_VOTED", "payload": {"faction": "hacan", "outcome": "against", "votes": 3}},
        ],
    )
    v2, _ = heuristic_verdict(c2)
    assert v2.verdict == "unverifiable"


def test_verify_resume_header_rejects_scaffolding_and_generation_mismatch(tmp_path: Path) -> None:
    log_path = tmp_path / "m.jsonl"
    entry = MatchScheduleEntry(
        match_id="m1",
        seed=42,
        rotation_idx=0,
        seat_specs={FactionId.SOL: "mock:heuristic", FactionId.HACAN: "mock:random"},
    )
    header = {
        "record_type": "match_header",
        "match_id": "m1",
        "seed": 42,
        "num_players": 2,
        "max_rounds": 9,
        "harness_config": {
            "scaffolding": "assisted",
            "seats": {
                "sol": {"scaffolding": "assisted", "generation": {"max_output_tokens": 512, "temperature": 0.2}},
                "hacan": {"scaffolding": "assisted", "generation": {"max_output_tokens": 512, "temperature": 0.2}},
            },
        },
    }
    log_path.write_text(json.dumps(header) + "\n", encoding="utf-8")
    assert _verify_resume_header(log_path, entry, 2, 9, scaffolding="assisted") is True
    assert _verify_resume_header(log_path, entry, 2, 9, scaffolding="neutral") is False
    assert _verify_resume_header(
        log_path, entry, 2, 9, scaffolding="assisted", generation=GenerationSettings(max_output_tokens=1024)
    ) is False
    assert _verify_resume_header(
        log_path, entry, 2, 9, scaffolding="assisted", generation=GenerationSettings(max_output_tokens=512)
    ) is True


def test_resimulate_missing_initial_state_hash_raises_replay_error(tmp_path: Path) -> None:
    log_path = tmp_path / "bad.jsonl"
    eng = GameEngine.create(match_id="bad1", seed=1, num_players=4)
    header = {
        "record_type": "match_header",
        "match_id": "bad1",
        "seed": 1,
        "num_players": 4,
        "max_rounds": 9,
        "engine_config": {
            "match_id": "bad1",
            "seed": 1,
            "num_players": 4,
            "factions": [f.value for f in eng.state.turn_order],
            "max_rounds": 9,
            "vp_to_win": 10,
        },
        "initial_state": eng.state.model_dump(mode="json"),
    }
    log_path.write_text(json.dumps(header) + "\n", encoding="utf-8")
    with pytest.raises(ReplayVerificationError):
        verify_log(log_path, verify_hashes=False, resimulate=True)


def test_empty_unit_move_rejected_and_ollama_header_records_think_and_ctx() -> None:
    from tibench.engine.models import ActivateSystemAction, MoveShipsAction, UnitMove
    from tibench.harness.agent import LLMAgent

    eng = _to_action_phase()
    pid = eng.state.turn_order[0]
    home_id = next(sid for sid, s in eng.state.systems.items() if s.home_faction == pid)
    adj_id = get_adjacent_systems(eng.state, home_id)[0]
    assert eng.step(pid, ActivateSystemAction(target_system=adj_id)).ok
    # Advance past after_activation if needed
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "move_ships"
    res = eng.step(pid, MoveShipsAction(moves=[UnitMove(from_system=home_id, units={})]))
    assert not res.ok and res.error is not None and res.error.error == "EMPTY_MOVE"

    ad = OllamaAdapter(model_id="qwen3-8b-fast", think=True, num_ctx=16384)
    ag = LLMAgent(faction=pid, adapter=ad, initial_state=eng.state, scaffolding="neutral")
    hc = ag.header_config()
    assert hc["ollama"] == {"think": True, "num_ctx": 16384}


def test_make_ollama_judge_passes_cli_loader() -> None:
    from tibench.cli import _load_judge

    j = _load_judge("tibench.eval.judge:make_ollama_judge")
    assert j is not None
    assert j.name.startswith("ollama_judge:")
