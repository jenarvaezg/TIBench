"""Regression tests for the engine audit fixes (one focused scenario per bug)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import tibench.engine.state_machine as sm
from tibench.bots.base import safe_fallback_action
from tibench.engine import GameEngine
from tibench.engine.legal_domain import compute_production_domain
from tibench.engine.map_gen import get_adjacent_systems
from tibench.engine.models import (
    ActivateSystemAction,
    CombatContext,
    CombatDecisionAction,
    ComponentAction,
    EndNegotiationAction,
    HitAssignment,
    PlayReactiveAction,
    ProduceUnitsAction,
    ResolveSecondaryAction,
    SelectStrategyCardAction,
    SpaceFleet,
    StrategicAction,
    TacticalAction,
    TacticalContext,
    UnitBuild,
    UnitMove,
    VoteAgendaAction,
)
from tibench.engine.player_view import build_player_view
from tibench.rules.factions import FACTIONS
from tibench.rules.types import FactionId, Phase, StrategyCardId, UnitType

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_action_phase(seed: int = 3, players: int = 4) -> GameEngine:
    eng = GameEngine.create(f"audit_{seed}", seed=seed, num_players=players)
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
    return eng


def _active(eng: GameEngine) -> FactionId:
    dec = eng.get_pending_decision()
    assert dec is not None
    return dec.player_id


def _clear_board(eng: GameEngine) -> None:
    for s in eng.state.systems.values():
        s.space_units = {}
        s.command_tokens = []


def _empty_system(eng: GameEngine) -> str:
    st = eng.state
    return next(
        sid
        for sid, s in sorted(st.systems.items())
        if s.kind not in ("home",) and not s.planets and s.anomaly is None and sid != "18_mecatol"
        and sum(1 for a in get_adjacent_systems(st, sid) if st.systems[a].anomaly is None) >= 3
    )


def _home_dock(eng: GameEngine, fid: FactionId) -> tuple[str, str]:
    home = FACTIONS[fid].home_system_id
    dock = next(p for p in eng.state.systems[home].planets if p.unit_count(UnitType.SPACE_DOCK) > 0)
    return home, dock.planet_id


def _set_combat(eng: GameEngine, att: FactionId, dfn: FactionId, sid: str, **cb_kwargs: Any) -> None:
    cb = CombatContext(
        system_id=sid,
        attacker=att,
        defender=dfn,
        combat_type="space",
        round_num=1,
        afb_done=True,
        start_of_round_checked=1,
        round_rolled=True,
        **cb_kwargs,
    )
    eng.state.tactical = TacticalContext(
        active_player=att, target_system=sid, stage="space_combat", combat=cb, combat_occurred=True
    )


def _start_agenda(eng: GameEngine, agenda_id: str) -> None:
    st = eng.state
    st.custodians_claimed = True
    st.phase = Phase.AGENDA
    st.agenda_remaining_in_phase = 1
    st.agenda_deck = [agenda_id]
    eng._reveal_next_agenda()
    while (d := eng.get_pending_decision()) is not None and d.kind in ("play_reactive", "negotiation_window"):
        act = PlayReactiveAction(play=False) if d.kind == "play_reactive" else EndNegotiationAction()
        assert eng.step(d.player_id, act).ok


# ---------------------------------------------------------------------------
# 1. Macro tactical_action validates `produce` up-front
# ---------------------------------------------------------------------------


def test_macro_tactical_rejects_illegal_produce_without_spending_token() -> None:
    eng = _to_action_phase()
    a = _active(eng)
    home, dock = _home_dock(eng, a)
    eng.state.players[a].trade_goods = 20
    tactic_before = eng.state.players[a].tactic_tokens

    res = eng.step(a, TacticalAction(target_system=home, produce=[UnitBuild(planet_id=dock, units={UnitType.DREADNOUGHT: 100})]))
    assert not res.ok and res.error is not None
    assert res.error.error == "PRODUCTION_LIMIT_EXCEEDED"
    assert res.events == []
    assert eng.state.players[a].tactic_tokens == tactic_before
    assert a not in eng.state.systems[home].command_tokens

    # A legal macro build still works
    inf_before = eng.state.systems[home].get_planet(dock).unit_count(UnitType.INFANTRY)  # type: ignore[union-attr]
    ok = eng.step(a, TacticalAction(target_system=home, produce=[UnitBuild(planet_id=dock, units={UnitType.INFANTRY: 1})]))
    assert ok.ok
    assert eng.state.systems[home].get_planet(dock).unit_count(UnitType.INFANTRY) == inf_before + 1  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# 2. Production capacity is enforced and exposed in the legal domain
# ---------------------------------------------------------------------------


def test_production_rejects_fighters_beyond_capacity_and_exposes_room() -> None:
    eng = _to_action_phase()
    a = _active(eng)
    home, dock = _home_dock(eng, a)
    st = eng.state
    st.players[a].trade_goods = 20
    st.systems[home].get_planet(dock).resources = 4  # type: ignore[union-attr]  # production limit 6
    st.systems[home].space_units[a] = SpaceFleet(units={UnitType.CRUISER: 1})  # capacity 0, dock supports 3

    dom = compute_production_domain(st, a, home)
    assert dom["remaining_fighter_capacity"] == 3

    tg_before = st.players[a].trade_goods
    res = eng.step(a, TacticalAction(target_system=home, produce=[UnitBuild(planet_id=dock, units={UnitType.FIGHTER: 4})]))
    assert not res.ok and res.error is not None and res.error.error == "INSUFFICIENT_CAPACITY"
    assert st.players[a].trade_goods == tg_before

    # A carrier built in the same production adds its capacity
    res2 = eng.step(
        a,
        TacticalAction(target_system=home, produce=[UnitBuild(planet_id=dock, units={UnitType.FIGHTER: 4, UnitType.CARRIER: 1})]),
    )
    assert res2.ok, res2.error
    assert st.systems[home].space_units[a].count(UnitType.FIGHTER) == 4
    assert not any(e.event_type == "UNITS_DESTROYED" for e in res2.events)


def test_atomic_produce_units_rejects_overflow_without_paying() -> None:
    eng = _to_action_phase()
    a = _active(eng)
    home, dock = _home_dock(eng, a)
    st = eng.state
    st.players[a].trade_goods = 20
    st.systems[home].get_planet(dock).resources = 4  # type: ignore[union-attr]
    st.systems[home].space_units[a] = SpaceFleet(units={UnitType.CRUISER: 1})
    assert eng.step(a, ActivateSystemAction(target_system=home)).ok
    dec = eng.get_pending_decision()
    while dec is not None and dec.kind != "produce_units":
        assert eng.step(dec.player_id, safe_fallback_action(st, dec)).ok
        dec = eng.get_pending_decision()
    assert dec is not None and dec.context["remaining_fighter_capacity"] == 3
    tg_before = st.players[a].trade_goods
    res = eng.step(a, ProduceUnitsAction(builds=[UnitBuild(planet_id=dock, units={UnitType.FIGHTER: 6})], spend_trade_goods=3))
    assert not res.ok and res.error is not None and res.error.error == "INSUFFICIENT_CAPACITY"
    assert st.players[a].trade_goods == tg_before


# ---------------------------------------------------------------------------
# 3. Invalid strategy / component params are errors, not silent defaults
# ---------------------------------------------------------------------------


def test_invalid_strategy_and_component_params_are_rejected_without_state_change() -> None:
    eng = _to_action_phase()
    a = _active(eng)
    pl = eng.state.players[a]
    pl.strategy_cards = [StrategyCardId.TECHNOLOGY, StrategyCardId.CONSTRUCTION]
    pl.exhausted_strategy_cards = []
    techs_before = list(pl.technologies)

    res = eng.step(a, StrategicAction(card_id=StrategyCardId.TECHNOLOGY, params={"tech_id": "warp_drive_9000"}))
    assert not res.ok and res.error is not None and res.error.error == "INVALID_PARAMS"
    assert StrategyCardId.TECHNOLOGY not in pl.exhausted_strategy_cards
    assert pl.technologies == techs_before

    foreign = next(p.planet_id for s in eng.state.systems.values() for p in s.planets if p.owner not in (None, a))
    res = eng.step(a, StrategicAction(card_id=StrategyCardId.CONSTRUCTION, params={"planet_id": foreign, "structure": "pds"}))
    assert not res.ok and res.error is not None and res.error.error == "INVALID_PARAMS"
    assert StrategyCardId.CONSTRUCTION not in pl.exhausted_strategy_cards

    some_sid = next(sid for sid in sorted(eng.state.systems) if eng.state.systems[sid].kind != "home")
    eng.state.systems[some_sid].command_tokens.append(a)
    pl.action_cards = ["unexpected_action"]
    res = eng.step(a, ComponentAction(component_id="unexpected_action", params={"system_id": "nowhere"}))
    assert not res.ok and res.error is not None and res.error.error == "INVALID_PARAMS"
    assert pl.action_cards == ["unexpected_action"]
    assert a in eng.state.systems[some_sid].command_tokens

    # Omitted params still resolve with the documented default
    assert eng.step(a, StrategicAction(card_id=StrategyCardId.TECHNOLOGY)).ok
    assert len(pl.technologies) == len(techs_before) + 1


# ---------------------------------------------------------------------------
# 4. Untyped params never crash engine.step
# ---------------------------------------------------------------------------


def test_untyped_params_return_validation_errors() -> None:
    eng = _to_action_phase()
    a = _active(eng)
    pl = eng.state.players[a]
    pl.strategy_cards = [StrategyCardId.LEADERSHIP, StrategyCardId.POLITICS]
    pl.exhausted_strategy_cards = []

    res = eng.step(a, StrategicAction(card_id=StrategyCardId.LEADERSHIP, params={"extra_tokens": "two"}))
    assert not res.ok and res.error is not None and res.error.error == "INVALID_PARAMS"
    res = eng.step(a, StrategicAction(card_id=StrategyCardId.POLITICS, params={"new_speaker": ["x"]}))
    assert not res.ok and res.error is not None and res.error.error == "INVALID_PARAMS"
    assert pl.exhausted_strategy_cards == []

    # Leadership secondary with a non-integer token count
    for other in eng.state.players.values():
        other.trade_goods = 10
    assert eng.step(a, StrategicAction(card_id=StrategyCardId.LEADERSHIP)).ok
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "resolve_secondary"
    res = eng.step(dec.player_id, ResolveSecondaryAction(card_id=StrategyCardId.LEADERSHIP, accept=True, params={"tokens": "x"}))
    assert not res.ok and res.error is not None and res.error.error == "INVALID_PARAMS"
    assert eng.step(dec.player_id, ResolveSecondaryAction(card_id=StrategyCardId.LEADERSHIP, accept=True, params={"tokens": "1"})).ok


def test_bribery_with_non_integer_trade_goods_is_rejected() -> None:
    eng = GameEngine.create("audit_bribery", seed=66, num_players=4)
    st = eng.state
    for p in st.players.values():
        p.action_cards = []
    st.players[FactionId.HACAN].action_cards = ["bribery"]
    st.players[FactionId.HACAN].trade_goods = 4
    _start_agenda(eng, "mutiny")
    while (d := eng.get_pending_decision()) is not None and d.kind == "vote_agenda":
        ready = [p.planet_id for s in st.systems.values() for p in s.planets if p.owner == d.player_id and not p.exhausted and p.influence > 0]
        assert eng.step(d.player_id, VoteAgendaAction(outcome="for", exhausted_planets=ready[:1])).ok
    d = eng.get_pending_decision()
    assert d is not None and d.kind == "play_reactive" and d.player_id == FactionId.HACAN
    res = eng.step(FactionId.HACAN, PlayReactiveAction(play=True, option_id="bribery", params={"trade_goods": "lots"}))
    assert not res.ok and res.error is not None and res.error.error == "INVALID_PARAMS"
    assert st.players[FactionId.HACAN].trade_goods == 4


# ---------------------------------------------------------------------------
# 5. Duranium Armor: once per round, counted per unit
# ---------------------------------------------------------------------------


def test_duranium_repairs_a_different_damaged_unit_of_a_type_that_sustained() -> None:
    eng = _to_action_phase()
    a = _active(eng)
    d = next(f for f in eng.state.players if f != a)
    _clear_board(eng)
    sid = _empty_system(eng)
    eng.state.players[a].technologies.append("duranium_armor")
    # Two damaged dreadnoughts: one was damaged before this round, one sustained this round
    eng.state.systems[sid].space_units[a] = SpaceFleet(units={UnitType.DREADNOUGHT: 2}, damaged={UnitType.DREADNOUGHT: 2})
    eng.state.systems[sid].space_units[d] = SpaceFleet(units={UnitType.DESTROYER: 1})
    _set_combat(eng, a, d, sid, sustained_this_round={a: [UnitType.DREADNOUGHT]})

    eng._pending_events.clear()
    eng._advance_tactical()
    first_round = []
    for e in eng._pending_events:
        if e.event_type == "COMBAT_ROUND_RESOLVED":
            break
        first_round.append(e)
    repairs = [e for e in first_round if e.event_type == "UNITS_REPAIRED" and e.payload["faction"] == a.value]
    assert len(repairs) == 1


def test_duranium_repairs_only_once_per_round_across_retreat_decisions() -> None:
    eng = _to_action_phase()
    a = _active(eng)
    d = next(f for f in eng.state.players if f != a)
    _clear_board(eng)
    st = eng.state
    sid = _empty_system(eng)
    adj = [x for x in get_adjacent_systems(st, sid) if st.systems[x].anomaly is None]
    src, d_ret, a_ret = adj[0], adj[1], adj[2]
    st.players[a].technologies.append("duranium_armor")
    st.players[a].fleet_tokens = 10
    st.players[d].fleet_tokens = 10
    st.systems[src].space_units[a] = SpaceFleet(
        units={UnitType.DREADNOUGHT: 3, UnitType.CRUISER: 5}, damaged={UnitType.DREADNOUGHT: 3}
    )
    st.systems[sid].space_units[d] = SpaceFleet(units={UnitType.DREADNOUGHT: 5})
    st.systems[d_ret].space_units[d] = SpaceFleet(units={UnitType.CARRIER: 1})  # retreat option for defender
    st.systems[a_ret].space_units[a] = SpaceFleet(units={UnitType.CARRIER: 1})  # retreat option for attacker

    events = []
    events += eng.step(a, ActivateSystemAction(target_system=sid)).events
    for _ in range(200):
        dec = eng.get_pending_decision()
        assert dec is not None
        if dec.kind == "action_turn":
            break
        if dec.kind == "move_ships":
            act: Any = sm.MoveShipsAction(moves=[UnitMove(from_system=src, units={UnitType.DREADNOUGHT: 3, UnitType.CRUISER: 5})])
        elif dec.kind == "combat_retreat":
            act = CombatDecisionAction(retreat_to=None)
        else:
            act = safe_fallback_action(st, dec)
        r = eng.step(dec.player_id, act)
        assert r.ok, r.error
        events += r.events

    per_round: dict[int, int] = {}
    rnd = 0
    for e in events:
        if e.event_type == "COMBAT_ROUND_RESOLVED":
            rnd = e.payload["round_num"]
        if e.event_type == "UNITS_REPAIRED" and e.payload["faction"] == a.value:
            per_round[rnd] = per_round.get(rnd, 0) + 1
    assert per_round, "expected at least one Duranium repair"
    assert all(v == 1 for v in per_round.values()), per_round


# ---------------------------------------------------------------------------
# 6/7. Out-of-combat agenda effects keep the board legal
# ---------------------------------------------------------------------------


def _resolve_agenda_directly(eng: GameEngine, agenda_id: str, votes: dict[str, int]) -> list[Any]:
    st = eng.state
    st.phase = Phase.AGENDA
    st.current_agenda_id = agenda_id
    st.agenda_votes = dict(votes)
    st.agenda_player_votes = {}
    st.agenda_riders = {}
    eng._pending_events.clear()
    eng._resolve_current_agenda()
    return list(eng._pending_events)


def test_arms_reduction_against_does_not_place_cruiser_next_to_enemy_ships() -> None:
    eng = _to_action_phase()
    fids = list(eng.state.players)
    victim, enemy = fids[0], fids[1]
    home = FACTIONS[victim].home_system_id
    eng.state.systems[home].space_units[enemy] = SpaceFleet(units={UnitType.DESTROYER: 1})
    for f in fids:
        eng.state.players[f].fleet_tokens = 6  # room in fleet supply, so only the enemy presence matters
    cruisers_before = eng.state.systems[home].space_units[victim].count(UnitType.CRUISER) if victim in eng.state.systems[home].space_units else 0

    evs = _resolve_agenda_directly(eng, "arms_reduction", {"against": 3})
    produced_for = {e.payload["faction"] for e in evs if e.event_type == "UNITS_PRODUCED"}
    assert victim.value not in produced_for
    assert produced_for  # other players without enemies in their home still get the cruiser
    fl = eng.state.systems[home].space_units.get(victim)
    assert (fl.count(UnitType.CRUISER) if fl else 0) == cruisers_before


def test_colonial_redistribution_enforces_capacity_after_losing_space_dock() -> None:
    eng = _to_action_phase()
    st = eng.state
    fids = list(st.players)
    loser = fids[0]
    sys_id, planet = next(
        (sid, p) for sid, s in sorted(st.systems.items()) if s.kind != "home" and s.planets for p in s.planets
        if p.planet_id != "mecatol_rex"
    )
    planet.owner = loser
    planet.units = {UnitType.SPACE_DOCK: 1, UnitType.INFANTRY: 1}
    st.systems[sys_id].space_units = {loser: SpaceFleet(units={UnitType.FIGHTER: 3})}
    st.players[loser].vp = 5  # not the lowest -> not the recipient

    _resolve_agenda_directly(eng, "colonial_redistribution", {planet.planet_id: 3})
    assert planet.owner != loser
    fl = st.systems[sys_id].space_units.get(loser)
    assert fl is None or fl.count(UnitType.FIGHTER) == 0


# ---------------------------------------------------------------------------
# 8. Graviton Laser System is tracked per shooter
# ---------------------------------------------------------------------------


def test_graviton_laser_only_constrains_its_owners_hits(monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _to_action_phase()
    a = _active(eng)
    others = [f for f in eng.state.players if f != a]
    gls_owner, plain = others[0], others[1]
    _clear_board(eng)
    sid = _empty_system(eng)
    eng.state.systems[sid].space_units[a] = SpaceFleet(
        units={UnitType.DREADNOUGHT: 1, UnitType.CARRIER: 1, UnitType.FIGHTER: 2}
    )

    def fake_roll(_rng: Any, _state: Any, shooter: FactionId, _target: FactionId, _sid: str) -> tuple[list[dict[str, Any]], int, bool]:
        if shooter == gls_owner:
            return [{"unit": "pds", "roll": 10, "target": 6, "mod": 0, "hit": True}], 1, True
        if shooter == plain:
            return [{"unit": "pds", "roll": 10, "target": 6, "mod": 0, "hit": True}], 1, False
        return [], 0, False

    monkeypatch.setattr(sm, "roll_space_cannon_against", fake_roll)
    eng.state.tactical = TacticalContext(active_player=a, target_system=sid, stage="space_cannon_offense")
    eng._advance_tactical()

    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "combat_assign_hits"
    assert dec.context["hits"] == 1 and dec.context["non_fighter_only"] is True
    assert eng.step(a, CombatDecisionAction(assign_hits=[HitAssignment(unit_type=UnitType.DREADNOUGHT, action="sustain")])).ok

    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "combat_assign_hits"
    assert dec.context["hits"] == 1 and dec.context["non_fighter_only"] is False
    # The non-GLS hit may legally go to a fighter
    assert eng.step(a, CombatDecisionAction(assign_hits=[HitAssignment(unit_type=UnitType.FIGHTER)])).ok
    fl = eng.state.systems[sid].space_units[a]
    assert fl.count(UnitType.FIGHTER) == 1 and fl.count(UnitType.DREADNOUGHT) == 1


# ---------------------------------------------------------------------------
# 9. Sabotage windows for Shields Holding, Imperial Rider, macro Flank Speed
# ---------------------------------------------------------------------------


def _shields_setup() -> tuple[GameEngine, FactionId, FactionId]:
    eng = _to_action_phase()
    a = _active(eng)
    others = [f for f in eng.state.players if f != a]
    d, saboteur = others[0], others[1]
    _clear_board(eng)
    sid = _empty_system(eng)
    eng.state.systems[sid].space_units[a] = SpaceFleet(units={UnitType.CRUISER: 4})
    eng.state.systems[sid].space_units[d] = SpaceFleet(units={UnitType.CRUISER: 4})
    eng.state.players[a].action_cards = ["shields_holding"]
    eng.state.players[saboteur].action_cards = ["sabotage"]
    _set_combat(eng, a, d, sid, pending_hits={a: 3})
    return eng, a, saboteur


def test_shields_holding_can_be_sabotaged() -> None:
    eng, a, saboteur = _shields_setup()
    assign = [HitAssignment(unit_type=UnitType.CRUISER, count=1)]
    assert eng.step(a, CombatDecisionAction(assign_hits=assign, use_shields_holding=True)).ok
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive" and dec.player_id == saboteur
    assert eng.step(saboteur, PlayReactiveAction(play=True, option_id="sabotage")).ok
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "combat_assign_hits" and dec.player_id == a
    assert dec.context["hits"] == 3  # Shields Holding was cancelled


def test_shields_holding_resolves_when_not_sabotaged() -> None:
    eng, a, saboteur = _shields_setup()
    assert eng.step(a, CombatDecisionAction(assign_hits=[], use_shields_holding=True)).ok
    dec = eng.get_pending_decision()
    assert dec is not None and dec.player_id == saboteur
    assert eng.step(saboteur, PlayReactiveAction(play=False)).ok
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "combat_assign_hits" and dec.context["hits"] == 1


def test_imperial_rider_can_be_sabotaged() -> None:
    eng = GameEngine.create("audit_rider", seed=66, num_players=4)
    st = eng.state
    for p in st.players.values():
        p.action_cards = []
    fids = list(st.players)
    rider, saboteur = fids[0], fids[1]
    st.players[rider].action_cards = ["imperial_rider"]
    st.players[saboteur].action_cards = ["sabotage"]
    # Reveal without auto-passing reactive windows (the rider window opens right after the reveal).
    st.custodians_claimed = True
    st.phase = Phase.AGENDA
    st.agenda_remaining_in_phase = 1
    st.agenda_deck = ["mutiny"]
    eng._reveal_next_agenda()
    events = []
    seen_sabotage_window = False
    while (d := eng.get_pending_decision()) is not None and st.phase == Phase.AGENDA:
        # Third audit (LRR 8.22): the rider is played in the after-agenda-revealed window, not on a vote turn.
        if d.kind == "vote_agenda":
            act: Any = VoteAgendaAction(outcome=None)
        elif d.kind == "play_reactive" and "imperial_rider" in d.context["options"] and d.player_id == rider:
            act = PlayReactiveAction(play=True, option_id="imperial_rider", params={"outcome": "for"})
        elif d.kind == "play_reactive" and "sabotage" in d.context["options"]:
            seen_sabotage_window = True
            act = PlayReactiveAction(play=True, option_id="sabotage")
        elif d.kind == "play_reactive":
            act = PlayReactiveAction(play=False)
        else:
            act = safe_fallback_action(st, d)
        r = eng.step(d.player_id, act)
        assert r.ok, r.error
        events += r.events
    assert seen_sabotage_window
    assert any(e.event_type == "ACTION_CARD_CANCELLED" and e.payload["card_id"] == "imperial_rider" for e in events)
    assert not any(e.event_type == "AGENDA_RIDER_ADDED" for e in events)
    assert not any(e.event_type == "VP_CHANGED" and e.payload.get("reason") == "imperial_rider" for e in events)


def test_macro_flank_speed_opens_sabotage_window() -> None:
    eng = _to_action_phase()
    a = _active(eng)
    saboteur = next(f for f in eng.state.players if f != a)
    eng.state.players[a].action_cards = ["flank_speed"]
    eng.state.players[saboteur].action_cards = ["sabotage"]
    _clear_board(eng)
    sid = _empty_system(eng)
    assert eng.step(a, TacticalAction(target_system=sid, use_flank_speed=True)).ok
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive" and dec.player_id == saboteur
    assert eng.step(saboteur, PlayReactiveAction(play=True, option_id="sabotage")).ok
    assert eng.state.tactical is None or not eng.state.tactical.flank_speed_active


# ---------------------------------------------------------------------------
# 10. Agenda ties / zero votes: speaker decides, a law never passes by default
# ---------------------------------------------------------------------------


def test_zero_vote_law_does_not_pass_and_tie_follows_speaker() -> None:
    eng = _to_action_phase()
    st = eng.state
    evs = _resolve_agenda_directly(eng, "fleet_regulations", {})
    resolved = next(e for e in evs if e.event_type == "AGENDA_RESOLVED")
    assert resolved.payload["winning_outcome"] == "against"
    assert resolved.payload["enacted_law"] is None
    assert not any(law.agenda_id == "fleet_regulations" for law in st.active_laws)

    # Tie with the speaker voting "for": the speaker's outcome wins
    st.phase = Phase.AGENDA
    st.current_agenda_id = "shared_research"
    other = next(f for f in st.players if f != st.speaker)
    st.agenda_votes = {"for": 3, "against": 3}
    st.agenda_player_votes = {st.speaker: ("for", 3), other: ("against", 3)}
    st.agenda_riders = {}
    eng._pending_events.clear()
    eng._resolve_current_agenda()
    resolved = next(e for e in eng._pending_events if e.event_type == "AGENDA_RESOLVED")
    assert resolved.payload["winning_outcome"] == "for"


# ---------------------------------------------------------------------------
# 11. Message budget matches the SPEC
# ---------------------------------------------------------------------------


def test_message_budget_matches_spec() -> None:
    spec = (Path(__file__).resolve().parents[1] / "docs" / "SPEC.md").read_text(encoding="utf-8")
    assert sm.MAX_MESSAGES_PER_WINDOW == 3
    assert f"Máx. {sm.MAX_MESSAGES_PER_WINDOW} mensajes/jugador/ventana" in spec


# ---------------------------------------------------------------------------
# 12. Face-up Support for the Throne is public
# ---------------------------------------------------------------------------


def test_players_public_shows_face_up_support_for_the_throne() -> None:
    eng = _to_action_phase()
    fids = list(eng.state.players)
    holder, issuer, viewer = fids[0], fids[1], fids[2]
    eng.state.players[holder].support_from = [issuer]
    view = build_player_view(eng.state, viewer, None)
    assert view["players_public"][holder.value]["support_for_the_throne_from"] == [issuer.value]
