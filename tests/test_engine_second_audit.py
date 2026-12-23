"""Regression tests for the second engine audit (one focused scenario per bug)."""

from __future__ import annotations

import copy
from typing import Any

import pytest

import tibench.engine.state_machine as sm
from tibench.engine import GameEngine
from tibench.engine.events import apply_event
from tibench.engine.map_gen import get_adjacent_systems
from tibench.engine.models import (
    CombatContext,
    CombatDecisionAction,
    HitAssignment,
    PlayReactiveAction,
    SelectStrategyCardAction,
    SpaceFleet,
    StrategicAction,
    TacticalContext,
)
from tibench.rules.types import FactionId, Phase, StrategyCardId, TechColor, UnitType

SIX = [
    FactionId.SOL,
    FactionId.BARONY,
    FactionId.SARDAKK,
    FactionId.XXCHA,
    FactionId.HACAN,
    FactionId.JOL_NAR,
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _engine(seed: int = 5) -> GameEngine:
    eng = GameEngine.create(f"audit2_{seed}", seed=seed, num_players=6, factions=SIX)
    for pl in eng.state.players.values():
        pl.action_cards = []
    return eng


def _to_action_phase(eng: GameEngine, picks: dict[FactionId, StrategyCardId] | None = None) -> GameEngine:
    picks = picks or {}
    while eng.state.phase == Phase.STRATEGY:
        dec = eng.get_pending_decision()
        assert dec is not None and dec.kind == "select_strategy_card"
        avail = dec.context["available_cards"]
        want = picks.get(dec.player_id)
        reserved = {c.value for f, c in picks.items() if f != dec.player_id}
        free = [c for c in avail if c not in reserved] or avail
        card = want if want is not None and want.value in avail else StrategyCardId(free[0])
        assert eng.step(dec.player_id, SelectStrategyCardAction(card_id=card)).ok
    return eng


def _clear_board(eng: GameEngine) -> None:
    for s in eng.state.systems.values():
        s.space_units = {}
        s.command_tokens = []


def _open_system(eng: GameEngine) -> str:
    st = eng.state
    return next(
        sid
        for sid, s in sorted(st.systems.items())
        if s.kind != "home" and not s.planets and s.anomaly is None and sid != "18_mecatol"
        and sum(1 for a in get_adjacent_systems(st, sid) if st.systems[a].anomaly is None) >= 3
    )


def _clockwise(eng: GameEngine, start: FactionId) -> list[FactionId]:
    return eng._clockwise_from(eng._factions_by_seat(), start)


def _assert_replay_matches(before: Any, eng: GameEngine, events: list[Any]) -> None:
    replayed = copy.deepcopy(before)
    for ev in events:
        apply_event(replayed, ev)
    assert replayed.compute_state_hash() == eng.state.compute_state_hash()


class _FixedRng:
    def __init__(self, value: int) -> None:
        self.value = value

    def randint(self, _a: int, _b: int) -> int:
        return self.value


# ---------------------------------------------------------------------------
# 1. Space Cannon Offense: the active player's units fire too (first), at the defender
# ---------------------------------------------------------------------------


def test_active_player_space_cannon_fires_at_defender() -> None:
    eng = _to_action_phase(_engine())
    _clear_board(eng)
    sid = _open_system(eng)
    xx, dfn = FactionId.XXCHA, FactionId.SARDAKK
    eng.state.systems[sid].space_units[xx] = SpaceFleet(units={UnitType.FLAGSHIP: 1})
    eng.state.systems[sid].space_units[dfn] = SpaceFleet(units={UnitType.CRUISER: 3})
    eng.state.tactical = TacticalContext(active_player=xx, target_system=sid, stage="space_cannon_offense")
    eng._pending_events.clear()
    eng._advance_tactical()
    fired = [e for e in eng._pending_events if e.event_type == "SPACE_CANNON_FIRED"]
    assert fired, "Xxcha flagship (Space Cannon) of the active player must fire"
    assert fired[0].payload["shooter"] == xx.value and fired[0].payload["target"] == dfn.value


def test_space_cannon_order_is_active_then_clockwise(monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _to_action_phase(_engine())
    _clear_board(eng)
    sid = _open_system(eng)
    a = eng.state.turn_order[eng.state.active_player_idx]
    order_seen: list[tuple[FactionId, FactionId]] = []

    def fake_roll(_rng: Any, _state: Any, shooter: FactionId, target: FactionId, _sid: str) -> tuple[list[dict[str, Any]], int, bool]:
        order_seen.append((shooter, target))
        return [{"unit": "pds", "roll": 1, "target": 6, "mod": 0, "hit": False}], 0, False

    monkeypatch.setattr(sm, "roll_space_cannon_against", fake_roll)
    d = _clockwise(eng, a)[2]
    eng.state.systems[sid].space_units[a] = SpaceFleet(units={UnitType.CRUISER: 1})
    eng.state.systems[sid].space_units[d] = SpaceFleet(units={UnitType.CRUISER: 1})
    eng.state.tactical = TacticalContext(active_player=a, target_system=sid, stage="space_cannon_offense")
    eng._advance_tactical()
    assert [s for s, _ in order_seen] == _clockwise(eng, a)
    assert order_seen[0] == (a, d)
    assert all(t == a for s, t in order_seen[1:])


# ---------------------------------------------------------------------------
# 2. Space Cannon hits are resolved per shooter (credit goes to the right shooter)
# ---------------------------------------------------------------------------


def test_space_cannon_credit_stays_with_each_shooter(monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _to_action_phase(_engine())
    _clear_board(eng)
    sid = _open_system(eng)
    a = eng.state.turn_order[eng.state.active_player_idx]
    cw = _clockwise(eng, a)[1:]
    # first clockwise shooter must sort BEFORE the later one (the old code credited the highest-valued shooter)
    pair = next(((x, y) for i, x in enumerate(cw) for y in cw[i + 1 :] if x.value < y.value), None)
    assert pair is not None
    first, later = pair

    def fake_roll(_rng: Any, _state: Any, shooter: FactionId, _t: FactionId, _sid: str) -> tuple[list[dict[str, Any]], int, bool]:
        if shooter in (first, later):
            return [{"unit": "pds", "roll": 10, "target": 6, "mod": 0, "hit": True}], 1, False
        return [], 0, False

    monkeypatch.setattr(sm, "roll_space_cannon_against", fake_roll)
    eng.state.systems[sid].space_units[a] = SpaceFleet(units={UnitType.DESTROYER: 1})
    for f in (first, later):
        eng.state.players[f].secret_objectives = ["turn_their_fleets_to_dust"]
        eng.state.players[f].scored_objectives = []
    eng.state.tactical = TacticalContext(active_player=a, target_system=sid, stage="space_cannon_offense")
    eng._advance_tactical()
    assert "turn_their_fleets_to_dust" in eng.state.players[first].scored_objectives
    assert "turn_their_fleets_to_dust" not in eng.state.players[later].scored_objectives


def test_turn_their_fleets_to_dust_scores_when_fighters_remain_trivial(monkeypatch: pytest.MonkeyPatch) -> None:
    """Issue #18: Graviton / trivial Space Cannon destroying last non-fighter scores even if fighters survive."""
    eng = _to_action_phase(_engine())
    _clear_board(eng)
    # Pick a system with a planet so active player's Space Dock keeps the fighters alive after Carrier dies
    sid = next(s.system_id for s in eng.state.systems.values() if s.planets and s.home_faction is None and s.system_id != "18_mecatol")
    a = eng.state.turn_order[eng.state.active_player_idx]
    shooter = _clockwise(eng, a)[1]
    planet = eng.state.systems[sid].planets[0]
    planet.owner = a
    planet.units = {UnitType.SPACE_DOCK: 1}

    def fake_roll(_rng: Any, _state: Any, s: FactionId, _t: FactionId, _sid: str) -> tuple[list[dict[str, Any]], int, bool]:
        if s == shooter:
            return [{"unit": "pds", "roll": 10, "target": 6, "mod": 0, "hit": True}], 1, True
        return [], 0, False

    monkeypatch.setattr(sm, "roll_space_cannon_against", fake_roll)
    eng.state.systems[sid].space_units[a] = SpaceFleet(units={UnitType.CARRIER: 1, UnitType.FIGHTER: 2})
    eng.state.players[shooter].secret_objectives = ["turn_their_fleets_to_dust"]
    eng.state.players[shooter].scored_objectives = []
    eng.state.tactical = TacticalContext(active_player=a, target_system=sid, stage="space_cannon_offense")
    eng._advance_tactical()
    assert eng.state.systems[sid].has_ships(a)  # fighters still alive via Space Dock capacity
    assert not eng.state.systems[sid].has_non_fighter_ships(a)
    assert "turn_their_fleets_to_dust" in eng.state.players[shooter].scored_objectives


def test_turn_their_fleets_to_dust_scores_when_fighters_remain_manual(monkeypatch: pytest.MonkeyPatch) -> None:
    """Issue #18: manual Space Cannon hit assignment destroying last non-fighter scores even if fighters remain."""
    eng = _to_action_phase(_engine())
    _clear_board(eng)
    sid = next(s.system_id for s in eng.state.systems.values() if s.planets and s.home_faction is None and s.system_id != "18_mecatol")
    a = eng.state.turn_order[eng.state.active_player_idx]
    shooter = _clockwise(eng, a)[1]
    planet = eng.state.systems[sid].planets[0]
    planet.owner = a
    planet.units = {UnitType.SPACE_DOCK: 1}

    def fake_roll(_rng: Any, _state: Any, s: FactionId, _t: FactionId, _sid: str) -> tuple[list[dict[str, Any]], int, bool]:
        if s == shooter:
            return [{"unit": "pds", "roll": 10, "target": 6, "mod": 0, "hit": True}], 1, False
        return [], 0, False

    monkeypatch.setattr(sm, "roll_space_cannon_against", fake_roll)
    eng.state.systems[sid].space_units[a] = SpaceFleet(units={UnitType.CARRIER: 1, UnitType.FIGHTER: 2})
    eng.state.players[shooter].secret_objectives = ["turn_their_fleets_to_dust"]
    eng.state.players[shooter].scored_objectives = []
    eng.state.tactical = TacticalContext(active_player=a, target_system=sid, stage="space_cannon_offense")
    eng._advance_tactical()
    assert eng.state.tactical is not None and a in eng.state.tactical.space_cannon_pending
    res = eng.step(a, CombatDecisionAction(assign_hits=[HitAssignment(unit_type=UnitType.CARRIER, action="destroy", count=1)]))
    assert res.ok, res.error_message
    assert eng.state.systems[sid].has_ships(a)
    assert not eng.state.systems[sid].has_non_fighter_ships(a)
    assert "turn_their_fleets_to_dust" in eng.state.players[shooter].scored_objectives


def test_turn_their_fleets_to_dust_does_not_score_on_fighter_only_fleet(monkeypatch: pytest.MonkeyPatch) -> None:
    """Issue #18: destroying fighters when the target had no non-fighter ships must not score the secret."""
    eng = _to_action_phase(_engine())
    _clear_board(eng)
    sid = next(s.system_id for s in eng.state.systems.values() if s.planets and s.home_faction is None and s.system_id != "18_mecatol")
    a = eng.state.turn_order[eng.state.active_player_idx]
    shooter = _clockwise(eng, a)[1]
    planet = eng.state.systems[sid].planets[0]
    planet.owner = a
    planet.units = {UnitType.SPACE_DOCK: 1}

    def fake_roll(_rng: Any, _state: Any, s: FactionId, _t: FactionId, _sid: str) -> tuple[list[dict[str, Any]], int, bool]:
        if s == shooter:
            return [
                {"unit": "pds", "roll": 10, "target": 6, "mod": 0, "hit": True},
                {"unit": "pds", "roll": 10, "target": 6, "mod": 0, "hit": True},
            ], 2, False
        return [], 0, False

    monkeypatch.setattr(sm, "roll_space_cannon_against", fake_roll)
    eng.state.systems[sid].space_units[a] = SpaceFleet(units={UnitType.FIGHTER: 2})
    eng.state.players[shooter].secret_objectives = ["turn_their_fleets_to_dust"]
    eng.state.players[shooter].scored_objectives = []
    eng.state.tactical = TacticalContext(active_player=a, target_system=sid, stage="space_cannon_offense")
    eng._advance_tactical()
    assert not eng.state.systems[sid].has_ships(a)
    assert "turn_their_fleets_to_dust" not in eng.state.players[shooter].scored_objectives


# ---------------------------------------------------------------------------
# 3. Tech specialty planets used to skip a prerequisite are exhausted (event-sourced)
# ---------------------------------------------------------------------------


def test_tech_specialty_planet_is_exhausted_when_used() -> None:
    eng = _to_action_phase(_engine(seed=3), {FactionId.SOL: StrategyCardId.TECHNOLOGY})
    st = eng.state
    holder = next(f for f, p in st.players.items() if StrategyCardId.TECHNOLOGY in p.strategy_cards)
    pl = st.players[holder]
    planet = next(p for s in st.systems.values() for p in s.planets if p.tech_specialty == TechColor.BLUE)
    planet.owner = holder
    planet.exhausted = False
    pl.technologies = [t for t in pl.technologies if t not in ("antimass_deflectors", "gravity_drive")]
    for s in st.systems.values():
        for p in s.planets:
            if p.owner == holder and p.tech_specialty == TechColor.BLUE and p.planet_id != planet.planet_id:
                p.exhausted = True
    st.active_player_idx = st.turn_order.index(holder)
    before = copy.deepcopy(st)
    r = eng.step(holder, StrategicAction(card_id=StrategyCardId.TECHNOLOGY, params={"tech_id": "gravity_drive"}))
    assert r.ok, r.error
    assert "gravity_drive" in pl.technologies
    assert st.find_planet(planet.planet_id)[1].exhausted  # type: ignore[index]
    ev = next(e for e in r.events if e.event_type == "TECH_RESEARCHED")
    assert ev.payload["specialty_planets"] == [planet.planet_id]
    _assert_replay_matches(before, eng, r.events)


# ---------------------------------------------------------------------------
# 4/5. Reactive windows: several options per player; Skilled Retreat keeps the other side's options
# ---------------------------------------------------------------------------


def _start_of_round_setup(eng: GameEngine, att: FactionId, dfn: FactionId) -> str:
    _clear_board(eng)
    sid = _open_system(eng)
    eng.state.systems[sid].space_units[att] = SpaceFleet(units={UnitType.CRUISER: 2})
    eng.state.systems[sid].space_units[dfn] = SpaceFleet(units={UnitType.CRUISER: 2})
    cb = CombatContext(system_id=sid, attacker=att, defender=dfn, combat_type="space", round_num=1, afb_done=True)
    eng.state.tactical = TacticalContext(
        active_player=att, target_system=sid, stage="space_combat", combat=cb, combat_occurred=True
    )
    eng._advance_tactical()
    return sid


def test_player_can_use_two_start_of_round_options() -> None:
    eng = _to_action_phase(_engine())
    att, dfn = FactionId.BARONY, FactionId.SARDAKK
    eng.state.players[att].trade_goods = 5
    eng.state.players[att].action_cards = ["morale_boost"]
    _start_of_round_setup(eng, att, dfn)
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive" and dec.player_id == att
    assert set(dec.context["options"]) == {"morale_boost", "munitions_reserves"}
    r1 = eng.step(att, PlayReactiveAction(play=True, option_id="munitions_reserves"))
    assert r1.ok
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive" and dec.player_id == att
    assert dec.context["options"] == ["morale_boost"]
    r2 = eng.step(att, PlayReactiveAction(play=True, option_id="morale_boost"))
    assert r2.ok
    # both effects are active for the round-1 roll
    events = list(r1.events) + list(r2.events)
    roll_idx = next(i for i, e in enumerate(events) if e.event_type == "COMBAT_ROUND_RESOLVED")
    last_tac = [e for e in events[:roll_idx] if e.event_type == "TACTICAL_STATE_UPDATED"][-1]
    cb_before = last_tac.payload["tactical"]["combat"]
    assert cb_before["attacker_barony_reroll"] and cb_before["attacker_morale_boost"]
    assert "morale_boost" not in eng.state.players[att].action_cards
    assert eng.state.players[att].trade_goods == 3


def test_sabotaged_skilled_retreat_keeps_opponent_options() -> None:
    eng = _to_action_phase(_engine())
    att, dfn = FactionId.SOL, FactionId.SARDAKK
    sab = FactionId.HACAN
    eng.state.players[att].action_cards = ["skilled_retreat"]
    eng.state.players[dfn].action_cards = ["morale_boost"]
    eng.state.players[sab].action_cards = ["sabotage"]
    _start_of_round_setup(eng, att, dfn)
    dec = eng.get_pending_decision()
    assert dec is not None and dec.player_id == att and "skilled_retreat" in dec.context["options"]
    assert eng.step(att, PlayReactiveAction(play=True, option_id="skilled_retreat")).ok
    dec = eng.get_pending_decision()
    assert dec is not None and dec.player_id == sab and dec.context["options"] == ["sabotage"]
    assert eng.step(sab, PlayReactiveAction(play=True, option_id="sabotage")).ok
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive" and dec.player_id == dfn
    assert dec.context["options"] == ["morale_boost"]


def test_skilled_retreat_resolving_ends_combat_and_closes_window() -> None:
    eng = _to_action_phase(_engine())
    att, dfn = FactionId.SOL, FactionId.SARDAKK
    eng.state.players[att].action_cards = ["skilled_retreat"]
    eng.state.players[dfn].action_cards = ["morale_boost"]
    sid = _start_of_round_setup(eng, att, dfn)
    assert eng.step(att, PlayReactiveAction(play=True, option_id="skilled_retreat")).ok
    assert not eng.state.reactive_stack
    assert not eng.state.systems[sid].has_ships(att)


# ---------------------------------------------------------------------------
# 6. Victory: simultaneous threshold + initiative tie-break at round limit
# ---------------------------------------------------------------------------


def test_simultaneous_rider_victory_uses_speaker_order() -> None:
    eng = _engine()
    st = eng.state
    st.speaker = st.turn_order[0] if st.turn_order else eng._factions_by_seat()[0]
    cw = _clockwise(eng, st.speaker)
    near, far = cw[1], cw[3]
    for f in (near, far):
        st.players[f].vp = st.vp_to_win - 1
        st.players[f].strategy_cards = []
    st.phase = Phase.AGENDA
    st.current_agenda_id = "fleet_regulations"
    st.agenda_votes = {"for": 5}
    st.agenda_player_votes = {}
    st.agenda_riders = {far: "for", near: "for"}  # insertion order favours `far` (old bug)
    eng._pending_events.clear()
    eng._resolve_current_agenda()
    assert st.phase == Phase.GAME_OVER
    ended = next(e for e in eng._pending_events if e.event_type == "GAME_ENDED")
    assert ended.payload["winner"] == near.value
    assert st.players[near].vp == st.players[far].vp == st.vp_to_win


def test_simultaneous_threshold_uses_initiative_when_cards_held() -> None:
    eng = _to_action_phase(_engine())
    st = eng.state
    by_init = sorted(st.players, key=lambda f: st.players[f].lowest_initiative())
    early, late = by_init[0], by_init[-1]
    st.players[early].vp = st.vp_to_win
    st.players[late].vp = st.vp_to_win + 1
    eng._pending_events.clear()
    assert eng._check_victory()
    ended = next(e for e in eng._pending_events if e.event_type == "GAME_ENDED")
    assert ended.payload["winner"] == early.value


def test_round_limit_end_keeps_strategy_cards_for_initiative() -> None:
    eng = _to_action_phase(_engine())
    st = eng.state
    st.max_rounds = st.round
    st.phase = Phase.STATUS
    held = {f: list(p.strategy_cards) for f, p in st.players.items()}
    eng._pending_events.clear()
    eng._finish_status_phase()
    assert st.phase == Phase.GAME_OVER
    assert {f: list(p.strategy_cards) for f, p in st.players.items()} == held
    assert all(p.lowest_initiative() < 99 for p in st.players.values())


# ---------------------------------------------------------------------------
# 7. Direct Hit: one card per sustaining ship; destroyed ship leaves sustained_this_round
# ---------------------------------------------------------------------------


def test_direct_hit_can_hit_each_sustaining_ship() -> None:
    eng = _to_action_phase(_engine())
    att, dfn = FactionId.SOL, FactionId.SARDAKK
    _clear_board(eng)
    sid = _open_system(eng)
    eng.state.systems[sid].space_units[att] = SpaceFleet(units={UnitType.CRUISER: 3})
    eng.state.systems[sid].space_units[dfn] = SpaceFleet(units={UnitType.DREADNOUGHT: 2, UnitType.CRUISER: 1})
    eng.state.players[att].action_cards = ["direct_hit", "direct_hit"]
    cb = CombatContext(
        system_id=sid, attacker=att, defender=dfn, combat_type="space", round_num=1,
        afb_done=True, start_of_round_checked=1, round_rolled=True, pending_hits={dfn: 2},
    )
    eng.state.tactical = TacticalContext(
        active_player=att, target_system=sid, stage="space_combat", combat=cb, combat_occurred=True
    )
    r = eng.step(dfn, CombatDecisionAction(assign_hits=[HitAssignment(unit_type=UnitType.DREADNOUGHT, action="sustain", count=2)]))
    assert r.ok, r.error
    killed = 0
    for _ in range(2):
        dec = eng.get_pending_decision()
        assert dec is not None and dec.kind == "play_reactive" and dec.player_id == att
        assert dec.context["options"] == ["direct_hit"]
        rr = eng.step(att, PlayReactiveAction(play=True, option_id="direct_hit"))
        assert rr.ok
        for e in rr.events:
            if e.event_type == "COMBAT_ROUND_RESOLVED":
                break
            if e.event_type == "UNITS_DESTROYED" and e.payload["units"] == {"dreadnought": 1}:
                killed += 1
    assert killed == 2
    assert eng.state.players[att].action_cards == []


def test_direct_hit_removes_ship_from_sustained_list() -> None:
    eng = _to_action_phase(_engine())
    att, dfn = FactionId.SOL, FactionId.SARDAKK
    _clear_board(eng)
    sid = _open_system(eng)
    eng.state.systems[sid].space_units[att] = SpaceFleet(units={UnitType.CRUISER: 3})
    eng.state.systems[sid].space_units[dfn] = SpaceFleet(units={UnitType.DREADNOUGHT: 2})
    cb = CombatContext(
        system_id=sid, attacker=att, defender=dfn, combat_type="space", round_num=1,
        afb_done=True, start_of_round_checked=1, round_rolled=True,
        sustained_this_round={dfn: [UnitType.DREADNOUGHT]},
    )
    eng.state.tactical = TacticalContext(active_player=att, target_system=sid, stage="space_combat", combat=cb)
    eng.state.reactive_stack = []
    # resolve the card effect while another window keeps the tactical FSM paused
    eng._push_reactive_window("dummy_window", [{"player_id": att.value, "options": ["x"]}], {})
    eng._resolve_card_effect(att, "direct_hit", {}, "direct_hit", {"target_faction": dfn.value, "system_id": sid, "unit_type": "dreadnought"})
    assert eng.state.systems[sid].space_units[dfn].count(UnitType.DREADNOUGHT) == 1
    assert eng.state.tactical.combat.sustained_this_round[dfn] == []  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# 8. Gravity Rift: transported units are removed with the ship carrying them (LRR 41.2)
# ---------------------------------------------------------------------------


def test_rift_loss_removes_transported_fighters() -> None:
    eng = _to_action_phase(_engine())
    _clear_board(eng)
    a = FactionId.SOL
    src = _open_system(eng)
    dst = next(x for x in get_adjacent_systems(eng.state, src) if eng.state.systems[x].anomaly is None)
    eng.state.systems[src].space_units[a] = SpaceFleet(units={UnitType.CARRIER: 1, UnitType.FIGHTER: 2})
    eng._rng = _FixedRng(1)  # type: ignore[assignment]
    eng._pending_events.clear()
    moves = [{"from_system": src, "units": {"carrier": 1, "fighter": 2}, "pickup_infantry": {}}]
    eng._execute_serialized_moves(a, dst, moves, [(UnitType.CARRIER, 1, 0)])
    fl = eng.state.systems[dst].space_units.get(a)
    assert fl is None or fl.total_ships() == 0
    ev = next(e for e in eng._pending_events if e.event_type == "SHIPS_MOVED")
    assert {"unit_type": "fighter", "count": 2, "transported": True} in ev.payload["rift_losses"]


def test_rift_survivor_keeps_cargo_room() -> None:
    eng = _to_action_phase(_engine())
    _clear_board(eng)
    a = FactionId.SOL
    src = _open_system(eng)
    dst = next(x for x in get_adjacent_systems(eng.state, src) if eng.state.systems[x].anomaly is None)
    eng.state.systems[src].space_units[a] = SpaceFleet(units={UnitType.CARRIER: 2, UnitType.FIGHTER: 4})
    eng._rng = _FixedRng(1)  # type: ignore[assignment]
    moves = [{"from_system": src, "units": {"carrier": 2, "fighter": 4}, "pickup_infantry": {}}]
    # only one of the two carriers crossed a rift
    eng._execute_serialized_moves(a, dst, moves, [(UnitType.CARRIER, 1, 0)])
    fl = eng.state.systems[dst].space_units[a]
    assert fl.count(UnitType.CARRIER) == 1
    cap = sm.get_unit_spec(UnitType.CARRIER, a, set(eng.state.players[a].technologies)).capacity
    assert fl.count(UnitType.FIGHTER) == min(4, cap)


# ---------------------------------------------------------------------------
# 8b. Peace Accords target selectable via optional param (default unchanged)
# ---------------------------------------------------------------------------


def test_peace_accords_planet_param() -> None:
    eng = _to_action_phase(_engine(), {FactionId.XXCHA: StrategyCardId.DIPLOMACY})
    st = eng.state
    xx = FactionId.XXCHA
    if StrategyCardId.DIPLOMACY not in st.players[xx].strategy_cards:
        pytest.skip("Xxcha could not pick Diplomacy in this seed")
    cands = eng._peace_accords_candidates(xx)
    if len(cands) < 2:
        pytest.skip("need at least two Peace Accords candidates")
    st.active_player_idx = st.turn_order.index(xx)
    bad = eng.step(xx, StrategicAction(card_id=StrategyCardId.DIPLOMACY, params={"peace_accords_planet": "nope"}))
    assert not bad.ok and bad.error is not None and bad.error.error == "INVALID_PARAMS"
    r = eng.step(xx, StrategicAction(card_id=StrategyCardId.DIPLOMACY, params={"peace_accords_planet": cands[-1]}))
    assert r.ok, r.error
    assert st.find_planet(cands[-1])[1].owner == xx  # type: ignore[index]
    assert st.find_planet(cands[0])[1].owner is None  # type: ignore[index]
