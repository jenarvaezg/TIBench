"""TDD tests for the 8 remaining base TI4 colored technologies in lite-3 (#29/#30)."""

from __future__ import annotations

from tibench.engine.map_gen import can_ship_reach, get_adjacent_systems
from tibench.engine.models import (
    ComponentAction,
    PassTurnAction,
    PlayReactiveAction,
    TacticalAction,
)
from tibench.engine.state_machine import GameEngine
from tibench.rules.rulesets import get_ruleset
from tibench.rules.techs import TECHNOLOGIES, can_research_tech, get_tech_prerequisites
from tibench.rules.types import FactionId, Phase, StrategyCardId, TechColor, UnitType


def _make_action_engine(
    factions: list[FactionId] | None = None,
    *,
    seed: int = 42,
) -> GameEngine:
    facs = factions or [FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA]
    eng = GameEngine.create("test_base_techs", seed=seed, num_players=len(facs), factions=facs, ruleset="lite-3")
    eng.state.phase = Phase.ACTION
    eng.state.turn_order = list(facs)
    eng.state.active_player_idx = 0
    eng.state.strategy_pick_queue = []
    cards = list(StrategyCardId)
    for i, f in enumerate(facs):
        eng.state.players[f].strategy_cards = [cards[i]]
        eng.state.players[f].exhausted_strategy_cards = []
    return eng


# ---------------------------------------------------------------------------
# Seam 1: Catalog & Prerequisites
# ---------------------------------------------------------------------------


def test_all_16_base_colored_techs_in_lite3_and_prereqs_preserved_in_lite1() -> None:
    rs1 = get_ruleset("lite-1")
    rs3 = get_ruleset("lite-3")
    new_colored = (
        "fleet_logistics",
        "light_wave_deflector",
        "dacxive_animators",
        "x89_bacterial_weapon",
        "magen_defense_grid",
        "assault_cannon",
        "transit_diodes",
        "integrated_economy",
    )
    for tid in new_colored:
        assert tid in TECHNOLOGIES
        assert tid in rs3.technologies
        assert tid not in rs1.technologies

    # lite-1/lite-2 preserve compact prereqs; lite-3 uses official base TI4 prereqs
    assert get_tech_prerequisites("duranium_armor", "lite-1") == {TechColor.RED: 1}
    assert get_tech_prerequisites("duranium_armor", "lite-3") == {TechColor.RED: 2}
    assert get_tech_prerequisites("hyper_metabolism", "lite-1") == {TechColor.GREEN: 1}
    assert get_tech_prerequisites("hyper_metabolism", "lite-3") == {TechColor.GREEN: 2}
    assert can_research_tech("assault_cannon", {"plasma_scoring", "magen_defense_grid", "duranium_armor"}, {}, ruleset="lite-3")
    assert not can_research_tech("assault_cannon", {"plasma_scoring", "duranium_armor"}, {}, ruleset="lite-3")


# ---------------------------------------------------------------------------
# Seam 2: Engine Behavior
# ---------------------------------------------------------------------------


def test_fleet_logistics_allows_two_actions_per_turn_or_end_turn() -> None:
    eng = _make_action_engine()
    sol = eng.state.players[FactionId.SOL]
    sol.technologies.append("fleet_logistics")
    sol.strategy_tokens = 2

    # 1st action: Orbital Drop -> stays on Sol for optional 2nd action!
    r1 = eng.step(FactionId.SOL, ComponentAction(component_id="orbital_drop", params={"planet_id": "jord"}))
    assert r1.ok, r1.error
    assert eng.state.turn_order[eng.state.active_player_idx] == FactionId.SOL
    assert sol.actions_taken_this_turn == 1

    # 2nd action: Orbital Drop again -> advances turn to Hacan!
    r2 = eng.step(FactionId.SOL, ComponentAction(component_id="orbital_drop", params={"planet_id": "jord"}))
    assert r2.ok, r2.error
    assert eng.state.turn_order[eng.state.active_player_idx] == FactionId.HACAN
    assert sol.actions_taken_this_turn == 0

    # On Sol's next turn, taking 1 action and calling PassTurnAction ends turn WITHOUT passing round
    eng.state.active_player_idx = 0
    sol.strategy_tokens = 1
    r3 = eng.step(FactionId.SOL, ComponentAction(component_id="orbital_drop", params={"planet_id": "jord"}))
    assert r3.ok, r3.error
    assert eng.state.turn_order[eng.state.active_player_idx] == FactionId.SOL
    r4 = eng.step(FactionId.SOL, PassTurnAction())
    assert r4.ok, r4.error
    assert sol.passed is False
    assert eng.state.turn_order[eng.state.active_player_idx] == FactionId.HACAN


def test_light_wave_deflector_flies_through_enemy_ships() -> None:
    eng = _make_action_engine()
    adj_all = get_adjacent_systems(eng.state, "home_sol", include_wormholes=False)
    adj1 = adj_all[0]
    adj2 = next(
        s
        for s in get_adjacent_systems(eng.state, adj1, include_wormholes=False)
        if s != "home_sol" and s not in adj_all and eng.state.systems[s].anomaly is None
    )
    # Block every hex adjacent to home_sol with enemy cruisers
    for s in adj_all:
        eng.state.systems[s].get_fleet(FactionId.HACAN).units[UnitType.CRUISER] = 1

    ok_without, _ = can_ship_reach(eng.state, FactionId.SOL, "home_sol", adj2, move_value=2)
    assert ok_without is False

    eng.state.players[FactionId.SOL].technologies.append("light_wave_deflector")
    ok_with, _ = can_ship_reach(eng.state, FactionId.SOL, "home_sol", adj2, move_value=2)
    assert ok_with is True


def test_dacxive_animators_places_extra_infantry_after_ground_combat_win() -> None:
    eng = _make_action_engine(seed=99)
    sol = eng.state.players[FactionId.SOL]
    sol.technologies.append("dacxive_animators")
    eng.state.custodians_claimed = True

    mec = eng.state.systems["18_mecatol"]
    mec_p = mec.planets[0]
    mec_p.owner = FactionId.HACAN
    mec_p.units = {UnitType.INFANTRY: 1}
    mec.get_fleet(FactionId.SOL).units = {UnitType.CARRIER: 1, UnitType.INFANTRY: 8}

    res = eng.step(
        FactionId.SOL,
        TacticalAction(
            target_system="18_mecatol",
            land_ground_forces=[{"planet_id": "mecatol_rex", "infantry": 8}],  # type: ignore[list-item]
        ),
    )
    assert res.ok, res.error
    assert mec_p.owner == FactionId.SOL
    dacxive_ev = [e for e in res.events if e.event_type == "INFANTRY_PLACED" and e.payload.get("reason") == "dacxive_animators"]
    assert len(dacxive_ev) == 1


def test_x89_bacterial_weapon_destroys_all_infantry_on_planet_with_bombardment_ship() -> None:
    eng = _make_action_engine()
    sol = eng.state.players[FactionId.SOL]
    sol.technologies.append("x89_bacterial_weapon")

    mec = eng.state.systems["18_mecatol"]
    mec_p = mec.planets[0]
    mec_p.owner = FactionId.HACAN
    mec_p.units = {UnitType.INFANTRY: 5}
    mec.get_fleet(FactionId.SOL).units = {UnitType.DREADNOUGHT: 1}

    res = eng.step(
        FactionId.SOL,
        ComponentAction(component_id="x89_bacterial_weapon", params={"planet_id": "mecatol_rex"}),
    )
    assert res.ok, res.error
    assert mec_p.unit_count(UnitType.INFANTRY) == 0
    assert "x89_bacterial_weapon" in sol.exhausted_technologies

    # Cannot reuse while exhausted
    eng.state.active_player_idx = 0
    mec_p.units = {UnitType.INFANTRY: 2}
    res2 = eng.step(
        FactionId.SOL,
        ComponentAction(component_id="x89_bacterial_weapon", params={"planet_id": "mecatol_rex"}),
    )
    assert not res2.ok


def test_magen_defense_grid_prevents_attacker_rolls_in_round_1_with_planetary_shield() -> None:
    eng = _make_action_engine(seed=7)
    hacan = eng.state.players[FactionId.HACAN]
    hacan.technologies.append("magen_defense_grid")
    eng.state.custodians_claimed = True

    mec = eng.state.systems["18_mecatol"]
    mec_p = mec.planets[0]
    mec_p.owner = FactionId.HACAN
    mec_p.units = {UnitType.INFANTRY: 2, UnitType.PDS: 1}
    mec.get_fleet(FactionId.SOL).units = {UnitType.CARRIER: 1, UnitType.INFANTRY: 4}

    res = eng.step(
        FactionId.SOL,
        TacticalAction(
            target_system="18_mecatol",
            land_ground_forces=[{"planet_id": "mecatol_rex", "infantry": 4}],  # type: ignore[list-item]
        ),
    )
    assert res.ok, res.error
    assert "magen_defense_grid" in hacan.exhausted_technologies
    r1_ev = next(
        e
        for e in res.events
        if e.event_type == "COMBAT_ROUND_RESOLVED" and e.payload.get("combat_type") == "ground" and e.payload.get("round_num") == 1
    )
    assert r1_ev.payload["attacker_rolls"] == []
    assert r1_ev.payload["attacker_hits"] == 0


def test_assault_cannon_destroys_enemy_non_fighter_at_start_of_space_combat() -> None:
    eng = _make_action_engine()
    barony = eng.state.players[FactionId.BARONY]
    barony.technologies.append("assault_cannon")
    eng.state.active_player_idx = 2  # Barony's turn

    adj = next(
        s
        for s in get_adjacent_systems(eng.state, "home_barony", include_wormholes=False)
        if eng.state.systems[s].anomaly is None
    )
    # Give Barony 3 non-fighter ships and Hacan 1 Cruiser in adj
    eng.state.systems[adj].get_fleet(FactionId.BARONY).units = {UnitType.CRUISER: 3}
    eng.state.systems[adj].get_fleet(FactionId.HACAN).units = {UnitType.CRUISER: 1}

    res = eng.step(FactionId.BARONY, TacticalAction(target_system=adj))
    assert res.ok, res.error
    ac_ev = [e for e in res.events if e.event_type == "UNITS_DESTROYED" and e.payload.get("reason") == "assault_cannon"]
    assert len(ac_ev) == 1
    assert ac_ev[0].payload["faction"] == FactionId.HACAN.value
    assert not eng.state.systems[adj].has_ships(FactionId.HACAN)


def test_transit_diodes_moves_up_to_4_infantry_at_start_of_turn_without_ending_turn() -> None:
    eng = _make_action_engine()
    sol = eng.state.players[FactionId.SOL]
    sol.technologies.append("transit_diodes")
    mec = eng.state.systems["18_mecatol"]
    mec_p = mec.planets[0]
    mec_p.owner = FactionId.SOL
    mec_p.units = {UnitType.INFANTRY: 1}

    jord = eng.state.systems["home_sol"].get_planet("jord")
    assert jord is not None
    jord_before = jord.unit_count(UnitType.INFANTRY)

    res = eng.step(
        FactionId.SOL,
        ComponentAction(
            component_id="transit_diodes",
            params={"moves": [{"from_planet": "jord", "to_planet": "mecatol_rex", "count": 3}]},
        ),
    )
    assert res.ok, res.error
    assert "transit_diodes" in sol.exhausted_technologies
    assert jord.unit_count(UnitType.INFANTRY) == jord_before - 3
    assert mec_p.unit_count(UnitType.INFANTRY) == 4
    # Start-of-turn ability does NOT consume Sol's turn!
    assert eng.state.turn_order[eng.state.active_player_idx] == FactionId.SOL


def test_integrated_economy_produces_on_newly_claimed_planet() -> None:
    eng = _make_action_engine()
    sol = eng.state.players[FactionId.SOL]
    sol.technologies.append("integrated_economy")
    sol.trade_goods = 4

    # Pick an unowned planet with >= 2 resources
    target_sid = next(
        sid
        for sid, s in eng.state.systems.items()
        if s.kind == "blue" and any(p.owner is None and p.resources >= 2 for p in s.planets)
    )
    target_p = next(p for p in eng.state.systems[target_sid].planets if p.owner is None and p.resources >= 2)
    eng.state.systems[target_sid].get_fleet(FactionId.SOL).units = {UnitType.CARRIER: 1, UnitType.INFANTRY: 1}

    res = eng.step(
        FactionId.SOL,
        TacticalAction(
            target_system=target_sid,
            land_ground_forces=[{"planet_id": target_p.planet_id, "infantry": 1}],  # type: ignore[list-item]
        ),
    )
    assert res.ok, res.error
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive" and dec.player_id == FactionId.SOL

    res_ie = eng.step(
        FactionId.SOL,
        PlayReactiveAction(
            play=True,
            option_id="integrated_economy",
            params={"units": {UnitType.INFANTRY.value: 2}, "spend_trade_goods": 1},
        ),
    )
    assert res_ie.ok, res_ie.error
    assert target_p.unit_count(UnitType.INFANTRY) == 3  # 1 landed + 2 produced via Integrated Economy!
    assert sol.trade_goods == 3
