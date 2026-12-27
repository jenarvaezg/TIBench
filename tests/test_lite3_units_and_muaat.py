"""TDD tests for lite-3 catalog, Muaat, War Sun, generic unit upgrades, and faction base units (#29)."""

from __future__ import annotations

from tibench.engine.combat import roll_afb_side, roll_bombardment
from tibench.engine.models import (
    ActivateSystemAction,
    ComponentAction,
    MoveShipsAction,
    PassTurnAction,
    TacticalAction,
    UnitBuild,
    UnitMove,
)
from tibench.engine.state_machine import GameEngine
from tibench.rules.factions import FACTIONS
from tibench.rules.rulesets import (
    get_ruleset,
    implemented_ruleset_names,
    validate_ruleset_catalog,
)
from tibench.rules.techs import TECHNOLOGIES, can_research_tech
from tibench.rules.types import AnomalyType, FactionId, Phase, UnitType
from tibench.rules.units import get_unit_spec, production_cost

# ---------------------------------------------------------------------------
# Seam 1: Ruleset & Catalog
# ---------------------------------------------------------------------------


def test_lite3_ruleset_implemented_and_valid_without_mutating_lite1_or_lite2() -> None:
    assert "lite-3" in implemented_ruleset_names()
    rs1 = get_ruleset("lite-1")
    rs2 = get_ruleset("lite-2")
    rs3 = get_ruleset("lite-3")

    assert validate_ruleset_catalog(rs3, min_seats=6) == []
    assert len(rs1.technologies) == 12
    assert len(rs2.technologies) == 12
    assert len(rs1.factions) == 6
    assert len(rs2.factions) == 8
    assert len(rs3.factions) == 9
    assert FactionId.MUAAT in rs3.factions
    assert FactionId.MUAAT not in rs1.factions
    assert FactionId.MUAAT not in rs2.factions

    assert rs3.flags.war_sun is True
    assert rs3.flags.faction_techs is True
    assert rs3.flags.faction_promissory_notes is True

    for tid in ("fighter_ii", "infantry_ii", "destroyer_ii", "space_dock_ii", "war_sun"):
        assert tid in rs3.technologies
        assert tid not in rs1.technologies
        assert tid not in rs2.technologies


def test_generic_unit_upgrade_specs_and_prereqs() -> None:
    # Fighter II (GB): Combat 8, Move 2
    assert can_research_tech("fighter_ii", {"neural_motivator", "antimass_deflectors"}, {})
    assert not can_research_tech("fighter_ii", {"antimass_deflectors"}, {})
    ff2 = get_unit_spec(UnitType.FIGHTER, FactionId.HACAN, {"fighter_ii"}, ruleset="lite-3")
    assert ff2.combat == 8 and ff2.move == 2

    # Infantry II (GG): Combat 7
    assert can_research_tech("infantry_ii", {"neural_motivator", "hyper_metabolism"}, {})
    inf2 = get_unit_spec(UnitType.INFANTRY, FactionId.HACAN, {"infantry_ii"}, ruleset="lite-3")
    assert inf2.combat == 7

    # Destroyer II (RR): Combat 8, Move 2, AFB 6x3
    assert can_research_tech("destroyer_ii", {"plasma_scoring", "duranium_armor"}, {})
    dd2 = get_unit_spec(UnitType.DESTROYER, FactionId.HACAN, {"destroyer_ii"}, ruleset="lite-3")
    assert dd2.combat == 8 and dd2.move == 2 and dd2.afb_value == 6 and dd2.afb_dice == 3

    # Space Dock II (YY)
    assert can_research_tech("space_dock_ii", {"sarween_tools", "graviton_laser_system"}, {})
    assert "space_dock_ii" in TECHNOLOGIES

    # War Sun (RRRY): Cost 12, Combat 3x3, Move 2, Cap 6, Sustain, Bomb 3x3, plastic limit 2
    ws = get_unit_spec(UnitType.WAR_SUN, FactionId.HACAN, {"war_sun"}, ruleset="lite-3")
    assert ws.cost == 12.0
    assert ws.combat == 3 and ws.combat_dice == 3
    assert ws.move == 2 and ws.capacity == 6
    assert ws.sustain_damage is True and ws.plastic_limit == 2
    assert ws.bombardment_value == 3 and ws.bombardment_dice == 3
    assert ws.ignores_planetary_shield is True


def test_faction_base_unit_asymmetry_only_in_lite3() -> None:
    # lite-1 / lite-2 stay generic for bit-for-bit compatibility
    assert get_unit_spec(UnitType.CARRIER, FactionId.SOL, set(), ruleset="lite-1").capacity == 4
    assert get_unit_spec(UnitType.INFANTRY, FactionId.SOL, set(), ruleset="lite-2").combat == 8
    assert get_unit_spec(UnitType.DREADNOUGHT, FactionId.SARDAKK, set(), ruleset="lite-2").bombardment_value == 5
    assert get_unit_spec(UnitType.DREADNOUGHT, FactionId.SARDAKK, set(), ruleset="lite-2").bombardment_dice == 1

    # lite-3 activates official faction base units
    sol_c = get_unit_spec(UnitType.CARRIER, FactionId.SOL, set(), ruleset="lite-3")
    assert sol_c.capacity == 6
    sol_i = get_unit_spec(UnitType.INFANTRY, FactionId.SOL, set(), ruleset="lite-3")
    assert sol_i.combat == 7
    sar_d = get_unit_spec(UnitType.DREADNOUGHT, FactionId.SARDAKK, set(), ruleset="lite-3")
    assert sar_d.bombardment_value == 4 and sar_d.bombardment_dice == 2
    muaat_ws1 = get_unit_spec(UnitType.WAR_SUN, FactionId.MUAAT, set(), ruleset="lite-3")
    assert muaat_ws1.move == 1 and muaat_ws1.cost == 12.0 and muaat_ws1.combat == 3 and muaat_ws1.combat_dice == 3


def test_muaat_faction_definition() -> None:
    muaat = FACTIONS[FactionId.MUAAT]
    assert muaat.home_system_id == "home_muaat"
    assert muaat.commodities == 4
    assert muaat.starting_techs == ("plasma_scoring",)
    assert muaat.starting_space_units[UnitType.WAR_SUN] == 1
    assert muaat.starting_space_units[UnitType.FIGHTER] == 2
    assert muaat.starting_ground_units["muaat"][UnitType.INFANTRY] == 4
    assert muaat.starting_ground_units["muaat"][UnitType.SPACE_DOCK] == 1
    assert muaat.flagship_name == "The Inferno"
    assert production_cost({UnitType.WAR_SUN: 1}, FactionId.MUAAT, set()) == 12


# ---------------------------------------------------------------------------
# Helpers for Seam 2 (Engine)
# ---------------------------------------------------------------------------


def _make_action_phase_engine(
    factions: list[FactionId],
    *,
    ruleset: str = "lite-3",
    seed: int = 42,
) -> GameEngine:
    eng = GameEngine.create(
        match_id="test_lite3",
        seed=seed,
        num_players=len(factions),
        factions=factions,
        ruleset=ruleset,
    )
    eng.state.phase = Phase.ACTION
    eng.state.turn_order = list(factions)
    eng.state.active_player_idx = 0
    eng.state.strategy_pick_queue = []
    # Give each player a strategy card so they don't auto-pass
    from tibench.rules.types import StrategyCardId

    cards = list(StrategyCardId)
    for i, f in enumerate(factions):
        eng.state.players[f].strategy_cards = [cards[i]]
        eng.state.players[f].exhausted_strategy_cards = []
    return eng


# ---------------------------------------------------------------------------
# Seam 2: Engine Behavior (Muaat, War Sun, Generic Unit Upgrades)
# ---------------------------------------------------------------------------


def test_muaat_star_forge_and_the_inferno_component_actions() -> None:
    eng = _make_action_phase_engine([FactionId.MUAAT, FactionId.SOL, FactionId.HACAN, FactionId.XXCHA])
    muaat = eng.state.players[FactionId.MUAAT]
    home = eng.state.systems["home_muaat"]
    strat_before = muaat.strategy_tokens
    fighters_before = home.get_fleet(FactionId.MUAAT).count(UnitType.FIGHTER)

    res = eng.step(
        FactionId.MUAAT,
        ComponentAction(
            component_id="star_forge",
            params={"system_id": "home_muaat", "choice": "fighters"},
        ),
    )
    assert res.ok, res.error
    assert muaat.strategy_tokens == strat_before - 1
    assert home.get_fleet(FactionId.MUAAT).count(UnitType.FIGHTER) == fighters_before + 2

    # Place The Inferno in home_muaat and use its component action on Muaat's next turn
    eng.state.active_player_idx = 0
    home.get_fleet(FactionId.MUAAT).units[UnitType.FLAGSHIP] = 1
    muaat.strategy_tokens = 2
    res2 = eng.step(
        FactionId.MUAAT,
        ComponentAction(component_id="the_inferno", params={}),
    )
    assert res2.ok, res2.error
    assert muaat.strategy_tokens == 1
    assert home.get_fleet(FactionId.MUAAT).count(UnitType.CRUISER) == 1


def test_muaat_gashlai_physiology_moves_through_but_not_into_supernova() -> None:
    eng = _make_action_phase_engine([FactionId.MUAAT, FactionId.SOL, FactionId.HACAN, FactionId.XXCHA])
    from tibench.engine.map_gen import can_ship_reach, get_adjacent_systems

    # Find a system adjacent to home_muaat and another system beyond it (distance 2 from home_muaat)
    adj_all = get_adjacent_systems(eng.state, "home_muaat", include_wormholes=False)
    adj1 = adj_all[0]
    adj2 = next(
        s
        for s in get_adjacent_systems(eng.state, adj1, include_wormholes=False)
        if s != "home_muaat" and s not in adj_all and eng.state.systems[s].anomaly is None
    )
    # Turn all hexes adjacent to home_muaat into Supernovas so the ONLY path to adj2 is through a Supernova
    for s in adj_all:
        eng.state.systems[s].anomaly = AnomalyType.SUPERNOVA
        eng.state.systems[s].planets = []

    # Muaat cannot END in a Supernova without Magmus Reactor
    ok_into, _ = can_ship_reach(eng.state, FactionId.MUAAT, "home_muaat", adj1, move_value=2)
    assert ok_into is False

    # Muaat CAN move THROUGH a Supernova via Gashlai Physiology
    ok_through, _ = can_ship_reach(eng.state, FactionId.MUAAT, "home_muaat", adj2, move_value=2)
    assert ok_through is True

    # Non-Muaat (Sol) cannot move through a Supernova
    ok_sol, _ = can_ship_reach(eng.state, FactionId.SOL, "home_muaat", adj2, move_value=2)
    assert ok_sol is False


def test_war_sun_production_gating_and_planetary_shield_removal() -> None:
    eng = _make_action_phase_engine([FactionId.SOL, FactionId.MUAAT, FactionId.HACAN, FactionId.XXCHA])
    sol = eng.state.players[FactionId.SOL]
    sol.trade_goods = 20
    sol.fleet_tokens = 4

    # Sol cannot produce a War Sun without owning the war_sun technology
    res_fail = eng.step(
        FactionId.SOL,
        TacticalAction(
            target_system="home_sol",
            produce=[UnitBuild(planet_id="jord", units={UnitType.WAR_SUN: 1})],
            spend_trade_goods=12,
        ),
    )
    assert not res_fail.ok

    # Once Sol researches war_sun, Sol CAN produce one
    sol.technologies.append("war_sun")
    res_ok = eng.step(
        FactionId.SOL,
        TacticalAction(
            target_system="home_sol",
            produce=[UnitBuild(planet_id="jord", units={UnitType.WAR_SUN: 1})],
            spend_trade_goods=12,
        ),
    )
    assert res_ok.ok, res_ok.error
    assert eng.state.systems["home_sol"].get_fleet(FactionId.SOL).count(UnitType.WAR_SUN) == 1

    # War Sun removes opponent's Planetary Shield during Bombardment!
    mec = eng.state.systems["18_mecatol"]
    mec_p = mec.planets[0]
    mec_p.owner = FactionId.XXCHA
    mec_p.units = {UnitType.INFANTRY: 2, UnitType.PDS: 1}
    mec.get_fleet(FactionId.SOL).units[UnitType.WAR_SUN] = 1
    rolls, _hits = roll_bombardment(
        eng._rng, eng.state, FactionId.SOL, "18_mecatol", mec_p.planet_id
    )
    assert len(rolls) == 3  # War Sun rolls 3 bombardment dice despite enemy PDS!


def test_fighter_ii_moves_independently_and_counts_excess_against_fleet_pool() -> None:
    eng = _make_action_phase_engine([FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA])
    from tibench.engine.map_gen import get_adjacent_systems

    sol = eng.state.players[FactionId.SOL]
    sol.technologies.append("fighter_ii")
    sol.fleet_tokens = 2

    adj = next(
        s
        for s in get_adjacent_systems(eng.state, "home_sol", include_wormholes=False)
        if eng.state.systems[s].anomaly is None
    )
    # Remove carriers so fighters have 0 carrier capacity in target system
    home = eng.state.systems["home_sol"]
    home.get_fleet(FactionId.SOL).units = {UnitType.FIGHTER: 3}

    # Activate adj and move 2 unsupported fighters there (fits fleet pool = 2)
    res1 = eng.step(FactionId.SOL, ActivateSystemAction(target_system=adj))
    assert res1.ok, res1.error
    res2 = eng.step(
        FactionId.SOL,
        MoveShipsAction(moves=[UnitMove(from_system="home_sol", units={UnitType.FIGHTER: 2})]),
    )
    assert res2.ok, res2.error
    # Both unsupported Fighter IIs survive in adj because fleet pool is 2!
    assert eng.state.systems[adj].get_fleet(FactionId.SOL).count(UnitType.FIGHTER) == 2

    # Trying to exceed fleet pool (3 unsupported fighters with fleet_tokens=2) must be rejected
    eng2 = _make_action_phase_engine([FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA])
    sol2 = eng2.state.players[FactionId.SOL]
    sol2.technologies.append("fighter_ii")
    sol2.fleet_tokens = 2
    eng2.state.systems["home_sol"].get_fleet(FactionId.SOL).units = {UnitType.FIGHTER: 3}
    assert eng2.step(FactionId.SOL, ActivateSystemAction(target_system=adj)).ok
    res_over = eng2.step(
        FactionId.SOL,
        MoveShipsAction(moves=[UnitMove(from_system="home_sol", units={UnitType.FIGHTER: 3})]),
    )
    assert not res_over.ok


def test_infantry_ii_respawns_on_6_plus_at_start_of_next_turn() -> None:
    eng = _make_action_phase_engine([FactionId.HACAN, FactionId.SOL, FactionId.BARONY, FactionId.XXCHA], seed=123)
    hacan = eng.state.players[FactionId.HACAN]
    hacan.technologies.append("infantry_ii")
    # Put 10 Hacan infantry on Mecatol and have Sol bombard/destroy them or trigger respawn helper via ground combat
    mec = eng.state.systems["18_mecatol"]
    mec_p = mec.planets[0]
    mec_p.owner = FactionId.HACAN
    mec_p.units = {UnitType.INFANTRY: 6}

    # Simulate Hacan losing infantry in ground combat on Mecatol via a Sol invasion
    eng.state.active_player_idx = 1  # Sol's turn
    eng.state.custodians_claimed = True
    sol = eng.state.players[FactionId.SOL]
    # Give Sol overwhelming force to destroy Hacan's infantry
    mec.get_fleet(FactionId.SOL).units = {UnitType.WAR_SUN: 2, UnitType.INFANTRY: 12}
    sol.technologies.append("war_sun")
    res = eng.step(
        FactionId.SOL,
        TacticalAction(
            target_system="18_mecatol",
            land_ground_forces=[{"planet_id": "mecatol_rex", "infantry": 12}],  # type: ignore[list-item]
        ),
    )
    assert res.ok, res.error
    # With 6 destroyed Hacan Infantry II (50% chance each for 6+), verify respawn roll happened
    respawn_events = [e for e in res.events if e.event_type == "INFANTRY_RESPAWN_ROLLED"]
    assert len(respawn_events) >= 1
    queued = hacan.respawning_infantry
    assert queued == sum(
        sum(1 for r in e.payload["rolls"] if r["success"])
        for e in respawn_events
        if e.payload["faction"] == FactionId.HACAN.value
    )
    # Force at least 1 queued so we deterministically verify start-of-turn home placement
    if queued == 0:
        hacan.respawning_infantry = 2
        queued = 2
    home_inf_before = sum(
        p.unit_count(UnitType.INFANTRY) for p in eng.state.systems["home_hacan"].planets
    )
    # Advance turns around to Hacan's next turn
    for f in (FactionId.BARONY, FactionId.XXCHA):
        eng.state.players[f].exhausted_strategy_cards = list(eng.state.players[f].strategy_cards)
        r = eng.step(f, PassTurnAction())
        assert r.ok, r.error
    # Hacan's next turn has started -> respawning infantry placed in home system!
    home_inf_after = sum(
        p.unit_count(UnitType.INFANTRY) for p in eng.state.systems["home_hacan"].planets
    )
    assert hacan.respawning_infantry == 0
    assert home_inf_after == home_inf_before + queued


def test_destroyer_ii_afb_6x3_and_space_dock_ii_production_plus_4() -> None:
    eng = _make_action_phase_engine([FactionId.HACAN, FactionId.SOL, FactionId.BARONY, FactionId.XXCHA])
    hacan = eng.state.players[FactionId.HACAN]
    hacan.technologies.extend(["destroyer_ii", "space_dock_ii"])

    # Destroyer II rolls 3 AFB dice hitting on 6
    eng.state.systems["home_hacan"].get_fleet(FactionId.HACAN).units[UnitType.DESTROYER] = 1
    afb_rolls, _ = roll_afb_side(eng._rng, eng.state, FactionId.HACAN, "home_hacan")
    assert len(afb_rolls) == 3
    assert all(r["target"] == 6 for r in afb_rolls)

    # Space Dock II on Arretze (2 res) has PRODUCTION = 2 + 4 = 6 (instead of 2 + 2 = 4)
    hacan.trade_goods = 10
    res = eng.step(
        FactionId.HACAN,
        TacticalAction(
            target_system="home_hacan",
            produce=[UnitBuild(planet_id="arretze", units={UnitType.FIGHTER: 6})],
            spend_trade_goods=3,
        ),
    )
    assert res.ok, res.error
    assert eng.state.systems["home_hacan"].get_fleet(FactionId.HACAN).count(UnitType.FIGHTER) >= 6
