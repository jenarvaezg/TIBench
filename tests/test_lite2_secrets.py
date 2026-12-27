"""TDD tests for #24: 9 additional TI4 base secret objectives in ruleset lite-2."""

from __future__ import annotations

import pytest

from tibench.engine import GameEngine
from tibench.engine.map_gen import get_adjacent_systems
from tibench.engine.models import SpaceFleet
from tibench.engine.objectives import can_score_objective, objective_progress_str
from tibench.rules.cards import OBJECTIVES
from tibench.rules.factions import FACTIONS
from tibench.rules.rulesets import get_ruleset, validate_ruleset_catalog
from tibench.rules.techs import TECHNOLOGIES, TechDef
from tibench.rules.types import FactionId, ObjectiveStage, PlanetTrait, TechColor, UnitType

NEW_SECRETS = (
    "cut_supply_lines",
    "establish_a_perimeter",
    "forge_an_alliance",
    "fuel_the_war_machine",
    "gather_a_mighty_fleet",
    "master_the_laws_of_physics",
    "mine_rare_metals",
    "monopolize_production",
    "threaten_enemies",
)


def _fresh_state(ruleset: str = "lite-2"):
    eng = GameEngine.create(
        match_id="t_sec",
        seed=42,
        num_players=4,
        factions=[FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA],
        ruleset=ruleset,
    )
    return eng.state


def test_ruleset_secret_objective_catalog_split() -> None:
    rs1 = get_ruleset("lite-1")
    rs2 = get_ruleset("lite-2")
    assert len(rs1.secret_objectives) == 10
    assert len(rs2.secret_objectives) == 19
    for oid in NEW_SECRETS:
        assert oid not in rs1.secret_objectives
        assert oid in rs2.secret_objectives
        assert oid in OBJECTIVES
        assert OBJECTIVES[oid].stage == ObjectiveStage.SECRET_STATUS
        assert OBJECTIVES[oid].vp == 1
    assert validate_ruleset_catalog(rs1) == []
    assert validate_ruleset_catalog(rs2) == []


def test_cut_supply_lines() -> None:
    st = _fresh_state()
    sol = FactionId.SOL
    hacan = FactionId.HACAN
    hacan_home = FACTIONS[hacan].home_system_id
    sol_home = FACTIONS[sol].home_system_id

    # Sol has ships in its OWN home (own space dock) -> must NOT score
    assert not can_score_objective(st, sol, "cut_supply_lines")
    assert "0/1" in objective_progress_str(st, sol, "cut_supply_lines")

    # Sol has only infantry on a planet in Hacan's home (no ships) -> must NOT score
    st.systems[hacan_home].planets[0].owner = sol
    st.systems[hacan_home].planets[0].units = {UnitType.INFANTRY: 1}
    # Hacan still has space dock on arretze? Wait: arretze was planets[0], put dock on planets[1]
    st.systems[hacan_home].planets[1].owner = hacan
    st.systems[hacan_home].planets[1].units = {UnitType.SPACE_DOCK: 1}
    assert not can_score_objective(st, sol, "cut_supply_lines")

    # Sol puts 1 destroyer in Hacan's home (same system as Hacan's space dock) -> scores!
    st.systems[hacan_home].space_units[sol] = SpaceFleet(units={UnitType.DESTROYER: 1})
    assert can_score_objective(st, sol, "cut_supply_lines")
    assert objective_progress_str(st, sol, "cut_supply_lines") == "READY"
    # Sanity check: Sol home unchanged
    assert st.systems[sol_home].has_ships(sol)


def test_establish_a_perimeter() -> None:
    st = _fresh_state()
    sol = FactionId.SOL
    # Give Sol 3 PDS -> not enough
    planets = [p for s in st.systems.values() for p in s.planets if s.kind != "home"][:4]
    for p in planets[:3]:
        p.owner = sol
        p.units = {UnitType.PDS: 1}
    assert not can_score_objective(st, sol, "establish_a_perimeter")
    assert "3/4" in objective_progress_str(st, sol, "establish_a_perimeter")

    # 4th PDS -> scores
    planets[3].owner = sol
    planets[3].units = {UnitType.PDS: 1}
    assert can_score_objective(st, sol, "establish_a_perimeter")
    assert objective_progress_str(st, sol, "establish_a_perimeter") == "READY"


@pytest.mark.parametrize(
    ("objective_id", "trait"),
    [
        ("forge_an_alliance", PlanetTrait.CULTURAL),
        ("mine_rare_metals", PlanetTrait.HAZARDOUS),
        ("monopolize_production", PlanetTrait.INDUSTRIAL),
    ],
)
def test_four_trait_planet_secrets(objective_id: str, trait: PlanetTrait) -> None:
    st = _fresh_state()
    sol = FactionId.SOL
    matching = [p for s in st.systems.values() for p in s.planets if p.trait == trait]
    other = [p for s in st.systems.values() for p in s.planets if p.trait is not None and p.trait != trait]
    assert len(matching) >= 4
    assert len(other) >= 1

    # 3 matching + 1 non-matching -> must NOT score
    for p in matching[:3]:
        p.owner = sol
    other[0].owner = sol
    assert not can_score_objective(st, sol, objective_id)
    assert "3/4" in objective_progress_str(st, sol, objective_id)

    # 4th matching -> scores
    matching[3].owner = sol
    assert can_score_objective(st, sol, objective_id)
    assert objective_progress_str(st, sol, objective_id) == "READY"


def test_fuel_the_war_machine() -> None:
    st = _fresh_state()
    sol = FactionId.SOL
    # Sol starts with 1 space dock on Jord
    non_home = [p for s in st.systems.values() for p in s.planets if s.kind != "home"][:2]
    non_home[0].owner = sol
    non_home[0].units = {UnitType.SPACE_DOCK: 1}
    assert not can_score_objective(st, sol, "fuel_the_war_machine")
    assert "2/3" in objective_progress_str(st, sol, "fuel_the_war_machine")

    non_home[1].owner = sol
    non_home[1].units = {UnitType.SPACE_DOCK: 1}
    assert can_score_objective(st, sol, "fuel_the_war_machine")
    assert objective_progress_str(st, sol, "fuel_the_war_machine") == "READY"


def test_gather_a_mighty_fleet() -> None:
    st = _fresh_state()
    sol = FactionId.SOL
    sol_home = FACTIONS[sol].home_system_id
    st.systems[sol_home].space_units[sol] = SpaceFleet(
        units={UnitType.DREADNOUGHT: 4, UnitType.FLAGSHIP: 1}
    )
    assert not can_score_objective(st, sol, "gather_a_mighty_fleet")
    assert "4/5" in objective_progress_str(st, sol, "gather_a_mighty_fleet")

    # Add 5th dreadnought in another system
    other_sid = next(sid for sid, s in st.systems.items() if s.kind != "home")
    st.systems[other_sid].space_units[sol] = SpaceFleet(units={UnitType.DREADNOUGHT: 1})
    assert can_score_objective(st, sol, "gather_a_mighty_fleet")
    assert objective_progress_str(st, sol, "gather_a_mighty_fleet") == "READY"


def test_master_the_laws_of_physics(monkeypatch: pytest.MonkeyPatch) -> None:
    st = _fresh_state()
    sol = FactionId.SOL
    # Register two extra blue techs temporarily to test exact 4-of-same-color rule
    monkeypatch.setitem(
        TECHNOLOGIES,
        "fleet_logistics",
        TechDef("fleet_logistics", "Fleet Logistics", TechColor.BLUE, {TechColor.BLUE: 2}, "test"),
    )
    monkeypatch.setitem(
        TECHNOLOGIES,
        "light_wave_deflector",
        TechDef("light_wave_deflector", "Light/Wave Deflector", TechColor.BLUE, {TechColor.BLUE: 3}, "test"),
    )
    # 3 blue + 2 unit upgrades -> must NOT score (unit upgrades have no color)
    st.players[sol].technologies = [
        "antimass_deflectors",
        "gravity_drive",
        "fleet_logistics",
        "carrier_ii",
        "dreadnought_ii",
    ]
    assert not can_score_objective(st, sol, "master_the_laws_of_physics")
    assert "3/4" in objective_progress_str(st, sol, "master_the_laws_of_physics")

    # 4th blue tech -> scores
    st.players[sol].technologies.append("light_wave_deflector")
    assert can_score_objective(st, sol, "master_the_laws_of_physics")
    assert objective_progress_str(st, sol, "master_the_laws_of_physics") == "READY"


def test_threaten_enemies() -> None:
    st = _fresh_state()
    sol = FactionId.SOL
    hacan = FactionId.HACAN
    sol_home = FACTIONS[sol].home_system_id
    hacan_home = FACTIONS[hacan].home_system_id

    # Clear Sol ships first
    for s in st.systems.values():
        s.space_units.pop(sol, None)

    # Ships adjacent to Sol's OWN home -> must NOT score
    adj_own = get_adjacent_systems(st, sol_home, include_wormholes=False)
    adj_rival = set(get_adjacent_systems(st, hacan_home, include_wormholes=True))
    # Pick a system adjacent to own home that is not adjacent to any rival home
    all_rival_adj: set[str] = set()
    for f in st.players:
        if f != sol:
            all_rival_adj.update(get_adjacent_systems(st, FACTIONS[f].home_system_id, include_wormholes=True))
    safe_own_adj = next(sid for sid in adj_own if sid not in all_rival_adj)
    st.systems[safe_own_adj].space_units[sol] = SpaceFleet(units={UnitType.CRUISER: 1})
    assert not can_score_objective(st, sol, "threaten_enemies")

    # Ships INSIDE rival home (distance 0, not adjacent) -> must NOT score
    st.systems[hacan_home].space_units[sol] = SpaceFleet(units={UnitType.CRUISER: 1})
    assert not can_score_objective(st, sol, "threaten_enemies")

    # Ships in system ADJACENT to rival home -> scores!
    target_adj = next(iter(adj_rival))
    st.systems[target_adj].space_units[sol] = SpaceFleet(units={UnitType.CRUISER: 1})
    assert can_score_objective(st, sol, "threaten_enemies")
    assert objective_progress_str(st, sol, "threaten_enemies") == "READY"
