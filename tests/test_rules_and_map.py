"""Unit tests for TI4-Lite v1 declarative rules and hex map generation."""

from __future__ import annotations

from tibench.engine import GameEngine
from tibench.engine.map_gen import can_ship_reach, get_adjacent_systems, hex_distance
from tibench.engine.models import ActiveLaw
from tibench.rules import (
    FACTIONS,
    OBJECTIVES,
    PROMISSORY_NOTES,
    STRATEGY_CARDS,
    TECHNOLOGIES,
    AnomalyType,
    FactionId,
    ObjectiveStage,
    WormholeType,
    get_ruleset,
)
from tibench.rules.cards import FACTION_PROMISSORY_NOTES


def test_rules_catalog_counts() -> None:
    rs1 = get_ruleset("lite-1")
    assert len(rs1.factions) == 6
    assert len(rs1.technologies) == 12
    assert len(STRATEGY_CARDS) == 8
    assert len(rs1.action_cards) == 18
    assert len(rs1.build_action_card_deck()) == 30
    generic_notes = set(PROMISSORY_NOTES) - set(FACTION_PROMISSORY_NOTES.values())
    assert len(generic_notes) == 4
    assert not rs1.flags.faction_promissory_notes
    assert len(PROMISSORY_NOTES) == 13
    assert len(rs1.agendas) == 15

    assert len(rs1.stage_i_objectives) == 10
    assert len(rs1.stage_ii_objectives) == 10
    sec_act = [o for oid in rs1.secret_objectives if (o := OBJECTIVES[oid]).stage == ObjectiveStage.SECRET_ACTION]
    sec_sta = [o for oid in rs1.secret_objectives if (o := OBJECTIVES[oid]).stage == ObjectiveStage.SECRET_STATUS]
    assert len(sec_act) == 5
    assert len(sec_sta) == 5

    # Every faction's starting technologies must exist in the compact v1 tree
    for fid, fdef in FACTIONS.items():
        for tid in fdef.starting_techs:
            assert tid in TECHNOLOGIES, f"{fid} starting tech {tid} missing from TECHNOLOGIES"


def test_galaxy_topology_4p_and_6p() -> None:
    eng6 = GameEngine.create("m6", seed=123, num_players=6)
    assert len(eng6.state.systems) == 37
    assert eng6.state.systems["18_mecatol"].coords == (0, 0)
    homes6 = [s for s in eng6.state.systems.values() if s.kind == "home"]
    assert len(homes6) == 6
    for h in homes6:
        assert hex_distance(h.coords, (0, 0)) == 3
        for adj_id in get_adjacent_systems(eng6.state, h.system_id, include_wormholes=False):
            assert eng6.state.systems[adj_id].anomaly != AnomalyType.SUPERNOVA

    eng4 = GameEngine.create("m4", seed=123, num_players=4)
    assert len(eng4.state.systems) == 25
    homes4 = [s for s in eng4.state.systems.values() if s.kind == "home"]
    assert len(homes4) == 4
    # In 4p games, strategy_pick_queue has 2 picks per player = 8 picks
    assert len(eng4.state.strategy_pick_queue) == 8


def test_wormhole_adjacency_and_travel_ban() -> None:
    eng = GameEngine.create("wh", seed=7, num_players=6)
    alphas = [sid for sid, s in eng.state.systems.items() if s.wormhole == WormholeType.ALPHA]
    if len(alphas) >= 2:
        a, b = alphas[0], alphas[1]
        assert b in get_adjacent_systems(eng.state, a, include_wormholes=True)
        eng.state.active_laws.append(ActiveLaw(agenda_id="enforced_travel_ban", elected_outcome="for"))
        if hex_distance(eng.state.systems[a].coords, eng.state.systems[b].coords) > 1:
            # Enforced Travel Ban only blocks wormholes for movement; other adjacency (neighbours, abilities) keeps them.
            assert b not in get_adjacent_systems(eng.state, a, include_wormholes=True, for_movement=True)
            assert b in get_adjacent_systems(eng.state, a, include_wormholes=True)


def test_anomaly_movement_rules() -> None:
    eng = GameEngine.create("anom", seed=99, num_players=6)
    st = eng.state
    home_sardakk = FACTIONS[FactionId.SARDAKK].home_system_id
    adj_id = get_adjacent_systems(st, home_sardakk, include_wormholes=False)[0]

    # Supernova blocks everyone
    st.systems[adj_id].anomaly = AnomalyType.SUPERNOVA
    ok, _ = can_ship_reach(st, FactionId.SARDAKK, home_sardakk, adj_id, move_value=2)
    assert not ok

    # Asteroid field blocks Sardakk (no Antimass) but allows Sol (has Antimass)
    st.systems[adj_id].anomaly = AnomalyType.ASTEROID_FIELD
    ok_sardakk, _ = can_ship_reach(st, FactionId.SARDAKK, home_sardakk, adj_id, move_value=2)
    assert not ok_sardakk
    st.players[FactionId.SARDAKK].technologies.append("antimass_deflectors")
    ok_after, _ = can_ship_reach(st, FactionId.SARDAKK, home_sardakk, adj_id, move_value=2)
    assert ok_after
