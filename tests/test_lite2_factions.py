"""TDD tests for #28: Faction pool (8 factions in lite-2), Winnu, Mentak, and balanced tournament draw."""

from __future__ import annotations

import asyncio
import random
from collections import Counter
from pathlib import Path

from tibench.bots import HeuristicBot, RandomBot, run_match
from tibench.engine import GameEngine
from tibench.engine.combat import auto_assign_hits, roll_space_combat_side, validate_hit_assignments
from tibench.engine.legal_domain import can_afford_custodians
from tibench.engine.models import (
    CombatContext,
    CombatDecisionAction,
    HitAssignment,
    ProposeTransactionAction,
    RespondTransactionAction,
    SpaceFleet,
    TacticalContext,
    TradeBundle,
)
from tibench.rules.factions import FACTIONS
from tibench.rules.rulesets import get_ruleset, validate_ruleset_catalog
from tibench.rules.types import FactionId, Phase, UnitType
from tibench.tournament.runner import (
    TournamentConfig,
    TournamentRunner,
    build_duplicate_bridge_schedule,
)


def test_ruleset_faction_pool_split() -> None:
    rs1 = get_ruleset("lite-1")
    rs2 = get_ruleset("lite-2")
    assert len(rs1.factions) == 6
    assert len(rs2.factions) == 8
    assert FactionId.WINNU not in rs1.factions
    assert FactionId.MENTAK not in rs1.factions
    assert FactionId.WINNU in rs2.factions
    assert FactionId.MENTAK in rs2.factions
    assert validate_ruleset_catalog(rs1) == []
    assert validate_ruleset_catalog(rs2) == []


def test_winnu_blood_ties_and_reclamation() -> None:
    eng = GameEngine.create(
        "t_winnu",
        seed=42,
        num_players=4,
        factions=[FactionId.WINNU, FactionId.SOL, FactionId.HACAN, FactionId.BARONY],
        ruleset="lite-2",
    )
    st = eng.state
    # Exhaust all of Winnu's planets & zero TG -> still affords Custodians via Blood Ties!
    for p in st.systems["home_winnu"].planets:
        p.exhausted = True
    st.players[FactionId.WINNU].trade_goods = 0
    assert can_afford_custodians(st, FactionId.WINNU) is True
    assert can_afford_custodians(st, FactionId.SOL) is False

    # Land Winnu infantry on unclaimed Mecatol Rex via tactical action
    st.phase = Phase.ACTION
    st.turn_order = [FactionId.WINNU, FactionId.SOL, FactionId.HACAN, FactionId.BARONY]
    st.active_player_idx = 0
    st.systems["18_mecatol"].space_units[FactionId.WINNU] = SpaceFleet(
        units={UnitType.CARRIER: 1, UnitType.INFANTRY: 2}
    )
    st.tactical = TacticalContext(
        active_player=FactionId.WINNU,
        target_system="18_mecatol",
        stage="invasion",
        atomic_mode=False,
        parley_checked=True,
        planned_landings=[{"planet_id": "mecatol_rex", "infantry": 2}],
    )
    eng._advance_tactical()

    # Blood Ties claimed Custodians for 0 influence (+1 VP)
    assert st.custodians_claimed is True
    assert st.custodians_claimed_by == FactionId.WINNU
    assert st.players[FactionId.WINNU].vp == 1
    # Reclamation placed 1 PDS and 1 Space Dock on Mecatol Rex at the end of the tactical action
    mec = st.systems["18_mecatol"].planets[0]
    assert mec.owner == FactionId.WINNU
    assert mec.unit_count(UnitType.PDS) == 1
    assert mec.unit_count(UnitType.SPACE_DOCK) == 1


def test_winnu_flagship_rolls_dice_equal_to_opponent_non_fighter_ships() -> None:
    eng = GameEngine.create(
        "t_winnu_fs",
        seed=42,
        num_players=4,
        factions=[FactionId.WINNU, FactionId.SOL, FactionId.HACAN, FactionId.BARONY],
        ruleset="lite-2",
    )
    st = eng.state
    sid = "18_mecatol"
    st.systems[sid].space_units = {
        FactionId.WINNU: SpaceFleet(units={UnitType.FLAGSHIP: 1}),
        FactionId.BARONY: SpaceFleet(units={UnitType.DREADNOUGHT: 2, UnitType.CRUISER: 1, UnitType.FIGHTER: 4}),
    }
    rolls, _ = roll_space_combat_side(random.Random(1), st, FactionId.WINNU, sid, False, opponent=FactionId.BARONY)
    # 3 opponent non-fighter ships -> exactly 3 dice hitting on 7 (fighters do not count!)
    assert len(rolls) == 3
    assert all(r["target"] == 7 for r in rolls)


def test_mentak_ambush_fires_at_start_of_space_combat() -> None:
    eng = GameEngine.create(
        "t_mentak_ambush",
        seed=42,
        num_players=4,
        factions=[FactionId.MENTAK, FactionId.SOL, FactionId.HACAN, FactionId.BARONY],
        ruleset="lite-2",
    )
    st = eng.state
    st.phase = Phase.ACTION
    st.turn_order = [FactionId.MENTAK, FactionId.SOL, FactionId.HACAN, FactionId.BARONY]
    st.active_player_idx = 0
    for pl in st.players.values():
        pl.action_cards = []
    sid = "18_mecatol"
    st.systems[sid].space_units = {
        FactionId.MENTAK: SpaceFleet(units={UnitType.CRUISER: 2, UnitType.DESTROYER: 1}),
        FactionId.SOL: SpaceFleet(units={UnitType.FIGHTER: 5, UnitType.CARRIER: 1}),
    }
    st.tactical = TacticalContext(
        active_player=FactionId.MENTAK,
        target_system=sid,
        stage="space_combat",
    )
    eng._pending_events.clear()
    eng._advance_tactical()
    ambush_evs = [e for e in eng._pending_events if e.event_type == "AMBUSH_RESOLVED"]
    assert len(ambush_evs) == 1
    # At most 2 cruisers/destroyers roll 1 die each (prefers the 2 cruisers)
    assert len(ambush_evs[0].payload["rolls"]) == 2
    assert all(r["unit"] == "cruiser" for r in ambush_evs[0].payload["rolls"])


def test_mentak_flagship_fourth_moon_blocks_opponent_sustain_damage() -> None:
    eng = GameEngine.create(
        "t_fourth_moon",
        seed=42,
        num_players=4,
        factions=[FactionId.MENTAK, FactionId.BARONY, FactionId.SOL, FactionId.HACAN],
        ruleset="lite-2",
    )
    st = eng.state
    sid = "18_mecatol"
    barony_fl = SpaceFleet(units={UnitType.DREADNOUGHT: 1})
    st.systems[sid].space_units = {
        FactionId.MENTAK: SpaceFleet(units={UnitType.FLAGSHIP: 1}),
        FactionId.BARONY: barony_fl,
    }
    # Without sustain_blocked: Dreadnought sustains 1 hit
    a_ok = auto_assign_hits(barony_fl, FactionId.BARONY, set(), 1, sustain_blocked=False)
    assert a_ok[0].action == "sustain"

    # With Fourth Moon (sustain_blocked=True): sustain is rejected, must destroy!
    ok, _ = validate_hit_assignments(
        barony_fl,
        FactionId.BARONY,
        set(),
        1,
        [HitAssignment(unit_type=UnitType.DREADNOUGHT, action="sustain", count=1)],
        sustain_blocked=True,
    )
    assert not ok
    a_blk = auto_assign_hits(barony_fl, FactionId.BARONY, set(), 1, sustain_blocked=True)
    assert a_blk[0].action == "destroy"

    # Also test end-to-end through GameEngine combat_assign_hits!
    st.phase = Phase.ACTION
    st.turn_order = [FactionId.MENTAK, FactionId.BARONY, FactionId.SOL, FactionId.HACAN]
    st.active_player_idx = 0
    st.tactical = TacticalContext(
        active_player=FactionId.MENTAK,
        target_system=sid,
        stage="space_combat",
        combat=CombatContext(
            system_id=sid,
            attacker=FactionId.MENTAK,
            defender=FactionId.BARONY,
            combat_type="space",
            round_num=1,
            afb_done=True,
            start_of_round_checked=1,
            round_rolled=True,
            pending_hits={FactionId.BARONY: 1},
        ),
    )
    res_bad = eng.step(
        FactionId.BARONY,
        CombatDecisionAction(assign_hits=[HitAssignment(unit_type=UnitType.DREADNOUGHT, action="sustain", count=1)]),
    )
    assert not res_bad.ok
    res_good = eng.step(
        FactionId.BARONY,
        CombatDecisionAction(assign_hits=[HitAssignment(unit_type=UnitType.DREADNOUGHT, action="destroy", count=1)]),
    )
    assert res_good.ok, res_good.error


def test_mentak_pillage_triggers_on_neighbor_tg_gain_and_transaction() -> None:
    eng = GameEngine.create(
        "t_pillage",
        seed=42,
        num_players=4,
        factions=[FactionId.MENTAK, FactionId.SOL, FactionId.HACAN, FactionId.BARONY],
        ruleset="lite-2",
    )
    st = eng.state
    # Make Mentak and Sol neighbors in Mecatol + adjacent system
    st.systems["18_mecatol"].space_units[FactionId.MENTAK] = SpaceFleet(units={UnitType.CRUISER: 1})
    st.systems["18_mecatol"].space_units[FactionId.SOL] = SpaceFleet(units={UnitType.CRUISER: 1})
    st.players[FactionId.SOL].trade_goods = 2
    st.players[FactionId.MENTAK].trade_goods = 0

    # Sol gains +2 TG (reaching 4 >= 3) -> Mentak Pillages 1 TG!
    eng._emit("TRADE_GOODS_CHANGED", FactionId.SOL, {"faction": "sol", "delta": 2})
    assert st.players[FactionId.SOL].trade_goods == 3
    assert st.players[FactionId.MENTAK].trade_goods == 1

    # Non-neighbor gaining TG -> NO pillage
    st.players[FactionId.BARONY].trade_goods = 3
    mentak_before = st.players[FactionId.MENTAK].trade_goods
    eng._emit("TRADE_GOODS_CHANGED", FactionId.BARONY, {"faction": "barony", "delta": 1})
    assert st.players[FactionId.MENTAK].trade_goods == mentak_before

    # Transaction between Sol and Hacan (both neighbors of Mentak? Make Hacan neighbor too)
    st.systems["18_mecatol"].space_units[FactionId.HACAN] = SpaceFleet(units={UnitType.CRUISER: 1})
    st.players[FactionId.SOL].trade_goods = 3
    st.players[FactionId.SOL].commodities = 1
    st.players[FactionId.HACAN].trade_goods = 0
    st.players[FactionId.HACAN].commodities = 1
    st.phase = Phase.ACTION
    st.turn_order = [FactionId.SOL, FactionId.HACAN, FactionId.MENTAK, FactionId.BARONY]
    st.active_player_idx = 0
    mentak_before_tx = st.players[FactionId.MENTAK].trade_goods
    res1 = eng.step(
        FactionId.SOL,
        ProposeTransactionAction(
            target_player=FactionId.HACAN,
            offer=TradeBundle(commodities=1),
            request=TradeBundle(commodities=1),
        ),
    )
    assert res1.ok, res1.error
    tx_id = st.pending_transaction.transaction_id
    res2 = eng.step(FactionId.HACAN, RespondTransactionAction(transaction_id=tx_id, accept=True))
    assert res2.ok, res2.error
    # Sol ended up with 4 TG (>= 3) after transaction -> Mentak pillages 1 TG from Sol!
    assert st.players[FactionId.MENTAK].trade_goods == mentak_before_tx + 1


def test_balanced_faction_pool_schedule_and_tournament_lite2(tmp_path: Path) -> None:
    # Across 2 seeds in 4p lite-2 (8-faction pool), balanced draw covers ALL 8 factions equally!
    sched = build_duplicate_bridge_schedule(
        models=["heuristic", "random"],
        seeds=[42, 101],
        num_players=4,
        duplicate_bridge=True,
        ruleset="lite-2",
    )
    seed_factions: dict[int, set[FactionId]] = {}
    for e in sched:
        seed_factions.setdefault(e.seed, set()).update(e.seat_specs.keys())
        # Duplicate bridge: every match in the same seed uses the exact same 4 drawn factions
        assert set(e.seat_specs.keys()) == seed_factions[e.seed]
    assert len(seed_factions[42]) == 4
    assert len(seed_factions[101]) == 4
    # Across 2 seeds, all 8 factions in the lite-2 pool appear exactly once per seed-block!
    all_drawn = seed_factions[42] | seed_factions[101]
    assert all_drawn == set(get_ruleset("lite-2").factions)

    # lite-1 stays fixed on FACTION_ORDER_4P
    sched1 = build_duplicate_bridge_schedule(
        models=["heuristic", "random"],
        seeds=[42, 101],
        num_players=4,
        duplicate_bridge=True,
        ruleset="lite-1",
    )
    for e in sched1:
        assert list(e.seat_specs.keys()) == [FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA]

    # Run a short 2-seed lite-2 tournament and verify faction_stats covers all 8 factions cleanly
    cfg = TournamentConfig(
        models=["heuristic", "random"],
        seeds=[42, 101],
        num_players=4,
        max_rounds=1,
        ruleset="lite-2",
        duplicate_bridge=True,
        mirror_seating=False,
        out_dir=tmp_path / "t_pool_l2",
    )
    report = asyncio.run(TournamentRunner(cfg).run())
    assert report.ruleset == "lite-2"
    assert set(report.faction_stats.keys()) == {f.value for f in get_ruleset("lite-2").factions}
    # Every faction played the exact same number of games across the 2 balanced seeds
    counts = Counter(fs["games"] for fs in report.faction_stats.values())
    assert len(counts) == 1


def test_bots_complete_full_match_with_winnu_and_mentak() -> None:
    eng = GameEngine.create(
        "t_wm_bots",
        seed=77,
        num_players=4,
        factions=[FactionId.WINNU, FactionId.MENTAK, FactionId.SOL, FactionId.BARONY],
        max_rounds=3,
        ruleset="lite-2",
    )
    agents = {
        FactionId.WINNU: HeuristicBot(seed=1),
        FactionId.MENTAK: HeuristicBot(seed=2),
        FactionId.SOL: RandomBot(seed=3),
        FactionId.BARONY: HeuristicBot(seed=4),
    }
    summary = run_match(eng, agents)
    assert summary.total_events > 50
    assert FACTIONS[FactionId.WINNU].home_system_id in eng.state.systems
    assert FACTIONS[FactionId.MENTAK].home_system_id in eng.state.systems


def test_fourth_moon_safe_fallback_and_simultaneous_round_destruction() -> None:
    from tibench.bots.base import safe_fallback_action

    eng = GameEngine.create(
        "t_fm_edge",
        seed=42,
        num_players=4,
        factions=[FactionId.MENTAK, FactionId.BARONY, FactionId.SOL, FactionId.HACAN],
        ruleset="lite-2",
    )
    st = eng.state
    sid = "18_mecatol"
    # Even if Mentak's Fourth Moon was just destroyed earlier in the same simultaneous round,
    # mentak_fourth_moon_active=True keeps Barony from sustaining damage!
    st.systems[sid].space_units = {
        FactionId.BARONY: SpaceFleet(units={UnitType.DREADNOUGHT: 1}),
    }
    st.phase = Phase.ACTION
    st.turn_order = [FactionId.MENTAK, FactionId.BARONY, FactionId.SOL, FactionId.HACAN]
    st.active_player_idx = 0
    st.tactical = TacticalContext(
        active_player=FactionId.MENTAK,
        target_system=sid,
        stage="space_combat",
        combat=CombatContext(
            system_id=sid,
            attacker=FactionId.MENTAK,
            defender=FactionId.BARONY,
            combat_type="space",
            round_num=1,
            afb_done=True,
            ambush_done=True,
            mentak_fourth_moon_active=True,
            start_of_round_checked=1,
            round_rolled=True,
            pending_hits={FactionId.BARONY: 1},
        ),
    )
    dec = eng.get_pending_decision()
    assert dec is not None and dec.context.get("sustain_blocked") is True
    # safe_fallback_action MUST emit a legal destroy action, never sustain!
    fb = safe_fallback_action(st, dec)
    res = eng.step(FactionId.BARONY, fb)
    assert res.ok, res.error
    assert not st.systems[sid].has_ships(FactionId.BARONY)


def test_mentak_ambush_wiping_enemy_fleet_skips_afb() -> None:
    eng = GameEngine.create(
        "t_amb_kill",
        seed=42,
        num_players=4,
        factions=[FactionId.MENTAK, FactionId.SOL, FactionId.HACAN, FactionId.BARONY],
        ruleset="lite-2",
    )
    st = eng.state
    st.phase = Phase.ACTION
    st.turn_order = [FactionId.MENTAK, FactionId.SOL, FactionId.HACAN, FactionId.BARONY]
    st.active_player_idx = 0
    for pl in st.players.values():
        pl.action_cards = []
    sid = "18_mecatol"
    # Seed 42 rolls hits on Mentak's 2 cruisers; Sol only has 1 destroyer -> Ambush wipes Sol out!
    st.systems[sid].space_units = {
        FactionId.MENTAK: SpaceFleet(units={UnitType.CRUISER: 2, UnitType.DESTROYER: 1}),
        FactionId.SOL: SpaceFleet(units={UnitType.DESTROYER: 1}),
    }
    st.tactical = TacticalContext(
        active_player=FactionId.MENTAK,
        target_system=sid,
        stage="space_combat",
    )
    eng._pending_events.clear()
    eng._advance_tactical()
    amb_evs = [e for e in eng._pending_events if e.event_type == "AMBUSH_RESOLVED"]
    afb_evs = [e for e in eng._pending_events if e.event_type == "AFB_RESOLVED"]
    assert len(amb_evs) == 1 and amb_evs[0].payload["hits"] >= 1
    assert afb_evs == []  # Combat ended immediately; no spurious AFB against empty space!


def test_mcp_rejects_too_many_seats_on_lite2() -> None:
    import pytest

    from tibench.mcp.session import McpMatchConfig, validate_mcp_config

    with pytest.raises(ValueError, match="exceeding 4 players"):
        validate_mcp_config(
            McpMatchConfig(
                players=4,
                seed=42,
                ruleset="lite-2",
                mcp_seats={"sol": "a", "hacan": "b", "barony": "c", "winnu": "d", "mentak": "e"},
            )
        )
