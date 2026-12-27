"""Seam 3 tests for `lite-3`: prompts, closed options, MCP, deterministic replay, and multi-seed soak."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tibench.bots import HeuristicBot, RandomBot, run_match
from tibench.engine import GameEngine, MatchLogger
from tibench.engine.models import PendingDecision, TacticalContext
from tibench.engine.replay import verify_log
from tibench.harness.options import build_closed_options
from tibench.harness.prompt_builder import ThreeBlockPromptBuilder
from tibench.mcp.session import McpMatchConfig, McpMatchSession
from tibench.rules.rulebook import lookup_rule
from tibench.rules.types import FactionId, Phase, TimingWindow, UnitType


def test_lite3_static_prompt_shared_and_scoped() -> None:
    eng3 = GameEngine.create("p_l3", seed=11, num_players=6, ruleset="lite-3")
    dec3 = eng3.get_pending_decision()
    assert dec3 is not None
    factions = list(eng3.state.players.keys())
    prompts = [ThreeBlockPromptBuilder(f, eng3.state).build_blocks(eng3.state, dec3).static_system for f in factions]
    assert len(set(prompts)) == 1, "Static prompt must be bit-for-bit identical across all seats"
    sp3 = prompts[0]
    assert "WS=" in sp3 or "war_sun" in sp3.lower()

    eng1 = GameEngine.create("p_l1", seed=11, num_players=4, ruleset="lite-1")
    dec1 = eng1.get_pending_decision()
    assert dec1 is not None
    sp1 = ThreeBlockPromptBuilder(next(iter(eng1.state.players)), eng1.state).build_blocks(eng1.state, dec1).static_system
    assert "war_sun" not in sp1.lower()
    assert "WS=" not in sp1


def test_lite3_closed_options_war_sun_and_new_reactives() -> None:
    eng = GameEngine.create(
        "opt_l3",
        seed=7,
        num_players=4,
        ruleset="lite-3",
        factions=[FactionId.MUAAT, FactionId.SOL, FactionId.HACAN, FactionId.SARDAKK],
    )
    # 1. War Sun production offered to Muaat when affordable
    eng.state.players[FactionId.MUAAT].trade_goods = 12
    dec_prod = PendingDecision(
        decision_id="d_prod",
        player_id=FactionId.MUAAT,
        kind="produce_units",
        context={"system_id": "home_muaat"},
    )
    prod_opts = build_closed_options(eng.state, dec_prod)
    assert prod_opts is not None
    assert any(
        any(UnitType.WAR_SUN in b.units for b in getattr(o.action, "builds", []))
        for o in prod_opts
    )

    # 2. War Sun movement offered to Muaat when activating adjacent system
    adj_sid = next(sid for sid in eng.state.systems if sid != "home_muaat" and eng.state.systems[sid].kind != "home")
    eng.state.tactical = TacticalContext(active_player=FactionId.MUAAT, target_system=adj_sid, stage="movement")
    # Put Muaat War Sun adjacent to target_system
    for sid, sys_obj in eng.state.systems.items():
        if sid != adj_sid and abs(sys_obj.coords[0] - eng.state.systems[adj_sid].coords[0]) <= 1 and abs(sys_obj.coords[1] - eng.state.systems[adj_sid].coords[1]) <= 1:
            if sys_obj.coords != eng.state.systems[adj_sid].coords:
                sys_obj.get_fleet(FactionId.MUAAT).units[UnitType.WAR_SUN] = 1
                break
    dec_mv = PendingDecision(decision_id="d_mv", player_id=FactionId.MUAAT, kind="move_ships", context={"system_id": adj_sid})
    mv_opts = build_closed_options(eng.state, dec_mv)
    assert mv_opts is not None
    assert any(
        any(UnitType.WAR_SUN in m.units for m in getattr(o.action, "moves", []))
        for o in mv_opts
    )
    eng.state.tactical = None

    # 3. Integrated Economy reactive option produces valid units payload
    dec_ie = PendingDecision(
        decision_id="d_ie",
        player_id=FactionId.SOL,
        kind="play_reactive",
        context={
            "window_id": "w_ie",
            "window_type": TimingWindow.AFTER_PLANET_CLAIMED.value,
            "options": ["integrated_economy"],
            "window_context": {"planet_id": "jord", "system_id": "home_sol", "max_cost": 4},
        },
    )
    ie_opts = build_closed_options(eng.state, dec_ie)
    assert ie_opts is not None
    ie_play = [o for o in ie_opts if o.action.play]
    assert len(ie_play) == 1
    assert ie_play[0].action.option_id == "integrated_economy"
    assert ie_play[0].action.params.get("units", {}).get("infantry", 0) > 0

    # 4. Exotrireme II, Nullification Field, Research Agreement, Military Support closed options
    for opt_id, wtype, wctx in [
        ("exotrireme_sacrifice", TimingWindow.AFTER_COMBAT_ROUND.value, {"system_id": "18_mecatol"}),
        ("nullification_field", TimingWindow.AFTER_SYSTEM_ACTIVATION.value, {"system_id": "18_mecatol", "active_player": "sol"}),
        ("research_agreement", TimingWindow.AFTER_TECH_RESEARCHED.value, {"tech_id": "gravity_drive", "issuer": "jol_nar"}),
        ("military_support", TimingWindow.START_OF_FACTION_TURN.value, {"issuer": "sol"}),
    ]:
        dec_r = PendingDecision(
            decision_id=f"d_{opt_id}",
            player_id=FactionId.SARDAKK,
            kind="play_reactive",
            context={"window_id": f"w_{opt_id}", "window_type": wtype, "options": [opt_id], "window_context": wctx},
        )
        r_opts = build_closed_options(eng.state, dec_r)
        assert r_opts is not None
        assert any(o.action.play and o.action.option_id == opt_id for o in r_opts)


def test_lite3_mcp_session_muaat_and_rulebook(tmp_path: Path) -> None:
    assert any(m["id"] == "war_sun" for m in lookup_rule("war_sun")["matches"])
    assert any(m["id"] == "muaat" for m in lookup_rule("muaat")["matches"])
    assert any(m["id"] == "fires_of_the_gashlai" for m in lookup_rule("fires_of_the_gashlai")["matches"])
    assert any(m["id"] == "publicize_weapon_schematics" for m in lookup_rule("publicize_weapon_schematics")["matches"])

    cfg = McpMatchConfig(
        players=4,
        seed=9,
        seat="muaat",
        ruleset="lite-3",
        max_rounds=2,
        out_dir=str(tmp_path),
    )
    sess = McpMatchSession(cfg)
    try:
        out = asyncio.run(sess.start_match())
        assert not out.is_error, out.text
        assert sess.engine is not None
        assert FactionId.MUAAT in sess.engine.state.players
        assert sess.engine.state.ruleset == "lite-3"
    finally:
        sess.close()


@pytest.mark.parametrize(
    "players,seed,mixed",
    [
        (4, 101, False),
        (4, 202, True),
        (6, 303, False),
        (6, 404, True),
    ],
)
def test_lite3_matches_replay_deterministically(tmp_path: Path, players: int, seed: int, mixed: bool) -> None:
    factions = (
        [FactionId.MUAAT, FactionId.SOL, FactionId.HACAN, FactionId.JOL_NAR]
        if players == 4 and seed == 101
        else None
    )
    engine = GameEngine.create(
        match_id=f"l3_replay_{players}p_{seed}",
        seed=seed,
        num_players=players,
        max_rounds=6,
        ruleset="lite-3",
        factions=factions,
    )
    agents = {
        fid: (HeuristicBot(seed=seed + i) if (not mixed or i % 2 == 0) else RandomBot(seed=seed + i))
        for i, fid in enumerate(engine.state.players)
    }
    log_path = tmp_path / f"l3_{players}p_{seed}.jsonl"
    with MatchLogger(log_path) as logger:
        run_match(engine, agents, logger=logger)
    assert engine.state.phase == Phase.GAME_OVER
    assert engine.state.winner is not None
    report = verify_log(log_path, resimulate=True)
    assert report.events > 0
    assert report.complete is True
    assert report.chain_verified is True
    assert report.resimulated is True
    assert report.state.phase == Phase.GAME_OVER


def test_lite3_multiseed_soak_all_factions_seen() -> None:
    seen_factions: set[FactionId] = set()
    for players in (4, 6):
        for seed in range(1, 7):
            engine = GameEngine.create(
                match_id=f"l3_soak_{players}p_{seed}",
                seed=seed,
                num_players=players,
                max_rounds=5,
                ruleset="lite-3",
            )
            seen_factions.update(engine.state.players.keys())
            agents = {
                fid: (HeuristicBot(seed=seed * 10 + i) if i % 2 == 0 else RandomBot(seed=seed * 10 + i))
                for i, fid in enumerate(engine.state.players)
            }
            run_match(engine, agents)
            assert engine.state.phase == Phase.GAME_OVER
            assert engine.state.winner is not None
            assert len(engine.state.final_rankings) == players
    assert FactionId.MUAAT in seen_factions
    assert len(seen_factions) == 9
