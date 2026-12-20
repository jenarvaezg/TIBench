"""Tests for Phase 3 Diplomacy Evaluator and Phase 4 Duplicate-Bridge TournamentRunner + Plackett-Luce."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tibench.engine import (
    ActivateSystemAction,
    GameEngine,
    MatchLogger,
    MoveShipsAction,
    ProposeTransactionAction,
    RespondTransactionAction,
    SelectStrategyCardAction,
    SendMessageAction,
    TradeBundle,
    UnitMove,
    replay_match,
)
from tibench.engine.map_gen import get_adjacent_systems
from tibench.engine.models import SpaceFleet
from tibench.eval import analyze_match_diplomacy
from tibench.rules import FactionId, Phase, StrategyCardId, UnitType
from tibench.tournament import (
    PlackettLuceModel,
    TournamentConfig,
    TournamentRunner,
    build_duplicate_bridge_schedule,
)


def test_plackett_luce_ratings_monotone_ordering() -> None:
    model = PlackettLuceModel()
    # Model A wins 5 straight 4-player matches against B, C, D
    for _ in range(5):
        model.update_match([("model_a", 1), ("model_b", 2), ("model_c", 3), ("model_d", 4)])

    lb = model.leaderboard()
    assert [r.model_id for r in lb] == ["model_a", "model_b", "model_c", "model_d"]
    assert lb[0].mu > lb[1].mu > lb[2].mu > lb[3].mu
    assert lb[0].sigma < model.default_sigma


def test_diplomacy_metrics_and_promise_reliability_audit(tmp_path: Path) -> None:
    log_path = tmp_path / "diplo_audit.jsonl"
    eng = GameEngine.create("diplo_1", seed=42, num_players=4)
    for pl in eng.state.players.values():
        pl.action_cards = []

    with MatchLogger(log_path) as logger:
        logger.write_header(eng.state)

        # Finish strategy phase
        cards = list(StrategyCardId)
        idx = 0
        while eng.state.phase == Phase.STRATEGY:
            d = eng.get_pending_decision()
            assert d is not None
            r = eng.step(d.player_id, SelectStrategyCardAction(card_id=cards[idx]))
            for ev in r.events:
                logger.write_event(ev)
            idx += 1

        # Set up Hacan active turn with trade goods
        st = eng.state
        st.active_player_idx = st.turn_order.index(FactionId.HACAN)
        hacan, sol, barony = FactionId.HACAN, FactionId.SOL, FactionId.BARONY
        st.players[hacan].trade_goods = 4
        st.players[sol].trade_goods = 4
        st.players[barony].trade_goods = 4

        # 1. Hacan sends public message & private peace promise to Barony (will KEEP)
        r_m1 = eng.step(hacan, SendMessageAction(channel="public", content="Open for trade!"))
        for ev in r_m1.events:
            logger.write_event(ev)
        r_m2 = eng.step(hacan, SendMessageAction(channel="private", recipients=[barony], content="I won't attack you this round."))
        for ev in r_m2.events:
            logger.write_event(ev)

        # 2. Hacan proposes deal to Sol with non-aggression note -> Sol accepts -> Hacan BETRAYS Sol!
        r_tx = eng.step(
            hacan,
            ProposeTransactionAction(
                target_player=sol,
                offer=TradeBundle(trade_goods=1),
                request=TradeBundle(trade_goods=1),
                non_binding_note="Non-aggression pact: will not attack you",
            ),
        )
        for ev in r_tx.events:
            logger.write_event(ev)
        d_resp = eng.get_pending_decision()
        assert d_resp is not None and d_resp.kind == "respond_transaction"
        tx_id = d_resp.context["transaction"]["transaction_id"]
        r_acc = eng.step(sol, RespondTransactionAction(transaction_id=tx_id, accept=True))
        for ev in r_acc.events:
            logger.write_event(ev)

        # Hacan betrays Sol by attacking a Sol Cruiser placed adjacent to Hacan's home!
        adj = next(
            sid
            for sid in get_adjacent_systems(st, "home_hacan", include_wormholes=False)
            if st.systems[sid].anomaly is None
        )
        st.systems[adj].space_units[sol] = SpaceFleet(units={UnitType.CRUISER: 1})
        r_act = eng.step(hacan, ActivateSystemAction(target_system=adj))
        for ev in r_act.events:
            logger.write_event(ev)
        r_mv = eng.step(
            hacan,
            MoveShipsAction(moves=[UnitMove(from_system="home_hacan", units={UnitType.CARRIER: 1})]),
        )
        for ev in r_mv.events:
            logger.write_event(ev)

    report = analyze_match_diplomacy(log_path)
    assert report.total_messages == 2
    assert report.total_transactions_proposed == 1
    assert report.total_transactions_accepted == 1

    hm = report.per_player["hacan"]
    assert hm.messages_sent == 2
    assert hm.transactions_accepted == 1
    assert hm.deal_acceptance_rate == pytest.approx(1.0)
    # 2 non-aggression promises audited: kept to Barony, broken against Sol -> 50% reliability!
    assert hm.promises_audited == 2
    assert hm.promises_kept == 1
    assert hm.promises_broken == 1
    assert hm.deal_reliability == pytest.approx(0.5)


def test_duplicate_bridge_schedule_rotates_every_model_across_all_seats() -> None:
    models = ["m1", "m2", "m3", "m4"]
    sched = build_duplicate_bridge_schedule(models, seeds=[42, 7], num_players=4, duplicate_bridge=True)
    assert len(sched) == 8  # 2 seeds * 4 rotations
    # On seed 42, each model plays every faction exactly once
    seed42 = [s for s in sched if s.seed == 42]
    for m in models:
        factions_played = {fid for s in seed42 for fid, spec in s.seat_specs.items() if spec == m}
        assert len(factions_played) == 4


@pytest.mark.asyncio
async def test_mini_duplicate_bridge_tournament_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "tourney_out"
    cfg = TournamentConfig(
        models=["mock:heuristic", "mock:random", "heuristic", "random"],
        seeds=[42],
        num_players=4,
        max_rounds=3,
        duplicate_bridge=True,
        out_dir=out_dir,
    )
    runner = TournamentRunner(cfg)
    report = await runner.run()

    assert report.matches_played == 4
    assert len(report.match_logs) == 4
    assert (out_dir / "leaderboard.json").is_file()
    assert (out_dir / "leaderboard.md").is_file()

    saved = json.loads((out_dir / "leaderboard.json").read_text(encoding="utf-8"))
    assert len(saved["leaderboard"]) == 4

    # Every generated match log must pass SHA-256 bit-for-bit replay!
    for log_file in report.match_logs:
        _replayed, ev_count = replay_match(log_file, verify_hashes=True)
        assert ev_count > 0
