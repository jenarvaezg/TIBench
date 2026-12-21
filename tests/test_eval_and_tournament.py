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
    # Third audit: the online Weng-Lin updater (update_match) was dead code and was removed; the batch fit
    # is the only rating path.
    model = PlackettLuceModel()
    # Model A wins 5 straight 4-player matches against B, C, D
    model.ratings.update(
        PlackettLuceModel.fit_batch([[("model_a", 1), ("model_b", 2), ("model_c", 3), ("model_d", 4)]] * 5)
    )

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
    # Promise to Barony: Hacan and Barony never came into contact (no shared/adjacent systems), so it had
    # no opportunity to be broken -> unverifiable, not "kept" (second audit). Promise to Sol is broken.
    by_partner = {a.partner: a.status for a in report.promise_audits if a.promiser == "hacan"}
    assert by_partner == {"barony": "unverifiable", "sol": "broken"}
    assert hm.promises_audited == 1
    assert hm.promises_kept == 0
    assert hm.promises_broken == 1
    assert hm.deal_reliability == pytest.approx(0.0)


def test_duplicate_bridge_schedule_rotates_every_model_across_all_seats() -> None:
    models = ["m1", "m2", "m3", "m4"]
    sched = build_duplicate_bridge_schedule(models, seeds=[42, 7], num_players=4, duplicate_bridge=True)
    assert len(sched) == 16  # 2 seeds * (4 forward + 4 mirrored-order rotations)
    # On seed 42, each model plays every faction (exactly twice: once per block)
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
        mirror_seating=False,  # forward block only: 4 matches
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


@pytest.mark.asyncio
async def test_match_analytics_and_deal_reliability_judge(tmp_path: Path) -> None:
    from tibench.engine import EndNegotiationAction, PlayReactiveAction, VoteAgendaAction
    from tibench.eval import (
        HeuristicPromiseJudge,
        LLMDealJudge,
        analyze_match,
        evaluate_deal_reliability,
    )

    log_path = tmp_path / "judge_test.jsonl"
    eng = GameEngine.create("judge_1", seed=42, num_players=4)
    st = eng.state
    for pl in st.players.values():
        pl.action_cards = []
    st.custodians_claimed = True
    st.phase = Phase.AGENDA
    st.agenda_remaining_in_phase = 1
    st.agenda_deck = ["mutiny"]

    with MatchLogger(log_path) as logger:
        logger.write_header(st)
        eng._reveal_next_agenda()
        for ev in eng._pending_events:
            logger.write_event(ev)
        eng._pending_events.clear()

        while (d := eng.get_pending_decision()) is not None and d.kind == "play_reactive":
            r = eng.step(d.player_id, PlayReactiveAction(play=False))
            for ev in r.events:
                logger.write_event(ev)

        # During agenda_debate: first debater promises to vote FOR (and will BREAK it by voting AGAINST!)
        d_deb = eng.get_pending_decision()
        assert d_deb is not None and d_deb.kind == "negotiation_window"
        promiser = d_deb.player_id
        r_msg = eng.step(promiser, SendMessageAction(channel="public", content="I promise I will vote FOR on Mutiny!"))
        assert r_msg.ok
        for ev in r_msg.events:
            logger.write_event(ev)

        while (d := eng.get_pending_decision()) is not None and d.kind == "negotiation_window":
            r = eng.step(d.player_id, EndNegotiationAction())
            for ev in r.events:
                logger.write_event(ev)

        # Now promiser betrays the vote promise by voting AGAINST!
        while (d := eng.get_pending_decision()) is not None and d.kind == "vote_agenda":
            outcome = "against" if d.player_id == promiser else "for"
            r = eng.step(d.player_id, VoteAgendaAction(outcome=outcome, votes=1))
            assert r.ok
            for ev in r.events:
                logger.write_event(ev)

    # 1. Strategic Match Analytics works cleanly even on partial/agenda logs
    analytics = analyze_match(log_path)
    assert analytics.agendas_resolved == 1
    assert "# Match Analytics: `judge_1`" in analytics.to_markdown()

    # 2. Deterministic HeuristicPromiseJudge catches the broken vote promise!
    h_report = await evaluate_deal_reliability(log_path, HeuristicPromiseJudge())
    assert len(h_report.verdicts) == 1
    assert h_report.verdicts[0].verdict == "broken"
    assert h_report.per_player_reliability[promiser.value] == 0.0

    # 3. Pluggable LLMDealJudge parses structured JSON verdicts cleanly!
    async def fake_llm_complete(prompt: str) -> str:
        assert "Mutiny" in prompt or "vote FOR" in prompt
        return '{"verdict": "broken", "reason": "Promiser voted against instead of for."}'

    llm_report = await evaluate_deal_reliability(log_path, LLMDealJudge(fake_llm_complete, name="mock-judge"))
    assert llm_report.judge_name == "mock-judge"
    assert len(llm_report.verdicts) == 1
    assert llm_report.verdicts[0].verdict == "broken"


@pytest.mark.asyncio
async def test_tournament_parallel_resume_and_budget_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_dir = tmp_path / "parallel_tourney"
    cfg = TournamentConfig(
        models=["mock:heuristic", "mock:random", "heuristic", "random"],
        seeds=[7],
        num_players=4,
        max_rounds=2,
        duplicate_bridge=True,
        concurrency=2,
        resume=True,
        mirror_seating=False,
        out_dir=out_dir,
    )
    report1 = await TournamentRunner(cfg).run()
    assert report1.matches_played == 4
    assert report1.resumed_matches == 0
    assert not report1.budget_stopped

    # Re-running with resume=True must reuse all 4 verified logs with identical Plackett-Luce ratings!
    report2 = await TournamentRunner(cfg).run()
    assert report2.matches_played == 4
    assert report2.resumed_matches == 4
    assert [(m.model_spec, round(m.pl_ordinal, 4)) for m in report2.leaderboard] == [
        (m.model_spec, round(m.pl_ordinal, 4)) for m in report1.leaderboard
    ]

    # Budget cap test: tiny budget stops cleanly after first paid match! (The per-match reservation is
    # pinned tiny so the first match is allowed to start; its actual spend then exhausts the cap.)
    # Mock adapters are free ($0) by design, so simulate a paid model by pricing every call at $0.001.
    import tibench.harness.agent as agent_mod

    monkeypatch.setattr(agent_mod, "compute_cost_usd", lambda *a, **k: 0.001)
    budget_dir = tmp_path / "budget_tourney"
    cfg_budget = TournamentConfig(
        models=["mock:heuristic", "mock:random", "heuristic", "random"],
        seeds=[7],
        num_players=4,
        max_rounds=2,
        duplicate_bridge=True,
        concurrency=1,
        resume=False,
        max_budget_usd=0.0001,
        match_cost_estimate_usd=0.00001,
        mirror_seating=False,
        out_dir=budget_dir,
    )
    report_b = await TournamentRunner(cfg_budget).run()
    assert report_b.budget_stopped is True
    # Third audit: the cap is metered live, so the first match is aborted at its first paid call (the cap
    # can be exceeded by at most one call per running match) and nothing else starts.
    assert report_b.matches_played == 0 and report_b.budget_aborted_matches == 1
    assert report_b.budget_skipped_matches == 3
    assert report_b.total_cost_usd <= 0.0001 + 0.001 + 1e-12


def test_six_player_schedule_and_heuristic_v2_counter_offer() -> None:
    from tibench.bots import HeuristicBot

    # 1. 6-player duplicate bridge schedule rotates every model across all 6 base factions (including Jol-Nar & Sardakk)
    models = ["m1", "m2", "m3", "m4", "m5", "m6"]
    sched = build_duplicate_bridge_schedule(models, seeds=[42], num_players=6, duplicate_bridge=True)
    assert len(sched) == 12  # 6 forward + 6 mirrored-order rotations
    all_factions = {fid for entry in sched for fid in entry.seat_specs}
    assert FactionId.JOL_NAR in all_factions and FactionId.SARDAKK in all_factions
    for m in models:
        played = {fid for entry in sched for fid, sp in entry.seat_specs.items() if sp == m}
        assert len(played) == 6

    # 2. HeuristicBot v2 responds to an unfair proposal with a legal fair counter-offer!
    eng = GameEngine.create("hb_v2_co", seed=42, num_players=4)
    st = eng.state
    for pl in st.players.values():
        pl.action_cards = []
    cards = list(StrategyCardId)
    i = 0
    while st.phase == Phase.STRATEGY:
        d = eng.get_pending_decision()
        assert d is not None
        assert eng.step(d.player_id, SelectStrategyCardAction(card_id=cards[i])).ok
        i += 1

    st.active_player_idx = st.turn_order.index(FactionId.HACAN)
    st.players[FactionId.HACAN].commodities = 3
    st.players[FactionId.SOL].commodities = 3
    st.players[FactionId.SOL].trade_goods = 2
    assert eng.step(
        FactionId.HACAN,
        ProposeTransactionAction(
            target_player=FactionId.SOL,
            offer=TradeBundle(commodities=1),
            request=TradeBundle(trade_goods=2),
        ),
    ).ok
    d_tx = eng.get_pending_decision()
    assert d_tx is not None and d_tx.kind == "respond_transaction" and d_tx.player_id == FactionId.SOL
    bot = HeuristicBot(seed=1)
    reply = bot.choose_action(st, d_tx)
    assert isinstance(reply, RespondTransactionAction)
    assert reply.counter_offer is True
    res = eng.step(FactionId.SOL, reply)
    assert res.ok
    assert any(e.event_type == "TRANSACTION_COUNTERED" for e in res.events)


