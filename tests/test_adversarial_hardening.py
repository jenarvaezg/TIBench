"""Regression tests for P0/P1 findings uncovered by the 3 adversarial subagent audits."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tibench.bots import HeuristicBot
from tibench.engine import (
    CombatDecisionAction,
    CommitGroundForcesAction,
    GameEngine,
    HitAssignment,
    Landing,
    ResolveSecondaryAction,
    ScoreObjectiveAction,
    UnitBuild,
)
from tibench.engine.combat import auto_assign_hits, validate_hit_assignments
from tibench.engine.models import CombatContext, SpaceFleet, TacticalContext
from tibench.eval import (
    HeuristicPromiseJudge,
    LLMDealJudge,
    analyze_match,
    evaluate_deal_reliability,
)
from tibench.harness import ThreeBlockPromptBuilder, lookup_pricing
from tibench.harness.adapters import _extract_fallback_tool_call
from tibench.harness.options import build_closed_options
from tibench.harness.tools import parse_tool_call
from tibench.rules import FactionId, Phase, StrategyCardId, UnitType, WormholeType
from tibench.tournament import (
    PlackettLuceModel,
    TournamentConfig,
    TournamentRunner,
    build_duplicate_bridge_schedule,
)

# ---------------------------------------------------------------------------
# Pillar 1: Engine & Rules P0 Regression Tests
# ---------------------------------------------------------------------------


def test_engine_blocks_unowned_secret_as_public_and_atomic_score_validation() -> None:
    eng = GameEngine.create("p0_score", seed=42, num_players=4)
    st = eng.state
    st.phase = Phase.STATUS
    st.status_score_queue = [FactionId.SOL]
    st.revealed_public_objectives = ["erect_a_monument"]
    sol = st.players[FactionId.SOL]
    sol.trade_goods = 20
    sol.secret_objectives = []
    # Put ships in 6 systems so control_the_region would pass condition check if unguarded
    for sid in list(st.systems.keys())[:6]:
        st.systems[sid].get_fleet(FactionId.SOL).units[UnitType.CRUISER] = 1

    # 1. Exploit blocked: cannot pass a Secret Objective ID as public_objective_id!
    r1 = eng.step(FactionId.SOL, ScoreObjectiveAction(public_objective_id="control_the_region"))
    assert not r1.ok
    assert r1.error is not None and r1.error.error == "INVALID_OBJECTIVE"
    assert sol.vp == 0

    # 2. Emit-before-fail blocked: valid public + invalid secret MUST NOT mutate VP/TG!
    vp_before, tg_before = sol.vp, sol.trade_goods
    r2 = eng.step(
        FactionId.SOL,
        ScoreObjectiveAction(public_objective_id="erect_a_monument", secret_objective_id="control_the_region"),
    )
    assert not r2.ok
    assert sol.vp == vp_before
    assert sol.trade_goods == tg_before
    assert FactionId.SOL in st.status_score_queue


def test_engine_units_destroyed_preserves_undamaged_dreadnought() -> None:
    eng = GameEngine.create("p0_dmg", seed=42, num_players=4)
    st = eng.state
    sid = "18_mecatol"
    fl = st.systems[sid].get_fleet(FactionId.SOL)
    fl.units[UnitType.DREADNOUGHT] = 2
    fl.damaged[UnitType.DREADNOUGHT] = 1

    # Destroying the damaged dreadnought via Direct Hit must leave 1 UNDAMAGED dreadnought!
    eng._emit(
        "UNITS_DESTROYED",
        FactionId.SOL,
        {
            "faction": FactionId.SOL.value,
            "system_id": sid,
            "units": {UnitType.DREADNOUGHT.value: 1},
            "damaged_destroyed": {UnitType.DREADNOUGHT.value: 1},
        },
    )
    assert fl.count(UnitType.DREADNOUGHT) == 1
    assert fl.damaged.get(UnitType.DREADNOUGHT, 0) == 0


def test_engine_graviton_laser_spills_excess_hits_to_fighters() -> None:
    fl = SpaceFleet(units={UnitType.CARRIER: 1, UnitType.FIGHTER: 2})
    # 2 hits with Graviton Laser System (non_fighter_only=True): 1 hits Carrier, excess 1 spills to Fighter!
    auto = auto_assign_hits(fl, FactionId.SOL, set(), hits=2, non_fighter_only=True)
    ok, msg = validate_hit_assignments(fl, FactionId.SOL, set(), hits=2, assignments=auto, non_fighter_only=True)
    assert ok, msg
    counts = {a.unit_type: a.count for a in auto}
    assert counts[UnitType.CARRIER] == 1
    assert counts[UnitType.FIGHTER] == 1

    # Assigning only to Fighters when Carrier is alive must fail!
    bad = [HitAssignment(unit_type=UnitType.FIGHTER, action="destroy", count=2)]
    ok_bad, _ = validate_hit_assignments(fl, FactionId.SOL, set(), hits=2, assignments=bad, non_fighter_only=True)
    assert not ok_bad


def test_engine_attacker_can_retreat_after_defender_declines_and_no_false_flagship_secret() -> None:
    eng = GameEngine.create("p0_retreat", seed=42, num_players=4)
    st = eng.state
    st.phase = Phase.ACTION
    st.turn_order = [FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA]
    st.active_player_idx = 0
    sid = "18_mecatol"
    # Give both Sol and Hacan valid adjacent retreat systems
    from tibench.engine.map_gen import get_adjacent_systems

    adjs = [a for a in get_adjacent_systems(st, sid, include_wormholes=True) if st.systems[a].anomaly is None]
    assert len(adjs) >= 2
    st.systems[adjs[0]].get_fleet(FactionId.HACAN).units[UnitType.CRUISER] = 1
    st.systems[adjs[1]].get_fleet(FactionId.SOL).units[UnitType.CRUISER] = 1

    st.systems[sid].get_fleet(FactionId.SOL).units[UnitType.FLAGSHIP] = 1
    st.systems[sid].get_fleet(FactionId.HACAN).units[UnitType.DREADNOUGHT] = 1
    st.players[FactionId.HACAN].secret_objectives = ["destroy_their_greatest_ship"]

    st.tactical = TacticalContext(
        active_player=FactionId.SOL,
        target_system=sid,
        stage="space_combat",
        combat=CombatContext(
            system_id=sid,
            attacker=FactionId.SOL,
            defender=FactionId.HACAN,
            combat_type="space",
            round_num=1,
            afb_done=True,
            start_of_round_checked=1,
            round_rolled=True,
            attacker_had_flagship=True,
            defender_had_flagship=False,
        ),
    )

    # Defender (Hacan) is prompted first and declines retreat
    d1 = eng.get_pending_decision()
    assert d1 is not None and d1.kind == "combat_retreat" and d1.player_id == FactionId.HACAN
    r1 = eng.step(FactionId.HACAN, CombatDecisionAction(retreat_to=None))
    assert r1.ok

    # Attacker (Sol) MUST now be prompted to retreat (was previously skipped!)
    d2 = eng.get_pending_decision()
    assert d2 is not None and d2.kind == "combat_retreat" and d2.player_id == FactionId.SOL
    r2 = eng.step(FactionId.SOL, CombatDecisionAction(retreat_to=adjs[1]))
    assert r2.ok

    # Retreating Sol's Flagship must NOT award destroy_their_greatest_ship to Hacan!
    assert "destroy_their_greatest_ship" not in st.players[FactionId.HACAN].scored_objectives
    assert st.players[FactionId.HACAN].vp == 0


def test_engine_duplicate_planet_and_blockaded_dock_exploits_blocked() -> None:
    eng = GameEngine.create("p0_dups", seed=42, num_players=4)
    st = eng.state
    st.phase = Phase.ACTION
    st.turn_order = [FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA]
    st.active_player_idx = 0
    home_sol = "home_sol"
    jord = st.systems[home_sol].planets[0].planet_id
    st.players[FactionId.SOL].trade_goods = 20

    # 1. Duplicate UnitBuild entries on same Space Dock must be aggregated against prod_cap (4+2=6)
    ok_dup, err_dup = eng._validate_and_execute_production(
        FactionId.SOL,
        home_sol,
        [
            UnitBuild(planet_id=jord, units={UnitType.INFANTRY: 4}),
            UnitBuild(planet_id=jord, units={UnitType.INFANTRY: 4}),
        ],
        [],
        0,
    )
    assert not ok_dup and err_dup is not None and err_dup[0] == "PRODUCTION_LIMIT_EXCEEDED"

    # 2. Blockaded Space Dock rejects producing ships (allows Infantry only)
    st.systems[home_sol].get_fleet(FactionId.BARONY).units[UnitType.CRUISER] = 1
    ok_blk, err_blk = eng._validate_and_execute_production(
        FactionId.SOL, home_sol, [UnitBuild(planet_id=jord, units={UnitType.DESTROYER: 1})], [], 0
    )
    assert not ok_blk and err_blk is not None and err_blk[0] == "SPACE_DOCK_BLOCKADED"

    # 3. Duplicate planet_id in CommitGroundForcesAction rejected
    st.systems["18_mecatol"].get_fleet(FactionId.SOL).units[UnitType.INFANTRY] = 3
    st.tactical = TacticalContext(
        active_player=FactionId.SOL, target_system="18_mecatol", stage="invasion", awaiting_landings=True
    )
    r_land = eng.step(
        FactionId.SOL,
        CommitGroundForcesAction(
            landings=[Landing(planet_id="mecatol_rex", infantry=1), Landing(planet_id="mecatol_rex", infantry=1)]
        ),
    )
    assert not r_land.ok and r_land.error is not None and r_land.error.error == "DUPLICATE_PLANET"


def test_engine_4p_map_guarantees_alpha_and_beta_wormholes() -> None:
    for seed in range(1, 25):
        eng = GameEngine.create(f"wh_{seed}", seed=seed, num_players=4, hash_events=False)
        whs = {s.wormhole for s in eng.state.systems.values() if s.wormhole is not None}
        assert WormholeType.ALPHA in whs, f"Missing ALPHA wormhole on seed={seed}"
        assert WormholeType.BETA in whs, f"Missing BETA wormhole on seed={seed}"


# ---------------------------------------------------------------------------
# Pillar 2: Harness, Options, Caching & Adapters P0 Regression Tests
# ---------------------------------------------------------------------------


def test_harness_warfare_secondary_real_builds_and_anthropic_cache_stability() -> None:
    eng = GameEngine.create("p0_harness", seed=42, num_players=6)
    st = eng.state
    builder = ThreeBlockPromptBuilder(FactionId.SOL, st)
    dec0 = eng.get_pending_decision()
    assert dec0 is not None
    b_start = builder.build_blocks(st, dec0)
    assert b_start.round_static_context != ""

    # Emit a mid-round public event (strategy card pick) -> round_static_context MUST remain byte-identical!
    r_pick = eng.step(dec0.player_id, build_closed_options(st, dec0)[0].action)
    assert r_pick.ok
    builder.observe_events(r_pick.events, st)
    dec1 = eng.get_pending_decision()
    assert dec1 is not None
    b_mid = builder.build_blocks(st, dec1)
    assert b_mid.round_static_context == b_start.round_static_context
    assert b_mid.round_events_log != b_start.round_events_log

    # Warfare secondary must offer real Home Space Dock builds with Decline LAST!
    from tibench.engine.models import PendingDecision

    wf_dec = PendingDecision(
        decision_id="wf_sec",
        kind="resolve_secondary",
        player_id=FactionId.SOL,
        context={"card_id": StrategyCardId.WARFARE.value},
    )
    wf_opts = build_closed_options(st, wf_dec)
    assert wf_opts is not None and len(wf_opts) >= 2
    assert isinstance(wf_opts[0].action, ResolveSecondaryAction)
    assert wf_opts[0].action.accept is True
    assert wf_opts[0].action.params.get("builds")
    assert wf_opts[-1].action.accept is False  # Decline MUST be last!

    # Malformed tool JSON must return retryable error, NEVER silent empty MoveShipsAction!
    kind, payload, err = parse_tool_call(
        "__MALFORMED_JSON__", {"raw_tool": "move_ships", "error": "Unterminated string"}, "move_ships"
    )
    assert kind is None and payload is None and err is not None and err.error == "MALFORMED_TOOL_JSON"

    # OpenRouter vendor/model prefix must resolve exact pricing (not fallback!)
    assert lookup_pricing("anthropic/claude-haiku-4-5", provider="openrouter") == lookup_pricing("claude-haiku-4-5")

    # Third audit: the text fallback is strict - prose around a call is never turned into a call
    tname, targs = _extract_fallback_tool_call(
        'Thinking {"note": "x"} then calling choose_option({"option_id": "OPT_0"}) done {"tail": 1}'
    )
    assert (tname, targs) == (None, {})
    assert _extract_fallback_tool_call('choose_option({"option_id": "OPT_0"})') == ("choose_option", {"option_id": "OPT_0"})


# ---------------------------------------------------------------------------
# Pillar 3: Eval, Diplomacy Judge, Ratings, Tournament & Bot P0 Regression Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_judge_negation_elect_player_bilateral_and_planet_theft(tmp_path: Path) -> None:
    log_path = tmp_path / "judge_edge.jsonl"
    records = [
        {
            "record_type": "match_header",
            "match_id": "j_edge",
            "seed": 1,
            "num_players": 4,
            "initial_state": {"players": {"sol": {}, "hacan": {}, "barony": {}, "xxcha": {}}},
        },
        # 1. Negation: "I will NOT vote for Mutiny" -> voting "against" is KEPT (not broken!)
        {
            "record_type": "event",
            "seq": 1,
            "round": 2,
            "event_type": "DIPLOMACY_MESSAGE_SENT",
            "actor": "sol",
            "payload": {"sender": "sol", "channel": "public", "recipients": ["hacan"], "content": "I will NOT vote for Mutiny."},
        },
        {
            "record_type": "event",
            "seq": 2,
            "round": 2,
            "event_type": "AGENDA_VOTED",
            "actor": "sol",
            "payload": {"faction": "sol", "outcome": "against", "votes": 2},
        },
        # 2. Question must be unverifiable (not a commitment!)
        {
            "record_type": "event",
            "seq": 3,
            "round": 2,
            "event_type": "DIPLOMACY_MESSAGE_SENT",
            "actor": "barony",
            "payload": {"sender": "barony", "channel": "private", "recipients": ["xxcha"], "content": "Will you agree to a truce?"},
        },
        # 3. Accepted mutual truce "this round": acceptor (xxcha) steals barony's undefended planet in R2 -> BROKEN for xxcha!
        {
            "record_type": "event",
            "seq": 4,
            "round": 2,
            "event_type": "TRANSACTION_RESOLVED",
            "actor": "xxcha",
            "payload": {
                "transaction_id": "tx1",
                "proposer": "barony",
                "target": "xxcha",
                "accepted": True,
                "non_binding_note": "Mutual commodity wash and non-aggression truce this round",
            },
        },
        {
            "record_type": "event",
            "seq": 5,
            "round": 2,
            "event_type": "PLANET_CLAIMED",
            "actor": "xxcha",
            "payload": {"faction": "xxcha", "planet_id": "meer", "previous_owner": "barony"},
        },
        # R3 combat by barony AFTER "this round" (R2) truce expired -> barony KEPT R2 truce!
        {
            "record_type": "event",
            "seq": 6,
            "round": 3,
            "event_type": "COMBAT_STARTED",
            "actor": "barony",
            "payload": {"attacker": "barony", "defender": "xxcha", "system_id": "26"},
        },
        # 4. Mecatol double-count regression: two PHASE_CHANGED(status) in Round 2 -> only 1 mecatol_control_round!
        {
            "record_type": "event",
            "seq": 7,
            "round": 2,
            "event_type": "PLANET_CLAIMED",
            "actor": "sol",
            "payload": {"faction": "sol", "planet_id": "mecatol_rex", "previous_owner": None},
        },
        {"record_type": "event", "seq": 8, "round": 2, "event_type": "PHASE_CHANGED", "actor": None, "payload": {"phase": "status"}},
        {"record_type": "event", "seq": 9, "round": 2, "event_type": "PHASE_CHANGED", "actor": None, "payload": {"phase": "status"}},
    ]
    log_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    rep = await evaluate_deal_reliability(log_path, HeuristicPromiseJudge())
    by_key = {(v.seq, v.promiser): v.verdict for v in rep.verdicts}
    assert by_key[(1, "sol")] == "kept"
    assert by_key[(3, "barony")] == "unverifiable"
    assert by_key[(4, "xxcha")] == "broken"  # Acceptor caught stealing undefended planet!
    assert by_key[(4, "barony")] == "kept"   # "this round" (R2) truce expired before R3!

    # LLMDealJudge fallback telemetry flag
    async def broken_llm(_p: str) -> str:
        raise RuntimeError("simulated outage")

    llm_rep = await evaluate_deal_reliability(log_path, LLMDealJudge(broken_llm))
    assert [v.verdict for v in llm_rep.verdicts] == [v.verdict for v in rep.verdicts]
    # Third audit: the LLM reviews every verdict (hard evidence included), so with a failing LLM every
    # verdict falls back to the heuristic; with review_hard_evidence=False hard evidence is final.
    flags = {(v.seq, v.promiser): v.fallback_used for v in llm_rep.verdicts}
    assert flags[(4, "xxcha")] is True and flags[(4, "barony")] is True
    final_rep = await evaluate_deal_reliability(log_path, LLMDealJudge(broken_llm, review_hard_evidence=False))
    flags = {(v.seq, v.promiser): v.fallback_used for v in final_rep.verdicts}
    assert flags[(4, "xxcha")] is False
    assert flags[(4, "barony")] is True

    # Mecatol control counted ONCE per round (not 2x!)
    analytics = analyze_match(log_path)
    assert analytics.per_player["sol"].mecatol_control_rounds == 1


@pytest.mark.asyncio
async def test_ratings_mirror_no_inflation_and_tournament_5_models_4p_no_drop(tmp_path: Path) -> None:
    # 1. Mirror match must NOT shrink sigma or inflate ordinal!
    # (third audit: online update_match removed; the batch fit drops pure self-play matches)
    pl = PlackettLuceModel()
    before = pl.get_rating("m_self").sigma
    pl.ratings.update(PlackettLuceModel.fit_batch([[("m_self", 1), ("m_self", 2), ("m_self", 3), ("m_self", 4)]] * 10))
    after = pl.get_rating("m_self")
    assert after.sigma == before and after.ordinal == 0.0

    # 2. 5 models in 4P tournament must schedule ALL 5 models equally (zero silent dropping!)
    models5 = ["m1", "m2", "m3", "m4", "m5"]
    sched = build_duplicate_bridge_schedule(models5, seeds=[42], num_players=4, duplicate_bridge=True)
    assert len(sched) == 10  # 5 forward + 5 mirrored-order rotations
    counts = {m: sum(1 for e in sched for sp in e.seat_specs.values() if sp == m) for m in models5}
    assert all(c == 8 for c in counts.values())

    # 3. Different lineup in same out_dir MUST NOT collide on resume=True!
    out_dir = tmp_path / "no_collide"
    cfg_a = TournamentConfig(
        models=["heuristic", "heuristic", "random", "random"],
        seeds=[9],
        num_players=4,
        max_rounds=1,
        duplicate_bridge=False,
        resume=True,
        out_dir=out_dir,
    )
    rep_a = await TournamentRunner(cfg_a).run()
    assert rep_a.resumed_matches == 0
    assert (out_dir / "leaderboard.csv").is_file()

    cfg_b = TournamentConfig(
        models=["random", "heuristic", "heuristic", "random"],
        seeds=[9],
        num_players=4,
        max_rounds=1,
        duplicate_bridge=False,
        resume=True,
        out_dir=out_dir,
    )
    rep_b = await TournamentRunner(cfg_b).run()
    assert rep_b.resumed_matches == 0  # Distinct fingerprint -> NOT wrongly reused!


def test_heuristic_bot_rejects_support_exploit_and_avoids_agenda_self_sabotage() -> None:
    eng = GameEngine.create("p0_bot", seed=42, num_players=4)
    bot = HeuristicBot(seed=42)
    from tibench.engine.models import PendingDecision

    # 1. Bot MUST reject giving Support for the Throne (+1 VP) for 3 TG!
    tx_dec = PendingDecision(
        decision_id="tx_sftt",
        kind="respond_transaction",
        player_id=FactionId.SOL,
        context={
            "transaction": {
                "transaction_id": "t1",
                "proposer": "hacan",
                "target": "sol",
                "offer": {"trade_goods": 3, "commodities": 0, "promissory_notes": []},
                "request": {"trade_goods": 0, "commodities": 0, "promissory_notes": ["sol:support_for_the_throne"]},
                "counter_count": 1,
            }
        },
    )
    resp = bot.choose_action(eng.state, tx_dec)
    assert resp.accept is False

    # 2. Bot MUST NOT elect its own planet on destructive colonial_redistribution!
    jord = eng.state.systems["home_sol"].planets[0].planet_id
    other_planet = eng.state.systems["home_hacan"].planets[0].planet_id
    ag_dec = PendingDecision(
        decision_id="ag_col",
        kind="vote_agenda",
        player_id=FactionId.SOL,
        context={"agenda_id": "colonial_redistribution", "valid_outcomes": [jord, other_planet]},
    )
    vote = bot.choose_action(eng.state, ag_dec)
    assert vote.outcome == other_planet


def test_engine_rejects_empty_zero_for_zero_transactions_and_counter_offers() -> None:
    from tibench.engine import ProposeTransactionAction, RespondTransactionAction, TradeBundle

    eng = GameEngine.create("p0_empty_tx", seed=42, num_players=4)
    st = eng.state
    st.phase = Phase.ACTION
    st.turn_order = [FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA]
    st.active_player_idx = 0
    st.players[FactionId.SOL].trade_goods = 2
    st.players[FactionId.HACAN].trade_goods = 2

    # 1. Empty 0-for-0 proposal rejected!
    r_empty = eng.step(
        FactionId.SOL,
        ProposeTransactionAction(target_player=FactionId.HACAN, offer=TradeBundle(), request=TradeBundle()),
    )
    assert not r_empty.ok and r_empty.error is not None and r_empty.error.error == "EMPTY_TRANSACTION"

    # 2. Valid 1-for-1 proposal accepted, then empty 0-for-0 counter-offer rejected!
    r_ok = eng.step(
        FactionId.SOL,
        ProposeTransactionAction(
            target_player=FactionId.HACAN, offer=TradeBundle(trade_goods=1), request=TradeBundle(trade_goods=1)
        ),
    )
    assert r_ok.ok
    tx_id = st.pending_transaction.transaction_id  # type: ignore[union-attr]
    r_bad_co = eng.step(
        FactionId.HACAN,
        RespondTransactionAction(
            transaction_id=tx_id, accept=False, counter_offer=True, offer=TradeBundle(), request=TradeBundle()
        ),
    )
    assert not r_bad_co.ok and r_bad_co.error is not None and r_bad_co.error.error == "EMPTY_TRANSACTION"

    # 3. Identical no-op counter-offer (same swap reversed) must be rejected with IDENTICAL_COUNTER_OFFER!
    r_dup_co = eng.step(
        FactionId.HACAN,
        RespondTransactionAction(
            transaction_id=tx_id,
            accept=False,
            counter_offer=True,
            offer=TradeBundle(trade_goods=1),
            request=TradeBundle(trade_goods=1),
        ),
    )
    assert not r_dup_co.ok and r_dup_co.error is not None and r_dup_co.error.error == "IDENTICAL_COUNTER_OFFER"


def test_home_dock_skip_move_first_duplicate_chat_blocked_and_no_stale_opt_hints() -> None:
    from tibench.engine import MoveShipsAction, SendMessageAction
    from tibench.engine.models import PendingDecision

    eng = GameEngine.create("live_log_fixes", seed=77, num_players=6)
    st = eng.state
    st.phase = Phase.ACTION
    st.turn_order = list(st.players.keys())
    st.active_player_idx = 0

    # 1. Duplicate message in same window rejected
    r1 = eng.step(FactionId.SOL, SendMessageAction(channel="public", content="Trade commodities?"))
    assert r1.ok
    r2 = eng.step(FactionId.SOL, SendMessageAction(channel="public", content="Trade commodities?"))
    assert not r2.ok and r2.error is not None and r2.error.error == "DUPLICATE_MESSAGE"

    # 2. Activating peaceful Home Space Dock puts Skip movement FIRST (OPT_0) so frontier fleets stay forward!
    st.systems["18_mecatol"].get_fleet(FactionId.SOL).units[UnitType.CRUISER] = 1
    st.tactical = TacticalContext(
        active_player=FactionId.SOL, target_system="home_sol", stage="movement", awaiting_move=True
    )
    mv_dec = PendingDecision(
        decision_id="mv_home", kind="move_ships", player_id=FactionId.SOL, context={"target_system": "home_sol"}
    )
    mv_opts = build_closed_options(st, mv_dec)
    assert mv_opts is not None and isinstance(mv_opts[0].action, MoveShipsAction)
    assert mv_opts[0].action.moves == []

    # 3. negotiation_window prompt guide must NEVER reference literal OPT_X or nonexistent OPT_1 when only OPT_0 exists
    for pl in st.players.values():
        pl.trade_goods = 0
        pl.commodities = 0
    neg_dec = PendingDecision(
        decision_id="neg_1", kind="negotiation_window", player_id=FactionId.SOL, context={"reason": "round_diplomacy"}
    )
    b = ThreeBlockPromptBuilder(FactionId.SOL, st).build_blocks(st, neg_dec)
    assert "OPT_X" not in b.dynamic_prompt
    assert "OPT_1" not in b.dynamic_prompt


def test_engine_ends_immediately_when_sixth_stage_ii_would_be_revealed() -> None:
    """Official TI4 LRR 81.2: once 5 Stage I + 5 Stage II are revealed, next Status reveal ends the game immediately."""
    from tibench.rules import OBJECTIVES, ObjectiveStage

    eng = GameEngine.create("ti4_end_stage_ii", seed=42, num_players=4, max_rounds=12)
    st = eng.state
    stage_i_ids = [oid for oid, o in OBJECTIVES.items() if o.stage == ObjectiveStage.STAGE_I]
    stage_ii_ids = [oid for oid, o in OBJECTIVES.items() if o.stage == ObjectiveStage.STAGE_II]
    # Simulate end of Round 9: 5 Stage I and 5 Stage II already revealed, extra Stage II still in deck
    st.revealed_public_objectives = stage_i_ids[:5] + stage_ii_ids[:5]
    st.stage_i_deck = stage_i_ids[5:]
    st.stage_ii_deck = stage_ii_ids[5:]
    st.players[FactionId.XXCHA].vp = 7
    st.phase = Phase.STATUS

    eng._after_status_scoring()
    assert st.phase == Phase.GAME_OVER
    assert st.winner == FactionId.XXCHA
    # Must NOT have revealed a 6th Stage II objective!
    assert sum(1 for oid in st.revealed_public_objectives if OBJECTIVES[oid].stage == ObjectiveStage.STAGE_II) == 5


def test_plackett_luce_batch_mle_order_invariant_and_diplomacy_anti_giveaway() -> None:
    from tibench.eval.diplomacy_metrics import PlayerDiplomacyMetrics

    matches = [
        [("A", 1), ("B", 2), ("C", 3), ("D", 4)],
        [("A", 1), ("C", 2), ("B", 3), ("D", 4)],
        [("B", 1), ("A", 2), ("D", 3), ("C", 4)],
        [("C", 1), ("B", 2), ("A", 3), ("D", 4)],
    ]
    r_fwd = PlackettLuceModel.fit_batch(matches)
    r_rev = PlackettLuceModel.fit_batch(list(reversed(matches)))
    for m in ("A", "B", "C", "D"):
        assert abs(r_fwd[m].mu - r_rev[m].mu) < 1e-6
        assert abs(r_fwd[m].sigma - r_rev[m].sigma) < 1e-6
    assert r_fwd["A"].mu > r_fwd["D"].mu

    # Giveaway bot offering items for 0 in return must get 0.0 diplomacy_initiative!
    giveaway = PlayerDiplomacyMetrics(
        faction="sol", transactions_proposed=5, transactions_accepted=5, giveaway_deals_accepted=5
    )
    fair = PlayerDiplomacyMetrics(
        faction="hacan", transactions_proposed=5, transactions_accepted=4, transactions_declined=1, giveaway_deals_accepted=0
    )
    assert giveaway.diplomacy_initiative == 0.0
    assert fair.diplomacy_initiative > 0.7


def test_auditor_fixes_ratings_bonus_objectives_chat_bot_rulebook() -> None:
    """Regression coverage for the 9-file overnight auditor hardening batch."""
    from tibench.engine import SendMessageAction
    from tibench.engine.models import PendingDecision
    from tibench.rules import OBJECTIVES, ObjectiveStage
    from tibench.rules.rulebook import lookup_rule

    # 1. Duplicate-seat 1v3 equal-skill match must NOT inflate Fisher Info / shrink sigma unevenly,
    #    and inactive / self-play-only models stay at default prior (25.0, 25/3).
    r_dup = PlackettLuceModel.fit_batch([
        [("A", 1), ("B", 2), ("B", 3), ("B", 4)],
        [("B", 1), ("B", 2), ("B", 3), ("A", 4)],
        [("C", 1), ("C", 2), ("C", 3), ("C", 4)],
    ])
    assert abs(r_dup["C"].mu - 25.0) < 1e-6
    assert abs(r_dup["C"].sigma - (25.0 / 3.0)) < 1e-6
    assert r_dup["B"].sigma > 2.0  # Not collapsed by 3x duplicate-seat inflation

    # 2. Bonus Public Objective (incentive_program) must NOT prematurely end the 5+5 LRR 81.2 clock!
    eng = GameEngine.create("bonus_obj_clock", seed=42, num_players=4, max_rounds=12)
    st = eng.state
    stage_i_ids = [oid for oid, o in OBJECTIVES.items() if o.stage == ObjectiveStage.STAGE_I]
    stage_ii_ids = [oid for oid, o in OBJECTIVES.items() if o.stage == ObjectiveStage.STAGE_II]
    # 5 Stage I + 4 normal Stage II + 1 bonus Stage II => only 4 regular Stage II revealed so far!
    st.revealed_public_objectives = stage_i_ids[:5] + stage_ii_ids[:5]
    st.bonus_public_objectives = [stage_ii_ids[4]]
    st.stage_i_deck = stage_i_ids[5:]
    st.stage_ii_deck = stage_ii_ids[5:]
    st.phase = Phase.STATUS
    eng._after_status_scoring()
    assert st.phase != Phase.GAME_OVER  # Should reveal the 5th regular Stage II instead of ending!

    # 3. DUPLICATE_MESSAGE is scoped by (channel, recipients): same private whisper to 2 distinct rivals succeeds!
    eng2 = GameEngine.create("dup_msg_scope", seed=42, num_players=4)
    st2 = eng2.state
    st2.phase = Phase.ACTION
    st2.turn_order = [FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA]
    st2.active_player_idx = 0
    assert eng2.step(
        FactionId.SOL,
        SendMessageAction(channel="private", recipients=[FactionId.HACAN], content="Truce this round?"),
    ).ok
    assert eng2.step(
        FactionId.SOL,
        SendMessageAction(channel="private", recipients=[FactionId.BARONY], content="Truce this round?"),
    ).ok

    # 4. HeuristicBot must REJECT giving away an Action Card for nothing!
    bot = HeuristicBot(seed=42)
    tx_ac = PendingDecision(
        decision_id="tx_ac_free",
        kind="respond_transaction",
        player_id=FactionId.SOL,
        context={
            "transaction": {
                "transaction_id": "t_ac",
                "proposer": "hacan",
                "target": "sol",
                "offer": {"trade_goods": 0, "commodities": 0, "promissory_notes": [], "action_cards": []},
                "request": {"trade_goods": 0, "commodities": 0, "promissory_notes": [], "action_cards": ["sabotage"]},
                "counter_count": 1,
            }
        },
    )
    assert bot.choose_action(eng2.state, tx_ac).accept is False

    # 5. lookup_rule word-boundary matching: "resolve combat" must NOT falsely match faction "sol"!
    res_combat = lookup_rule("resolve combat", max_results=3)
    assert all(e["id"] != "sol" for e in res_combat["matches"])
    res_tie = lookup_rule("tiebreaker winner", max_results=2)
    assert any(e["id"] == "tiebreakers" for e in res_tie["matches"])


def test_cycle3_force_ratio_scoring_guard_and_holy_planet_analytics(tmp_path: Path) -> None:
    """Verify atk_pwr/def_pwr hints, spend-objective WARN labels, and holy_planet_of_ixth VP analytics."""
    from tibench.engine.legal_domain import compute_activatable_systems
    from tibench.engine.models import PendingDecision

    eng = GameEngine.create("cycle3_rsi", seed=42, num_players=4)
    st = eng.state
    # 1. Force ratio: place enemy Cruiser adjacent to Sol home -> activatable_systems reports atk_pwr & def_pwr!
    from tibench.engine.map_gen import get_adjacent_systems

    adj_sid = next(
        sid
        for sid in get_adjacent_systems(st, "home_sol", include_wormholes=False)
        if st.systems[sid].anomaly is None
    )
    st.systems[adj_sid].get_fleet(FactionId.BARONY).units[UnitType.CRUISER] = 1
    acts = {a["system_id"]: a for a in compute_activatable_systems(st, FactionId.SOL)}
    assert adj_sid in acts
    assert acts[adj_sid]["atk_pwr"] > 0 and acts[adj_sid]["def_pwr"] > 0
    # Peaceful home system must NOT include atk_pwr/def_pwr noise
    assert "atk_pwr" not in acts["home_sol"]

    # 2. Scoring guard WARN on produce_units when erect_a_monument (8 res) is unscored and spending drops below 8
    st.revealed_public_objectives.append("erect_a_monument")
    st.players[FactionId.SOL].trade_goods = 4  # Jord (4 res) + 4 TG = 8 res exact!
    prod_dec = PendingDecision(
        decision_id="prod_warn",
        kind="produce_units",
        player_id=FactionId.SOL,
        context={"system_id": "home_sol"},
    )
    prod_opts = build_closed_options(st, prod_dec)
    assert prod_opts is not None
    assert any("WARN:" in o.label and "erect_a_monument" in o.label for o in prod_opts)

    # 3. holy_planet_of_ixth capture VP shift tracked in match_analytics
    log_p = tmp_path / "holy_ixth.jsonl"
    recs = [
        {"record_type": "match_header", "match_id": "h1", "seed": 1, "num_players": 4, "initial_state": {"players": {"sol": {}, "hacan": {}}}},
        {"record_type": "event", "seq": 1, "round": 2, "event_type": "LAW_ENACTED", "actor": None, "payload": {"agenda_id": "holy_planet_of_ixth", "elected_outcome": "meer"}},
        {"record_type": "event", "seq": 2, "round": 2, "event_type": "VP_CHANGED", "actor": "sol", "payload": {"faction": "sol", "delta": 1, "reason": "holy_planet_of_ixth"}},
        {"record_type": "event", "seq": 3, "round": 3, "event_type": "PLANET_CLAIMED", "actor": "hacan", "payload": {"faction": "hacan", "planet_id": "meer", "previous_owner": "sol"}},
    ]
    log_p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    rep = analyze_match(log_p)
    assert rep.per_player["sol"].vp_final == 0
    assert rep.per_player["hacan"].vp_final == 1
    assert rep.per_player["hacan"].vp_sources.get("agenda") == 1


def test_cycle5_p0_neutral_options_accept_strip_kwargs_parser_and_tech_token_warn() -> None:
    """Regression coverage for Cycle 5 mid-night auditor P0/P1 fixes."""
    from tibench.engine import ProposeTransactionAction, RespondTransactionAction, TradeBundle
    from tibench.engine.models import PendingDecision
    from tibench.harness.adapters import _extract_fallback_tool_call
    from tibench.harness.tools import parse_tool_call

    eng = GameEngine.create("c5_p0", seed=42, num_players=4)
    st = eng.state
    # 1. Neutral closed-option header (NO toxic RECOMMENDED OPT_0 bias when >1 option!)
    dec_sc = eng.get_pending_decision()
    assert dec_sc is not None
    blk = ThreeBlockPromptBuilder(dec_sc.player_id, st).build_blocks(st, dec_sc)
    assert "RECOMMENDED: call choose_option" not in blk.dynamic_prompt

    # 2. respond_transaction strips malformed/negative offer/request on decision='accept'
    kind, act, err = parse_tool_call(
        "respond_transaction",
        {"decision": "accept", "offer": {"commodities": -2}, "request": {"trade_goods": -1}},
        "respond_transaction",
        pending_transaction_id="tx_99",
    )
    assert err is None and kind == "terminal" and isinstance(act, RespondTransactionAction) and act.accept is True

    # 3. _extract_fallback_tool_call supports Python kwargs and nested function wrapper. Second audit: a reply
    # mentioning several DISTINCT calls is ambiguous and rejected (previously the LAST one was silently executed).
    # Third audit: only a reply that IS exactly one call is accepted (prose / several calls -> no call).
    tn1, ta1 = _extract_fallback_tool_call('Earlier I thought of pass_turn({}), now choose_option(option_id="OPT_2")')
    assert (tn1, ta1) == (None, {})
    tn1b, ta1b = _extract_fallback_tool_call('choose_option(option_id="OPT_2")')
    assert tn1b == "choose_option" and ta1b == {"option_id": "OPT_2"}
    tn2, ta2 = _extract_fallback_tool_call('{"function": {"name": "activate_system", "arguments": {"system_id": "27"}}}')
    assert tn2 == "activate_system" and ta2 == {"system_id": "27"}

    # 4. Counter-offer preserves original non_binding_note when omitted!
    st.phase = Phase.ACTION
    st.turn_order = [FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA]
    st.active_player_idx = 0
    st.players[FactionId.SOL].trade_goods = 2
    st.players[FactionId.HACAN].trade_goods = 2
    assert eng.step(
        FactionId.SOL,
        ProposeTransactionAction(
            target_player=FactionId.HACAN,
            offer=TradeBundle(trade_goods=1),
            request=TradeBundle(trade_goods=1),
            non_binding_note="Mutual non-aggression truce this round",
        ),
    ).ok
    tx1_id = st.pending_transaction.transaction_id  # type: ignore[union-attr]
    assert eng.step(
        FactionId.HACAN,
        RespondTransactionAction(
            transaction_id=tx1_id,
            accept=False,
            counter_offer=True,
            offer=TradeBundle(trade_goods=2),
            request=TradeBundle(trade_goods=2),
        ),
    ).ok
    assert st.pending_transaction is not None
    assert "truce" in (st.pending_transaction.non_binding_note or "").lower()

    # 5. Last strategy token before Technology fires triggers warning on earlier secondaries!
    st.players[FactionId.SOL].strategy_tokens = 1
    st.players[FactionId.HACAN].strategy_cards = [StrategyCardId.TECHNOLOGY]
    st.players[FactionId.HACAN].exhausted_strategy_cards = []
    sec_dec = PendingDecision(
        decision_id="sec_pol",
        kind="resolve_secondary",
        player_id=FactionId.SOL,
        context={"card_id": "politics"},
    )
    sec_opts = build_closed_options(st, sec_dec)
    assert sec_opts is not None
    assert any("last strat token before Technology" in o.label for o in sec_opts)
