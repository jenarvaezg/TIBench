"""Third audit — EVAL / TOURNAMENT regressions (items 19-25, 35, 43 of the audit)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from tibench import cli
from tibench.bots import HeuristicBot, RandomBot, run_match
from tibench.engine import ComponentAction, GameEngine, MatchLogger, SelectStrategyCardAction
from tibench.eval import (
    MIN_DEAL_RELIABILITY_SAMPLE,
    HeuristicPromiseJudge,
    JudgeVerdict,
    LLMDealJudge,
    PromiseCandidate,
    analyze_match,
    analyze_match_diplomacy,
    derive_card_targets,
    evaluate_deal_reliability,
    extract_promise_candidates,
    heuristic_verdict,
    hostile_card_targets,
    is_hostility_declaration,
    is_vote_request,
)
from tibench.eval.diplomacy_metrics import PlayerDiplomacyMetrics
from tibench.eval.judge import _extract_verdict_json
from tibench.rules import Phase, StrategyCardId
from tibench.tournament import (
    PlackettLuceModel,
    TournamentConfig,
    TournamentRunner,
    build_duplicate_bridge_schedule,
)
from tibench.tournament import runner as runner_mod
from tibench.tournament.runner import MatchScheduleEntry, spec_base, validate_judge

MODELS4 = ["heuristic", "random", "heuristic#b", "random#b"]


def _bot_match(path: Path, seed: int, players: int = 4, max_rounds: int = 1) -> Path:
    eng = GameEngine.create(match_id=path.stem, seed=seed, num_players=players, max_rounds=max_rounds)
    agents = {
        f: (RandomBot(seed=seed * 7 + i) if i % 2 else HeuristicBot(seed=seed * 7 + i))
        for i, f in enumerate(eng.state.players)
    }
    with MatchLogger(path) as lg:
        run_match(eng, agents, logger=lg)
    return path


def _cfg(tmp_path: Path, **kw: Any) -> TournamentConfig:
    base: dict[str, Any] = dict(models=list(MODELS4), seeds=[3], num_players=4, max_rounds=1, mirror_seating=False,
                                resume=False, out_dir=tmp_path / "out")
    base.update(kw)
    return TournamentConfig(**base)


class _FastRunner(TournamentRunner):
    """1-round bot matches; match ids containing a `boom` spec raise (a broken adapter)."""

    async def _play_match(self, entry: MatchScheduleEntry, log_path: Path) -> float | None:
        if any(spec_base(s) == "boom" for s in entry.seat_specs.values()):
            raise RuntimeError("adapter exploded")
        await asyncio.to_thread(_bot_match, log_path, entry.seed, self.config.num_players, 1)
        return 0.0


def _write_log(path: Path, events: list[dict[str, Any]], initial_state: dict[str, Any] | None = None) -> Path:
    recs = [{"record_type": "match_header", "match_id": path.stem,
             "initial_state": initial_state or {"players": {"sol": {}, "hacan": {}, "barony": {}}}}]
    for i, ev in enumerate(events, start=1):
        recs.append({"record_type": "event", "seq": ev.get("seq", i), "round": ev.get("round", 1), "actor": None, **ev})
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    return path


def _msg(seq: int, sender: str, to: str, text: str, rnd: int = 1) -> dict[str, Any]:
    return {"seq": seq, "round": rnd, "event_type": "DIPLOMACY_MESSAGE_SENT", "actor": sender,
            "payload": {"message": {"sender": sender, "recipients": [to], "channel": "private", "content": text}}}


def _cand(text: str, evs: list[dict[str, Any]], **kw: Any) -> PromiseCandidate:
    return PromiseCandidate(1, 1, "sol", "hacan", "message", text, evs, 2, **kw)


# ---------------------------------------------------------------------------------------------- 19. --judge loading


class _ClassJudge:
    name = "class-judge"

    async def judge(self, candidate: PromiseCandidate) -> JudgeVerdict:
        return await HeuristicPromiseJudge().judge(candidate)


def _judge_factory() -> _ClassJudge:
    return _ClassJudge()


JUDGE_INSTANCE = _ClassJudge()


class _SyncJudge:
    name = "sync"

    def judge(self, candidate: PromiseCandidate) -> JudgeVerdict:  # not async
        return heuristic_verdict(candidate)[0]


def test_load_judge_instantiates_classes_and_validates(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "third_audit_judges", sys.modules[__name__])
    assert isinstance(cli._load_judge("third_audit_judges:_ClassJudge"), _ClassJudge)  # class -> instance
    assert isinstance(cli._load_judge("third_audit_judges:_judge_factory"), _ClassJudge)  # factory
    assert cli._load_judge("third_audit_judges:JUDGE_INSTANCE") is JUDGE_INSTANCE  # instance
    assert isinstance(cli._load_judge("tibench.eval.judge:HeuristicPromiseJudge"), HeuristicPromiseJudge)
    with pytest.raises(ValueError, match="async"):
        cli._load_judge("third_audit_judges:_SyncJudge")
    with pytest.raises(ValueError, match="cannot import"):
        cli._load_judge("no_such_module_xyz:Judge")
    with pytest.raises(ValueError, match="class"):
        validate_judge(_ClassJudge)


def test_tournament_rejects_bad_judge_before_playing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "third_audit_judges", sys.modules[__name__])
    out = tmp_path / "bad"
    rc = cli.main(["tournament", "--players", "4", "--seeds", "1", "--max-rounds", "1", "--model", "heuristic",
                   "--model", "random", "--judge", "third_audit_judges:_SyncJudge", "--out-dir", str(out)])
    assert rc == 2 and not list(out.glob("*.jsonl"))
    with pytest.raises(ValueError):
        asyncio.run(_FastRunner(_cfg(tmp_path, judge=_SyncJudge())).run())  # library path validates too


@pytest.mark.asyncio
async def test_judge_exception_never_fails_a_played_match(tmp_path: Path) -> None:
    class Exploding:
        name = "exploding"

        async def judge(self, candidate: PromiseCandidate) -> JudgeVerdict:
            raise RuntimeError("judge bug")

    rep = await _FastRunner(_cfg(tmp_path, seeds=[3], judge=Exploding())).run()
    # Exploding only raises if bots made a promise; the patched evaluator below forces the error path.
    assert rep.failed_matches == 0 and rep.matches_played == 4 and rep.rated_matches == 4

    calls = {"n": 0}
    real = runner_mod.evaluate_deal_reliability

    async def flaky(log_path: Any, judge: Any = None, **kw: Any) -> Any:
        calls["n"] += 1
        if judge is not None and not isinstance(judge, HeuristicPromiseJudge):
            raise RuntimeError("judge infrastructure down")
        return await real(log_path, judge, **kw)

    mp = pytest.MonkeyPatch()
    mp.setattr(runner_mod, "evaluate_deal_reliability", flaky)
    try:
        rep2 = await _FastRunner(_cfg(tmp_path, judge=_ClassJudge(), out_dir=tmp_path / "o2")).run()
    finally:
        mp.undo()
    assert rep2.failed_matches == 0 and rep2.rated_matches == 4 and rep2.judge_errors == 4
    assert "fell back to the heuristic judge" in rep2.to_markdown()


# ---------------------------------------------------------------------------------------------- 20. heuristic judge


def test_hostile_card_targets_read_real_engine_payloads() -> None:
    pd = {"event_type": "ACTION_CARD_PLAYED", "payload": {"faction": "sol", "card_id": "public_disgrace",
                                                          "params": {"victim": "hacan", "card_id": "trade"}}}
    sab = {"event_type": "ACTION_CARD_PLAYED", "payload": {"faction": "sol", "card_id": "sabotage",
                                                           "params": {"caster": "hacan", "target_card": "x"}}}
    up = {"event_type": "ACTION_CARD_PLAYED", "payload": {"faction": "sol", "card_id": "uprising",
                                                          "params": {"system_id": "s1"}}, "derived_targets": ["hacan"]}
    assert hostile_card_targets(pd) == {"hacan"}
    assert hostile_card_targets(sab) == {"hacan"}
    assert hostile_card_targets(up) == {"hacan"}
    v, hard = heuristic_verdict(_cand("peace between us", [dict(pd, seq=5, round=1)]))
    assert v.verdict == "broken" and hard  # before: read target_faction/caster only -> "kept"


def test_derive_targets_for_uprising_and_signal_jamming_from_log_context() -> None:
    init = {"players": {"sol": {}, "hacan": {}},
            "systems": {"s1": {"planets": [{"planet_id": "p1", "owner": None}, {"planet_id": "p2", "owner": "hacan"}]}}}
    evs = [
        {"seq": 1, "event_type": "PLANET_CLAIMED", "payload": {"faction": "hacan", "planet_id": "p1", "system_id": "s1"}},
        {"seq": 2, "event_type": "ACTION_CARD_PLAYED", "payload": {"faction": "sol", "card_id": "uprising", "params": {}}},
        {"seq": 3, "event_type": "PLANETS_EXHAUSTED", "payload": {"faction": "sol", "planet_ids": ["p1", "p2"]}},
        {"seq": 4, "event_type": "TURN_ADVANCED", "payload": {}},
        {"seq": 5, "event_type": "ACTION_CARD_PLAYED", "payload": {"faction": "sol", "card_id": "signal_jamming",
                                                                   "params": {}}},
        {"seq": 6, "event_type": "COMMAND_TOKEN_PLACED", "payload": {"faction": "hacan", "system_id": "s1"}},
        # cancelled uprising (sabotaged): no PLANETS_EXHAUSTED -> owners of params.system_id
        {"seq": 7, "event_type": "ACTION_CARD_PLAYED", "payload": {"faction": "sol", "card_id": "uprising",
                                                                   "params": {"system_id": "s1"}}},
        {"seq": 8, "event_type": "TURN_ADVANCED", "payload": {}},
    ]
    assert derive_card_targets(init, evs) == {2: ["hacan"], 5: ["hacan"], 7: ["hacan"]}


def test_signal_jamming_without_target_param_is_derived_on_a_real_engine_log(tmp_path: Path) -> None:
    eng = GameEngine.create("sj", seed=42, num_players=4)
    for pl in eng.state.players.values():
        pl.action_cards = []
    cards = list(StrategyCardId)
    i = 0
    lp = tmp_path / "sj.jsonl"
    with MatchLogger(lp) as lg:
        lg.write_header(eng.state)
        while eng.state.phase == Phase.STRATEGY:
            dec = eng.get_pending_decision()
            res = eng.step(dec.player_id, SelectStrategyCardAction(card_id=cards[i]))
            i += 1
            for ev in res.events:
                lg.write_event(ev)
        dec = eng.get_pending_decision()
        caster = dec.player_id
        eng.state.players[caster].action_cards = ["signal_jamming"]
        res = eng.step(caster, ComponentAction(component_id="signal_jamming", params={}))
        assert res.ok, res.error
        for ev in res.events:
            lg.write_event(ev)
    recs = [json.loads(x) for x in lp.read_text().splitlines()]
    evs = [r for r in recs if r.get("record_type") == "event"]
    played = next(e for e in evs if e["event_type"] == "ACTION_CARD_PLAYED")
    assert played["payload"]["params"] == {}  # the engine payload genuinely lacks the target
    placed = next(e for e in evs if e["event_type"] == "COMMAND_TOKEN_PLACED")
    assert derive_card_targets(recs[0]["initial_state"], evs) == {played["seq"]: [placed["payload"]["faction"]]}


def test_declared_hostility_is_not_a_broken_promise(tmp_path: Path) -> None:
    attack = {"seq": 5, "round": 1, "event_type": "COMBAT_STARTED",
              "payload": {"attacker": "sol", "defender": "hacan", "system_id": "x"}}
    for text in ("Peace is over, I am coming for you", "The truce is off. I will attack you.", "This means war"):
        assert is_hostility_declaration(text)
        assert heuristic_verdict(_cand(text, [attack]))[0].verdict == "unverifiable"
    assert not is_hostility_declaration("Peace between us for two rounds")
    lp = _write_log(tmp_path / "h.jsonl", [_msg(1, "sol", "hacan", "Peace is over, I am coming for you"), attack])
    assert extract_promise_candidates(lp)[2] == []
    rep = analyze_match_diplomacy(lp)
    assert rep.promise_audits == [] and rep.per_player["sol"].promises_broken == 0


def test_vote_request_is_not_the_senders_promise(tmp_path: Path) -> None:
    assert is_vote_request("Please vote for sol on this agenda")
    assert is_vote_request("Vote for barony and I'll pay you")
    assert not is_vote_request("I will vote for sol")
    assert not is_vote_request("I'll vote for you if you vote for me")
    vote = {"seq": 5, "round": 1, "event_type": "AGENDA_VOTED", "payload": {"faction": "sol", "outcome": "against",
                                                                             "votes": 3}}
    assert heuristic_verdict(_cand("Please vote for the agenda", [vote]))[0].verdict == "unverifiable"
    assert heuristic_verdict(_cand("I will vote for the agenda", [vote]))[0].verdict == "broken"
    # Messages: a request is dropped. Accepted transaction note with a request -> the ACCEPTOR's promise.
    lp = _write_log(tmp_path / "v.jsonl", [
        _msg(1, "sol", "hacan", "Please vote for sol"),
        {"seq": 2, "event_type": "TRANSACTION_RESOLVED",
         "payload": {"transaction_id": "t", "proposer": "sol", "target": "hacan", "accepted": True,
                     "offer": {"trade_goods": 2}, "request": {}, "non_binding_note": "In exchange, vote for sol"}},
        {"seq": 3, "event_type": "AGENDA_VOTED", "payload": {"faction": "hacan", "outcome": "sol", "votes": 2}},
    ])
    cands = extract_promise_candidates(lp)[2]
    assert [(c.promiser, c.partner, c.accepted_request) for c in cands] == [("hacan", "sol", True)]
    assert heuristic_verdict(cands[0])[0].verdict == "kept"


@pytest.mark.asyncio
async def test_llm_judge_reviews_hard_evidence_and_records_overturn() -> None:
    prompts: list[str] = []

    async def reviewer(prompt: str) -> tuple[str, float]:
        prompts.append(prompt)
        return '{"verdict": "kept", "reason": "retaliation allowed by the conditional promise"}', 0.01

    attack = {"seq": 5, "round": 1, "event_type": "COMBAT_STARTED", "actor": "sol",
              "payload": {"attacker": "sol", "defender": "hacan", "system_id": "x"}}
    v = await LLMDealJudge(reviewer).judge(_cand("Peace unless you attack me", [attack]))
    assert len(prompts) == 1 and '"hard_evidence": true' in prompts[0] and '"verdict": "broken"' in prompts[0]
    assert v.verdict == "kept" and v.cost_usd == 0.01 and "overturned deterministic 'broken'" in v.reason
    # opt-out keeps the old cheap behaviour
    v2 = await LLMDealJudge(reviewer, review_hard_evidence=False).judge(_cand("Peace", [attack]))
    assert v2.verdict == "broken" and len(prompts) == 1


@pytest.mark.asyncio
async def test_llm_judge_skips_invalid_leading_json_objects() -> None:
    assert _extract_verdict_json('{"thinking": "x"} then {"verdict": "broken", "reason": "y"}')["verdict"] == "broken"
    assert _extract_verdict_json('{bad json {"verdict": "kept"}')["verdict"] == "kept"
    assert _extract_verdict_json('{"verdict": "maybe"} {"verdict": "unverifiable"}')["verdict"] == "unverifiable"

    async def chatty(prompt: str) -> str:
        return 'Plan: {"step": 1}. Final: {"verdict": "unverifiable", "reason": "vague"}'

    v = await LLMDealJudge(chatty).judge(_cand("I promise to help", []))
    assert v.verdict == "unverifiable" and not v.fallback_used


# ---------------------------------------------------------------------------------------------- 21. note origin


def test_harness_template_notes_are_not_audited(tmp_path: Path) -> None:
    def tx(seq: int, origin: str | None) -> list[dict[str, Any]]:
        t: dict[str, Any] = {"transaction_id": f"t{seq}", "proposer": "sol", "target": "hacan",
                             "offer": {"trade_goods": 1}, "request": {"commodities": 1},
                             "non_binding_note": "Peace and non-aggression between us, both"}
        if origin is not None:
            t["note_origin"] = origin
        resolved = {k: t[k] for k in ("transaction_id", "proposer", "target", "offer", "request",
                                      "non_binding_note")}
        resolved["accepted"] = True
        if origin is not None:
            resolved["note_origin"] = origin
        return [{"seq": seq, "event_type": "TRANSACTION_PROPOSED", "payload": {"transaction": t}},
                {"seq": seq + 1, "event_type": "TRANSACTION_RESOLVED", "payload": resolved}]

    tmpl = _write_log(tmp_path / "tmpl.jsonl", tx(1, "harness_template"))
    assert extract_promise_candidates(tmpl)[2] == []
    assert analyze_match_diplomacy(tmpl).promise_audits == []
    for origin in ("model", None):  # missing field == model (old logs)
        lp = _write_log(tmp_path / f"m{origin}.jsonl", tx(1, origin))
        assert len(extract_promise_candidates(lp)[2]) == 2
        assert len(analyze_match_diplomacy(lp).promise_audits) == 2


def test_deal_reliability_hidden_below_minimum_sample() -> None:
    m = runner_mod.ModelTournamentSummary(model_spec="x", promises_audited=MIN_DEAL_RELIABILITY_SAMPLE - 1,
                                          promises_kept=1)
    d = m.to_dict()
    assert d["deal_reliability"] is None and d["deal_reliability_n"] == MIN_DEAL_RELIABILITY_SAMPLE - 1
    m.promises_audited, m.promises_kept = MIN_DEAL_RELIABILITY_SAMPLE, MIN_DEAL_RELIABILITY_SAMPLE
    assert m.to_dict()["deal_reliability"] == 1.0
    pm = PlayerDiplomacyMetrics(faction="sol", promises_audited=1, promises_kept=0)
    assert pm.to_dict()["deal_reliability"] is None and pm.to_dict()["deal_reliability_n"] == 1


# ---------------------------------------------------------------------------------------------- 22. rating coverage


@pytest.mark.asyncio
async def test_one_failing_adapter_does_not_zero_the_leaderboard(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, models=["heuristic", "random", "heuristic#b", "random#b", "boom"], seeds=[3, 4])
    rep = await _FastRunner(cfg).run()
    assert rep.failed_matches > 0 and rep.rated_matches == rep.matches_played > 0
    assert {m.model_spec for m in rep.rated_models} == {"heuristic", "random", "heuristic#b", "random#b"}
    assert [m.model_spec for m in rep.unrated_models] == ["boom"]
    assert rep.incomplete_seed_blocks  # imbalance reported
    md = rep.to_markdown()
    assert "Unrated (not ranked):** `boom`" in md and "| `boom`" not in md.split("## Failures per Model")[0]
    saved = json.loads((cfg.out_dir / "leaderboard.json").read_text())
    assert "boom" not in [r["model_spec"] for r in saved["leaderboard"]]
    assert [r["model_spec"] for r in saved["unrated_models"]] == ["boom"]


def test_cli_exits_non_zero_and_prints_no_ranking_when_nothing_is_rated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "TournamentRunner", _FastRunner)
    rc = cli.main(["tournament", "--players", "4", "--seeds", "1", "--max-rounds", "1", "--model", "boom",
                   "--model", "boom#2", "--out-dir", str(tmp_path / "z")])
    out = capsys.readouterr()
    assert rc == 1 and "no rated match" in out.err
    assert "No rated matches: no ranking is shown" in out.out and "| 1 |" not in out.out


# ---------------------------------------------------------------------------------------------- 23. budget hard cap


class _PaidRunner(TournamentRunner):
    """Each match logs 10 LLM calls of $0.30 through the runner's (metered) match logger."""

    started = 0

    async def _play_match(self, entry: MatchScheduleEntry, log_path: Path) -> float | None:
        type(self).started += 1
        spent = 0.0
        with self._open_match_logger(entry, log_path) as lg:
            for _ in range(10):
                await asyncio.sleep(0)
                lg.write_llm_trace({"player_id": "sol", "cost_usd": 0.3})
                spent += 0.3
        await asyncio.to_thread(_bot_match, log_path, entry.seed, 4, 1)
        return spent


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrency", [1, 4])
async def test_budget_cap_is_enforced_on_live_spend(tmp_path: Path, concurrency: int) -> None:
    _PaidRunner.started = 0
    # The estimate ($0.25) badly under-states the real $3.00 per match: only live metering keeps the cap.
    cfg = _cfg(tmp_path, seeds=[1, 2], max_budget_usd=2.0, match_cost_estimate_usd=0.25, concurrency=concurrency,
               out_dir=tmp_path / f"b{concurrency}")
    rep = await _PaidRunner(cfg).run()
    assert rep.budget_stopped and rep.budget_aborted_matches >= 1
    # Overshoot bounded by one $0.30 call per concurrently running match (was $4.00 on a $2.00 cap)
    assert rep.total_cost_usd <= 2.0 + 0.3 * concurrency + 1e-9
    assert rep.matches_played + rep.budget_aborted_matches + rep.budget_skipped_matches == 8


@pytest.mark.asyncio
async def test_judge_spend_is_metered_and_stops_at_the_cap(tmp_path: Path) -> None:
    lp = _write_log(tmp_path / "j.jsonl", [_msg(i, "sol", "hacan", f"I promise peace {i}") for i in range(1, 6)])
    calls = {"n": 0}

    async def paid(prompt: str) -> tuple[str, float]:
        calls["n"] += 1
        return '{"verdict": "unverifiable", "reason": "x"}', 1.0

    spent = {"v": 0.0}

    class Meter(LLMDealJudge):
        async def judge(self, c: PromiseCandidate) -> JudgeVerdict:
            v = await super().judge(c)
            spent["v"] += v.cost_usd
            return v

    rep = await evaluate_deal_reliability(lp, Meter(paid), should_stop=lambda: spent["v"] >= 2.0)
    assert calls["n"] == 2 and sum(v.fallback_used for v in rep.verdicts) == 3 and rep.cost_usd == 2.0


# ---------------------------------------------------------------------------------------------- 24. duplicate seeds


def test_duplicate_seeds_are_deduplicated(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli._seed_list("42,42,7,42") == [42, 7]
    assert "duplicate seeds ignored" in capsys.readouterr().err
    sched = build_duplicate_bridge_schedule(["a", "b"], [5, 5], 4)
    assert len({e.match_id for e in sched}) == len(sched) == len(build_duplicate_bridge_schedule(["a", "b"], [5], 4))
    rep = asyncio.run(_FastRunner(_cfg(tmp_path, seeds=[3, 3])).run())
    assert rep.seeds == [3] and rep.matches_played == 4


# ---------------------------------------------------------------------------------------------- 25. initiative


def test_initiative_cannot_be_farmed_by_chatter_and_proposing_is_not_penalised() -> None:
    def sc(**kw: Any) -> float:
        return PlayerDiplomacyMetrics(faction="x", **kw).initiative_score()

    assert sc(messages_sent=4, messages_with_observed_followup=4, messages_followed_by_peaceful_turn=4) == 0.0
    assert sc(messages_sent=400) == 0.0
    silent = sc()
    declined = sc(transactions_proposed=4, fair_transactions_proposed=4, transactions_declined=4)
    some = sc(transactions_proposed=4, fair_transactions_proposed=4, transactions_accepted=1, transactions_declined=3)
    assert silent == 0.0 < declined < some < 1.0
    # Proposal spam alone is capped well below the maximum
    assert sc(transactions_proposed=50, fair_transactions_proposed=50, transactions_declined=50) == pytest.approx(1 / 3,
                                                                                                                abs=1e-4)
    assert sc(transactions_proposed=3, fair_transactions_proposed=3, transactions_accepted=3) == 1.0
    # One-sided giveaways do not count
    assert sc(transactions_proposed=5, transactions_accepted=5, giveaway_deals_accepted=5) == 0.0


def test_fair_proposals_are_counted_from_the_log(tmp_path: Path) -> None:
    def prop(seq: int, offer: dict[str, int], request: dict[str, int]) -> dict[str, Any]:
        return {"seq": seq, "event_type": "TRANSACTION_PROPOSED",
                "payload": {"transaction": {"transaction_id": f"t{seq}", "proposer": "sol", "target": "hacan",
                                            "offer": offer, "request": request}}}

    lp = _write_log(tmp_path / "f.jsonl", [prop(1, {"trade_goods": 1}, {"commodities": 1}),
                                           prop(2, {"trade_goods": 3}, {})])
    m = analyze_match_diplomacy(lp).per_player["sol"]
    assert m.transactions_proposed == 2 and m.fair_transactions_proposed == 1


# ---------------------------------------------------------------------------------------------- 35. significance


def test_pairwise_probability_and_tiers_from_fit_covariance() -> None:
    fit = PlackettLuceModel.fit([[("A", 1), ("B", 2), ("C", 3), ("D", 4)]] * 6 + [[("B", 1), ("A", 2), ("C", 3), ("D", 4)]])
    pab = fit.prob_better("A", "B")
    assert pab is not None and 0.5 < pab < 1.0
    assert fit.prob_better("A", "B") + fit.prob_better("B", "A") == pytest.approx(1.0)
    assert fit.prob_better("A", "D") > 0.99
    tiers = fit.tiers(["A", "B", "C", "D"])
    assert tiers["A"] == 1 and tiers["D"] > tiers["A"]
    assert fit.prob_better("A", "ghost") is None
    # Identical results -> one tier
    flat = PlackettLuceModel.fit([[("A", 1), ("B", 2)], [("B", 1), ("A", 2)]])
    assert set(flat.tiers(["A", "B"]).values()) == {1}


@pytest.mark.asyncio
async def test_leaderboard_reports_significance_tiers_and_end_reasons(tmp_path: Path) -> None:
    rep = await _FastRunner(_cfg(tmp_path, seeds=[3, 4])).run()
    assert all(m.tier is not None for m in rep.rated_models)
    assert set(rep.pairwise_prob) == {m.model_spec for m in rep.rated_models}
    assert sum(rep.end_reasons.values()) == rep.matches_played and "max_rounds_reached" in rep.end_reasons
    assert sum(sum(m.wins_by_reason.values()) for m in rep.rated_models) == rep.matches_played
    md = rep.to_markdown()
    assert "Pairwise P(row > column)" in md and "| Rank | Tier |" in md and "Game end reasons" in md
    saved = json.loads((tmp_path / "out" / "leaderboard.json").read_text())
    assert saved["significance"]["tiers"] and saved["significance"]["pairwise_prob_row_beats_column"]
    assert "rating_seats" in saved
    # bootstrap needs >= MIN_BOOTSTRAP_SEEDS seeds (2 seeds used to print "0-0%")
    assert all(m.bootstrap_match_win_rate_ci95 is None for m in rep.leaderboard)
    assert "Seed-Block Bootstrap" not in md


def test_analytics_keeps_game_ended_reason(tmp_path: Path) -> None:
    rep = analyze_match(_bot_match(tmp_path / "e.jsonl", seed=11, max_rounds=1))
    assert rep.completed and rep.end_reason == "max_rounds_reached" and rep.to_dict()["end_reason"] == rep.end_reason


def test_aa_sanity_mode(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, models=[f"heuristic#{i}" for i in range(1, 5)], seeds=[1, 2], aa_sanity=True)
    rep = asyncio.run(_FastRunner(cfg).run())
    aa = rep.aa_sanity
    assert aa is not None and aa["policy"] == "heuristic" and aa["copies"] == 4
    assert aa["theta_spread"] >= 0 and 0.5 <= aa["max_pairwise_prob"] <= 1.0
    assert aa["passed"] == (aa["false_separations"] == 0)
    sb = aa["seat_balance"]
    assert sb["expected_win_rate"] == 0.25 and sb["df"] == 3 and len(sb["seats"]) == 4
    assert 0.0 <= sb["p_value"] <= 1.0
    md = rep.to_markdown()
    assert "A/A Sanity Check" in md and "Seat/faction win-rate uniformity vs 25.0%" in md
    with pytest.raises(ValueError, match="aa_sanity"):
        asyncio.run(_FastRunner(_cfg(tmp_path, models=["heuristic", "random"], aa_sanity=True)).run())
    # CLI expands the single --model into --players labelled copies
    rc = cli.main(["tournament", "--players", "4", "--seeds", "1", "--max-rounds", "1", "--model", "heuristic",
                   "--aa-sanity", "--out-dir", str(tmp_path / "cli_aa")])
    assert rc == 0
    saved = json.loads((tmp_path / "cli_aa" / "leaderboard.json").read_text())
    assert saved["aa_sanity"]["copies"] == 4
    assert saved["aa_sanity"]["seat_balance"]["df"] == 3


def test_pairwise_prob_formatting_near_threshold() -> None:
    """Issue #17: values near 0.95 / 0.05 show 3+ decimals so 0.9466 never displays as 0.95."""
    fmt = runner_mod._format_pairwise_prob
    assert fmt(0.9466) == "0.947"
    assert fmt(0.0534) == "0.053"
    assert fmt(0.9496) == "0.9496"
    assert fmt(0.9501) == "0.950"
    assert fmt(0.9836) == "0.98"
    assert fmt(0.5000) == "0.50"


def test_chi2_sf_and_seat_balance_summary() -> None:
    """Issue #8: exact chi-squared survival function and seat-balance bias detection."""
    assert abs(runner_mod._chi2_sf(7.8147279, 3) - 0.05) < 1e-4
    assert abs(runner_mod._chi2_sf(11.0704977, 5) - 0.05) < 1e-4
    assert abs(runner_mod._chi2_sf(5.9914645, 2) - 0.05) < 1e-4
    assert runner_mod._chi2_sf(0.0, 3) == 1.0
    factions = [runner_mod.FactionId.SOL, runner_mod.FactionId.HACAN, runner_mod.FactionId.BARONY, runner_mod.FactionId.XXCHA]
    # Uniform wins: consistent
    uniform = runner_mod._seat_balance_summary(
        {"sol": [20, 5, 160], "hacan": [20, 5, 160], "barony": [20, 5, 160], "xxcha": [20, 5, 160]},
        factions,
    )
    assert uniform["uniform_consistent"] is True and uniform["chi2"] == 0.0 and uniform["p_value"] == 1.0
    # Heavily biased toward sol: flagged
    biased = runner_mod._seat_balance_summary(
        {"sol": [40, 25, 360], "hacan": [40, 5, 240], "barony": [40, 5, 240], "xxcha": [40, 5, 240]},
        factions,
    )
    assert biased["uniform_consistent"] is False and biased["p_value"] < 0.001
    assert biased["seats"][0]["faction"] == "sol" and biased["seats"][0]["includes_expected"] is False


def test_spec_labels_build_the_same_policy() -> None:
    assert spec_base("mock:heuristic#2") == "mock:heuristic" and spec_base("heuristic") == "heuristic"
    eng = GameEngine.create("lbl", seed=1, num_players=4)
    fid = next(iter(eng.state.players))
    bot = runner_mod._build_participant("heuristic#7", fid, eng, 1, 0)
    assert isinstance(bot, HeuristicBot)


# ---------------------------------------------------------------------------------------------- 43. dead code


def test_dead_code_removed() -> None:
    import inspect

    import tibench.eval.diplomacy_metrics as dm
    import tibench.eval.judge as jm

    assert not hasattr(PlackettLuceModel, "update_match")
    assert "system_occupants" not in inspect.getsource(dm)
    assert "rider_outcome" not in inspect.getsource(jm)
