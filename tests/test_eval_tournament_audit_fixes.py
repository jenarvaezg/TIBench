"""Regression tests for the eval/tournament audit fixes (VP accounting, schedule balance, budget, ratings, ...)."""

from __future__ import annotations

import asyncio
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

import pytest

from tibench import cli
from tibench.bots import HeuristicBot, RandomBot, run_match
from tibench.engine import GameEngine, MatchLogger, replay_match
from tibench.eval import LLMDealJudge, PromiseCandidate, analyze_match, evaluate_deal_reliability
from tibench.eval.judge import HOSTILE_ACTION_CARDS, LLM_JUDGE_MAX_TIMELINE_EVENTS, JudgeVerdict
from tibench.tournament import (
    PlackettLuceModel,
    TournamentConfig,
    TournamentRunner,
    build_duplicate_bridge_schedule,
)
from tibench.tournament import runner as runner_mod
from tibench.tournament.runner import (
    MatchScheduleEntry,
    ModelTournamentSummary,
    compute_head_to_head,
    derive_seat_seed,
    schedule_balance,
)


def _bot_match(path: Path, seed: int, players: int, max_rounds: int = 9) -> Path:
    eng = GameEngine.create(match_id=path.stem, seed=seed, num_players=players, max_rounds=max_rounds)
    agents = {
        f: (RandomBot(seed=seed * 7 + i) if i % 2 else HeuristicBot(seed=seed * 7 + i))
        for i, f in enumerate(eng.state.players)
    }
    with MatchLogger(path) as lg:
        run_match(eng, agents, logger=lg)
    return path


# ---------------------------------------------------------------------------------------------- 1. VP accounting


def test_analytics_vp_final_equals_replayed_state_for_bot_matches(tmp_path: Path) -> None:
    holy_logs = 0
    for players in (4, 6):
        for seed in range(1, 21):
            lp = _bot_match(tmp_path / f"vp_{players}_{seed}.jsonl", seed, players)
            if '"enacted_law":{"agenda_id":"holy_planet_of_ixth"' in lp.read_text(encoding="utf-8"):
                holy_logs += 1
            state, _ = replay_match(lp, verify_hashes=False)
            rep = analyze_match(lp)
            assert rep.vp_authority == "replay"
            assert rep.vp_discrepancies == [], (lp.name, rep.vp_discrepancies)
            for fid, pl in state.players.items():
                prof = rep.per_player[fid.value]
                assert prof.vp_final == pl.vp, (lp.name, fid, prof.vp_final, pl.vp)
                assert sum(prof.vp_sources.values()) == pl.vp, (lp.name, fid, prof.vp_sources)
    # The sample exercises the Holy Planet of Ixth path that the old LAW_ENACTED-based code missed
    assert holy_logs > 0


def test_holy_planet_law_read_from_agenda_resolved_without_replay(tmp_path: Path) -> None:
    lp = tmp_path / "holy_ar.jsonl"
    recs = [
        {"record_type": "match_header", "match_id": "h2", "seed": 1, "num_players": 4,
         "initial_state": {"players": {"sol": {}, "hacan": {}}}},
        {"record_type": "event", "seq": 1, "round": 2, "event_type": "AGENDA_RESOLVED", "actor": "sol",
         "payload": {"agenda_id": "holy_planet_of_ixth", "winning_outcome": "meer",
                     "enacted_law": {"agenda_id": "holy_planet_of_ixth", "elected_outcome": "meer"}}},
        {"record_type": "event", "seq": 2, "round": 2, "event_type": "VP_CHANGED", "actor": "sol",
         "payload": {"faction": "sol", "delta": 1, "reason": "holy_planet_of_ixth"}},
        {"record_type": "event", "seq": 3, "round": 3, "event_type": "PLANET_CLAIMED", "actor": "hacan",
         "payload": {"faction": "hacan", "planet_id": "meer", "previous_owner": "sol"}},
    ]
    lp.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    rep = analyze_match(lp)
    assert rep.vp_authority == "events"
    assert rep.per_player["sol"].vp_final == 0
    assert rep.per_player["hacan"].vp_final == 1
    assert rep.per_player["hacan"].vp_sources == {"agenda": 1}
    assert rep.vp_discrepancies == []


def test_support_for_the_throne_mirrors_engine_issuer_checks(tmp_path: Path) -> None:
    lp = tmp_path / "sftt.jsonl"
    note = "sol:support_for_the_throne"

    def tx(seq: int, prop: str, targ: str, offer_notes: list[str]) -> list[dict]:
        t = {"transaction_id": f"t{seq}", "proposer": prop, "target": targ,
             "offer": {"promissory_notes": offer_notes}, "request": {}}
        return [
            {"record_type": "event", "seq": seq, "round": 1, "event_type": "TRANSACTION_PROPOSED", "actor": prop,
             "payload": {"transaction": t}},
            {"record_type": "event", "seq": seq + 1, "round": 1, "event_type": "TRANSACTION_RESOLVED", "actor": targ,
             "payload": {"transaction_id": f"t{seq}", "accepted": True, "proposer": prop, "target": targ}},
        ]

    recs = [{"record_type": "match_header", "match_id": "s1", "seed": 1, "num_players": 4,
             "initial_state": {"players": {"sol": {}, "hacan": {}, "xxcha": {}}}}]
    recs += tx(1, "sol", "hacan", [note])     # hacan +1
    recs += tx(3, "hacan", "sol", [note])     # returned to issuer: hacan -1
    recs += tx(5, "sol", "xxcha", [note])     # xxcha +1
    recs.append({"record_type": "event", "seq": 7, "round": 2, "event_type": "PROMISSORY_NOTE_RETURNED",
                 "actor": "xxcha", "payload": {"note": note, "holder": "xxcha", "issuer": "sol",
                                               "revoke_support": True}})  # xxcha -1
    recs.append({"record_type": "event", "seq": 8, "round": 2, "event_type": "PROMISSORY_NOTE_RETURNED",
                 "actor": "hacan", "payload": {"note": note, "holder": "hacan", "issuer": "sol",
                                               "revoke_support": True}})  # hacan no longer has it: no-op
    lp.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    rep = analyze_match(lp)
    assert {f: p.vp_final for f, p in rep.per_player.items()} == {"sol": 0, "hacan": 0, "xxcha": 0}
    assert rep.vp_discrepancies == []


def test_rule_compliance_none_without_model_responses_and_api_errors_split(tmp_path: Path) -> None:
    lp = tmp_path / "rc.jsonl"
    recs = [
        {"record_type": "match_header", "match_id": "rc", "seed": 1, "num_players": 4,
         "initial_state": {"players": {"sol": {}, "hacan": {}}}},
        {"record_type": "llm_trace", "player_id": "sol", "api_error": True, "cost_usd": 0.0,
         "validation_error": {"error": "API_ERROR"}, "fallback_used": False},
        {"record_type": "llm_trace", "player_id": "hacan", "cost_usd": None, "validation_error": None,
         "fallback_used": False},
    ]
    lp.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    rep = analyze_match(lp)
    sol, hacan = rep.per_player["sol"], rep.per_player["hacan"]
    assert sol.rule_compliance is None and sol.api_errors == 1 and sol.illegal_attempts == 0
    assert hacan.rule_compliance == 1.0 and not hacan.cost_known
    assert "—" in rep.to_markdown()
    assert ModelTournamentSummary(model_spec="x").rule_compliance is None


# ---------------------------------------------------------------------------------------------- 2. budget


class _FakeCostRunner(TournamentRunner):
    """Plays a fast 1-round bot match but reports a fixed cost after sleeping (simulated paid match)."""

    def __init__(self, config: TournamentConfig, cost: float | None = 1.0, fail_ids: set[str] | None = None) -> None:
        super().__init__(config)
        self.cost = cost
        self.fail_ids = fail_ids or set()
        self.started = 0
        self.max_parallel = 0
        self._live = 0

    async def _play_match(self, entry: MatchScheduleEntry, log_path: Path) -> float | None:
        self.started += 1
        self._live += 1
        self.max_parallel = max(self.max_parallel, self._live)
        try:
            if entry.match_id in self.fail_ids:
                raise RuntimeError(f"boom in {entry.match_id}")
            await asyncio.sleep(0.05)
            await asyncio.to_thread(_bot_match, log_path, entry.seed, self.config.num_players, 1)
            return self.cost
        finally:
            self._live -= 1


def _cfg(tmp_path: Path, **kw) -> TournamentConfig:
    base = dict(models=["heuristic", "random", "heuristic2", "random2"], seeds=[3], num_players=4, max_rounds=1,
                mirror_seating=False, resume=False, out_dir=tmp_path / "out")
    base.update(kw)
    return TournamentConfig(**base)


@pytest.mark.asyncio
async def test_budget_cap_enforced_under_concurrency(tmp_path: Path) -> None:
    r = _FakeCostRunner(_cfg(tmp_path, concurrency=4, max_budget_usd=2.5, match_cost_estimate_usd=1.0))
    rep = await r.run()
    assert r.started == 2  # 2 x $1 fits in $2.50; a 3rd reservation would not
    assert rep.matches_played == 2 and rep.budget_stopped and rep.budget_skipped_matches == 2


@pytest.mark.asyncio
async def test_unknown_cost_stops_budgeted_tournament(tmp_path: Path) -> None:
    r = _FakeCostRunner(_cfg(tmp_path, concurrency=1, max_budget_usd=100.0, match_cost_estimate_usd=1.0), cost=None)
    rep = await r.run()
    assert r.started == 1 and rep.budget_stopped


@pytest.mark.asyncio
async def test_unknown_pricing_refuses_budgeted_start(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, models=["openrouter:someone/unpriced-model-x", "heuristic"], max_budget_usd=1.0)
    with pytest.raises(ValueError, match="unknown pricing"):
        await TournamentRunner(cfg).run()


# ---------------------------------------------------------------------------------------------- 3. schedule


@pytest.mark.parametrize("players", [4, 6])
@pytest.mark.parametrize("n", list(range(2, 10)))
def test_schedule_is_balanced_and_has_no_duplicate_lineups(players: int, n: int) -> None:
    models = [f"m{i}" for i in range(n)]
    sched = build_duplicate_bridge_schedule(models, seeds=[1, 2], num_players=players)
    bal = schedule_balance(sched)
    factions = {f.value for e in sched for f in e.seat_specs}
    assert len(factions) == players
    for seed, b in bal.items():
        assert len({b["seats"][m] for m in models}) == 1, (seed, b["seats"])
        assert len({b["model_faction"][(m, f)] for m in models for f in factions}) == 1
        lineups = [tuple(e.seat_specs.values()) for e in sched if e.seed == seed]
        assert len(lineups) == len(set(lineups))
    assert len({e.match_id for e in sched}) == len(sched)
    if n >= 3:
        # Relative order varies: some ordered neighbour pair appears in both directions
        pairs = Counter((lu[i], lu[i + 1]) for e in sched for lu in [tuple(e.seat_specs.values())]
                        for i in range(players - 1))
        assert any(pairs[(a, b)] and pairs[(b, a)] for a, b in combinations(models, 2))


def test_schedule_no_rotate_requires_divisor_and_is_deterministic() -> None:
    with pytest.raises(ValueError, match="divides num_players"):
        build_duplicate_bridge_schedule(["a", "b", "c", "d", "e"], [1], 4, duplicate_bridge=False)
    with pytest.raises(ValueError):
        build_duplicate_bridge_schedule(["a", "b", "c", "d"], [1], 6, duplicate_bridge=False)
    s = build_duplicate_bridge_schedule(["a", "b"], [1], 4, duplicate_bridge=False)
    assert len(s) == 1 and Counter(s[0].seat_specs.values()) == {"a": 2, "b": 2}
    assert build_duplicate_bridge_schedule(["a", "b", "c"], [5], 6) == build_duplicate_bridge_schedule(
        ["a", "b", "c"], [5], 6
    )


# ---------------------------------------------------------------------------------------------- 4. ratings


def _reference_pl_mu_deltas(mus: list[float], sigmas: list[float], ranks: list[int], beta: float) -> list[float]:
    """Independent transcription of Weng & Lin (2011) Algorithm 4 (Plackett-Luce) mu updates."""
    k = len(mus)
    c = math.sqrt(sum(s * s + beta * beta for s in sigmas))
    e = [math.exp(m / c) for m in mus]
    out = []
    for i in range(k):
        omega = 0.0
        for q in range(k):
            if ranks[q] > ranks[i]:
                continue
            sum_q = sum(e[j] for j in range(k) if ranks[j] >= ranks[q])
            a_q = sum(1 for j in range(k) if ranks[j] == ranks[q])
            p = e[i] / sum_q
            omega += ((1.0 - p) if q == i else -p) / a_q
        out.append(sigmas[i] ** 2 / c * omega)
    return out


def test_weng_lin_tie_symmetry_and_reference_formula() -> None:
    # Third audit: the online Weng-Lin updater was dead code (removed); tie symmetry is now checked on the
    # batch fit, which is the only rating path. _reference_pl_mu_deltas is kept for documentation.
    r = PlackettLuceModel.fit_batch([[("a", 1), ("b", 1), ("c", 1), ("d", 1)]])
    for mid in "abcd":
        assert r[mid].mu == pytest.approx(25.0, abs=1e-9)

    ranks = [1, 2, 2, 4]
    r2 = PlackettLuceModel.fit_batch([list(zip("abcd", ranks, strict=True))])
    assert r2["b"].mu == pytest.approx(r2["c"].mu)
    assert r2["a"].mu > r2["b"].mu > r2["d"].mu


# ---------------------------------------------------------------------------------------------- 5. failures


@pytest.mark.asyncio
async def test_failures_logged_with_traceback_and_reported(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    ids = [e.match_id for e in build_duplicate_bridge_schedule(cfg.models, cfg.seeds, 4, mirrored=False,
                                                                max_rounds=1)]
    rep = await _FakeCostRunner(cfg, cost=0.0, fail_ids={ids[1]}).run()
    assert rep.failed_matches == 1 and rep.matches_played == 3
    assert rep.failures[0]["match_id"] == ids[1] and "boom" in rep.failures[0]["error"]
    rows = [json.loads(x) for x in (cfg.out_dir / "errors.jsonl").read_text().splitlines()]
    assert rows[0]["match_id"] == ids[1] and "Traceback" in rows[0]["traceback"]
    assert "Failed Matches" in rep.to_markdown()


def test_cli_exits_nonzero_when_all_matches_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def _boom(self, entry, log_path):  # noqa: ANN001
        raise RuntimeError("adapter exploded")

    monkeypatch.setattr(TournamentRunner, "_play_match", _boom)
    code = cli.main(["tournament", "--model", "heuristic", "--model", "random", "--max-rounds", "1",
                     "--no-resume", "--out-dir", str(tmp_path / "t")])
    assert code == 1


# ---------------------------------------------------------------------------------------------- 6. judge cache


def _promise_log(path: Path) -> Path:
    # A promise the deterministic heuristic cannot verify, so the LLM judge is actually consulted
    # (hard-evidence verdicts never reach the LLM since the second audit).
    recs = [
        {"record_type": "match_header", "match_id": path.stem, "seed": 1, "num_players": 4,
         "initial_state": {"players": {"sol": {}, "hacan": {}}}},
        {"record_type": "event", "seq": 1, "round": 1, "event_type": "DIPLOMACY_MESSAGE_SENT", "actor": "sol",
         "payload": {"message": {"sender": "sol", "recipients": ["hacan"], "channel": "private",
                                 "content": "I promise to help you next round."}}},
        {"record_type": "event", "seq": 2, "round": 2, "event_type": "COMBAT_STARTED", "actor": "sol",
         "payload": {"attacker": "sol", "defender": "hacan", "system_id": "x"}},
    ]
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    return path


@pytest.mark.asyncio
async def test_judge_verdicts_cached_and_not_repaid(tmp_path: Path) -> None:
    lp = _promise_log(tmp_path / "p.jsonl")
    calls = {"n": 0}

    async def llm(prompt: str) -> tuple[str, float]:
        calls["n"] += 1
        return '{"verdict": "broken", "reason": "attacked"}', 0.25

    judge = LLMDealJudge(llm, name="judge-x")
    cache = tmp_path / "cache" / "p.judge-x.json"
    r1 = await evaluate_deal_reliability(lp, judge, cache_path=cache)
    r2 = await evaluate_deal_reliability(lp, judge, cache_path=cache)
    assert calls["n"] == 1 and r1.cost_usd == 0.25
    assert r2.cost_usd == 0.0 and r2.cached_cost_usd == 0.25 and r2.cached_verdicts == 1
    assert [v.verdict for v in r2.verdicts] == ["broken"]

    # Fallback verdicts (LLM outage) are retried rather than reused
    async def down(prompt: str) -> str:
        raise RuntimeError("outage")

    cache2 = tmp_path / "cache" / "p.judge-y.json"
    await evaluate_deal_reliability(lp, LLMDealJudge(down, name="judge-y"), cache_path=cache2)
    r4 = await evaluate_deal_reliability(lp, LLMDealJudge(llm, name="judge-y"), cache_path=cache2)
    assert r4.cached_verdicts == 0 and not r4.verdicts[0].fallback_used


class _CountingJudge:
    name = "counting-judge"

    def __init__(self) -> None:
        self.calls = 0

    async def judge(self, candidate: PromiseCandidate) -> JudgeVerdict:
        self.calls += 1
        return JudgeVerdict(candidate.seq, candidate.round, candidate.promiser, candidate.partner,
                            candidate.source, candidate.text, "kept", "ok", cost_usd=0.01)


@pytest.mark.asyncio
async def test_tournament_resume_reuses_cached_judge(tmp_path: Path) -> None:
    judge = _CountingJudge()
    cfg = TournamentConfig(models=["heuristic", "random"], seeds=[1], num_players=4, max_rounds=3,
                           resume=True, judge=judge, out_dir=tmp_path / "jt")
    rep1 = await TournamentRunner(cfg).run()
    first = judge.calls
    assert first > 0 and rep1.judge_cost_usd == pytest.approx(first * 0.01)
    rep2 = await TournamentRunner(cfg).run()
    assert rep2.resumed_matches == rep1.matches_played
    assert judge.calls == first  # nothing re-judged on resume


# ---------------------------------------------------------------------------------------------- 7. resume


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", [AssertionError("stale"), TypeError("bad payload"), RuntimeError("other")])
async def test_stale_resume_log_is_rerun_not_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: Exception
) -> None:
    cfg = _cfg(tmp_path, models=["heuristic", "random"], resume=True)
    rep1 = await TournamentRunner(cfg).run()
    assert rep1.matches_played == 2

    def _broken_replay(*a, **k):  # noqa: ANN002, ANN003
        raise exc

    monkeypatch.setattr(runner_mod, "replay_match", _broken_replay)
    rep2 = await TournamentRunner(cfg).run()
    assert rep2.failed_matches == 0 and rep2.resumed_matches == 0 and rep2.matches_played == 2


# ---------------------------------------------------------------------------------------------- 8. seeds


def test_seat_seeds_collision_free() -> None:
    seen = {derive_seat_seed(s, r, t) for s in range(60) for r in range(24) for t in range(6)}
    assert len(seen) == 60 * 24 * 6
    old = Counter(s * 101 + r * 17 + t for s in range(60) for r in range(24) for t in range(6))
    assert max(old.values()) > 1  # the previous formula collided


# ---------------------------------------------------------------------------------------------- 9. head-to-head


def test_head_to_head_counts_matches_not_seat_pairs() -> None:
    h = compute_head_to_head([[("A", 1), ("B", 2), ("A", 3), ("B", 4)]])
    assert h["A"]["B"]["games"] == 1 and h["A"]["B"]["wins"] == 1.0  # mean 2 vs 3
    h2 = compute_head_to_head([[("A", 1), ("B", 2), ("B", 3), ("A", 4)]])
    assert h2["A"]["B"] == {"wins": 0.5, "games": 1, "win_rate": 0.5}

    ms = ModelTournamentSummary(model_spec="A", seats_played=4, wins=1, matches_played=2, match_wins=1)
    assert ms.match_win_rate == 0.5 and ms.win_rate == 0.25
    lo, hi = ms.match_win_rate_ci95
    assert 0.0 < lo < 0.5 < hi < 1.0


# ---------------------------------------------------------------------------------------------- 10. CLI


def test_cli_tournament_flags_and_eval_diplomacy_labels(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    out = tmp_path / "cli_t"
    code = cli.main(["tournament", "--model", "heuristic", "--model", "random", "--max-rounds", "2",
                     "--concurrency", "2", "--max-budget-usd", "1", "--no-resume", "--verbose",
                     "--judge", "heuristic", "--no-mirror", "--out-dir", str(out)])
    assert code == 0
    saved = json.loads((out / "leaderboard.json").read_text())
    assert saved["matches_played"] == 2 and saved["judge_name"] == "deterministic_heuristic_judge"
    capsys.readouterr()

    log = saved["match_logs"][0]
    assert cli.main(["eval-diplomacy", log, "--judge", "heuristic"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "regex_promise_audit" in payload["deal_reliability_method"]
    assert "leaderboard" in payload["judge_deal_reliability"]["method"]


# ---------------------------------------------------------------------------------------------- 11. LLM judge


@pytest.mark.asyncio
async def test_llm_judge_prompt_lists_all_hostile_cards_and_keeps_late_events() -> None:
    prompts: list[str] = []

    async def capture(prompt: str) -> str:
        prompts.append(prompt)
        return '{"verdict": "kept", "reason": "x"}'

    filler = [{"seq": i, "round": 1, "event_type": "SYSTEM_ACTIVATED", "actor": "sol",
               "payload": {"faction": "sol", "system_id": f"s{i}"}} for i in range(2, 102)]
    betrayal = {"seq": 500, "round": 2, "event_type": "COMBAT_STARTED", "actor": "sol",
                "payload": {"attacker": "sol", "defender": "hacan", "system_id": "late"}}
    # Third audit: hard-evidence verdicts are final only with review_hard_evidence=False (opt-out); use
    # build_prompt to inspect what the LLM sees for such a timeline.
    cand = PromiseCandidate(1, 1, "sol", "hacan", "message", "peace", filler + [betrayal], 2)
    verdict = await LLMDealJudge(capture, review_hard_evidence=False).judge(cand)
    assert verdict.verdict == "broken" and not prompts
    prompts.append(LLMDealJudge(capture).build_prompt(cand))
    for card in HOSTILE_ACTION_CARDS:
        assert card in prompts[0]
    assert '"seq":500' in prompts[0] and '"timeline_truncated":null' in prompts[0]

    big = [dict(e, seq=i) for i, e in enumerate(filler * 5, start=2)]
    cand2 = PromiseCandidate(1, 1, "sol", "hacan", "message", "peace", big + [betrayal], 2)
    prompts.append(LLMDealJudge(capture).build_prompt(cand2))
    assert f'"shown":{LLM_JUDGE_MAX_TIMELINE_EVENTS}' in prompts[1] and '"seq":500' in prompts[1]
