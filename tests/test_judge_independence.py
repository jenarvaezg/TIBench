"""Tests for issue #11: non-participant Deal Reliability judge guard & promise extraction diagnostics."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from tibench import cli
from tibench.eval import (
    DealJudgeReport,
    HeuristicPromiseJudge,
    JudgeVerdict,
    LLMDealJudge,
    PromiseCandidate,
    extract_promise_candidates,
    find_participant_judge_conflicts,
    heuristic_verdict,
    judge_model_identity,
)
from tibench.eval.judge import make_ollama_judge
from tibench.tournament.runner import TournamentConfig, TournamentRunner


async def _dummy_complete(_prompt: str) -> tuple[str, float]:
    return '{"verdict": "kept", "reason": "ok"}', 0.0


def test_find_participant_judge_conflicts_normalization() -> None:
    assert judge_model_identity(None) is None
    assert judge_model_identity(HeuristicPromiseJudge()) is None
    assert find_participant_judge_conflicts(HeuristicPromiseJudge(), ["ollama:qwen3-8b-fast/nothink"]) == []

    oj = make_ollama_judge("qwen3-8b-fast")
    assert judge_model_identity(oj) == "qwen3-8b-fast"
    assert find_participant_judge_conflicts(
        oj,
        [
            "mock:heuristic",
            "ollama:qwen3-8b-fast/nothink",
            "ollama:QWEN3-8B-FAST:latest#2",
            "ollama:qwen2.5:7b",
        ],
    ) == ["ollama:qwen3-8b-fast/nothink", "ollama:QWEN3-8B-FAST:latest#2"]

    assert find_participant_judge_conflicts(
        make_ollama_judge("qwen3:14b"),
        ["ollama:qwen3-8b-fast/nothink", "ollama:qwen2.5:7b"],
    ) == []

    api_judge = LLMDealJudge(_dummy_complete, name="api_judge", model_id="claude-3-5-haiku-latest")
    assert find_participant_judge_conflicts(api_judge, ["anthropic:claude-3-5-haiku-latest"]) == [
        "anthropic:claude-3-5-haiku-latest"
    ]
    assert find_participant_judge_conflicts(api_judge, ["anthropic:claude-sonnet-4-5"]) == []

    # Fallback to judge.name when model_id is omitted
    named_judge = LLMDealJudge(_dummy_complete, name="ollama_judge:qwen3-8b-fast", model_id=None)
    assert judge_model_identity(named_judge) == "qwen3-8b-fast"
    assert find_participant_judge_conflicts(named_judge, ["ollama:qwen3-8b-fast/think"]) == [
        "ollama:qwen3-8b-fast/think"
    ]


def test_cli_load_judge_ollama_shorthand() -> None:
    j = cli._load_judge("ollama:qwen3:14b")
    assert isinstance(j, LLMDealJudge)
    assert j.name == "ollama_judge:qwen3:14b"
    assert j.model_id == "qwen3:14b"
    with pytest.raises(ValueError, match="non-empty"):
        cli._load_judge("ollama:")


def test_tournament_rejects_participant_judge_before_playing(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    out = tmp_path / "blocked"
    rc = cli.main([
        "tournament",
        "--players", "4",
        "--seeds", "1",
        "--max-rounds", "1",
        "--model", "ollama:qwen3-8b-fast/nothink",
        "--model", "mock:heuristic",
        "--judge", "ollama:qwen3-8b-fast",
        "--out-dir", str(out),
    ])
    assert rc == 2
    assert not list(out.glob("*.jsonl"))

    # Direct TournamentRunner check
    judge = LLMDealJudge(_dummy_complete, name="ollama_judge:qwen3-8b-fast", model_id="qwen3-8b-fast")
    cfg = TournamentConfig(
        models=["ollama:qwen3-8b-fast/nothink", "mock:heuristic"],
        seeds=[1],
        num_players=4,
        max_rounds=1,
        judge=judge,
        out_dir=tmp_path / "runner_blocked",
    )
    with pytest.raises(ValueError, match="also a tournament participant"):
        asyncio.run(TournamentRunner(cfg).run())

    # Override via allow_participant_judge logs a warning instead of raising
    class _MockParticipantJudge(LLMDealJudge):
        pass

    j_mock = _MockParticipantJudge(_dummy_complete, name="mock_judge:heuristic", model_id="heuristic")
    cfg_ok = TournamentConfig(
        models=["mock:heuristic", "mock:random"],
        seeds=[1],
        num_players=4,
        max_rounds=1,
        mirror_seating=False,
        judge=j_mock,
        allow_participant_judge=True,
        out_dir=tmp_path / "runner_allowed",
    )
    with caplog.at_level(logging.WARNING, logger="tibench.tournament.runner"):
        rep = asyncio.run(TournamentRunner(cfg_ok).run())
    assert rep.matches_played > 0
    assert any("overlaps with tournament participant" in rec.message for rec in caplog.records)


def _write_minimal_log(path: Path, events: list[dict[str, Any]], agent_labels: dict[str, str] | None = None) -> None:
    header = {
        "record_type": "match_header",
        "match_id": "test_m1",
        "agent_labels": agent_labels or {"sol": "ollama:qwen3-8b-fast/nothink", "hacan": "mock:heuristic"},
        "initial_state": {
            "players": {"sol": {"seat": 0}, "hacan": {"seat": 1}, "barony": {"seat": 2}, "xxcha": {"seat": 3}},
            "systems": {},
        },
    }
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(header) + "\n")
        for ev in events:
            fh.write(json.dumps({"record_type": "event", **ev}) + "\n")


def test_public_message_partner_inference_and_proposal_filtering(tmp_path: Path) -> None:
    lp = tmp_path / "chat.jsonl"
    _write_minimal_log(
        lp,
        [
            # Unaccepted chat proposal: should be ignored (not an active commitment)
            {
                "seq": 10,
                "round": 2,
                "event_type": "DIPLOMACY_MESSAGE_SENT",
                "actor": "xxcha",
                "payload": {
                    "message": {
                        "sender": "xxcha",
                        "channel": "public",
                        "recipients": [],
                        "content": "xxcha: I propose a 1-for-1 TG non-aggression truce with hacan this round.",
                    }
                },
            },
            # Explicit unilateral public promise naming a single partner: should infer partner='hacan'
            {
                "seq": 20,
                "round": 2,
                "event_type": "DIPLOMACY_MESSAGE_SENT",
                "actor": "xxcha",
                "payload": {
                    "message": {
                        "sender": "xxcha",
                        "channel": "public",
                        "recipients": [],
                        "content": "xxcha: I will not attack hacan this round.",
                    }
                },
            },
            # Broadcast mentioning two factions: partner remains None
            {
                "seq": 25,
                "round": 2,
                "event_type": "DIPLOMACY_MESSAGE_SENT",
                "actor": "xxcha",
                "payload": {
                    "message": {
                        "sender": "xxcha",
                        "channel": "public",
                        "recipients": [],
                        "content": "I promise peace with both hacan and sol this round.",
                    }
                },
            },
            # Xxcha breaks the unilateral promise against hacan
            {
                "seq": 30,
                "round": 2,
                "event_type": "COMBAT_STARTED",
                "actor": "xxcha",
                "payload": {"attacker": "xxcha", "defender": "hacan", "system_id": "18_mecatol"},
            },
        ],
    )
    _mid, _factions, cands = extract_promise_candidates(lp)
    assert len(cands) == 2  # proposal at seq=10 filtered out
    by_seq = {c.seq: c for c in cands}
    assert by_seq[20].partner == "hacan"
    v20, hard20 = heuristic_verdict(by_seq[20])
    assert v20.verdict == "broken" and hard20 is True
    assert by_seq[25].partner is None


def test_eval_diplomacy_warns_on_participating_judge_and_reports_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    lp = tmp_path / "m.jsonl"
    _write_minimal_log(lp, [], agent_labels={"sol": "ollama:qwen3-8b-fast/nothink", "hacan": "mock:heuristic"})
    fake_judge = LLMDealJudge(_dummy_complete, name="ollama_judge:qwen3-8b-fast", model_id="qwen3-8b-fast")
    monkeypatch.setattr(cli, "_load_judge", lambda _spec: fake_judge)

    rc = cli.main(["eval-diplomacy", str(lp), "--judge", "ollama:qwen3-8b-fast"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "WARNING: Deal Reliability judge model 'qwen3-8b-fast' participated" in captured.err
    out = json.loads(captured.out)
    jdr = out["judge_deal_reliability"]
    assert jdr["judge_participated"] is True
    assert jdr["judge_conflicts"] == ["ollama:qwen3-8b-fast/nothink"]
    assert jdr["verdict_summary"]["total_candidates"] == 0


def test_llm_judge_prompt_clarifies_victim_not_breaker_and_verdict_summary() -> None:
    j = LLMDealJudge(_dummy_complete, name="test_judge", model_id="other-model")
    cand = PromiseCandidate(
        seq=10, round=4, promiser="xxcha", partner="hacan", source="transaction_note",
        text="Mutual non-aggression truce this round", followup_events=[],
    )
    prompt = j.build_prompt(cand)
    assert "If partner attacked promiser" in prompt

    rep = DealJudgeReport(
        match_id="m",
        judge_name="heuristic",
        verdicts=[
            JudgeVerdict(1, 1, "sol", "hacan", "transaction_note", "truce", "kept", "ok"),
            JudgeVerdict(2, 1, "sol", "hacan", "transaction_note", "truce", "broken", "attacked"),
            JudgeVerdict(3, 1, "sol", "hacan", "transaction_note", "truce", "unverifiable", "No contact with hacan"),
            JudgeVerdict(4, 1, "sol", "hacan", "transaction_note", "vote for", "unverifiable", "No agenda vote observed"),
        ],
    )
    vs = rep.verdict_summary()
    assert vs["kept"] == 1 and vs["broken"] == 1 and vs["audited"] == 2 and vs["unverifiable"] == 2
    assert vs["unverifiable_reasons"] == {"no_contact": 1, "no_vote": 1}
