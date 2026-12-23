"""Tests for match analytics rejection/VP/deal breakdown and `tibench analyze` CLI (issue #7)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tibench.bots import HeuristicBot, RandomBot, run_match
from tibench.cli import main
from tibench.engine import GameEngine, MatchLogger
from tibench.eval import (
    aggregate_match_analyses,
    analyze_match,
    classify_rejection_error,
    format_multi_match_markdown,
)


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def _synthetic_schema2_log(
    path: Path,
    *,
    match_id: str = "synth_m1",
    winner: str = "barony",
    agent_labels: dict[str, str] | None = None,
    traces: list[dict] | None = None,
    extra_events: list[dict] | None = None,
) -> Path:
    labels = agent_labels or {
        "barony": "mock:model-a",
        "hacan": "mock:model-b",
    }
    records: list[dict] = [
        {
            "record_type": "match_header",
            "schema_version": "2.0",
            "match_id": match_id,
            "seed": 42,
            "num_players": len(labels),
            "agent_labels": labels,
            "initial_state": {"players": {f: {} for f in labels}},
        },
        {
            "record_type": "event",
            "seq": 1,
            "round": 1,
            "event_type": "PLANET_CLAIMED",
            "payload": {"faction": "barony", "planet_id": "abyz"},
        },
        {
            "record_type": "event",
            "seq": 2,
            "round": 1,
            "event_type": "COMBAT_STARTED",
            "payload": {"attacker": "barony", "defender": "hacan"},
        },
        {
            "record_type": "event",
            "seq": 3,
            "round": 1,
            "event_type": "COMBAT_ENDED",
            "payload": {"winner": "barony"},
        },
        {
            "record_type": "event",
            "seq": 4,
            "round": 1,
            "event_type": "TRANSACTION_PROPOSED",
            "payload": {
                "transaction": {
                    "transaction_id": "tx_1",
                    "proposer": "barony",
                    "target": "hacan",
                    "offer": {"trade_goods": 1},
                    "request": {"commodities": 1},
                }
            },
        },
        {
            "record_type": "event",
            "seq": 5,
            "round": 1,
            "event_type": "TRANSACTION_RESOLVED",
            "payload": {
                "transaction_id": "tx_1",
                "proposer": "barony",
                "target": "hacan",
                "accepted": True,
                "failed": False,
            },
        },
        {
            "record_type": "event",
            "seq": 6,
            "round": 1,
            "event_type": "TRANSACTION_RESOLVED",
            "payload": {
                "transaction_id": "tx_2",
                "proposer": "hacan",
                "target": "barony",
                "accepted": False,
                "failed": False,
            },
        },
        {
            "record_type": "event",
            "seq": 7,
            "round": 1,
            "event_type": "CUSTODIANS_CLAIMED",
            "payload": {"faction": "barony"},
        },
        {
            "record_type": "event",
            "seq": 8,
            "round": 2,
            "event_type": "OBJECTIVE_SCORED",
            "payload": {"faction": "hacan", "objective_id": "corner_the_market", "vp_gained": 1},
        },
        *(extra_events or []),
        *(traces or []),
        {
            "record_type": "event",
            "seq": 99,
            "round": 2,
            "event_type": "GAME_ENDED",
            "payload": {
                "winner": winner,
                "reason": "vp_threshold_reached",
                "final_rankings": [winner] + [f for f in labels if f != winner],
            },
        },
    ]
    return _write_jsonl(path, records)


def _trace(
    player_id: str,
    decision_kind: str,
    *,
    error: str | None = None,
    error_class: str | None = None,
    compliance: str | None = "legal",
    fallback_used: bool = False,
    api_error: bool = False,
    refusal: bool = False,
    tool_name: str | None = "pass_turn",
) -> dict:
    return {
        "record_type": "llm_trace",
        "player_id": player_id,
        "decision_kind": decision_kind,
        "provider": "mock",
        "model_id": "test",
        "tool_name": tool_name,
        "tool_args": {},
        "validation_error": {"error": error, "detail": "test"} if error else None,
        "error_class": error_class,
        "compliance": compliance,
        "fallback_used": fallback_used,
        "api_error": api_error,
        "refusal": refusal,
        "input_tokens": 10,
        "output_tokens": 5,
        "cost_usd": 0.0,
        "latency_ms": 12.0,
    }


def test_classify_rejection_error_taxonomy() -> None:
    for code in (
        "NO_TOOL_CALL",
        "AMBIGUOUS_TOOL_CALL",
        "MALFORMED_TOOL_JSON",
        "UNKNOWN_TOOL",
        "SCHEMA_VALIDATION_ERROR",
        "INVALID_OPTION_ID",
        "MODEL_OUTPUT_ERROR",
    ):
        assert classify_rejection_error(code) == "format"

    for code in (
        "INVALID_TOOL_ARGS",
        "INSUFFICIENT_RESOURCES",
        "INSUFFICIENT_UNITS",
        "WRONG_PHASE",
        "TURN_BUDGET_EXHAUSTED",
        "SYSTEM_ALREADY_ACTIVATED",
        "IDENTICAL_COUNTER_OFFER",
    ):
        assert classify_rejection_error(code) == "rules"

    for code in ("API_ERROR", "OUTPUT_TRUNCATED", "MODEL_REFUSAL", "ENGINE_EXCEPTION", "INTERNAL_ERROR"):
        assert classify_rejection_error(code) == "other"
    assert classify_rejection_error("SOMETHING", error_class="truncation") == "other"
    assert classify_rejection_error("SOMETHING", error_class="refusal") == "other"
    assert classify_rejection_error("SOMETHING", error_class="infra") == "other"


def test_analyze_match_rejections_vp_sources_and_deals(tmp_path: Path) -> None:
    traces = [
        _trace("barony", "action_turn", compliance="legal"),
        _trace("barony", "action_turn", error="SCHEMA_VALIDATION_ERROR", error_class="model_error", compliance="illegal"),
        _trace("barony", "action_turn", error="INVALID_TOOL_ARGS", error_class="model_error", compliance="illegal"),
        _trace("barony", "respond_transaction", error="INSUFFICIENT_RESOURCES", error_class="model_error", compliance="illegal"),
        # Non-compliance errors must be separated from format/rules rejections
        _trace("barony", "action_turn", error="OUTPUT_TRUNCATED", error_class="truncation", compliance=None),
        _trace("barony", "action_turn", error="API_ERROR", error_class="infra", compliance=None, api_error=True),
        _trace("barony", "action_turn", compliance=None, fallback_used=True),
        _trace("hacan", "select_strategy_card", error="NO_TOOL_CALL", error_class="model_error", compliance="illegal"),
        _trace("hacan", "respond_transaction", error="INSUFFICIENT_RESOURCES", error_class="model_error", compliance="illegal"),
        _trace("hacan", "respond_transaction", error="MODEL_REFUSAL", error_class="refusal", compliance=None, refusal=True),
    ]
    lp = _synthetic_schema2_log(tmp_path / "m1.jsonl", traces=traces)
    rep = analyze_match(lp)

    assert rep.winner == "barony"
    assert rep.winner_label == "mock:model-a"
    assert rep.total_planets_claimed == 1
    assert rep.total_combats == 1
    assert rep.total_transactions_accepted == 1
    assert rep.total_format_rejections == 2
    assert rep.total_rules_rejections == 3
    assert rep.total_rejections == 5

    barony = rep.per_player["barony"]
    hacan = rep.per_player["hacan"]
    assert barony.transactions_accepted == 1
    assert hacan.transactions_accepted == 1
    assert barony.vp_sources == {"custodians": 1}
    assert hacan.vp_sources == {"stage_i": 1}
    assert barony.format_rejections == 1
    assert barony.rules_rejections == 2
    assert barony.truncated_outputs == 1
    assert barony.api_errors == 1
    assert barony.fallbacks_used == 1
    assert barony.rejections_by_code == {
        "SCHEMA_VALIDATION_ERROR": 1,
        "INVALID_TOOL_ARGS": 1,
        "INSUFFICIENT_RESOURCES": 1,
    }
    assert barony.rejections_by_decision == {
        "action_turn": {"SCHEMA_VALIDATION_ERROR": 1, "INVALID_TOOL_ARGS": 1},
        "respond_transaction": {"INSUFFICIENT_RESOURCES": 1},
    }
    assert hacan.format_rejections == 1
    assert hacan.rules_rejections == 1
    assert hacan.refusals == 1

    assert rep.rejections_by_code == {
        "INSUFFICIENT_RESOURCES": 2,
        "INVALID_TOOL_ARGS": 1,
        "NO_TOOL_CALL": 1,
        "SCHEMA_VALIDATION_ERROR": 1,
    }
    assert rep.other_errors_by_code == {"API_ERROR": 1, "MODEL_REFUSAL": 1, "OUTPUT_TRUNCATED": 1}

    md = rep.to_markdown()
    assert "## VP Sources" in md
    assert "custodians" in md
    assert "stage_i" in md
    assert "## Rejections" in md
    assert "### By Error Code (Format vs Rules)" in md
    assert "### By Decision Type" in md
    assert "`SCHEMA_VALIDATION_ERROR`" in md
    assert "`INSUFFICIENT_RESOURCES`" in md
    assert "Accepted Deals:** 1" in md
    assert "mock:model-a" in md


def test_cli_analyze_single_json_and_markdown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lp = _synthetic_schema2_log(
        tmp_path / "single.jsonl",
        traces=[
            _trace("barony", "action_turn", error="NO_TOOL_CALL", error_class="model_error", compliance="illegal"),
            _trace("hacan", "move_ships", error="INSUFFICIENT_UNITS", error_class="model_error", compliance="illegal"),
        ],
    )

    rc = main(["analyze", str(lp)])
    out = capsys.readouterr()
    assert rc == 0
    assert "# Match Analytics: `synth_m1`" in out.out
    assert "| format | `NO_TOOL_CALL` | 1 |" in out.out
    assert "| rules | `INSUFFICIENT_UNITS` | 1 |" in out.out

    rc = main(["analyze", str(lp), "--json"])
    out = capsys.readouterr()
    assert rc == 0
    payload = json.loads(out.out)
    assert payload["winner"] == "barony"
    assert payload["winner_label"] == "mock:model-a"
    assert payload["total_transactions_accepted"] == 1
    assert payload["rejections"]["format"] == 1
    assert payload["rejections"]["rules"] == 1
    assert payload["rejections"]["by_category"]["format"] == {"NO_TOOL_CALL": 1}
    assert payload["rejections"]["by_category"]["rules"] == {"INSUFFICIENT_UNITS": 1}
    assert payload["per_player"]["barony"]["vp_sources"] == {"custodians": 1}


def test_cli_analyze_directory_glob_and_multi_match(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sub = tmp_path / "tourney"
    sub.mkdir()
    _synthetic_schema2_log(
        sub / "m1.jsonl",
        match_id="m1",
        winner="barony",
        traces=[
            _trace("barony", "action_turn", error="INVALID_TOOL_ARGS", error_class="model_error", compliance="illegal"),
            _trace("hacan", "action_turn", compliance="legal"),
        ],
    )
    _synthetic_schema2_log(
        sub / "m2.jsonl",
        match_id="m2",
        winner="hacan",
        traces=[
            _trace("hacan", "move_ships", error="SCHEMA_VALIDATION_ERROR", error_class="model_error", compliance="illegal"),
            _trace("barony", "action_turn", compliance="legal"),
        ],
    )
    # Non-match jsonl in the same directory must be ignored when scanning directory or glob
    _write_jsonl(sub / "errors.jsonl", [{"match_id": "m3", "error": "boom"}])

    rc = main(["analyze", str(sub), "--per-match"])
    out = capsys.readouterr()
    assert rc == 0
    assert "# Multi-Match Analytics (2 matches)" in out.out
    assert "## By Model / Agent" in out.out
    assert "`m1`" in out.out and "`m2`" in out.out
    assert "# Match Analytics: `m1`" in out.out
    assert "# Match Analytics: `m2`" in out.out

    rc = main(["analyze", str(sub / "*.jsonl"), "--json"])
    out = capsys.readouterr()
    assert rc == 0
    payload = json.loads(out.out)
    assert payload["aggregate"]["match_count"] == 2
    assert payload["aggregate"]["rejections"]["format"] == 1
    assert payload["aggregate"]["rejections"]["rules"] == 1
    assert len(payload["matches"]) == 2


def test_cli_analyze_real_engine_schema2_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    engine = GameEngine.create(match_id="real_s7", seed=7, num_players=4, max_rounds=2)
    agents = {
        fid: (HeuristicBot(seed=7 + i) if i % 2 == 0 else RandomBot(seed=7 + i))
        for i, fid in enumerate(engine.state.players)
    }
    lp = tmp_path / "real_s7.jsonl"
    with MatchLogger(lp) as logger:
        run_match(engine, agents, logger=logger)

    rep = analyze_match(lp)
    assert rep.vp_authority == "replay"
    assert rep.vp_discrepancies == []
    assert rep.total_rejections == 0

    rc = main(["analyze", str(lp)])
    out = capsys.readouterr()
    assert rc == 0
    assert "_No rejected actions._" in out.out

    # Missing file returns exit code 2
    rc = main(["analyze", str(tmp_path / "does_not_exist.jsonl")])
    out = capsys.readouterr()
    assert rc == 2
    assert "ERROR:" in out.err

    # Malformed JSON returns exit code 1
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not valid json\n", encoding="utf-8")
    rc = main(["analyze", str(bad)])
    out = capsys.readouterr()
    assert rc == 1
    assert "ERROR:" in out.err

    # Direct helper smoke check
    agg = aggregate_match_analyses([rep])
    assert agg["match_count"] == 1
    assert "# Multi-Match Analytics (1 matches)" in format_multi_match_markdown([rep])
