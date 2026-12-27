"""Tests for Issue #12: cross-round memory (--context-profile compact|extended), diplomacy history, ledger & private scratchpad."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tibench.bots.heuristic_bot import HeuristicBot
from tibench.cli import main as cli_main
from tibench.engine.models import DiplomacyMessage, EventEnvelope
from tibench.engine.replay import MatchLogger, verify_log
from tibench.engine.state_machine import GameEngine
from tibench.harness.adapters import GenerationSettings, LLMResponse, MockLLMAdapter, TokenUsage
from tibench.harness.agent import LLMAgent
from tibench.harness.prompt_builder import (
    CONTEXT_PROFILES,
    DEFAULT_CONTEXT_PROFILE,
    ThreeBlockPromptBuilder,
    validate_context_profile,
)
from tibench.harness.runner import harness_header_config, run_harness_match
from tibench.harness.tools import (
    MAX_SCRATCHPAD_CHARS,
    SCRATCHPAD_TOOL_NAME,
    get_game_tool_specs,
    parse_tool_call,
)
from tibench.rules.types import FactionId
from tibench.tournament.runner import TournamentConfig, TournamentRunner, _verify_resume_header


def _parse_block3_json(dynamic_prompt: str) -> dict[str, Any]:
    for line in dynamic_prompt.splitlines():
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise AssertionError("No JSON payload found in Block 3")


def test_context_profile_validation_and_tool_catalog() -> None:
    assert DEFAULT_CONTEXT_PROFILE == "compact"
    assert CONTEXT_PROFILES == ("compact", "extended")
    assert validate_context_profile("COMPACT") == "compact"
    assert validate_context_profile("Extended") == "extended"
    with pytest.raises(ValueError, match="context_profile"):
        validate_context_profile("ultra")

    compact_tools = get_game_tool_specs()
    extended_tools = get_game_tool_specs(include_notes=True)
    assert len(compact_tools) == 16
    assert len(extended_tools) == 17
    assert SCRATCHPAD_TOOL_NAME not in {t.name for t in compact_tools}
    assert SCRATCHPAD_TOOL_NAME in {t.name for t in extended_tools}

    # update_notes is rejected in compact mode (allow_notes=False) and accepted in extended mode
    _, _, err_compact = parse_tool_call(
        SCRATCHPAD_TOOL_NAME, {"notes": "plan"}, "action_turn", allow_notes=False
    )
    assert err_compact is not None and err_compact.error == "UNKNOWN_TOOL"

    kind, payload, err_ext = parse_tool_call(
        SCRATCHPAD_TOOL_NAME, {"notes": "ally with hacan"}, "action_turn", allow_notes=True
    )
    assert err_ext is None
    assert kind == "update_notes"
    assert payload == {"notes": "ally with hacan"}

    # Bounded size check (> MAX_SCRATCHPAD_CHARS rejected by schema)
    _, _, err_long = parse_tool_call(
        SCRATCHPAD_TOOL_NAME, {"notes": "x" * (MAX_SCRATCHPAD_CHARS + 1)}, "action_turn", allow_notes=True
    )
    assert err_long is not None and err_long.error == "SCHEMA_VALIDATION_ERROR"

    # Respects aux budget
    _, _, err_budget = parse_tool_call(
        SCRATCHPAD_TOOL_NAME, {"notes": "plan"}, "action_turn", aux_budget_remaining=0, allow_notes=True
    )
    assert err_budget is not None and err_budget.error == "TURN_BUDGET_EXHAUSTED"


def test_extended_keeps_all_round_summaries_full_diplomacy_and_privacy() -> None:
    engine = GameEngine.create("test_ctx_mem", seed=42, num_players=4)
    pb_compact = ThreeBlockPromptBuilder(FactionId.SOL, engine.state, scaffolding="neutral", context_profile="compact")
    pb_ext_sol = ThreeBlockPromptBuilder(FactionId.SOL, engine.state, scaffolding="neutral", context_profile="extended")
    pb_ext_hacan = ThreeBlockPromptBuilder(FactionId.HACAN, engine.state, scaffolding="neutral", context_profile="extended")

    # Simulate 5 round transitions (R1->R2->R3->R4->R5->R6)
    for r in range(2, 7):
        ev = EventEnvelope(
            match_id="test_ctx_mem",
            seq=r,
            round=r,
            phase=engine.state.phase.value,
            event_type="PHASE_CHANGED",
            actor=None,
            payload={"phase": "strategy", "round": r},
            state_hash="0" * 64,
        )
        pb_compact.observe_events([ev], engine.state)
        pb_ext_sol.observe_events([ev], engine.state)
        pb_ext_hacan.observe_events([ev], engine.state)

    # Add 15 public messages + 1 private message between Hacan and Barony (must NOT leak to Sol!)
    for i in range(1, 16):
        engine.state.diplomacy_messages.append(
            DiplomacyMessage(
                message_id=f"m_{i}",
                seq=100 + i,
                round=1 + (i // 4),
                phase="action",
                window_id=f"w_{i}",
                sender=FactionId.HACAN if i % 2 else FactionId.BARONY,
                channel="public",
                recipients=[],
                content=f"public msg {i}",
            )
        )
    engine.state.diplomacy_messages.append(
        DiplomacyMessage(
            message_id="m_secret",
            seq=200,
            round=4,
            phase="action",
            window_id="w_secret",
            sender=FactionId.HACAN,
            channel="private",
            recipients=[FactionId.BARONY],
            content="secret plot against sol",
        )
    )

    dec = engine.get_pending_decision()
    assert dec is not None
    b_compact = pb_compact.build_blocks(engine.state, dec)
    b_ext_sol = pb_ext_sol.build_blocks(engine.state, dec)
    b_ext_hacan = pb_ext_hacan.build_blocks(engine.state, dec)

    # Shared KV-cache invariant: Blocks 1 & 2 are byte-identical across all seats in extended mode
    assert b_ext_sol.static_system == b_ext_hacan.static_system
    assert b_ext_sol.semi_static_context == b_ext_hacan.semi_static_context
    assert b_ext_sol.static_prefix_hash() == b_ext_hacan.static_prefix_hash()
    assert b_ext_sol.cacheable_prefix_hash() == b_ext_hacan.cacheable_prefix_hash()

    # Compact keeps only last 3 round summaries (R3, R4, R5); extended keeps ALL (R1..R5)
    assert "R1:" not in b_compact.round_static_context
    assert "R2:" not in b_compact.round_static_context
    assert "R3:" in b_compact.round_static_context and "R5:" in b_compact.round_static_context
    for r in range(1, 6):
        assert f"R{r}:" in b_ext_sol.round_static_context

    # Compact keeps last 12 messages; extended keeps all 15 visible to Sol and excludes Hacan<->Barony private msg
    p_compact = _parse_block3_json(b_compact.dynamic_prompt)
    p_ext_sol = _parse_block3_json(b_ext_sol.dynamic_prompt)
    p_ext_hacan = _parse_block3_json(b_ext_hacan.dynamic_prompt)

    assert len(p_compact["recent_diplomacy"]) == 12
    assert "diplomacy_history" not in p_compact
    assert "private_notes" not in p_compact
    assert "faction_ledger" not in p_compact

    assert len(p_ext_sol["diplomacy_history"]) == 15
    assert all("secret plot" not in m["untrusted_text"] for m in p_ext_sol["diplomacy_history"])
    assert len(p_ext_hacan["diplomacy_history"]) == 16
    assert any("secret plot" in m["untrusted_text"] for m in p_ext_hacan["diplomacy_history"])


def test_extended_faction_ledger_tracks_deals_combats_and_hides_third_party_secrets() -> None:
    engine = GameEngine.create("test_ledger", seed=42, num_players=4)
    pb_sol = ThreeBlockPromptBuilder(FactionId.SOL, engine.state, scaffolding="neutral", context_profile="extended")
    pb_xxcha = ThreeBlockPromptBuilder(FactionId.XXCHA, engine.state, scaffolding="neutral", context_profile="extended")

    events = [
        EventEnvelope(
            match_id="test_ledger",
            seq=10,
            round=1,
            phase="action",
            event_type="TRANSACTION_RESOLVED",
            actor="hacan",
            payload={
                "transaction_id": "tx_1",
                "proposer": "sol",
                "target": "hacan",
                "accepted": True,
                "failed": False,
                "offer": {"trade_goods": 1, "commodities": 0, "promissory_notes": ["ceasefire"], "action_cards": []},
                "request": {"trade_goods": 0, "commodities": 2, "promissory_notes": ["support_for_the_throne"], "action_cards": ["sabotage"]},
                "non_binding_note": "truce on Mecatol",
            },
            state_hash="0" * 64,
        ),
        EventEnvelope(
            match_id="test_ledger",
            seq=11,
            round=2,
            phase="action",
            event_type="COMBAT_STARTED",
            actor="barony",
            payload={"system_id": "18_mecatol", "attacker": "barony", "defender": "sol", "combat_type": "space"},
            state_hash="0" * 64,
        ),
        EventEnvelope(
            match_id="test_ledger",
            seq=12,
            round=2,
            phase="action",
            event_type="COMBAT_ENDED",
            actor="barony",
            payload={"system_id": "18_mecatol", "combat_type": "space", "winner": "barony"},
            state_hash="0" * 64,
        ),
    ]
    pb_sol.observe_events(events, engine.state)
    pb_xxcha.observe_events(events, engine.state)

    dec = engine.get_pending_decision()
    assert dec is not None
    sol_ledger = _parse_block3_json(pb_sol.build_blocks(engine.state, dec).dynamic_prompt)["faction_ledger"]
    xxcha_ledger = _parse_block3_json(pb_xxcha.build_blocks(engine.state, dec).dynamic_prompt)["faction_ledger"]

    # Sol participated in the deal -> sees exact action_card & promissory note IDs
    assert "sabotage" in sol_ledger["deals"][0]
    assert "ceasefire" in sol_ledger["deals"][0]
    assert "truce on Mecatol" in sol_ledger["deals"][0]

    # Xxcha is a third party -> sees SFTT (public face-up) + counts (1ac, 1pn), NEVER private card names
    assert "sabotage" not in xxcha_ledger["deals"][0]
    assert "ceasefire" not in xxcha_ledger["deals"][0]
    assert "1ac" in xxcha_ledger["deals"][0]
    assert "1pn" in xxcha_ledger["deals"][0]
    assert "support_for_the_throne" in xxcha_ledger["deals"][0]

    # Combat ledger & per-faction perspective
    assert sol_ledger["combats"] == ["R2 space@18_mecatol: barony->sol (win:barony)"]
    assert sol_ledger["by_faction"]["barony"]["attacked_you"] == 1
    assert sol_ledger["by_faction"]["barony"]["combats_initiated"] == 1
    assert sol_ledger["by_faction"]["barony"]["combats_won"] == 1
    assert "attacked_you" not in xxcha_ledger["by_faction"]["barony"]


class _ScratchpadMockAdapter:
    """Calls update_notes once on its first turn, then delegates to MockLLMAdapter."""

    provider = "mock"

    def __init__(self, inner: MockLLMAdapter, note_text: str) -> None:
        self._inner = inner
        self.model_id = inner.model_id
        self.generation_settings = GenerationSettings()
        self._note_text = note_text
        self._wrote_note = False
        self.seen_notes: list[str] = []

    async def complete(self, blocks: Any, *, state: Any = None, decision: Any = None, attempt: int = 1) -> LLMResponse:
        payload = _parse_block3_json(blocks.dynamic_prompt)
        self.seen_notes.append(payload.get("private_notes", ""))
        if not self._wrote_note:
            self._wrote_note = True
            return LLMResponse(
                tool_name=SCRATCHPAD_TOOL_NAME,
                tool_args={"notes": self._note_text},
                raw_text="",
                usage=TokenUsage(input_tokens=100, output_tokens=20),
                latency_ms=1.0,
                model_id=self.model_id,
                provider=self.provider,
            )
        return await self._inner.complete(blocks, state=state, decision=decision, attempt=attempt)


@pytest.mark.asyncio
async def test_scratchpad_persists_across_turns_and_resimulates_cleanly(tmp_path: Path) -> None:
    engine = GameEngine.create("test_notes_match", seed=42, num_players=4, max_rounds=2)
    sol_adapter = _ScratchpadMockAdapter(
        MockLLMAdapter(HeuristicBot(seed=1), model_id="mock-notes"),
        note_text="R1 plan: take Mecatol, watch Barony.",
    )
    participants: dict[FactionId, Any] = {
        FactionId.SOL: LLMAgent(
            FactionId.SOL, sol_adapter, engine.state, scaffolding="neutral", context_profile="extended"
        ),
        FactionId.HACAN: LLMAgent(
            FactionId.HACAN,
            MockLLMAdapter(HeuristicBot(seed=2)),
            engine.state,
            scaffolding="neutral",
            context_profile="extended",
        ),
        FactionId.BARONY: HeuristicBot(seed=3),
        FactionId.XXCHA: HeuristicBot(seed=4),
    }
    log_path = tmp_path / "notes_match.jsonl"
    with MatchLogger(log_path) as logger:
        report = await run_harness_match(engine, participants, logger=logger)

    # Scratchpad was saved on call 1 and persisted to every subsequent call of Sol
    assert sol_adapter.seen_notes[0] == ""
    assert len(sol_adapter.seen_notes) > 2
    assert all(n == "R1 plan: take Mecatol, watch Barony." for n in sol_adapter.seen_notes[1:])
    # Never leaked to Hacan
    assert participants[FactionId.HACAN].prompt_builder.private_notes == ""

    # Metrics & header
    assert report.context_profile == "extended"
    assert report.per_player[FactionId.SOL].notes_updates == 1
    assert report.per_player[FactionId.SOL].context_profile == "extended"
    hc = harness_header_config(participants)
    assert hc["context_profile"] == "extended"

    # Full replay & resimulation must pass 100% (update_notes does not touch engine state)
    ver = verify_log(log_path, verify_hashes=True, resimulate=True)
    assert ver.complete and ver.resimulated


@pytest.mark.asyncio
async def test_tournament_context_profile_recorded_and_verified_on_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "tourney_ext"
    cfg_ext = TournamentConfig(
        models=["mock:heuristic", "mock:random"],
        seeds=[42],
        num_players=4,
        max_rounds=2,
        duplicate_bridge=False,
        scaffolding="neutral",
        context_profile="extended",
        out_dir=out_dir,
    )
    rep = await TournamentRunner(cfg_ext).run()
    assert rep.context_profile == "extended"
    assert rep.to_dict()["context_profile"] == "extended"
    assert "`extended`" in rep.to_markdown()
    assert len(rep.match_logs) == 1
    log_path = Path(rep.match_logs[0])

    # Verify resume header accepts extended and rejects compact!
    from tibench.tournament.runner import build_duplicate_bridge_schedule

    entry = build_duplicate_bridge_schedule(
        ["mock:heuristic", "mock:random"], [42], 4, duplicate_bridge=False, max_rounds=2
    )[0]
    assert _verify_resume_header(
        log_path, entry, 4, 2, scaffolding="neutral", context_profile="extended"
    )
    assert not _verify_resume_header(
        log_path, entry, 4, 2, scaffolding="neutral", context_profile="compact"
    )

    # Re-running with compact must NOT resume the extended log (resumed_matches == 0)
    cfg_compact = TournamentConfig(
        models=["mock:heuristic", "mock:random"],
        seeds=[42],
        num_players=4,
        max_rounds=2,
        duplicate_bridge=False,
        scaffolding="neutral",
        context_profile="compact",
        resume=True,
        out_dir=out_dir,
    )
    rep2 = await TournamentRunner(cfg_compact).run()
    assert rep2.resumed_matches == 0
    assert rep2.context_profile == "compact"


def test_cli_benchmark_context_profile_extended(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_log = tmp_path / "cli_ext.jsonl"
    rc = cli_main(
        [
            "benchmark",
            "--players",
            "4",
            "--seed",
            "42",
            "--max-rounds",
            "2",
            "--default",
            "mock:heuristic",
            "--context-profile",
            "extended",
            "--out",
            str(out_log),
        ]
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["context_profile"] == "extended"
    hdr = json.loads(out_log.read_text(encoding="utf-8").splitlines()[0])
    assert hdr["harness_config"]["context_profile"] == "extended"
