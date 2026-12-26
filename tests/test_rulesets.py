"""Tests for closed ruleset presets, replay compatibility, prompts, tournaments, and CLI (#23)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from tibench.bots import HeuristicBot, RandomBot, run_match
from tibench.engine import GameEngine, MatchLogger
from tibench.engine.replay import verify_log
from tibench.harness.prompt_builder import ThreeBlockPromptBuilder, build_static_system_prompt
from tibench.mcp.session import McpMatchConfig, validate_mcp_config
from tibench.rules.rulesets import (
    DEFAULT_RULESET,
    RULESETS,
    all_ruleset_names,
    get_ruleset,
    implemented_ruleset_names,
    validate_ruleset_catalog,
)
from tibench.rules.types import FactionId
from tibench.tournament.runner import (
    TournamentConfig,
    TournamentRunner,
    _verify_resume_header,
    build_duplicate_bridge_schedule,
)


def test_all_rulesets_catalog_valid() -> None:
    assert DEFAULT_RULESET == "lite-1"
    assert "lite-1" in implemented_ruleset_names()
    assert "lite-2" in implemented_ruleset_names()
    for name in all_ruleset_names():
        rs = get_ruleset(name, require_implemented=False)
        errors = validate_ruleset_catalog(rs, min_seats=6)
        assert errors == [], f"Ruleset {name} failed validation: {errors}"


def test_get_ruleset_rejects_unknown_and_unimplemented() -> None:
    with pytest.raises(ValueError, match="Unknown ruleset"):
        get_ruleset("nonexistent-ruleset")
    for name, rs in RULESETS.items():
        if not rs.implemented:
            with pytest.raises(ValueError, match="not yet implemented"):
                get_ruleset(name, require_implemented=True)
            assert get_ruleset(name, require_implemented=False).name == name


@pytest.mark.parametrize("ruleset", implemented_ruleset_names())
def test_bots_and_resimulate_work_for_every_implemented_ruleset(ruleset: str, tmp_path: Path) -> None:
    log_path = tmp_path / f"match_{ruleset}.jsonl"
    engine = GameEngine.create(
        match_id=f"rs_{ruleset}_4p",
        seed=42,
        num_players=4,
        max_rounds=2,
        ruleset=ruleset,
    )
    assert engine.state.ruleset == ruleset
    factions = list(engine.state.players.keys())
    agents = {
        factions[0]: HeuristicBot(seed=101),
        factions[1]: RandomBot(seed=102),
        factions[2]: HeuristicBot(seed=103),
        factions[3]: RandomBot(seed=104),
    }
    with MatchLogger(log_path) as logger:
        summary = run_match(engine, agents, logger=logger)
    assert summary.total_events > 0

    header = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    assert header["engine_config"]["ruleset"] == ruleset

    report = verify_log(log_path, resimulate=True)
    assert report.resimulated and report.events > 0


def test_lite1_hash_compatible_with_legacy_header_without_ruleset(tmp_path: Path) -> None:
    """Logs written before #23 (without engine_config.ruleset) must resimulate as lite-1."""
    log_path = tmp_path / "legacy_no_ruleset.jsonl"
    engine = GameEngine.create("legacy_rs", seed=7, num_players=4, max_rounds=1, ruleset="lite-1")
    factions = list(engine.state.players.keys())
    agents = {fid: RandomBot(seed=200 + i) for i, fid in enumerate(factions)}
    with MatchLogger(log_path) as logger:
        run_match(engine, agents, logger=logger)

    lines = log_path.read_text(encoding="utf-8").splitlines()
    hdr = json.loads(lines[0])
    hdr["engine_config"].pop("ruleset", None)
    hdr["initial_state"].pop("ruleset", None)
    lines[0] = json.dumps(hdr, sort_keys=True, separators=(",", ":"))
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = verify_log(log_path, resimulate=True)
    assert report.resimulated and report.events > 0

    eng_l1 = GameEngine.create("hash_cmp", seed=42, num_players=4, ruleset="lite-1")
    eng_l2 = GameEngine.create("hash_cmp", seed=42, num_players=4, ruleset="lite-2")
    assert eng_l1.state.compute_state_hash() != eng_l2.state.compute_state_hash()


def test_prompt_static_block_depends_on_ruleset_and_shared_across_seats() -> None:
    p1 = build_static_system_prompt(ruleset="lite-1", scaffolding="neutral")
    p2 = build_static_system_prompt(ruleset="lite-2", scaffolding="neutral")
    assert "ruleset=lite-1" in p1
    assert "ruleset=lite-2" in p2
    assert p1 != p2

    eng = GameEngine.create("prompt_rs", seed=42, num_players=4, ruleset="lite-2")
    dec = eng.get_pending_decision()
    assert dec is not None
    b_sol = ThreeBlockPromptBuilder(FactionId.SOL, eng.state, scaffolding="neutral").build_blocks(eng.state, dec)
    b_hacan = ThreeBlockPromptBuilder(FactionId.HACAN, eng.state, scaffolding="neutral").build_blocks(eng.state, dec)
    assert b_sol.static_system == b_hacan.static_system
    assert "ruleset=lite-2" in b_sol.static_system


def test_tournament_records_ruleset_and_blocks_cross_ruleset_resume(tmp_path: Path) -> None:
    cfg_l2 = TournamentConfig(
        models=["heuristic", "random"],
        seeds=[42],
        num_players=4,
        max_rounds=1,
        ruleset="lite-2",
        duplicate_bridge=False,
        mirror_seating=False,
        out_dir=tmp_path / "t_l2",
    )
    report = asyncio.run(TournamentRunner(cfg_l2).run())
    assert report.ruleset == "lite-2"
    assert report.to_dict()["ruleset"] == "lite-2"
    assert "`lite-2`" in report.to_markdown()

    # Cached lite-2 log must NOT be reused when resuming under lite-1
    log_path = Path(report.match_logs[0])
    entry = build_duplicate_bridge_schedule(
        cfg_l2.models,
        cfg_l2.seeds,
        num_players=cfg_l2.num_players,
        duplicate_bridge=cfg_l2.duplicate_bridge,
        max_rounds=cfg_l2.max_rounds,
        mirrored=cfg_l2.mirror_seating,
    )[0]
    assert _verify_resume_header(log_path, entry, 4, 1, ruleset="lite-2") is True
    assert _verify_resume_header(log_path, entry, 4, 1, ruleset="lite-1") is False


def test_mcp_config_validates_ruleset() -> None:
    validate_mcp_config(McpMatchConfig(players=4, seed=42, ruleset="lite-2"))
    with pytest.raises(ValueError, match="not yet implemented"):
        validate_mcp_config(McpMatchConfig(players=4, seed=42, ruleset="base"))
