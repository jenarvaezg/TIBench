"""Third audit — replay integrity (verify-replay, hash chain, action log, resimulation), viewer robustness, CLI.

Items: 26 (JS UNITS_DESTROYED.damaged_destroyed), 27 (verify-replay strictness), 28 (hash chain + action records +
--resimulate, schema 2.0), 29 (legacy demos), 30 (viewer robustness, `view --port 0`, .env loader), 43 (model pin).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from tibench.bots import HeuristicBot, RandomBot, run_match
from tibench.cli import _build_agents, _parse_dotenv_line, main
from tibench.engine import GameEngine, MatchLogger
from tibench.engine.models import PassTurnAction, SelectStrategyCardAction, compute_event_chain_hash
from tibench.engine.replay import (
    SCHEMA_VERSION,
    LegacySchemaError,
    ReplayVerificationError,
    replay_match,
    verify_log,
)
from tibench.harness.adapters import MockLLMAdapter
from tibench.harness.agent import LLMAgent
from tibench.harness.runner import run_harness_match

ROOT = Path(__file__).resolve().parents[1]
VIEWER_JS = ROOT / "viewer" / "js"
DEMOS = ROOT / "viewer" / "demos"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is required for viewer JS tests")


# ---------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------


def _bot_log(path: Path, players: int = 4, seed: int = 3) -> Path:
    engine = GameEngine.create(match_id=f"t3_{players}p_{seed}", seed=seed, num_players=players)
    agents = {
        fid: (HeuristicBot(seed=seed + i) if i % 2 == 0 else RandomBot(seed=seed + i))
        for i, fid in enumerate(engine.state.players)
    }
    with MatchLogger(path) as logger:
        run_match(engine, agents, logger=logger)
    return path


@pytest.fixture(scope="module")
def full_log(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _bot_log(tmp_path_factory.mktemp("full") / "m.jsonl")


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in records))
    return path


def _cli(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    rc = main(list(argv))
    cap = capsys.readouterr()
    return rc, cap.out + cap.err


def _node(script: str, *args: str, tmp_path: Path) -> str:
    path = tmp_path / "script.mjs"
    path.write_text(script, encoding="utf-8")
    res = subprocess.run([NODE, str(path), *args], capture_output=True, text=True, timeout=180, check=False)
    assert res.returncode == 0, res.stderr
    return res.stdout


def _rechain(records: list[dict]) -> list[dict]:
    """What an attacker can do: recompute every chain link after editing envelopes (the chain is not a signature)."""
    chain = records[0]["initial_state_hash"]
    for rec in records:
        if rec.get("record_type") == "event":
            chain = compute_event_chain_hash(chain, rec)
            rec["chain_hash"] = chain
    return records


# ---------------------------------------------------------------------------------------------------------------
# 26 — JS UNITS_DESTROYED must honour damaged_destroyed
# ---------------------------------------------------------------------------------------------------------------

_DAMAGED_JS = """
const { applyEvent } = await import(process.argv[2]);
const st = { players: {}, systems: { s1: { system_id: "s1", planets: [], space_units: {
  sol: { units: { dreadnought: 2 }, damaged: {} } } } } };
applyEvent(st, { seq: 1, event_type: "UNIT_DAMAGED", payload: { faction: "sol", system_id: "s1", unit_type: "dreadnought", count: 1 } });
const afterDamage = structuredClone(st.systems.s1.space_units.sol);
// The damaged dreadnought dies, the undamaged one survives: it must NOT be drawn as damaged.
applyEvent(st, { seq: 2, event_type: "UNITS_DESTROYED", payload: { faction: "sol", system_id: "s1",
  units: { dreadnought: 1 }, damaged_destroyed: { dreadnought: 1 } } });
const afterKill = structuredClone(st.systems.s1.space_units.sol);
// Old logs without damaged_destroyed keep the previous behaviour (clamp only).
applyEvent(st, { seq: 3, event_type: "UNIT_DAMAGED", payload: { faction: "sol", system_id: "s1", unit_type: "dreadnought", count: 1 } });
st.systems.s1.space_units.sol.units.dreadnought = 2;
applyEvent(st, { seq: 4, event_type: "UNITS_DESTROYED", payload: { faction: "sol", system_id: "s1", units: { dreadnought: 1 } } });
console.log(JSON.stringify({ afterDamage, afterKill, legacy: st.systems.s1.space_units.sol }));
"""


@needs_node
def test_js_units_destroyed_removes_destroyed_damaged_copies(tmp_path: Path) -> None:
    out = json.loads(_node(_DAMAGED_JS, (VIEWER_JS / "state_engine.js").as_uri(), tmp_path=tmp_path))
    assert out["afterDamage"] == {"units": {"dreadnought": 2}, "damaged": {"dreadnought": 1}}
    assert out["afterKill"]["units"] == {"dreadnought": 1}
    assert out["afterKill"]["damaged"] == {}  # was {"dreadnought": 1}: phantom damaged ship
    assert out["legacy"] == {"units": {"dreadnought": 1}, "damaged": {"dreadnought": 1}}


# ---------------------------------------------------------------------------------------------------------------
# 28 — schema 2.0: header, hash chain, action records, resimulation
# ---------------------------------------------------------------------------------------------------------------


def test_header_is_schema_2_with_engine_creation_parameters(full_log: Path) -> None:
    header = _records(full_log)[0]
    assert header["schema_version"] == SCHEMA_VERSION == "2.0"
    cfg = header["engine_config"]
    assert cfg == {
        "match_id": header["match_id"],
        "seed": header["seed"],
        "num_players": 4,
        "ruleset": "lite-1",
        "factions": [p["faction"] for p in sorted(header["initial_state"]["players"].values(), key=lambda p: p["seat"])],
        "max_rounds": header["max_rounds"],
        "vp_to_win": header["vp_to_win"],
    }
    from tibench.rules.types import FactionId

    rebuilt = GameEngine.create(**{**cfg, "factions": [FactionId(f) for f in cfg["factions"]]})
    assert rebuilt.state.compute_state_hash() == header["initial_state_hash"]


def test_every_event_is_chained_and_preceded_by_its_action(full_log: Path) -> None:
    recs = _records(full_log)
    chain = recs[0]["initial_state_hash"]
    last_seq = 0
    n_actions = 0
    for rec in recs[1:]:
        if rec["record_type"] == "action":
            assert rec["seq_before"] == last_seq
            assert {"player", "action"} <= set(rec) and "action_type" in rec["action"]
            n_actions += 1
        elif rec["record_type"] == "event":
            chain = compute_event_chain_hash(chain, rec)
            assert rec["chain_hash"] == chain
            last_seq = rec["seq"]
    assert n_actions > 100
    assert recs[-2]["record_type"] == "event" or recs[-1]["record_type"] == "round_snapshot"


@pytest.mark.parametrize(("players", "seed"), [(4, 3), (6, 8)])
def test_full_bot_log_verifies_and_resimulates(tmp_path: Path, players: int, seed: int) -> None:
    log = _bot_log(tmp_path / "m.jsonl", players, seed)
    report = verify_log(log, resimulate=True)
    assert report.complete and report.chain_verified and report.resimulated and not report.legacy
    assert report.state.winner is not None
    assert report.actions > 100


def test_harness_match_with_retries_resimulates(tmp_path: Path) -> None:
    """LLM turns call engine.step several times (aux actions, rejected attempts, fallbacks): all accepted actions
    are logged, rejected ones neither log nor shift the RNG, so re-running the actions reproduces every event."""
    eng = GameEngine.create("t3_harness", seed=21, num_players=4, max_rounds=3)
    participants = {}
    for seat, fid in enumerate(eng.state.players):
        adapter = MockLLMAdapter(HeuristicBot(seed=seat), model_id="mock-faulty", fault_rate=0.25, seed=seat)
        participants[fid] = LLMAgent(fid, adapter, eng.state, max_retries=2)
    log = tmp_path / "h.jsonl"
    with MatchLogger(log) as logger:
        report = asyncio.run(run_harness_match(eng, participants, logger=logger))
    assert sum(p.illegal_attempts for p in report.per_player.values()) > 0  # rejected steps happened
    rep = verify_log(log, resimulate=True)
    assert rep.resimulated and rep.complete and rep.events == report.total_events


def test_rejected_step_leaves_rng_chain_and_journal_untouched() -> None:
    eng = GameEngine.create("t3_rng", seed=5, num_players=4)
    rng_before = eng._rng.getstate()
    chain_before = eng._chain_head
    res = eng.step(eng.get_pending_decision().player_id, PassTurnAction())  # wrong decision kind
    assert not res.ok
    assert eng._rng.getstate() == rng_before and eng._chain_head == chain_before
    assert eng.drain_action_journal() == []
    dec = eng.get_pending_decision()
    card = eng.get_legal_domain(dec)["available_cards"][0]
    ok = eng.step(dec.player_id, SelectStrategyCardAction(card_id=card))
    assert ok.ok
    journal = eng.drain_action_journal()
    assert len(journal) == 1 and journal[0]["seq_before"] == 0 and journal[0]["player"] == dec.player_id.value
    assert journal[0]["action"] == {"action_type": "select_strategy_card", "card_id": card}
    assert ok.events[-1].chain_hash == eng._chain_head


def test_exception_inside_step_restores_chain_head(monkeypatch: pytest.MonkeyPatch) -> None:
    eng = GameEngine.create("t3_exc", seed=5, num_players=4)
    head = eng._chain_head

    def boom(self, player_id, action):  # noqa: ANN001
        self._emit("PLAYER_PASSED", player_id, {"faction": player_id.value})
        raise RuntimeError("boom after mutation")

    monkeypatch.setattr(GameEngine, "_step_inner", boom)
    with pytest.raises(RuntimeError):
        eng.step(eng.get_pending_decision().player_id, PassTurnAction())
    assert eng._chain_head == head
    assert eng.drain_action_journal() == []


@pytest.mark.parametrize(
    ("event_type", "mutate"),
    [
        ("COMBAT_ROUND_RESOLVED", lambda r: r["payload"].__setitem__("attacker_rolls", [10, 10, 10])),
        ("COMBAT_STARTED", lambda r: r.__setitem__("actor", "nobody")),
        ("PHASE_CHANGED", lambda r: r.__setitem__("round", 99)),
    ],
)
def test_rewritten_envelope_breaks_hash_chain(
    tmp_path: Path, full_log: Path, capsys: pytest.CaptureFixture[str], event_type: str, mutate
) -> None:  # noqa: ANN001
    recs = _records(full_log)
    target = next((r for r in recs if r.get("event_type") == event_type), None)
    if target is None:
        pytest.skip(f"no {event_type} in this match")
    mutate(target)
    log = _write(tmp_path / "t.jsonl", recs)
    rc, out = _cli(capsys, "verify-replay", str(log))
    assert rc == 1
    assert "hash chain broken" in out and f"seq={target['seq']}" in out


def test_resimulate_catches_rewritten_dice_even_with_recomputed_chain(
    tmp_path: Path, full_log: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    recs = _records(full_log)
    combat = next((r for r in recs if r.get("event_type") == "COMBAT_ROUND_RESOLVED"), None)
    if combat is None:
        pytest.skip("no combat in this match")
    for roll in combat["payload"]["attacker_rolls"]:  # rewrite the dice, keep hits/state untouched
        roll["roll"] = 1 if roll["roll"] != 1 else 2
    log = _write(tmp_path / "t.jsonl", _rechain(recs))
    rc, out = _cli(capsys, "verify-replay", str(log))
    assert rc == 0  # state hashes + a recomputed chain cannot see informational dice...
    rc, out = _cli(capsys, "verify-replay", "--resimulate", str(log))
    assert rc == 1 and "resimulate" in out and f"seq={combat['seq']}" in out  # ...re-running the RNG can


def test_resimulate_catches_tampered_action_record(tmp_path: Path, full_log: Path) -> None:
    recs = _records(full_log)
    act = next(r for r in recs if r.get("record_type") == "action" and r["action"]["action_type"] == "select_strategy_card")
    act["action"]["card_id"] = "imperial" if act["action"]["card_id"] != "imperial" else "leadership"
    log = _write(tmp_path / "t.jsonl", recs)
    verify_log(log)  # events untouched: plain verification still passes
    with pytest.raises(ReplayVerificationError, match="resimulate"):
        verify_log(log, resimulate=True)


def test_resimulate_rejects_header_that_does_not_rebuild_initial_state(tmp_path: Path, full_log: Path) -> None:
    recs = _records(full_log)
    recs[0]["engine_config"]["seed"] += 1
    with pytest.raises(ReplayVerificationError, match="does not reproduce"):
        verify_log(_write(tmp_path / "t.jsonl", recs), resimulate=True)


# ---------------------------------------------------------------------------------------------------------------
# 27 — truncation, seq continuity, malformed records
# ---------------------------------------------------------------------------------------------------------------


def test_truncated_log_fails_unless_allow_partial(tmp_path: Path, full_log: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lines = full_log.read_text().splitlines(keepends=True)
    head = tmp_path / "head.jsonl"
    head.write_text("".join(lines[:100]))
    rc, out = _cli(capsys, "verify-replay", str(head))
    assert rc == 1 and "incomplete log" in out and "GAME_ENDED" in out and "OK" not in out
    rc, out = _cli(capsys, "verify-replay", "--allow-partial", "--resimulate", str(head))
    assert rc == 0 and "PARTIAL" in out

    cut = tmp_path / "cut.jsonl"
    cut.write_text("".join(lines)[: len("".join(lines[:40])) + 25])  # last line cut mid-record
    rc, out = _cli(capsys, "verify-replay", "--allow-partial", str(cut))
    assert rc == 1 and "line 41" in out and "truncated" in out


def _event_line_idx(recs: list[dict], nth: int) -> int:
    return [i for i, r in enumerate(recs) if r.get("record_type") == "event"][nth]


@pytest.mark.parametrize(
    ("name", "edit", "expected"),
    [
        ("gap", lambda recs: recs.pop(_event_line_idx(recs, 10)), "event seq gap: expected seq=11, got seq=12"),
        ("duplicate", lambda recs: recs.insert(_event_line_idx(recs, 10), dict(recs[_event_line_idx(recs, 10)])),
         "duplicate/out-of-order seq"),
        ("after_end", lambda recs: recs.append({"record_type": "action", "seq_before": recs[_event_line_idx(recs, -1)]["seq"],
                                                 "player": "sol", "action": {"action_type": "pass_turn"}}),
         "action after the terminal GAME_ENDED"),
        ("event_after_end", lambda recs: recs.append({**recs[_event_line_idx(recs, -1)], "seq": recs[_event_line_idx(recs, -1)]["seq"] + 1}),
         "after the terminal GAME_ENDED"),
        ("second_header", lambda recs: recs.insert(3, dict(recs[0])), "second match_header"),
        ("no_state_hash", lambda recs: recs[_event_line_idx(recs, 3)].pop("state_hash"), "malformed event record: state_hash"),
        ("no_initial_state", lambda recs: recs[0].pop("initial_state"), "missing field 'initial_state'"),
        ("no_engine_config", lambda recs: recs[0].pop("engine_config"), "missing field 'engine_config'"),
        ("event_first", lambda recs: recs.insert(0, recs[_event_line_idx(recs, 0)]), "expected a match_header as the first record"),
        ("bad_schema", lambda recs: recs[0].__setitem__("schema_version", "9.9"), "unsupported schema_version '9.9'"),
        ("bad_action", lambda recs: recs.insert(1, {"record_type": "action", "seq_before": 0, "player": "sol"}),
         "'action' must be an object"),
        ("misplaced_action", lambda recs: recs.insert(1, {"record_type": "action", "seq_before": 7, "player": "sol", "action": {}}),
         "action record out of place"),
        ("payload_garbage", lambda recs: recs[_event_line_idx(recs, 2)].__setitem__("payload", {"oops": 1}), "cannot be applied"),
    ],
)
def test_malformed_logs_fail_with_line_numbers_not_tracebacks(
    tmp_path: Path, full_log: Path, capsys: pytest.CaptureFixture[str], name: str, edit, expected: str
) -> None:  # noqa: ANN001
    recs = _records(full_log)
    edit(recs)
    log = _write(tmp_path / f"{name}.jsonl", recs)
    rc, out = _cli(capsys, "verify-replay", str(log))
    assert rc == 1, out
    assert out.startswith("FAIL:") and expected in out and "Traceback" not in out
    assert re.search(r"line \d+", out) or "Initial state" in out


@pytest.mark.parametrize("garbage", ["{not json", "[1, 2]", "null", '"text"'])
def test_non_object_lines_fail_cleanly(tmp_path: Path, full_log: Path, capsys: pytest.CaptureFixture[str], garbage: str) -> None:
    lines = full_log.read_text().splitlines()
    lines.insert(5, garbage)
    log = tmp_path / "g.jsonl"
    log.write_text("\n".join(lines) + "\n")
    rc, out = _cli(capsys, "verify-replay", str(log))
    assert rc == 1 and "line 6" in out and "Traceback" not in out


def test_replay_match_is_strict_by_default(tmp_path: Path, full_log: Path) -> None:
    lines = full_log.read_text().splitlines(keepends=True)
    head = tmp_path / "head.jsonl"
    head.write_text("".join(lines[:60]))
    with pytest.raises(ReplayVerificationError, match="incomplete"):
        replay_match(head)
    state, n = replay_match(head, allow_partial=True)
    assert n > 0 and state.winner is None


# ---------------------------------------------------------------------------------------------------------------
# 29 — legacy schema 1.0 demos
# ---------------------------------------------------------------------------------------------------------------


def _legacy_copy(tmp_path: Path, full_log: Path) -> Path:
    """A schema-1.0-shaped log (no actions / chain), as written before this change."""
    recs = []
    for r in _records(full_log):
        if r["record_type"] == "action":
            continue
        r.pop("chain_hash", None)
        if r["record_type"] == "match_header":
            r["schema_version"] = "1.0"
            r.pop("engine_config")
        recs.append(r)
    return _write(tmp_path / "legacy.jsonl", recs)


def test_legacy_logs_are_reported_as_legacy(tmp_path: Path, full_log: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = _legacy_copy(tmp_path, full_log)
    rc, out = _cli(capsys, "verify-replay", str(log))
    assert rc == 3 and "legacy schema 1.0" in out and "not verifiable" in out
    with pytest.raises(LegacySchemaError):
        replay_match(log)
    rc, out = _cli(capsys, "verify-replay", "--allow-legacy", str(log))
    assert rc == 0 and out.startswith("LEGACY OK")  # same engine: state hashes still match
    rc, out = _cli(capsys, "verify-replay", "--allow-legacy", "--resimulate", str(log))
    assert rc == 3 and "cannot resimulate" in out


def _manifest() -> list[dict]:
    return json.loads((DEMOS / "manifest.json").read_text(encoding="utf-8"))


def test_demo_manifest_is_fresh_and_labels_legacy_demos() -> None:
    res = subprocess.run(
        [sys.executable, str(ROOT / "viewer" / "update_manifest.py"), "--check"], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr
    for item in _manifest():
        header = json.loads((DEMOS / Path(item["url"]).name).open(encoding="utf-8").readline())
        assert item.get("legacy", False) == (header.get("schema_version", "1.0") == "1.0")
    names = {Path(i["url"]).name: i for i in _manifest()}
    # The two real LLM matches cannot be regenerated: they stay, explicitly labelled legacy.
    assert names["v4_full10vp_diplomacy_4x_qwen7b.jsonl"]["legacy"] is True
    assert names["v6_full10vp_4x_qwen3_8b.jsonl"]["legacy"] is True


@pytest.mark.parametrize("item", _manifest(), ids=lambda i: Path(i["url"]).name)
def test_viewer_demos_verify_or_are_detected_as_legacy(capsys: pytest.CaptureFixture[str], item: dict) -> None:
    """CI gate (tests.yml + pages.yml before deploy): current-schema demos must verify; legacy ones must be legacy."""
    path = DEMOS / Path(item["url"]).name
    if item.get("legacy"):
        rc, out = _cli(capsys, "verify-replay", str(path))
        assert rc == 3, out
        rc, out = _cli(capsys, "verify-replay", "--allow-legacy", str(path))
        assert rc == 0 and out.startswith("LEGACY"), out
    else:
        rc, out = _cli(capsys, "verify-replay", "--resimulate", str(path))
        assert rc == 0 and out.startswith("OK"), out


def test_split_bot_mode_is_the_demo_6p_recipe() -> None:
    """viewer/demos/demo_6p_v2_diplomacy.jsonl = `simulate --players 6 --seed 77 --bots split --match-id probe_6p_s77`."""
    from tibench.rules.types import FactionId

    factions = list(GameEngine.create("x", seed=77, num_players=6).state.players)
    agents = _build_agents(factions, "split", 77)
    assert [a.name for a in agents.values()] == ["HeuristicBot"] * 3 + ["RandomBot"] * 3
    assert isinstance(agents[FactionId.SOL], HeuristicBot) and isinstance(agents[factions[-1]], RandomBot)


# ---------------------------------------------------------------------------------------------------------------
# readers must ignore `action` records / chain_hash
# ---------------------------------------------------------------------------------------------------------------


def test_eval_readers_accept_schema_2_logs(full_log: Path) -> None:
    from tibench.eval import analyze_match_diplomacy
    from tibench.eval.match_analytics import analyze_match

    assert analyze_match(full_log).completed
    analyze_match_diplomacy(full_log)


_STORE2_JS = """
import fs from "fs";
const { MatchStore } = await import(process.argv[2]);
const store = new MatchStore();
const lines = fs.readFileSync(process.argv[3], "utf8").split("\\n").filter(Boolean);
store.ingestLines(lines, true);
console.log(JSON.stringify({ frames: store.length, skipped: store.skippedLines, schema: store.schemaVersion,
  legacy: store.legacy, phase: store.liveState.phase }));
"""


@needs_node
def test_viewer_store_loads_schema_2_logs_and_flags_legacy(tmp_path: Path, full_log: Path) -> None:
    n_events = sum(1 for r in _records(full_log) if r["record_type"] == "event")
    out = json.loads(_node(_STORE2_JS, (VIEWER_JS / "state_engine.js").as_uri(), str(full_log), tmp_path=tmp_path))
    assert out == {"frames": n_events + 1, "skipped": 0, "schema": "2.0", "legacy": False, "phase": "game_over"}
    legacy = _legacy_copy(tmp_path, full_log)
    out = json.loads(_node(_STORE2_JS, (VIEWER_JS / "state_engine.js").as_uri(), str(legacy), tmp_path=tmp_path))
    assert out["legacy"] is True and out["schema"] == "1.0" and out["skipped"] == 0


# ---------------------------------------------------------------------------------------------------------------
# 30 — viewer robustness
# ---------------------------------------------------------------------------------------------------------------

_ROBUST_JS = """
const { MatchStore, applyEvent } = await import(process.argv[2]);
const header = process.argv[3];
const ev = JSON.parse(process.argv[4]);
console.warn = () => {};
const store = new MatchStore();
const bad = [
  "null", "[]", "42",
  JSON.stringify({ record_type: "event", seq: 1, event_type: "PHASE_CHANGED", payload: {} }),  // before header
  JSON.stringify({ record_type: "match_header", match_id: "x" }),                                // no initial_state
  header,
  JSON.stringify({ record_type: "event", seq: 1 }),                                               // no event_type
  JSON.stringify({ record_type: "event", seq: 1, event_type: "SHIPS_MOVED", payload: "zzz" }),    // payload not object
  JSON.stringify({ record_type: "event", seq: 1, event_type: "SHIPS_MOVED", actor: "sol",
                   payload: { faction: "sol", to_system: Object.keys(JSON.parse(header).initial_state.systems)[0],
                              moves: 5 } }),                                                       // applyEvent throws
  JSON.stringify({ record_type: "llm_trace" }),                                                   // no player_id
  JSON.stringify({ record_type: "action", seq_before: 0, player: "sol", action: { action_type: "pass_turn" } }),
  JSON.stringify({ record_type: "mystery_future_type" }),
  JSON.stringify(ev),
];
let threw = null;
try { store.ingestLines(bad, true); } catch (e) { threw = String(e); }
const st = store.getStateAt(store.length - 1);
console.log(JSON.stringify({ threw, frames: store.length, skipped: store.skippedLines,
  lines: store.skipped.map(s => s.line), reasons: store.skipped.map(s => s.reason),
  consistent: JSON.stringify(st) === JSON.stringify(store.liveState) }));
"""


@needs_node
def test_match_store_ingest_never_throws_and_records_skipped_lines(tmp_path: Path, full_log: Path) -> None:
    recs = _records(full_log)
    header = json.dumps(recs[0])
    first_event = next(r for r in recs if r["record_type"] == "event")
    out = json.loads(
        _node(_ROBUST_JS, (VIEWER_JS / "state_engine.js").as_uri(), header, json.dumps(first_event), tmp_path=tmp_path)
    )
    assert out["threw"] is None
    assert out["frames"] == 2  # MATCH_START + the one valid event
    assert out["lines"] == [1, 2, 3, 4, 5, 7, 8, 9, 10]  # `action` / unknown types are ignored, not "corrupt"
    assert out["skipped"] == 9
    assert any("antes del match_header" in r for r in out["reasons"])
    assert any("no aplicable" in r for r in out["reasons"])
    assert out["consistent"]  # a half-applied event did not corrupt the live state


def test_app_surfaces_skipped_lines_in_the_ui() -> None:
    app = (VIEWER_JS / "app.js").read_text(encoding="utf-8")
    html = (ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
    assert 'id="log-warnings"' in html
    assert "function updateLogWarnings" in app and "store.skippedLines" in app and "store.legacy" in app
    assert "updateLogWarnings();" in app


_LOGTEXT_JS = """
const m = await import(process.argv[2]);
const out = {};
const full = '{"a":1}\\n{"b":2}\\n';
const partial = full + '{"c":';
out.livePartial = m.sliceCompleteLines(partial, 0, false);
out.autoPartial = m.sliceCompleteLines(partial, 0, "auto");
out.autoComplete = m.sliceCompleteLines(full + '{"c":3}', 0, "auto");
out.diskPartial = m.sliceCompleteLines(partial, 0, true).lines.length;
// next poll: the partial line completed -> it is ingested, not lost
const grown = partial + '3}\\n';
out.nextPoll = m.sliceCompleteLines(grown, out.livePartial.end, false);
const h1 = '{"agent_labels":{},"created_utc":"2026-01-01","match_id":"m1"}\\n{"x":1}\\n';
const h2 = '{"agent_labels":{},"created_utc":"2026-01-02","match_id":"m1"}\\n{"x":1}\\n{"x":2}\\n{"x":3}\\n';
const fp = m.fingerprintOf(h1);
out.sameGrown = m.isReplacedLog(h1 + '{"x":2}\\n', fp);
out.replacedLonger = m.isReplacedLog(h2, fp);
out.headerStillWriting = m.isReplacedLog(h1.slice(0, 20), fp);
const fake = (api, manifest) => async url => {
  const body = url === "/api/logs" ? api : manifest;
  if (body === undefined) throw new Error("offline");
  return { ok: body !== null, json: async () => body };
};
out.emptyLogsDir = await m.probeLogSources(fake([], [{ url: "./demos/a.jsonl" }]));
out.pages = await m.probeLogSources(fake(undefined, [{ url: "./demos/a.jsonl" }]));
out.withLogs = await m.probeLogSources(fake([{ url: "/logs/x.jsonl" }], [{ url: "./demos/a.jsonl" }]));
console.log(JSON.stringify(out));
"""


@needs_node
def test_live_tail_keeps_partial_lines_detects_replacement_and_empty_logs_dir(tmp_path: Path) -> None:
    out = json.loads(_node(_LOGTEXT_JS, (VIEWER_JS / "log_text.js").as_uri(), tmp_path=tmp_path))
    assert out["livePartial"]["lines"] == ['{"a":1}', '{"b":2}'] and out["livePartial"]["pending"] is True
    assert out["autoPartial"]["lines"] == ['{"a":1}', '{"b":2}'] and out["autoPartial"]["pending"] is True
    assert out["autoComplete"]["lines"][-1] == '{"c":3}' and out["autoComplete"]["pending"] is False
    assert out["diskPartial"] == 3
    assert out["nextPoll"]["lines"] == ['{"c":3}']
    assert out["sameGrown"] is False and out["replacedLonger"] is True and out["headerStillWriting"] is False
    # Local server with an empty logs/: NOT static, so `&live=1` starts polling for the match to appear.
    assert out["emptyLogsDir"]["staticMode"] is False
    assert out["pages"]["staticMode"] is True and out["pages"]["logs"] == [{"url": "./demos/a.jsonl"}]
    assert out["withLogs"]["logs"] == [{"url": "/logs/x.jsonl"}] and out["withLogs"]["staticMode"] is False
    app = (VIEWER_JS / "app.js").read_text(encoding="utf-8")
    assert 'includeTail: "auto"' in app and "isReplacedLog(text, headerFingerprint)" in app
    assert "wantLive && !staticMode" in app


_CTX_JS = """
globalThis.window = { devicePixelRatio: 1, addEventListener() {} };
globalThis.requestAnimationFrame = () => 0;
const { GalaxyRenderer3D, MiniPreviewRenderer } = await import(process.argv[2]);
function fakeCanvas() {
  const handlers = {};
  let lost = false;
  const gl = new Proxy({}, { get(t, k) {
    if (k === "isContextLost") return () => lost;
    if (k === "getShaderParameter" || k === "getProgramParameter") return () => true;
    if (typeof k === "string" && /^[A-Z_0-9]+$/.test(k)) return 1;
    return () => ({});
  }});
  return { handlers, setLost: v => { lost = v; }, getContext: () => gl,
    addEventListener: (n, f) => { (handlers[n] ||= []).push(f); },
    clientWidth: 64, clientHeight: 64, width: 64, height: 64, style: {},
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 64, height: 64 }) };
}
console.info = console.warn = () => {};
const c = fakeCanvas();
const r = new GalaxyRenderer3D(c, {});
const out = { meshes: Object.keys(r.meshes).length };
let prevented = false;
c.setLost(true);
c.handlers.webglcontextlost.forEach(f => f({ preventDefault() { prevented = true; } }));
out.prevented = prevented; out.lost = r._contextLost;
r._loop(16);  // must not draw / throw while lost
r.meshes = {};
c.setLost(false);
c.handlers.webglcontextrestored.forEach(f => f({}));
out.rebuilt = Object.keys(r.meshes).length; out.lostAfter = r._contextLost;
const pc = fakeCanvas();
const p = new MiniPreviewRenderer(pc);
out.previewHandlers = ["webglcontextlost", "webglcontextrestored"].every(n => (pc.handlers[n] || []).length > 0);
console.log(JSON.stringify(out));
"""


@needs_node
def test_renderer_handles_webgl_context_loss_and_restore(tmp_path: Path) -> None:
    out = json.loads(_node(_CTX_JS, (VIEWER_JS / "renderer3d.js").as_uri(), tmp_path=tmp_path))
    assert out["prevented"] and out["lost"] and not out["lostAfter"]
    assert out["rebuilt"] == out["meshes"] > 0
    assert out["previewHandlers"]


# ---------------------------------------------------------------------------------------------------------------
# 30 — CLI: view --port 0, .env loader
# ---------------------------------------------------------------------------------------------------------------


def test_view_port_zero_prints_the_real_bound_port() -> None:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.Popen(
        [sys.executable, "-m", "tibench.cli", "view", "--port", "0", "--no-open"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=ROOT, env=env,
    )
    try:
        line = proc.stdout.readline()
        m = re.search(r"http://127\.0\.0\.1:(\d+)/viewer/index\.html", line)
        assert m, line
        port = int(m.group(1))
        assert port != 0
        deadline = time.time() + 10
        while True:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/viewer/index.html", timeout=5) as resp:
                    assert resp.status == 200
                break
            except OSError:
                if time.time() > deadline:
                    raise
                time.sleep(0.1)
    finally:
        proc.terminate()
        proc.wait(timeout=10)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("export FOO=1", ("FOO", "1")),
        ("export\tFOO=1", ("FOO", "1")),
        ("FOO=bar # trailing comment", ("FOO", "bar")),
        ("FOO=abc#def", ("FOO", "abc#def")),
        ('FOO="quoted # not a comment" # comment', ("FOO", "quoted # not a comment")),
        ("FOO='single'", ("FOO", "single")),
        ("  FOO = spaced  ", ("FOO", "spaced")),
        ("# comment", None),
        ("", None),
        ("not a pair", None),
        ("BAD KEY=1", None),
    ],
)
def test_dotenv_line_parser(line: str, expected: tuple[str, str] | None) -> None:
    assert _parse_dotenv_line(line) == expected


def test_dotenv_loader_does_not_override_existing_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tibench.cli import _load_dotenv

    env = tmp_path / ".env"
    env.write_text("export T3_NEW=hello # greeting\nT3_KEEP=from_file\n")
    monkeypatch.setenv("T3_KEEP", "from_env")
    monkeypatch.delenv("T3_NEW", raising=False)
    _load_dotenv(env)
    assert os.environ["T3_NEW"] == "hello" and os.environ["T3_KEEP"] == "from_env"
    monkeypatch.delenv("T3_NEW")


# ---------------------------------------------------------------------------------------------------------------
# 43 — 3D model source pinned
# ---------------------------------------------------------------------------------------------------------------


def test_model_builder_pins_upstream_commit_and_readme_attributes() -> None:
    src = (ROOT / "viewer" / "build_models.py").read_text(encoding="utf-8")
    m = re.search(r'TI4_TTPG_COMMIT = "([0-9a-f]{40})"', src)
    assert m and "/main/" not in src.split("BASE_URL =")[1].splitlines()[0]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "TI4-Online/TI4-TTPG" in readme and m.group(1)[:7] in readme
