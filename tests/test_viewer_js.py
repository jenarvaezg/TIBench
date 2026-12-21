"""The viewer's JS state engine must replay logs like the Python engine and treat log data as untrusted.

Runs small Node.js scripts against viewer/js/*.js (skipped when `node` is not installed).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tibench.bots import HeuristicBot, RandomBot, run_match
from tibench.engine import GameEngine, MatchLogger
from tibench.engine.events import apply_event
from tibench.engine.models import AuthoritativeState, EventEnvelope

VIEWER_JS = Path(__file__).resolve().parents[1] / "viewer" / "js"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="node is required for viewer JS tests")

# AuthoritativeState fields the viewer intentionally does not model (hidden decks, engine-internal queues and
# per-window bookkeeping that is never rendered). EVERY other field -- including any field the engine adds in
# the future -- is compared after every single event, so an engine change that is not ported to
# viewer/js/state_engine.js fails this test.
VIEWER_UNMODELLED_KEYS = frozenset({
    "stage_i_deck", "stage_ii_deck", "secret_objective_deck", "action_card_deck", "action_card_discard",
    "agenda_deck", "strategy_pick_queue", "secondary_queue", "status_score_queue", "status_redistribute_queue",
    "agenda_remaining_in_phase", "agenda_when_revealed_checked", "agenda_bribery_checked", "agenda_riders_checked",
    "transactions_this_turn", "negotiation_queue", "negotiation_context", "diplomacy_window_id",
    "message_counts_window", "proposal_counts_window", "strategy_disgraced_card",
})

# Streams the JS state after every event (applyEvent only: no round_snapshot resync that could mask drift).
_EMIT_JS = """
import fs from "fs";
const { applyEvent } = await import(process.argv[2]);
let st = null;
const out = [];
for (const line of fs.readFileSync(process.argv[3], "utf8").split("\\n")) {
  if (!line.trim()) continue;
  const r = JSON.parse(line);
  if (r.record_type === "match_header") st = structuredClone(r.initial_state);
  else if (r.record_type === "event") out.push(JSON.stringify(st ? (applyEvent(st, r), st) : null));
  // `action`, `message`, `llm_trace`, `round_snapshot`: ignored here
}
fs.writeSync(1, out.join("\\n") + "\\n");
"""

_MISSING = object()


def _empty(v: object) -> bool:
    return v is None or v == 0 or v is False or v == [] or v == {}


def _diff(js: object, py: object, path: str, out: list[str]) -> None:
    """Structural diff; a key absent in JS equals an empty/zero/null Python default."""
    if len(out) >= 10 or js == py:
        return
    if js is _MISSING and _empty(py) or py is _MISSING and _empty(js):
        return
    if isinstance(js, dict) and isinstance(py, dict):
        for k in sorted(set(js) | set(py)):
            _diff(js.get(k, _MISSING), py.get(k, _MISSING), f"{path}.{k}", out)
        return
    if isinstance(js, list) and isinstance(py, list) and len(js) == len(py):
        for i, (a, b) in enumerate(zip(js, py, strict=True)):
            _diff(a, b, f"{path}[{i}]", out)
        return
    show = lambda v: "<missing>" if v is _MISSING else json.dumps(v)[:120]  # noqa: E731
    out.append(f"{path}: js={show(js)} py={show(py)}")


def _node(script: str, *args: str, tmp_path: Path) -> str:
    path = tmp_path / "script.mjs"
    path.write_text(script, encoding="utf-8")
    res = subprocess.run(
        [NODE, str(path), *args], capture_output=True, text=True, timeout=180, check=False
    )
    assert res.returncode == 0, res.stderr
    return res.stdout


def _bot_match(tmp_path: Path, players: int, seed: int, bots: str) -> Path:
    engine = GameEngine.create(match_id=f"jsdiff_{players}p_{seed}", seed=seed, num_players=players)
    agents = {}
    for i, fid in enumerate(engine.state.players):
        heuristic = bots == "heuristic" or (bots == "mixed" and i % 2 == 0)
        agents[fid] = HeuristicBot(seed=seed + i) if heuristic else RandomBot(seed=seed + i)
    log = tmp_path / f"m_{players}p_{seed}_{bots}.jsonl"
    with MatchLogger(log) as logger:
        run_match(engine, agents, logger=logger)
    return log


def assert_js_matches_python_per_event(log: Path, tmp_path: Path) -> int:
    """Replay `log` with the Python engine and viewer/js/state_engine.js; compare the full state after EVERY event."""
    out = _node(_EMIT_JS, (VIEWER_JS / "state_engine.js").as_uri(), str(log), tmp_path=tmp_path)
    js_states = out.splitlines()
    state: AuthoritativeState | None = None
    n = 0
    first_by_key: dict[str, str] = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec.get("record_type") == "match_header":
            state = AuthoritativeState.model_validate(rec["initial_state"])
        elif rec.get("record_type") == "event":
            assert state is not None
            apply_event(state, EventEnvelope.model_validate(rec))
            js = json.loads(js_states[n])
            n += 1
            py = state.model_dump(mode="json")
            diffs: list[str] = []
            for key, val in py.items():
                if key not in VIEWER_UNMODELLED_KEYS:
                    _diff(js.get(key, _MISSING), val, key, diffs)
            for d in diffs:
                first_by_key.setdefault(d.split(":")[0], f"seq={rec['seq']} {rec['event_type']}: {d}")
    assert n == len(js_states)
    assert not first_by_key, "JS state engine drifted from Python:\n" + "\n".join(list(first_by_key.values())[:25])
    return n


# Full-length bot games (no max_rounds cut), 4p and 6p, several seeds. Seed 14 (4p heuristic) destroys a damaged
# dreadnought while an undamaged one survives (UNITS_DESTROYED.damaged_destroyed) with the engine as of this test.
@pytest.mark.parametrize(
    ("players", "seed", "bots"),
    [(4, 3, "heuristic"), (6, 5, "random"), (6, 2, "mixed"), (4, 14, "heuristic"), (6, 13, "heuristic")],
)
def test_js_state_engine_matches_python_after_every_event(tmp_path: Path, players: int, seed: int, bots: str) -> None:
    log = _bot_match(tmp_path, players, seed, bots)
    events = assert_js_matches_python_per_event(log, tmp_path)
    assert events > 500


_STORE_JS = """
const { MatchStore, applyEvent } = await import(process.argv[2]);
const header = JSON.parse(process.argv[3]);
const out = {};
const warn = console.warn; const warnings = []; console.warn = (...a) => warnings.push(a.join(" "));

// 1. AGENDA_RIDER_ADDED shows up in agenda_riders (engine emits it for Imperial Rider).
const st = structuredClone(header.initial_state);
const factions = Object.keys(st.players);
applyEvent(st, { seq: 1, round: 1, event_type: "AGENDA_REVEALED", actor: null,
                 payload: { agenda_id: "mutiny", vote_queue: factions } });
applyEvent(st, { seq: 2, round: 1, event_type: "AGENDA_RIDER_ADDED", actor: factions[0],
                 payload: { faction: factions[0], outcome: "for" } });
out.riders = st.agenda_riders;

// 2. Colors: only #hex survive; prototype keys are not inherited.
const store = new MatchStore();
const evil = { ...header, faction_colors: { ...header.faction_colors,
  [factions[0]]: "red;background:url(javascript:alert(1))", [factions[1]]: "#abcdef" } };
const msg = (seq, content) => JSON.stringify({ record_type: "event", seq, round: 1, phase: "action",
  event_type: "DIPLOMACY_MESSAGE_SENT", actor: factions[0],
  payload: { message: { seq, round: 1, phase: "action", window_id: "w", channel: "public",
                        sender: factions[0], recipients: [], content } } });
const mirror = (seq, content) => JSON.stringify({ record_type: "message", seq, round: 1, channel: "public",
  sender: factions[0], recipients: [], content });
store.ingestLines([
  JSON.stringify(evil),
  msg(1, "gg"), mirror(1, "gg"),
  "{not json",
  msg(2, "gg"), mirror(2, "gg"),
], true);
out.color0 = store.factionColors[factions[0]] ?? null;
out.color1 = store.factionColors[factions[1]];
out.proto = store.factionColors["__proto__"] ?? null;
out.ctor = store.factionColors["constructor"] ?? null;
// 3. Same text sent twice = two messages; event + mirrored record = one.
out.messages = store.messages.map(m => [m.seq, m.content]);
// 4. A corrupt complete line is skipped (not a stall) and later lines still load.
out.events = store.length;
out.skipped = store.skippedLines;
store.ingestLines([msg(3, "later")]);
out.eventsAfter = store.length;
out.warned = warnings.some(w => w.includes("corrupt"));
console.warn = warn;
console.log(JSON.stringify(out));
"""


def test_match_store_riders_colors_messages_and_corrupt_lines(tmp_path: Path) -> None:
    engine = GameEngine.create(match_id="store", seed=1, num_players=4, max_rounds=1)
    log = tmp_path / "h.jsonl"
    with MatchLogger(log) as logger:
        logger.write_header(engine.state)
    header_line = log.read_text().splitlines()[0]
    header = json.loads(header_line)
    assert header["record_type"] == "match_header"
    factions = list(header["initial_state"]["players"])

    out = json.loads(
        _node(_STORE_JS, (VIEWER_JS / "state_engine.js").as_uri(), header_line, tmp_path=tmp_path)
    )
    assert out["riders"] == {factions[0]: "for"}
    # invalid color falls back to the default palette (or nothing), valid one is kept
    assert out["color0"] is None or (out["color0"].startswith("#") and "javascript" not in out["color0"])
    assert out["color1"] == "#abcdef"
    assert out["proto"] is None and out["ctor"] is None
    assert out["messages"] == [[1, "gg"], [2, "gg"]]
    assert out["skipped"] == 1
    assert out["eventsAfter"] == out["events"] + 1
    assert out["warned"]


_URL_JS = """
const { safeLogUrl, esc } = await import(process.argv[2]);
const base = "http://127.0.0.1:8765/viewer/index.html";
const cases = JSON.parse(process.argv[3]);
console.log(JSON.stringify({
  urls: Object.fromEntries(cases.map(c => [c, safeLogUrl(c, base)])),
  esc: esc(`<img src=x onerror="alert('1')">&`),
}));
"""


def test_safe_log_url_only_allows_same_origin_jsonl(tmp_path: Path) -> None:
    allowed = ["/logs/m.jsonl", "./demos/demo.jsonl", "../logs/tournament/a%20b.jsonl", "/logs/x.JSONL"]
    rejected = [
        "https://evil.example/m.jsonl",
        "//evil.example/m.jsonl",
        "javascript:alert(1)//.jsonl",
        "data:text/plain,{}.jsonl",
        "/\\evil.example/m.jsonl",
        "\\\\evil.example\\m.jsonl",
        "/logs/m.json",
        "/logs/m.jsonl\n",
        "http://127.0.0.1:9999/logs/m.jsonl",
        "",
    ]
    out = json.loads(
        _node(
            _URL_JS,
            (VIEWER_JS / "sanitize.js").as_uri(),
            json.dumps(allowed + rejected),
            tmp_path=tmp_path,
        )
    )
    for url in allowed:
        assert out["urls"][url] == url, url
    for url in rejected:
        # "/logs/m.jsonl\n" is trimmed to a valid path; everything else must be refused
        if url == "/logs/m.jsonl\n":
            assert out["urls"][url] == "/logs/m.jsonl"
        else:
            assert out["urls"][url] is None, url
    assert out["esc"] == "&lt;img src=x onerror=&quot;alert(&#39;1&#39;)&quot;&gt;&amp;"


def test_app_js_has_no_unescaped_llm_fields() -> None:
    """Regression guard for the XSS fixed in the LLM trace cards (tool_name / decision_kind)."""
    src = (VIEWER_JS / "app.js").read_text(encoding="utf-8")
    for field in ("tr.tool_name", "tr.decision_kind", "m.content", "s.model", "agentLabel", "tr.validation_error"):
        raw = re.search(r"\$\{\s*" + re.escape(field) + r"\s*(\}|\|\|)", src)
        assert raw is None, f"unescaped interpolation of {field}: {raw.group(0) if raw else ''}"
    assert "function esc(" not in src  # single implementation lives in sanitize.js
