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

# Display-relevant state the viewer renders (same subset as the differential audit harness).
DISPLAY_KEYS = [
    "phase", "round", "speaker", "players", "systems", "active_laws", "revealed_public_objectives",
    "winner", "agenda_riders", "agenda_votes", "current_agenda_id", "turn_order", "active_player_idx",
    "custodians_claimed",
]

_DIFF_JS = """
import fs from "fs";
const { applyEvent } = await import(process.argv[2]);
const [,, , logPath, expectedPath] = process.argv;
const expected = JSON.parse(fs.readFileSync(expectedPath, "utf8"));
const keys = JSON.parse(process.argv[5]);
const diffs = [];
function cmp(a, b, path) {
  if (diffs.length > 20 || a === b) return;
  if (typeof a !== typeof b || a === null || b === null || typeof a !== "object") {
    diffs.push({ path, js: JSON.stringify(a)?.slice(0, 80), py: JSON.stringify(b)?.slice(0, 80) });
    return;
  }
  if (Array.isArray(a) !== Array.isArray(b)) { diffs.push({ path, kind: "array-mismatch" }); return; }
  for (const k of Object.keys(b)) cmp(a[k], b[k], path + "." + k);
}
let st = null, n = 0;
for (const line of fs.readFileSync(logPath, "utf8").split("\\n")) {
  if (!line.trim()) continue;
  const r = JSON.parse(line);
  if (r.record_type === "match_header") st = structuredClone(r.initial_state);
  else if (r.record_type === "event") {
    applyEvent(st, r);
    n++;
    const exp = expected[String(r.seq)];
    if (exp) for (const k of keys) if (k in exp) cmp(st[k], exp[k], `seq${r.seq}.${k}`);
  }
}
console.log(JSON.stringify({ events: n, diffs }));
"""


def _node(script: str, *args: str, tmp_path: Path) -> str:
    path = tmp_path / "script.mjs"
    path.write_text(script, encoding="utf-8")
    res = subprocess.run(
        [NODE, str(path), *args], capture_output=True, text=True, timeout=180, check=False
    )
    assert res.returncode == 0, res.stderr
    return res.stdout


def _python_snapshots(log: Path, every: int) -> tuple[dict[str, dict], list[dict]]:
    state: AuthoritativeState | None = None
    snaps: dict[str, dict] = {}
    records = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    events = [r for r in records if r.get("record_type") == "event"]
    for i, rec in enumerate(records):
        if rec.get("record_type") == "match_header":
            state = AuthoritativeState.model_validate(rec["initial_state"])
        elif rec.get("record_type") == "event":
            assert state is not None
            apply_event(state, EventEnvelope.model_validate(rec))
            if rec["seq"] % every == 0 or rec is events[-1] or i == len(records) - 1:
                dump = state.model_dump(mode="json")
                snaps[str(rec["seq"])] = {k: dump[k] for k in DISPLAY_KEYS if k in dump}
    return snaps, records


@pytest.mark.parametrize(("players", "seed", "bots"), [(4, 3, "heuristic"), (6, 5, "random")])
def test_js_replay_matches_python_engine(tmp_path: Path, players: int, seed: int, bots: str) -> None:
    engine = GameEngine.create(match_id="jsdiff", seed=seed, num_players=players, max_rounds=4)
    agents = {
        fid: (HeuristicBot(seed=seed + i) if bots == "heuristic" else RandomBot(seed=seed + i))
        for i, fid in enumerate(engine.state.players)
    }
    log = tmp_path / "m.jsonl"
    with MatchLogger(log) as logger:
        run_match(engine, agents, logger=logger)

    snaps, _ = _python_snapshots(log, every=37)
    expected = tmp_path / "expected.json"
    expected.write_text(json.dumps(snaps))
    out = _node(
        _DIFF_JS,
        (VIEWER_JS / "state_engine.js").as_uri(),
        str(log),
        str(expected),
        json.dumps(DISPLAY_KEYS),
        tmp_path=tmp_path,
    )
    result = json.loads(out)
    assert result["events"] > 100
    assert result["diffs"] == []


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
