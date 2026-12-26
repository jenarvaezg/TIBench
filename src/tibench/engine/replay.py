"""Unified .jsonl match logger and deterministic Event Sourcing replay verifier.

Log format (one JSON object per line, ``record_type`` discriminates):

- ``match_header`` (first line): ``schema_version``, creation parameters (``engine_config``), ``initial_state`` and
  ``initial_state_hash``.
- ``action`` (schema 2.0): an ActionCommand the engine accepted, written *before* the events that step produced:
  ``{"record_type": "action", "seq_before": <event_seq before the step>, "player": ..., "action": {...}}``.
- ``event``: an :class:`EventEnvelope` with ``state_hash`` (state after the event) and, in schema 2.0, ``chain_hash``
  (sha256 chain over full envelopes seeded with ``initial_state_hash``; see ``compute_event_chain_hash``).
- ``round_snapshot``, ``message``, ``llm_trace``: informational; readers must ignore unknown record types.

Schema "1.0" logs (no ``action`` records, no ``chain_hash``) are *legacy*: viewable, but only verifiable best-effort.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import TypeAdapter, ValidationError

from tibench.engine.events import apply_event
from tibench.engine.models import (
    ActionCommand,
    AuthoritativeState,
    EventEnvelope,
    compute_event_chain_hash,
)
from tibench.rules.factions import FACTIONS
from tibench.rules.rulesets import DEFAULT_RULESET

if TYPE_CHECKING:
    from tibench.engine.state_machine import GameEngine

SCHEMA_VERSION = "2.0"
LEGACY_SCHEMA_VERSIONS = frozenset({"1.0"})
TERMINAL_EVENT = "GAME_ENDED"


def engine_config_from_state(state: AuthoritativeState) -> dict[str, Any]:
    """Everything ``GameEngine.create`` needs to rebuild this match's initial state (for ``--resimulate``)."""
    return {
        "match_id": state.match_id,
        "seed": state.seed,
        "num_players": state.num_players,
        "ruleset": state.ruleset,
        "factions": [p.faction.value for p in sorted(state.players.values(), key=lambda pl: pl.seat)],
        "max_rounds": state.max_rounds,
        "vp_to_win": state.vp_to_win,
    }


class MatchLogger:
    """Append-only .jsonl writer for events, accepted actions, snapshots, messages, and LLM traces."""

    def __init__(self, path: str | Path, *, append: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open("a" if append else "w", encoding="utf-8", newline="\n")

    def write_header(
        self,
        initial_state: AuthoritativeState,
        agent_labels: dict[str, str] | None = None,
        harness_config: dict[str, Any] | None = None,
    ) -> None:
        record = {
            "record_type": "match_header",
            "schema_version": SCHEMA_VERSION,
            "created_utc": datetime.now(UTC).isoformat(),
            "match_id": initial_state.match_id,
            "seed": initial_state.seed,
            "num_players": initial_state.num_players,
            "max_rounds": initial_state.max_rounds,
            "vp_to_win": initial_state.vp_to_win,
            "engine_config": engine_config_from_state(initial_state),
            "agent_labels": agent_labels or {},
            # Optional harness metadata (scaffolding mode, per-seat generation settings); written by the harness
            **({"harness_config": harness_config} if harness_config is not None else {}),
            "faction_colors": {
                fid.value: FACTIONS[fid].color_hex for fid in initial_state.players
            },
            "initial_state": initial_state.model_dump(mode="json"),
            "initial_state_hash": initial_state.compute_state_hash(),
        }
        self._write_line(record)

    def write_event(self, event: EventEnvelope) -> None:
        self._write_line(event.model_dump(mode="json"))

    def write_step(
        self,
        engine: GameEngine,
        events: list[EventEnvelope],
        *,
        mirror_messages: bool = False,
    ) -> None:
        """Log the actions ``engine`` accepted since the last call, each right before the events it produced.

        ``events`` are the events of those steps (e.g. ``StepResult.events``, or everything an LLM turn emitted).
        With ``mirror_messages`` every DIPLOMACY_MESSAGE_SENT is also written as a top-level ``message`` record.
        """
        actions = engine.drain_action_journal()
        ai = 0
        for ev in events:
            while ai < len(actions) and actions[ai]["seq_before"] < ev.seq:
                self._write_line(actions[ai])
                ai += 1
            self.write_event(ev)
            if mirror_messages and ev.event_type == "DIPLOMACY_MESSAGE_SENT":
                m = ev.payload["message"]
                self.write_message(
                    seq=ev.seq,
                    round_num=ev.round,
                    channel=m["channel"],
                    sender=m["sender"],
                    recipients=m["recipients"],
                    content=m["content"],
                    window_id=m["window_id"],
                )
        for rec in actions[ai:]:
            self._write_line(rec)

    def write_round_snapshot(self, state: AuthoritativeState) -> None:
        record = {
            "record_type": "round_snapshot",
            "seq": state.event_seq,
            "round": state.round,
            "phase": state.phase.value,
            "state_hash": state.compute_state_hash(),
            "state": state.model_dump(mode="json"),
        }
        self._write_line(record)

    def write_message(
        self,
        seq: int,
        round_num: int,
        channel: str,
        sender: str,
        recipients: list[str],
        content: str,
        window_id: str | None = None,
    ) -> None:
        record = {
            "record_type": "message",
            "seq": seq,
            "round": round_num,
            "channel": channel,
            "sender": sender,
            "recipients": recipients,
            "content": content,
            "window_id": window_id,
        }
        self._write_line(record)

    def write_llm_trace(self, trace: dict[str, Any]) -> None:
        record = {"record_type": "llm_trace", **trace}
        self._write_line(record)

    def _write_line(self, obj: dict[str, Any]) -> None:
        self._fp.write(json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n")
        self._fp.flush()

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.close()

    def __enter__(self) -> MatchLogger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class ReplayVerificationError(RuntimeError):
    """Raised when a log is malformed, incomplete, tampered with, or diverges from the engine."""


class LegacySchemaError(ReplayVerificationError):
    """The log uses a legacy schema (1.0) that this engine cannot fully verify (see ``allow_legacy``)."""


@dataclass
class ReplayReport:
    """Outcome of :func:`verify_log`."""

    state: AuthoritativeState
    events: int
    actions: int
    schema_version: str
    legacy: bool
    complete: bool  # GAME_ENDED reached
    chain_verified: bool
    resimulated: bool = False
    # Legacy logs replayed with allow_legacy: first divergence from the current engine (None = hashes match).
    legacy_mismatch: str | None = None
    warnings: list[str] = field(default_factory=list)


_ACTION_ADAPTER: TypeAdapter[Any] = TypeAdapter(ActionCommand)


def _fail(line_num: int, msg: str) -> ReplayVerificationError:
    return ReplayVerificationError(f"line {line_num}: {msg}")


def _require(rec: dict[str, Any], key: str, line_num: int, what: str) -> Any:
    if key not in rec:
        raise _fail(line_num, f"malformed {what} record: missing field '{key}'")
    return rec[key]


def _validation_summary(exc: ValidationError) -> str:
    errs = exc.errors()
    first = errs[0] if errs else {}
    loc = ".".join(str(x) for x in first.get("loc", ())) or "?"
    more = f" (+{len(errs) - 1} more)" if len(errs) > 1 else ""
    return f"{loc}: {first.get('msg', 'invalid')}{more}"


def verify_log(
    jsonl_path: str | Path,
    verify_hashes: bool = True,
    *,
    allow_partial: bool = False,
    allow_legacy: bool = False,
    resimulate: bool = False,
) -> ReplayReport:
    """Replay a ``.jsonl`` log and verify it.

    Schema 2.0 checks: one leading ``match_header``; contiguous event ``seq`` (no gaps, duplicates or reordering);
    every ``state_hash`` and ``chain_hash``; ``action`` records placed before their events; a terminal
    ``GAME_ENDED`` event with nothing after it (unless ``allow_partial``). With ``resimulate`` the engine is rebuilt
    from the header's ``engine_config`` and the logged actions are fed through ``GameEngine.step``; the produced
    event stream must be identical to the logged one (this also covers dice, which come from the seeded RNG).

    Schema 1.0 (legacy) logs raise :class:`LegacySchemaError` unless ``allow_legacy``, in which case they are
    replayed best-effort (state hashes only) and the first divergence is reported in ``legacy_mismatch``.
    Every problem raises :class:`ReplayVerificationError` with the offending line number.
    """
    path = Path(jsonl_path)
    state: AuthoritativeState | None = None
    header: dict[str, Any] | None = None
    schema = ""
    legacy = False
    legacy_mismatch: str | None = None
    chain: str | None = None
    expected_seq = 0
    event_count = 0
    ended_at: int | None = None
    events_raw: list[dict[str, Any]] = []
    actions: list[tuple[int, dict[str, Any]]] = []

    with path.open("r", encoding="utf-8") as fp:
        for line_num, line in enumerate(fp, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError as exc:
                tail = "" if line.endswith("\n") else " (unterminated last line: truncated log?)"
                raise _fail(line_num, f"invalid JSON{tail}: {exc}") from None
            if not isinstance(rec, dict):
                raise _fail(line_num, f"expected a JSON object, got {type(rec).__name__}")
            rtype = rec.get("record_type")

            if header is None:
                if rtype != "match_header":
                    raise _fail(line_num, f"expected a match_header as the first record, got {rtype!r}")
                header = rec
                schema = str(rec.get("schema_version", "1.0"))
                if schema in LEGACY_SCHEMA_VERSIONS:
                    legacy = True
                    if not allow_legacy:
                        raise LegacySchemaError(
                            f"legacy schema {schema} log, not verifiable with this engine (no hash chain, no "
                            f"action records; it predates engine changes). Viewable in the viewer; use "
                            f"--allow-legacy for a best-effort state-hash replay."
                        )
                    if resimulate:
                        raise LegacySchemaError(f"cannot resimulate a legacy schema {schema} log (no action records)")
                elif schema != SCHEMA_VERSION:
                    raise _fail(line_num, f"unsupported schema_version {schema!r} (this engine writes {SCHEMA_VERSION})")
                raw_state = _require(rec, "initial_state", line_num, "match_header")
                try:
                    state = AuthoritativeState.model_validate(raw_state)
                except ValidationError as exc:
                    if legacy:
                        legacy_mismatch = f"initial_state no longer matches the engine's state model ({_validation_summary(exc)})"
                        break
                    raise _fail(line_num, f"malformed initial_state: {_validation_summary(exc)}") from None
                expected_seq = state.event_seq
                if not legacy and "engine_config" not in rec:
                    raise _fail(line_num, "malformed match_header record: missing field 'engine_config'")
                if verify_hashes:
                    logged = _require(rec, "initial_state_hash", line_num, "match_header")
                    h = state.compute_state_hash()
                    if h != logged:
                        if legacy:
                            legacy_mismatch = f"initial state hash differs from the current engine ({logged} vs {h})"
                            break
                        raise ReplayVerificationError(
                            f"Initial state hash mismatch at line {line_num}: expected {logged}, got {h}"
                        )
                    chain = None if legacy else logged
                continue

            if rtype == "match_header":
                raise _fail(line_num, "second match_header in one log (concatenated logs?)")

            if rtype == "event":
                assert state is not None
                try:
                    event = EventEnvelope.model_validate(rec)
                except ValidationError as exc:
                    raise _fail(line_num, f"malformed event record: {_validation_summary(exc)}") from None
                if ended_at is not None:
                    raise _fail(line_num, f"event seq={event.seq} after the terminal {TERMINAL_EVENT} (line {ended_at})")
                if event.seq != expected_seq + 1:
                    kind = "gap" if event.seq > expected_seq + 1 else "duplicate/out-of-order seq"
                    raise _fail(line_num, f"event seq {kind}: expected seq={expected_seq + 1}, got seq={event.seq}")
                if event.match_id != header["match_id"]:
                    raise _fail(line_num, f"event match_id {event.match_id!r} != header match_id {header['match_id']!r}")
                try:
                    apply_event(state, event)
                except Exception as exc:  # noqa: BLE001 - any failure applying untrusted data is a bad log
                    if legacy:
                        legacy_mismatch = f"seq={event.seq} ({event.event_type}) cannot be applied: {type(exc).__name__}: {exc}"
                        break
                    raise _fail(
                        line_num, f"event seq={event.seq} ({event.event_type}) cannot be applied: {type(exc).__name__}: {exc}"
                    ) from None
                expected_seq = event.seq
                event_count += 1
                if event.event_type == TERMINAL_EVENT:
                    ended_at = line_num
                if verify_hashes:
                    h = state.compute_state_hash()
                    if h != event.state_hash:
                        msg = (
                            f"State hash mismatch at seq={event.seq} ({event.event_type}): "
                            f"expected {event.state_hash}, got {h}"
                        )
                        if legacy:
                            legacy_mismatch = msg
                            break
                        raise ReplayVerificationError(f"line {line_num}: {msg}")
                    if chain is not None:
                        if event.chain_hash is None:
                            raise _fail(line_num, f"event seq={event.seq} has no chain_hash (required by schema {schema})")
                        chain = compute_event_chain_hash(chain, rec)
                        if chain != event.chain_hash:
                            raise _fail(
                                line_num,
                                f"hash chain broken at seq={event.seq} ({event.event_type}): the event envelope "
                                f"(payload, dice, actor, ...) differs from what the engine logged",
                            )
                if resimulate:
                    events_raw.append(rec)
            elif rtype == "action":
                if legacy:
                    continue
                seq_before = _require(rec, "seq_before", line_num, "action")
                _require(rec, "player", line_num, "action")
                if not isinstance(rec.get("action"), dict):
                    raise _fail(line_num, "malformed action record: 'action' must be an object")
                if seq_before != expected_seq:
                    raise _fail(
                        line_num,
                        f"action record out of place: seq_before={seq_before} but the last logged event is "
                        f"seq={expected_seq} (actions must precede the events they produce)",
                    )
                if ended_at is not None:
                    raise _fail(line_num, f"action after the terminal {TERMINAL_EVENT} (line {ended_at})")
                actions.append((line_num, rec))
            elif rtype == "round_snapshot" and verify_hashes and state is not None and not legacy_mismatch:
                logged = _require(rec, "state_hash", line_num, "round_snapshot")
                h = state.compute_state_hash()
                if h != logged:
                    msg = f"Snapshot hash mismatch at round {rec.get('round')}: expected {logged}, got {h}"
                    if legacy:
                        legacy_mismatch = msg
                        break
                    raise ReplayVerificationError(f"line {line_num}: {msg}")
            # message / llm_trace / unknown record types: informational, ignored.

    if header is None or state is None:
        if header is not None and legacy:  # legacy initial_state no longer parses
            raise LegacySchemaError(f"legacy schema {schema} log not verifiable with this engine: {legacy_mismatch}")
        raise ReplayVerificationError(f"No match_header found in {path}")

    complete = ended_at is not None
    if legacy and legacy_mismatch is not None:
        complete = False
    elif not complete and not allow_partial:
        raise ReplayVerificationError(
            f"incomplete log: no terminal {TERMINAL_EVENT} event after {event_count} events "
            f"(last seq={expected_seq}); the match was truncated or is still running. Use --allow-partial to "
            f"verify a partial log."
        )

    report = ReplayReport(
        state=state,
        events=event_count,
        actions=len(actions),
        schema_version=schema,
        legacy=legacy,
        complete=complete,
        chain_verified=chain is not None,
        legacy_mismatch=legacy_mismatch,
    )
    if resimulate:
        _resimulate(header, events_raw, actions, allow_partial=allow_partial)
        report.resimulated = True
    return report


def _resimulate(
    header: dict[str, Any],
    events_raw: list[dict[str, Any]],
    actions: list[tuple[int, dict[str, Any]]],
    *,
    allow_partial: bool = False,
) -> None:
    """Rebuild the engine from the header and re-run every logged action; events must match exactly.

    For a partial log the last step may have been cut mid-way: events past the end of the log are then accepted.
    """
    from tibench.engine.state_machine import GameEngine
    from tibench.rules.types import FactionId

    cfg = header["engine_config"]
    try:
        engine = GameEngine.create(
            match_id=cfg["match_id"],
            seed=int(cfg["seed"]),
            num_players=int(cfg["num_players"]),
            factions=[FactionId(f) for f in cfg["factions"]],
            max_rounds=int(cfg["max_rounds"]),
            vp_to_win=int(cfg["vp_to_win"]),
            ruleset=str(cfg.get("ruleset") or DEFAULT_RULESET),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ReplayVerificationError(f"resimulate: invalid engine_config in match_header ({exc!r})") from None
    expected_hash = header.get("initial_state_hash")
    if not expected_hash or engine.state.compute_state_hash() != expected_hash:
        raise ReplayVerificationError(
            "resimulate: GameEngine.create(**engine_config) does not reproduce the logged initial state "
            "(missing initial_state_hash, different engine version, or a header edited after the fact)"
        )

    produced = 0
    for line_num, rec in actions:
        if engine.state.event_seq != rec["seq_before"]:
            raise _fail(line_num, f"resimulate: engine at seq={engine.state.event_seq}, action expects seq_before={rec['seq_before']}")
        try:
            player = FactionId(rec["player"])
            action = _ACTION_ADAPTER.validate_python(rec["action"])
        except (ValueError, ValidationError) as exc:
            raise _fail(line_num, f"resimulate: malformed action record ({exc})") from None
        result = engine.step(player, action)
        if not result.ok and not result.events:
            detail = result.error.detail if result.error else "?"
            raise _fail(line_num, f"resimulate: logged action rejected by the engine: {detail}")
        for ev in result.events:
            got = json.loads(json.dumps(ev.model_dump(mode="json")))
            if produced >= len(events_raw):
                if allow_partial:
                    return
                raise _fail(line_num, f"resimulate: action produced seq={ev.seq} beyond the end of the log")
            want = events_raw[produced]
            if got != want:
                diff = sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))
                raise _fail(
                    line_num,
                    f"resimulate: event seq={want.get('seq')} differs from the logged one (fields: {', '.join(diff)})",
                )
            produced += 1
    if produced != len(events_raw):
        nxt = events_raw[produced]
        raise ReplayVerificationError(
            f"resimulate: {len(events_raw) - produced} logged event(s) were not produced by any logged action "
            f"(first: seq={nxt.get('seq')} {nxt.get('event_type')})"
        )


def replay_match(
    jsonl_path: str | Path,
    verify_hashes: bool = True,
    *,
    allow_partial: bool = False,
    allow_legacy: bool = False,
) -> tuple[AuthoritativeState, int]:
    """Deterministically reconstruct AuthoritativeState by replaying every event in a .jsonl log.

    Strict by default (see :func:`verify_log`): incomplete or legacy-schema logs raise. Returns
    (final_state, num_events_replayed).
    """
    report = verify_log(jsonl_path, verify_hashes, allow_partial=allow_partial, allow_legacy=allow_legacy)
    return report.state, report.events
