"""Unified .jsonl match logger and deterministic Event Sourcing replay verifier."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tibench.engine.events import apply_event
from tibench.engine.models import AuthoritativeState, EventEnvelope
from tibench.rules.factions import FACTIONS


class MatchLogger:
    """Append-only .jsonl writer for events, snapshots, messages, and LLM traces."""

    def __init__(self, path: str | Path, *, append: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open("a" if append else "w", encoding="utf-8", newline="\n")

    def write_header(
        self,
        initial_state: AuthoritativeState,
        agent_labels: dict[str, str] | None = None,
    ) -> None:
        record = {
            "record_type": "match_header",
            "schema_version": "1.0",
            "created_utc": datetime.now(UTC).isoformat(),
            "match_id": initial_state.match_id,
            "seed": initial_state.seed,
            "num_players": initial_state.num_players,
            "max_rounds": initial_state.max_rounds,
            "vp_to_win": initial_state.vp_to_win,
            "agent_labels": agent_labels or {},
            "faction_colors": {
                fid.value: FACTIONS[fid].color_hex for fid in initial_state.players
            },
            "initial_state": initial_state.model_dump(mode="json"),
            "initial_state_hash": initial_state.compute_state_hash(),
        }
        self._write_line(record)

    def write_event(self, event: EventEnvelope) -> None:
        self._write_line(event.model_dump(mode="json"))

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
    """Raised when a replayed event produces a different state hash than logged."""


def replay_match(jsonl_path: str | Path, verify_hashes: bool = True) -> tuple[AuthoritativeState, int]:
    """Deterministically reconstruct AuthoritativeState by replaying every event in a .jsonl log.

    Returns (final_state, num_events_replayed).
    """
    path = Path(jsonl_path)
    state: AuthoritativeState | None = None
    event_count = 0

    with path.open("r", encoding="utf-8") as fp:
        for line_num, line in enumerate(fp, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rtype = rec.get("record_type")

            if rtype == "match_header":
                state = AuthoritativeState.model_validate(rec["initial_state"])
                if verify_hashes:
                    h = state.compute_state_hash()
                    if h != rec["initial_state_hash"]:
                        raise ReplayVerificationError(
                            f"Initial state hash mismatch at line {line_num}: expected {rec['initial_state_hash']}, got {h}"
                        )
            elif rtype == "event":
                if state is None:
                    raise ReplayVerificationError("Encountered event before match_header.")
                event = EventEnvelope.model_validate(rec)
                apply_event(state, event)
                event_count += 1
                if verify_hashes:
                    h = state.compute_state_hash()
                    if h != event.state_hash:
                        raise ReplayVerificationError(
                            f"State hash mismatch at seq={event.seq} ({event.event_type}): "
                            f"expected {event.state_hash}, got {h}"
                        )
            elif rtype == "round_snapshot" and verify_hashes and state is not None:
                h = state.compute_state_hash()
                if h != rec["state_hash"]:
                    raise ReplayVerificationError(
                        f"Snapshot hash mismatch at round {rec['round']}: expected {rec['state_hash']}, got {h}"
                    )

    if state is None:
        raise ReplayVerificationError(f"No match_header found in {path}")
    return state, event_count
