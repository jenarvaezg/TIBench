"""Stateful TI4-Bench match session controller supporting single-seat and multi-seat external MCP players."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tibench.bots import AgentProtocol, HeuristicBot, RandomBot
from tibench.bots.base import safe_fallback_action
from tibench.engine.models import (
    EventEnvelope,
    PendingDecision,
    ProposeTransactionAction,
    SendMessageAction,
    ValidationErrorDetail,
)
from tibench.engine.replay import _ACTION_ADAPTER, MatchLogger, verify_log
from tibench.engine.state_machine import GameEngine
from tibench.harness.adapters import create_adapter
from tibench.harness.agent import LLMAgent, _safe_step
from tibench.harness.metrics import compliance_from_counts
from tibench.harness.options import build_closed_options, validate_scaffolding
from tibench.harness.prompt_builder import ThreeBlockPromptBuilder, _format_public_event_line
from tibench.harness.runner import harness_header_config
from tibench.harness.tools import AUXILIARY_TOOLS, parse_tool_call
from tibench.rules.rulebook import lookup_rule
from tibench.rules.rulesets import DEFAULT_RULESET, get_ruleset
from tibench.rules.types import FactionId, Phase

# Unlimited-in-practice budget sent to parse_tool_call when open-class aux budget is unbounded.
# Engine rules still strictly enforce MAX_MESSAGES_PER_WINDOW=3 and MAX_PROPOSALS_PER_WINDOW=3.
_UNBOUNDED_AUX_BUDGET = 999


@dataclass(frozen=True)
class McpMatchConfig:
    """Configuration for a single-seat or multi-seat external MCP match.

    For single-seat matches, set ``seat`` and ``agent_label``.
    For multi-seat matches, set ``mcp_seats`` mapping ``faction_id -> agent_label`` (when non-empty,
    takes precedence over ``seat`` / ``agent_label``).
    """

    players: int = 4
    seed: int = 42
    seat: str = "sol"
    mcp_seats: dict[str, str] = field(default_factory=dict)
    default_opponent: str = "heuristic"
    opponent_overrides: dict[str, str] = field(default_factory=dict)
    max_rounds: int = 9
    ruleset: str = DEFAULT_RULESET
    scaffolding: str = "neutral"
    max_aux_calls_per_turn: int | None = None
    max_retries_opponents: int = 3
    agent_label: str = "mcp:external"
    match_id: str | None = None
    out_path: str | None = None
    out_dir: str = "logs"
    max_decisions: int = 6000


@dataclass(frozen=True)
class ToolCallOutcome:
    """Result returned by a session tool handler to the MCP transport layer."""

    text: str
    is_error: bool = False


@dataclass
class _McpSeatState:
    """Per-seat private prompt builder, aux budget, delta events, and telemetry."""

    faction: FactionId
    agent_label: str
    prompt_builder: ThreeBlockPromptBuilder
    aux_window_id: str | None = None
    aux_results: list[dict[str, Any]] = field(default_factory=list)
    budget_remaining: int = _UNBOUNDED_AUX_BUDGET
    attempt: int = 0
    decision_started_at: float = 0.0
    decisions_seen: int = 0
    legal_actions: int = 0
    illegal_attempts: int = 0
    aux_calls: int = 0
    last_decision_key: tuple[str, str] | None = None
    last_full_map_round: int | None = None
    since_last_turn_events: list[str] = field(default_factory=list)


def build_opponent_participant(
    spec: str,
    faction: FactionId,
    engine: GameEngine,
    seed: int,
    *,
    max_retries: int = 3,
    scaffolding: str = "neutral",
) -> LLMAgent | AgentProtocol:
    """Build an opponent seat from a CLI spec (`heuristic`, `random`, `first-option`, `mock:...`, `<provider>:<model>`)."""
    s = spec.strip()
    if s == "heuristic":
        return HeuristicBot(seed=seed, name="HeuristicBot")
    if s == "random":
        return RandomBot(seed=seed, name="RandomBot")
    adapter = create_adapter(s, seed=seed)
    return LLMAgent(
        faction=faction,
        adapter=adapter,
        initial_state=engine.state,
        max_retries=max_retries,
        scaffolding=scaffolding,
    )


def validate_mcp_config(cfg: McpMatchConfig) -> tuple[dict[FactionId, str], dict[str, str]]:
    """Validate config fields before creating an engine; returns (mcp_seat_labels, normalized_opponent_overrides)."""
    if cfg.players not in (4, 6):
        raise ValueError(f"players must be 4 or 6, got {cfg.players}")
    if cfg.max_rounds < 1:
        raise ValueError(f"max_rounds must be >= 1, got {cfg.max_rounds}")
    if cfg.max_aux_calls_per_turn is not None and cfg.max_aux_calls_per_turn < 0:
        raise ValueError(
            f"max_aux_calls_per_turn must be >= 0 or None, got {cfg.max_aux_calls_per_turn}"
        )
    validate_scaffolding(cfg.scaffolding)
    rs = get_ruleset(cfg.ruleset, require_implemented=True)

    valid_factions = sorted(f.value for f in FactionId)
    from tibench.engine.map_gen import default_factions_for_count

    if rs.name == "lite-1":
        seated = {f.value: f for f in default_factions_for_count(cfg.players)}
    else:
        seated = {f.value: f for f in rs.factions}

    raw_mcp_seats: dict[str, str]
    if cfg.mcp_seats:
        raw_mcp_seats = dict(cfg.mcp_seats)
    else:
        raw_mcp_seats = {cfg.seat: cfg.agent_label}

    mcp_seat_labels: dict[FactionId, str] = {}
    for raw_k, raw_label in raw_mcp_seats.items():
        k = raw_k.strip().lower()
        label = raw_label.strip()
        if k not in valid_factions:
            raise ValueError(f"unknown seat faction '{raw_k}' (valid: {valid_factions})")
        if k not in seated:
            raise ValueError(
                f"faction '{k}' is not seated in a {cfg.players}-player match (seated: {sorted(seated)})"
            )
        if not label:
            raise ValueError(f"agent_label for seat '{k}' must not be empty")
        fid = seated[k]
        if fid in mcp_seat_labels:
            raise ValueError(f"MCP seat given twice for faction '{k}'")
        mcp_seat_labels[fid] = label
    if len(mcp_seat_labels) > cfg.players:
        raise ValueError(
            f"Requested {len(mcp_seat_labels)} MCP seats, exceeding {cfg.players} players."
        )

    if not mcp_seat_labels:
        raise ValueError("at least one MCP seat must be configured")

    norm_overrides: dict[str, str] = {}
    for raw_k, raw_v in cfg.opponent_overrides.items():
        k = raw_k.strip().lower()
        v = raw_v.strip()
        if k not in valid_factions:
            raise ValueError(
                f"opponent override: unknown faction '{raw_k}' (valid: {valid_factions})"
            )
        if k not in seated:
            raise ValueError(
                f"opponent override: faction '{k}' is not seated in a {cfg.players}-player match (seated: {sorted(seated)})"
            )
        if seated[k] in mcp_seat_labels:
            raise ValueError(f"opponent override cannot target MCP seat '{k}'")
        if not v:
            raise ValueError(f"opponent override for '{k}' has an empty spec")
        norm_overrides[k] = v

    if len(mcp_seat_labels) < len(seated) and not cfg.default_opponent.strip():
        raise ValueError("default_opponent must not be empty")

    return mcp_seat_labels, norm_overrides


class McpMatchSession:
    """Manages one active TI4-Bench match played by 1..N external MCP seats against optional bots/LLMs."""

    def __init__(
        self,
        default_config: McpMatchConfig | None = None,
        *,
        participant_factory: Callable[..., LLMAgent | AgentProtocol] = build_opponent_participant,
    ) -> None:
        self.default_config = default_config or McpMatchConfig()
        self._participant_factory = participant_factory

        self.config: McpMatchConfig | None = None
        self.engine: GameEngine | None = None
        self.logger: MatchLogger | None = None
        self.log_path: Path | None = None
        self.mcp_seats: dict[FactionId, _McpSeatState] = {}
        self.opponents: dict[FactionId, LLMAgent | AgentProtocol] = {}

        self._total_decisions: int = 0
        self._total_events: int = 0
        self._last_logged_round: int = 1
        self._turn_budget_state: dict[tuple[str, FactionId], int] = {}
        self._cond: asyncio.Condition | None = None
        self._cond_loop: asyncio.AbstractEventLoop | None = None

    @property
    def is_active(self) -> bool:
        return self.engine is not None

    @property
    def is_game_over(self) -> bool:
        return self.engine is not None and self.engine.state.phase == Phase.GAME_OVER

    @property
    def is_multi_seat(self) -> bool:
        return len(self.mcp_seats) > 1

    @property
    def seat(self) -> FactionId | None:
        """Primary/sole MCP seat (for backward-compatible single-seat callers)."""
        if len(self.mcp_seats) == 1:
            return next(iter(self.mcp_seats))
        return None

    @property
    def prompt_builder(self) -> ThreeBlockPromptBuilder | None:
        """Primary/sole MCP seat prompt builder (backward-compatible single-seat accessor)."""
        fid = self.seat
        return self.mcp_seats[fid].prompt_builder if fid is not None else None

    def _get_cond(self) -> asyncio.Condition:
        loop = asyncio.get_running_loop()
        if self._cond is None or self._cond_loop is not loop:
            self._cond = asyncio.Condition()
            self._cond_loop = loop
        return self._cond

    def resolve_seat(self, seat_id: str | None) -> tuple[FactionId | None, str | None]:
        """Resolve an optional seat faction name to an active MCP FactionId."""
        if not self.mcp_seats:
            return None, "No active match. Call `start_match` first."
        if seat_id is None:
            if len(self.mcp_seats) == 1:
                return next(iter(self.mcp_seats)), None
            valid = sorted(f.value for f in self.mcp_seats)
            return (
                None,
                f"Multi-seat match requires a seat path (/mcp/<faction>) or seat parameter. Seats: {valid}",
            )
        key = seat_id.strip().lower()
        for fid in self.mcp_seats:
            if fid.value == key:
                return fid, None
        valid = sorted(f.value for f in self.mcp_seats)
        return (
            None,
            f"Seat '{seat_id}' is not an external MCP seat in this match (MCP seats: {valid}).",
        )

    def close(self) -> None:
        """Close the active logger and any opponent LLM adapters."""
        for participant in self.opponents.values():
            if isinstance(participant, LLMAgent):
                close_fn = getattr(participant.adapter, "close", None)
                if callable(close_fn):
                    close_fn()
        self.opponents = {}
        if self.logger is not None:
            self.logger.close()
            self.logger = None

    def _effective_aux_budget(self) -> int:
        assert self.config is not None
        if self.config.max_aux_calls_per_turn is None:
            return _UNBOUNDED_AUX_BUDGET
        return self.config.max_aux_calls_per_turn

    def _reset_aux_if_new_window(self, st: _McpSeatState) -> None:
        assert self.engine is not None
        wid = self.engine.state.diplomacy_window_id
        if st.aux_window_id != wid:
            st.aux_window_id = wid
            st.aux_results = []
            st.budget_remaining = self._effective_aux_budget()

    def _record_visible_events(self, events: list[EventEnvelope]) -> None:
        for fid, st in self.mcp_seats.items():
            for ev in events:
                if ev.event_type == "DIPLOMACY_MESSAGE_SENT":
                    m = ev.payload.get("message") or {}
                    ch = m.get("channel")
                    sender = m.get("sender")
                    recips = m.get("recipients") or []
                    if ch == "public" or sender == fid.value or fid.value in recips:
                        to_tag = "ALL" if ch == "public" else ",".join(recips)
                        st.since_last_turn_events.append(
                            f"CHAT[{ch} {sender}->{to_tag}]: {json.dumps(str(m.get('content', '')), ensure_ascii=False)}"
                        )
                    continue
                line = _format_public_event_line(ev)
                if line is not None:
                    st.since_last_turn_events.append(line)

    def _observe_all(self, events: list[EventEnvelope]) -> None:
        assert self.engine is not None
        for st in self.mcp_seats.values():
            st.prompt_builder.observe_events(events, self.engine.state)
        for p in self.opponents.values():
            if isinstance(p, LLMAgent):
                p.observe_events(events, self.engine.state)
        self._record_visible_events(events)

    def _log_step(self, events: list[EventEnvelope]) -> None:
        assert self.engine is not None
        if self.logger is None:
            return
        self.logger.write_step(self.engine, events, mirror_messages=True)
        if (
            self.engine.state.round != self._last_logged_round
            or self.engine.state.phase == Phase.GAME_OVER
        ):
            self.logger.write_round_snapshot(self.engine.state)
            self._last_logged_round = self.engine.state.round

    def _build_header_config(self) -> dict[str, Any]:
        assert self.config is not None
        base = harness_header_config(self.opponents)
        seats = dict(base["seats"])  # type: ignore[arg-type]
        for fid, st in self.mcp_seats.items():
            seats[fid.value] = {
                "agent": st.agent_label,
                "provider": "mcp_external",
                "model_id": st.agent_label,
                "open_class": True,
                "scaffolding": self.config.scaffolding,
                "max_aux_calls_per_turn": self.config.max_aux_calls_per_turn,
                "generation": None,
            }
        modes = {
            s["scaffolding"]
            for s in seats.values()
            if isinstance(s, dict) and s.get("scaffolding") is not None
        }
        return {
            "open_class": True,
            "scaffolding": next(iter(modes)) if len(modes) == 1 else ("mixed" if modes else None),
            "seats": seats,
        }

    def _write_mcp_trace(
        self,
        st: _McpSeatState,
        decision: PendingDecision,
        *,
        tool_name: str,
        tool_args: dict[str, Any],
        err: ValidationErrorDetail | None,
        compliance: str | None,
        latency_ms: float,
    ) -> None:
        assert self.engine is not None
        if self.logger is None:
            return
        self.logger.write_llm_trace(
            {
                "decision_id": decision.decision_id,
                "decision_kind": decision.kind,
                "player_id": st.faction.value,
                "round": self.engine.state.round,
                "phase": self.engine.state.phase.value,
                "provider": "mcp_external",
                "model_id": st.agent_label,
                "attempt": st.attempt,
                "input_tokens": 0,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "output_tokens": 0,
                "cost_usd": None,
                "latency_ms": round(latency_ms, 2),
                "tool_name": tool_name,
                "tool_args": tool_args,
                "validation_error": err.model_dump(mode="json") if err else None,
                "api_error": False,
                "error_class": "model_error" if err is not None else None,
                "compliance": compliance,
                "finish_reason": None,
                "fallback_used": False,
            }
        )

    async def start_match(
        self,
        overrides: dict[str, Any] | None = None,
        *,
        seat_id: str | None = None,
    ) -> ToolCallOutcome:
        """Initialize a new match (closing any prior match), write header, and advance to the first MCP turn."""
        cond = self._get_cond()
        async with cond:
            self.close()
            raw = dict(overrides or {})
            base = self.default_config

            opp_overrides = dict(base.opponent_overrides)
            if "seat_overrides" in raw and raw["seat_overrides"] is not None:
                if not isinstance(raw["seat_overrides"], dict):
                    return ToolCallOutcome(
                        "ERROR: seat_overrides must be a JSON object mapping faction_id -> agent spec.",
                        is_error=True,
                    )
                opp_overrides.update({str(k): str(v) for k, v in raw["seat_overrides"].items()})

            mcp_seats_cfg = dict(base.mcp_seats)
            if "mcp_seats" in raw and raw["mcp_seats"] is not None:
                if not isinstance(raw["mcp_seats"], dict):
                    return ToolCallOutcome(
                        "ERROR: mcp_seats must be a JSON object mapping faction_id -> agent label.",
                        is_error=True,
                    )
                mcp_seats_cfg = {str(k): str(v) for k, v in raw["mcp_seats"].items()}
            elif "seat" in raw or "agent_label" in raw:
                mcp_seats_cfg = {}

            try:
                cfg = McpMatchConfig(
                    players=int(raw.get("players", base.players)),
                    seed=int(raw.get("seed", base.seed)),
                    seat=str(raw.get("seat", base.seat)),
                    mcp_seats=mcp_seats_cfg,
                    default_opponent=str(raw.get("opponents", base.default_opponent)),
                    opponent_overrides=opp_overrides,
                    max_rounds=int(raw.get("max_rounds", base.max_rounds)),
                    ruleset=str(raw.get("ruleset", base.ruleset)),
                    scaffolding=str(raw.get("scaffolding", base.scaffolding)),
                    max_aux_calls_per_turn=(
                        None
                        if ("max_aux_calls" in raw and raw["max_aux_calls"] is None)
                        else (
                            int(raw["max_aux_calls"])
                            if "max_aux_calls" in raw
                            else base.max_aux_calls_per_turn
                        )
                    ),
                    max_retries_opponents=base.max_retries_opponents,
                    agent_label=str(raw.get("agent_label", base.agent_label)),
                    match_id=raw.get("match_id", base.match_id),
                    out_path=raw.get("out_path", base.out_path),
                    out_dir=base.out_dir,
                    max_decisions=base.max_decisions,
                )
                mcp_seat_labels, norm_overrides = validate_mcp_config(cfg)
            except (ValueError, TypeError) as exc:
                return ToolCallOutcome(f"INVALID_CONFIG: {exc}", is_error=True)

            ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
            seat_tag = (
                next(iter(mcp_seat_labels)).value
                if len(mcp_seat_labels) == 1
                else f"{len(mcp_seat_labels)}mcp"
            )
            match_id = cfg.match_id or f"mcp_s{cfg.seed}_{cfg.players}p_{seat_tag}_{ts}"
            from tibench.rules.rulesets import select_factions_for_match

            drawn = select_factions_for_match(cfg.ruleset, cfg.players, cfg.seed)
            # Ensure explicitly requested MCP seats and opponent override factions are seated
            req_factions = list(mcp_seat_labels.keys())
            for ov_k in norm_overrides:
                ov_fid = FactionId(ov_k)
                if ov_fid not in req_factions and len(req_factions) < cfg.players:
                    req_factions.append(ov_fid)
            seated_factions: list[FactionId] = list(req_factions)
            for fid in drawn:
                if len(seated_factions) >= cfg.players:
                    break
                if fid not in seated_factions:
                    seated_factions.append(fid)
            if len(seated_factions) < cfg.players:
                for fid in get_ruleset(cfg.ruleset).factions:
                    if len(seated_factions) >= cfg.players:
                        break
                    if fid not in seated_factions:
                        seated_factions.append(fid)
            engine = GameEngine.create(
                match_id=match_id,
                seed=cfg.seed,
                num_players=cfg.players,
                factions=seated_factions if cfg.ruleset != "lite-1" else None,
                max_rounds=cfg.max_rounds,
                ruleset=cfg.ruleset,
            )

            opponents: dict[FactionId, LLMAgent | AgentProtocol] = {}
            try:
                for idx, fid in enumerate(engine.state.players):
                    if fid in mcp_seat_labels:
                        continue
                    spec = norm_overrides.get(fid.value, cfg.default_opponent)
                    opponents[fid] = self._participant_factory(
                        spec,
                        fid,
                        engine,
                        cfg.seed * 37 + idx,
                        max_retries=cfg.max_retries_opponents,
                        scaffolding=cfg.scaffolding,
                    )
            except (ValueError, ImportError) as exc:
                for p in opponents.values():
                    if isinstance(p, LLMAgent):
                        close_fn = getattr(p.adapter, "close", None)
                        if callable(close_fn):
                            close_fn()
                return ToolCallOutcome(f"INVALID_OPPONENT_CONFIG: {exc}", is_error=True)

            out_path = (
                Path(cfg.out_path) if cfg.out_path else Path(cfg.out_dir) / f"{match_id}.jsonl"
            )
            logger = MatchLogger(out_path)

            self.config = cfg
            self.engine = engine
            self.logger = logger
            self.log_path = out_path
            self.opponents = opponents
            self.mcp_seats = {}
            for fid, label in mcp_seat_labels.items():
                pb = ThreeBlockPromptBuilder(
                    fid,
                    engine.state,
                    max_aux_calls_per_turn=(
                        cfg.max_aux_calls_per_turn if cfg.max_aux_calls_per_turn is not None else 4
                    ),
                    scaffolding=cfg.scaffolding,
                )
                self.mcp_seats[fid] = _McpSeatState(
                    faction=fid,
                    agent_label=label,
                    prompt_builder=pb,
                    budget_remaining=self._effective_aux_budget(),
                )

            self._total_decisions = 0
            self._total_events = 0
            self._last_logged_round = engine.state.round
            self._turn_budget_state = {}

            agent_labels = {fid.value: p.name for fid, p in opponents.items()}
            for fid, st in self.mcp_seats.items():
                agent_labels[fid.value] = st.agent_label
            logger.write_header(
                engine.state,
                agent_labels=agent_labels,
                harness_config=self._build_header_config(),
            )

            await self._advance_non_mcp_turns()
            cond.notify_all()

            target_fid: FactionId
            if seat_id is not None:
                resolved, err_msg = self.resolve_seat(seat_id)
                if err_msg is not None or resolved is None:
                    return ToolCallOutcome(err_msg or "Unknown seat.", is_error=True)
                target_fid = resolved
            else:
                target_fid = next(iter(self.mcp_seats))

            target_st = self.mcp_seats[target_fid]
            all_seats_summary = ", ".join(
                f"{f.value}={agent_labels[f.value]}" for f in engine.state.players
            )
            header_lines = [
                f"MATCH STARTED: {match_id} (seed={cfg.seed}, {cfg.players}p, max_rounds={cfg.max_rounds}, scaffolding={cfg.scaffolding}, open_class=True)",
                f"YOUR SEAT: {target_fid.value} ({target_st.agent_label})",
                f"SEATS: {all_seats_summary}",
                f"LOG: {out_path}",
                "",
            ]
            state_text = self._render_turn_payload(
                target_st, include_rules=True, include_full_map=True
            )
            return ToolCallOutcome("\n".join(header_lines) + state_text, is_error=False)

    async def resume_match(self, log_path: str | Path) -> ToolCallOutcome:
        """Deterministically resume an incomplete schema 2.0 MCP match log from its logged actions."""
        cond = self._get_cond()
        async with cond:
            self.close()
            path = Path(log_path)
            if not path.is_file():
                return ToolCallOutcome(f"RESUME_ERROR: log file not found: {path}", is_error=True)

            try:
                rep = verify_log(path, verify_hashes=True, allow_partial=True, resimulate=True)
            except Exception as exc:
                return ToolCallOutcome(f"RESUME_ERROR: cannot verify {path}: {exc}", is_error=True)

            header: dict[str, Any] | None = None
            actions: list[dict[str, Any]] = []
            traces: list[dict[str, Any]] = []
            with path.open("r", encoding="utf-8") as fh:
                for raw_line in fh:
                    if not raw_line.strip():
                        continue
                    rec = json.loads(raw_line)
                    rt = rec.get("record_type")
                    if rt == "match_header" and header is None:
                        header = rec
                    elif rt == "action":
                        actions.append(rec)
                    elif rt == "llm_trace":
                        traces.append(rec)

            if header is None:
                return ToolCallOutcome(f"RESUME_ERROR: missing match_header in {path}", is_error=True)

            eng_cfg = header["engine_config"]
            ruleset = str(eng_cfg.get("ruleset") or DEFAULT_RULESET)
            engine = GameEngine.create(
                match_id=str(eng_cfg["match_id"]),
                seed=int(eng_cfg["seed"]),
                num_players=int(eng_cfg["num_players"]),
                factions=[FactionId(f) for f in eng_cfg["factions"]],
                max_rounds=int(eng_cfg["max_rounds"]),
                vp_to_win=int(eng_cfg["vp_to_win"]),
                ruleset=ruleset,
            )

            hcfg = header.get("harness_config") or {}
            seats_meta = hcfg.get("seats") or {}
            agent_labels = header.get("agent_labels") or {}
            scaffolding = str(hcfg.get("scaffolding") or self.default_config.scaffolding or "neutral")
            if scaffolding not in ("neutral", "assisted"):
                scaffolding = self.default_config.scaffolding

            mcp_seat_labels: dict[FactionId, str] = {}
            max_aux_calls: int | None = self.default_config.max_aux_calls_per_turn
            for fid in engine.state.players:
                smeta = seats_meta.get(fid.value)
                if isinstance(smeta, dict) and smeta.get("provider") == "mcp_external":
                    mcp_seat_labels[fid] = str(smeta.get("agent") or agent_labels.get(fid.value) or "mcp:external")
                    if "max_aux_calls_per_turn" in smeta:
                        max_aux_calls = smeta["max_aux_calls_per_turn"]

            if not mcp_seat_labels:
                try:
                    mcp_seat_labels, _ = validate_mcp_config(self.default_config)
                except ValueError as exc:
                    return ToolCallOutcome(f"RESUME_ERROR: {exc}", is_error=True)

            cfg = McpMatchConfig(
                players=engine.state.num_players,
                seed=engine.state.seed,
                seat=next(iter(mcp_seat_labels)).value,
                mcp_seats={f.value: lbl for f, lbl in mcp_seat_labels.items()},
                default_opponent=self.default_config.default_opponent,
                opponent_overrides=dict(self.default_config.opponent_overrides),
                max_rounds=engine.state.max_rounds,
                ruleset=ruleset,
                scaffolding=scaffolding,
                max_aux_calls_per_turn=max_aux_calls,
                max_retries_opponents=self.default_config.max_retries_opponents,
                agent_label=next(iter(mcp_seat_labels.values())),
                match_id=engine.state.match_id,
                out_path=str(path),
                out_dir=str(path.parent),
                max_decisions=self.default_config.max_decisions,
            )

            opponents: dict[FactionId, LLMAgent | AgentProtocol] = {}
            for idx, fid in enumerate(engine.state.players):
                if fid in mcp_seat_labels:
                    continue
                smeta = seats_meta.get(fid.value)
                inferred = self.default_config.opponent_overrides.get(fid.value)
                if inferred is None and isinstance(smeta, dict):
                    lbl = str(smeta.get("agent") or "")
                    if lbl.startswith("RandomBot"):
                        inferred = "random"
                    elif lbl.startswith("HeuristicBot"):
                        inferred = "heuristic"
                spec = inferred or self.default_config.default_opponent
                opponents[fid] = self._participant_factory(
                    spec,
                    fid,
                    engine,
                    cfg.seed * 37 + idx,
                    max_retries=cfg.max_retries_opponents,
                    scaffolding=cfg.scaffolding,
                )

            self.config = cfg
            self.engine = engine
            self.log_path = path
            self.opponents = opponents
            self.mcp_seats = {}
            for fid, label in mcp_seat_labels.items():
                pb = ThreeBlockPromptBuilder(
                    fid,
                    engine.state,
                    max_aux_calls_per_turn=(
                        cfg.max_aux_calls_per_turn if cfg.max_aux_calls_per_turn is not None else 4
                    ),
                    scaffolding=cfg.scaffolding,
                )
                self.mcp_seats[fid] = _McpSeatState(
                    faction=fid,
                    agent_label=label,
                    prompt_builder=pb,
                    budget_remaining=self._effective_aux_budget(),
                )

            # Re-simulate every logged action so engine state, RNG, and prompt builders match the log exactly
            for rec in actions:
                player = FactionId(rec["player"])
                action = _ACTION_ADAPTER.validate_python(rec["action"])
                res = engine.step(player, action)
                if not res.ok and not res.events:
                    detail = res.error.detail if res.error else "?"
                    return ToolCallOutcome(f"RESUME_ERROR: action replay failed ({detail})", is_error=True)
                for st in self.mcp_seats.values():
                    st.prompt_builder.observe_events(res.events, engine.state)
                for p in self.opponents.values():
                    if isinstance(p, LLMAgent):
                        p.observe_events(res.events, engine.state)

            # Drain the replayed actions so MatchLogger only appends NEW actions from this point onward
            engine.drain_action_journal()

            # Restore per-seat telemetry counts from existing llm_trace records
            seen_decision_ids: dict[FactionId, set[str]] = {f: set() for f in self.mcp_seats}
            for tr in traces:
                pid_raw = tr.get("player_id")
                try:
                    pfid = FactionId(pid_raw)
                except ValueError:
                    continue
                if pfid not in self.mcp_seats:
                    continue
                st = self.mcp_seats[pfid]
                did = tr.get("decision_id")
                if isinstance(did, str):
                    seen_decision_ids[pfid].add(did)
                comp = tr.get("compliance")
                if comp == "legal":
                    st.legal_actions += 1
                elif comp == "illegal":
                    st.illegal_attempts += 1
                if tr.get("tool_name") in AUXILIARY_TOOLS and comp != "illegal":
                    st.aux_calls += 1
            for pfid, dids in seen_decision_ids.items():
                self.mcp_seats[pfid].decisions_seen = len(dids)

            self._total_decisions = len(actions)
            self._total_events = rep.events
            self._last_logged_round = engine.state.round
            self._turn_budget_state = {}
            self.logger = MatchLogger(path, append=True)

            if engine.state.phase != Phase.GAME_OVER:
                await self._advance_non_mcp_turns()
            cond.notify_all()

            dec = engine.get_pending_decision()
            pending_str = f"{dec.player_id.value}:{dec.kind}" if dec else "GAME_OVER"
            return ToolCallOutcome(
                f"MATCH RESUMED: {engine.state.match_id} at round={engine.state.round}, "
                f"events={self._total_events}, actions={self._total_decisions}, pending={pending_str}",
                is_error=False,
            )

    async def _advance_non_mcp_turns(self) -> None:
        """Advance all bot / internal LLMAgent turns until the pending decision belongs to ANY MCP seat or GAME_OVER."""
        assert self.engine is not None
        assert self.config is not None

        while self.engine.state.phase != Phase.GAME_OVER:
            if self._total_decisions >= self.config.max_decisions:
                raise RuntimeError(
                    f"Match {self.engine.state.match_id} exceeded safety cap of {self.config.max_decisions} decisions."
                )
            dec = self.engine.get_pending_decision()
            if dec is None:
                break
            if dec.player_id in self.mcp_seats:
                self._prepare_mcp_decision(self.mcp_seats[dec.player_id], dec)
                return

            actor = self.opponents[dec.player_id]
            if isinstance(actor, LLMAgent):
                bkey = (self.engine.state.diplomacy_window_id, dec.player_id)
                rem_b = self._turn_budget_state.get(bkey, actor.max_aux_calls_per_turn)
                result, new_b = await actor.act(
                    self.engine, dec, logger=self.logger, aux_budget_remaining=rem_b
                )
                self._turn_budget_state[bkey] = new_b
            else:
                result = None
                for _ in range(3):
                    action = actor.choose_action(self.engine.state, dec)
                    result = self.engine.step(dec.player_id, action)
                    if result.ok:
                        break
                if result is None or not result.ok:
                    result = self.engine.step(
                        dec.player_id, safe_fallback_action(self.engine.state, dec)
                    )
                    if not result.ok:
                        raise RuntimeError(f"Bot fallback failed on {dec.kind}: {result.error}")

            self._total_decisions += 1
            self._total_events += len(result.events)
            self._observe_all(result.events)
            self._log_step(result.events)

    async def _wait_until_seat_turn(
        self,
        cond: asyncio.Condition,
        fid: FactionId,
        *,
        timeout: float | None = None,
    ) -> bool:
        """Wait (holding `cond`) until it is `fid`'s turn or GAME_OVER. Returns False on timeout."""
        assert self.engine is not None

        def _ready() -> bool:
            if self.engine is None or self.engine.state.phase == Phase.GAME_OVER:
                return True
            dec = self.engine.get_pending_decision()
            return dec is None or dec.player_id == fid

        if _ready():
            dec = self.engine.get_pending_decision()
            if dec is not None and dec.player_id == fid:
                self._prepare_mcp_decision(self.mcp_seats[fid], dec)
            return True

        try:
            if timeout is None:
                await cond.wait_for(_ready)
            else:
                await asyncio.wait_for(cond.wait_for(_ready), timeout=timeout)
        except TimeoutError:
            return False

        if self.engine is not None and self.engine.state.phase != Phase.GAME_OVER:
            dec = self.engine.get_pending_decision()
            if dec is not None and dec.player_id == fid:
                self._prepare_mcp_decision(self.mcp_seats[fid], dec)
        return True

    def _prepare_mcp_decision(self, st: _McpSeatState, dec: PendingDecision) -> None:
        assert self.engine is not None
        self._reset_aux_if_new_window(st)
        dkey = (self.engine.state.diplomacy_window_id, dec.decision_id)
        if dkey != st.last_decision_key:
            st.last_decision_key = dkey
            st.decisions_seen += 1
            st.attempt = 0
            st.decision_started_at = time.perf_counter()

    def _seat_label(self, fid: FactionId) -> str:
        if fid in self.mcp_seats:
            return self.mcp_seats[fid].agent_label
        return self.opponents[fid].name

    def _render_game_over(self, st: _McpSeatState) -> str:
        assert self.engine is not None
        gs = self.engine.state
        rankings = list(gs.final_rankings)
        seat_rank = rankings.index(st.faction) + 1 if st.faction in rankings else None
        compliance = compliance_from_counts(st.legal_actions, st.illegal_attempts)
        summary = {
            "status": "GAME_OVER",
            "match_id": gs.match_id,
            "seed": gs.seed,
            "rounds_played": gs.round,
            "winner": gs.winner.value if gs.winner else None,
            "your_seat": st.faction.value,
            "your_rank": seat_rank,
            "your_vp": gs.players[st.faction].vp,
            "final_standings": [
                {
                    "rank": idx + 1,
                    "faction": fid.value,
                    "agent": self._seat_label(fid),
                    "vp": gs.players[fid].vp,
                }
                for idx, fid in enumerate(rankings)
            ],
            "mcp_metrics": {
                "decisions": st.decisions_seen,
                "legal_actions": st.legal_actions,
                "illegal_attempts": st.illegal_attempts,
                "aux_calls": st.aux_calls,
                "rule_compliance": round(compliance, 4) if compliance is not None else None,
            },
            "log_path": str(self.log_path) if self.log_path else None,
        }
        parts: list[str] = []
        if st.since_last_turn_events:
            parts.append("=== FINAL EVENTS ===")
            parts.extend(st.since_last_turn_events[-30:])
            st.since_last_turn_events = []
        parts.append("=== GAME OVER ===")
        parts.append(json.dumps(summary, indent=2, ensure_ascii=False))
        return "\n".join(parts)

    def _render_turn_payload(
        self,
        st: _McpSeatState,
        *,
        include_rules: bool = False,
        include_full_map: bool = False,
        consume_events: bool = True,
    ) -> str:
        assert self.engine is not None

        if self.engine.state.phase == Phase.GAME_OVER:
            return self._render_game_over(st)

        dec = self.engine.get_pending_decision()
        if dec is None:
            return self._render_game_over(st)
        if dec.player_id != st.faction:
            return (
                f"WAITING: currently {dec.player_id.value}'s turn ({dec.kind}) in round {self.engine.state.round}. "
                'Call `get_state` with `{"wait": true}` to block until your turn.'
            )

        self._reset_aux_if_new_window(st)
        blocks = st.prompt_builder.build_blocks(
            self.engine.state,
            dec,
            aux_results=st.aux_results if st.aux_results else None,
            aux_budget_remaining=st.budget_remaining,
        )

        cur_round = self.engine.state.round
        need_full_map = include_full_map or st.last_full_map_round != cur_round
        if need_full_map:
            st.last_full_map_round = cur_round

        sections: list[str] = []
        if include_rules:
            sections.append("=== TI4-LITE v1 RULES SUMMARY ===")
            sections.append(blocks.static_system)

        if need_full_map:
            sections.append(blocks.round_static_context)
            sections.append(blocks.round_events_log)
        elif st.since_last_turn_events:
            sections.append("=== EVENTS SINCE YOUR LAST TURN ===")
            sections.extend(st.since_last_turn_events[-35:])

        if consume_events:
            st.since_last_turn_events = []

        sections.append(blocks.dynamic_prompt)
        if not need_full_map:
            sections.append(
                "(Tip: call `get_state` for the full round map, `get_rules` for rules, or `inspect_system` for any system.)"
            )
        return "\n\n".join(sections)

    def get_rules(self, *, seat_id: str | None = None) -> ToolCallOutcome:
        if self.mcp_seats:
            fid, err_msg = self.resolve_seat(seat_id)
            if err_msg is None and fid is not None:
                return ToolCallOutcome(
                    self.mcp_seats[fid].prompt_builder._static_system, is_error=False
                )
            first_st = next(iter(self.mcp_seats.values()))
            return ToolCallOutcome(first_st.prompt_builder._static_system, is_error=False)

        from tibench.harness.prompt_builder import build_static_system_prompt

        cfg = self.default_config
        text = build_static_system_prompt(
            faction=None,
            num_players=cfg.players,
            max_rounds=cfg.max_rounds,
            scaffolding=cfg.scaffolding,
            ruleset=cfg.ruleset,
        )
        return ToolCallOutcome(text, is_error=False)

    async def get_state(
        self,
        *,
        include_rules: bool = False,
        wait: bool = False,
        wait_timeout: float | None = None,
        seat_id: str | None = None,
    ) -> ToolCallOutcome:
        if self.engine is None:
            return ToolCallOutcome(
                "No active match. Call `start_match` first (e.g. start_match({}) for defaults).",
                is_error=True,
            )
        cond = self._get_cond()
        async with cond:
            fid, err_msg = self.resolve_seat(seat_id)
            if err_msg is not None or fid is None:
                return ToolCallOutcome(err_msg or "Unknown seat.", is_error=True)
            if wait:
                ready = await self._wait_until_seat_turn(cond, fid, timeout=wait_timeout)
                if not ready:
                    dec = self.engine.get_pending_decision()
                    who = dec.player_id.value if dec else "unknown"
                    return ToolCallOutcome(
                        f"WAIT_TIMEOUT: still waiting on {who}. Call `get_state` with `wait: true` again.",
                        is_error=False,
                    )
            st = self.mcp_seats[fid]
            text = self._render_turn_payload(
                st,
                include_rules=include_rules,
                include_full_map=True,
                consume_events=wait,
            )
            return ToolCallOutcome(text, is_error=False)

    def get_match_summary(self, *, seat_id: str | None = None) -> ToolCallOutcome:
        if self.engine is None or self.config is None:
            return ToolCallOutcome("No active match. Call `start_match` first.", is_error=True)
        fid, err_msg = self.resolve_seat(seat_id)
        if err_msg is not None or fid is None:
            # Allow global summary if seat_id omitted in multi-seat mode
            fid = next(iter(self.mcp_seats))
        st = self.mcp_seats[fid]
        gs = self.engine.state
        dec = self.engine.get_pending_decision()
        compliance = compliance_from_counts(st.legal_actions, st.illegal_attempts)
        payload = {
            "match_id": gs.match_id,
            "seed": gs.seed,
            "players": gs.num_players,
            "round": gs.round,
            "max_rounds": gs.max_rounds,
            "phase": gs.phase.value,
            "game_over": gs.phase == Phase.GAME_OVER,
            "winner": gs.winner.value if gs.winner else None,
            "your_seat": fid.value,
            "agent_label": st.agent_label,
            "open_class": True,
            "seats": {f.value: self._seat_label(f) for f in gs.players},
            "pending_decision": (
                {"player": dec.player_id.value, "kind": dec.kind} if dec is not None else None
            ),
            "vps": {
                f.value: p.vp
                for f, p in sorted(gs.players.items(), key=lambda kv: (-kv[1].vp, kv[0].value))
            },
            "total_decisions": self._total_decisions,
            "total_events": self._total_events,
            "mcp_metrics": {
                "decisions": st.decisions_seen,
                "legal_actions": st.legal_actions,
                "illegal_attempts": st.illegal_attempts,
                "aux_calls": st.aux_calls,
                "rule_compliance": round(compliance, 4) if compliance is not None else None,
            },
            "log_path": str(self.log_path) if self.log_path else None,
        }
        return ToolCallOutcome(json.dumps(payload, indent=2, ensure_ascii=False), is_error=False)

    def health_snapshot(self) -> dict[str, Any]:
        """Compact read-only status for HTTP /health monitoring."""
        if self.engine is None:
            return {"active_match": False, "game_over": False}
        gs = self.engine.state
        dec = self.engine.get_pending_decision()
        return {
            "active_match": True,
            "match_id": gs.match_id,
            "round": gs.round,
            "phase": gs.phase.value,
            "game_over": gs.phase == Phase.GAME_OVER,
            "winner": gs.winner.value if gs.winner else None,
            "pending_player": dec.player_id.value if dec else None,
            "pending_decision": dec.kind if dec else None,
            "vps": {
                f.value: p.vp
                for f, p in sorted(gs.players.items(), key=lambda kv: (-kv[1].vp, kv[0].value))
            },
            "total_decisions": self._total_decisions,
            "total_events": self._total_events,
        }

    async def call_game_tool(
        self,
        tool_name: str,
        tool_args: dict[str, Any] | None,
        *,
        seat_id: str | None = None,
        wait_timeout: float | None = None,
    ) -> ToolCallOutcome:
        """Execute one of the 16 Variant B game tools for the calling MCP seat."""
        if self.engine is None or self.config is None:
            return ToolCallOutcome(
                "No active match. Call `start_match` first.",
                is_error=True,
            )

        cond = self._get_cond()
        async with cond:
            fid, err_msg = self.resolve_seat(seat_id)
            if err_msg is not None or fid is None:
                return ToolCallOutcome(err_msg or "Unknown seat.", is_error=True)
            st = self.mcp_seats[fid]

            if self.engine.state.phase == Phase.GAME_OVER:
                return ToolCallOutcome(self._render_game_over(st), is_error=False)

            dec = self.engine.get_pending_decision()
            if dec is None:
                return ToolCallOutcome(self._render_game_over(st), is_error=False)

            # Allow read-only inspect_system / lookup_rule even while waiting in open-class multi-seat mode
            if dec.player_id != fid:
                if self.config.max_aux_calls_per_turn is None and tool_name in (
                    "inspect_system",
                    "lookup_rule",
                ):
                    return self._handle_readonly_query(
                        st, dec, tool_name, dict(tool_args or {}), latency_ms=0.0
                    )
                if dec.player_id not in self.mcp_seats:
                    await self._advance_non_mcp_turns()
                    cond.notify_all()
                    if self.engine.state.phase == Phase.GAME_OVER:
                        return ToolCallOutcome(self._render_game_over(st), is_error=False)
                    dec = self.engine.get_pending_decision()
                if dec is None:
                    return ToolCallOutcome(self._render_game_over(st), is_error=False)
                if dec.player_id != fid:
                    return ToolCallOutcome(
                        f"NOT_YOUR_TURN: currently waiting on {dec.player_id.value} ({dec.kind}). "
                        'Call `get_state` with `{"wait": true}` to wait for your turn.',
                        is_error=True,
                    )

            self._prepare_mcp_decision(st, dec)
            st.attempt += 1
            now = time.perf_counter()
            latency_ms = max(0.0, (now - st.decision_started_at) * 1000.0)
            st.decision_started_at = now

            args_dict = dict(tool_args or {})
            closed_opts = build_closed_options(
                self.engine.state, dec, scaffolding=self.config.scaffolding
            )
            pending_tx_id = (
                self.engine.state.pending_transaction.transaction_id
                if self.engine.state.pending_transaction is not None
                else None
            )

            # In open-class mode (unbounded aux calls), allow read-only inspect_system & lookup_rule during ANY decision.
            if self.config.max_aux_calls_per_turn is None and tool_name in (
                "inspect_system",
                "lookup_rule",
            ):
                call_kind, payload, err = parse_tool_call(
                    tool_name,
                    args_dict,
                    "action_turn",
                    closed_options=None,
                    pending_transaction_id=None,
                    aux_budget_remaining=_UNBOUNDED_AUX_BUDGET,
                    state=self.engine.state,
                    decision=dec,
                )
            else:
                call_kind, payload, err = parse_tool_call(
                    tool_name,
                    args_dict,
                    dec.kind,
                    closed_options=closed_opts,
                    pending_transaction_id=pending_tx_id,
                    aux_budget_remaining=st.budget_remaining,
                    state=self.engine.state,
                    decision=dec,
                )

            if err is None and call_kind in ("inspect", "lookup_rule"):
                return self._finish_readonly_query(
                    st, dec, tool_name, args_dict, call_kind, payload, latency_ms
                )

            if err is None and call_kind in ("aux_action", "terminal"):
                assert payload is not None
                step_result = _safe_step(self.engine, fid, payload)
                if not step_result.ok:
                    err = step_result.error
                else:
                    st.legal_actions += 1
                    self._total_events += len(step_result.events)
                    self._observe_all(step_result.events)
                    self._log_step(step_result.events)
                    self._write_mcp_trace(
                        st,
                        dec,
                        tool_name=tool_name,
                        tool_args=args_dict,
                        err=None,
                        compliance="legal",
                        latency_ms=latency_ms,
                    )

                    if isinstance(payload, SendMessageAction):
                        if self.config.max_aux_calls_per_turn is not None:
                            st.budget_remaining -= 1
                        st.aux_calls += 1
                        st.aux_results.append(
                            {"tool": "send_message", "status": "sent", "channel": payload.channel}
                        )
                        st.attempt = 0
                        return ToolCallOutcome(
                            json.dumps(
                                {
                                    "tool": "send_message",
                                    "status": "sent",
                                    "channel": payload.channel,
                                    "pending_decision": dec.kind,
                                    "note": "Message sent. Still your turn; call a terminal action to complete this decision.",
                                },
                                indent=2,
                                ensure_ascii=False,
                            ),
                            is_error=False,
                        )

                    self._total_decisions += 1

                    if isinstance(payload, ProposeTransactionAction):
                        if self.config.max_aux_calls_per_turn is not None:
                            st.budget_remaining -= 1
                        st.aux_calls += 1
                        st.aux_results.append(
                            {
                                "tool": "propose_transaction",
                                "status": "proposed",
                                "to": payload.target_player.value,
                            }
                        )

                    # Advance bots/LLMAgents, wake other MCP seats, and wait until it is OUR turn again (or GAME_OVER)
                    await self._advance_non_mcp_turns()
                    cond.notify_all()
                    ready = await self._wait_until_seat_turn(cond, fid, timeout=wait_timeout)
                    if not ready:
                        next_dec = self.engine.get_pending_decision()
                        who = next_dec.player_id.value if next_dec else "unknown"
                        return ToolCallOutcome(
                            f"ACTION_APPLIED_WAITING: your action succeeded, now waiting on {who}. "
                            'Call `get_state` with `{"wait": true}` to continue.',
                            is_error=False,
                        )
                    return ToolCallOutcome(self._render_turn_payload(st), is_error=False)

            # Illegal / rejected call path
            assert err is not None
            st.illegal_attempts += 1
            self._write_mcp_trace(
                st,
                dec,
                tool_name=tool_name,
                tool_args=args_dict,
                err=err,
                compliance="illegal",
                latency_ms=latency_ms,
            )
            msg_lines = [f"REJECTED ({err.error}): {err.detail}"]
            if err.hint:
                msg_lines.append(f"Hint: {err.hint}")
            msg_lines.append(
                f"Current pending decision is still `{dec.kind}`. Fix the call or call `get_state` to inspect legal options."
            )
            return ToolCallOutcome("\n".join(msg_lines), is_error=True)

    def _handle_readonly_query(
        self,
        st: _McpSeatState,
        dec: PendingDecision,
        tool_name: str,
        args_dict: dict[str, Any],
        *,
        latency_ms: float,
    ) -> ToolCallOutcome:
        assert self.engine is not None
        call_kind, payload, err = parse_tool_call(
            tool_name,
            args_dict,
            "action_turn",
            closed_options=None,
            pending_transaction_id=None,
            aux_budget_remaining=_UNBOUNDED_AUX_BUDGET,
            state=self.engine.state,
            decision=dec,
        )
        if err is not None or call_kind not in ("inspect", "lookup_rule"):
            detail = err.detail if err else f"Invalid query for '{tool_name}'."
            return ToolCallOutcome(f"REJECTED: {detail}", is_error=True)
        return self._finish_readonly_query(
            st, dec, tool_name, args_dict, call_kind, payload, latency_ms
        )

    def _finish_readonly_query(
        self,
        st: _McpSeatState,
        dec: PendingDecision,
        tool_name: str,
        args_dict: dict[str, Any],
        call_kind: str,
        payload: Any,
        latency_ms: float,
    ) -> ToolCallOutcome:
        assert self.engine is not None
        assert self.config is not None
        assert isinstance(payload, dict)

        if call_kind == "inspect":
            info = self.engine.inspect_system(st.faction, payload["system_id"])
            if "error" in info:
                err = ValidationErrorDetail(error=info["error"], detail=info["detail"])
                st.illegal_attempts += 1
                self._write_mcp_trace(
                    st,
                    dec,
                    tool_name=tool_name,
                    tool_args=args_dict,
                    err=err,
                    compliance="illegal",
                    latency_ms=latency_ms,
                )
                return ToolCallOutcome(f"REJECTED ({err.error}): {err.detail}", is_error=True)
        else:
            info = lookup_rule(payload["query"])

        if self.config.max_aux_calls_per_turn is not None:
            st.budget_remaining -= 1
        st.aux_calls += 1
        st.aux_results.append({"tool": tool_name, "result": info})
        self._write_mcp_trace(
            st,
            dec,
            tool_name=tool_name,
            tool_args=args_dict,
            err=None,
            compliance=None,
            latency_ms=latency_ms,
        )
        st.attempt = 0
        return ToolCallOutcome(
            json.dumps(
                {
                    "tool": tool_name,
                    "result": info,
                    "pending_decision": dec.kind
                    if dec.player_id == st.faction
                    else f"waiting_on:{dec.player_id.value}",
                },
                indent=2,
                ensure_ascii=False,
            ),
            is_error=False,
        )


def is_auxiliary_game_tool(tool_name: str) -> bool:
    return tool_name in AUXILIARY_TOOLS
