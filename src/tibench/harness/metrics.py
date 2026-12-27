"""Telemetry, diplomacy, and evaluation metrics for Variant B AgentHarness matches."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from tibench.rules.types import FactionId

# A seat whose decisions were resolved by the safe fallback more often than this is flagged as not valid:
# its result reflects the fallback policy, not the model.
FALLBACK_RATE_WARN_THRESHOLD = 0.20


READ_ONLY_AUX_TOOLS: frozenset[str] = frozenset({"inspect_system", "lookup_rule", "update_notes"})


def compliance_from_counts(legal_actions: int, illegal_attempts: int) -> float | None:
    """THE rule_compliance definition (docs/SPEC.md §2, invariante 2), shared by harness and eval.

    rule_compliance = legal / (legal + illegal), where
    * legal   = model responses whose game action (terminal tool or state-changing aux tool `send_message` /
      `propose_transaction`, incl. `choose_option`) was accepted by the engine;
    * illegal = model responses rejected by validation: engine ValidationError, or the harness pre-validation
      that mirrors it (no tool call, unknown/wrong tool, malformed JSON/schema, invalid option id, exhausted
      budget, invalid target), incl. adapter-reported unparsable tool calls (`model_error`).
    NOT samples: successful read-only queries (`inspect_system`, `lookup_rule`), truncated outputs, refusals,
    infrastructure errors and safe-fallback moves. None when there is no sample.
    """
    total = legal_actions + illegal_attempts
    if total <= 0:
        return None
    return legal_actions / total


def trace_compliance(rec: dict[str, Any]) -> str | None:
    """Classify one `llm_trace` record as "legal" / "illegal" / None (not a rule_compliance sample).

    Uses the explicit `compliance` field written by the harness; older logs without it are classified with the
    same definition from `fallback_used` / `api_error` / `error_class` / `validation_error` / `tool_name`.
    """
    if "compliance" in rec:
        val = rec.get("compliance")
        return val if val in ("legal", "illegal") else None
    if rec.get("fallback_used") or rec.get("api_error") or rec.get("auto_resolved"):
        return None
    verr = rec.get("validation_error")
    code = verr.get("error") if isinstance(verr, dict) else None
    if code == "API_ERROR" or rec.get("error_class") in ("infra", "truncation", "refusal"):
        return None
    if code in ("OUTPUT_TRUNCATED", "MODEL_REFUSAL"):
        return None
    if verr:
        return "illegal"
    if rec.get("tool_name") in READ_ONLY_AUX_TOOLS:
        return None
    return "legal"


def _round_or_none(x: float | None, nd: int) -> float | None:
    return round(x, nd) if x is not None else None


@dataclass
class PlayerHarnessMetrics:
    faction: FactionId
    provider: str
    model_id: str
    vp: int = 0
    rank: int = 0
    won: bool = False
    total_decisions: int = 0
    total_llm_calls: int = 0  # Model responses (API errors are NOT counted here); telemetry, not compliance
    legal_actions: int = 0  # Model game actions accepted by the engine (rule_compliance numerator)
    refusals: int = 0  # Provider-reported refusals (not illegal, not infra)
    api_errors: int = 0  # Adapter/API exceptions (network, 4xx/5xx, SDK errors); not a rule violation
    aux_calls_used: int = 0
    inspect_calls: int = 0
    notes_updates: int = 0
    messages_sent: int = 0
    transactions_proposed: int = 0
    transactions_accepted: int = 0
    counter_offers_made: int = 0
    illegal_attempts: int = 0  # Model responses rejected by (engine or harness pre-)validation (model_error)
    fallbacks_used: int = 0
    auto_resolved_decisions: int = 0  # Strictly forced 1-choice decisions resolved deterministically without an LLM call
    truncated_outputs: int = 0  # truncation class: output hit max tokens (not counted as illegal)
    error_histogram: dict[str, int] = field(default_factory=dict)
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0  # Sum over calls with KNOWN pricing only (see unpriced_calls)
    unpriced_calls: int = 0  # Calls whose model has no known price -> total cost is unknown
    total_latency_ms: float = 0.0
    scaffolding: str | None = None  # "neutral" | "assisted" for LLM seats, None for local bots
    context_profile: str | None = None  # "compact" | "extended" for LLM seats, None for local bots

    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    @property
    def rule_compliance(self) -> float | None:
        """legal / (legal + illegal) game-action attempts; see `compliance_from_counts`. None for local bots."""
        if self.provider == "local_bot":
            return None
        return compliance_from_counts(self.legal_actions, self.illegal_attempts)

    @property
    def api_error_rate(self) -> float | None:
        attempts = self.total_llm_calls + self.api_errors
        if attempts == 0:
            return None
        return self.api_errors / attempts

    @property
    def cost_known(self) -> bool:
        return self.unpriced_calls == 0

    @property
    def reported_cost_usd(self) -> float | None:
        return self.cost_usd if self.cost_known else None

    @property
    def valid(self) -> bool:
        """False when fallbacks resolved more than FALLBACK_RATE_WARN_THRESHOLD of this seat's decisions."""
        return self.fallback_rate <= FALLBACK_RATE_WARN_THRESHOLD

    @property
    def warnings(self) -> list[str]:
        out: list[str] = []
        if not self.valid:
            out.append(
                f"{self.faction.value} ({self.provider}:{self.model_id}): fallback_rate {self.fallback_rate:.0%} "
                f"> {FALLBACK_RATE_WARN_THRESHOLD:.0%} - result reflects the fallback policy, not the model"
            )
        if self.api_errors and self.total_llm_calls == 0:
            out.append(f"{self.faction.value}: adapter never returned a response ({self.api_errors} API errors)")
        if self.unpriced_calls:
            out.append(f"{self.faction.value}: no pricing for model {self.model_id!r}; cost unknown")
        return out

    @property
    def fallback_rate(self) -> float:
        denom = self.total_decisions - self.auto_resolved_decisions
        if denom <= 0:
            return 0.0
        return self.fallbacks_used / denom

    @property
    def cache_hit_rate(self) -> float:
        tot = self.total_input_tokens
        if tot == 0:
            return 0.0
        return self.cache_read_tokens / tot

    @property
    def vp_per_usd(self) -> float | None:
        if not self.cost_known or self.cost_usd <= 0:
            return None
        return self.vp / self.cost_usd

    @property
    def avg_latency_ms(self) -> float:
        if self.total_llm_calls == 0:
            return 0.0
        return self.total_latency_ms / self.total_llm_calls

    def to_dict(self) -> dict[str, Any]:
        return {
            "faction": self.faction.value,
            "provider": self.provider,
            "model_id": self.model_id,
            "scaffolding": self.scaffolding,
            "context_profile": self.context_profile,
            "vp": self.vp,
            "rank": self.rank,
            "won": self.won,
            "total_decisions": self.total_decisions,
            "total_llm_calls": self.total_llm_calls,
            "api_errors": self.api_errors,
            "api_error_rate": _round_or_none(self.api_error_rate, 4),
            "aux_calls_used": self.aux_calls_used,
            "inspect_calls": self.inspect_calls,
            "notes_updates": self.notes_updates,
            "messages_sent": self.messages_sent,
            "transactions_proposed": self.transactions_proposed,
            "transactions_accepted": self.transactions_accepted,
            "counter_offers_made": self.counter_offers_made,
            "legal_actions": self.legal_actions,
            "illegal_attempts": self.illegal_attempts,
            "fallbacks_used": self.fallbacks_used,
            "auto_resolved_decisions": self.auto_resolved_decisions,
            "truncated_outputs": self.truncated_outputs,
            "refusals": self.refusals,
            "rule_compliance": _round_or_none(self.rule_compliance, 4),
            "fallback_rate": round(self.fallback_rate, 4),
            "valid": self.valid,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "input_tokens": self.input_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": _round_or_none(self.reported_cost_usd, 6),
            "unpriced_calls": self.unpriced_calls,
            "vp_per_usd": round(self.vp_per_usd, 2) if self.vp_per_usd is not None else None,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "error_histogram": dict(self.error_histogram),
        }


@dataclass
class HarnessMatchReport:
    match_id: str
    seed: int
    num_players: int
    rounds_played: int
    total_decisions: int
    total_events: int
    winner: FactionId
    final_rankings: list[FactionId]
    per_player: dict[FactionId, PlayerHarnessMetrics]

    @property
    def scaffolding(self) -> str | None:
        modes = sorted({m.scaffolding for m in self.per_player.values() if m.scaffolding})
        return modes[0] if len(modes) == 1 else ("mixed" if modes else None)

    @property
    def context_profile(self) -> str | None:
        profiles = sorted({m.context_profile for m in self.per_player.values() if m.context_profile})
        return profiles[0] if len(profiles) == 1 else ("mixed" if profiles else None)

    @property
    def total_llm_calls(self) -> int:
        return sum(m.total_llm_calls for m in self.per_player.values())

    @property
    def total_cost_usd(self) -> float:
        """Sum of KNOWN costs (a lower bound when `cost_known` is False)."""
        return round(sum(m.cost_usd for m in self.per_player.values()), 6)

    @property
    def cost_known(self) -> bool:
        return all(m.cost_known for m in self.per_player.values())

    @property
    def total_latency_ms(self) -> float:
        return round(sum(m.total_latency_ms for m in self.per_player.values()), 2)

    @property
    def total_auto_resolved_decisions(self) -> int:
        return sum(m.auto_resolved_decisions for m in self.per_player.values())

    @property
    def total_api_errors(self) -> int:
        return sum(m.api_errors for m in self.per_player.values())

    @property
    def valid(self) -> bool:
        return all(m.valid for m in self.per_player.values())

    @property
    def warnings(self) -> list[str]:
        return [w for m in self.per_player.values() for w in m.warnings]

    @property
    def mean_cache_hit_rate(self) -> float:
        llm_players = [m for m in self.per_player.values() if m.total_llm_calls > 0]
        if not llm_players:
            return 0.0
        return sum(m.cache_hit_rate for m in llm_players) / len(llm_players)

    @property
    def mean_rule_compliance(self) -> float | None:
        vals = [m.rule_compliance for m in self.per_player.values() if m.rule_compliance is not None]
        if not vals:
            return None
        return sum(vals) / len(vals)

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "seed": self.seed,
            "num_players": self.num_players,
            "scaffolding": self.scaffolding,
            "context_profile": self.context_profile,
            "rounds_played": self.rounds_played,
            "total_decisions": self.total_decisions,
            "total_events": self.total_events,
            "total_llm_calls": self.total_llm_calls,
            "total_auto_resolved_decisions": self.total_auto_resolved_decisions,
            "total_api_errors": self.total_api_errors,
            "total_cost_usd": self.total_cost_usd if self.cost_known else None,
            "total_latency_ms": self.total_latency_ms,
            "duration_s": round(self.total_latency_ms / 1000.0, 2),
            "mean_cache_hit_rate": round(self.mean_cache_hit_rate, 4),
            "mean_rule_compliance": _round_or_none(self.mean_rule_compliance, 4),
            "valid": self.valid,
            "warnings": self.warnings,
            "winner": self.winner.value,
            "final_rankings": [f.value for f in self.final_rankings],
            "players": {f.value: m.to_dict() for f, m in self.per_player.items()},
        }
