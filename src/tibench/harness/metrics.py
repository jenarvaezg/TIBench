"""Telemetry, diplomacy, and evaluation metrics for Variant B AgentHarness matches."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from tibench.rules.types import FactionId

# A seat whose decisions were resolved by the safe fallback more often than this is flagged as not valid:
# its result reflects the fallback policy, not the model.
FALLBACK_RATE_WARN_THRESHOLD = 0.20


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
    total_llm_calls: int = 0  # Successful model responses (API errors are NOT counted here)
    api_errors: int = 0  # Adapter/API exceptions (network, 4xx/5xx, SDK errors); not a rule violation
    aux_calls_used: int = 0
    inspect_calls: int = 0
    messages_sent: int = 0
    transactions_proposed: int = 0
    transactions_accepted: int = 0
    counter_offers_made: int = 0
    illegal_attempts: int = 0  # Model responses that failed parsing/validation (model_error class only)
    fallbacks_used: int = 0
    truncated_outputs: int = 0  # truncation class: output hit max tokens (not counted as illegal)
    error_histogram: dict[str, int] = field(default_factory=dict)
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0  # Sum over calls with KNOWN pricing only (see unpriced_calls)
    unpriced_calls: int = 0  # Calls whose model has no known price -> total cost is unknown
    total_latency_ms: float = 0.0

    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    @property
    def rule_compliance(self) -> float | None:
        """Share of actual model responses that were legal; None when the model never responded."""
        if self.total_llm_calls == 0:
            return None
        return max(0.0, 1.0 - (self.illegal_attempts / self.total_llm_calls))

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
        if self.total_decisions == 0:
            return 0.0
        return self.fallbacks_used / self.total_decisions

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
            "vp": self.vp,
            "rank": self.rank,
            "won": self.won,
            "total_decisions": self.total_decisions,
            "total_llm_calls": self.total_llm_calls,
            "api_errors": self.api_errors,
            "api_error_rate": _round_or_none(self.api_error_rate, 4),
            "aux_calls_used": self.aux_calls_used,
            "inspect_calls": self.inspect_calls,
            "messages_sent": self.messages_sent,
            "transactions_proposed": self.transactions_proposed,
            "transactions_accepted": self.transactions_accepted,
            "counter_offers_made": self.counter_offers_made,
            "illegal_attempts": self.illegal_attempts,
            "fallbacks_used": self.fallbacks_used,
            "truncated_outputs": self.truncated_outputs,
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
            "rounds_played": self.rounds_played,
            "total_decisions": self.total_decisions,
            "total_events": self.total_events,
            "total_llm_calls": self.total_llm_calls,
            "total_api_errors": self.total_api_errors,
            "total_cost_usd": self.total_cost_usd if self.cost_known else None,
            "mean_cache_hit_rate": round(self.mean_cache_hit_rate, 4),
            "mean_rule_compliance": _round_or_none(self.mean_rule_compliance, 4),
            "valid": self.valid,
            "warnings": self.warnings,
            "winner": self.winner.value,
            "final_rankings": [f.value for f in self.final_rankings],
            "players": {f.value: m.to_dict() for f, m in self.per_player.items()},
        }
