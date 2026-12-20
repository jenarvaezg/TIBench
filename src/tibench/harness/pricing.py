"""Versioned token pricing registry, cost tracking, and dry-run tournament cost estimator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """USD per 1,000,000 tokens."""

    input_per_m: float
    cache_read_per_m: float
    cache_write_per_m: float
    output_per_m: float


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int = 0          # Uncached input tokens
    cache_read_tokens: int = 0     # Input tokens served from prompt cache
    cache_write_tokens: int = 0    # Input tokens written to prompt cache (Anthropic)
    output_tokens: int = 0

    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens


# Reference pricing table (USD / 1M tokens). Users can override via register_model_pricing().
MODEL_PRICING: dict[str, ModelPricing] = {
    # OpenAI
    "gpt-4o-mini": ModelPricing(0.15, 0.075, 0.15, 0.60),
    "gpt-4.1-mini": ModelPricing(0.40, 0.10, 0.40, 1.60),
    "gpt-4.1-nano": ModelPricing(0.10, 0.025, 0.10, 0.40),
    "gpt-4.1": ModelPricing(2.00, 0.50, 2.00, 8.00),
    "o4-mini": ModelPricing(1.10, 0.275, 1.10, 4.40),
    "gpt-5-mini": ModelPricing(0.25, 0.025, 0.25, 2.00),
    "gpt-5-nano": ModelPricing(0.05, 0.005, 0.05, 0.40),
    "gpt-5": ModelPricing(1.25, 0.125, 1.25, 10.00),
    # Anthropic
    "claude-3-5-haiku-latest": ModelPricing(0.80, 0.08, 1.00, 4.00),
    "claude-haiku-4-5": ModelPricing(1.00, 0.10, 1.25, 5.00),
    "claude-sonnet-4-5": ModelPricing(3.00, 0.30, 3.75, 15.00),
    "claude-sonnet-4-6": ModelPricing(3.00, 0.30, 3.75, 15.00),
    "claude-opus-4-5": ModelPricing(5.00, 0.50, 6.25, 25.00),
    "claude-opus-4-6": ModelPricing(15.00, 1.50, 18.75, 75.00),
    # Google Gemini
    "gemini-2.0-flash": ModelPricing(0.10, 0.025, 0.10, 0.40),
    "gemini-2.5-flash-lite": ModelPricing(0.10, 0.025, 0.10, 0.40),
    "gemini-2.5-flash": ModelPricing(0.30, 0.075, 0.30, 2.50),
    "gemini-2.5-pro": ModelPricing(1.25, 0.3125, 1.25, 10.00),
    # DeepSeek / OpenRouter popular budget models
    "deepseek-chat": ModelPricing(0.27, 0.07, 0.27, 1.10),
    "deepseek-reasoner": ModelPricing(0.55, 0.14, 0.55, 2.19),
    # Offline / Local / Mock
    "ollama": ModelPricing(0.0, 0.0, 0.0, 0.0),
    "heuristic": ModelPricing(0.0, 0.0, 0.0, 0.0),
    "random": ModelPricing(0.0, 0.0, 0.0, 0.0),
    "mock-heuristic": ModelPricing(0.10, 0.01, 0.10, 0.40),
    "mock-random": ModelPricing(0.10, 0.01, 0.10, 0.40),
    "mock-faulty": ModelPricing(0.10, 0.01, 0.10, 0.40),
}

DEFAULT_FALLBACK_PRICING = ModelPricing(0.50, 0.10, 0.50, 2.00)


def register_model_pricing(model_id: str, pricing: ModelPricing) -> None:
    """Register or override token pricing for a custom model ID at runtime."""
    MODEL_PRICING[model_id] = pricing


def lookup_pricing(model_id: str, provider: str | None = None) -> ModelPricing:
    """Match exact or prefix model pricing entry ($0 for local Ollama and heuristic/random bots)."""
    if provider in ("ollama", "local_bot") or model_id in ("heuristic", "random"):
        return MODEL_PRICING["ollama"]
    # Strip OpenRouter / vendor prefix (e.g. "anthropic/claude-haiku-4-5" -> "claude-haiku-4-5")
    candidates = [model_id]
    if "/" in model_id:
        candidates.append(model_id.split("/", 1)[1])
    for cand in candidates:
        if cand in MODEL_PRICING:
            return MODEL_PRICING[cand]
    # Prefix match (e.g. "claude-haiku-4-5-20251001" -> "claude-haiku-4-5")
    for cand in candidates:
        for key in sorted(MODEL_PRICING.keys(), key=len, reverse=True):
            if cand.startswith(key):
                return MODEL_PRICING[key]
    return DEFAULT_FALLBACK_PRICING


def compute_cost_usd(model_id: str, usage: TokenUsage, provider: str | None = None) -> float:
    p = lookup_pricing(model_id, provider=provider)
    cost = (
        usage.input_tokens * p.input_per_m
        + usage.cache_read_tokens * p.cache_read_per_m
        + usage.cache_write_tokens * p.cache_write_per_m
        + usage.output_tokens * p.output_per_m
    ) / 1_000_000.0
    return round(cost, 8)


@dataclass(frozen=True, slots=True)
class ModelCostProjection:
    model_spec: str
    seats_total: int
    est_calls: int
    est_cost_usd: float
    est_cost_uncached_usd: float

    @property
    def cache_savings_pct(self) -> float:
        if self.est_cost_uncached_usd <= 0:
            return 0.0
        return max(0.0, 1.0 - (self.est_cost_usd / self.est_cost_uncached_usd))


@dataclass
class TournamentCostEstimate:
    num_players: int
    num_seeds: int
    duplicate_bridge: bool
    total_matches: int
    assumed_cache_hit_rate: float
    total_est_cost_usd: float
    total_uncached_cost_usd: float
    per_model: list[ModelCostProjection] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_players": self.num_players,
            "num_seeds": self.num_seeds,
            "duplicate_bridge": self.duplicate_bridge,
            "total_matches": self.total_matches,
            "assumed_cache_hit_rate": self.assumed_cache_hit_rate,
            "total_est_cost_usd": round(self.total_est_cost_usd, 4),
            "total_uncached_cost_usd": round(self.total_uncached_cost_usd, 4),
            "per_model": [
                {
                    "model_spec": m.model_spec,
                    "seats_total": m.seats_total,
                    "est_calls": m.est_calls,
                    "est_cost_usd": round(m.est_cost_usd, 4),
                    "est_cost_uncached_usd": round(m.est_cost_uncached_usd, 4),
                    "cache_savings_pct": round(m.cache_savings_pct, 4),
                }
                for m in self.per_model
            ],
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Dry-Run Cost Estimate ({self.num_players}p, {self.total_matches} matches, {self.assumed_cache_hit_rate*100:.0f}% cache hit)",
            "",
            "| Model | Seats | Est. Calls | Cached Cost ($) | Uncached Cost ($) | Cache Savings |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for m in self.per_model:
            lines.append(
                f"| `{m.model_spec}` | {m.seats_total} | {m.est_calls} "
                f"| ${m.est_cost_usd:.4f} | ${m.est_cost_uncached_usd:.4f} | {m.cache_savings_pct*100:.0f}% |"
            )
        lines.append(
            f"| **TOTAL** | **{sum(m.seats_total for m in self.per_model)}** | **{sum(m.est_calls for m in self.per_model)}** "
            f"| **${self.total_est_cost_usd:.4f}** | **${self.total_uncached_cost_usd:.4f}** | — |"
        )
        lines.append("")
        return "\n".join(lines)


def estimate_tournament_cost(
    models: list[str],
    num_players: int = 4,
    num_seeds: int = 1,
    duplicate_bridge: bool = True,
    *,
    calls_per_seat: int | None = None,
    avg_prompt_tokens: int | None = None,
    avg_output_tokens: int = 45,
    cache_hit_rate: float = 0.78,
) -> TournamentCostEstimate:
    """Estimate USD cost for a single match or full Duplicate-Bridge tournament before spending API budget."""
    rotations = num_players if duplicate_bridge else 1
    total_matches = num_seeds * rotations
    lineup = [models[i % len(models)] for i in range(num_players)]

    # Empirical Variant B defaults measured on real 4P & 6P matches
    est_calls_seat = calls_per_seat if calls_per_seat is not None else (160 if num_players == 4 else 145)
    est_prompt_tok = avg_prompt_tokens if avg_prompt_tokens is not None else (4500 if num_players == 4 else 5100)

    seat_counts: dict[str, int] = {}
    for spec in lineup:
        seat_counts[spec] = seat_counts.get(spec, 0) + total_matches

    projections: list[ModelCostProjection] = []
    tot_cached = 0.0
    tot_uncached = 0.0

    for spec, seats in seat_counts.items():
        if ":" in spec:
            provider: str | None
            provider, model_id = spec.split(":", 1)
            provider = provider.strip().lower()
            model_id = model_id.strip()
            if provider == "mock":
                model_id = f"mock-{model_id}"
        else:
            model_id = spec.strip()
            low = model_id.lower()
            if low in ("heuristic", "random"):
                provider = "local_bot"
                model_id = low
            elif low.startswith("claude"):
                provider = "anthropic"
            else:
                provider = None

        calls = seats * est_calls_seat
        total_in = calls * est_prompt_tok
        total_out = calls * avg_output_tokens

        # Anthropic writes ~1 cache creation per round (~8 writes/seat)
        cache_writes = seats * 8 * int(est_prompt_tok * 0.70) if provider == "anthropic" else 0
        cache_reads = int(max(0, total_in - cache_writes) * cache_hit_rate)
        uncached_in = max(0, total_in - cache_reads - cache_writes)

        cached_cost = compute_cost_usd(
            model_id,
            TokenUsage(
                input_tokens=uncached_in,
                cache_read_tokens=cache_reads,
                cache_write_tokens=cache_writes,
                output_tokens=total_out,
            ),
            provider=provider,
        )
        uncached_cost = compute_cost_usd(
            model_id,
            TokenUsage(input_tokens=total_in, output_tokens=total_out),
            provider=provider,
        )
        tot_cached += cached_cost
        tot_uncached += uncached_cost
        projections.append(
            ModelCostProjection(
                model_spec=spec,
                seats_total=seats,
                est_calls=calls,
                est_cost_usd=cached_cost,
                est_cost_uncached_usd=uncached_cost,
            )
        )

    return TournamentCostEstimate(
        num_players=num_players,
        num_seeds=num_seeds,
        duplicate_bridge=duplicate_bridge,
        total_matches=total_matches,
        assumed_cache_hit_rate=cache_hit_rate,
        total_est_cost_usd=tot_cached,
        total_uncached_cost_usd=tot_uncached,
        per_model=projections,
    )
