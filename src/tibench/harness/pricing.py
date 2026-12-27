"""Versioned token pricing registry, cost tracking, and dry-run tournament cost estimator."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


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


def _anthropic(input_per_m: float, output_per_m: float, cache_read_per_m: float | None = None) -> ModelPricing:
    """Anthropic pricing: cache read = 0.1x input (unless stated), 5-minute cache write = 1.25x input."""
    return ModelPricing(
        input_per_m=input_per_m,
        cache_read_per_m=cache_read_per_m if cache_read_per_m is not None else round(input_per_m * 0.1, 6),
        cache_write_per_m=round(input_per_m * 1.25, 6),
        output_per_m=output_per_m,
    )


_ZERO = ModelPricing(0.0, 0.0, 0.0, 0.0)

# Reference pricing table (USD / 1M tokens). Only entries we are confident about are listed; anything else is
# reported as *unknown cost* (None) rather than guessed. Users can add/override via register_model_pricing().
# Keys are matched exactly, or with a trailing date snapshot suffix (see lookup_pricing).
MODEL_PRICING: dict[str, ModelPricing] = {
    # OpenAI (cache write is not surcharged)
    "gpt-4o-mini": ModelPricing(0.15, 0.075, 0.15, 0.60),
    "gpt-4.1-mini": ModelPricing(0.40, 0.10, 0.40, 1.60),
    "gpt-4.1-nano": ModelPricing(0.10, 0.025, 0.10, 0.40),
    "gpt-4.1": ModelPricing(2.00, 0.50, 2.00, 8.00),
    "o4-mini": ModelPricing(1.10, 0.275, 1.10, 4.40),
    "gpt-5-mini": ModelPricing(0.25, 0.025, 0.25, 2.00),
    "gpt-5-nano": ModelPricing(0.05, 0.005, 0.05, 0.40),
    "gpt-5": ModelPricing(1.25, 0.125, 1.25, 10.00),
    "gpt-5.4-nano": ModelPricing(0.20, 0.02, 0.20, 1.25),
    "gpt-5.4-mini": ModelPricing(0.75, 0.075, 0.75, 4.50),
    # Anthropic (first-party API list prices)
    "claude-fable-5-2": _anthropic(8.00, 40.00, cache_read_per_m=0.20),
    "claude-opus-5-5": _anthropic(4.00, 20.00, cache_read_per_m=0.20),
    "claude-opus-5": _anthropic(5.00, 25.00),
    "claude-opus-4-8": _anthropic(5.00, 25.00),
    "claude-opus-4-7": _anthropic(5.00, 25.00),
    "claude-opus-4-6": _anthropic(5.00, 25.00),
    "claude-opus-4-5": _anthropic(5.00, 25.00),
    "claude-opus-4-1": _anthropic(15.00, 75.00),
    "claude-opus-4": _anthropic(15.00, 75.00),
    "claude-sonnet-5-5": _anthropic(2.00, 10.00, cache_read_per_m=0.10),
    "claude-sonnet-4-6": _anthropic(3.00, 15.00),
    "claude-sonnet-4-5": _anthropic(3.00, 15.00),
    "claude-sonnet-4": _anthropic(3.00, 15.00),
    # Haiku 5.5 has two rate cards: $0.10/$0.50 for prompts <=100K tokens, $0.50/$2.50 above. TI4-Bench prompts
    # stay well under 100K, so the short-prompt card is used (cache read 0.1x, 5-minute write 1.25x).
    "claude-haiku-5-5": _anthropic(0.10, 0.50),
    "claude-haiku-4-5": _anthropic(1.00, 5.00),
    # Google Gemini (<=200k-token prompts)
    "gemini-2.0-flash": ModelPricing(0.10, 0.025, 0.10, 0.40),
    "gemini-2.5-flash-lite": ModelPricing(0.10, 0.025, 0.10, 0.40),
    "gemini-2.5-flash": ModelPricing(0.30, 0.075, 0.30, 2.50),
    "gemini-2.5-pro": ModelPricing(1.25, 0.3125, 1.25, 10.00),
    "gemini-3.1-flash-lite": ModelPricing(0.25, 0.0625, 0.25, 1.50),
    "gemini-3.5-flash-lite": ModelPricing(0.30, 0.075, 0.30, 2.50),
    "gemini-3.5-flash": ModelPricing(1.50, 0.375, 1.50, 9.00),
    "gemini-3.8-flash": ModelPricing(0.83, 0.2075, 0.83, 4.12),
    # DeepSeek (cache hit = 0.1x input, no cache write surcharge)
    "deepseek-chat": ModelPricing(0.28, 0.028, 0.28, 0.42),
    "deepseek-reasoner": ModelPricing(0.28, 0.028, 0.28, 0.42),
    # Offline / Local / Mock: free by definition
    "ollama": _ZERO,
    "heuristic": _ZERO,
    "random": _ZERO,
    "mock-heuristic": _ZERO,
    "mock-random": _ZERO,
    "mock-faulty": _ZERO,
    "first-option": _ZERO,  # built-in zero-reasoning baseline (tibench.harness.adapters.FirstOptionAdapter)
}

FREE_PROVIDERS = frozenset({"ollama", "local_bot", "mock", "baseline"})

# Snapshot suffixes accepted after an exact key: "-20251001" (Anthropic), "@20251001" (Vertex),
# "-2025-04-14" (OpenAI).
_DATED_SUFFIX_RE = re.compile(r"^(?:[-@]\d{8}|-\d{4}-\d{2}-\d{2})$")

_warned_unknown_models: set[str] = set()


def register_model_pricing(model_id: str, pricing: ModelPricing) -> None:
    """Register or override token pricing for a custom model ID at runtime."""
    MODEL_PRICING[model_id] = pricing


def _model_id_candidates(model_id: str) -> list[str]:
    """Normalised lookup keys: raw id, vendor prefix stripped, and Claude dotted versions dashed.

    OpenRouter names Anthropic models `anthropic/claude-haiku-4.5`; the native id is `claude-haiku-4-5`.
    """
    candidates = [model_id]
    if "/" in model_id:
        candidates.append(model_id.split("/", 1)[1])
    for cand in list(candidates):
        low = cand.lower()
        if low != cand:
            candidates.append(low)
        if low.startswith("claude") and "." in low:
            candidates.append(low.replace(".", "-"))
    seen: set[str] = set()
    return [c for c in candidates if not (c in seen or seen.add(c))]


def lookup_pricing(model_id: str, provider: str | None = None) -> ModelPricing | None:
    """Return pricing for `model_id`, or None when the price is unknown.

    Matching is exact, or exact-plus-dated-snapshot-suffix (e.g. "claude-haiku-4-5-20251001" ->
    "claude-haiku-4-5"). Loose prefixes are NOT matched ("gpt-5.2" does not resolve to "gpt-5").
    Local/offline providers (ollama, local bots, mock adapters) are always $0.
    """
    if provider in FREE_PROVIDERS or model_id in ("heuristic", "random") or model_id.startswith("mock-"):
        return _ZERO
    # Strip OpenRouter / vendor prefix and dash Claude dotted versions ("anthropic/claude-haiku-4.5" -> "claude-haiku-4-5")
    candidates = _model_id_candidates(model_id)
    for cand in candidates:
        if cand in MODEL_PRICING:
            return MODEL_PRICING[cand]
    for cand in candidates:
        for key in sorted(MODEL_PRICING.keys(), key=len, reverse=True):
            if cand.startswith(key) and _DATED_SUFFIX_RE.match(cand[len(key):]):
                return MODEL_PRICING[key]
    if model_id not in _warned_unknown_models:
        _warned_unknown_models.add(model_id)
        logger.warning(
            "No pricing known for model %r (provider=%s): cost will be reported as unknown (None). "
            "Use register_model_pricing() to add it.",
            model_id,
            provider,
        )
    return None


# Minimum cacheable prompt prefix (tokens) for Anthropic prompt caching. Shorter prefixes silently do not cache
# (no error, cache_creation_input_tokens == 0). Source: Anthropic prompt-caching docs (checked 2026-12).
# The minimum is NOT monotonic across generations. Longest-prefix match on the normalised model id.
ANTHROPIC_MIN_CACHEABLE_TOKENS: dict[str, int] = {
    "claude-opus-4-6": 4096,
    "claude-opus-4-5": 4096,
    "claude-haiku-4-5": 4096,
    "claude-opus-4-7": 2048,
    "claude-3-5-haiku": 2048,
    "claude-3-haiku": 2048,
    "claude-opus-4-8": 1024,
    "claude-opus-4-1": 1024,
    "claude-opus-4": 1024,
    "claude-sonnet-4": 1024,  # sonnet-4, 4-5, 4-6
    "claude-3-7-sonnet": 1024,
    "claude-sonnet-5": 1024,
    "claude-sonnet-5-5": 512,
    "claude-opus-5": 512,
    "claude-haiku-5": 512,
    "claude-fable": 512,
    "claude-mythos": 512,
}
# OpenAI automatic prompt caching only applies to prompts >= 1024 tokens.
OPENAI_MIN_CACHEABLE_TOKENS = 1024

# Default size (tokens) of the cacheable prefix the 3-block builder emits (tools + Block 1 + Block 2a).
DEFAULT_CACHEABLE_PREFIX_TOKENS = 2900


def min_cacheable_prefix_tokens(model_id: str, provider: str | None = None) -> int:
    """Return the provider's minimum cacheable prefix for `model_id` (0 = unknown / no documented minimum)."""
    cands = [c.lower() for c in _model_id_candidates(model_id)]
    if provider == "anthropic" or any(c.startswith("claude") for c in cands):
        for key in sorted(ANTHROPIC_MIN_CACHEABLE_TOKENS, key=len, reverse=True):
            if any(cand.startswith(key) for cand in cands):
                return ANTHROPIC_MIN_CACHEABLE_TOKENS[key]
        return 1024
    if provider in ("openai", "openrouter") and any(c.startswith(("gpt", "o1", "o3", "o4")) for c in cands):
        return OPENAI_MIN_CACHEABLE_TOKENS
    return 0


def compute_cost_usd(model_id: str, usage: TokenUsage, provider: str | None = None) -> float | None:
    """USD cost of `usage`, or None when the model's price is unknown."""
    p = lookup_pricing(model_id, provider=provider)
    if p is None:
        return None
    cost = (
        usage.input_tokens * p.input_per_m
        + usage.cache_read_tokens * p.cache_read_per_m
        + usage.cache_write_tokens * p.cache_write_per_m
        + usage.output_tokens * p.output_per_m
    ) / 1_000_000.0
    return round(cost, 8)


def _round_or_none(x: float | None, nd: int) -> float | None:
    return round(x, nd) if x is not None else None


def _fmt_usd(x: float | None) -> str:
    return f"${x:.4f}" if x is not None else "unknown"


@dataclass(frozen=True, slots=True)
class ModelCostProjection:
    model_spec: str
    seats_total: int
    est_calls: int
    est_cost_usd: float | None  # None = model price unknown
    est_cost_uncached_usd: float | None
    cache_eligible: bool = True  # False when the cacheable prefix is below the model's minimum cacheable size

    @property
    def cache_savings_pct(self) -> float:
        if self.est_cost_usd is None or self.est_cost_uncached_usd is None or self.est_cost_uncached_usd <= 0:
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
    # Model specs whose price is unknown: excluded from the totals above (which are then a lower bound).
    unpriced_models: list[str] = field(default_factory=list)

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
                    "est_cost_usd": _round_or_none(m.est_cost_usd, 4),
                    "est_cost_uncached_usd": _round_or_none(m.est_cost_uncached_usd, 4),
                    "cache_savings_pct": round(m.cache_savings_pct, 4),
                    "cache_eligible": m.cache_eligible,
                }
                for m in self.per_model
            ],
            "unpriced_models": list(self.unpriced_models),
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Dry-Run Cost Estimate ({self.num_players}p, {self.total_matches} matches, {self.assumed_cache_hit_rate*100:.0f}% cache hit)",
            "",
            "| Model | Seats | Est. Calls | Cached Cost ($) | Uncached Cost ($) | Cache Savings |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for m in self.per_model:
            note = "" if m.cache_eligible else " (prefix < cache minimum)"
            lines.append(
                f"| `{m.model_spec}` | {m.seats_total} | {m.est_calls} "
                f"| {_fmt_usd(m.est_cost_usd)} | {_fmt_usd(m.est_cost_uncached_usd)} | {m.cache_savings_pct*100:.0f}%{note} |"
            )
        lines.append(
            f"| **TOTAL** | **{sum(m.seats_total for m in self.per_model)}** | **{sum(m.est_calls for m in self.per_model)}** "
            f"| **${self.total_est_cost_usd:.4f}** | **${self.total_uncached_cost_usd:.4f}** | — |"
        )
        if self.unpriced_models:
            lines.append("")
            lines.append(
                "**Unknown pricing (excluded from totals):** " + ", ".join(f"`{x}`" for x in self.unpriced_models)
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
    cacheable_prefix_tokens: int = DEFAULT_CACHEABLE_PREFIX_TOKENS,
    context_profile: str = "compact",
) -> TournamentCostEstimate:
    """Estimate USD cost for a single match or full Duplicate-Bridge tournament before spending API budget.

    Cache hits are only assumed when `cacheable_prefix_tokens` reaches the model's minimum cacheable prefix
    (e.g. 4096 tokens for claude-haiku-4-5 / claude-opus-4-5, see `min_cacheable_prefix_tokens`); otherwise the
    model is projected at full uncached input price. The harness never pads prompts to reach the minimum.
    """
    rotations = num_players if duplicate_bridge else 1
    total_matches = num_seeds * rotations
    lineup = [models[i % len(models)] for i in range(num_players)]

    # Empirical Variant B defaults measured on real 4P & 6P matches (compact vs extended, #15)
    est_calls_seat = calls_per_seat if calls_per_seat is not None else (120 if num_players == 4 else 145)
    if avg_prompt_tokens is not None:
        est_prompt_tok = avg_prompt_tokens
    elif str(context_profile).strip().lower() == "extended":
        est_prompt_tok = 7600 if num_players == 4 else 8600
    else:
        est_prompt_tok = 5200 if num_players == 4 else 5800

    seat_counts: dict[str, int] = {}
    for spec in lineup:
        seat_counts[spec] = seat_counts.get(spec, 0) + total_matches

    projections: list[ModelCostProjection] = []
    unpriced: list[str] = []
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

        min_cache = min_cacheable_prefix_tokens(model_id, provider=provider)
        cache_eligible = cacheable_prefix_tokens >= min_cache
        # Anthropic writes ~1 cache creation per round (~8 writes/seat)
        is_anthropic = provider == "anthropic" or model_id.lower().split("/")[-1].startswith("claude")
        cache_writes = seats * 8 * int(est_prompt_tok * 0.70) if (is_anthropic and cache_eligible) else 0
        cache_reads = int(max(0, total_in - cache_writes) * cache_hit_rate) if cache_eligible else 0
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
        if cached_cost is None or uncached_cost is None:
            unpriced.append(spec)
            cached_cost = uncached_cost = None
        else:
            tot_cached += cached_cost
            tot_uncached += uncached_cost
        projections.append(
            ModelCostProjection(
                model_spec=spec,
                seats_total=seats,
                est_calls=calls,
                est_cost_usd=cached_cost,
                est_cost_uncached_usd=uncached_cost,
                cache_eligible=cache_eligible,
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
        unpriced_models=unpriced,
    )
