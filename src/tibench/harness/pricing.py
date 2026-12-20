"""Versioned token pricing registry for cost tracking and VP/$ metrics."""

from __future__ import annotations

from dataclasses import dataclass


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
    "gpt-5-mini": ModelPricing(0.25, 0.025, 0.25, 2.00),
    "gpt-5-nano": ModelPricing(0.05, 0.005, 0.05, 0.40),
    "gpt-5": ModelPricing(1.25, 0.125, 1.25, 10.00),
    # Anthropic
    "claude-3-5-haiku-latest": ModelPricing(0.80, 0.08, 1.00, 4.00),
    "claude-haiku-4-5": ModelPricing(1.00, 0.10, 1.25, 5.00),
    "claude-sonnet-4-5": ModelPricing(3.00, 0.30, 3.75, 15.00),
    "claude-sonnet-4-6": ModelPricing(3.00, 0.30, 3.75, 15.00),
    "claude-opus-4-6": ModelPricing(15.00, 1.50, 18.75, 75.00),
    # Google Gemini
    "gemini-2.0-flash": ModelPricing(0.10, 0.025, 0.10, 0.40),
    "gemini-2.5-flash-lite": ModelPricing(0.10, 0.025, 0.10, 0.40),
    "gemini-2.5-flash": ModelPricing(0.30, 0.075, 0.30, 2.50),
    "gemini-2.5-pro": ModelPricing(1.25, 0.3125, 1.25, 10.00),
    # Offline / Local / Mock ($0.00)
    "ollama": ModelPricing(0.0, 0.0, 0.0, 0.0),
    "mock-heuristic": ModelPricing(0.10, 0.01, 0.10, 0.40),
    "mock-faulty": ModelPricing(0.10, 0.01, 0.10, 0.40),
}

DEFAULT_FALLBACK_PRICING = ModelPricing(0.50, 0.10, 0.50, 2.00)


def lookup_pricing(model_id: str, provider: str | None = None) -> ModelPricing:
    """Match exact or prefix model pricing entry ($0 for local Ollama models)."""
    if provider == "ollama":
        return MODEL_PRICING["ollama"]
    if model_id in MODEL_PRICING:
        return MODEL_PRICING[model_id]
    # Prefix match (e.g. "claude-haiku-4-5-20251001" -> "claude-haiku-4-5")
    for key in sorted(MODEL_PRICING.keys(), key=len, reverse=True):
        if model_id.startswith(key):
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
