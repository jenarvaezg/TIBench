"""Unit tests for DeepSeek adapter routing, pricing, and Gemini 3.x / GPT-5.4 pricing entries (refs #10)."""

from __future__ import annotations

import pytest

from tibench.harness.adapters import OpenAIAdapter, create_adapter
from tibench.harness.pricing import TokenUsage, compute_cost_usd, lookup_pricing


def test_deepseek_adapter_creation_and_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("openai")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        create_adapter("deepseek:deepseek-chat")

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-deepseek")
    ad = create_adapter("deepseek:deepseek-chat")
    assert isinstance(ad, OpenAIAdapter)
    assert ad.provider == "deepseek"
    assert ad.model_id == "deepseek-chat"
    assert ad._text_fallback is False


def test_deepseek_and_new_api_model_pricing() -> None:
    pr = lookup_pricing("deepseek-chat", provider="deepseek")
    assert pr is not None
    cost = compute_cost_usd(
        "deepseek-chat",
        TokenUsage(input_tokens=1_000_000, cache_read_tokens=1_000_000, output_tokens=1_000_000),
        provider="deepseek",
    )
    assert cost == pytest.approx(0.28 + 0.028 + 0.42)

    for model_id in (
        "deepseek-reasoner",
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-3.8-flash",
        "google/gemini-3.8-flash",
        "openai/gpt-5.4-mini",
        "openai/gpt-5.4-nano",
    ):
        assert lookup_pricing(model_id) is not None, f"missing pricing for {model_id}"
