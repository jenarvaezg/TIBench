"""AgentHarness package: 3-block Prompt Caching, multi-provider LLM adapters, retry loop & metrics."""

from tibench.harness.adapters import (
    AnthropicAdapter,
    GeminiAdapter,
    LLMAdapter,
    LLMResponse,
    MockLLMAdapter,
    OllamaAdapter,
    OpenAIAdapter,
    create_adapter,
)
from tibench.harness.agent import LLMAgent
from tibench.harness.metrics import HarnessMatchReport, PlayerHarnessMetrics
from tibench.harness.options import ClosedOption, build_closed_options
from tibench.harness.pricing import (
    MODEL_PRICING,
    ModelCostProjection,
    ModelPricing,
    TokenUsage,
    TournamentCostEstimate,
    compute_cost_usd,
    estimate_tournament_cost,
    lookup_pricing,
    register_model_pricing,
)
from tibench.harness.prompt_builder import (
    PromptBlocks,
    ThreeBlockPromptBuilder,
    build_static_system_prompt,
)
from tibench.harness.runner import run_harness_match
from tibench.harness.tools import (
    ALLOWED_TOOLS_BY_DECISION,
    AUXILIARY_TOOLS,
    ToolSpec,
    get_game_tool_specs,
    parse_tool_call,
)

__all__ = [
    "ALLOWED_TOOLS_BY_DECISION",
    "AUXILIARY_TOOLS",
    "MODEL_PRICING",
    "AnthropicAdapter",
    "ClosedOption",
    "GeminiAdapter",
    "HarnessMatchReport",
    "LLMAdapter",
    "LLMAgent",
    "LLMResponse",
    "MockLLMAdapter",
    "ModelCostProjection",
    "ModelPricing",
    "OllamaAdapter",
    "OpenAIAdapter",
    "PlayerHarnessMetrics",
    "PromptBlocks",
    "ThreeBlockPromptBuilder",
    "TokenUsage",
    "ToolSpec",
    "TournamentCostEstimate",
    "build_closed_options",
    "build_static_system_prompt",
    "compute_cost_usd",
    "create_adapter",
    "estimate_tournament_cost",
    "get_game_tool_specs",
    "lookup_pricing",
    "parse_tool_call",
    "register_model_pricing",
    "run_harness_match",
]
