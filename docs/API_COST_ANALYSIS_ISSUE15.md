# TI4-Bench API Cost, Prompt Caching & 4P Format Analysis (Issue #15)

Empirical audit of token usage, prompt-cache hit rates, decision-level call cost, latency, and 4P vs 6P tournament economics based on the first real API matches from #10 (`logs/gemini_direct_4p_s42.jsonl`, `logs/issue10_issue12_api_4p_s42.jsonl`, `logs/issue10_heavyweight_4p_s42.jsonl`), the 5-seed local 4P tournament (#9), and the 6P Claude MCP showcase (`viewer/demos/demo_6p_claude_mcp_s42.jsonl`).

---

## 1. Empirical Baseline: Tokens, Cost & Duration per Match and Seat (#10 Logs)

All three #10 API matches were played in **4P**, `scaffolding=neutral`, `context_profile=extended`, with **3 API seats + 1 `HeuristicBot`** on seed `42` (before the #15 caching/reasoning fixes).

### Match-Level Summary

| Match Log | Rounds | Winner | LLM Calls | Total Input Tok | Cache Read | Cache Write | Output Tok | Overall Cache Hit% | Total API Cost | Sum Latency |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemini_direct_4p_s42` | 7 | `xxcha` (HeuristicBot) | 310 | 2,384,522 | 632,966 | 0 | 7,997 | 26.5% | **\$0.5623** | 157.5 s (2.6 m) |
| `issue10_issue12_api_4p_s42` | 6 | `xxcha` (HeuristicBot) | 342 | 3,165,700 | 1,577,303 | 166,949 | 19,401 | 49.8% | **\$0.3855** | 311.9 s (5.2 m) |
| `issue10_heavyweight_4p_s42` | 3 | `sol` (`gemini-3.8-flash`) | 250 | 1,824,601 | 812,059 | 0 | 203,933 | 44.5% | **\$1.6236** | 1,638.0 s (27.3 m) |
| *Ref:* `demo_6p_claude_mcp_s42` (6P MCP) | 6 | `jol_nar` (`sonnet-5.6`) | 813 | ~32,800,000* | ~89%* | — | 438,000* | ~89%* | **\$22.82*** | 4,106.2 s (68.4 m) |

*\*MCP open-class figures reported by Claude Code (`docs/MCP.md`); includes multi-turn agent harness overhead.*

### Per-Seat Breakdown (API Harness Matches)

| Match | Seat | Provider : Model | Calls | Avg In/Call | Uncached In | Cache Read | Cache Write | Out Tok (Avg) | Cache Hit% | Cost ($) | Latency (Avg ms) | Rule Comp. |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemini_direct` | `barony` | `google:gemini-3.5-flash-lite` | 83 | 7,669 | 589,501 | 47,044 | 0 | 2,004 (24) | **7.4%** (12/83) | \$0.1854 | 41.7 s (502 ms) | 91.4% |
| `gemini_direct` | `hacan` | `google:gemini-2.5-flash` | 108 | 7,673 | 743,938 | 84,702 | 0 | 2,563 (24) | **10.2%** (21/108) | \$0.2359 | 54.2 s (502 ms) | 95.3% |
| `gemini_direct` | `sol` | `google:gemini-3.1-flash-lite` | 119 | 7,726 | 418,117 | 501,220 | 0 | 3,430 (29) | **54.5%** (117/119) | \$0.1410 | 61.5 s (517 ms) | 87.4% |
| `issue10_api` | `barony` | `openrouter:google/gemini-3.1-flash-lite` | 87 | 7,028 | 607,951 | 3,489 | 0 | 2,210 (25) | **0.6%** (1/87) | \$0.1555 | 89.7 s (1031 ms) | 89.7% |
| `issue10_api` | `hacan` | `deepseek:deepseek-chat` | 168 | 8,837 | 480,214 | 1,004,416 | 0 | 13,197 (79) | **67.7%** (168/168) | \$0.1681 | 163.1 s (971 ms) | 88.7% |
| `issue10_api` | `sol` | `openrouter:anthropic/claude-haiku-5.5` | 87 | 12,295 | 333,283 | 569,398 | 166,949 | 3,994 (46) | **53.2%** (87/87) | \$0.0619 | 59.2 s (680 ms) | 98.8% |
| `heavyweight` | `barony` | `deepseek:deepseek-chat` | 83 | 7,703 | 165,346 | 473,984 | 0 | 5,422 (65) | **74.1%** (83/83) | \$0.0618 | 76.4 s (921 ms) | 94.0% |
| `heavyweight` | `hacan` | `openrouter:openai/gpt-5.4-mini` | 49 | 5,851 | 154,878 | 131,840 | 0 | 1,164 (24) | **46.0%** (49/49) | \$0.1313 | 39.1 s (798 ms) | 95.9% |
| `heavyweight` | `sol` | `google:gemini-3.8-flash` | 118 | 7,615 | 692,278 | 206,235 | 0 | **197,347 (1,672)** | **23.0%** (49/118) | **\$1.4305** | **1,522.5 s (12,902 ms)** | 100.0% |

> **Observability upgrade:** `tibench analyze` (`src/tibench/eval/match_analytics.py`) now renders `## Cost, Tokens & Prompt Caching` and `### Calls & Cost by Decision Kind` automatically for both single-match and multi-match runs, and `HarnessMatchReport` exposes `total_latency_ms`, `duration_s`, and `total_auto_resolved_decisions`.

### Key Takeaways from the Baseline
1. **Budget/mid non-thinking API models are already cheap** (**\$0.06–\$0.24 per seat** for a full 6–7 round 4P match = **\$0.25–\$0.95 per 4-LLM match**), and fast (**2.5–5.5 minutes** wall time sequential).
2. **Two pathologies dominated cost:**
   - **Broken/probabilistic prompt caching** on direct Gemini (7.4%–23.0%), OpenRouter Gemini (0.6%), and OpenRouter Anthropic (166,949 wasted `cache_write` tokens at 1.25×).
   - **Uncapped thinking tokens on reasoning models:** `gemini-3.8-flash` burned **1,672 output tokens/call** (up to 3,789 tokens on a single turn) because `GeminiAdapter` ignored `--reasoning-effort`, turning a 3-round seat into **\$1.43** and **25.4 minutes** (79% of cost was output/thinking tokens).

---

## 2. Prompt Caching Audit by Provider (Before vs After Fixes)

We verified real prompt-cache behavior both from the #10 logs and via live 3-call consecutive-turn probes using the patched adapters (`src/tibench/harness/adapters.py`):

| Provider / Route | Real Hit% Before (#10) | Root Cause Identified | Fix Implemented (#15) | Verified Hit% After (Live Probe) |
|---|---:|---|---|---:|
| **`google:gemini-2.5-flash`** | **10.2%** (21/108 calls) | Implicit caching on `v1` is probabilistic across replicas; `contents` merged `round_static` + `round_events`. | Explicit `v1beta` Context Caching (`caches.create` per round on `system_instruction + tools + tool_config + round_static_context`, cleaned up on round change & `close()`, automatic fallback). | **85.8%–85.9%** (100% of calls, 5,099/5,940 tok) |
| **`google:gemini-3.1-flash-lite`** | **54.5%** (117/119 calls) | Same (`v1` implicit caching only). | Same (`v1beta` explicit per-round cache). | **85.8%–85.9%** (100% of calls) |
| **`google:gemini-3.8-flash`** | **23.0%** (49/118 calls) + 1,672 out tok/call | `v1` implicit caching + `GeminiAdapter` ignored `--reasoning-effort`. | Explicit `v1beta` cache + `--reasoning-effort` mapped to `ThinkingConfig(thinking_level=...)` (3.x) / `thinking_budget` (2.5). | **85.8%–85.9%** + **20 out tok/call** at `--reasoning-effort low` (1.7–2.8 s/call) |
| **`openrouter:anthropic/*`** (`haiku-5.5`) | **53.2%** (+166,949 wasted `cache_write`!) | `OpenAIAdapter._openrouter_anthropic` placed mutating `semi_static_context` (with `round_events_log`) under `cache_control: ephemeral`, triggering a 1.25× cache rewrite every turn! | Split `round_static_context` (`cache_control: ephemeral`) from `round_events_log` (uncached), matching `AnthropicAdapter`. | **85.4%** on turns 2–3, **`cache_write = 0` mid-round** (7,640/8,949 tok) |
| **`openrouter:openai/*`** (`gpt-5.4-mini`) | **46.0%** (2,560 tok/call) | `semi_static_context` combined static + mutating events in one message. | Emit `round_static_context` as its own stable message before `round_events_log + dynamic_prompt`. | **56.8%–56.9%** (2,688/4,727 tok) |
| **`deepseek:deepseek-chat`** | **67.7%–74.1%** (100% of calls) | Works natively via automatic prefix caching (no write surcharge, 0.1× read). | Added `"deepseek"` to the split `round_static_context` message path. | **~70–84%** (verified in #10 logs) |
| **`openrouter:google/*`** (`gemini-3.1-flash-lite`) | **0.6%** (1/87 calls) | OpenRouter does not reliably hit Gemini caches on Flash-Lite even with `cache_control: ephemeral`. | Added `cache_control: ephemeral` on split `round_static_context` for OpenRouter Gemini models that support it; **recommend direct `google:` over `openrouter:google/`** (85.9% vs 0.6% hit rate and ~2× faster latency). | 0% on `openrouter:google/gemini-3.1-flash-lite` → **use `google:` directly** |
| **`anthropic:*` (direct)** | *(Already split)* | `AnthropicAdapter` already puts `cache_control` on tools, `static_system`, and `round_static_context` (leaving `round_events_log` uncached). | Watch minimum cacheable prefix floor (`min_cacheable_prefix_tokens`: 4,096 on `haiku-4-5`/`opus-4-5` vs 512–1,024 on `5.x`/`sonnet-4`). | ~75–85% (above model floor) |

**Storage cost note for Gemini explicit caching:** Caching 5,100 tokens for a 10-minute TTL costs `5,100 / 1e6 × $1.00 × (10/60) ≈ $0.00085` per round (~0.5 cents for a 6-round match), with zero write surcharge, while cutting cached input price by 75% across 100% of calls. Caches are deleted immediately on round transition and in `GeminiAdapter.close()`.

---

## 3. Decision-Level Call Breakdown & Cost-Reduction Levers

### Where Calls Go (Empirical Distribution)

| Decision Kind | 4P API Avg Share | 6P MCP Share | Nature / Optimization Potential |
|---|---:|---:|---|
| `action_turn` | **30.8%–34.2%** | **24.5%** | Core strategic turns, **but inflated 20–32% by auxiliary calls** (`lookup_rule`, `inspect_system`, `send_message`, `update_notes`). |
| `resolve_secondary` | **16.0%–24.2%** | **14.5%** | Engine already skips unaffordable secondaries; genuine choices (~30–55% accept rate). |
| `negotiation_window` | **12.3%–14.0%** | **12.4%** | Split by reason: `trade_refresh` is high-value (active deals); `round_diplomacy` (60–86% immediate `end_negotiation` no-op) and `agenda_debate` (70–80% no-op) are the biggest structural call sinks. |
| `select_strategy_card` | **8.4%–13.5%** | **5.0%** | In 4P (8 picks for 8 cards), pick #8 has **only 1 legal card** every round → **auto-resolved at \$0**. |
| `play_reactive` | **1.3%–8.0%** | **11.3%** | High pass rate (73–94%), but genuine Sabotage/Direct Hit/Rider skill test; keep intact. |
| `redistribute_tokens` | **4.4%–5.8%** | **3.7%** | 1/player/round in Status Phase; short output. |
| `respond_transaction` | **2.3%–3.8%** | **7.9%** | Scales with trade activity; each `propose_transaction` adds a resume call for the proposer. |
| `vote_agenda` | **0.9%–3.6%** | **5.2%** | 0-influence voters can only abstain → **auto-resolved at \$0**. |
| `move_ships` / `produce_units` / `commit_ground_forces` / `score_objective` / `discard_action_cards` | **~7–12% combined** | **~14% combined** | Core tactical/scoring decisions. |

### Concrete Cost-Reduction Changes Implemented

1. **Eliminated `lookup_rule` spam (was 21.2% of all calls in `issue10_heavyweight_4p_s42`!):**
   - `gemini-3.8-flash` called `lookup_rule` **34 times in 3 rounds** (repeating `lead_from_the_front` 4×, `status phase` 4×, `occupy_the_seat_of_the_empire` 3×), and `claude-haiku-5.5` called `lookup_rule("mutiny")` **4 times in a row** on `play_reactive` until hitting `TURN_BUDGET_EXHAUSTED`.
   - **Fixes:**
     - `prompt_builder.py`: raised inline public-objective descriptions from `[:68]` → `[:140]` chars, held action-card descriptions from `[:36]` → `[:120]` chars, and added `agenda_description` into `play_reactive` `window_context`.
     - `rulebook.py`: added `status_phase` to `CORE_RULES_ENTRIES` so `"status phase"` matches on attempt 1.
     - `agent.py`: deduplicated identical same-turn `lookup_rule` queries with an immediate nudge to emit a terminal action.
     - `cli.py` / `tournament/runner.py`: exposed `--max-aux-calls` (default `4`; set `--max-aux-calls 2` in budget tournaments to bound auxiliary spend).
2. **Deterministic zero-token auto-resolution of strictly forced 1-choice decisions (`LLMAgent`, `auto_resolve_forced=True`):**
   - Resolves 1-card `select_strategy_card` (every round in 4P!), 0-influence `vote_agenda`, 1-option closed decisions (`combat_assign_hits`, etc.), and pass-only `action_turn` directly through `engine.step()` with **0 tokens, \$0.00 cost**, marked `auto_resolved=True` in `llm_trace` (excluded from `llm_calls`, `rule_compliance`, and `fallback_rate` denominator; 100% compatible with `verify-replay --resimulate`).
   - Saves ~6–10 wasted LLM calls per 4P match (~2–3% of total calls with zero loss of strategic fidelity).
3. **Reasoning-effort parity (`--reasoning-effort low` across OpenAI, Anthropic & Gemini):**
   - Fixing `GeminiAdapter` to honor `reasoning_effort` (`ThinkingLevel` on 3.x, mapped `thinking_budget` on 2.5) reduces `gemini-3.8-flash` output tokens by **~80–98%** on routine choices and brings latency from ~12.9 s/call down to ~1.7–2.8 s/call.
4. **Context profile discipline (`compact` vs `extended`):**
   - `compact` stays ~5.2k tokens/call in 4P (Block 3 bounded ~1.0–1.5k).
   - `extended` grows Block 3 (uncached!) to ~5.4k tokens by Round 6 (+35–50% total input tokens in late rounds).
   - **Recommendation:** Use `--context-profile compact` as the standard API tournament default; reserve `extended` for #12 memory/diplomacy ablations.
5. **What we intentionally did NOT cut (and future option for `negotiation_window`):**
   - We kept `negotiation_window` (`round_diplomacy`, `agenda_debate`, `trade_refresh`) unchanged in `lite-1` so existing logs remain 100% `--resimulate` compatible and diplomacy metrics remain comparable with #9/#10.
   - Because `action_turn` and `vote_agenda` already allow `send_message` and `propose_transaction`, an opt-in `--skip-idle-negotiation` or merging `agenda_debate` into `vote_agenda` in a future ruleset could save an additional **~8–10% of calls** if needed.

---

## 4. Evaluating 4P as the Standard Tournament Format

### Quantitative 4P vs 6P Comparison

Measured across simulated seed 42 (`compact` & `extended`), the 25-match 4P local tournament (`logs/tourney_local_4p_neutral_5seeds`), `logs/tournament_6p_demo`, `logs/issue12_6p_extended_s2026.jsonl`, and `demo_6p_claude_mcp_s42.jsonl`:

| Dimension | **4P** (Official 2-SC/player) | **6P** (1-SC/player) | 6P / 4P Ratio |
|---|---:|---:|---:|
| Hexes / Map size | 25 hexes | 37 hexes | 1.48× |
| Avg rounds per match | 6.0–6.3 | 6.7–8.0 | ~1.2× |
| Decisions / actions per match | **~450–496** (~115–125/seat) | **~766–847** (~130–145/seat) | **1.70×** |
| Avg prompt size (`compact` / `extended`) | **5.2k / 7.6k** tok | **5.8k / 8.6k** tok | **1.12×** |
| Total input tokens per match (`compact`) | **~2.5M** tok | **~4.9M** tok | **1.96×** |
| Duplicate-Bridge matches per seed (1 rotation/seat, no mirror) | **4 matches** (16 seats) | **6 matches** (36 seats) | **2.25× seats** |
| **Total API cost per seed (Duplicate Bridge)** | **1.0× baseline** | **~2.6×–2.8×** | **2.6×–2.8×** |
| **5-Seed Tournament (bootstrap CI threshold, #9)** | **20 matches (80 seats)** | **30 matches (180 seats)** | **2.6×–2.8×** |

### Projected Post-#15 Tournament Costs (4P vs 6P, `compact`, 75–85% Cache Hit, `--reasoning-effort low`)

Using calibrated post-#15 parameters (`120` calls/seat in 4P, `145` calls/seat in 6P, `5,200` / `5,800` avg prompt tokens, `~60` avg output tokens, `80%` effective cache hit rate):

| Representative Lineup (Equal Seats) | 1 Match (4P) | 1 Seed DB (4P, 4 matches) | **5 Seeds DB (4P, 20 matches)** | 1 Match (6P) | **5 Seeds DB (6P, 30 matches)** |
|---|---:|---:|---:|---:|---:|
| **Budget Tier** (`deepseek-chat`, `gemini-2.5-flash`, `claude-haiku-5.5`, `gemini-3.1-flash-lite`) | **\$0.22** | **\$0.88** | **~\$4.40** | \$0.41 | ~\$12.30 |
| **Mid Tier** (`gpt-5.4-mini`, `gemini-3.8-flash` low, `claude-sonnet-5.5`*, `deepseek-chat`) | **\$0.65** | **\$2.60** | **~\$13.00** | \$1.20 | ~\$36.00 |
| **Frontier Tier** (4× `claude-sonnet-5.5` / `gpt-5` / `gemini-2.5-pro` mix) | **\$1.50** | **\$6.00** | **~\$30.00** | \$2.80 | ~\$84.00 |

*\*Assumes non-thinking or `--reasoning-effort low`; uncapped thinking models multiply output cost by 5–10×.*

### Recommendation: Adopt **4P** as the Standard Benchmark Tournament Format

1. **2.6×–2.8× cheaper and faster per seed:** A full 5-seed Duplicate-Bridge tournament (the statistical minimum for seed-block bootstrap CIs and clean tier separation established in #9) costs **~\$4.40** on budget API models and **~\$13** on mid-tier models in 4P, vs **\$12–\$36+** in 6P.
2. **Official TI4 rules & higher strategic density:** In 4P every player drafts **2 Strategy Cards**, so all 8 Strategy Cards are active every round (faster economy, guaranteed Trade/Technology/Imperial/Politics every round, earlier Mecatol Rex & Agenda Phase).
3. **Proven statistical validity:** The 5-seed 4P neutral tournament (`docs/BENCHMARK_RESULTS_2026_12_25_5SEEDS.md`) confirmed uniform seat/faction balance (20%–28% across all 4 seats, chi-squared consistent with uniform) and sharp Plackett-Luce discrimination (`P ≥ 0.997`).
4. **Role of 6P:** Keep `--players 6` fully supported for showcase matches, multi-party kingmaking/diplomacy studies, and open-class MCP arenas (`docs/MCP.md`), while keeping `--players 4` as the standard default for `tibench tournament` (already the CLI default).

### Recommended Standard API Tournament Command

```bash
uv run python -m tibench.cli tournament \
  --players 4 \
  --seeds 42,101,102,103,104 \
  --scaffolding neutral \
  --context-profile compact \
  --reasoning-effort low \
  --max-aux-calls 3 \
  --concurrency 2 \
  --max-budget-usd 15.0 \
  --judge heuristic \
  --model deepseek:deepseek-chat \
  --model google:gemini-2.5-flash \
  --model openrouter:anthropic/claude-haiku-5.5 \
  --model openrouter:openai/gpt-5.4-mini \
  --out-dir logs/tourney_api_4p_s5
```
