# Proposal / Issue: Context-Budgeted Prompt Profiles & Multi-Round Agent Memory

## Problem
Currently `ThreeBlockPromptBuilder` (`src/tibench/harness/prompt_builder.py`) uses a single fixed snapshot budget (~5.8k–9.4k BPE tokens peak in 6P):
- Only keeps the last 3 completed round summaries (`_completed_round_summaries[-3:]`).
- Only keeps the last 12 visible diplomacy messages (`visible_msgs[-12:]`).
- Drops raw event history from prior rounds (combat patterns, betrayal history, opponent builds/tech trajectories).
- Gives agents no persistent per-seat strategic memory (*scratchpad*) across turns.

Modern models support 32k–1M context (and even local 8B models reach 24k–32k on 8 GB VRAM with Flash Attention + `q4_0`/`q8_0` KV cache), so TI4's multi-round diplomacy, long-term objective planning, and alliance memory are currently under-fed.

## Proposed Design: Explicit `--context-profile` Tiers

Add an explicit, logged `--context-profile` parameter (recorded in `match_header["harness_config"]` and checked by tournament resume):

| Profile | Target Context | Contents Added Over `compact` |
|---|---|---|
| `compact` (current default) | `<= 16k` | Rules + round-start map + last 3 round summaries + current-round events + last 12 messages. |
| `extended` | `32k` | All completed round summaries (no 3-round cap) + full visible diplomacy history (all rounds) + per-faction deal/combat ledger + optional private strategic scratchpad (`<= 300` tokens persisted per faction across turns). |
| `full` | `64k+` | Everything in `extended` + full multi-round public event timeline (no summarization loss) + full rules reference appendix for cards/techs in play. |

## Benchmark Fairness Constraint (Important)
- **Within a rated tournament**, all seats should share the **same** `--context-profile` by default so ratings measure model capability under equal information (otherwise a 128k model seeing full betrayal history vs an 8k model seeing 12 messages confounds context budget with prompt design).
- **Adaptive / per-model profiles** (`--context-profile auto`, matching each model's effective context window) can be offered as an **explicit opt-in "open-class" evaluation mode** clearly flagged in the match header and leaderboard, measuring the real-world advantage of long-context models.

## Validation Plan
1. A/B test `compact` vs `extended` (with and without private scratchpad) on matched duplicate-bridge seeds (`42, 101`) using identical models (e.g. `Ministral-8B`, `qwen3-8b-fast`, `qwen2.5:7b` at `num_ctx=32768`, `KV=q4_0`).
2. Measure delta in: Avg VP, Deal Reliability (`LLMDealJudge`), Mecatol claims, combat win rate, Rule Compliance, latency, and prefix KV cache hit rate.
