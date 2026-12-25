# TI4-Bench Local 8B Benchmark Results — 5 Seeds (2026-12-25, Issue #9)

Hardware: RTX 4060 Ti 8 GB (`127.0.0.1:11435`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `num_ctx=16384`) + i7-13700KF. API spend: `\$0.00`.

## 1. 4P Duplicate-Bridge Neutral Tournament (`seeds=[42, 101, 102, 103, 104]`, 25 matches)

- **Log directory:** `logs/tourney_local_4p_neutral_5seeds/`
- **Scaffolding:** `neutral` (post-#18 engine)
- **Deal Reliability Judge:** `deterministic_heuristic_judge` (non-participating per #11, `\$0.00`)
- **Balance:** `25/25` rated matches completed, `0` failed, seat/faction balanced (`True`), `15` pair meetings per model pair (`20` seats per model).
- **Game end reasons:** `vp_threshold_reached`: `22`, `public_objectives_exhausted`: `3` (all 3 in all-LLM matches without `mock:heuristic`).

| Rank | Tier | Model | PL μ±σ (Ordinal) | Match Win% (Wilson 95% CI) | Bootstrap 95% CI (Win% / Avg VP) | Avg VP | Planets | Mecatol | Techs | Rule Comp. | Deal Rel. (n) |
|---:|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 1 | `mock:heuristic` | `42.9±6.3` (`24.16`) | 100.0% [84–100%] | 100–100% / 10.00–10.20 | 10.10 | 11.2 | 2.1 | 5.5 | 99.6% | 83% (42) |
| 2 | 2 | `Ministral-8B-Instruct-2410` (Q4_K_M) | `21.4±2.0` (`15.34`) | 10.0% [3–30%] | 0–20% / 2.85–4.55 | 3.65 | 3.4 | 1.2 | 3.9 | 77.2% | 85% (34) |
| 3 | 2 | `qwen3-8b-fast/nothink` | `21.0±2.0` (`15.08`) | 5.0% [1–24%] | 0–15% / 2.75–4.05 | 3.40 | 1.1 | 0.0 | 5.3 | 70.0% | 50% (18) |
| 4 | 2 | `Meta-Llama-3.1-8B-Instruct` (Q4_K_M) | `20.8±2.0` (`14.68`) | 10.0% [3–30%] | 0–20% / 3.35–3.85 | 3.60 | 1.4 | 0.0 | 4.8 | 62.7% | 90% (10) |
| 5 | 2 | `qwen2.5:7b` | `18.9±2.1` (`12.58`) | 0.0% [0–16%] | 0–0% / 2.55–4.20 | 3.35 | 1.1 | 0.5 | 5.8 | 68.0% | 100% (9) |

### Pairwise `P(row > column)` (Laplace)

| Model | `heuristic` | `Ministral-8B` | `qwen3-8b` | `Llama-3.1-8B` | `qwen2.5:7b` |
|---|---:|---:|---:|---:|---:|
| `mock:heuristic` | — | 0.997 | 0.998 | 0.998 | 0.999 |
| `Ministral-8B` | 0.003 | — | 0.58 | 0.62 | 0.86 |
| `qwen3-8b-fast/nothink` | 0.002 | 0.42 | — | 0.54 | 0.83 |
| `Meta-Llama-3.1-8B` | 0.002 | 0.38 | 0.46 | — | 0.80 |
| `qwen2.5:7b` | 0.001 | 0.14 | 0.17 | 0.20 | — |

### Pairwise Head-to-Head (15 shared matches per pair)

| Model | `heuristic` | `Ministral-8B` | `qwen3-8b` | `Llama-3.1-8B` | `qwen2.5:7b` |
|---|---:|---:|---:|---:|---:|
| `mock:heuristic` | — | 15.0/15 (100%) | 15.0/15 (100%) | 15.0/15 (100%) | 15.0/15 (100%) |
| `Ministral-8B` | 0.0/15 (0%) | — | 8.0/15 (53%) | 7.0/15 (47%) | 10.5/15 (70%) |
| `qwen3-8b-fast/nothink` | 0.0/15 (0%) | 7.0/15 (47%) | — | 6.5/15 (43%) | 9.0/15 (60%) |
| `Meta-Llama-3.1-8B` | 0.0/15 (0%) | 8.0/15 (53%) | 8.5/15 (57%) | — | 7.0/15 (47%) |
| `qwen2.5:7b` | 0.0/15 (0%) | 4.5/15 (30%) | 6.0/15 (40%) | 8.0/15 (53%) | — |

### Per-Faction Balance (25 matches)

| Faction | Games | Wins | Win% | Avg VP |
|---|---:|---:|---:|---:|
| `sol` | 25 | 7 | 28.0% | 5.40 |
| `xxcha` | 25 | 7 | 28.0% | 4.80 |
| `hacan` | 25 | 6 | 24.0% | 5.20 |
| `barony` | 25 | 5 | 20.0% | 3.88 |

---

## 2. Comparison: 1 Seed (2026-12-22) vs 5 Seeds (2026-12-25)

1. **`mock:heuristic` is now decisively separated in Tier 1 (`P ≥ 0.997`):** On 1 seed (2026-12-22), `mock:heuristic` only reached `P = 0.947` against `Ministral-8B` and `qwen3-8b-fast` (sharing Tier 1). By **2 seeds (10 matches)** it crossed `P = 0.981` into a solo Tier 1, and across **5 seeds (25 matches)** it won `20/20` (`15/15` H2H against every LLM, `P = 0.997–0.999`).
2. **All four local 7B–8B LLMs collapse into a single Tier 2:** On 1 seed, `Ministral-8B` and `qwen3-8b-fast` appeared ahead of `Llama-3.1-8B` (`P = 0.925`). Over 5 seeds, `Meta-Llama-3.1-8B` closed the gap (`μ = 20.76` vs `21.39` and `20.99`, beating both `8.0/15` and `8.5/15` H2H), showing the 1-seed gap was seed variance. Only `qwen2.5:7b` stayed consistently last (`0/20` wins, `μ = 18.92`, `P = 0.80–0.86` behind the 8B trio).
3. **Uncertainty shrinkage:** Mean LLM Plackett-Luce $\sigma$ fell by **43%** (`3.55` on 1 seed → `2.03` on 5 seeds), closely matching $1/\sqrt{K}$ scaling.
4. **Deal Reliability coverage:** With 5 seeds and `--judge heuristic` (non-participating per #11), every model exceeded `MIN_DEAL_RELIABILITY_SAMPLE = 5` (`n = 9–42`), eliminating all `n/a` cells from the 1-seed run.

---

## 3. Seed-by-Seed Progression & Matches Needed for `P ≥ 0.90`

### Cumulative Plackett-Luce Progression (`seeds=[42, 101, 102, 103, 104]`)

| Seeds (Matches) | Mean LLM $\sigma$ | Tiers | `heuristic > #2` | `#2 > #3` | `#3 > #4` | `#4 > #5` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 (5) | 3.55 | 2 | 0.939 | 0.660 | 0.731 | 0.652 |
| 2 (10) | 2.72 | 2 | **0.981** | 0.523 | 0.749 | 0.700 |
| 3 (15) | 2.35 | 2 | **0.992** | 0.529 | 0.548 | 0.776 |
| 4 (20) | 2.18 | 2 | **0.995** | 0.553 | 0.481 | 0.886 |
| 5 (25) | 2.03 | 2 | **0.997** | 0.581 | 0.544 | 0.796 |

### Estimated Matches Needed to Separate Neighboring Pairs (Laplace SE $\propto 1/\sqrt{M}$)

| Pair | $\Delta\mu$ (at 25 matches) | $P_{25}(A>B)$ | Est. Matches (Seeds) for $P \ge 0.90$ | Est. Matches (Seeds) for $P \ge 0.95$ |
|---|---:|---:|---:|---:|
| `heuristic` vs `Ministral-8B` | +21.54 | 0.997 | **~6 (~2 seeds)** | **~10 (~2 seeds)** |
| `Ministral-8B` vs `qwen2.5:7b` | +2.47 | 0.865 | **~34 (~7 seeds)** | **~56 (~12 seeds)** |
| `qwen3-8b` vs `qwen2.5:7b` | +2.06 | 0.833 | **~45 (~9 seeds)** | **~73 (~15 seeds)** |
| `Llama-3.1-8B` vs `qwen2.5:7b` | +1.84 | 0.796 | **~61 (~13 seeds)** | **~100 (~20 seeds)** |
| `Ministral-8B` vs `Llama-3.1-8B` | +0.63 | 0.617 | ~465 (~93 seeds) | ~765 (~153 seeds) |
| `Ministral-8B` vs `qwen3-8b` | +0.40 | 0.581 | ~988 (~198 seeds) | ~1,627 (~326 seeds) |
| `qwen3-8b` vs `Llama-3.1-8B` | +0.22 | 0.544 | ~3,347 (~670 seeds) | ~5,513 (~1,103 seeds) |

**Takeaway:** Separating a clear tier gap ($\Delta\mu \ge 2.0$ on the PL scale, e.g. 8B trio vs `qwen2.5:7b`) takes **~35–60 matches (7–12 seeds)** at `P ≥ 0.90`, whereas `Ministral-8B`, `qwen3-8b-fast/nothink`, and `Llama-3.1-8B` are effectively tied in `neutral` 4P TI4-Lite ($\Delta\mu \le 0.63$). Further local GPU seeds on these same 8B models will not separate the trio; the next high-value experiment is **#10** (introducing stronger API models to test whether any LLM beats `mock:heuristic`).
