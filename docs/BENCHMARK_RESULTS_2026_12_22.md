# TI4-Bench Local 8B Benchmark Results (2026-12-22)

Hardware: RTX 4060 Ti 8 GB (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `num_ctx=16384`, `OLLAMA_MAX_LOADED_MODELS=1`) + i7-13700KF. API spend: `\$0.00`.

## 1. 4P Duplicate-Bridge Neutral Tournament (`seed=42`, 5 matches, 5/5 verified via `--resimulate`)

- **Scaffolding:** `neutral`
- **Deal Reliability Judge:** `ollama_judge:qwen3-8b-fast` (`tibench.eval.judge:make_ollama_judge`)
- **Balance:** 5/5 rated matches completed, 0 failed, 5/5 ended via `vp_threshold_reached` (10+ VP), seat/faction balanced (`min 3, max 3` pair meetings).

| Rank | Tier | Model | PL μ±σ (Ordinal) | Match Win% (95% CI) | Avg VP | Planets | Mecatol | Techs | Rule Comp. | Deal Rel. (n) |
|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 1 | `mock:heuristic` | `39.3±7.0` (`18.25`) | 100.0% [51–100%] | 10.50 | 10.0 | 2.5 | 5.0 | 100.0% | n/a (4) |
| 2 | 1 | `Ministral-8B-Instruct-2410` (Q4_K_M) | `24.8±3.3` (`14.97`) | 25.0% [5–70%] | 5.50 | 4.0 | 1.0 | 3.2 | 76.3% | n/a (3) |
| 3 | 1 | `qwen3-8b-fast/nothink` | `24.8±3.3` (`14.97`) | 0.0% [0–49%] | 4.25 | 1.2 | 0.0 | 3.2 | 68.4% | 50% (6) |
| 4 | 2 | `qwen2.5:7b` | `18.6±4.1` (`6.41`) | 0.0% [0–49%] | 3.50 | 1.2 | 0.0 | 5.8 | 67.4% | n/a (1) |
| 5 | 2 | `Meta-Llama-3.1-8B-Instruct` (Q4_K_M) | `17.5±3.8` (`6.15`) | 0.0% [0–49%] | 3.25 | 1.5 | 0.0 | 5.0 | 61.3% | n/a (4) |

- Laplace `P(row > col)` (from `logs/overnight_tourney_4p_neutral/leaderboard.json`): `mock:heuristic` is statistically separated (`P ≥ 0.95`, tier 1 vs tier 2) **only** from `qwen2.5:7b` (`0.984`) and `Meta-Llama-3.1-8B` (`0.989`). Against `Ministral-8B` and `qwen3-8b-fast/nothink`, `P = 0.947` (`0.9466`), just below the `0.95` threshold — which is why all three share **tier 1**. Between LLMs, `Ministral-8B` & `qwen3-8b-fast` > `Meta-Llama-3.1-8B` (`P = 0.925`) and > `qwen2.5:7b` (`P = 0.871`).
- In the all-LLM rotation (`r0`, no heuristic bot), `Ministral-8B` (`barony`) won at **10 VP** (`10–7–6–4`, 1,954 events, 6 agendas).
- **Exact PL tie between `Ministral-8B` and `qwen3-8b-fast` (`24.8±3.3`, ordinal `14.97`):** Not a bug or rounding artifact. Equal final VP among non-winners counts as a tie in Plackett-Luce, and two matches ended with tied non-winners (`r3`: `heuristic` 11 VP > `qwen3 = Llama = qwen2.5` at 2 VP; `r4`: `heuristic` 10 VP > `qwen3` 4 VP > `Ministral = qwen2.5` at 3 VP, alongside `r0`: `Ministral 10 > qwen3 7 > Llama 6 > qwen2.5 4`, `r1`: `heuristic 10 > Ministral 5 > qwen3 4 > Llama 2`, `r2`: `heuristic 11 > qwen2.5 5 > Ministral 4 > Llama 3`). Because bottom-tied groups emit no Plackett-Luce stage, the resulting stage likelihood (3 stage wins each and mirrored risk sets) is exactly invariant under swapping `Ministral ↔ qwen3`, yielding identical MAP μ and Laplace σ to machine precision (`24.7984812377 ± 3.2768689898`).

## 2. Controlled Scaffolding A/B (`seed=42`, identical 4-LLM `r0` lineup: `neutral` vs `assisted`)

Both matches verified 100% via `verify-replay --resimulate` and ended by `vp_threshold_reached` (10 VP victory by `Ministral-8B` / `barony` in both).

| Metric | `neutral` (final, R9) | `assisted` (final, R9) | Delta |
|---|---:|---:|---|
| Winner (`vp_threshold_reached`) | `barony` (`Ministral-8B`, 10 VP) | `barony` (`Ministral-8B`, 10 VP) | Same #1 |
| Total events | 1,954 | 3,171 | +62% |
| Combats started | 1 | 13 | 13× |
| Total planets claimed | 10 | 27 | 2.7× |
| Accepted deals | 28 | 45 | +61% |
| Agendas resolved | 6 | 8 | +33% |
| `Ministral-8B` (`barony`) VP / RC / planets / Mecatol | 10 / 76.2% / 5 / 3 | 10 / 86.0% / 10 / 5 | +9.8 pts RC |
| `Meta-Llama-3.1-8B` (`xxcha`) VP / RC / planets | 6 / 55.0% / 5 | 7 / 62.2% / 10 | +7.2 pts RC |
| `qwen3-8b-fast` (`hacan`) VP / RC / planets | 7 / 69.5% / 0 | 6 / 76.2% / 6 | +6.7 pts RC |
| `qwen2.5:7b` (`sol`) VP / RC / planets | 4 / 59.3% / 0 | 3 / 59.9% / 1 | +0.6 pts RC |

## 3. 6P All-Star Neutral Match (`seed=2026`, 9 rounds, 1,988 events, verified via `--resimulate`)

| Rank | Faction | Model | VP | Rule Comp. | Fallbacks | Truncations | Avg Latency |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `sol` | `qwen2.5:7b` | 5 | 64.4% | 13 | 1 | 4.9 s |
| 2 | `xxcha` | `Ministral-8B` | 4 | 85.6% | 6 | 0 | 5.5 s |
| 3 | `hacan` | `qwen3-8b-fast/nothink` | 4 | 58.0% | 17 | 0 | 5.3 s |
| 4 | `jol_nar` | `qwen3-8b-fast/think` | 3 | 79.7% | 9 | 43 | 30.8 s |
| 5 | `sardakk` | `qwen3-4b-fast/think` | 2 | 73.5% | 6 | 10 | 17.3 s |
| 6 | `barony` | `Meta-Llama-3.1-8B` | 2 | 67.5% | 9 | 0 | 5.5 s |

## Operational Note (Ollama `0.40.25`)
Do not mix two different Ollama model tags that reference the same GGUF blob with different chat template modes (e.g., `hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M` with `--no-jinja` and `qwen3-8b-fast` with `--jinja`): switching directly between them reuses the running `llama-server` by blob SHA-256 and triggers HTTP 500 `tools param requires --jinja flag`. Use one alias with `/think` and `/nothink` suffixes instead (`qwen3-8b-fast/think` and `qwen3-8b-fast/nothink`).
