"""Duplicate-bridge TournamentRunner with concurrency, auto-resume, budget cap, and Plackett-Luce ratings."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import logging
import math
import re
import traceback
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tibench.bots import AgentProtocol, HeuristicBot, RandomBot
from tibench.engine import GameEngine, MatchLogger, ReplayVerificationError, replay_match
from tibench.engine.map_gen import default_factions_for_count
from tibench.eval import (
    MIN_DEAL_RELIABILITY_SAMPLE,
    DealJudgeReport,
    HeuristicPromiseJudge,
    MatchAnalyticsReport,
    MatchDiplomacyReport,
    PromiseJudgeBackend,
    analyze_match,
    analyze_match_diplomacy,
    evaluate_deal_reliability,
    find_participant_judge_conflicts,
    judge_cache_identity,
    judge_model_identity,
)
from tibench.harness import (
    DEFAULT_CONTEXT_PROFILE,
    LLMAgent,
    create_adapter,
    estimate_tournament_cost,
    lookup_pricing,
    run_harness_match,
    validate_context_profile,
)
from tibench.harness.adapters import GenerationSettings
from tibench.rules.rulesets import DEFAULT_RULESET, get_ruleset, select_factions_for_seeds
from tibench.rules.types import FactionId
from tibench.tournament.ratings import SEPARATION_PROBABILITY, BatchFit, PlackettLuceModel

logger = logging.getLogger(__name__)

# Seed-block bootstrap CIs are only reported from this many rated seeds on (with 2-4 seeds the percentile
# bootstrap degenerates, e.g. "0-0%" when no resampled seed contains a win).
MIN_BOOTSTRAP_SEEDS = 5


def spec_base(spec: str) -> str:
    """Model spec without its optional ``#label`` suffix (``mock:heuristic#2`` -> ``mock:heuristic``).

    A label lets the same policy appear several times as distinct participants (A/A sanity runs); it is
    ignored when building the agent and when pricing.
    """
    return spec.split("#", 1)[0].strip()


def _wilson_ci95(wins: int, total: int) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (low, high) for a binomial win rate."""
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = wins / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _format_pairwise_prob(p: float) -> str:
    """Format P(A>B) with extra precision near the separation threshold so values like 0.9466 do not round to 0.95."""
    near_hi = abs(p - SEPARATION_PROBABILITY) <= 0.02
    near_lo = abs(p - (1.0 - SEPARATION_PROBABILITY)) <= 0.02
    if not (near_hi or near_lo):
        return f"{p:.2f}"
    r3 = round(p, 3)
    crosses_hi = (p < SEPARATION_PROBABILITY <= r3) or (p >= SEPARATION_PROBABILITY > r3)
    lo_thr = 1.0 - SEPARATION_PROBABILITY
    crosses_lo = (p <= lo_thr < r3) or (p > lo_thr >= r3)
    return f"{p:.4f}" if (crosses_hi or crosses_lo) else f"{p:.3f}"


def _chi2_sf(x: float, df: int) -> float:
    """Exact upper-tail survival function P(Chi2_df >= x) using stdlib math only."""
    if df <= 0 or x <= 0.0:
        return 1.0
    z = 0.5 * x
    log_z = math.log(z)
    if df % 2 == 1:
        total = math.erfc(math.sqrt(z))
        for k in range(df // 2):
            a = k + 0.5
            total += math.exp(a * log_z - z - math.lgamma(a + 1.0))
    else:
        total = math.exp(-z)
        for k in range(1, df // 2):
            total += math.exp(k * log_z - z - math.lgamma(k + 1.0))
    return max(0.0, min(1.0, total))


def _seat_balance_summary(
    faction_accum: dict[str, list[int]],
    seat_factions: list[FactionId],
    *,
    num_players: int | None = None,
) -> dict[str, Any]:
    """Quantify per-seat/faction win-rate uniformity vs 1/P (Wilson 95% CI + chi-squared goodness-of-fit).

    Handles both fixed-roster rulesets (`lite-1`) and larger faction pools (`lite-2`) where factions
    may appear in unequal numbers of games: each faction's expected win count is ``games_i / P``.
    """
    n_factions = len(seat_factions)
    seats_per_match = num_players if num_players is not None else n_factions
    expected_wr = 1.0 / seats_per_match if seats_per_match else 0.0
    per_seat: list[dict[str, Any]] = []
    active_pairs: list[tuple[int, int]] = []
    for seat_idx, fid in enumerate(seat_factions):
        g, w, v = faction_accum.get(fid.value, [0, 0, 0])
        wr = w / g if g else 0.0
        lo, hi = _wilson_ci95(w, g)
        if g > 0:
            active_pairs.append((g, w))
        per_seat.append({
            "seat": seat_idx,
            "faction": fid.value,
            "games": g,
            "wins": w,
            "win_rate": round(wr, 4),
            "win_rate_ci95": [round(lo, 4), round(hi, 4)],
            "avg_vp": round(v / g, 2) if g else 0.0,
            "includes_expected": lo <= expected_wr <= hi if g > 0 else True,
        })
    total_wins = sum(w for _, w in active_pairs)
    df = max(0, len(active_pairs) - 1)
    if total_wins > 0 and len(active_pairs) >= 2 and expected_wr > 0:
        chi2 = sum(((w - g * expected_wr) ** 2) / (g * expected_wr) for g, w in active_pairs)
        p_val = _chi2_sf(chi2, df)
    else:
        chi2 = 0.0
        p_val = 1.0
    return {
        "expected_win_rate": round(expected_wr, 4),
        "total_wins": total_wins,
        "chi2": round(chi2, 4),
        "df": df,
        "p_value": round(p_val, 4),
        "uniform_consistent": p_val >= 0.05,
        "seats": per_seat,
    }


@dataclass(frozen=True, slots=True)
class MatchScheduleEntry:
    match_id: str
    seed: int
    rotation_idx: int
    seat_specs: dict[FactionId, str]


@dataclass
class TournamentConfig:
    models: list[str]
    seeds: list[int] = field(default_factory=lambda: [42])
    num_players: int = 4
    max_rounds: int = 9
    ruleset: str = DEFAULT_RULESET
    duplicate_bridge: bool = True
    max_retries: int = 3
    max_aux_calls_per_turn: int = 4
    concurrency: int = 1
    resume: bool = True
    verify_resumed_hashes: bool = True
    max_budget_usd: float | None = None
    judge: PromiseJudgeBackend | None = None
    out_dir: Path = field(default_factory=lambda: Path("logs") / "tournament")
    verbose: bool = False
    # Add the mirrored (reversed-order) cyclic block so seating neighbours vary (see schedule docstring)
    mirror_seating: bool = True
    # Optional per-match cost estimate (USD) used for budget reservations; None -> pricing-table estimate
    match_cost_estimate_usd: float | None = None
    # Harness scaffolding for every LLM seat ("neutral" default | "assisted"; recorded in each match header)
    scaffolding: str = "neutral"
    # Harness context profile for every LLM seat ("compact" default | "extended"; equal across all seats)
    context_profile: str = DEFAULT_CONTEXT_PROFILE
    # Explicit generation settings for every LLM seat (None -> equal adapter defaults); recorded in the header
    generation: GenerationSettings | None = None
    # LLM-judge spend reserved per match under max_budget_usd (None -> max judge spend seen per match so far)
    judge_cost_estimate_usd: float | None = None
    # A/A sanity run: every spec is a copy (``#label``) of one policy; the report gives the rating spread
    aa_sanity: bool = False
    # Reject a judge whose underlying model also participates in the tournament unless explicitly allowed (#11)
    allow_participant_judge: bool = False


@dataclass
class ModelTournamentSummary:
    model_spec: str
    seats_played: int = 0
    wins: int = 0
    matches_played: int = 0  # distinct matches the model appeared in (a model may hold >1 seat per match)
    match_wins: int = 0  # matches won by any seat of this model
    total_vp: int = 0
    rank_sum: float = 0.0
    total_calls: int = 0
    illegal_calls: int = 0
    fallbacks: int = 0
    api_errors: int = 0
    cost_unknown_calls: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    total_cost_usd: float = 0.0
    planets_claimed_sum: int = 0
    activations_total: int = 0
    activations_productive: int = 0
    combats_total: int = 0
    combats_won: int = 0
    mecatol_rounds_sum: int = 0
    techs_researched_sum: int = 0
    action_cards_played_sum: int = 0
    messages_sent: int = 0
    transactions_proposed: int = 0
    transactions_accepted: int = 0
    promises_audited: int = 0
    promises_kept: int = 0
    initiative_sum: float = 0.0
    vp_sources: dict[str, int] = field(default_factory=dict)
    failed_matches: int = 0  # scheduled matches with this model seated that failed (exception / incomplete)
    budget_skipped_matches: int = 0  # scheduled matches with this model seated that the budget cap skipped
    bootstrap_match_win_rate_ci95: tuple[float, float] | None = None  # seed-block bootstrap (>= 5 seeds)
    bootstrap_avg_vp_ci95: tuple[float, float] | None = None
    pl_mu: float = 25.0
    pl_sigma: float = 25.0 / 3.0
    pl_ordinal: float = 0.0
    rated: bool = False  # appears in >= 1 completed match against another model (PL rating identified)
    tier: int | None = None  # statistical-tie tier (1 = best); models sharing a tier are not separable
    wins_by_reason: dict[str, int] = field(default_factory=dict)  # GAME_ENDED reason of each match won

    @property
    def win_rate(self) -> float:
        """Per-seat win rate (wins / seats)."""
        return self.wins / self.seats_played if self.seats_played else 0.0

    @property
    def match_win_rate(self) -> float:
        """Share of matches (not seats) in which one of this model's seats won."""
        return self.match_wins / self.matches_played if self.matches_played else 0.0

    @property
    def match_win_rate_ci95(self) -> tuple[float, float]:
        """Wilson 95% CI over *matches* (seats of one model inside a match are not independent trials)."""
        return _wilson_ci95(self.match_wins, self.matches_played)

    @property
    def avg_vp(self) -> float:
        return self.total_vp / self.seats_played if self.seats_played else 0.0

    @property
    def avg_rank(self) -> float:
        return self.rank_sum / self.seats_played if self.seats_played else 0.0

    @property
    def rule_compliance(self) -> float | None:
        """Legal share of model responses; ``None`` when the model never produced a response (bots, API down)."""
        return 1.0 - (self.illegal_calls / self.total_calls) if self.total_calls else None

    @property
    def cache_hit_rate(self) -> float:
        tot = self.input_tokens + self.cache_read_tokens + self.cache_write_tokens
        return self.cache_read_tokens / tot if tot else 0.0

    @property
    def vp_per_usd(self) -> float | None:
        return self.total_vp / self.total_cost_usd if self.total_cost_usd > 0 else None

    @property
    def cost_per_seat_usd(self) -> float:
        """Model spend per seat played (a model may hold several seats in one match)."""
        return self.total_cost_usd / self.seats_played if self.seats_played else 0.0

    @property
    def cost_per_match_usd(self) -> float:
        """Model spend per match the model took part in (summed over all of its seats in that match).

        Before the second audit this key held the per-*seat* cost; see ``cost_per_seat_usd`` for that.
        Both are equal whenever the model holds one seat per match.
        """
        return self.total_cost_usd / self.matches_played if self.matches_played else 0.0

    @property
    def avg_planets_claimed(self) -> float:
        return self.planets_claimed_sum / self.seats_played if self.seats_played else 0.0

    @property
    def avg_mecatol_rounds(self) -> float:
        return self.mecatol_rounds_sum / self.seats_played if self.seats_played else 0.0

    @property
    def avg_techs_researched(self) -> float:
        return self.techs_researched_sum / self.seats_played if self.seats_played else 0.0

    @property
    def avg_action_cards_played(self) -> float:
        return self.action_cards_played_sum / self.seats_played if self.seats_played else 0.0

    @property
    def tactic_efficiency(self) -> float | None:
        return self.activations_productive / self.activations_total if self.activations_total > 0 else None

    @property
    def combat_win_rate(self) -> float | None:
        return self.combats_won / self.combats_total if self.combats_total > 0 else None

    @property
    def deal_reliability(self) -> float | None:
        """Raw judge Deal Reliability (kept / audited); see ``reported_deal_reliability``."""
        return self.promises_kept / self.promises_audited if self.promises_audited > 0 else None

    @property
    def reported_deal_reliability(self) -> float | None:
        """Deal Reliability as reported: n/a (``None``) below ``MIN_DEAL_RELIABILITY_SAMPLE`` audited promises."""
        return self.deal_reliability if self.promises_audited >= MIN_DEAL_RELIABILITY_SAMPLE else None

    @property
    def avg_diplomacy_initiative(self) -> float:
        return self.initiative_sum / self.seats_played if self.seats_played else 0.0

    def to_dict(self) -> dict[str, Any]:
        ci_lo, ci_hi = self.match_win_rate_ci95
        return {
            "model_spec": self.model_spec,
            "rated": self.rated,
            "tier": self.tier,
            "seats_played": self.seats_played,
            "wins": self.wins,
            "win_rate": round(self.win_rate, 4),
            "matches_played": self.matches_played,
            "match_wins": self.match_wins,
            "match_win_rate": round(self.match_win_rate, 4),
            "match_win_rate_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
            "avg_vp": round(self.avg_vp, 2),
            "avg_rank": round(self.avg_rank, 2),
            "plackett_luce": {
                "mu": round(self.pl_mu, 3),
                "sigma": round(self.pl_sigma, 3),
                "ordinal": round(self.pl_ordinal, 3),
            },
            "rule_compliance": round(self.rule_compliance, 4) if self.rule_compliance is not None else None,
            "fallbacks": self.fallbacks,
            "api_errors": self.api_errors,
            "cost_known": self.cost_unknown_calls == 0,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "cost_per_match_usd": round(self.cost_per_match_usd, 6),
            "cost_per_seat_usd": round(self.cost_per_seat_usd, 6),
            "vp_per_usd": round(self.vp_per_usd, 2) if self.vp_per_usd is not None else None,
            "avg_planets_claimed": round(self.avg_planets_claimed, 2),
            "avg_mecatol_rounds": round(self.avg_mecatol_rounds, 2),
            "avg_techs_researched": round(self.avg_techs_researched, 2),
            "avg_action_cards_played": round(self.avg_action_cards_played, 2),
            "tactic_efficiency": round(self.tactic_efficiency, 4) if self.tactic_efficiency is not None else None,
            "combat_win_rate": round(self.combat_win_rate, 4) if self.combat_win_rate is not None else None,
            "messages_sent": self.messages_sent,
            "transactions_proposed": self.transactions_proposed,
            "transactions_accepted": self.transactions_accepted,
            "deal_reliability": (
                round(self.reported_deal_reliability, 4) if self.reported_deal_reliability is not None else None
            ),
            "deal_reliability_n": self.promises_audited,
            "diplomacy_initiative": round(self.avg_diplomacy_initiative, 4),
            "vp_sources": dict(self.vp_sources),
            "wins_by_reason": dict(sorted(self.wins_by_reason.items())),
            "failed_matches": self.failed_matches,
            "budget_skipped_matches": self.budget_skipped_matches,
            "bootstrap_match_win_rate_ci95": _round_pair(self.bootstrap_match_win_rate_ci95, 4),
            "bootstrap_avg_vp_ci95": _round_pair(self.bootstrap_avg_vp_ci95, 3),
        }


@dataclass
class TournamentReport:
    num_players: int
    seeds: list[int]
    duplicate_bridge: bool
    matches_played: int
    resumed_matches: int
    budget_stopped: bool
    total_cost_usd: float
    leaderboard: list[ModelTournamentSummary]
    match_logs: list[str]
    failed_matches: int = 0
    faction_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    head_to_head: dict[str, dict[str, dict[str, float | int]]] = field(default_factory=dict)
    failures: list[dict[str, str]] = field(default_factory=list)
    judge_name: str = "deterministic_heuristic_judge"
    judge_cost_usd: float = 0.0
    budget_skipped_matches: int = 0
    vp_discrepancies: dict[str, list[str]] = field(default_factory=dict)
    cost_known: bool = True  # False if any model call had unknown pricing (total_cost_usd is a lower bound)
    rated_matches: int = 0  # completed matches with >= 2 distinct models (all of them feed the ratings)
    incomplete_seed_blocks: list[dict[str, int]] = field(default_factory=list)  # rotation imbalance (still rated)
    rated_balance: dict[str, Any] = field(default_factory=dict)
    failed_spend_usd: float = 0.0  # spend booked for failed / budget-aborted matches (included in total_cost_usd)
    budget_aborted_matches: int = 0  # matches stopped mid-game because live spend reached the budget cap
    judge_errors: int = 0  # matches whose judge raised; scored with the deterministic heuristic judge instead
    pairwise_prob: dict[str, dict[str, float]] = field(default_factory=dict)  # P(row > column) from the PL fit
    end_reasons: dict[str, int] = field(default_factory=dict)  # GAME_ENDED reason counts over completed matches
    aa_sanity: dict[str, Any] | None = None
    scaffolding: str | None = None  # harness scaffolding mode(s) of the matches ("neutral" / "assisted")
    context_profile: str | None = None  # harness context profile ("compact" / "extended")
    ruleset: str = DEFAULT_RULESET  # closed ruleset preset (never mixed within one Plackett-Luce fit)

    @property
    def rated_models(self) -> list[ModelTournamentSummary]:
        return [m for m in self.leaderboard if m.rated]

    @property
    def unrated_models(self) -> list[ModelTournamentSummary]:
        return [m for m in self.leaderboard if not m.rated]

    def balance_summary(self) -> str:
        bal = self.rated_balance or {}
        parts = [
            f"Rated matches: {self.rated_matches}/{self.matches_played} completed "
            f"(seat/faction balanced: {bal.get('balanced', True)})"
        ]
        if self.incomplete_seed_blocks:
            parts.append(
                "Incomplete seed blocks (rated anyway; seat/faction/opponent rotation is unbalanced): "
                + ", ".join(f"seed {b['seed']} ({b['completed']}/{b['scheduled']})" for b in self.incomplete_seed_blocks)
            )
        meet = bal.get("pair_meetings") or {}
        if meet:
            parts.append(f"Pair meetings per model pair: min {min(meet.values())}, max {max(meet.values())}")
        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_players": self.num_players,
            "ruleset": self.ruleset,
            "seeds": self.seeds,
            "duplicate_bridge": self.duplicate_bridge,
            "scaffolding": self.scaffolding,
            "context_profile": self.context_profile,
            "matches_played": self.matches_played,
            "resumed_matches": self.resumed_matches,
            "failed_matches": self.failed_matches,
            "failures": list(self.failures),
            "budget_stopped": self.budget_stopped,
            "budget_skipped_matches": self.budget_skipped_matches,
            "budget_aborted_matches": self.budget_aborted_matches,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "cost_known": self.cost_known,
            "judge_name": self.judge_name,
            "judge_cost_usd": round(self.judge_cost_usd, 6),
            "judge_errors": self.judge_errors,
            "vp_discrepancies": dict(self.vp_discrepancies),
            "rated_matches": self.rated_matches,
            "incomplete_seed_blocks": list(self.incomplete_seed_blocks),
            "rated_balance": self.rated_balance,
            "failed_spend_usd": round(self.failed_spend_usd, 6),
            "end_reasons": dict(sorted(self.end_reasons.items())),
            "rating_scale": RATING_SCALE_NOTE,
            "rating_seats": RATING_SEATS_NOTE,
            "significance": {
                "separation_probability": SEPARATION_PROBABILITY,
                "pairwise_prob_row_beats_column": self.pairwise_prob,
                "tiers": {m.model_spec: m.tier for m in self.rated_models},
                "min_bootstrap_seeds": MIN_BOOTSTRAP_SEEDS,
                "min_deal_reliability_sample": MIN_DEAL_RELIABILITY_SAMPLE,
            },
            "aa_sanity": self.aa_sanity,
            # Ranked list: rated models only, in rank order. Unrated models are listed separately, unranked.
            "leaderboard": [m.to_dict() for m in self.rated_models],
            "unrated_models": [m.to_dict() for m in self.unrated_models],
            "faction_stats": self.faction_stats,
            "head_to_head": self.head_to_head,
            "match_logs": self.match_logs,
        }

    def to_markdown(self) -> str:
        lines = [
            "# TI4-Bench Tournament Leaderboard",
            "",
            f"- **Players per match:** {self.num_players}",
            f"- **Ruleset:** `{self.ruleset}`",
            f"- **Seeds:** {self.seeds}",
            f"- **Duplicate Bridge Rotation:** {self.duplicate_bridge}",
            f"- **Harness scaffolding:** `{self.scaffolding or 'neutral'}`",
            f"- **Context profile:** `{self.context_profile or DEFAULT_CONTEXT_PROFILE}`",
            f"- **Matches Completed:** {self.matches_played} (resumed: {self.resumed_matches}, failed: {self.failed_matches}, "
            f"budget-skipped: {self.budget_skipped_matches}, budget-aborted: {self.budget_aborted_matches})",
            f"- **Rated Matches:** {self.rated_matches} (every completed match with >= 2 distinct models)"
            + (
                " — unbalanced rotation, incomplete seeds: "
                + ", ".join(f"{b['seed']} ({b['completed']}/{b['scheduled']})" for b in self.incomplete_seed_blocks)
                if self.incomplete_seed_blocks
                else ""
            ),
            "- **Game end reasons:** "
            + (", ".join(f"{k}: {v}" for k, v in sorted(self.end_reasons.items())) if self.end_reasons else "—"),
            f"- **Total Spend:** ${self.total_cost_usd:.4f} models + ${self.judge_cost_usd:.4f} judge"
            + ("" if self.cost_known else " *(LOWER BOUND: some models have unknown pricing)*")
            + (
                f" *(stopped at budget cap: {self.budget_skipped_matches} skipped, "
                f"{self.budget_aborted_matches} aborted)*"
                if self.budget_stopped
                else ""
            ),
            f"- **Deal Reliability judge:** `{self.judge_name}`"
            + (f" ({self.judge_errors} match(es) fell back to the heuristic judge after a judge error)" if self.judge_errors else ""),
            "",
        ]
        rated = self.rated_models
        if not rated:
            lines.extend([
                "**No rated matches: no ranking is shown.** Every model needs at least one completed match "
                "against another model.",
                "",
            ])
        else:
            lines.extend([
                "Match Win% = share of matches won by any of the model's seats; 95% Wilson CI computed over matches.",
                "",
                f"PL rating: {RATING_SCALE_NOTE}",
                "",
                f"Tier: models sharing a tier are statistical ties (no pair separated with P(A>B) >= "
                f"{SEPARATION_PROBABILITY:.2f} from the Laplace covariance of the fit). Deal Rel. is n/a below "
                f"{MIN_DEAL_RELIABILITY_SAMPLE} audited promises (n in brackets).",
                "",
                "| Rank | Tier | Model | PL Ordinal (μ±σ) | Match Win% (95% CI) | Avg VP | Planets | Mecatol | Techs | Tactic Eff. | Rule Comp. | Cache% | Cost ($) | Deal Rel. (n) |",
                "|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for idx, m in enumerate(rated, start=1):
                rrel = m.reported_deal_reliability
                rel = f"{rrel * 100:.0f}% (n={m.promises_audited})" if rrel is not None else f"n/a (n={m.promises_audited})"
                teff = f"{m.tactic_efficiency * 100:.0f}%" if m.tactic_efficiency is not None else "—"
                lo, hi = m.match_win_rate_ci95
                ci_str = f"{m.match_win_rate * 100:.1f}% [{lo * 100:.0f}–{hi * 100:.0f}%]"
                rc = f"{m.rule_compliance * 100:.1f}%" if m.rule_compliance is not None else "—"
                lines.append(
                    f"| {idx} | {m.tier if m.tier is not None else '—'} | `{m.model_spec}` "
                    f"| {m.pl_ordinal:.2f} ({m.pl_mu:.1f}±{m.pl_sigma:.1f}) "
                    f"| {ci_str} | {m.avg_vp:.2f} | {m.avg_planets_claimed:.1f} | {m.avg_mecatol_rounds:.1f} "
                    f"| {m.avg_techs_researched:.1f} | {teff} | {rc} "
                    f"| {m.cache_hit_rate * 100:.1f}% | ${m.total_cost_usd:.4f} | {rel} |"
                )
        unrated = self.unrated_models
        if unrated:
            lines.extend([
                "",
                "**Unrated (not ranked):** "
                + ", ".join(
                    f"`{m.model_spec}` ({m.matches_played} completed matches, {m.failed_matches} failed)" for m in unrated
                ),
            ])
        if len(rated) >= 2 and self.pairwise_prob:
            keys = [m.model_spec for m in rated]
            short = _short_labels(keys)
            lines.extend([
                "",
                "## Pairwise P(row > column)",
                "",
                "Posterior probability that the row model's PL strength exceeds the column's (Laplace approximation).",
                "",
                "| Model | " + " | ".join(f"`{short[k]}`" for k in keys) + " |",
                "|---|" + "|".join("---:" for _ in keys) + "|",
            ])
            for a in keys:
                cells = [
                    "—" if a == b else _format_pairwise_prob(self.pairwise_prob.get(a, {}).get(b, 0.0)) for b in keys
                ]
                lines.append(f"| `{short[a]}` | " + " | ".join(cells) + " |")
        if self.aa_sanity:
            aa = self.aa_sanity
            lines.extend([
                "",
                "## A/A Sanity Check",
                "",
                f"All participants are copies of `{aa.get('policy')}`; any difference is noise.",
                "",
                f"- Spread of PL strength θ (max − min): **{aa.get('theta_spread', 0.0):.3f}** logit "
                f"(μ spread {aa.get('mu_spread', 0.0):.2f})",
                f"- Max pairwise P(A>B): {aa.get('max_pairwise_prob', 0.5):.3f}; "
                f"falsely separated pairs (P >= {SEPARATION_PROBABILITY:.2f}): {aa.get('false_separations', 0)}",
                f"- Tiers: {aa.get('n_tiers', 0)} (1 expected)",
                f"- Verdict: **{'PASS' if aa.get('passed') else 'FAIL'}**",
            ])
            sb = aa.get("seat_balance")
            if sb and sb.get("seats"):
                exp_pct = sb.get("expected_win_rate", 0.0) * 100
                status = "consistent with uniform" if sb.get("uniform_consistent") else "SIGNIFICANT SEAT/FACTION BIAS"
                lines.extend([
                    f"- Seat/faction win-rate uniformity vs {exp_pct:.1f}%: "
                    f"χ²({sb.get('df', 0)}) = {sb.get('chi2', 0.0):.2f}, p = {sb.get('p_value', 1.0):.4f} "
                    f"(**{status}**)",
                    "",
                    "| Seat | Faction | Games | Wins | Win% (95% CI) | Avg VP | Covers Expected? |",
                    "|---:|---|---:|---:|---|---:|---|",
                ])
                for s in sb["seats"]:
                    ci = s.get("win_rate_ci95", [0.0, 0.0])
                    cov = "yes" if s.get("includes_expected") else "**no**"
                    lines.append(
                        f"| {s['seat']} | `{s['faction']}` | {s['games']} | {s['wins']} "
                        f"| {s['win_rate'] * 100:.1f}% [{ci[0] * 100:.0f}–{ci[1] * 100:.0f}%] "
                        f"| {s['avg_vp']:.2f} | {cov} |"
                    )
        if self.head_to_head and rated:
            lines.extend([
                "",
                "## Pairwise Head-to-Head (Row beats Column)",
                "",
                "One comparison per shared match: the model with the better *mean* placement over its seats "
                "in that match wins (tie = 0.5).",
                "",
            ])
            model_keys = [m.model_spec for m in rated if m.model_spec in self.head_to_head]
            if model_keys:
                short = _short_labels(model_keys)
                lines.append("| Model | " + " | ".join(f"`{short[k]}`" for k in model_keys) + " |")
                lines.append("|---|" + "|".join("---:" for _ in model_keys) + "|")
                for a in model_keys:
                    cells = []
                    for b in model_keys:
                        if a == b:
                            cells.append("—")
                        else:
                            rec = self.head_to_head.get(a, {}).get(b)
                            if rec and rec.get("games", 0) > 0:
                                cells.append(f"{rec['wins']:.1f}/{rec['games']} ({rec['win_rate'] * 100:.0f}%)")
                            else:
                                cells.append("—")
                    lines.append(f"| `{short[a]}` | " + " | ".join(cells) + " |")
        if self.faction_stats:
            lines.extend(["", "## Per-Faction Balance", "", "| Faction | Games | Wins | Win% | Avg VP |", "|---|---:|---:|---:|---:|"])
            for fid, fs in sorted(self.faction_stats.items()):
                lines.append(
                    f"| `{fid}` | {fs['games']} | {fs['wins']} | {fs['win_rate'] * 100:.1f}% | {fs['avg_vp']:.2f} |"
                )
        if any(m.wins_by_reason for m in rated):
            lines.extend(["", "## Wins by Game-End Reason", "", "| Model | Wins by reason |", "|---|---|"])
            for m in rated:
                wr = ", ".join(f"{k}: {v}" for k, v in sorted(m.wins_by_reason.items())) or "—"
                lines.append(f"| `{m.model_spec}` | {wr} |")
        if any(m.bootstrap_match_win_rate_ci95 is not None for m in rated):
            lines.extend([
                "",
                "## Seed-Block Bootstrap 95% CI",
                "",
                f"Whole seeds resampled with replacement ({BOOTSTRAP_RESAMPLES} draws, fixed RNG seed; "
                f"needs >= {MIN_BOOTSTRAP_SEEDS} seeds).",
                "",
                "| Model | Match Win% CI | Avg VP CI |",
                "|---|---|---|",
            ])
            for m in rated:
                w, v = m.bootstrap_match_win_rate_ci95, m.bootstrap_avg_vp_ci95
                ws = f"{w[0] * 100:.0f}–{w[1] * 100:.0f}%" if w else "—"
                vs = f"{v[0]:.2f}–{v[1]:.2f}" if v else "—"
                lines.append(f"| `{m.model_spec}` | {ws} | {vs} |")
        if any(m.failed_matches or m.budget_skipped_matches for m in self.leaderboard):
            lines.extend(["", "## Failures per Model", "", "| Model | Failed | Budget-skipped |", "|---|---:|---:|"])
            for m in self.leaderboard:
                lines.append(f"| `{m.model_spec}` | {m.failed_matches} | {m.budget_skipped_matches} |")
        if self.rated_balance:
            lines.extend(["", "## Balance of Rated Matches", "", "```", self.balance_summary(), "```"])
        if self.failures:
            lines.extend(["", "## Failed Matches", "", "| Match | Error |", "|---|---|"])
            for f in self.failures:
                err = str(f.get("error", "")).replace("|", "\\|").replace("\n", " ")[:200]
                lines.append(f"| `{f.get('match_id')}` | {err} |")
        if self.vp_discrepancies:
            lines.extend(["", "## VP Accounting Discrepancies", ""])
            for mid, items in sorted(self.vp_discrepancies.items()):
                lines.append(f"- `{mid}`: " + "; ".join(items))
        lines.append("")
        return "\n".join(lines)


def _short_labels(keys: list[str]) -> dict[str, str]:
    short = {k: k.split(":")[-1].split("/")[-1][:18] for k in keys}
    if len(set(short.values())) != len(short):  # e.g. `heuristic` vs `mock:heuristic`
        short = {k: k[-24:] for k in keys}
    return short


RATING_SCALE_NOTE = (
    "μ = 25 + 4·θ where θ is the mean-zero Plackett-Luce log-strength (exact MAP, Gaussian prior); "
    "σ = 4·SE from the sum-to-zero-constrained inverse Hessian; ordinal = μ − 3σ. "
    "Not on the OpenSkill/TrueSkill scale; only differences between models are meaningful."
)
RATING_SEATS_NOTE = (
    "With fewer models than seats a model holds several seats of one match: each seat is a separate entry "
    "of the Plackett-Luce ranking sharing the model's single strength (it enters every stage's risk set "
    "once per seat and a stage won by any of its seats credits the model). Matches with a single distinct "
    "model (pure self-play) carry no signal and are not rated."
)


def _round_pair(p: tuple[float, float] | None, nd: int) -> list[float] | None:
    return [round(p[0], nd), round(p[1], nd)] if p is not None else None


def _match_fingerprint(seat_specs: dict[FactionId, str], seed: int, num_players: int, max_rounds: int) -> str:
    payload = {
        "seed": seed,
        "num_players": num_players,
        "max_rounds": max_rounds,
        "seats": {f.value: spec for f, spec in sorted(seat_specs.items(), key=lambda kv: kv[0].value)},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:8]




def _cyclic_block(models: list[str], num_players: int, step: int) -> list[tuple[str, ...]]:
    """`n` lineups where seat `i` of lineup `r` is `models[(r + step * i) % n]`."""
    n = len(models)
    return [tuple(models[(r + step * i) % n] for i in range(num_players)) for r in range(n)]


def _pair_spread(lineups: list[tuple[int, ...]], n: int) -> int:
    """max - min co-occurrence count over all unordered model pairs (distinct models per lineup)."""
    co = [[0] * n for _ in range(n)]
    for lu in lineups:
        u = sorted(set(lu))
        for x in range(len(u)):
            for y in range(x + 1, len(u)):
                co[u[x]][u[y]] += 1
    vals = [co[a][b] for a in range(n) for b in range(a + 1, n)]
    return (max(vals) - min(vals)) if vals else 0


def _ideal_pair_spread(n: int, num_players: int, n_blocks: int) -> int:
    slots = n_blocks * n * num_players * (num_players - 1) // 2
    pairs = n * (n - 1) // 2
    return 0 if pairs == 0 or slots % pairs == 0 else 1


def _search_pair_balanced(
    n: int, num_players: int, steps: list[int], *, iters: int = 60000, temps: tuple[float, float] = (20.0, 0.05)
) -> list[tuple[int, ...]] | None:
    """Deterministic local search for ``len(steps)`` seat-balanced blocks with balanced pair co-occurrence.

    Each block is an ``n x P`` array whose every column is a permutation of the ``n`` models (so every model
    holds each seat/faction exactly once per block) and whose rows have distinct models. Starting from the
    cyclic blocks with the given steps, column-swap moves are annealed to minimise
    ``10 * sum(pair_count^2) + sum((dir(a,b) - dir(b,a))^2)`` - i.e. first equalise how often each pair of
    models meets, then balance the direction of seating neighbours. The RNG seed depends only on
    ``(n, P, steps)``, so the schedule is a pure function of the model list order.
    """
    import random

    P = num_players
    grid = [[[(r + st * i) % n for i in range(P)] for r in range(n)] for st in steps]
    co = [[0] * n for _ in range(n)]
    dr = [[0] * n for _ in range(n)]
    for blk in grid:
        for row in blk:
            for x in range(P):
                for y in range(x + 1, P):
                    co[row[x]][row[y]] += 1
                    co[row[y]][row[x]] += 1
            for x in range(P - 1):
                dr[row[x]][row[x + 1]] += 1

    def row_terms(row: list[int], i: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        m = row[i]
        pairs = [(m, row[j]) for j in range(P) if j != i]
        dirs = ([(row[i - 1], m)] if i > 0 else []) + ([(m, row[i + 1])] if i < P - 1 else [])
        return pairs, dirs

    def apply(row: list[int], i: int, sign: int) -> int:
        """Add (+1) / remove (-1) seat ``i`` of ``row`` from the counters; returns the objective delta."""
        delta = 0
        pairs, dirs = row_terms(row, i)
        for a, b in pairs:
            c = co[a][b]
            delta += 10 * ((c + sign) ** 2 - c * c)
            co[a][b] += sign
            co[b][a] += sign
        for a, b in dirs:
            d = dr[a][b] - dr[b][a]
            delta += (d + sign) ** 2 - d * d
            dr[a][b] += sign
        return delta

    def snapshot() -> list[tuple[int, ...]]:
        return [tuple(row) for blk in grid for row in blk]

    rng = random.Random(f"tibench-schedule:{n}:{P}:{steps}")
    best = snapshot()
    best_spread = _pair_spread(best, n)
    ideal = _ideal_pair_spread(n, P, len(steps))
    temp0, temp1 = temps
    for it in range(iters):
        b = int(rng.random() * len(grid))
        i = int(rng.random() * P)
        r1 = int(rng.random() * n)
        r2 = int(rng.random() * n)
        if r1 == r2:
            continue
        row1, row2 = grid[b][r1], grid[b][r2]
        m1, m2 = row1[i], row2[i]
        if m2 in row1 or m1 in row2:
            continue
        d = apply(row1, i, -1) + apply(row2, i, -1)
        row1[i], row2[i] = m2, m1
        d += apply(row1, i, +1) + apply(row2, i, +1)
        temp = temp0 * (temp1 / temp0) ** (it / iters)
        if d <= 0 or rng.random() < math.exp(-d / temp):
            if d < 0 or it % 64 == 0:
                cur = snapshot()
                sp = _pair_spread(cur, n)
                if sp < best_spread and len(set(cur)) == len(cur):
                    best, best_spread = cur, sp
                    if sp <= ideal:
                        break
            continue
        # revert
        apply(row1, i, -1)
        apply(row2, i, -1)
        row1[i], row2[i] = m1, m2
        apply(row1, i, +1)
        apply(row2, i, +1)
    return best if len(set(best)) == len(best) else None


def schedule_balance(schedule: list[MatchScheduleEntry]) -> dict[int, dict[str, Any]]:
    """Per-seed balance diagnostics: seats per model and (model, faction) counts (unique model specs)."""
    out: dict[int, dict[str, Any]] = {}
    for e in schedule:
        b = out.setdefault(e.seed, {"seats": Counter(), "model_faction": Counter(), "matches": 0})
        b["matches"] += 1
        for fid, spec in e.seat_specs.items():
            b["seats"][spec] += 1
            b["model_faction"][(spec, fid.value)] += 1
    return out


def _lineups_balanced(lineups: list[tuple[str, ...]], specs: list[str], num_players: int) -> bool:
    seats = Counter(sp for lu in lineups for sp in lu)
    mf = Counter((sp, i) for lu in lineups for i, sp in enumerate(lu))
    if len({seats[sp] for sp in specs}) != 1:
        return False
    return len({mf[(sp, i)] for sp in specs for i in range(num_players)}) == 1


def build_duplicate_bridge_schedule(
    models: list[str],
    seeds: list[int],
    num_players: int,
    duplicate_bridge: bool = True,
    *,
    max_rounds: int = 9,
    mirrored: bool = True,
    ruleset: str = DEFAULT_RULESET,
) -> list[MatchScheduleEntry]:
    """Generate a deterministic, seat-balanced match schedule for every seed.

    Let ``n = len(models)`` and ``P = num_players``. With rotation (``duplicate_bridge=True``):

    - **Forward cyclic block** (``n`` matches): seat ``i`` of match ``r`` is ``models[(r + i) % n]``.
      Every seat/faction column runs through all ``n`` models exactly once, so **for every n and P**
      each model plays every faction exactly once per block and holds exactly ``P`` seats per block.
      No LCM extension is needed. When ``n < P`` a model necessarily holds several seats inside one
      match (and, if ``n`` does not divide ``P``, some models hold one more seat than others *within* a
      match), but totals per seed are exactly equal.
    - **Mirrored block** (``mirrored=True``, ``n >= 3``; another ``n`` matches): the same with
      ``models[(r - i) % n]``, i.e. reversed seating order, so every ordered neighbour pair (a seated
      right after b) also appears in the opposite direction. The block is omitted if it would repeat a
      lineup of the forward block (e.g. ``n = 2``).
    - Exact duplicate lineups (possible only when ``models`` repeats a spec) are removed when doing so
      keeps per-spec balance.

    - **Opponent balance** (``n > P``): cyclic windows make the number of times two models meet depend on
      their distance in the list (4p with n >= 6, 6p with n >= 8 left some pairs never meeting). When the
      cyclic blocks are not already as pair-balanced as the block count allows, they are replaced by a
      deterministic annealed search (:func:`_search_pair_balanced`) over arrays whose columns are
      permutations of the models, which keeps the per-block seat/faction guarantees and minimises the
      spread of pair meeting counts (typically max - min <= 1, at most 2 for n <= 16), then balances the
      direction of seating neighbours. Small pools (already balanced) keep the cyclic schedule and its
      match ids.

    Guarantees per seed: equal seats per unique model spec, equal (model, faction) counts, no duplicate
    lineups (for distinct specs), deterministic order. Matches per seed: ``n`` or ``2n``.

    Without rotation (``duplicate_bridge=False``) one fixed lineup ``models[i % n]`` is played per seed;
    this is only seat-balanced when ``n`` divides ``P``, otherwise ``ValueError`` is raised.
    """
    if not models:
        raise ValueError("Tournament requires at least 1 model spec.")
    unique_seeds = list(dict.fromkeys(seeds))
    factions_by_seed = select_factions_for_seeds(ruleset, num_players, unique_seeds)
    n_models = len(models)
    specs = list(dict.fromkeys(models))

    if not duplicate_bridge:
        if num_players % n_models != 0:
            raise ValueError(
                f"duplicate_bridge=False (--no-rotate) plays a single fixed lineup per seed, which gives every "
                f"model the same number of seats only when len(models) divides num_players "
                f"(got {n_models} models for {num_players} seats). Enable rotation or adjust the model list."
            )
        lineups: list[tuple[str, ...]] = [tuple(models[i % n_models] for i in range(num_players))]
    else:
        lineups = _cyclic_block(models, num_players, 1)
        steps = [1]
        if mirrored and n_models >= 3:
            mirror = _cyclic_block(models, num_players, -1)
            if not set(mirror) & set(lineups):
                lineups = lineups + mirror
                steps = [1, -1]
        if n_models > num_players:
            # Cyclic windows make pair meeting counts depend on list distance once n > P (e.g. 4p n>=6,
            # 6p n>=8). Replace them by a searched seat-balanced design when that is strictly more balanced.
            idx_lineups = [tuple(models.index(sp) for sp in lu) for lu in lineups] if len(specs) == n_models else []
            if idx_lineups and _pair_spread(idx_lineups, n_models) > _ideal_pair_spread(
                n_models, num_players, len(steps)
            ):
                found = _search_pair_balanced(n_models, num_players, steps)
                if found is not None and _pair_spread(found, n_models) < _pair_spread(idx_lineups, n_models):
                    lineups = [tuple(models[k] for k in lu) for lu in found]
        deduped = list(dict.fromkeys(lineups))
        if len(deduped) != len(lineups) and _lineups_balanced(deduped, specs, num_players):
            lineups = deduped

    schedule: list[MatchScheduleEntry] = []
    for seed in unique_seeds:  # a repeated seed would replay identical matches (double counting)
        factions = factions_by_seed[seed]
        for rot, lineup in enumerate(lineups):
            seat_specs = {factions[i]: lineup[i] for i in range(num_players)}
            fp = _match_fingerprint(seat_specs, seed, num_players, max_rounds)
            schedule.append(
                MatchScheduleEntry(
                    match_id=f"tourney_s{seed}_r{rot}_{num_players}p_{fp}",
                    seed=seed,
                    rotation_idx=rot,
                    seat_specs=seat_specs,
                )
            )
    return schedule


def derive_seat_seed(seed: int, rotation_idx: int, seat_idx: int) -> int:
    """Collision-free deterministic sub-seed for a seat (SHA-256 of the full (seed, rotation, seat) tuple)."""
    digest = hashlib.sha256(f"tibench-seat:{seed}:{rotation_idx}:{seat_idx}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _build_participant(
    spec: str,
    faction: FactionId,
    engine: GameEngine,
    seed: int,
    max_retries: int,
    scaffolding: str = "neutral",
    generation: GenerationSettings | None = None,
    context_profile: str = DEFAULT_CONTEXT_PROFILE,
    max_aux_calls_per_turn: int = 4,
) -> LLMAgent | AgentProtocol:
    s = spec_base(spec)
    if s == "heuristic":
        return HeuristicBot(seed=seed, name="HeuristicBot")
    if s == "random":
        return RandomBot(seed=seed, name="RandomBot")
    adapter = create_adapter(s, seed=seed, generation=generation)
    return LLMAgent(
        faction=faction,
        adapter=adapter,
        initial_state=engine.state,
        max_retries=max_retries,
        max_aux_calls_per_turn=max_aux_calls_per_turn,
        scaffolding=scaffolding,
        context_profile=context_profile,
    )


def _spec_provider_model(spec: str) -> tuple[str | None, str]:
    s = spec_base(spec)
    if s.lower() in ("heuristic", "random"):
        return "local_bot", s.lower()
    if ":" in s:
        provider, model_id = s.split(":", 1)
        provider = provider.strip().lower()
        model_id = model_id.strip()
        return provider, (f"mock-{model_id}" if provider == "mock" else model_id)
    return ("anthropic" if s.lower().startswith("claude") else None), s


def specs_with_unknown_pricing(specs: list[str]) -> list[str]:
    """Model specs whose price is not in the pricing table (their spend cannot be verified against a budget)."""
    from tibench.harness import pricing as _pricing

    fallback = getattr(_pricing, "DEFAULT_FALLBACK_PRICING", None)
    unknown: list[str] = []
    for spec in dict.fromkeys(specs):
        provider, model_id = _spec_provider_model(spec)
        if provider in ("local_bot", "ollama"):
            continue
        try:
            pr = lookup_pricing(model_id, provider=provider)
        except Exception:  # noqa: BLE001 - a raising lookup means "unknown" too
            pr = None
        if pr is None or (fallback is not None and pr is fallback):
            unknown.append(spec)
    return unknown


def estimate_match_cost_usd(entry: MatchScheduleEntry, num_players: int, max_rounds: int) -> float | None:
    """Pricing-table estimate of one match's model spend, scaled linearly by ``max_rounds / 9``."""
    try:
        lineup = [spec_base(sp) for sp in entry.seat_specs.values()]  # exactly num_players specs, in seat order
        base_calls = 160 if num_players == 4 else 145
        est = estimate_tournament_cost(
            lineup,
            num_players=num_players,
            num_seeds=1,
            duplicate_bridge=False,
            calls_per_seat=max(1, math.ceil(base_calls * max(1, max_rounds) / 9)),
        )
        return float(est.total_est_cost_usd)
    except Exception:
        logger.warning("Could not estimate cost for %s; budget falls back to serial execution", entry.match_id)
        return None


@dataclass
class _CompletedMatchRecord:
    schedule_idx: int
    entry: MatchScheduleEntry
    log_path: Path
    resumed: bool
    analytics: MatchAnalyticsReport
    diplomacy: MatchDiplomacyReport
    judge_report: DealJudgeReport


def _verify_resume_header(
    log_path: Path,
    entry: MatchScheduleEntry,
    num_players: int,
    max_rounds: int,
    *,
    ruleset: str = DEFAULT_RULESET,
    scaffolding: str | None = None,
    context_profile: str | None = None,
    generation: GenerationSettings | None = None,
) -> bool:
    """Ensure a cached log file actually matches this exact match_id, seed, player count, max_rounds,
    ruleset, scaffolding mode, context profile, and explicit generation settings."""
    with log_path.open("r", encoding="utf-8") as fh:
        first_line = fh.readline().strip()
    if not first_line:
        return False
    rec = json.loads(first_line)
    if rec.get("record_type") != "match_header":
        return False
    eng_cfg = rec.get("engine_config") if isinstance(rec.get("engine_config"), dict) else {}
    log_ruleset = str(eng_cfg.get("ruleset") or DEFAULT_RULESET)
    log_factions = eng_cfg.get("factions")
    expected_factions = [f.value for f in entry.seat_specs.keys()]
    if isinstance(log_factions, list) and log_factions != expected_factions:
        return False
    if not (
        rec.get("match_id") == entry.match_id
        and int(rec.get("seed", -1)) == entry.seed
        and int(rec.get("num_players", -1)) == num_players
        and int(rec.get("max_rounds", -1)) == max_rounds
        and log_ruleset == ruleset
    ):
        return False
    has_llm = any(spec_base(sp) not in ("heuristic", "random") for sp in entry.seat_specs.values())
    hc = rec.get("harness_config") if isinstance(rec.get("harness_config"), dict) else {}
    if scaffolding is not None and has_llm:
        if hc.get("scaffolding") != scaffolding:
            return False
    if context_profile is not None and has_llm:
        log_cp = hc.get("context_profile") or DEFAULT_CONTEXT_PROFILE
        if log_cp != context_profile:
            return False
    if generation is not None and has_llm:
        req_gen = {k: v for k, v in generation.to_dict().items() if v is not None}
        if req_gen:
            seats_hc = hc.get("seats") if isinstance(hc.get("seats"), dict) else {}
            for fid, sp in entry.seat_specs.items():
                if spec_base(sp) in ("heuristic", "random"):
                    continue
                s_hc = seats_hc.get(fid.value)
                s_gen = s_hc.get("generation") if isinstance(s_hc, dict) else None
                if not isinstance(s_gen, dict):
                    return False
                for gk, gv in req_gen.items():
                    if s_gen.get(gk) != gv:
                        return False
    return True


async def _try_load_resumed_match(
    log_path: Path,
    entry: MatchScheduleEntry,
    num_players: int,
    max_rounds: int,
    verify_hashes: bool,
    *,
    ruleset: str = DEFAULT_RULESET,
    scaffolding: str | None = None,
    context_profile: str | None = None,
    generation: GenerationSettings | None = None,
) -> MatchAnalyticsReport | None:
    """Return analytics for a completed, verified cached log, or ``None`` if the match must be (re-)run.

    Any problem with the cached log (unreadable, truncated, stale engine version that fails replay with
    ``ReplayVerificationError``/``AssertionError``/``TypeError``/pydantic errors, ...) means "re-run".
    """
    if not log_path.is_file():
        return None
    try:
        header_ok = await asyncio.to_thread(
            _verify_resume_header,
            log_path,
            entry,
            num_players,
            max_rounds,
            ruleset=ruleset,
            scaffolding=scaffolding,
            context_profile=context_profile,
            generation=generation,
        )
        if not header_ok:
            return None
        analytics = await asyncio.to_thread(analyze_match, log_path)
        if not analytics.completed:
            return None
        if verify_hashes:
            await asyncio.to_thread(replay_match, log_path, True)
        return analytics
    except Exception as exc:  # noqa: BLE001 - any replay/parse failure means the log is stale -> re-run
        kind = "replay verification" if isinstance(exc, ReplayVerificationError) else type(exc).__name__
        logger.warning("Cached log %s unusable (%s: %s); re-running match", log_path, kind, exc)
        return None


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:80] or "judge"


def _write_leaderboard_csv(path: Path, rows: list[ModelTournamentSummary]) -> None:
    fieldnames = [
        "rank", "tier", "rated", "model_spec", "seats_played", "wins", "win_rate", "matches_played", "match_wins",
        "match_win_rate", "match_win_rate_ci95_lo", "match_win_rate_ci95_hi",
        "avg_vp", "avg_rank", "pl_mu", "pl_sigma", "pl_ordinal", "rule_compliance", "fallbacks", "api_errors",
        "cache_hit_rate", "total_cost_usd", "cost_per_match_usd", "cost_per_seat_usd", "avg_planets_claimed",
        "avg_mecatol_rounds", "avg_techs_researched", "deal_reliability", "deal_reliability_n", "diplomacy_initiative",
        "failed_matches", "budget_skipped_matches",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for rank, m in enumerate(rows, start=1):
            lo, hi = m.match_win_rate_ci95
            rrel = m.reported_deal_reliability
            w.writerow(
                {
                    "rank": rank if m.rated else "",
                    "tier": m.tier if m.tier is not None else "",
                    "rated": m.rated,
                    "model_spec": m.model_spec,
                    "seats_played": m.seats_played,
                    "wins": m.wins,
                    "win_rate": round(m.win_rate, 4),
                    "matches_played": m.matches_played,
                    "match_wins": m.match_wins,
                    "match_win_rate": round(m.match_win_rate, 4),
                    "match_win_rate_ci95_lo": round(lo, 4),
                    "match_win_rate_ci95_hi": round(hi, 4),
                    "avg_vp": round(m.avg_vp, 2),
                    "avg_rank": round(m.avg_rank, 2),
                    "pl_mu": round(m.pl_mu, 3),
                    "pl_sigma": round(m.pl_sigma, 3),
                    "pl_ordinal": round(m.pl_ordinal, 3),
                    "rule_compliance": round(m.rule_compliance, 4) if m.rule_compliance is not None else "",
                    "fallbacks": m.fallbacks,
                    "api_errors": m.api_errors,
                    "cache_hit_rate": round(m.cache_hit_rate, 4),
                    "total_cost_usd": round(m.total_cost_usd, 6),
                    "cost_per_match_usd": round(m.cost_per_match_usd, 6),
                    "cost_per_seat_usd": round(m.cost_per_seat_usd, 6),
                    "avg_planets_claimed": round(m.avg_planets_claimed, 2),
                    "avg_mecatol_rounds": round(m.avg_mecatol_rounds, 2),
                    "avg_techs_researched": round(m.avg_techs_researched, 2),
                    "deal_reliability": round(rrel, 4) if rrel is not None else "",
                    "deal_reliability_n": m.promises_audited,
                    "diplomacy_initiative": round(m.avg_diplomacy_initiative, 4),
                    "failed_matches": m.failed_matches,
                    "budget_skipped_matches": m.budget_skipped_matches,
                }
            )


class _BudgetSkip(Exception):
    """Internal signal: the match was not started because it would exceed the budget cap."""


class _BudgetAbort(BaseException):  # noqa: N818 - BaseException so no broad `except Exception` swallows it
    """Internal signal raised from the match logger: live spend reached the budget cap mid-match."""


class _MeteredMatchLogger(MatchLogger):
    """MatchLogger that reports every ``llm_trace`` cost to the tournament's live budget meter."""

    def __init__(self, path: Path, on_cost: Any) -> None:
        super().__init__(path)
        self._on_cost = on_cost

    def write_llm_trace(self, trace: dict[str, Any]) -> None:
        super().write_llm_trace(trace)
        cost = trace.get("cost_usd")
        self._on_cost(float(cost) if cost else 0.0)


class _MeteredJudge:
    """Judge proxy reporting each verdict's cost to the live budget meter (cache identity unchanged)."""

    def __init__(self, inner: PromiseJudgeBackend, on_cost: Any) -> None:
        self._inner = inner
        self._on_cost = on_cost
        self.name = inner.name

    def __getattr__(self, item: str) -> Any:  # model_id, prompt_version, ... (cache identity)
        return getattr(self._inner, item)

    async def judge(self, candidate: Any) -> Any:
        verdict = await self._inner.judge(candidate)
        self._on_cost(float(getattr(verdict, "cost_usd", 0.0) or 0.0))
        return verdict


def validate_judge(judge: Any) -> None:
    """Raise ``ValueError`` unless ``judge`` is a PromiseJudgeBackend instance (``.name`` + async ``.judge``)."""
    import inspect

    if inspect.isclass(judge):
        raise ValueError(f"judge {judge!r} is a class, not an instance; instantiate it first")
    name = getattr(judge, "name", None)
    fn = getattr(judge, "judge", None)
    if not isinstance(name, str) or not name:
        raise ValueError(f"judge {judge!r} has no string `.name`")
    if fn is None or not callable(fn):
        raise ValueError(f"judge {judge!r} has no callable `.judge(candidate)`")
    if not inspect.iscoroutinefunction(fn):
        raise ValueError(f"judge {judge!r}: `.judge` must be an async method (async def judge(self, candidate))")
    try:
        inspect.signature(fn).bind(object())
    except TypeError as exc:
        raise ValueError(f"judge {judge!r}: `.judge` must accept exactly one candidate argument ({exc})") from None


def _header_field(log_path: Path, key: str) -> Any:
    try:
        with log_path.open("r", encoding="utf-8") as fh:
            rec = json.loads(fh.readline() or "{}")
    except (OSError, ValueError):
        return None
    return rec.get(key) if isinstance(rec, dict) else None


class TournamentRunner:
    """Executes multi-seed duplicate-bridge tournaments with concurrency, auto-resume, budget control, and Deal Judge.

    Budget control (``max_budget_usd`` is a hard cap on models + LLM judge):

    - *Launch*: a match starts only if ``committed + estimate + judge_reserve <= cap``, where ``committed`` is
      the booked spend of finished matches plus, for each in-flight match, the larger of its reservation and
      its live spend. The estimate is ``match_cost_estimate_usd`` (or the pricing-table estimate), raised to
      the mean actual cost of completed matches once known; ``judge_reserve`` is ``judge_cost_estimate_usd``
      (or the largest judge spend per match seen so far) when an LLM judge is configured.
    - *Live*: every ``llm_trace`` cost of a running match is metered as it is logged. When booked + live
      spend (+ judge reserve of in-flight matches) exceeds the cap, launching stops and every running match
      is aborted at its next logged call (``budget_aborted_matches``; partial spend is booked). The cap can
      therefore be exceeded by at most one model call per concurrently running match.
    - *Judge*: judge calls are metered too; once the cap is reached remaining promises get the free
      deterministic verdict (marked ``fallback_used`` so a resumed run with budget re-judges them).

    If no estimate is available, matches run one at a time under the cap.
    """

    def __init__(self, config: TournamentConfig) -> None:
        get_ruleset(config.ruleset, require_implemented=True)
        config.context_profile = validate_context_profile(config.context_profile)
        self.config = config
        self.rating_model = PlackettLuceModel()
        self._cost_hooks: dict[str, Any] = {}

    def _open_match_logger(self, entry: MatchScheduleEntry, log_path: Path) -> MatchLogger:
        """Match logger for ``entry``: metered against the live budget when a cap is active."""
        hook = self._cost_hooks.get(entry.match_id)
        return _MeteredMatchLogger(log_path, hook) if hook is not None else MatchLogger(log_path)

    async def _play_match(self, entry: MatchScheduleEntry, log_path: Path) -> float | None:
        """Run one scheduled match, writing the .jsonl log to ``log_path``.

        Returns the actual model spend in USD, or ``None`` when it is unknown (unpriced model).
        """
        cfg = self.config
        engine = GameEngine.create(
            match_id=entry.match_id,
            seed=entry.seed,
            num_players=cfg.num_players,
            factions=list(entry.seat_specs.keys()),
            max_rounds=cfg.max_rounds,
            ruleset=cfg.ruleset,
        )
        participants: dict[FactionId, LLMAgent | AgentProtocol] = {}
        for seat_i, (fid, spec) in enumerate(entry.seat_specs.items()):
            participants[fid] = _build_participant(
                spec=spec,
                faction=fid,
                engine=engine,
                seed=derive_seat_seed(entry.seed, entry.rotation_idx, seat_i),
                max_retries=cfg.max_retries,
                scaffolding=cfg.scaffolding,
                generation=cfg.generation,
                context_profile=cfg.context_profile,
                max_aux_calls_per_turn=cfg.max_aux_calls_per_turn,
            )
        with self._open_match_logger(entry, log_path) as match_logger:
            report = await run_harness_match(engine, participants, logger=match_logger)
        if getattr(report, "cost_known", True) is False or report.total_cost_usd is None:
            return None
        return float(report.total_cost_usd)

    def _judge_cache_path(self, entry: MatchScheduleEntry) -> Path | None:
        judge = self.config.judge
        if judge is None:
            return None  # Deterministic heuristic judge is free; always recompute
        ident = hashlib.sha256(judge_cache_identity(judge).encode("utf-8")).hexdigest()[:10]
        return self.config.out_dir / "judge_cache" / f"{entry.match_id}.{_safe_name(judge.name)}.{ident}.json"

    async def run(self) -> TournamentReport:
        cfg = self.config
        if cfg.judge is not None:
            validate_judge(cfg.judge)  # fail before any match is played, not after
            conflicts = find_participant_judge_conflicts(cfg.judge, cfg.models)
            if conflicts:
                j_id = judge_model_identity(cfg.judge) or getattr(cfg.judge, "name", "judge")
                if not cfg.allow_participant_judge:
                    raise ValueError(
                        f"Deal Reliability judge model '{j_id}' is also a tournament participant "
                        f"({conflicts}). Use a non-participating judge (e.g. '--judge heuristic', "
                        f"'--judge ollama:<other-model>', or a separate API model), or pass "
                        f"--allow-participant-judge / allow_participant_judge=True to override."
                    )
                logger.warning(
                    "Deal Reliability judge '%s' overlaps with tournament participant(s) %s "
                    "(allowed via allow_participant_judge=True); Deal Reliability may be self-judged.",
                    j_id,
                    conflicts,
                )
        seeds = list(dict.fromkeys(cfg.seeds))
        if len(seeds) != len(cfg.seeds):
            dupes = sorted({s for s in cfg.seeds if cfg.seeds.count(s) > 1})
            logger.warning("Duplicate seeds %s ignored (each seed is played once): %s", dupes, seeds)
        if cfg.aa_sanity:
            bases = {spec_base(m) for m in cfg.models}
            if len(bases) != 1 or len(set(cfg.models)) < 2:
                raise ValueError(
                    "aa_sanity needs >= 2 distinct labelled copies of ONE policy (e.g. mock:heuristic#1, "
                    f"mock:heuristic#2), got {cfg.models}"
                )
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        schedule = build_duplicate_bridge_schedule(
            models=cfg.models,
            seeds=seeds,
            num_players=cfg.num_players,
            duplicate_bridge=cfg.duplicate_bridge,
            max_rounds=cfg.max_rounds,
            mirrored=cfg.mirror_seating,
            ruleset=cfg.ruleset,
        )

        summaries: dict[str, ModelTournamentSummary] = {
            spec: ModelTournamentSummary(model_spec=spec) for spec in dict.fromkeys(cfg.models)
        }

        if cfg.max_budget_usd is not None and cfg.match_cost_estimate_usd is None:
            unpriced = specs_with_unknown_pricing(cfg.models)
            if unpriced:
                raise ValueError(
                    f"max_budget_usd is set but these models have unknown pricing, so spend cannot be verified: "
                    f"{unpriced}. Register their pricing (tibench.harness.register_model_pricing), pass "
                    f"match_cost_estimate_usd / --match-cost-estimate-usd, or drop the budget cap."
                )

        cap = cfg.max_budget_usd
        cond = asyncio.Condition()
        cost_unverifiable = False
        spent_usd = 0.0  # booked spend of finished matches (models + judge)
        judge_cost_usd = 0.0
        failed_spend_usd = 0.0  # spend booked for matches that crashed / did not complete / were aborted
        live_usd: dict[str, float] = {}  # in-flight match -> live (metered) spend so far
        reservations: dict[str, float] = {}  # in-flight match -> reserved estimate (match + judge)
        in_flight = 0
        budget_stopped = False
        stop_launching = False
        actual_costs: list[float] = []  # actual model spend of completed matches (adaptive estimate)
        judge_costs: list[float] = []  # judge spend per judged match (judge reservation)
        judge_errors = 0
        skipped_entries: list[tuple[int, MatchScheduleEntry]] = []
        aborted_entries: list[tuple[int, MatchScheduleEntry]] = []
        sem = asyncio.Semaphore(max(1, cfg.concurrency))

        def _judge_reserve() -> float:
            if cfg.judge is None or cap is None:
                return 0.0
            if cfg.judge_cost_estimate_usd is not None:
                return max(0.0, float(cfg.judge_cost_estimate_usd))
            return max(judge_costs, default=0.0)

        def _est(entry: MatchScheduleEntry) -> float | None:
            if cfg.match_cost_estimate_usd is not None:
                est: float | None = max(0.0, float(cfg.match_cost_estimate_usd))
            else:
                est = estimate_match_cost_usd(entry, cfg.num_players, cfg.max_rounds)
            if est is not None and actual_costs:
                est = max(est, sum(actual_costs) / len(actual_costs))
            return est

        def _committed() -> float:
            return spent_usd + sum(max(reservations.get(m, 0.0), live) for m, live in live_usd.items())

        def _live_total() -> float:
            return spent_usd + sum(live_usd.values())

        def _over_cap() -> bool:
            nonlocal budget_stopped
            if cap is not None and _live_total() >= cap - 1e-12:
                budget_stopped = True
                return True
            return False

        def _make_cost_hook(match_id: str, *, abort: bool) -> Any:
            def _hook(cost: float) -> None:
                nonlocal budget_stopped, stop_launching
                live_usd[match_id] = live_usd.get(match_id, 0.0) + cost
                if cap is None:
                    return
                in_flight_matches = sum(1 for k in live_usd if not k.startswith("judge:"))
                reserve = _judge_reserve() * in_flight_matches
                if _live_total() + reserve > cap + 1e-12:
                    if not stop_launching:
                        logger.error(
                            "Live spend $%.4f (+ $%.4f judge reserve) reached the $%.4f budget cap: "
                            "no new matches; aborting running matches.", _live_total(), reserve, cap,
                        )
                    stop_launching = True
                    budget_stopped = True
                    if abort:
                        raise _BudgetAbort(match_id)
            return _hook

        async def _reserve(entry: MatchScheduleEntry) -> float:
            """Block until the match fits in the budget; returns the reserved amount or raises _BudgetSkip."""
            nonlocal in_flight, budget_stopped
            if cap is not None and (cost_unverifiable or stop_launching):
                budget_stopped = True
                raise _BudgetSkip(entry.match_id)
            est = _est(entry) if cap is not None else 0.0
            async with cond:
                while True:
                    if cap is not None and stop_launching:
                        budget_stopped = True
                        raise _BudgetSkip(entry.match_id)
                    if cap is None:
                        fits = True
                    elif est is None:
                        # Unknown cost: be conservative and only run while nothing else is in flight
                        fits = in_flight == 0 and spent_usd + _judge_reserve() < cap
                    else:
                        fits = _committed() + est + _judge_reserve() <= cap + 1e-12
                    if fits:
                        amount = (est or 0.0) + _judge_reserve()
                        reservations[entry.match_id] = amount
                        live_usd[entry.match_id] = 0.0
                        in_flight += 1
                        return amount
                    if in_flight == 0:
                        budget_stopped = True
                        raise _BudgetSkip(entry.match_id)
                    await cond.wait()  # in-flight matches may finish cheaper than reserved

        async def _release(match_id: str, actual: float | None, judge_actual: float) -> None:
            nonlocal in_flight, spent_usd, judge_cost_usd, cost_unverifiable
            async with cond:
                reserved = reservations.pop(match_id, 0.0)
                live = live_usd.pop(match_id, 0.0)
                if actual is None:
                    # Unknown spend: count the larger of reservation / live as spent and stop under a cap
                    actual = max(reserved, live - judge_actual)
                    if cap is not None and not cost_unverifiable:
                        cost_unverifiable = True
                        logger.error(
                            "A match reported unknown cost; budget cap can no longer be verified - "
                            "no further matches will be started."
                        )
                in_flight -= 1
                spent_usd += actual + judge_actual
                judge_cost_usd += judge_actual
                cond.notify_all()

        async def _judge(entry: MatchScheduleEntry, log_path: Path, match_key: str | None) -> DealJudgeReport:
            """Judge a match; a judge exception never fails a played match (heuristic judge fallback)."""
            nonlocal judge_errors
            judge: PromiseJudgeBackend | None = cfg.judge
            if judge is not None and cap is not None and match_key is not None:
                judge = _MeteredJudge(judge, _make_cost_hook(match_key, abort=False))  # type: ignore[assignment]
            try:
                return await evaluate_deal_reliability(
                    log_path,
                    judge,
                    cache_path=self._judge_cache_path(entry),
                    should_stop=_over_cap if cap is not None else None,
                )
            except Exception:  # noqa: BLE001 - judge bug / outage: keep the match, score with the heuristic
                judge_errors += 1
                logger.exception("Judge failed on %s; using the deterministic heuristic judge", entry.match_id)
                return await evaluate_deal_reliability(log_path, HeuristicPromiseJudge())

        async def _verify_cached(idx: int, entry: MatchScheduleEntry) -> MatchAnalyticsReport | None:
            if not cfg.resume:
                return None
            log_path = cfg.out_dir / f"{entry.match_id}.jsonl"
            return await _try_load_resumed_match(
                log_path,
                entry,
                cfg.num_players,
                cfg.max_rounds,
                cfg.verify_resumed_hashes,
                ruleset=cfg.ruleset,
                scaffolding=cfg.scaffolding,
                context_profile=cfg.context_profile,
                generation=cfg.generation,
            )

        async def _judge_cached(
            idx: int, entry: MatchScheduleEntry, cached: MatchAnalyticsReport
        ) -> _CompletedMatchRecord:
            """Judge a resumed match under the same concurrency limit and budget cap as fresh matches."""
            nonlocal spent_usd, judge_cost_usd
            log_path = cfg.out_dir / f"{entry.match_id}.jsonl"
            key = f"judge:{entry.match_id}"
            async with sem:
                async with cond:
                    live_usd[key] = 0.0
                try:
                    judge_report = await _judge(entry, log_path, key)
                finally:
                    async with cond:
                        live_usd.pop(key, None)
                async with cond:
                    paid = judge_report.cost_usd + judge_report.cached_cost_usd
                    spent_usd += paid
                    judge_cost_usd += paid
                    if cfg.judge is not None:
                        judge_costs.append(judge_report.cost_usd)
                    cond.notify_all()
            return _CompletedMatchRecord(
                schedule_idx=idx,
                entry=entry,
                log_path=log_path,
                resumed=True,
                analytics=cached,
                diplomacy=await asyncio.to_thread(analyze_match_diplomacy, log_path),
                judge_report=judge_report,
            )

        async def _run_fresh(idx: int, entry: MatchScheduleEntry) -> _CompletedMatchRecord | None:
            nonlocal failed_spend_usd
            log_path = cfg.out_dir / f"{entry.match_id}.jsonl"
            async with sem:
                try:
                    reserved = await _reserve(entry)
                except _BudgetSkip:
                    skipped_entries.append((idx, entry))
                    return None
                if cap is not None:
                    self._cost_hooks[entry.match_id] = _make_cost_hook(entry.match_id, abort=True)
                actual: float | None = 0.0
                judge_actual = 0.0
                played = False
                completed = False
                aborted = False
                try:
                    try:
                        actual = await self._play_match(entry, log_path)
                    except _BudgetAbort:
                        aborted = True
                        aborted_entries.append((idx, entry))
                        return None
                    finally:
                        self._cost_hooks.pop(entry.match_id, None)
                    played = True
                    if actual is not None:
                        actual_costs.append(actual)
                    analytics = await asyncio.to_thread(analyze_match, log_path)
                    if not analytics.completed:
                        raise IncompleteMatchError(
                            f"{entry.match_id} ended without GAME_ENDED "
                            f"(round {analytics.rounds_played}, {analytics.total_events} events)"
                        )
                    diplomacy = await asyncio.to_thread(analyze_match_diplomacy, log_path)
                    judge_report = await _judge(entry, log_path, entry.match_id)
                    judge_actual = judge_report.cost_usd
                    if cfg.judge is not None:
                        judge_costs.append(judge_actual)
                    completed = True
                finally:
                    if not played:
                        # Crash / abort before a cost was reported: the provider may already have billed calls.
                        # Book the largest of the live meter, the spend in the partial log and (crash only)
                        # the reservation.
                        partial = await asyncio.to_thread(_partial_log_cost_usd, log_path)
                        live = live_usd.get(entry.match_id, 0.0)
                        actual = max(partial, live) if aborted else max(reserved - _judge_reserve(), partial, live)
                    if not completed:
                        failed_spend_usd += actual if actual is not None else reserved
                    await _release(entry.match_id, actual, judge_actual)
            if cfg.verbose:
                print(
                    f"  [MATCH {idx + 1}/{len(schedule)}] {entry.match_id} | winner={analytics.winner} "
                    f"({analytics.end_reason}) | R{analytics.rounds_played} | ev={analytics.total_events}",
                    flush=True,
                )
            return _CompletedMatchRecord(
                schedule_idx=idx,
                entry=entry,
                log_path=log_path,
                resumed=False,
                analytics=analytics,
                diplomacy=diplomacy,
                judge_report=judge_report,
            )

        failures: list[dict[str, str]] = []

        def _record_failure(idx: int, entry: MatchScheduleEntry, exc: BaseException) -> None:
            tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            logger.error("Match %s failed:\n%s", entry.match_id, tb)
            failures.append(
                {
                    "match_id": entry.match_id,
                    "schedule_idx": str(idx),
                    "seed": str(entry.seed),
                    "models": ",".join(sorted(set(entry.seat_specs.values()))),
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": tb,
                }
            )

        async def _gather(
            fn: Any, items: list[tuple[Any, ...]]
        ) -> list[tuple[int, MatchScheduleEntry, Any]]:
            if cfg.concurrency <= 1:
                out: list[tuple[int, MatchScheduleEntry, Any]] = []
                for item in items:
                    try:
                        out.append((item[0], item[1], await fn(*item)))
                    except Exception as exc:  # noqa: BLE001
                        out.append((item[0], item[1], exc))
                return out
            res = await asyncio.gather(*(fn(*item) for item in items), return_exceptions=True)
            return [(item[0], item[1], r) for item, r in zip(items, res, strict=True)]

        def _is_fatal(res: Any) -> bool:
            return isinstance(res, BaseException) and not isinstance(res, Exception)

        # Phase 1a: verify cached logs and book their model spend before any new reservation
        raw_results: list[_CompletedMatchRecord] = []
        pending: list[tuple[int, MatchScheduleEntry]] = []
        cached_ok: list[tuple[int, MatchScheduleEntry, MatchAnalyticsReport]] = []
        for idx, entry, res in await _gather(_verify_cached, list(enumerate(schedule))):
            if _is_fatal(res):
                raise res
            if isinstance(res, BaseException) or res is None:
                pending.append((idx, entry))  # unusable cache -> re-run
            else:
                cached_ok.append((idx, entry, res))
                spent_usd += sum(p.cost_usd for p in res.per_player.values())
        # Phase 1b: judge resumed matches (semaphore + live budget like fresh matches)
        for idx, entry, res in await _gather(_judge_cached, cached_ok):
            if _is_fatal(res):
                raise res
            if isinstance(res, _BudgetSkip):
                skipped_entries.append((idx, entry))
            elif isinstance(res, BaseException):
                _record_failure(idx, entry, res)
            else:
                raw_results.append(res)
        # Phase 2: run remaining matches under concurrency + budget reservations. Any exception raised by
        # the match (engine bug, adapter/infrastructure abort, incomplete game, analytics) is a failure.
        for idx, entry, res in await _gather(_run_fresh, pending):
            if _is_fatal(res):
                raise res  # KeyboardInterrupt / CancelledError propagate
            if isinstance(res, BaseException):
                _record_failure(idx, entry, res)
            elif res is not None:
                raw_results.append(res)
        failed_matches = len(failures)
        failures.sort(key=lambda f: int(f["schedule_idx"]))
        skipped_entries.sort(key=lambda t: t[0])
        aborted_entries.sort(key=lambda t: t[0])

        errors_path = cfg.out_dir / "errors.jsonl"
        if failures:
            with errors_path.open("w", encoding="utf-8") as fh:
                for f in failures:
                    fh.write(json.dumps(f) + "\n")
        elif errors_path.exists():
            errors_path.unlink()

        # Per-model failure / skip visibility (every model seated in the failed, skipped or aborted match)
        failed_by_model: Counter[str] = Counter()
        for f in failures:
            for spec in f["models"].split(","):
                failed_by_model[spec] += 1
        skipped_by_model: Counter[str] = Counter()
        for _idx, entry in skipped_entries + aborted_entries:
            for spec in set(entry.seat_specs.values()):
                skipped_by_model[spec] += 1

        # Every completed match with >= 2 distinct models is rated. Seeds whose block did not fully complete
        # (failure / budget) unbalance the seat/faction/opponent rotation: they are reported, not dropped
        # (dropping them made one failing adapter zero out the whole leaderboard).
        completed_records = sorted(raw_results, key=lambda r: r.schedule_idx)
        rated_records = [r for r in completed_records if len(set(r.entry.seat_specs.values())) >= 2]
        per_seed_expected = Counter(e.seed for e in schedule)
        per_seed_done = Counter(r.entry.seed for r in completed_records)
        incomplete_blocks = [
            {"seed": s, "completed": per_seed_done[s], "scheduled": per_seed_expected[s]}
            for s in seeds
            if per_seed_done[s] != per_seed_expected[s]
        ]
        if incomplete_blocks:
            logger.warning(
                "%d incomplete seed block(s): ratings use every completed match but the rotation is unbalanced: %s",
                len(incomplete_blocks), incomplete_blocks,
            )

        match_logs: list[str] = [str(r.log_path) for r in completed_records]
        resumed_count = sum(1 for r in completed_records if r.resumed)
        faction_accum: dict[str, list[int]] = {}  # fid -> [games, wins, vp_sum]
        all_pl_matches: list[list[tuple[str, int]]] = []
        vp_discrepancies: dict[str, list[str]] = {}
        end_reasons: Counter[str] = Counter()
        scaffolding_modes: set[str] = set()
        seen_context_profiles: set[str] = set()
        seen_rulesets: set[str] = set()
        # seed -> spec -> [match_wins, matches, vp_sum, seats] (for the seed-block bootstrap)
        per_seed_stats: dict[int, dict[str, list[float]]] = {}

        for rec in completed_records:
            if rec.analytics.vp_discrepancies:
                vp_discrepancies[rec.entry.match_id] = list(rec.analytics.vp_discrepancies)
            end_reasons[rec.analytics.end_reason or "unknown"] += 1
            ecfg = _header_field(rec.log_path, "engine_config")
            log_rs = str(ecfg.get("ruleset") or DEFAULT_RULESET) if isinstance(ecfg, dict) else DEFAULT_RULESET
            seen_rulesets.add(log_rs)
            hcfg = _header_field(rec.log_path, "harness_config")
            mode = hcfg.get("scaffolding") if isinstance(hcfg, dict) else _header_field(rec.log_path, "scaffolding")
            if isinstance(mode, str) and mode:
                scaffolding_modes.add(mode)
            cp = hcfg.get("context_profile") if isinstance(hcfg, dict) else None
            if isinstance(cp, str) and cp:
                seen_context_profiles.add(cp)

        if len(seen_rulesets) > 1:
            raise ValueError(
                f"Cannot fit Plackett-Luce ratings across mixed rulesets: {sorted(seen_rulesets)}"
            )
        if len(seen_context_profiles) > 1 or "mixed" in seen_context_profiles:
            raise ValueError(
                f"Cannot fit Plackett-Luce ratings across mixed context profiles: {sorted(seen_context_profiles)}"
            )

        for rec in rated_records:
            # Tally judge verdicts per faction for unified Deal Reliability
            judge_counts: dict[str, list[int]] = {}
            for v in rec.judge_report.verdicts:
                if v.verdict in ("kept", "broken"):
                    jc = judge_counts.setdefault(v.promiser, [0, 0])
                    jc[1] += 1
                    if v.verdict == "kept":
                        jc[0] += 1

            # Effective ranks for Plackett-Luce: GAME_ENDED final_rankings carry the engine's full tie-break
            # chain; the winner is alone at rank 1, other seats with equal VP share a rank.
            winner = rec.analytics.winner
            pl_input: list[tuple[str, int]] = []
            prev_vp: int | None = None
            prev_fid: str | None = None
            eff_rank = 1
            specs_in_match: set[str] = set()
            seed_stats = per_seed_stats.setdefault(rec.entry.seed, {})
            for rank_pos, fid_str in enumerate(rec.analytics.final_rankings, start=1):
                fid = FactionId(fid_str)
                spec = rec.entry.seat_specs[fid]
                prof = rec.analytics.per_player.get(fid_str)
                cur_vp = prof.vp_final if prof is not None else 0
                tied = (
                    prev_fid is not None
                    and cur_vp == prev_vp
                    and prev_fid != winner
                    and fid_str != winner
                )
                if not tied:
                    eff_rank = rank_pos
                prev_vp, prev_fid = cur_vp, fid_str

                pl_input.append((spec, eff_rank))
                ms = summaries.setdefault(spec, ModelTournamentSummary(model_spec=spec))
                ms.seats_played += 1
                is_win = fid_str == winner
                st = seed_stats.setdefault(spec, [0.0, 0.0, 0.0, 0.0])
                st[2] += cur_vp
                st[3] += 1
                if spec not in specs_in_match:
                    specs_in_match.add(spec)
                    ms.matches_played += 1
                    st[1] += 1
                if is_win:
                    ms.wins += 1
                    ms.match_wins += 1
                    st[0] += 1
                    reason = rec.analytics.end_reason or "unknown"
                    ms.wins_by_reason[reason] = ms.wins_by_reason.get(reason, 0) + 1

                fa = faction_accum.setdefault(fid_str, [0, 0, 0])
                fa[0] += 1
                fa[1] += 1 if is_win else 0
                fa[2] += cur_vp

                if prof is not None:
                    ms.total_vp += prof.vp_final
                    ms.rank_sum += rank_pos
                    ms.total_calls += prof.compliance_samples  # legal+illegal game actions (harness definition)
                    ms.illegal_calls += prof.illegal_attempts
                    ms.fallbacks += prof.fallbacks_used
                    ms.api_errors += getattr(prof, "api_errors", 0) or 0
                    ms.cost_unknown_calls += getattr(prof, "cost_unknown_calls", 0) or 0
                    ms.input_tokens += prof.input_tokens
                    ms.cache_read_tokens += prof.cache_read_tokens
                    ms.cache_write_tokens += prof.cache_write_tokens
                    ms.output_tokens += prof.output_tokens
                    ms.total_cost_usd += prof.cost_usd
                    ms.planets_claimed_sum += prof.planets_claimed
                    ms.activations_total += prof.activations_total
                    ms.activations_productive += prof.activations_productive
                    ms.combats_total += prof.combats_initiated + prof.combats_defended
                    ms.combats_won += prof.combats_won
                    ms.mecatol_rounds_sum += prof.mecatol_control_rounds
                    ms.techs_researched_sum += prof.techs_researched
                    ms.action_cards_played_sum += prof.action_cards_played
                    for src_k, src_v in prof.vp_sources.items():
                        ms.vp_sources[src_k] = ms.vp_sources.get(src_k, 0) + src_v

                jc_f = judge_counts.get(fid_str)
                dm = rec.diplomacy.per_player.get(fid_str)
                if dm is not None:
                    ms.messages_sent += dm.messages_sent
                    ms.transactions_proposed += dm.transactions_proposed
                    ms.transactions_accepted += dm.transactions_accepted
                    ms.initiative_sum += dm.initiative_score()

                if jc_f:
                    ms.promises_kept += jc_f[0]
                    ms.promises_audited += jc_f[1]

            all_pl_matches.append(pl_input)

        for spec, ms in summaries.items():
            ms.failed_matches = failed_by_model.get(spec, 0)
            ms.budget_skipped_matches = skipped_by_model.get(spec, 0)
        _seed_block_bootstrap(summaries, per_seed_stats)

        # Fit order-invariant exact-MAP Plackett-Luce ratings across all rated matches
        fit: BatchFit = PlackettLuceModel.fit(all_pl_matches)
        self.rating_model.ratings.update(fit.ratings)
        for spec, ms in summaries.items():
            r = self.rating_model.get_rating(spec)
            ms.pl_mu = r.mu
            ms.pl_sigma = r.sigma
            ms.pl_ordinal = r.ordinal
            ms.rated = fit.is_rated(spec)

        rated_sorted = sorted(
            (m for m in summaries.values() if m.rated),
            key=lambda m: (m.pl_ordinal, m.win_rate, m.avg_vp),
            reverse=True,
        )
        unrated_sorted = [m for m in summaries.values() if not m.rated]
        tiers = fit.tiers([m.model_spec for m in rated_sorted])
        for m in rated_sorted:
            m.tier = tiers.get(m.model_spec)
        ordered = rated_sorted + unrated_sorted
        pairwise = fit.pairwise([m.model_spec for m in rated_sorted])

        aa_report: dict[str, Any] | None = None
        if cfg.aa_sanity:
            thetas = [fit.theta[fit.models.index(m.model_spec)] for m in rated_sorted]
            probs = [p for row in pairwise.values() for p in row.values()]
            false_sep = sum(1 for p in probs if p >= SEPARATION_PROBABILITY)
            rs_factions = list(get_ruleset(cfg.ruleset, require_implemented=False).factions)
            played_factions = [f for f in rs_factions if f.value in faction_accum] or default_factions_for_count(cfg.num_players)
            seat_balance = _seat_balance_summary(faction_accum, played_factions, num_players=cfg.num_players)
            aa_report = {
                "policy": spec_base(cfg.models[0]),
                "copies": len(summaries),
                "rated_copies": len(rated_sorted),
                "theta_spread": round(max(thetas) - min(thetas), 4) if thetas else 0.0,
                "mu_spread": round((max(thetas) - min(thetas)) * fit.scale, 3) if thetas else 0.0,
                "max_pairwise_prob": round(max(probs), 4) if probs else 0.5,
                "false_separations": false_sep,
                "n_tiers": len(set(tiers.values())),
                "passed": false_sep == 0 and len(rated_sorted) >= 2,
                "seat_balance": seat_balance,
            }

        expected_f_wr = round(1.0 / cfg.num_players, 4) if cfg.num_players else 0.0
        faction_stats = {
            fid: {
                "games": g,
                "wins": w,
                "win_rate": round(w / g, 4) if g else 0.0,
                "win_rate_ci95": [round(lo, 4), round(hi, 4)],
                "expected_win_rate": expected_f_wr,
                "avg_vp": round(v / g, 2) if g else 0.0,
            }
            for fid, (g, w, v) in sorted(faction_accum.items())
            for lo, hi in (_wilson_ci95(w, g),)
        }
        head_to_head = compute_head_to_head(all_pl_matches)
        rated_balance = _balance_report([r.entry for r in rated_records])

        all_model_spend = sum(
            p.cost_usd for r in completed_records for p in r.analytics.per_player.values()
        )
        cost_known = all(
            p.cost_unknown_calls == 0 for r in completed_records for p in r.analytics.per_player.values()
        )
        scaffolding = ",".join(sorted(scaffolding_modes)) or getattr(cfg, "scaffolding", None)
        context_profile = next(iter(seen_context_profiles)) if seen_context_profiles else cfg.context_profile
        t_report = TournamentReport(
            num_players=cfg.num_players,
            seeds=seeds,
            duplicate_bridge=cfg.duplicate_bridge,
            matches_played=len(completed_records),
            resumed_matches=resumed_count,
            failed_matches=failed_matches,
            budget_stopped=budget_stopped,
            total_cost_usd=all_model_spend + failed_spend_usd,
            leaderboard=ordered,
            match_logs=match_logs,
            faction_stats=faction_stats,
            head_to_head=head_to_head,
            failures=[{k: v for k, v in f.items() if k != "traceback"} for f in failures],
            judge_name=cfg.judge.name if cfg.judge is not None else "deterministic_heuristic_judge",
            judge_cost_usd=judge_cost_usd,
            budget_skipped_matches=len(skipped_entries),
            vp_discrepancies=vp_discrepancies,
            cost_known=cost_known,
            rated_matches=len(rated_records),
            incomplete_seed_blocks=incomplete_blocks,
            rated_balance=rated_balance,
            failed_spend_usd=failed_spend_usd,
            budget_aborted_matches=len(aborted_entries),
            judge_errors=judge_errors,
            pairwise_prob=pairwise,
            end_reasons=dict(end_reasons),
            aa_sanity=aa_report,
            scaffolding=scaffolding if isinstance(scaffolding, str) else None,
            context_profile=context_profile,
            ruleset=next(iter(seen_rulesets)) if seen_rulesets else cfg.ruleset,
        )
        if cfg.verbose:
            print(t_report.balance_summary(), flush=True)

        (cfg.out_dir / "leaderboard.json").write_text(
            json.dumps(t_report.to_dict(), indent=2), encoding="utf-8"
        )
        (cfg.out_dir / "leaderboard.md").write_text(t_report.to_markdown(), encoding="utf-8")
        _write_leaderboard_csv(cfg.out_dir / "leaderboard.csv", ordered)
        return t_report


class IncompleteMatchError(RuntimeError):
    """A freshly played match log has no GAME_ENDED event (treated as a failure, like on resume)."""


def _partial_log_cost_usd(log_path: Path) -> float:
    """Sum of ``cost_usd`` over the llm_trace records of a (possibly partial) match log; 0.0 if unreadable."""
    total = 0.0
    try:
        with log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if '"llm_trace"' not in line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # torn last line of a crashed writer
                if rec.get("record_type") == "llm_trace":
                    total += float(rec.get("cost_usd") or 0.0)
    except OSError:
        return 0.0
    return total


BOOTSTRAP_RESAMPLES = 2000
_BOOTSTRAP_SEED = 20240611


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _seed_block_bootstrap(
    summaries: dict[str, ModelTournamentSummary], per_seed_stats: dict[int, dict[str, list[float]]]
) -> None:
    """Seed-block bootstrap 95% CIs for match win% and avg VP (resampling whole seeds; deterministic RNG).

    Matches inside one seed share the map and are rotated against each other, so seeds - not matches -
    are the independent units. Needs at least ``MIN_BOOTSTRAP_SEEDS`` rated seeds; otherwise the CI is left
    as ``None`` (with 2-4 seeds the percentile bootstrap is degenerate, e.g. a "0-0%" interval).
    """
    import random

    seeds = sorted(per_seed_stats)
    if len(seeds) < MIN_BOOTSTRAP_SEEDS:
        return
    rng = random.Random(_BOOTSTRAP_SEED)
    draws = [[seeds[int(rng.random() * len(seeds))] for _ in seeds] for _ in range(BOOTSTRAP_RESAMPLES)]
    for spec, ms in summaries.items():
        wins_s, vps_s = [], []
        for draw in draws:
            agg = [0.0, 0.0, 0.0, 0.0]
            for s in draw:
                st = per_seed_stats[s].get(spec)
                if st:
                    for k in range(4):
                        agg[k] += st[k]
            if agg[1] > 0:
                wins_s.append(agg[0] / agg[1])
            if agg[3] > 0:
                vps_s.append(agg[2] / agg[3])
        if wins_s:
            wins_s.sort()
            ms.bootstrap_match_win_rate_ci95 = (_percentile(wins_s, 0.025), _percentile(wins_s, 0.975))
        if vps_s:
            vps_s.sort()
            ms.bootstrap_avg_vp_ci95 = (_percentile(vps_s, 0.025), _percentile(vps_s, 0.975))


def _balance_report(entries: list[MatchScheduleEntry]) -> dict[str, Any]:
    """JSON-friendly ``schedule_balance`` of the matches actually used for ratings."""
    per_seed: dict[str, Any] = {}
    all_ok = True
    for seed, b in sorted(schedule_balance(entries).items()):
        seats = dict(sorted(b["seats"].items()))
        mf = {f"{sp}|{fac}": c for (sp, fac), c in sorted(b["model_faction"].items())}
        specs = sorted(seats)
        facs = sorted({fac for (_sp, fac) in b["model_faction"]})
        ok = len(set(seats.values())) <= 1 and len(
            {b["model_faction"].get((sp, fac), 0) for sp in specs for fac in facs}
        ) <= 1
        all_ok = all_ok and ok
        per_seed[str(seed)] = {"matches": b["matches"], "seats": seats, "model_faction": mf, "balanced": ok}
    pair = Counter()
    for e in entries:
        u = sorted(set(e.seat_specs.values()))
        for i in range(len(u)):
            for j in range(i + 1, len(u)):
                pair[f"{u[i]} vs {u[j]}"] += 1
    return {
        "balanced": all_ok,
        "per_seed": per_seed,
        "pair_meetings": dict(sorted(pair.items())),
    }


def compute_head_to_head(
    pl_matches: list[list[tuple[str, int]]],
) -> dict[str, dict[str, dict[str, float | int]]]:
    """Pairwise dominance counted once per *match* in which both models appear.

    When a model holds several seats in one match, its placement in that match is the mean of its seat
    ranks; the model with the lower (better) mean wins the comparison, equal means count 0.5 each.
    """
    h2h_raw: dict[str, dict[str, list[float]]] = {}  # a -> b -> [wins, games]
    for pl_match in pl_matches:
        ranks_by_model: dict[str, list[int]] = {}
        for mid, rk in pl_match:
            ranks_by_model.setdefault(mid, []).append(rk)
        mean_rank = {mid: sum(rs) / len(rs) for mid, rs in ranks_by_model.items()}
        for ma, ra in mean_rank.items():
            for mb, rb in mean_rank.items():
                if ma == mb:
                    continue
                cell = h2h_raw.setdefault(ma, {}).setdefault(mb, [0.0, 0.0])
                cell[1] += 1.0
                if ra < rb:
                    cell[0] += 1.0
                elif ra == rb:
                    cell[0] += 0.5
    return {
        ma: {
            mb: {
                "wins": round(w, 2),
                "games": int(g),
                "win_rate": round(w / g, 4) if g > 0 else 0.0,
            }
            for mb, (w, g) in sorted(opp.items())
        }
        for ma, opp in sorted(h2h_raw.items())
    }
