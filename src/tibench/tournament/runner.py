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
    DealJudgeReport,
    MatchAnalyticsReport,
    MatchDiplomacyReport,
    PromiseJudgeBackend,
    analyze_match,
    analyze_match_diplomacy,
    evaluate_deal_reliability,
)
from tibench.harness import (
    LLMAgent,
    create_adapter,
    estimate_tournament_cost,
    lookup_pricing,
    run_harness_match,
)
from tibench.rules.types import FactionId
from tibench.tournament.ratings import PlackettLuceModel

logger = logging.getLogger(__name__)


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
    duplicate_bridge: bool = True
    max_retries: int = 3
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
    pl_mu: float = 25.0
    pl_sigma: float = 25.0 / 3.0
    pl_ordinal: float = 0.0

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
    def cost_per_match_usd(self) -> float:
        return self.total_cost_usd / self.seats_played if self.seats_played else 0.0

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
        return self.promises_kept / self.promises_audited if self.promises_audited > 0 else None

    @property
    def avg_diplomacy_initiative(self) -> float:
        return self.initiative_sum / self.seats_played if self.seats_played else 0.0

    def to_dict(self) -> dict[str, Any]:
        ci_lo, ci_hi = self.match_win_rate_ci95
        return {
            "model_spec": self.model_spec,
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
            "deal_reliability": round(self.deal_reliability, 4) if self.deal_reliability is not None else None,
            "diplomacy_initiative": round(self.avg_diplomacy_initiative, 4),
            "vp_sources": dict(self.vp_sources),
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_players": self.num_players,
            "seeds": self.seeds,
            "duplicate_bridge": self.duplicate_bridge,
            "matches_played": self.matches_played,
            "resumed_matches": self.resumed_matches,
            "failed_matches": self.failed_matches,
            "failures": list(self.failures),
            "budget_stopped": self.budget_stopped,
            "budget_skipped_matches": self.budget_skipped_matches,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "cost_known": self.cost_known,
            "judge_name": self.judge_name,
            "judge_cost_usd": round(self.judge_cost_usd, 6),
            "vp_discrepancies": dict(self.vp_discrepancies),
            "leaderboard": [m.to_dict() for m in self.leaderboard],
            "faction_stats": self.faction_stats,
            "head_to_head": self.head_to_head,
            "match_logs": self.match_logs,
        }

    def to_markdown(self) -> str:
        lines = [
            "# TI4-Bench Tournament Leaderboard",
            "",
            f"- **Players per match:** {self.num_players}",
            f"- **Seeds:** {self.seeds}",
            f"- **Duplicate Bridge Rotation:** {self.duplicate_bridge}",
            f"- **Matches Completed:** {self.matches_played} (resumed: {self.resumed_matches}, failed: {self.failed_matches})",
            f"- **Total Spend:** ${self.total_cost_usd:.4f} models + ${self.judge_cost_usd:.4f} judge"
            + ("" if self.cost_known else " *(LOWER BOUND: some models have unknown pricing)*")
            + (f" *(stopped at budget cap, {self.budget_skipped_matches} matches skipped)*" if self.budget_stopped else ""),
            f"- **Deal Reliability judge:** `{self.judge_name}`",
            "",
            "Match Win% = share of matches won by any of the model's seats; 95% Wilson CI computed over matches.",
            "",
            "| Rank | Model | PL Ordinal (μ±σ) | Match Win% (95% CI) | Avg VP | Planets | Mecatol | Techs | Tactic Eff. | Rule Comp. | Cache% | Cost ($) | Deal Rel. |",
            "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for idx, m in enumerate(self.leaderboard, start=1):
            rel = f"{m.deal_reliability * 100:.0f}%" if m.deal_reliability is not None else "—"
            teff = f"{m.tactic_efficiency * 100:.0f}%" if m.tactic_efficiency is not None else "—"
            lo, hi = m.match_win_rate_ci95
            ci_str = f"{m.match_win_rate * 100:.1f}% [{lo * 100:.0f}–{hi * 100:.0f}%]"
            rc = f"{m.rule_compliance * 100:.1f}%" if m.rule_compliance is not None else "—"
            lines.append(
                f"| {idx} | `{m.model_spec}` | {m.pl_ordinal:.2f} ({m.pl_mu:.1f}±{m.pl_sigma:.1f}) "
                f"| {ci_str} | {m.avg_vp:.2f} | {m.avg_planets_claimed:.1f} | {m.avg_mecatol_rounds:.1f} "
                f"| {m.avg_techs_researched:.1f} | {teff} | {rc} "
                f"| {m.cache_hit_rate * 100:.1f}% | ${m.total_cost_usd:.4f} | {rel} |"
            )
        if self.head_to_head:
            lines.extend([
                "",
                "## Pairwise Head-to-Head (Row beats Column)",
                "",
                "One comparison per shared match: the model with the better *mean* placement over its seats "
                "in that match wins (tie = 0.5).",
                "",
            ])
            model_keys = [m.model_spec for m in self.leaderboard if m.model_spec in self.head_to_head]
            if model_keys:
                short = {k: k.split(":")[-1].split("/")[-1][:18] for k in model_keys}
                if len(set(short.values())) != len(short):  # e.g. `heuristic` vs `mock:heuristic`
                    short = {k: k[-24:] for k in model_keys}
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

    Guarantees per seed: equal seats per unique model spec, equal (model, faction) counts, no duplicate
    lineups (for distinct specs), deterministic order. Matches per seed: ``n`` or ``2n``.

    Without rotation (``duplicate_bridge=False``) one fixed lineup ``models[i % n]`` is played per seed;
    this is only seat-balanced when ``n`` divides ``P``, otherwise ``ValueError`` is raised.
    """
    if not models:
        raise ValueError("Tournament requires at least 1 model spec.")
    factions = default_factions_for_count(num_players)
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
        if mirrored and n_models >= 3:
            mirror = _cyclic_block(models, num_players, -1)
            if not set(mirror) & set(lineups):
                lineups = lineups + mirror
        deduped = list(dict.fromkeys(lineups))
        if len(deduped) != len(lineups) and _lineups_balanced(deduped, specs, num_players):
            lineups = deduped

    schedule: list[MatchScheduleEntry] = []
    for seed in seeds:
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
) -> LLMAgent | AgentProtocol:
    s = spec.strip()
    if s == "heuristic":
        return HeuristicBot(seed=seed, name="HeuristicBot")
    if s == "random":
        return RandomBot(seed=seed, name="RandomBot")
    adapter = create_adapter(s, seed=seed)
    return LLMAgent(faction=faction, adapter=adapter, initial_state=engine.state, max_retries=max_retries)


def _spec_provider_model(spec: str) -> tuple[str | None, str]:
    s = spec.strip()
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
        lineup = list(entry.seat_specs.values())  # exactly num_players specs, in seat order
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


def _verify_resume_header(log_path: Path, entry: MatchScheduleEntry, num_players: int, max_rounds: int) -> bool:
    """Ensure a cached log file actually matches this exact match_id, seed, player count, and max_rounds."""
    with log_path.open("r", encoding="utf-8") as fh:
        first_line = fh.readline().strip()
    if not first_line:
        return False
    rec = json.loads(first_line)
    if rec.get("record_type") != "match_header":
        return False
    return (
        rec.get("match_id") == entry.match_id
        and int(rec.get("seed", -1)) == entry.seed
        and int(rec.get("num_players", -1)) == num_players
        and int(rec.get("max_rounds", -1)) == max_rounds
    )


async def _try_load_resumed_match(
    log_path: Path,
    entry: MatchScheduleEntry,
    num_players: int,
    max_rounds: int,
    verify_hashes: bool,
) -> MatchAnalyticsReport | None:
    """Return analytics for a completed, verified cached log, or ``None`` if the match must be (re-)run.

    Any problem with the cached log (unreadable, truncated, stale engine version that fails replay with
    ``ReplayVerificationError``/``AssertionError``/``TypeError``/pydantic errors, ...) means "re-run".
    """
    if not log_path.is_file():
        return None
    try:
        header_ok = await asyncio.to_thread(_verify_resume_header, log_path, entry, num_players, max_rounds)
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
        "rank", "model_spec", "seats_played", "wins", "win_rate", "matches_played", "match_wins",
        "match_win_rate", "match_win_rate_ci95_lo", "match_win_rate_ci95_hi",
        "avg_vp", "avg_rank", "pl_mu", "pl_sigma", "pl_ordinal", "rule_compliance", "fallbacks", "api_errors",
        "cache_hit_rate", "total_cost_usd", "cost_per_match_usd", "avg_planets_claimed",
        "avg_mecatol_rounds", "avg_techs_researched", "deal_reliability", "diplomacy_initiative",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for rank, m in enumerate(rows, start=1):
            lo, hi = m.match_win_rate_ci95
            w.writerow(
                {
                    "rank": rank,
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
                    "avg_planets_claimed": round(m.avg_planets_claimed, 2),
                    "avg_mecatol_rounds": round(m.avg_mecatol_rounds, 2),
                    "avg_techs_researched": round(m.avg_techs_researched, 2),
                    "deal_reliability": round(m.deal_reliability, 4) if m.deal_reliability is not None else "",
                    "diplomacy_initiative": round(m.avg_diplomacy_initiative, 4),
                }
            )


class _BudgetSkip(Exception):
    """Internal signal: the match was not started because it would exceed the budget cap."""


class TournamentRunner:
    """Executes multi-seed duplicate-bridge tournaments with concurrency, auto-resume, budget control, and Deal Judge.

    Budget control: before a match starts, its estimated cost (``match_cost_estimate_usd`` or the
    pricing-table estimate) is *reserved*; a match only starts if ``spent + reserved + estimate`` stays
    within ``max_budget_usd``. After the match the reservation is replaced by the actual model spend
    plus any LLM-judge spend. If no estimate is available, matches run one at a time under the cap.
    """

    def __init__(self, config: TournamentConfig) -> None:
        self.config = config
        self.rating_model = PlackettLuceModel()

    async def _play_match(self, entry: MatchScheduleEntry, log_path: Path) -> float | None:
        """Run one scheduled match, writing the .jsonl log to ``log_path``.

        Returns the actual model spend in USD, or ``None`` when it is unknown (unpriced model).
        """
        cfg = self.config
        engine = GameEngine.create(
            match_id=entry.match_id,
            seed=entry.seed,
            num_players=cfg.num_players,
            max_rounds=cfg.max_rounds,
        )
        participants: dict[FactionId, LLMAgent | AgentProtocol] = {}
        for seat_i, (fid, spec) in enumerate(entry.seat_specs.items()):
            participants[fid] = _build_participant(
                spec=spec,
                faction=fid,
                engine=engine,
                seed=derive_seat_seed(entry.seed, entry.rotation_idx, seat_i),
                max_retries=cfg.max_retries,
            )
        with MatchLogger(log_path) as match_logger:
            report = await run_harness_match(engine, participants, logger=match_logger)
        if getattr(report, "cost_known", True) is False or report.total_cost_usd is None:
            return None
        return float(report.total_cost_usd)

    def _judge_cache_path(self, entry: MatchScheduleEntry) -> Path | None:
        judge = self.config.judge
        if judge is None:
            return None  # Deterministic heuristic judge is free; always recompute
        return self.config.out_dir / "judge_cache" / f"{entry.match_id}.{_safe_name(judge.name)}.json"

    async def run(self) -> TournamentReport:
        cfg = self.config
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        schedule = build_duplicate_bridge_schedule(
            models=cfg.models,
            seeds=cfg.seeds,
            num_players=cfg.num_players,
            duplicate_bridge=cfg.duplicate_bridge,
            max_rounds=cfg.max_rounds,
            mirrored=cfg.mirror_seating,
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

        cond = asyncio.Condition()
        cost_unverifiable = False
        spent_usd = 0.0
        judge_cost_usd = 0.0
        reserved_usd = 0.0
        in_flight = 0
        budget_stopped = False
        budget_skipped = 0
        sem = asyncio.Semaphore(max(1, cfg.concurrency))

        def _est(entry: MatchScheduleEntry) -> float | None:
            if cfg.match_cost_estimate_usd is not None:
                return max(0.0, float(cfg.match_cost_estimate_usd))
            return estimate_match_cost_usd(entry, cfg.num_players, cfg.max_rounds)

        async def _reserve(entry: MatchScheduleEntry) -> float:
            """Block until the match fits in the budget; returns the reserved amount or raises _BudgetSkip."""
            nonlocal reserved_usd, in_flight, budget_stopped
            cap = cfg.max_budget_usd
            if cap is not None and cost_unverifiable:
                budget_stopped = True
                raise _BudgetSkip(entry.match_id)
            est = _est(entry) if cap is not None else 0.0
            async with cond:
                while True:
                    if cap is None:
                        fits = True
                    elif est is None:
                        # Unknown cost: be conservative and only run while nothing else is in flight
                        fits = in_flight == 0 and spent_usd < cap
                    else:
                        fits = spent_usd + reserved_usd + est <= cap + 1e-12
                    if fits:
                        amount = est or 0.0
                        reserved_usd += amount
                        in_flight += 1
                        return amount
                    if in_flight == 0:
                        budget_stopped = True
                        raise _BudgetSkip(entry.match_id)
                    await cond.wait()  # in-flight matches may finish cheaper than reserved

        async def _release(reserved: float, actual: float | None, judge_actual: float) -> None:
            nonlocal reserved_usd, in_flight, spent_usd, judge_cost_usd, cost_unverifiable
            async with cond:
                if actual is None:
                    # Unknown spend: count the reservation as spent and stop starting new matches under a cap
                    actual = reserved
                    if cfg.max_budget_usd is not None and not cost_unverifiable:
                        cost_unverifiable = True
                        logger.error(
                            "A match reported unknown cost; budget cap can no longer be verified - "
                            "no further matches will be started."
                        )
                reserved_usd = max(0.0, reserved_usd - reserved)
                in_flight -= 1
                spent_usd += actual + judge_actual
                judge_cost_usd += judge_actual
                cond.notify_all()

        async def _judge(entry: MatchScheduleEntry, log_path: Path) -> DealJudgeReport:
            return await evaluate_deal_reliability(log_path, cfg.judge, cache_path=self._judge_cache_path(entry))

        async def _load_cached(idx: int, entry: MatchScheduleEntry) -> _CompletedMatchRecord | None:
            nonlocal spent_usd, judge_cost_usd
            log_path = cfg.out_dir / f"{entry.match_id}.jsonl"

            # 1. Resume already-completed verified match logs (strictly verifying lineup + config!)
            if cfg.resume:
                cached = await _try_load_resumed_match(
                    log_path, entry, cfg.num_players, cfg.max_rounds, cfg.verify_resumed_hashes
                )
                if cached is not None:
                    judge_report = await _judge(entry, log_path)
                    async with cond:
                        spent_usd += sum(p.cost_usd for p in cached.per_player.values())
                        spent_usd += judge_report.cost_usd + judge_report.cached_cost_usd
                        judge_cost_usd += judge_report.cost_usd + judge_report.cached_cost_usd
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
            return None

        async def _run_fresh(idx: int, entry: MatchScheduleEntry) -> _CompletedMatchRecord | None:
            nonlocal budget_skipped
            log_path = cfg.out_dir / f"{entry.match_id}.jsonl"
            async with sem:
                try:
                    reserved = await _reserve(entry)
                except _BudgetSkip:
                    budget_skipped += 1
                    return None
                actual: float | None = 0.0
                judge_actual = 0.0
                try:
                    actual = await self._play_match(entry, log_path)
                    analytics = await asyncio.to_thread(analyze_match, log_path)
                    diplomacy = await asyncio.to_thread(analyze_match_diplomacy, log_path)
                    judge_report = await _judge(entry, log_path)
                    judge_actual = judge_report.cost_usd
                finally:
                    await _release(reserved, actual, judge_actual)
            if cfg.verbose:
                print(
                    f"  [MATCH {idx + 1}/{len(schedule)}] {entry.match_id} | winner={analytics.winner} "
                    f"| R{analytics.rounds_played} | ev={analytics.total_events}",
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
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": tb,
                }
            )

        async def _gather(
            fn: Any, items: list[tuple[int, MatchScheduleEntry]]
        ) -> list[tuple[int, MatchScheduleEntry, _CompletedMatchRecord | None | BaseException]]:
            if cfg.concurrency <= 1:
                out: list[tuple[int, MatchScheduleEntry, _CompletedMatchRecord | None | BaseException]] = []
                for idx, entry in items:
                    try:
                        out.append((idx, entry, await fn(idx, entry)))
                    except Exception as exc:  # noqa: BLE001
                        out.append((idx, entry, exc))
                return out
            res = await asyncio.gather(*(fn(idx, entry) for idx, entry in items), return_exceptions=True)
            return [(idx, entry, r) for (idx, entry), r in zip(items, res, strict=True)]

        # Phase 1: load verified cached matches first so their spend counts before any new reservation
        raw_results: list[_CompletedMatchRecord] = []
        pending: list[tuple[int, MatchScheduleEntry]] = []
        for idx, entry, res in await _gather(_load_cached, list(enumerate(schedule))):
            if isinstance(res, BaseException):
                _record_failure(idx, entry, res)
            elif res is None:
                pending.append((idx, entry))
            else:
                raw_results.append(res)
        # Phase 2: run remaining matches under concurrency + budget reservations
        for idx, entry, res in await _gather(_run_fresh, pending):
            if isinstance(res, BaseException):
                if not isinstance(res, Exception):
                    raise res  # KeyboardInterrupt / CancelledError propagate
                _record_failure(idx, entry, res)
            elif res is not None:
                raw_results.append(res)
        failed_matches = len(failures)
        failures.sort(key=lambda f: int(f["schedule_idx"]))

        errors_path = cfg.out_dir / "errors.jsonl"
        if failures:
            with errors_path.open("w", encoding="utf-8") as fh:
                for f in failures:
                    fh.write(json.dumps(f) + "\n")
        elif errors_path.exists():
            errors_path.unlink()

        # Aggregate strictly in deterministic schedule order so Plackett-Luce ratings are 100% reproducible!
        completed_records = sorted(raw_results, key=lambda r: r.schedule_idx)
        match_logs: list[str] = []
        resumed_count = 0
        faction_accum: dict[str, list[int]] = {}  # fid -> [games, wins, vp_sum]
        all_pl_matches: list[list[tuple[str, int]]] = []
        vp_discrepancies: dict[str, list[str]] = {}

        for rec in completed_records:
            match_logs.append(str(rec.log_path))
            if rec.resumed:
                resumed_count += 1
            if rec.analytics.vp_discrepancies:
                vp_discrepancies[rec.entry.match_id] = list(rec.analytics.vp_discrepancies)

            # Tally judge verdicts per faction for unified Deal Reliability
            judge_counts: dict[str, list[int]] = {}
            for v in rec.judge_report.verdicts:
                if v.verdict in ("kept", "broken"):
                    jc = judge_counts.setdefault(v.promiser, [0, 0])
                    jc[1] += 1
                    if v.verdict == "kept":
                        jc[0] += 1

            # Preserve equal-VP ties for non-winners in Plackett-Luce input!
            rankings = list(rec.analytics.final_rankings)
            pl_input: list[tuple[str, int]] = []
            prev_vp: int | None = None
            eff_rank = 1
            specs_in_match: set[str] = set()
            for rank_pos, fid_str in enumerate(rankings, start=1):
                fid = FactionId(fid_str)
                spec = rec.entry.seat_specs[fid]
                prof = rec.analytics.per_player.get(fid_str)
                cur_vp = prof.vp_final if prof is not None else 0
                if rank_pos == 1:
                    eff_rank = 1
                elif prev_vp is not None and cur_vp == prev_vp and rank_pos > 2:
                    pass  # Tied rank with previous non-winner
                elif prev_vp is not None and cur_vp == prev_vp and fid_str != rec.analytics.winner and rankings[0] != rec.analytics.winner:
                    pass
                else:
                    eff_rank = rank_pos
                prev_vp = cur_vp

                pl_input.append((spec, eff_rank))
                ms = summaries.setdefault(spec, ModelTournamentSummary(model_spec=spec))
                ms.seats_played += 1
                is_win = fid_str == rec.analytics.winner
                if spec not in specs_in_match:
                    specs_in_match.add(spec)
                    ms.matches_played += 1
                if is_win:
                    ms.wins += 1
                    ms.match_wins += 1

                fa = faction_accum.setdefault(fid_str, [0, 0, 0])
                fa[0] += 1
                fa[1] += 1 if is_win else 0
                fa[2] += cur_vp

                if prof is not None:
                    ms.total_vp += prof.vp_final
                    ms.rank_sum += rank_pos
                    ms.total_calls += prof.llm_calls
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

                dm = rec.diplomacy.per_player.get(fid_str)
                if dm is not None:
                    ms.messages_sent += dm.messages_sent
                    ms.transactions_proposed += dm.transactions_proposed
                    ms.transactions_accepted += dm.transactions_accepted
                    ms.initiative_sum += dm.diplomacy_initiative

                if fid_str in judge_counts:
                    ms.promises_kept += judge_counts[fid_str][0]
                    ms.promises_audited += judge_counts[fid_str][1]

            all_pl_matches.append(pl_input)

        # Fit order-invariant Batch MM MLE Plackett-Luce ratings across all completed matches!
        batch_ratings = PlackettLuceModel.fit_batch(all_pl_matches)
        self.rating_model.ratings.update(batch_ratings)
        for spec, ms in summaries.items():
            r = self.rating_model.get_rating(spec)
            ms.pl_mu = r.mu
            ms.pl_sigma = r.sigma
            ms.pl_ordinal = r.ordinal

        ordered = sorted(
            summaries.values(),
            key=lambda m: (m.seats_played > 0, m.pl_ordinal, m.win_rate, m.avg_vp),
            reverse=True,
        )
        faction_stats = {
            fid: {
                "games": g,
                "wins": w,
                "win_rate": round(w / g, 4) if g else 0.0,
                "avg_vp": round(v / g, 2) if g else 0.0,
            }
            for fid, (g, w, v) in sorted(faction_accum.items())
        }
        head_to_head = compute_head_to_head(all_pl_matches)

        t_report = TournamentReport(
            num_players=cfg.num_players,
            seeds=list(cfg.seeds),
            duplicate_bridge=cfg.duplicate_bridge,
            matches_played=len(completed_records),
            resumed_matches=resumed_count,
            failed_matches=failed_matches,
            budget_stopped=budget_stopped,
            total_cost_usd=sum(m.total_cost_usd for m in ordered),
            leaderboard=ordered,
            match_logs=match_logs,
            faction_stats=faction_stats,
            head_to_head=head_to_head,
            failures=[{k: v for k, v in f.items() if k != "traceback"} for f in failures],
            judge_name=cfg.judge.name if cfg.judge is not None else "deterministic_heuristic_judge",
            judge_cost_usd=judge_cost_usd,
            budget_skipped_matches=budget_skipped,
            vp_discrepancies=vp_discrepancies,
            cost_known=all(m.cost_unknown_calls == 0 for m in ordered),
        )

        (cfg.out_dir / "leaderboard.json").write_text(
            json.dumps(t_report.to_dict(), indent=2), encoding="utf-8"
        )
        (cfg.out_dir / "leaderboard.md").write_text(t_report.to_markdown(), encoding="utf-8")
        _write_leaderboard_csv(cfg.out_dir / "leaderboard.csv", ordered)
        return t_report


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
