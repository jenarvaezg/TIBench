"""Duplicate-bridge TournamentRunner with concurrency, auto-resume, budget cap, and Plackett-Luce ratings."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tibench.bots import AgentProtocol, HeuristicBot, RandomBot
from tibench.engine import GameEngine, MatchLogger, ReplayVerificationError, replay_match
from tibench.engine.map_gen import default_factions_for_count
from tibench.eval import (
    MatchAnalyticsReport,
    MatchDiplomacyReport,
    analyze_match,
    analyze_match_diplomacy,
)
from tibench.harness import LLMAgent, create_adapter, run_harness_match
from tibench.rules.types import FactionId
from tibench.tournament.ratings import PlackettLuceModel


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
    out_dir: Path = field(default_factory=lambda: Path("logs") / "tournament")


@dataclass
class ModelTournamentSummary:
    model_spec: str
    seats_played: int = 0
    wins: int = 0
    total_vp: int = 0
    rank_sum: float = 0.0
    total_calls: int = 0
    illegal_calls: int = 0
    fallbacks: int = 0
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
    messages_sent: int = 0
    transactions_proposed: int = 0
    transactions_accepted: int = 0
    promises_audited: int = 0
    promises_kept: int = 0
    initiative_sum: float = 0.0
    pl_mu: float = 25.0
    pl_sigma: float = 25.0 / 3.0
    pl_ordinal: float = 0.0

    @property
    def win_rate(self) -> float:
        return self.wins / self.seats_played if self.seats_played else 0.0

    @property
    def avg_vp(self) -> float:
        return self.total_vp / self.seats_played if self.seats_played else 0.0

    @property
    def avg_rank(self) -> float:
        return self.rank_sum / self.seats_played if self.seats_played else 0.0

    @property
    def rule_compliance(self) -> float:
        return 1.0 - (self.illegal_calls / self.total_calls) if self.total_calls else 1.0

    @property
    def cache_hit_rate(self) -> float:
        tot = self.input_tokens + self.cache_read_tokens + self.cache_write_tokens
        return self.cache_read_tokens / tot if tot else 0.0

    @property
    def vp_per_usd(self) -> float | None:
        return self.total_vp / self.total_cost_usd if self.total_cost_usd > 0 else None

    @property
    def avg_planets_claimed(self) -> float:
        return self.planets_claimed_sum / self.seats_played if self.seats_played else 0.0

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
        return {
            "model_spec": self.model_spec,
            "seats_played": self.seats_played,
            "wins": self.wins,
            "win_rate": round(self.win_rate, 4),
            "avg_vp": round(self.avg_vp, 2),
            "avg_rank": round(self.avg_rank, 2),
            "plackett_luce": {
                "mu": round(self.pl_mu, 3),
                "sigma": round(self.pl_sigma, 3),
                "ordinal": round(self.pl_ordinal, 3),
            },
            "rule_compliance": round(self.rule_compliance, 4),
            "fallbacks": self.fallbacks,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "vp_per_usd": round(self.vp_per_usd, 2) if self.vp_per_usd is not None else None,
            "avg_planets_claimed": round(self.avg_planets_claimed, 2),
            "tactic_efficiency": round(self.tactic_efficiency, 4) if self.tactic_efficiency is not None else None,
            "combat_win_rate": round(self.combat_win_rate, 4) if self.combat_win_rate is not None else None,
            "messages_sent": self.messages_sent,
            "transactions_proposed": self.transactions_proposed,
            "transactions_accepted": self.transactions_accepted,
            "deal_reliability": round(self.deal_reliability, 4) if self.deal_reliability is not None else None,
            "diplomacy_initiative": round(self.avg_diplomacy_initiative, 4),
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_players": self.num_players,
            "seeds": self.seeds,
            "duplicate_bridge": self.duplicate_bridge,
            "matches_played": self.matches_played,
            "resumed_matches": self.resumed_matches,
            "budget_stopped": self.budget_stopped,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "leaderboard": [m.to_dict() for m in self.leaderboard],
            "match_logs": self.match_logs,
        }

    def to_markdown(self) -> str:
        lines = [
            "# TI4-Bench Tournament Leaderboard",
            "",
            f"- **Players per match:** {self.num_players}",
            f"- **Seeds:** {self.seeds}",
            f"- **Duplicate Bridge Rotation:** {self.duplicate_bridge}",
            f"- **Matches Completed:** {self.matches_played} (resumed: {self.resumed_matches})",
            f"- **Total Spend:** ${self.total_cost_usd:.4f}" + (" *(stopped at budget cap)*" if self.budget_stopped else ""),
            "",
            "| Rank | Model | PL Ordinal (μ±σ) | Win% | Avg VP | Planets | Tactic Eff. | Rule Comp. | Cache% | Cost ($) | Diplo Init. | Deal Rel. |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for idx, m in enumerate(self.leaderboard, start=1):
            rel = f"{m.deal_reliability * 100:.0f}%" if m.deal_reliability is not None else "—"
            teff = f"{m.tactic_efficiency * 100:.0f}%" if m.tactic_efficiency is not None else "—"
            lines.append(
                f"| {idx} | `{m.model_spec}` | {m.pl_ordinal:.2f} ({m.pl_mu:.1f}±{m.pl_sigma:.1f}) "
                f"| {m.win_rate * 100:.1f}% | {m.avg_vp:.2f} | {m.avg_planets_claimed:.1f} | {teff} "
                f"| {m.rule_compliance * 100:.1f}% | {m.cache_hit_rate * 100:.1f}% | ${m.total_cost_usd:.4f} "
                f"| {m.avg_diplomacy_initiative:.2f} | {rel} |"
            )
        lines.append("")
        return "\n".join(lines)


def build_duplicate_bridge_schedule(
    models: list[str],
    seeds: list[int],
    num_players: int,
    duplicate_bridge: bool = True,
) -> list[MatchScheduleEntry]:
    """Generate a deterministic match schedule rotating models across seats/factions on each seed."""
    if not models:
        raise ValueError("Tournament requires at least 1 model spec.")
    lineup = [models[i % len(models)] for i in range(num_players)]
    factions = default_factions_for_count(num_players)
    rotations = num_players if duplicate_bridge else 1

    schedule: list[MatchScheduleEntry] = []
    for seed in seeds:
        for rot in range(rotations):
            rotated = lineup[rot:] + lineup[:rot]
            seat_specs = {factions[i]: rotated[i] for i in range(num_players)}
            schedule.append(
                MatchScheduleEntry(
                    match_id=f"tourney_s{seed}_r{rot}_{num_players}p",
                    seed=seed,
                    rotation_idx=rot,
                    seat_specs=seat_specs,
                )
            )
    return schedule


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


@dataclass
class _CompletedMatchRecord:
    schedule_idx: int
    entry: MatchScheduleEntry
    log_path: Path
    resumed: bool
    analytics: MatchAnalyticsReport
    diplomacy: MatchDiplomacyReport


def _try_load_resumed_match(
    schedule_idx: int,
    entry: MatchScheduleEntry,
    log_path: Path,
    verify_hashes: bool,
) -> _CompletedMatchRecord | None:
    if not log_path.is_file():
        return None
    try:
        analytics = analyze_match(log_path)
        if not analytics.completed:
            return None
        if verify_hashes:
            replay_match(log_path, verify_hashes=True)
        diplomacy = analyze_match_diplomacy(log_path)
        return _CompletedMatchRecord(
            schedule_idx=schedule_idx,
            entry=entry,
            log_path=log_path,
            resumed=True,
            analytics=analytics,
            diplomacy=diplomacy,
        )
    except (OSError, json.JSONDecodeError, ReplayVerificationError, ValueError, KeyError):
        return None


class TournamentRunner:
    """Executes multi-seed duplicate-bridge tournaments with concurrency, auto-resume, and budget control."""

    def __init__(self, config: TournamentConfig) -> None:
        self.config = config
        self.rating_model = PlackettLuceModel()

    async def run(self) -> TournamentReport:
        cfg = self.config
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        schedule = build_duplicate_bridge_schedule(
            models=cfg.models,
            seeds=cfg.seeds,
            num_players=cfg.num_players,
            duplicate_bridge=cfg.duplicate_bridge,
        )

        summaries: dict[str, ModelTournamentSummary] = {
            spec: ModelTournamentSummary(model_spec=spec) for spec in dict.fromkeys(cfg.models)
        }

        sem = asyncio.Semaphore(max(1, cfg.concurrency))
        budget_lock = asyncio.Lock()
        spent_usd = 0.0
        budget_stopped = False

        async def _execute_one(idx: int, entry: MatchScheduleEntry) -> _CompletedMatchRecord | None:
            nonlocal spent_usd, budget_stopped
            log_path = cfg.out_dir / f"{entry.match_id}.jsonl"

            # 1. Resume already-completed verified match logs without spending API calls!
            if cfg.resume:
                resumed = _try_load_resumed_match(idx, entry, log_path, cfg.verify_resumed_hashes)
                if resumed is not None:
                    match_cost = sum(p.cost_usd for p in resumed.analytics.per_player.values())
                    async with budget_lock:
                        spent_usd += match_cost
                    return resumed

            async with sem:
                async with budget_lock:
                    if cfg.max_budget_usd is not None and spent_usd >= cfg.max_budget_usd:
                        budget_stopped = True
                        return None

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
                        seed=entry.seed * 101 + entry.rotation_idx * 17 + seat_i,
                        max_retries=cfg.max_retries,
                    )

                with MatchLogger(log_path) as logger:
                    report = await run_harness_match(engine, participants, logger=logger)

                async with budget_lock:
                    spent_usd += report.total_cost_usd

                analytics = analyze_match(log_path)
                diplomacy = analyze_match_diplomacy(log_path)
                return _CompletedMatchRecord(
                    schedule_idx=idx,
                    entry=entry,
                    log_path=log_path,
                    resumed=False,
                    analytics=analytics,
                    diplomacy=diplomacy,
                )

        if cfg.concurrency <= 1:
            raw_results: list[_CompletedMatchRecord | None] = []
            for idx, entry in enumerate(schedule):
                raw_results.append(await _execute_one(idx, entry))
        else:
            tasks = [asyncio.create_task(_execute_one(idx, entry)) for idx, entry in enumerate(schedule)]
            raw_results = await asyncio.gather(*tasks)

        # Aggregate strictly in deterministic schedule order so Plackett-Luce ratings are 100% reproducible!
        completed_records = sorted(
            (r for r in raw_results if r is not None),
            key=lambda r: r.schedule_idx,
        )
        match_logs: list[str] = []
        resumed_count = 0

        for rec in completed_records:
            match_logs.append(str(rec.log_path))
            if rec.resumed:
                resumed_count += 1

            rankings = list(rec.analytics.final_rankings)
            pl_input: list[tuple[str, int]] = []
            for rank_pos, fid_str in enumerate(rankings, start=1):
                fid = FactionId(fid_str)
                spec = rec.entry.seat_specs[fid]
                pl_input.append((spec, rank_pos))
                ms = summaries.setdefault(spec, ModelTournamentSummary(model_spec=spec))
                ms.seats_played += 1
                if fid_str == rec.analytics.winner:
                    ms.wins += 1

                prof = rec.analytics.per_player.get(fid_str)
                if prof is not None:
                    ms.total_vp += prof.vp_final
                    ms.rank_sum += rank_pos
                    ms.total_calls += prof.llm_calls
                    ms.illegal_calls += prof.illegal_attempts
                    ms.fallbacks += prof.fallbacks_used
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

                dm = rec.diplomacy.per_player.get(fid_str)
                if dm is not None:
                    ms.messages_sent += dm.messages_sent
                    ms.transactions_proposed += dm.transactions_proposed
                    ms.transactions_accepted += dm.transactions_accepted
                    ms.promises_audited += dm.promises_audited
                    ms.promises_kept += dm.promises_kept
                    ms.initiative_sum += dm.diplomacy_initiative

            self.rating_model.update_match(pl_input)

        for spec, ms in summaries.items():
            r = self.rating_model.get_rating(spec)
            ms.pl_mu = r.mu
            ms.pl_sigma = r.sigma
            ms.pl_ordinal = r.ordinal

        ordered = sorted(
            summaries.values(),
            key=lambda m: (m.pl_ordinal, m.win_rate, m.avg_vp),
            reverse=True,
        )
        t_report = TournamentReport(
            num_players=cfg.num_players,
            seeds=list(cfg.seeds),
            duplicate_bridge=cfg.duplicate_bridge,
            matches_played=len(completed_records),
            resumed_matches=resumed_count,
            budget_stopped=budget_stopped,
            total_cost_usd=sum(m.total_cost_usd for m in ordered),
            leaderboard=ordered,
            match_logs=match_logs,
        )

        (cfg.out_dir / "leaderboard.json").write_text(
            json.dumps(t_report.to_dict(), indent=2), encoding="utf-8"
        )
        (cfg.out_dir / "leaderboard.md").write_text(t_report.to_markdown(), encoding="utf-8")
        return t_report
