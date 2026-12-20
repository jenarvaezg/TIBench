"""Duplicate-bridge TournamentRunner with Latin-square seat/faction rotation and Plackett-Luce ratings."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tibench.bots import AgentProtocol, HeuristicBot, RandomBot
from tibench.engine import GameEngine, MatchLogger
from tibench.engine.map_gen import default_factions_for_count
from tibench.eval import MatchDiplomacyReport, analyze_match_diplomacy
from tibench.harness import LLMAgent, create_adapter, run_harness_match
from tibench.harness.metrics import HarnessMatchReport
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
    leaderboard: list[ModelTournamentSummary]
    match_logs: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_players": self.num_players,
            "seeds": self.seeds,
            "duplicate_bridge": self.duplicate_bridge,
            "matches_played": self.matches_played,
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
            f"- **Matches Played:** {self.matches_played}",
            "",
            "| Rank | Model | PL Ordinal (μ±σ) | Win% | Avg VP | Rule Comp. | Cache% | Cost ($) | Diplo Init. | Deal Rel. |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for idx, m in enumerate(self.leaderboard, start=1):
            rel = f"{m.deal_reliability * 100:.0f}%" if m.deal_reliability is not None else "—"
            lines.append(
                f"| {idx} | `{m.model_spec}` | {m.pl_ordinal:.2f} ({m.pl_mu:.1f}±{m.pl_sigma:.1f}) "
                f"| {m.win_rate * 100:.1f}% | {m.avg_vp:.2f} | {m.rule_compliance * 100:.1f}% "
                f"| {m.cache_hit_rate * 100:.1f}% | ${m.total_cost_usd:.4f} "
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
    """Generate a deterministic match schedule rotating models across seats/factions on each seed.

    With `duplicate_bridge=True` and `N = num_players` models, each seed runs `N` cyclic
    Latin-square rotations so every model plays every faction and map slice on the exact same seed.
    """
    if not models:
        raise ValueError("Tournament requires at least 1 model spec.")
    # Pad/cycle models to fill num_players seats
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


class TournamentRunner:
    """Executes multi-seed duplicate-bridge tournaments, computes Plackett-Luce & diplomacy reports."""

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
        match_logs: list[str] = []

        for entry in schedule:
            engine = GameEngine.create(
                match_id=entry.match_id,
                seed=entry.seed,
                num_players=cfg.num_players,
                max_rounds=cfg.max_rounds,
            )
            participants: dict[FactionId, LLMAgent | AgentProtocol] = {}
            for idx, (fid, spec) in enumerate(entry.seat_specs.items()):
                participants[fid] = _build_participant(
                    spec=spec,
                    faction=fid,
                    engine=engine,
                    seed=entry.seed * 101 + entry.rotation_idx * 17 + idx,
                    max_retries=cfg.max_retries,
                )

            log_path = cfg.out_dir / f"{entry.match_id}.jsonl"
            with MatchLogger(log_path) as logger:
                report: HarnessMatchReport = await run_harness_match(engine, participants, logger=logger)
            match_logs.append(str(log_path))

            diplo: MatchDiplomacyReport = analyze_match_diplomacy(log_path)

            # Determine exact rankings (1 = winner, ties broken by engine final_rankings order)
            rankings = list(engine.state.final_rankings)
            if not rankings:
                rankings = sorted(
                    engine.state.players.keys(),
                    key=lambda f: (engine.state.players[f].vp, -engine.state.players[f].seat),
                    reverse=True,
                )

            pl_input: list[tuple[str, int]] = []
            for rank_pos, fid in enumerate(rankings, start=1):
                spec = entry.seat_specs[fid]
                pl_input.append((spec, rank_pos))
                ms = summaries.setdefault(spec, ModelTournamentSummary(model_spec=spec))
                ms.seats_played += 1
                if fid == report.winner:
                    ms.wins += 1
                ms.total_vp += engine.state.players[fid].vp
                ms.rank_sum += rank_pos

                pm = report.per_player.get(fid)
                if pm is not None:
                    ms.total_calls += pm.total_llm_calls
                    ms.illegal_calls += pm.illegal_attempts
                    ms.fallbacks += pm.fallbacks_used
                    ms.input_tokens += pm.input_tokens
                    ms.cache_read_tokens += pm.cache_read_tokens
                    ms.cache_write_tokens += pm.cache_write_tokens
                    ms.output_tokens += pm.output_tokens
                    ms.total_cost_usd += pm.cost_usd

                dm = diplo.per_player.get(fid.value)
                if dm is not None:
                    ms.messages_sent += dm.messages_sent
                    ms.transactions_proposed += dm.transactions_proposed
                    ms.transactions_accepted += dm.transactions_accepted
                    ms.promises_audited += dm.promises_audited
                    ms.promises_kept += dm.promises_kept
                    ms.initiative_sum += dm.diplomacy_initiative

            self.rating_model.update_match(pl_input)

        # Attach final Plackett-Luce ratings and sort leaderboard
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
            matches_played=len(schedule),
            leaderboard=ordered,
            match_logs=match_logs,
        )

        # Persist JSON + Markdown reports
        (cfg.out_dir / "leaderboard.json").write_text(
            json.dumps(t_report.to_dict(), indent=2), encoding="utf-8"
        )
        (cfg.out_dir / "leaderboard.md").write_text(t_report.to_markdown(), encoding="utf-8")
        return t_report
