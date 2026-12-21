"""Duplicate-bridge TournamentRunner with concurrency, auto-resume, budget cap, and Plackett-Luce ratings."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import math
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
from tibench.harness import LLMAgent, create_adapter, run_harness_match
from tibench.rules.types import FactionId
from tibench.tournament.ratings import PlackettLuceModel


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
        return self.wins / self.seats_played if self.seats_played else 0.0

    @property
    def win_rate_ci95(self) -> tuple[float, float]:
        return _wilson_ci95(self.wins, self.seats_played)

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
        ci_lo, ci_hi = self.win_rate_ci95
        return {
            "model_spec": self.model_spec,
            "seats_played": self.seats_played,
            "wins": self.wins,
            "win_rate": round(self.win_rate, 4),
            "win_rate_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_players": self.num_players,
            "seeds": self.seeds,
            "duplicate_bridge": self.duplicate_bridge,
            "matches_played": self.matches_played,
            "resumed_matches": self.resumed_matches,
            "failed_matches": self.failed_matches,
            "budget_stopped": self.budget_stopped,
            "total_cost_usd": round(self.total_cost_usd, 6),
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
            f"- **Total Spend:** ${self.total_cost_usd:.4f}" + (" *(stopped at budget cap)*" if self.budget_stopped else ""),
            "",
            "| Rank | Model | PL Ordinal (μ±σ) | Win% (95% CI) | Avg VP | Planets | Mecatol | Techs | Tactic Eff. | Rule Comp. | Cache% | Cost ($) | Deal Rel. |",
            "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for idx, m in enumerate(self.leaderboard, start=1):
            rel = f"{m.deal_reliability * 100:.0f}%" if m.deal_reliability is not None else "—"
            teff = f"{m.tactic_efficiency * 100:.0f}%" if m.tactic_efficiency is not None else "—"
            lo, hi = m.win_rate_ci95
            ci_str = f"{m.win_rate * 100:.1f}% [{lo * 100:.0f}–{hi * 100:.0f}%]"
            lines.append(
                f"| {idx} | `{m.model_spec}` | {m.pl_ordinal:.2f} ({m.pl_mu:.1f}±{m.pl_sigma:.1f}) "
                f"| {ci_str} | {m.avg_vp:.2f} | {m.avg_planets_claimed:.1f} | {m.avg_mecatol_rounds:.1f} "
                f"| {m.avg_techs_researched:.1f} | {teff} | {m.rule_compliance * 100:.1f}% "
                f"| {m.cache_hit_rate * 100:.1f}% | ${m.total_cost_usd:.4f} | {rel} |"
            )
        if self.head_to_head:
            lines.extend(["", "## Pairwise Head-to-Head (Row beats Column)", ""])
            model_keys = [m.model_spec for m in self.leaderboard if m.model_spec in self.head_to_head]
            if model_keys:
                short = {k: k.split(":")[-1].split("/")[-1][:18] for k in model_keys}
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


def build_duplicate_bridge_schedule(
    models: list[str],
    seeds: list[int],
    num_players: int,
    duplicate_bridge: bool = True,
    *,
    max_rounds: int = 9,
) -> list[MatchScheduleEntry]:
    """Generate a deterministic, balanced match schedule across seats/factions on each seed.

    - When `len(models) <= num_players`: rotates the lineup through all `num_players` factions.
    - When `len(models) > num_players`: generates balanced cyclic windows across ALL `len(models)`
      models so NO model is ever silently dropped!
    """
    if not models:
        raise ValueError("Tournament requires at least 1 model spec.")
    factions = default_factions_for_count(num_players)
    n_models = len(models)

    schedule: list[MatchScheduleEntry] = []
    for seed in seeds:
        if n_models <= num_players:
            lineup = [models[i % n_models] for i in range(num_players)]
            rotations = num_players if duplicate_bridge else 1
            for rot in range(rotations):
                rotated = lineup[rot:] + lineup[:rot]
                seat_specs = {factions[i]: rotated[i] for i in range(num_players)}
                fp = _match_fingerprint(seat_specs, seed, num_players, max_rounds)
                schedule.append(
                    MatchScheduleEntry(
                        match_id=f"tourney_s{seed}_r{rot}_{num_players}p_{fp}",
                        seed=seed,
                        rotation_idx=rot,
                        seat_specs=seat_specs,
                    )
                )
        else:
            # Balanced sliding windows so every model appears in equal seats across all factions!
            rotations = n_models if duplicate_bridge else math.ceil(n_models / num_players)
            for rot in range(rotations):
                start = rot if duplicate_bridge else (rot * num_players) % n_models
                window = [models[(start + i) % n_models] for i in range(num_players)]
                # Rotate seat assignment by `rot % num_players` to balance faction/seat exposure
                shift = rot % num_players
                rotated = window[shift:] + window[:shift]
                seat_specs = {factions[i]: rotated[i] for i in range(num_players)}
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
    schedule_idx: int,
    entry: MatchScheduleEntry,
    log_path: Path,
    num_players: int,
    max_rounds: int,
    verify_hashes: bool,
    judge: PromiseJudgeBackend | None,
) -> _CompletedMatchRecord | None:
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
        diplomacy = await asyncio.to_thread(analyze_match_diplomacy, log_path)
        judge_report = await evaluate_deal_reliability(log_path, judge)
        return _CompletedMatchRecord(
            schedule_idx=schedule_idx,
            entry=entry,
            log_path=log_path,
            resumed=True,
            analytics=analytics,
            diplomacy=diplomacy,
            judge_report=judge_report,
        )
    except (OSError, json.JSONDecodeError, ReplayVerificationError, ValueError, KeyError):
        return None


def _write_leaderboard_csv(path: Path, rows: list[ModelTournamentSummary]) -> None:
    fieldnames = [
        "rank", "model_spec", "seats_played", "wins", "win_rate", "win_rate_ci95_lo", "win_rate_ci95_hi",
        "avg_vp", "avg_rank", "pl_mu", "pl_sigma", "pl_ordinal", "rule_compliance", "fallbacks",
        "cache_hit_rate", "total_cost_usd", "cost_per_match_usd", "avg_planets_claimed",
        "avg_mecatol_rounds", "avg_techs_researched", "deal_reliability", "diplomacy_initiative",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for rank, m in enumerate(rows, start=1):
            lo, hi = m.win_rate_ci95
            w.writerow(
                {
                    "rank": rank,
                    "model_spec": m.model_spec,
                    "seats_played": m.seats_played,
                    "wins": m.wins,
                    "win_rate": round(m.win_rate, 4),
                    "win_rate_ci95_lo": round(lo, 4),
                    "win_rate_ci95_hi": round(hi, 4),
                    "avg_vp": round(m.avg_vp, 2),
                    "avg_rank": round(m.avg_rank, 2),
                    "pl_mu": round(m.pl_mu, 3),
                    "pl_sigma": round(m.pl_sigma, 3),
                    "pl_ordinal": round(m.pl_ordinal, 3),
                    "rule_compliance": round(m.rule_compliance, 4),
                    "fallbacks": m.fallbacks,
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


class TournamentRunner:
    """Executes multi-seed duplicate-bridge tournaments with concurrency, auto-resume, budget control, and Deal Judge."""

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
            max_rounds=cfg.max_rounds,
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

            # 1. Resume already-completed verified match logs (strictly verifying lineup + config!)
            if cfg.resume:
                resumed = await _try_load_resumed_match(
                    idx, entry, log_path, cfg.num_players, cfg.max_rounds, cfg.verify_resumed_hashes, cfg.judge
                )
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

                analytics = await asyncio.to_thread(analyze_match, log_path)
                diplomacy = await asyncio.to_thread(analyze_match_diplomacy, log_path)
                judge_report = await evaluate_deal_reliability(log_path, cfg.judge)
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

        failed_matches = 0
        raw_results: list[_CompletedMatchRecord | None] = []
        if cfg.concurrency <= 1:
            for idx, entry in enumerate(schedule):
                try:
                    raw_results.append(await _execute_one(idx, entry))
                except Exception:
                    failed_matches += 1
        else:
            tasks = [asyncio.create_task(_execute_one(idx, entry)) for idx, entry in enumerate(schedule)]
            gathered = await asyncio.gather(*tasks, return_exceptions=True)
            for item in gathered:
                if isinstance(item, BaseException):
                    failed_matches += 1
                else:
                    raw_results.append(item)

        # Aggregate strictly in deterministic schedule order so Plackett-Luce ratings are 100% reproducible!
        completed_records = sorted(
            (r for r in raw_results if r is not None),
            key=lambda r: r.schedule_idx,
        )
        match_logs: list[str] = []
        resumed_count = 0
        faction_accum: dict[str, list[int]] = {}  # fid -> [games, wins, vp_sum]
        all_pl_matches: list[list[tuple[str, int]]] = []

        for rec in completed_records:
            match_logs.append(str(rec.log_path))
            if rec.resumed:
                resumed_count += 1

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
                if is_win:
                    ms.wins += 1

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
        # Compute pairwise head-to-head dominance matrix across all shared matches (strictly lower rank = 1, tie = 0.5)
        h2h_raw: dict[str, dict[str, list[float]]] = {}  # a -> b -> [wins, games]
        for pl_match in all_pl_matches:
            n_entries = len(pl_match)
            for i in range(n_entries):
                ma, ra = pl_match[i]
                for j in range(n_entries):
                    if i == j:
                        continue
                    mb, rb = pl_match[j]
                    if ma == mb:
                        continue
                    cell = h2h_raw.setdefault(ma, {}).setdefault(mb, [0.0, 0.0])
                    cell[1] += 1.0
                    if ra < rb:
                        cell[0] += 1.0
                    elif ra == rb:
                        cell[0] += 0.5
        head_to_head: dict[str, dict[str, dict[str, float | int]]] = {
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
        )

        (cfg.out_dir / "leaderboard.json").write_text(
            json.dumps(t_report.to_dict(), indent=2), encoding="utf-8"
        )
        (cfg.out_dir / "leaderboard.md").write_text(t_report.to_markdown(), encoding="utf-8")
        _write_leaderboard_csv(cfg.out_dir / "leaderboard.csv", ordered)
        return t_report
