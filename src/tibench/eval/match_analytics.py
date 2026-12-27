"""Strategic & tactical match analytics extracted deterministically from TI4-Bench .jsonl logs."""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from tibench.harness.metrics import compliance_from_counts, trace_compliance

logger = logging.getLogger(__name__)

# Tool-calling / interface errors where the model failed to produce a valid tool invocation or option ID.
FORMAT_ERROR_CODES: frozenset[str] = frozenset(
    {
        "NO_TOOL_CALL",
        "AMBIGUOUS_TOOL_CALL",
        "MALFORMED_TOOL_JSON",
        "UNKNOWN_TOOL",
        "SCHEMA_VALIDATION_ERROR",
        "INVALID_OPTION_ID",
        "MODEL_OUTPUT_ERROR",
    }
)

# Non-compliance / infrastructure / internal errors kept separate from format & rules rejections.
NON_COMPLIANCE_ERROR_CODES: frozenset[str] = frozenset(
    {
        "API_ERROR",
        "OUTPUT_TRUNCATED",
        "MODEL_REFUSAL",
        "ENGINE_EXCEPTION",
        "INTERNAL_ERROR",
    }
)


def classify_rejection_error(code: str, error_class: str | None = None) -> Literal["format", "rules", "other"]:
    """Classify a `validation_error.error` code into ``"format"``, ``"rules"``, or ``"other"``.

    - ``"format"``: tool-calling / JSON / Pydantic schema / option-ID errors.
    - ``"rules"``: game-state / legal-domain / phase / turn-budget / semantic-argument errors
      (including ``INVALID_TOOL_ARGS``, emitted after schema validation passes).
    - ``"other"``: non-compliance outcomes (truncation, refusal, API infra failure, engine/internal exception).
    """
    if error_class in ("infra", "truncation", "refusal") or code in NON_COMPLIANCE_ERROR_CODES:
        return "other"
    if code in FORMAT_ERROR_CODES:
        return "format"
    return "rules"


@dataclass
class PlayerStrategicProfile:
    faction: str
    agent_label: str = ""
    vp_final: int = 0
    rank: int = 0
    won: bool = False
    vp_by_round: dict[int, int] = field(default_factory=dict)
    vp_gain_rounds: list[int] = field(default_factory=list)
    vp_sources: dict[str, int] = field(default_factory=dict)
    activations_total: int = 0
    activations_productive: int = 0
    fleet_moves: int = 0
    planets_claimed: int = 0
    combats_initiated: int = 0
    combats_defended: int = 0
    combats_won: int = 0
    mecatol_claimed: bool = False
    mecatol_control_rounds: int = 0
    productions: int = 0
    techs_researched: int = 0
    action_cards_played: int = 0
    transactions_accepted: int = 0  # accepted deals this seat participated in (proposer or target)
    llm_calls: int = 0
    auto_resolved: int = 0
    legal_actions: int = 0  # rule_compliance numerator (see tibench.harness.metrics.compliance_from_counts)
    illegal_attempts: int = 0
    fallbacks_used: int = 0
    api_errors: int = 0
    truncated_outputs: int = 0
    refusals: int = 0
    format_rejections: int = 0
    rules_rejections: int = 0
    rejections_by_code: dict[str, int] = field(default_factory=dict)
    rejections_by_decision: dict[str, dict[str, int]] = field(default_factory=dict)
    other_errors: dict[str, int] = field(default_factory=dict)
    cost_unknown_calls: int = 0  # model calls whose trace had cost_usd=null (unknown pricing)
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    calls_by_decision: dict[str, int] = field(default_factory=dict)
    input_tokens_by_decision: dict[str, int] = field(default_factory=dict)
    output_tokens_by_decision: dict[str, int] = field(default_factory=dict)
    cost_by_decision: dict[str, float] = field(default_factory=dict)

    @property
    def total_rejections(self) -> int:
        return self.format_rejections + self.rules_rejections

    @property
    def tactic_efficiency(self) -> float | None:
        if self.activations_total <= 0:
            return None
        return self.activations_productive / self.activations_total

    @property
    def combat_win_rate(self) -> float | None:
        total = self.combats_initiated + self.combats_defended
        if total <= 0:
            return None
        return self.combats_won / total

    @property
    def objective_tempo(self) -> float | None:
        """Mean round in which each VP was earned (lower = faster VP tempo)."""
        if not self.vp_gain_rounds:
            return None
        return sum(self.vp_gain_rounds) / len(self.vp_gain_rounds)

    @property
    def rule_compliance(self) -> float | None:
        """legal / (legal + illegal) game actions (harness definition); ``None`` without samples."""
        return compliance_from_counts(self.legal_actions, self.illegal_attempts)

    @property
    def compliance_samples(self) -> int:
        return self.legal_actions + self.illegal_attempts

    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    @property
    def cache_hit_rate(self) -> float:
        tot = self.total_input_tokens
        return self.cache_read_tokens / tot if tot > 0 else 0.0

    @property
    def cost_known(self) -> bool:
        return self.cost_unknown_calls == 0

    @property
    def duration_s(self) -> float:
        return self.total_latency_ms / 1000.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.llm_calls if self.llm_calls > 0 else 0.0

    def to_dict(self, rounds_played: int) -> dict[str, Any]:
        return {
            "faction": self.faction,
            "agent_label": self.agent_label,
            "vp_final": self.vp_final,
            "rank": self.rank,
            "won": self.won,
            "vp_by_round": dict(self.vp_by_round),
            "vp_sources": dict(self.vp_sources),
            "vp_per_round": round(self.vp_final / max(1, rounds_played), 2),
            "objective_tempo": round(self.objective_tempo, 2) if self.objective_tempo is not None else None,
            "activations_total": self.activations_total,
            "activations_productive": self.activations_productive,
            "tactic_efficiency": round(self.tactic_efficiency, 4) if self.tactic_efficiency is not None else None,
            "fleet_moves": self.fleet_moves,
            "planets_claimed": self.planets_claimed,
            "expansion_rate": round(self.planets_claimed / max(1, rounds_played), 2),
            "combats_initiated": self.combats_initiated,
            "combats_defended": self.combats_defended,
            "combats_won": self.combats_won,
            "combat_win_rate": round(self.combat_win_rate, 4) if self.combat_win_rate is not None else None,
            "mecatol_claimed": self.mecatol_claimed,
            "mecatol_control_rounds": self.mecatol_control_rounds,
            "productions": self.productions,
            "techs_researched": self.techs_researched,
            "action_cards_played": self.action_cards_played,
            "transactions_accepted": self.transactions_accepted,
            "llm_calls": self.llm_calls,
            "auto_resolved": self.auto_resolved,
            "legal_actions": self.legal_actions,
            "illegal_attempts": self.illegal_attempts,
            "fallbacks_used": self.fallbacks_used,
            "api_errors": self.api_errors,
            "truncated_outputs": self.truncated_outputs,
            "refusals": self.refusals,
            "format_rejections": self.format_rejections,
            "rules_rejections": self.rules_rejections,
            "rejections_by_code": dict(sorted(self.rejections_by_code.items(), key=lambda kv: (-kv[1], kv[0]))),
            "rejections_by_decision": {
                dec: dict(sorted(codes.items(), key=lambda kv: (-kv[1], kv[0])))
                for dec, codes in sorted(self.rejections_by_decision.items())
            },
            "other_errors": dict(sorted(self.other_errors.items(), key=lambda kv: (-kv[1], kv[0]))),
            "rule_compliance": round(self.rule_compliance, 4) if self.rule_compliance is not None else None,
            "input_tokens": self.input_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "total_input_tokens": self.total_input_tokens,
            "output_tokens": self.output_tokens,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "cost_usd": round(self.cost_usd, 6),
            "cost_known": self.cost_known,
            "total_latency_ms": round(self.total_latency_ms, 1),
            "duration_s": round(self.duration_s, 2),
            "avg_latency_ms": round(self.avg_latency_ms, 1),
            "calls_by_decision": dict(sorted(self.calls_by_decision.items(), key=lambda kv: (-kv[1], kv[0]))),
            "cost_by_decision": {
                k: round(v, 6) for k, v in sorted(self.cost_by_decision.items(), key=lambda kv: (-kv[1], kv[0]))
            },
        }


@dataclass
class MatchAnalyticsReport:
    match_id: str
    seed: int
    num_players: int
    rounds_played: int
    total_events: int
    completed: bool
    winner: str | None
    final_rankings: list[str]
    agendas_resolved: int
    total_combats: int
    per_player: dict[str, PlayerStrategicProfile] = field(default_factory=dict)
    total_transactions_accepted: int = 0
    # "replay" = VPs reconstructed via engine apply_event (authoritative); "events" = best-effort mirror
    vp_authority: str = "events"
    vp_discrepancies: list[str] = field(default_factory=list)
    # GAME_ENDED reason ("vp_threshold_reached", "max_rounds_reached", "public_objectives_exhausted", ...)
    end_reason: str | None = None

    @property
    def vp_consistent(self) -> bool:
        return not self.vp_discrepancies

    @property
    def winner_label(self) -> str | None:
        if self.winner and self.winner in self.per_player:
            return self.per_player[self.winner].agent_label or None
        return None

    @property
    def total_planets_claimed(self) -> int:
        return sum(p.planets_claimed for p in self.per_player.values())

    @property
    def total_format_rejections(self) -> int:
        return sum(p.format_rejections for p in self.per_player.values())

    @property
    def total_rules_rejections(self) -> int:
        return sum(p.rules_rejections for p in self.per_player.values())

    @property
    def total_rejections(self) -> int:
        return self.total_format_rejections + self.total_rules_rejections

    @property
    def rejections_by_code(self) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for p in self.per_player.values():
            counts.update(p.rejections_by_code)
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    @property
    def rejections_by_decision(self) -> dict[str, dict[str, int]]:
        merged: dict[str, Counter[str]] = {}
        for p in self.per_player.values():
            for dec, codes in p.rejections_by_decision.items():
                merged.setdefault(dec, Counter()).update(codes)
        return {
            dec: dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))
            for dec, c in sorted(merged.items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))
        }

    @property
    def other_errors_by_code(self) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for p in self.per_player.values():
            counts.update(p.other_errors)
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    @property
    def total_llm_calls(self) -> int:
        return sum(p.llm_calls for p in self.per_player.values())

    @property
    def total_auto_resolved(self) -> int:
        return sum(p.auto_resolved for p in self.per_player.values())

    @property
    def total_input_tokens(self) -> int:
        return sum(p.total_input_tokens for p in self.per_player.values())

    @property
    def total_cache_read_tokens(self) -> int:
        return sum(p.cache_read_tokens for p in self.per_player.values())

    @property
    def total_cache_write_tokens(self) -> int:
        return sum(p.cache_write_tokens for p in self.per_player.values())

    @property
    def total_uncached_input_tokens(self) -> int:
        return sum(p.input_tokens for p in self.per_player.values())

    @property
    def total_output_tokens(self) -> int:
        return sum(p.output_tokens for p in self.per_player.values())

    @property
    def total_cost_usd(self) -> float:
        return sum(p.cost_usd for p in self.per_player.values())

    @property
    def cost_known(self) -> bool:
        return all(p.cost_known for p in self.per_player.values())

    @property
    def total_latency_ms(self) -> float:
        return sum(p.total_latency_ms for p in self.per_player.values())

    @property
    def duration_s(self) -> float:
        return self.total_latency_ms / 1000.0

    @property
    def overall_cache_hit_rate(self) -> float:
        tot = self.total_input_tokens
        return self.total_cache_read_tokens / tot if tot > 0 else 0.0

    @property
    def decision_cost_breakdown(self) -> dict[str, dict[str, Any]]:
        calls: Counter[str] = Counter()
        in_toks: Counter[str] = Counter()
        out_toks: Counter[str] = Counter()
        costs: dict[str, float] = {}
        for p in self.per_player.values():
            calls.update(p.calls_by_decision)
            in_toks.update(p.input_tokens_by_decision)
            out_toks.update(p.output_tokens_by_decision)
            for dk, c in p.cost_by_decision.items():
                costs[dk] = costs.get(dk, 0.0) + c
        tot_calls = max(1, sum(calls.values()))
        tot_cost = sum(costs.values())
        return {
            dk: {
                "calls": cnt,
                "pct_calls": round(cnt / tot_calls, 4),
                "input_tokens": in_toks[dk],
                "output_tokens": out_toks[dk],
                "cost_usd": round(costs.get(dk, 0.0), 6),
                "pct_cost": round(costs.get(dk, 0.0) / tot_cost, 4) if tot_cost > 0 else 0.0,
            }
            for dk, cnt in sorted(calls.items(), key=lambda kv: (-kv[1], kv[0]))
        }

    def to_dict(self) -> dict[str, Any]:
        by_code = self.rejections_by_code
        fmt_codes = {k: v for k, v in by_code.items() if classify_rejection_error(k) == "format"}
        rule_codes = {k: v for k, v in by_code.items() if classify_rejection_error(k) == "rules"}
        return {
            "match_id": self.match_id,
            "seed": self.seed,
            "num_players": self.num_players,
            "rounds_played": self.rounds_played,
            "total_events": self.total_events,
            "completed": self.completed,
            "winner": self.winner,
            "winner_label": self.winner_label,
            "end_reason": self.end_reason,
            "final_rankings": list(self.final_rankings),
            "agendas_resolved": self.agendas_resolved,
            "total_combats": self.total_combats,
            "total_planets_claimed": self.total_planets_claimed,
            "total_transactions_accepted": self.total_transactions_accepted,
            "rejections": {
                "total": self.total_rejections,
                "format": self.total_format_rejections,
                "rules": self.total_rules_rejections,
                "by_code": by_code,
                "by_category": {"format": fmt_codes, "rules": rule_codes},
                "by_decision": self.rejections_by_decision,
                "other_errors": self.other_errors_by_code,
            },
            "cost_summary": {
                "total_llm_calls": self.total_llm_calls,
                "total_auto_resolved": self.total_auto_resolved,
                "input_tokens": self.total_uncached_input_tokens,
                "cache_read_tokens": self.total_cache_read_tokens,
                "cache_write_tokens": self.total_cache_write_tokens,
                "total_input_tokens": self.total_input_tokens,
                "output_tokens": self.total_output_tokens,
                "cache_hit_rate": round(self.overall_cache_hit_rate, 4),
                "total_cost_usd": round(self.total_cost_usd, 6),
                "cost_known": self.cost_known,
                "total_latency_ms": round(self.total_latency_ms, 1),
                "duration_s": round(self.duration_s, 2),
                "by_decision": self.decision_cost_breakdown,
            },
            "vp_authority": self.vp_authority,
            "vp_consistent": self.vp_consistent,
            "vp_discrepancies": list(self.vp_discrepancies),
            "per_player": {k: v.to_dict(self.rounds_played) for k, v in self.per_player.items()},
        }

    def to_markdown(self) -> str:
        ordered = sorted(self.per_player.values(), key=lambda p: (p.rank if p.rank > 0 else 99, -p.vp_final, p.faction))
        winner_str = f"`{self.winner}`"
        if self.winner_label:
            winner_str += f" (`{self.winner_label}`)"
        if self.winner and self.winner in self.per_player:
            winner_str += f", {self.per_player[self.winner].vp_final} VP"
        lines = [
            f"# Match Analytics: `{self.match_id}`",
            "",
            f"- **Seed:** {self.seed} | **Players:** {self.num_players} | **Rounds:** {self.rounds_played} | **Winner:** {winner_str} ({self.end_reason or '?'})",
            f"- **Events:** {self.total_events} | **Planets Claimed:** {self.total_planets_claimed} | **Combats:** {self.total_combats} | **Accepted Deals:** {self.total_transactions_accepted} | **Agendas Resolved:** {self.agendas_resolved}",
            f"- **Rejections:** {self.total_rejections} total ({self.total_format_rejections} format, {self.total_rules_rejections} rules)",
        ]
        other_errs = self.other_errors_by_code
        total_fb = sum(p.fallbacks_used for p in ordered)
        if other_errs or total_fb:
            parts = [f"{k}={v}" for k, v in other_errs.items()]
            if total_fb:
                parts.append(f"fallbacks={total_fb}")
            lines.append(f"- **Non-compliance / Fallbacks:** {', '.join(parts)}")
        if self.vp_discrepancies:
            lines.append(f"- **VP accounting discrepancies ({self.vp_authority}):** " + "; ".join(self.vp_discrepancies))

        lines += [
            "",
            "| Rank | Faction | Agent | VP | Tempo | Planets | Deals | Tactic Eff. | Combat W% | Techs | Rule Comp. | Rej (Fmt/Rule) | Cost ($) |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for p in ordered:
            tempo = f"R{p.objective_tempo:.1f}" if p.objective_tempo is not None else "—"
            teff = f"{p.tactic_efficiency * 100:.0f}%" if p.tactic_efficiency is not None else "—"
            cwr = f"{p.combat_win_rate * 100:.0f}%" if p.combat_win_rate is not None else "—"
            rc = f"{p.rule_compliance * 100:.1f}%" if p.rule_compliance is not None else "—"
            rej = f"{p.total_rejections} ({p.format_rejections}/{p.rules_rejections})"
            lines.append(
                f"| {p.rank or '-'} | `{p.faction}` | `{p.agent_label or '-'}` | {p.vp_final} | {tempo} "
                f"| {p.planets_claimed} | {p.transactions_accepted} | {teff} | {cwr} | {p.techs_researched} "
                f"| {rc} | {rej} | ${p.cost_usd:.4f} |"
            )

        # --- VP Sources ---
        vp_cols = _ordered_vp_sources(ordered)
        lines += ["", "## VP Sources", ""]
        if vp_cols:
            lines.append("| Faction | Agent | VP | " + " | ".join(vp_cols) + " |")
            lines.append("|---|---|---:|" + "---:|" * len(vp_cols))
            for p in ordered:
                vals = " | ".join(str(p.vp_sources.get(src, 0)) for src in vp_cols)
                lines.append(f"| `{p.faction}` | `{p.agent_label or '-'}` | {p.vp_final} | {vals} |")
        else:
            lines.append("_No VPs scored._")

        # --- Rejections Breakdown ---
        by_code = self.rejections_by_code
        lines += ["", "## Rejections", ""]
        if by_code:
            factions = [p.faction for p in ordered]
            lines.append("### By Error Code (Format vs Rules)")
            lines.append("")
            lines.append("| Category | Error Code | Total | " + " | ".join(f"`{f}`" for f in factions) + " |")
            lines.append("|---|---|---:|" + "---:|" * len(factions))
            code_rows = sorted(
                by_code.items(),
                key=lambda kv: (0 if classify_rejection_error(kv[0]) == "format" else 1, -kv[1], kv[0]),
            )
            for code, total in code_rows:
                cat = classify_rejection_error(code)
                seat_vals = " | ".join(str(self.per_player[f].rejections_by_code.get(code, 0)) for f in factions)
                lines.append(f"| {cat} | `{code}` | {total} | {seat_vals} |")

            by_dec = self.rejections_by_decision
            if by_dec:
                lines += [
                    "",
                    "### By Decision Type",
                    "",
                    "| Decision Kind | Total | Format | Rules | By Seat | Error Codes |",
                    "|---|---:|---:|---:|---|---|",
                ]
                for dec, codes in by_dec.items():
                    tot = sum(codes.values())
                    fmt_n = sum(v for k, v in codes.items() if classify_rejection_error(k) == "format")
                    rule_n = tot - fmt_n
                    seat_parts = [
                        f"`{p.faction}`={sum(p.rejections_by_decision[dec].values())}"
                        for p in ordered
                        if dec in p.rejections_by_decision
                    ]
                    code_parts = [f"`{k}`={v}" for k, v in codes.items()]
                    lines.append(
                        f"| `{dec}` | {tot} | {fmt_n} | {rule_n} | {', '.join(seat_parts)} | {', '.join(code_parts)} |"
                    )
        else:
            lines.append("_No rejected actions._")

        # --- Cost, Tokens, Prompt Caching & Decision Breakdown (#15) ---
        if self.total_llm_calls > 0:
            lines += [
                "",
                "## Cost, Tokens & Prompt Caching",
                "",
                f"- **LLM Calls:** {self.total_llm_calls} (auto-resolved: {self.total_auto_resolved}) "
                f"| **Total Input:** {self.total_input_tokens:,} (uncached: {self.total_uncached_input_tokens:,}, "
                f"cache read: {self.total_cache_read_tokens:,}, cache write: {self.total_cache_write_tokens:,}) "
                f"| **Output:** {self.total_output_tokens:,}",
                f"- **Cache Hit Rate:** {self.overall_cache_hit_rate * 100:.1f}% "
                f"| **Total Cost:** ${self.total_cost_usd:.4f}{'' if self.cost_known else ' (partial; unpriced calls)'} "
                f"| **Sum Latency:** {self.duration_s:.1f}s ({self.duration_s / 60.0:.1f} min)",
                "",
                "| Faction | Agent | Calls | Auto | Uncached In | Cache Read | Cache Write | Output | Cache Hit% | Cost ($) | Latency (s) | Avg (ms) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for p in ordered:
                if p.llm_calls == 0 and p.auto_resolved == 0:
                    continue
                c_str = f"${p.cost_usd:.4f}" + ("" if p.cost_known else "*")
                lines.append(
                    f"| `{p.faction}` | `{p.agent_label or '-'}` | {p.llm_calls} | {p.auto_resolved} "
                    f"| {p.input_tokens:,} | {p.cache_read_tokens:,} | {p.cache_write_tokens:,} "
                    f"| {p.output_tokens:,} | {p.cache_hit_rate * 100:.1f}% | {c_str} "
                    f"| {p.duration_s:.1f} | {p.avg_latency_ms:.0f} |"
                )
            dec_brk = self.decision_cost_breakdown
            if dec_brk:
                lines += [
                    "",
                    "### Calls & Cost by Decision Kind",
                    "",
                    "| Decision Kind | Calls | % Calls | Input Tokens | Output Tokens | Cost ($) | % Cost |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
                for dk, info in dec_brk.items():
                    lines.append(
                        f"| `{dk}` | {info['calls']} | {info['pct_calls'] * 100:.1f}% "
                        f"| {info['input_tokens']:,} | {info['output_tokens']:,} "
                        f"| ${info['cost_usd']:.4f} | {info['pct_cost'] * 100:.1f}% |"
                    )

        lines.append("")
        return "\n".join(lines)


_SUPPORT_NOTE_SUFFIX = ":support_for_the_throne"


class _VPLedger:
    """Per-player VP accounting that keeps `vp_sources` and running totals strictly in sync."""

    def __init__(self) -> None:
        self.vp: dict[str, int] = {}
        self.sources: dict[str, dict[str, int]] = {}
        self.gain_rounds: dict[str, list[int]] = {}
        self.by_round: dict[str, dict[int, int]] = {}

    def ensure(self, fid: str) -> None:
        if fid not in self.vp:
            self.vp[fid] = 0
            self.sources[fid] = {}
            self.gain_rounds[fid] = []
            self.by_round[fid] = {}

    def credit(self, fid: str, src: str, delta: int, rnd: int) -> None:
        """Apply an engine-style VP delta (floored at 0 like `apply_event`) and attribute the real change."""
        if delta == 0:
            return
        self.ensure(fid)
        old = self.vp[fid]
        new = max(0, old + delta)
        self.record(fid, src, new - old, rnd)

    def record(self, fid: str, src: str, actual_delta: int, rnd: int) -> None:
        """Record an already-applied VP change (no flooring)."""
        if actual_delta == 0:
            return
        self.ensure(fid)
        self.vp[fid] += actual_delta
        self.sources[fid][src] = self.sources[fid].get(src, 0) + actual_delta
        if actual_delta > 0:
            self.gain_rounds[fid].extend([rnd] * actual_delta)
        self.by_round[fid][rnd] = self.vp[fid]

    def snapshot_round(self, rnd: int) -> None:
        for fid, v in self.vp.items():
            self.by_round[fid][rnd] = v


def _vp_source_for_event(et: str, payload: dict[str, Any]) -> str:
    if et == "OBJECTIVE_SCORED":
        from tibench.rules.cards import OBJECTIVES

        odef = OBJECTIVES.get(str(payload.get("objective_id") or ""))
        return odef.stage.value if odef is not None else "objective"
    if et == "CUSTODIANS_CLAIMED":
        return "custodians"
    if et in ("TRANSACTION_RESOLVED", "PROMISSORY_NOTE_RETURNED"):
        return "support"
    if et == "PLANET_CLAIMED":
        return "agenda"  # Holy Planet of Ixth changes hands
    if et == "VP_CHANGED":
        reason = str(payload.get("reason") or "other")
        if "rider" in reason:
            return "action_card"
        if "imperial" in reason:
            return "imperial"
        return "agenda"
    return "other"


def analyze_match(log_path: str | Path) -> MatchAnalyticsReport:
    """Compute detailed strategic, tactical, and telemetry analytics from any TI4-Bench .jsonl log.

    VP accounting is authoritative: when the header carries a full ``initial_state`` the log is
    replayed through the engine's own ``apply_event`` and every per-player VP delta is attributed to a
    source, so ``vp_final`` always equals the replayed state's VP and ``sum(vp_sources) == vp_final``.
    For partial/synthetic logs where replay is impossible a best-effort event-stream mirror of the
    engine rules is used instead (``vp_authority == "events"``). Any mismatch between ``vp_sources``,
    the running total, and the ``GAME_ENDED`` VPs is logged and listed in ``vp_discrepancies``.
    """
    from tibench.engine.events import apply_event
    from tibench.engine.models import AuthoritativeState, EventEnvelope

    path = Path(log_path)
    match_id = path.stem
    seed = 0
    num_players = 0
    rounds_played = 1
    total_events = 0
    completed = False
    end_reason: str | None = None
    winner: str | None = None
    final_rankings: list[str] = []
    agendas_resolved = 0
    total_combats = 0
    total_transactions_accepted = 0
    game_end_vps: dict[str, int] | None = None

    profiles: dict[str, PlayerStrategicProfile] = {}
    # Event-stream mirror of the engine VP rules (fallback when replay is impossible)
    heur = _VPLedger()
    heur_support_from: dict[str, set[str]] = {}
    pending_tx: dict[str, Any] | None = None
    holy_planet_id: str | None = None
    # Authoritative replay ledger
    replay = _VPLedger()
    replay_state: AuthoritativeState | None = None
    replay_error: str | None = None

    mecatol_owner: str | None = None
    mecatol_counted_rounds: set[int] = set()
    # Track whether each player's most recent activation had a non-empty move, landing, or production
    open_activation_productive: dict[str, bool] = {}

    def ensure(fid: str) -> PlayerStrategicProfile:
        if fid not in profiles:
            profiles[fid] = PlayerStrategicProfile(faction=fid)
            heur.ensure(fid)
            replay.ensure(fid)
        return profiles[fid]

    def heur_support_transfer(sender: str, receiver: str, bundle: dict[str, Any], rnd: int) -> None:
        # Mirrors tibench.engine.events._transfer_bundle Support-for-the-Throne handling
        for note in bundle.get("promissory_notes") or []:
            note_s = str(note)
            if not note_s.endswith(_SUPPORT_NOTE_SUFFIX):
                continue
            issuer = note_s.split(":", 1)[0]
            ensure(receiver)
            ensure(sender)
            r_sup = heur_support_from.setdefault(receiver, set())
            s_sup = heur_support_from.setdefault(sender, set())
            if receiver != issuer and issuer not in r_sup:
                r_sup.add(issuer)
                heur.credit(receiver, "support", 1, rnd)
            elif receiver == issuer and issuer in s_sup:
                s_sup.discard(issuer)
                heur.credit(sender, "support", -1, rnd)

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rt = rec.get("record_type")

            if rt == "match_header":
                match_id = rec.get("match_id", match_id)
                seed = int(rec.get("seed", 0))
                num_players = int(rec.get("num_players", 0))
                labels = rec.get("agent_labels") or {}
                init_state = rec.get("initial_state") or {}
                for fid in init_state.get("players") or {}:
                    prof = ensure(fid)
                    prof.agent_label = str(labels.get(fid, ""))
                    prof.vp_by_round[1] = 0
                try:
                    replay_state = AuthoritativeState.model_validate(init_state)
                except Exception as exc:  # partial/synthetic header -> event-stream fallback
                    replay_state = None
                    replay_error = f"initial_state not replayable: {type(exc).__name__}"
                else:
                    for fid_e, pl in replay_state.players.items():
                        ensure(fid_e.value)
                        if pl.vp:
                            replay.record(fid_e.value, "initial", pl.vp, 1)
                            heur.record(fid_e.value, "initial", pl.vp, 1)
            elif rt == "event":
                total_events += 1
                et = rec.get("event_type")
                rnd = int(rec.get("round", rounds_played))
                rounds_played = max(rounds_played, rnd)
                p = rec.get("payload") or {}

                # --- Authoritative replay VP attribution ---
                if replay_state is not None:
                    try:
                        before = {f.value: pl.vp for f, pl in replay_state.players.items()}
                        apply_event(replay_state, EventEnvelope.model_validate(rec))
                        src_k = _vp_source_for_event(str(et), p)
                        for f, pl in replay_state.players.items():
                            d = pl.vp - before.get(f.value, 0)
                            if d:
                                ensure(f.value)
                                replay.record(f.value, src_k, d, rnd)
                    except Exception as exc:
                        replay_error = f"replay failed at seq={rec.get('seq')} ({et}): {type(exc).__name__}: {exc}"
                        replay_state = None

                if et == "PHASE_CHANGED":
                    new_rnd = int(p.get("round", rnd))
                    if new_rnd > rnd or p.get("phase") == "status":
                        # Snapshot VP at end of round / status
                        heur.snapshot_round(rnd)
                        replay.snapshot_round(rnd)
                    if p.get("phase") == "status" and mecatol_owner is not None and rnd not in mecatol_counted_rounds:
                        mecatol_counted_rounds.add(rnd)
                        ensure(mecatol_owner).mecatol_control_rounds += 1

                elif et == "TURN_ADVANCED":
                    # Flush completed tactical activations so off-turn Warfare secondary doesn't leak credit!
                    for afid, prod in list(open_activation_productive.items()):
                        if prod and afid in profiles:
                            profiles[afid].activations_productive += 1
                    open_activation_productive.clear()

                elif et == "SYSTEM_ACTIVATED":
                    fid = p.get("faction")
                    if fid:
                        prof = ensure(fid)
                        if fid in open_activation_productive and open_activation_productive[fid]:
                            prof.activations_productive += 1
                        prof.activations_total += 1
                        open_activation_productive[fid] = False

                elif et == "SHIPS_MOVED":
                    fid = p.get("faction")
                    if fid and p.get("moves"):
                        ensure(fid).fleet_moves += 1
                        if fid in open_activation_productive:
                            open_activation_productive[fid] = True

                elif et == "UNITS_LANDED":
                    fid = p.get("faction")
                    if fid and fid in open_activation_productive:
                        open_activation_productive[fid] = True

                elif et == "UNITS_PRODUCED":
                    fid = p.get("faction")
                    if fid:
                        ensure(fid).productions += 1
                        if fid in open_activation_productive:
                            open_activation_productive[fid] = True

                elif et == "PLANET_CLAIMED":
                    fid = p.get("faction")
                    if fid:
                        ensure(fid).planets_claimed += 1
                        pid_c = p.get("planet_id")
                        if pid_c == "mecatol_rex":
                            mecatol_owner = fid
                        if holy_planet_id is not None and pid_c == holy_planet_id:
                            prev_o = p.get("previous_owner")
                            if prev_o and prev_o != fid:
                                ensure(prev_o)
                                heur.credit(prev_o, "agenda", -1, rnd)
                            if prev_o != fid:
                                heur.credit(fid, "agenda", 1, rnd)

                elif et == "CUSTODIANS_CLAIMED":
                    fid = p.get("faction")
                    if fid:
                        prof = ensure(fid)
                        prof.mecatol_claimed = True
                        mecatol_owner = fid
                        heur.credit(fid, "custodians", 1, rnd)

                elif et == "OBJECTIVE_SCORED":
                    fid = p.get("faction")
                    gain = int(p.get("vp_gained", 1))
                    if fid and gain:
                        ensure(fid)
                        heur.credit(fid, _vp_source_for_event("OBJECTIVE_SCORED", p), gain, rnd)

                elif et == "VP_CHANGED":
                    fid = p.get("faction")
                    delta = int(p.get("delta", 0))
                    if fid:
                        ensure(fid)
                        heur.credit(fid, _vp_source_for_event("VP_CHANGED", p), delta, rnd)

                elif et in ("TRANSACTION_PROPOSED", "TRANSACTION_COUNTERED"):
                    tx = p.get("transaction")
                    pending_tx = tx if isinstance(tx, dict) else None

                elif et == "TRANSACTION_RESOLVED":
                    # The engine applies the *pending* transaction's bundles (not the resolve payload).
                    tx = pending_tx
                    pending_tx = None
                    if p.get("accepted") and not p.get("failed"):
                        total_transactions_accepted += 1
                        if tx is None:
                            tx = p  # Legacy logs: bundles echoed in the resolve payload
                        prop = tx.get("proposer") or p.get("proposer")
                        targ = tx.get("target") or p.get("target")
                        if prop:
                            ensure(prop).transactions_accepted += 1
                        if targ and targ != prop:
                            ensure(targ).transactions_accepted += 1
                        if prop and targ:
                            heur_support_transfer(prop, targ, tx.get("offer") or {}, rnd)
                            heur_support_transfer(targ, prop, tx.get("request") or {}, rnd)

                elif et == "PROMISSORY_NOTE_RETURNED":
                    holder = p.get("holder")
                    issuer = p.get("issuer")
                    if holder and issuer and p.get("revoke_support"):
                        ensure(holder)
                        sup = heur_support_from.setdefault(holder, set())
                        if issuer in sup:
                            sup.discard(issuer)
                            heur.credit(holder, "support", -1, rnd)

                elif et == "COMBAT_STARTED":
                    total_combats += 1
                    att = p.get("attacker")
                    dfn = p.get("defender")
                    if att:
                        ensure(att).combats_initiated += 1
                    if dfn:
                        ensure(dfn).combats_defended += 1

                elif et == "COMBAT_ENDED":
                    win = p.get("winner")
                    if win and win in profiles:
                        profiles[win].combats_won += 1

                elif et == "TECH_RESEARCHED":
                    fid = p.get("faction")
                    if fid:
                        ensure(fid).techs_researched += 1

                elif et == "ACTION_CARD_PLAYED":
                    fid = p.get("faction")
                    if fid:
                        ensure(fid).action_cards_played += 1

                elif et == "LAW_ENACTED":
                    # Legacy/synthetic logs only; the engine reports laws via AGENDA_RESOLVED.enacted_law
                    if p.get("agenda_id") == "holy_planet_of_ixth":
                        holy_planet_id = str(p.get("elected_outcome") or "") or None

                elif et == "LAW_DISCARDED":
                    if p.get("agenda_id") == "holy_planet_of_ixth":
                        holy_planet_id = None

                elif et == "AGENDA_RESOLVED":
                    agendas_resolved += 1
                    law = p.get("enacted_law")
                    if isinstance(law, dict) and law.get("agenda_id") == "holy_planet_of_ixth":
                        holy_planet_id = str(law.get("elected_outcome") or "") or None

                elif et == "GAME_ENDED":
                    completed = True
                    end_reason = str(p.get("reason")) if p.get("reason") else None
                    winner = p.get("winner")
                    final_rankings = list(p.get("final_rankings") or [])
                    if p.get("vps"):
                        game_end_vps = {str(f): int(v) for f, v in p["vps"].items()}

            elif rt == "llm_trace":
                fid = rec.get("player_id")
                if not fid:
                    continue
                prof = ensure(fid)
                if not prof.agent_label:
                    prov = rec.get("provider")
                    mid = rec.get("model_id")
                    if prov and mid:
                        prof.agent_label = f"{prov}:{mid}"
                    elif mid:
                        prof.agent_label = str(mid)
                verr = rec.get("validation_error")
                err_class = rec.get("error_class")
                is_api_error = bool(rec.get("api_error")) or (
                    isinstance(verr, dict) and verr.get("error") == "API_ERROR"
                )
                if rec.get("auto_resolved"):
                    prof.auto_resolved += 1
                    continue
                if rec.get("fallback_used"):
                    prof.fallbacks_used += 1
                elif is_api_error:
                    # Transport/provider failure: no model response, so not a rule-compliance sample
                    prof.api_errors += 1
                else:
                    prof.llm_calls += 1
                    dk_cost = str(rec.get("decision_kind") or "unknown")
                    prof.calls_by_decision[dk_cost] = prof.calls_by_decision.get(dk_cost, 0) + 1
                    call_in = (
                        int(rec.get("input_tokens") or 0)
                        + int(rec.get("cache_read_tokens") or 0)
                        + int(rec.get("cache_write_tokens") or 0)
                    )
                    call_out = int(rec.get("output_tokens") or 0)
                    prof.input_tokens_by_decision[dk_cost] = prof.input_tokens_by_decision.get(dk_cost, 0) + call_in
                    prof.output_tokens_by_decision[dk_cost] = prof.output_tokens_by_decision.get(dk_cost, 0) + call_out
                    if rec.get("cost_usd") is not None:
                        prof.cost_by_decision[dk_cost] = prof.cost_by_decision.get(dk_cost, 0.0) + float(rec["cost_usd"])
                # One rule_compliance definition shared with the harness (SPEC §2 inv. 2): truncations,
                # refusals, read-only aux queries, infra errors and fallbacks are not samples.
                verdict = trace_compliance(rec)
                if verdict == "illegal":
                    prof.illegal_attempts += 1
                elif verdict == "legal":
                    prof.legal_actions += 1
                if not rec.get("fallback_used"):
                    err_code: str | None = None
                    if isinstance(verr, dict) and verr.get("error"):
                        err_code = str(verr["error"])
                    elif verr:
                        err_code = str(verr)
                    elif is_api_error:
                        err_code = "API_ERROR"
                    elif err_class == "truncation":
                        err_code = "OUTPUT_TRUNCATED"
                    elif err_class == "refusal" or rec.get("refusal"):
                        err_code = "MODEL_REFUSAL"
                    if err_code is not None:
                        cat = classify_rejection_error(err_code, err_class if isinstance(err_class, str) else None)
                        if cat == "other":
                            prof.other_errors[err_code] = prof.other_errors.get(err_code, 0) + 1
                            if err_code == "OUTPUT_TRUNCATED" or err_class == "truncation":
                                prof.truncated_outputs += 1
                            elif err_code == "MODEL_REFUSAL" or err_class == "refusal" or rec.get("refusal"):
                                prof.refusals += 1
                        else:
                            if cat == "format":
                                prof.format_rejections += 1
                            else:
                                prof.rules_rejections += 1
                            prof.rejections_by_code[err_code] = prof.rejections_by_code.get(err_code, 0) + 1
                            dec_kind = str(rec.get("decision_kind") or "unknown")
                            dec_map = prof.rejections_by_decision.setdefault(dec_kind, {})
                            dec_map[err_code] = dec_map.get(err_code, 0) + 1
                prof.input_tokens += int(rec.get("input_tokens") or 0)
                prof.cache_read_tokens += int(rec.get("cache_read_tokens") or 0)
                prof.cache_write_tokens += int(rec.get("cache_write_tokens") or 0)
                prof.output_tokens += int(rec.get("output_tokens") or 0)
                if rec.get("cost_usd") is None and not rec.get("fallback_used") and not is_api_error:
                    prof.cost_unknown_calls += 1  # unknown model price: cost is unknown, not $0
                else:
                    prof.cost_usd += float(rec.get("cost_usd") or 0.0)
                if not rec.get("fallback_used") and not is_api_error:
                    prof.total_latency_ms += float(rec.get("latency_ms") or 0.0)

    # Flush any final open activations
    for fid, prod in open_activation_productive.items():
        if prod and fid in profiles:
            profiles[fid].activations_productive += 1

    use_replay = replay_state is not None
    ledger = replay if use_replay else heur
    authority = "replay" if use_replay else "events"
    discrepancies: list[str] = []
    if not use_replay and replay_error and "not replayable" not in replay_error:
        discrepancies.append(replay_error)
    for fid in profiles:
        ledger.ensure(fid)
        src_sum = sum(ledger.sources[fid].values())
        if src_sum != ledger.vp[fid]:
            discrepancies.append(f"{fid}: sum(vp_sources)={src_sum} != vp_final={ledger.vp[fid]}")
        if use_replay:
            st_vp = replay_state.players[_faction(fid)].vp if replay_state is not None else None
            if st_vp is not None and st_vp != ledger.vp[fid]:
                discrepancies.append(f"{fid}: ledger VP {ledger.vp[fid]} != replayed state VP {st_vp}")
        if game_end_vps is not None and fid in game_end_vps and game_end_vps[fid] != ledger.vp[fid]:
            discrepancies.append(
                f"{fid}: GAME_ENDED vps={game_end_vps[fid]} != {authority} VP {ledger.vp[fid]}"
            )
    # The engine's GAME_ENDED payload carries no VPs (only winner + final_rankings), so cross-check the
    # announced result against the VPs derived from the replayed state / ledger instead.
    if completed and final_rankings and use_replay:
        ranked_vps = [ledger.vp.get(f, 0) for f in final_rankings]
        if any(ranked_vps[i] < ranked_vps[i + 1] for i in range(len(ranked_vps) - 1)):
            discrepancies.append(
                "GAME_ENDED final_rankings not ordered by "
                f"{authority} VP: " + ", ".join(f"{f}={v}" for f, v in zip(final_rankings, ranked_vps, strict=True))
            )
        if winner is not None and ledger.vp.get(winner, 0) < max(ranked_vps):
            discrepancies.append(
                f"GAME_ENDED winner {winner} has {ledger.vp.get(winner, 0)} VP < max {authority} VP {max(ranked_vps)}"
            )
    if discrepancies:
        logger.warning("VP accounting discrepancies in %s (%s): %s", match_id, authority, "; ".join(discrepancies))

    for fid, prof in profiles.items():
        prof.vp_sources = {k: v for k, v in ledger.sources[fid].items() if v != 0}
        prof.vp_gain_rounds = list(ledger.gain_rounds[fid])
        prof.vp_by_round.update(ledger.by_round[fid])

    if not use_replay and game_end_vps:
        # Legacy behaviour for non-replayable logs: trust the engine's GAME_ENDED VPs (mismatch flagged above)
        for fid, v in game_end_vps.items():
            ensure(fid)
            ledger.vp[fid] = v

    # Finalize VPs and rankings
    if not final_rankings:
        final_rankings = sorted(profiles.keys(), key=lambda f: ledger.vp.get(f, 0), reverse=True)
    for rank_idx, fid in enumerate(final_rankings, start=1):
        prof = ensure(fid)
        prof.rank = rank_idx
        prof.vp_final = ledger.vp.get(fid, 0)
        prof.won = (fid == winner) if winner is not None else (rank_idx == 1)
        prof.vp_by_round[rounds_played] = prof.vp_final
    for fid, prof in profiles.items():
        if fid not in final_rankings:
            prof.vp_final = ledger.vp.get(fid, 0)

    return MatchAnalyticsReport(
        match_id=match_id,
        seed=seed,
        num_players=num_players or len(profiles),
        rounds_played=rounds_played,
        total_events=total_events,
        completed=completed,
        winner=winner,
        final_rankings=final_rankings,
        agendas_resolved=agendas_resolved,
        total_combats=total_combats,
        total_transactions_accepted=total_transactions_accepted,
        per_player=profiles,
        vp_authority=authority,
        vp_discrepancies=discrepancies,
        end_reason=end_reason,
    )


_VP_SOURCE_ORDER = (
    "stage_i",
    "stage_ii",
    "secret_action",
    "secret_status",
    "secret_agenda",
    "secret",
    "custodians",
    "support",
    "imperial",
    "agenda",
    "action_card",
    "objective",
    "initial",
    "other",
)


def _ordered_vp_sources(profiles: list[PlayerStrategicProfile]) -> list[str]:
    present = {src for p in profiles for src, val in p.vp_sources.items() if val != 0}
    ordered = [s for s in _VP_SOURCE_ORDER if s in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def aggregate_match_analyses(reports: list[MatchAnalyticsReport]) -> dict[str, Any]:
    """Aggregate multiple ``MatchAnalyticsReport`` objects by match, by agent/model, and by rejection code/decision."""
    per_agent: dict[str, dict[str, Any]] = {}
    all_codes: Counter[str] = Counter()
    all_other: Counter[str] = Counter()
    by_decision: dict[str, Counter[str]] = {}
    decision_by_agent: dict[str, Counter[str]] = {}
    matches_summary: list[dict[str, Any]] = []

    for rep in reports:
        matches_summary.append(
            {
                "match_id": rep.match_id,
                "seed": rep.seed,
                "num_players": rep.num_players,
                "rounds_played": rep.rounds_played,
                "completed": rep.completed,
                "winner": rep.winner,
                "winner_label": rep.winner_label,
                "winner_vp": rep.per_player[rep.winner].vp_final if rep.winner in rep.per_player else None,
                "end_reason": rep.end_reason,
                "total_planets_claimed": rep.total_planets_claimed,
                "total_combats": rep.total_combats,
                "total_transactions_accepted": rep.total_transactions_accepted,
                "format_rejections": rep.total_format_rejections,
                "rules_rejections": rep.total_rules_rejections,
                "total_rejections": rep.total_rejections,
            }
        )
        for p in rep.per_player.values():
            key = p.agent_label or p.faction
            slot = per_agent.setdefault(
                key,
                {
                    "agent": key,
                    "matches": 0,
                    "wins": 0,
                    "total_vp": 0,
                    "vp_sources": Counter(),
                    "planets_claimed": 0,
                    "combats_total": 0,
                    "transactions_accepted": 0,
                    "legal_actions": 0,
                    "illegal_attempts": 0,
                    "format_rejections": 0,
                    "rules_rejections": 0,
                    "fallbacks_used": 0,
                    "api_errors": 0,
                    "truncated_outputs": 0,
                    "refusals": 0,
                    "rejections_by_code": Counter(),
                    "rejections_by_decision": {},
                    "other_errors": Counter(),
                    "llm_calls": 0,
                    "auto_resolved": 0,
                    "input_tokens": 0,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "output_tokens": 0,
                    "total_latency_ms": 0.0,
                    "cost_usd": 0.0,
                },
            )
            slot["matches"] += 1
            if p.won:
                slot["wins"] += 1
            slot["total_vp"] += p.vp_final
            slot["vp_sources"].update(p.vp_sources)
            slot["planets_claimed"] += p.planets_claimed
            slot["combats_total"] += p.combats_initiated + p.combats_defended
            slot["transactions_accepted"] += p.transactions_accepted
            slot["legal_actions"] += p.legal_actions
            slot["illegal_attempts"] += p.illegal_attempts
            slot["format_rejections"] += p.format_rejections
            slot["rules_rejections"] += p.rules_rejections
            slot["fallbacks_used"] += p.fallbacks_used
            slot["api_errors"] += p.api_errors
            slot["truncated_outputs"] += p.truncated_outputs
            slot["refusals"] += p.refusals
            slot["rejections_by_code"].update(p.rejections_by_code)
            slot["other_errors"].update(p.other_errors)
            slot["llm_calls"] += p.llm_calls
            slot["auto_resolved"] += p.auto_resolved
            slot["input_tokens"] += p.input_tokens
            slot["cache_read_tokens"] += p.cache_read_tokens
            slot["cache_write_tokens"] += p.cache_write_tokens
            slot["output_tokens"] += p.output_tokens
            slot["total_latency_ms"] += p.total_latency_ms
            slot["cost_usd"] += p.cost_usd
            all_codes.update(p.rejections_by_code)
            all_other.update(p.other_errors)
            for dec, codes in p.rejections_by_decision.items():
                by_decision.setdefault(dec, Counter()).update(codes)
                decision_by_agent.setdefault(dec, Counter())[key] += sum(codes.values())
                slot["rejections_by_decision"].setdefault(dec, Counter()).update(codes)

    agents_out: dict[str, dict[str, Any]] = {}
    for key, s in sorted(
        per_agent.items(),
        key=lambda kv: (-kv[1]["wins"], -(kv[1]["total_vp"] / max(1, kv[1]["matches"])), kv[0]),
    ):
        m = max(1, s["matches"])
        rc = compliance_from_counts(s["legal_actions"], s["illegal_attempts"])
        tot_in = s["input_tokens"] + s["cache_read_tokens"] + s["cache_write_tokens"]
        agents_out[key] = {
            "agent": key,
            "matches": s["matches"],
            "wins": s["wins"],
            "avg_vp": round(s["total_vp"] / m, 2),
            "vp_sources": {k: v for k, v in s["vp_sources"].items() if v != 0},
            "planets_claimed": s["planets_claimed"],
            "avg_planets": round(s["planets_claimed"] / m, 2),
            "combats_total": s["combats_total"],
            "transactions_accepted": s["transactions_accepted"],
            "llm_calls": s["llm_calls"],
            "auto_resolved": s["auto_resolved"],
            "legal_actions": s["legal_actions"],
            "illegal_attempts": s["illegal_attempts"],
            "rule_compliance": round(rc, 4) if rc is not None else None,
            "format_rejections": s["format_rejections"],
            "rules_rejections": s["rules_rejections"],
            "total_rejections": s["format_rejections"] + s["rules_rejections"],
            "fallbacks_used": s["fallbacks_used"],
            "api_errors": s["api_errors"],
            "truncated_outputs": s["truncated_outputs"],
            "refusals": s["refusals"],
            "rejections_by_code": dict(sorted(s["rejections_by_code"].items(), key=lambda kv: (-kv[1], kv[0]))),
            "rejections_by_decision": {
                dec: dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))
                for dec, c in sorted(s["rejections_by_decision"].items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))
            },
            "other_errors": dict(sorted(s["other_errors"].items(), key=lambda kv: (-kv[1], kv[0]))),
            "input_tokens": s["input_tokens"],
            "cache_read_tokens": s["cache_read_tokens"],
            "cache_write_tokens": s["cache_write_tokens"],
            "total_input_tokens": tot_in,
            "output_tokens": s["output_tokens"],
            "cache_hit_rate": round(s["cache_read_tokens"] / tot_in, 4) if tot_in > 0 else 0.0,
            "total_latency_ms": round(s["total_latency_ms"], 1),
            "duration_s": round(s["total_latency_ms"] / 1000.0, 2),
            "cost_usd": round(s["cost_usd"], 6),
        }

    by_code_sorted = dict(sorted(all_codes.items(), key=lambda kv: (-kv[1], kv[0])))
    fmt_total = sum(v for k, v in by_code_sorted.items() if classify_rejection_error(k) == "format")
    rules_total = sum(v for k, v in by_code_sorted.items() if classify_rejection_error(k) == "rules")
    by_dec_sorted = {
        dec: dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))
        for dec, c in sorted(by_decision.items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))
    }
    return {
        "match_count": len(reports),
        "matches": matches_summary,
        "per_agent": agents_out,
        "rejections": {
            "total": fmt_total + rules_total,
            "format": fmt_total,
            "rules": rules_total,
            "by_code": by_code_sorted,
            "by_category": {
                "format": {k: v for k, v in by_code_sorted.items() if classify_rejection_error(k) == "format"},
                "rules": {k: v for k, v in by_code_sorted.items() if classify_rejection_error(k) == "rules"},
            },
            "by_decision": by_dec_sorted,
            "decision_by_agent": {
                dec: dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))
                for dec, c in decision_by_agent.items()
            },
            "other_errors": dict(sorted(all_other.items(), key=lambda kv: (-kv[1], kv[0]))),
        },
    }


def format_multi_match_markdown(reports: list[MatchAnalyticsReport], *, include_per_match: bool = False) -> str:
    """Render an aggregated Markdown report across multiple matches (plus optional per-match details)."""
    agg = aggregate_match_analyses(reports)
    rej = agg["rejections"]
    lines = [
        f"# Multi-Match Analytics ({agg['match_count']} matches)",
        "",
        f"- **Total Planets Claimed:** {sum(m['total_planets_claimed'] for m in agg['matches'])} "
        f"| **Total Combats:** {sum(m['total_combats'] for m in agg['matches'])} "
        f"| **Total Accepted Deals:** {sum(m['total_transactions_accepted'] for m in agg['matches'])}",
        f"- **Total Rejections:** {rej['total']} ({rej['format']} format, {rej['rules']} rules)",
    ]
    if rej["other_errors"]:
        parts = [f"{k}={v}" for k, v in rej["other_errors"].items()]
        lines.append(f"- **Non-compliance Errors:** {', '.join(parts)}")

    # 1. Per-match summary
    lines += [
        "",
        "## Matches",
        "",
        "| Match | Winner (Agent) | VP | Rounds | Planets | Combats | Deals | Rej (Fmt/Rule) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in agg["matches"]:
        w = f"`{m['winner']}`" + (f" (`{m['winner_label']}`)" if m["winner_label"] else "")
        vp = str(m["winner_vp"]) if m["winner_vp"] is not None else "—"
        rj = f"{m['total_rejections']} ({m['format_rejections']}/{m['rules_rejections']})"
        lines.append(
            f"| `{m['match_id']}` | {w} | {vp} | {m['rounds_played']} | {m['total_planets_claimed']} "
            f"| {m['total_combats']} | {m['total_transactions_accepted']} | {rj} |"
        )

    # 2. Per-agent summary (with VP sources)
    agents = list(agg["per_agent"].values())
    present_vp = {src for a in agents for src, val in a["vp_sources"].items() if val != 0}
    vp_cols = [s for s in _VP_SOURCE_ORDER if s in present_vp] + sorted(present_vp - set(_VP_SOURCE_ORDER))
    lines += [
        "",
        "## By Model / Agent",
        "",
        "| Agent | Matches | Wins | Avg VP | Planets | Deals | Rule Comp. | Rej (Fmt/Rule) | VP Sources |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for a in agents:
        rc = f"{a['rule_compliance'] * 100:.1f}%" if a["rule_compliance"] is not None else "—"
        rj = f"{a['total_rejections']} ({a['format_rejections']}/{a['rules_rejections']})"
        vp_src_str = ", ".join(f"{s}={a['vp_sources'][s]}" for s in vp_cols if a["vp_sources"].get(s, 0) != 0) or "—"
        lines.append(
            f"| `{a['agent']}` | {a['matches']} | {a['wins']} | {a['avg_vp']:.2f} | {a['planets_claimed']} "
            f"| {a['transactions_accepted']} | {rc} | {rj} | {vp_src_str} |"
        )

    # 2b. Cost, Tokens & Prompt Caching summary across matches (#15)
    llm_agents = [a for a in agents if a["llm_calls"] > 0]
    if llm_agents:
        lines += [
            "",
            "## Cost, Tokens & Prompt Caching",
            "",
            "| Agent | Seats | Calls | Auto | Uncached In | Cache Read | Cache Write | Output | Cache Hit% | Cost ($) | $/Seat | Latency (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for a in llm_agents:
            cps = a["cost_usd"] / max(1, a["matches"])
            lines.append(
                f"| `{a['agent']}` | {a['matches']} | {a['llm_calls']} | {a['auto_resolved']} "
                f"| {a['input_tokens']:,} | {a['cache_read_tokens']:,} | {a['cache_write_tokens']:,} "
                f"| {a['output_tokens']:,} | {a['cache_hit_rate'] * 100:.1f}% "
                f"| ${a['cost_usd']:.4f} | ${cps:.4f} | {a['duration_s']:.1f} |"
            )

    # 3. Rejections by error code across agents
    lines += ["", "## Rejections", ""]
    if rej["by_code"]:
        agent_keys = [a["agent"] for a in agents]
        lines += [
            "### By Error Code (Format vs Rules)",
            "",
            "| Category | Error Code | Total | " + " | ".join(f"`{k}`" for k in agent_keys) + " |",
            "|---|---|---:|" + "---:|" * len(agent_keys),
        ]
        code_rows = sorted(
            rej["by_code"].items(),
            key=lambda kv: (0 if classify_rejection_error(kv[0]) == "format" else 1, -kv[1], kv[0]),
        )
        for code, total in code_rows:
            cat = classify_rejection_error(code)
            vals = " | ".join(str(agg["per_agent"][k]["rejections_by_code"].get(code, 0)) for k in agent_keys)
            lines.append(f"| {cat} | `{code}` | {total} | {vals} |")

        if rej["by_decision"]:
            lines += [
                "",
                "### By Decision Type",
                "",
                "| Decision Kind | Total | Format | Rules | By Agent | Error Codes |",
                "|---|---:|---:|---:|---|---|",
            ]
            for dec, codes in rej["by_decision"].items():
                tot = sum(codes.values())
                fmt_n = sum(v for k, v in codes.items() if classify_rejection_error(k) == "format")
                rule_n = tot - fmt_n
                agent_parts = [f"`{k}`={v}" for k, v in rej["decision_by_agent"].get(dec, {}).items()]
                code_parts = [f"`{k}`={v}" for k, v in codes.items()]
                lines.append(
                    f"| `{dec}` | {tot} | {fmt_n} | {rule_n} | {', '.join(agent_parts)} | {', '.join(code_parts)} |"
                )
    else:
        lines.append("_No rejected actions._")

    if include_per_match:
        for rep in reports:
            lines += ["", "---", "", rep.to_markdown().rstrip()]

    lines.append("")
    return "\n".join(lines)


def _faction(fid: str) -> Any:
    from tibench.rules.types import FactionId

    return FactionId(fid)
