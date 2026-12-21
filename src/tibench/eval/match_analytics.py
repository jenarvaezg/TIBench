"""Strategic & tactical match analytics extracted deterministically from TI4-Bench .jsonl logs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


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
    llm_calls: int = 0
    illegal_attempts: int = 0
    fallbacks_used: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    total_latency_ms: float = 0.0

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
    def rule_compliance(self) -> float:
        if self.llm_calls <= 0:
            return 1.0
        return max(0.0, 1.0 - (self.illegal_attempts / self.llm_calls))

    @property
    def cache_hit_rate(self) -> float:
        tot = self.input_tokens + self.cache_read_tokens + self.cache_write_tokens
        return self.cache_read_tokens / tot if tot > 0 else 0.0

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
            "llm_calls": self.llm_calls,
            "illegal_attempts": self.illegal_attempts,
            "fallbacks_used": self.fallbacks_used,
            "rule_compliance": round(self.rule_compliance, 4),
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "cost_usd": round(self.cost_usd, 6),
            "avg_latency_ms": round(self.avg_latency_ms, 1),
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "seed": self.seed,
            "num_players": self.num_players,
            "rounds_played": self.rounds_played,
            "total_events": self.total_events,
            "completed": self.completed,
            "winner": self.winner,
            "final_rankings": list(self.final_rankings),
            "agendas_resolved": self.agendas_resolved,
            "total_combats": self.total_combats,
            "per_player": {k: v.to_dict(self.rounds_played) for k, v in self.per_player.items()},
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Match Analytics: `{self.match_id}`",
            "",
            f"- **Seed:** {self.seed} | **Players:** {self.num_players} | **Rounds:** {self.rounds_played} | **Winner:** `{self.winner}`",
            f"- **Events:** {self.total_events} | **Combats:** {self.total_combats} | **Agendas Resolved:** {self.agendas_resolved}",
            "",
            "| Rank | Faction | Agent | VP | Tempo | Planets | Tactic Eff. | Combat W% | Techs | Rule Comp. | Cost ($) |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        ordered = sorted(self.per_player.values(), key=lambda p: (p.rank if p.rank > 0 else 99, -p.vp_final))
        for p in ordered:
            tempo = f"R{p.objective_tempo:.1f}" if p.objective_tempo is not None else "—"
            teff = f"{p.tactic_efficiency * 100:.0f}%" if p.tactic_efficiency is not None else "—"
            cwr = f"{p.combat_win_rate * 100:.0f}%" if p.combat_win_rate is not None else "—"
            lines.append(
                f"| {p.rank or '-'} | `{p.faction}` | `{p.agent_label or '-'}` | {p.vp_final} | {tempo} "
                f"| {p.planets_claimed} | {teff} | {cwr} | {p.techs_researched} "
                f"| {p.rule_compliance * 100:.1f}% | ${p.cost_usd:.4f} |"
            )
        lines.append("")
        return "\n".join(lines)


def analyze_match(log_path: str | Path) -> MatchAnalyticsReport:
    """Compute detailed strategic, tactical, and telemetry analytics from any TI4-Bench .jsonl log."""
    path = Path(log_path)
    match_id = path.stem
    seed = 0
    num_players = 0
    rounds_played = 1
    total_events = 0
    completed = False
    winner: str | None = None
    final_rankings: list[str] = []
    agendas_resolved = 0
    total_combats = 0

    profiles: dict[str, PlayerStrategicProfile] = {}
    vp_live: dict[str, int] = {}
    mecatol_owner: str | None = None
    mecatol_counted_rounds: set[int] = set()
    holy_planet_id: str | None = None
    # Track whether each player's most recent activation had a non-empty move, landing, or production
    open_activation_productive: dict[str, bool] = {}

    def ensure(fid: str) -> PlayerStrategicProfile:
        if fid not in profiles:
            profiles[fid] = PlayerStrategicProfile(faction=fid)
            vp_live[fid] = 0
        return profiles[fid]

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
            elif rt == "event":
                total_events += 1
                et = rec.get("event_type")
                rnd = int(rec.get("round", rounds_played))
                rounds_played = max(rounds_played, rnd)
                p = rec.get("payload") or {}

                if et == "PHASE_CHANGED":
                    new_rnd = int(p.get("round", rnd))
                    if new_rnd > rnd or p.get("phase") == "status":
                        # Snapshot VP at end of round / status
                        for fid, vp_val in vp_live.items():
                            ensure(fid).vp_by_round[rnd] = vp_val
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
                                vp_live[prev_o] = max(0, vp_live.get(prev_o, 0) - 1)
                                pprev = ensure(prev_o)
                                pprev.vp_sources["agenda"] = max(0, pprev.vp_sources.get("agenda", 0) - 1)
                                pprev.vp_by_round[rnd] = vp_live[prev_o]
                            if prev_o != fid:
                                vp_live[fid] = vp_live.get(fid, 0) + 1
                                pnew = ensure(fid)
                                pnew.vp_sources["agenda"] = pnew.vp_sources.get("agenda", 0) + 1
                                pnew.vp_gain_rounds.append(rnd)
                                pnew.vp_by_round[rnd] = vp_live[fid]

                elif et == "CUSTODIANS_CLAIMED":
                    fid = p.get("faction")
                    if fid:
                        prof = ensure(fid)
                        prof.mecatol_claimed = True
                        mecatol_owner = fid
                        vp_live[fid] = vp_live.get(fid, 0) + 1
                        prof.vp_sources["custodians"] = prof.vp_sources.get("custodians", 0) + 1
                        prof.vp_gain_rounds.append(rnd)
                        prof.vp_by_round[rnd] = vp_live[fid]

                elif et == "OBJECTIVE_SCORED":
                    fid = p.get("faction")
                    gain = int(p.get("vp_gained", 1))
                    if fid and gain > 0:
                        from tibench.rules.cards import OBJECTIVES

                        prof = ensure(fid)
                        oid = str(p.get("objective_id") or "")
                        odef = OBJECTIVES.get(oid)
                        src_k = odef.stage.value if odef is not None else "objective"
                        prof.vp_sources[src_k] = prof.vp_sources.get(src_k, 0) + gain
                        vp_live[fid] = vp_live.get(fid, 0) + gain
                        prof.vp_gain_rounds.extend([rnd] * gain)
                        prof.vp_by_round[rnd] = vp_live[fid]

                elif et == "VP_CHANGED":
                    fid = p.get("faction")
                    delta = int(p.get("delta", 0))
                    if fid:
                        prof = ensure(fid)
                        vp_live[fid] = max(0, vp_live.get(fid, 0) + delta)
                        reason = str(p.get("reason") or "other")
                        if "rider" in reason:
                            src_k = "action_card"
                        elif "imperial" in reason:
                            src_k = "imperial"
                        else:
                            src_k = "agenda"
                        if delta != 0:
                            prof.vp_sources[src_k] = max(0, prof.vp_sources.get(src_k, 0) + delta)
                        if delta > 0:
                            prof.vp_gain_rounds.extend([rnd] * delta)
                        prof.vp_by_round[rnd] = vp_live[fid]

                elif et == "TRANSACTION_RESOLVED" and p.get("accepted"):
                    # Support for the Throne grants +1 VP to receiver
                    for receiver_key, bundle_key in (("target", "offer"), ("proposer", "request")):
                        rec_fid = p.get(receiver_key)
                        notes = (p.get(bundle_key) or {}).get("promissory_notes") or []
                        if rec_fid and any(str(n).endswith(":support_for_the_throne") for n in notes):
                            vp_live[rec_fid] = vp_live.get(rec_fid, 0) + 1
                            prof = ensure(rec_fid)
                            prof.vp_sources["support"] = prof.vp_sources.get("support", 0) + 1
                            prof.vp_gain_rounds.append(rnd)
                            prof.vp_by_round[rnd] = vp_live[rec_fid]

                elif et == "PROMISSORY_NOTE_RETURNED":
                    holder = p.get("holder") or p.get("from_faction")
                    if holder and (p.get("revoke_support") or p.get("vp_penalty")):
                        pen = int(p.get("vp_penalty", 1))
                        vp_live[holder] = max(0, vp_live.get(holder, 0) - pen)
                        prof = ensure(holder)
                        prof.vp_sources["support"] = max(0, prof.vp_sources.get("support", 0) - pen)
                        prof.vp_by_round[rnd] = vp_live[holder]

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
                    if p.get("agenda_id") == "holy_planet_of_ixth":
                        holy_planet_id = str(p.get("elected_outcome") or "") or None

                elif et == "AGENDA_RESOLVED":
                    agendas_resolved += 1

                elif et == "GAME_ENDED":
                    completed = True
                    winner = p.get("winner")
                    final_rankings = list(p.get("final_rankings") or [])
                    if p.get("vps"):
                        for fid, v in p["vps"].items():
                            vp_live[fid] = int(v)
                            ensure(fid).vp_by_round[rnd] = int(v)

            elif rt == "llm_trace":
                fid = rec.get("player_id")
                if not fid:
                    continue
                prof = ensure(fid)
                if rec.get("fallback_used"):
                    prof.fallbacks_used += 1
                else:
                    prof.llm_calls += 1
                    if rec.get("validation_error"):
                        prof.illegal_attempts += 1
                    prof.input_tokens += int(rec.get("input_tokens") or 0)
                    prof.cache_read_tokens += int(rec.get("cache_read_tokens") or 0)
                    prof.cache_write_tokens += int(rec.get("cache_write_tokens") or 0)
                    prof.output_tokens += int(rec.get("output_tokens") or 0)
                    prof.cost_usd += float(rec.get("cost_usd") or 0.0)
                    prof.total_latency_ms += float(rec.get("latency_ms") or 0.0)

    # Flush any final open activations
    for fid, prod in open_activation_productive.items():
        if prod and fid in profiles:
            profiles[fid].activations_productive += 1

    # Finalize VPs and rankings
    if not final_rankings:
        final_rankings = sorted(profiles.keys(), key=lambda f: vp_live.get(f, 0), reverse=True)
    for rank_idx, fid in enumerate(final_rankings, start=1):
        prof = ensure(fid)
        prof.rank = rank_idx
        prof.vp_final = vp_live.get(fid, 0)
        prof.won = (fid == winner) if winner is not None else (rank_idx == 1)
        prof.vp_by_round[rounds_played] = prof.vp_final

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
        per_player=profiles,
    )
