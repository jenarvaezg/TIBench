"""Strategic & tactical match analytics extracted deterministically from TI4-Bench .jsonl logs."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tibench.harness.metrics import compliance_from_counts, trace_compliance

logger = logging.getLogger(__name__)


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
    legal_actions: int = 0  # rule_compliance numerator (see tibench.harness.metrics.compliance_from_counts)
    illegal_attempts: int = 0
    fallbacks_used: int = 0
    api_errors: int = 0
    cost_unknown_calls: int = 0  # model calls whose trace had cost_usd=null (unknown pricing)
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
    def rule_compliance(self) -> float | None:
        """legal / (legal + illegal) game actions (harness definition); ``None`` without samples."""
        return compliance_from_counts(self.legal_actions, self.illegal_attempts)

    @property
    def compliance_samples(self) -> int:
        return self.legal_actions + self.illegal_attempts

    @property
    def cache_hit_rate(self) -> float:
        tot = self.input_tokens + self.cache_read_tokens + self.cache_write_tokens
        return self.cache_read_tokens / tot if tot > 0 else 0.0

    @property
    def cost_known(self) -> bool:
        return self.cost_unknown_calls == 0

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
            "legal_actions": self.legal_actions,
            "illegal_attempts": self.illegal_attempts,
            "fallbacks_used": self.fallbacks_used,
            "api_errors": self.api_errors,
            "rule_compliance": round(self.rule_compliance, 4) if self.rule_compliance is not None else None,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "cost_usd": round(self.cost_usd, 6),
            "cost_known": self.cost_known,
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
    # "replay" = VPs reconstructed via engine apply_event (authoritative); "events" = best-effort mirror
    vp_authority: str = "events"
    vp_discrepancies: list[str] = field(default_factory=list)
    # GAME_ENDED reason ("vp_threshold_reached", "max_rounds_reached", "public_objectives_exhausted", ...)
    end_reason: str | None = None

    @property
    def vp_consistent(self) -> bool:
        return not self.vp_discrepancies

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "seed": self.seed,
            "num_players": self.num_players,
            "rounds_played": self.rounds_played,
            "total_events": self.total_events,
            "completed": self.completed,
            "winner": self.winner,
            "end_reason": self.end_reason,
            "final_rankings": list(self.final_rankings),
            "agendas_resolved": self.agendas_resolved,
            "total_combats": self.total_combats,
            "vp_authority": self.vp_authority,
            "vp_consistent": self.vp_consistent,
            "vp_discrepancies": list(self.vp_discrepancies),
            "per_player": {k: v.to_dict(self.rounds_played) for k, v in self.per_player.items()},
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Match Analytics: `{self.match_id}`",
            "",
            f"- **Seed:** {self.seed} | **Players:** {self.num_players} | **Rounds:** {self.rounds_played} | **Winner:** `{self.winner}` ({self.end_reason or '?'})",
            f"- **Events:** {self.total_events} | **Combats:** {self.total_combats} | **Agendas Resolved:** {self.agendas_resolved}",
        ]
        if self.vp_discrepancies:
            lines.append(f"- **VP accounting discrepancies ({self.vp_authority}):** " + "; ".join(self.vp_discrepancies))
        lines += [
            "",
            "| Rank | Faction | Agent | VP | Tempo | Planets | Tactic Eff. | Combat W% | Techs | Rule Comp. | Cost ($) |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        ordered = sorted(self.per_player.values(), key=lambda p: (p.rank if p.rank > 0 else 99, -p.vp_final))
        for p in ordered:
            tempo = f"R{p.objective_tempo:.1f}" if p.objective_tempo is not None else "—"
            teff = f"{p.tactic_efficiency * 100:.0f}%" if p.tactic_efficiency is not None else "—"
            cwr = f"{p.combat_win_rate * 100:.0f}%" if p.combat_win_rate is not None else "—"
            rc = f"{p.rule_compliance * 100:.1f}%" if p.rule_compliance is not None else "—"
            lines.append(
                f"| {p.rank or '-'} | `{p.faction}` | `{p.agent_label or '-'}` | {p.vp_final} | {tempo} "
                f"| {p.planets_claimed} | {teff} | {cwr} | {p.techs_researched} "
                f"| {rc} | ${p.cost_usd:.4f} |"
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
                    if p.get("accepted"):
                        if tx is None:
                            tx = p  # Legacy logs: bundles echoed in the resolve payload
                        prop = tx.get("proposer")
                        targ = tx.get("target")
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
                verr = rec.get("validation_error")
                is_api_error = bool(rec.get("api_error")) or (
                    isinstance(verr, dict) and verr.get("error") == "API_ERROR"
                )
                if rec.get("fallback_used"):
                    prof.fallbacks_used += 1
                elif is_api_error:
                    # Transport/provider failure: no model response, so not a rule-compliance sample
                    prof.api_errors += 1
                else:
                    prof.llm_calls += 1
                # One rule_compliance definition shared with the harness (SPEC §2 inv. 2): truncations,
                # refusals, read-only aux queries, infra errors and fallbacks are not samples.
                verdict = trace_compliance(rec)
                if verdict == "illegal":
                    prof.illegal_attempts += 1
                elif verdict == "legal":
                    prof.legal_actions += 1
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
        per_player=profiles,
        vp_authority=authority,
        vp_discrepancies=discrepancies,
        end_reason=end_reason,
    )


def _faction(fid: str) -> Any:
    from tibench.rules.types import FactionId

    return FactionId(fid)
