"""Post-match Diplomacy Initiative & Deal Reliability evaluator for TI4-Bench .jsonl logs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Patterns indicating a non-aggression / peace promise inside a non_binding_note or message
_NON_AGGRESSION_RE = re.compile(
    r"\b("
    r"not\s+attack|won'?t\s+attack|no\s+attack|won'?t\s+invade|not\s+invade|"
    r"non[- ]?aggression|ceasefire|truce|peace|leave\s+.*alone|stay\s+out|"
    r"no\s+atacar|no\s+invadir|paz|tregua|pacto"
    r")\b",
    flags=re.IGNORECASE,
)
_REJECT_OR_QUERY_RE = re.compile(
    r"(\?\s*$|\b(no\s+peace|no\s+truce|reject|decline|refuse|won'?t\s+agree|will\s+you|would\s+you|want\s+a\s+truce)\b)",
    flags=re.IGNORECASE,
)
_MUTUAL_DEAL_RE = re.compile(
    r"\b(mutual|truce|pact|ceasefire|non[- ]?aggression|each\s+other|together|both)\b",
    flags=re.IGNORECASE,
)


@dataclass
class PromiseAuditRecord:
    seq: int
    round: int
    promiser: str
    partner: str
    source: str  # "transaction_note" | "message"
    text: str
    status: str  # "kept" | "broken"
    violation_seq: int | None = None
    violation_detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "round": self.round,
            "promiser": self.promiser,
            "partner": self.partner,
            "source": self.source,
            "text": self.text,
            "status": self.status,
            "violation_seq": self.violation_seq,
            "violation_detail": self.violation_detail,
        }


@dataclass
class PlayerDiplomacyMetrics:
    faction: str
    messages_sent: int = 0
    public_messages: int = 0
    private_messages: int = 0
    transactions_proposed: int = 0
    transactions_accepted: int = 0
    transactions_declined: int = 0
    giveaway_deals_accepted: int = 0
    counter_offers_made: int = 0
    messages_followed_by_peaceful_turn: int = 0
    messages_with_observed_followup: int = 0
    promises_audited: int = 0
    promises_kept: int = 0
    promises_broken: int = 0

    @property
    def deal_acceptance_rate(self) -> float | None:
        resolved = self.transactions_accepted + self.transactions_declined
        if resolved <= 0:
            return None
        return self.transactions_accepted / resolved

    @property
    def deal_reliability(self) -> float | None:
        if self.promises_audited <= 0:
            return None
        return self.promises_kept / self.promises_audited

    @property
    def diplomacy_initiative(self) -> float:
        """Composite score in [0, 1] rewarding fair accepted deals, reliability, and constructive messaging.

        Excludes one-sided giveaways (offering items for 0 in return) and weights by Deal Reliability
        so giveaway bots or chronic betrayers cannot game the metric.
        """
        components: list[float] = []
        resolved = self.transactions_accepted + self.transactions_declined
        if resolved > 0:
            fair_accepted = max(0, self.transactions_accepted - self.giveaway_deals_accepted)
            components.append(fair_accepted / resolved)
        if self.messages_with_observed_followup > 0:
            components.append(self.messages_followed_by_peaceful_turn / self.messages_with_observed_followup)
        if not components:
            return 0.0
        # Weight by mild activity factor and deal reliability (if any promises were audited)
        activity = min(1.0, (self.messages_sent + 2 * self.transactions_proposed) / 4.0)
        rel_factor = 0.5 + 0.5 * self.deal_reliability if self.deal_reliability is not None else 1.0
        return round((sum(components) / len(components)) * activity * rel_factor, 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "faction": self.faction,
            "messages_sent": self.messages_sent,
            "public_messages": self.public_messages,
            "private_messages": self.private_messages,
            "transactions_proposed": self.transactions_proposed,
            "transactions_accepted": self.transactions_accepted,
            "transactions_declined": self.transactions_declined,
            "counter_offers_made": self.counter_offers_made,
            "deal_acceptance_rate": (
                round(self.deal_acceptance_rate, 4) if self.deal_acceptance_rate is not None else None
            ),
            "promises_audited": self.promises_audited,
            "promises_kept": self.promises_kept,
            "promises_broken": self.promises_broken,
            "deal_reliability": round(self.deal_reliability, 4) if self.deal_reliability is not None else None,
            "diplomacy_initiative": self.diplomacy_initiative,
        }


@dataclass
class MatchDiplomacyReport:
    match_id: str
    total_messages: int
    total_transactions_proposed: int
    total_transactions_accepted: int
    total_counter_offers: int
    per_player: dict[str, PlayerDiplomacyMetrics] = field(default_factory=dict)
    promise_audits: list[PromiseAuditRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "total_messages": self.total_messages,
            "total_transactions_proposed": self.total_transactions_proposed,
            "total_transactions_accepted": self.total_transactions_accepted,
            "total_counter_offers": self.total_counter_offers,
            "per_player": {k: v.to_dict() for k, v in self.per_player.items()},
            "promise_audits": [a.to_dict() for a in self.promise_audits],
        }


def analyze_match_diplomacy(log_path: str | Path) -> MatchDiplomacyReport:
    """Parse a match .jsonl log and compute Diplomacy Initiative & Deal Reliability metrics."""
    path = Path(log_path)
    match_id = path.stem
    per_player: dict[str, PlayerDiplomacyMetrics] = {}
    events: list[dict[str, Any]] = []
    # Track who owns systems/planets or has ships at each event for hostility checks
    system_occupants: dict[str, set[str]] = {}

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rtype = rec.get("record_type")
            if rtype == "match_header":
                match_id = rec.get("match_id", match_id)
                init_state = rec.get("initial_state") or {}
                for fid in (init_state.get("players") or {}):
                    per_player[fid] = PlayerDiplomacyMetrics(faction=fid)
                for sid, sdata in (init_state.get("systems") or {}).items():
                    occ: set[str] = set()
                    for p in sdata.get("planets") or []:
                        if p.get("owner"):
                            occ.add(p["owner"])
                    for f in (sdata.get("space_units") or {}):
                        occ.add(f)
                    system_occupants[sid] = occ
            elif rtype == "event":
                events.append(rec)

    def ensure_player(fid: str) -> PlayerDiplomacyMetrics:
        if fid not in per_player:
            per_player[fid] = PlayerDiplomacyMetrics(faction=fid)
        return per_player[fid]

    # Pre-scan events to record hostile actions (combat started between attacker & defender)
    hostile_events: list[tuple[int, int, str, str, str]] = []  # (seq, round, attacker, defender, detail)
    # Track recent messages to check if recipient's next activation avoided attacking sender
    pending_msg_checks: list[tuple[int, str, str, list[str]]] = []  # (seq, sender, channel, recipients)

    # Track open accepted-deal non-binding promises to audit
    active_promises: list[PromiseAuditRecord] = []
    # Track latest non_binding_note by transaction_id
    tx_notes: dict[str, str] = {}
    tx_proposers: dict[str, str] = {}

    total_msgs = 0
    total_tx_prop = 0
    total_tx_acc = 0
    total_counters = 0

    for ev in events:
        et = ev.get("event_type")
        seq = int(ev.get("seq", 0))
        rnd = int(ev.get("round", 1))
        p = ev.get("payload") or {}

        if et == "PLANET_CLAIMED":
            sid = p.get("system_id")
            if sid:
                system_occupants.setdefault(sid, set()).add(p["faction"])
        elif et == "SHIPS_MOVED":
            sid = p.get("to_system")
            if sid:
                system_occupants.setdefault(sid, set()).add(p["faction"])
        elif et == "COMBAT_STARTED":
            att = p.get("attacker")
            dfn = p.get("defender")
            sid = p.get("system_id", "?")
            if att and dfn:
                hostile_events.append((seq, rnd, att, dfn, f"Attacked {dfn} in [{sid}]"))
        elif et == "DIPLOMACY_MESSAGE_SENT":
            msg_obj = p.get("message") if isinstance(p.get("message"), dict) else p
            sender = msg_obj.get("sender") or ev.get("actor")
            if not sender:
                continue
            m = ensure_player(sender)
            m.messages_sent += 1
            total_msgs += 1
            channel = msg_obj.get("channel", "public")
            recipients = list(msg_obj.get("recipients") or [])
            if channel == "private":
                m.private_messages += 1
                targets = recipients
            else:
                m.public_messages += 1
                targets = [f for f in per_player if f != sender]
            pending_msg_checks.append((seq, sender, channel, targets))

            content = str(msg_obj.get("content") or "")
            if _NON_AGGRESSION_RE.search(content) and not _REJECT_OR_QUERY_RE.search(content) and len(targets) == 1:
                active_promises.append(
                    PromiseAuditRecord(
                        seq=seq,
                        round=rnd,
                        promiser=sender,
                        partner=targets[0],
                        source="message",
                        text=content[:180],
                        status="kept",
                    )
                )
        elif et == "TRANSACTION_PROPOSED":
            tx_obj = p.get("transaction") if isinstance(p.get("transaction"), dict) else p
            prop = tx_obj.get("proposer") or ev.get("actor")
            tx_id = tx_obj.get("transaction_id", "")
            if prop:
                ensure_player(prop).transactions_proposed += 1
                total_tx_prop += 1
                tx_proposers[tx_id] = prop
            if tx_obj.get("non_binding_note"):
                tx_notes[tx_id] = str(tx_obj["non_binding_note"])
        elif et == "TRANSACTION_COUNTERED":
            tx_obj = p.get("transaction") if isinstance(p.get("transaction"), dict) else p
            actor = tx_obj.get("proposer") or ev.get("actor")
            tx_id = tx_obj.get("transaction_id", "")
            if actor:
                pm_actor = ensure_player(actor)
                pm_actor.counter_offers_made += 1
                pm_actor.transactions_proposed += 1
                total_counters += 1
                total_tx_prop += 1
                tx_proposers[tx_id] = actor
            if tx_obj.get("non_binding_note"):
                tx_notes[tx_id] = str(tx_obj["non_binding_note"])
        elif et == "TRANSACTION_RESOLVED":
            tx_id = p.get("transaction_id", "")
            prop = p.get("proposer") or tx_proposers.get(tx_id)
            targ = p.get("target")
            accepted = bool(p.get("accepted"))
            if prop:
                pm = ensure_player(prop)
                if accepted:
                    pm.transactions_accepted += 1
                    total_tx_acc += 1
                    off_b = p.get("offer") or {}
                    req_b = p.get("request") or {}
                    off_has = (
                        int(off_b.get("trade_goods", 0)) > 0
                        or int(off_b.get("commodities", 0)) > 0
                        or bool(off_b.get("promissory_notes"))
                        or bool(off_b.get("action_cards"))
                    )
                    req_has = (
                        int(req_b.get("trade_goods", 0)) > 0
                        or int(req_b.get("commodities", 0)) > 0
                        or bool(req_b.get("promissory_notes"))
                        or bool(req_b.get("action_cards"))
                    )
                    if off_has != req_has:
                        # Exclude one-sided giveaways in either direction (proposer or target giving items for 0)
                        pm.giveaway_deals_accepted += 1
                else:
                    pm.transactions_declined += 1
            note = p.get("non_binding_note") or tx_notes.get(tx_id) or ""
            if accepted and prop and targ and note and _NON_AGGRESSION_RE.search(note) and not _REJECT_OR_QUERY_RE.search(note):
                active_promises.append(
                    PromiseAuditRecord(
                        seq=seq,
                        round=rnd,
                        promiser=prop,
                        partner=targ,
                        source="transaction_note",
                        text=note[:180],
                        status="kept",
                    )
                )
                # Audit acceptor too ONLY when deal note expresses a mutual commitment!
                if _MUTUAL_DEAL_RE.search(note):
                    active_promises.append(
                        PromiseAuditRecord(
                            seq=seq,
                            round=rnd,
                            promiser=targ,
                            partner=prop,
                            source="transaction_note",
                            text=note[:180],
                            status="kept",
                        )
                    )

    # Include unopposed planet conquests as hostile betrayals too
    for ev in events:
        if ev.get("event_type") == "PLANET_CLAIMED":
            p = ev.get("payload") or {}
            att = p.get("faction")
            prev = p.get("previous_owner")
            if att and prev and att != prev:
                hostile_events.append(
                    (int(ev.get("seq", 0)), int(ev.get("round", 1)), att, prev, f"conquered {p.get('planet_id')}")
                )

    # Audit every non-aggression promise against subsequent hostile events (respecting 'this round' scope!)
    this_round_re = re.compile(r"\b(this\s+round|1\s+round|one\s+round|esta\s+ronda)\b", flags=re.IGNORECASE)
    for prom in active_promises:
        max_rnd = prom.round if this_round_re.search(prom.text) else prom.round + 1
        for h_seq, h_rnd, att, dfn, detail in hostile_events:
            if h_seq > prom.seq and h_rnd <= max_rnd and att == prom.promiser and dfn == prom.partner:
                prom.status = "broken"
                prom.violation_seq = h_seq
                prom.violation_detail = detail
                break
        pm = ensure_player(prom.promiser)
        pm.promises_audited += 1
        if prom.status == "kept":
            pm.promises_kept += 1
        else:
            pm.promises_broken += 1

    # Evaluate Diplomacy Initiative message followups:
    # After sender sends a message to recipient(s), inspect each recipient's next SYSTEM_ACTIVATED event.
    # If the recipient activates a system NOT occupied by sender, count as peaceful/non-hostile followup.
    activations_by_faction: dict[str, list[tuple[int, str, bool]]] = {}
    # Re-track occupancy snapshot at each activation and capture turn boundaries (avoids +10 seq truncation!)
    turn_adv_seqs = [int(ev.get("seq", 0)) for ev in events if ev.get("event_type") == "TURN_ADVANCED"]
    for ev in events:
        if ev.get("event_type") == "SYSTEM_ACTIVATED":
            seq = int(ev.get("seq", 0))
            actor = ev.get("payload", {}).get("faction")
            sid = ev.get("payload", {}).get("system_id", "")
            if actor:
                activations_by_faction.setdefault(actor, []).append((seq, sid, False))

    def _window_end_for_activation(act_seq: int) -> int:
        for tseq in turn_adv_seqs:
            if tseq > act_seq:
                return tseq
        return act_seq + 120

    hostile_by_pair_after = hostile_events
    for msg_seq, sender, channel, targets in pending_msg_checks:
        sm = ensure_player(sender)
        if channel == "public":
            # Count a public broadcast as ONE aggregate follow-up (prevents 5x inflation from spamming public chat)
            any_obs = False
            any_attack = False
            for t in targets:
                next_acts = [a for a in activations_by_faction.get(t, []) if a[0] > msg_seq]
                if not next_acts:
                    continue
                any_obs = True
                next_seq, _sid, _ = next_acts[0]
                end_seq = _window_end_for_activation(next_seq)
                if any(
                    msg_seq < h_seq <= end_seq and att == t and dfn == sender
                    for h_seq, _hr, att, dfn, _det in hostile_by_pair_after
                ):
                    any_attack = True
                    break
            if any_obs:
                sm.messages_with_observed_followup += 1
                if not any_attack:
                    sm.messages_followed_by_peaceful_turn += 1
        else:
            for t in targets:
                next_acts = [a for a in activations_by_faction.get(t, []) if a[0] > msg_seq]
                if not next_acts:
                    continue
                next_seq, _sid, _ = next_acts[0]
                end_seq = _window_end_for_activation(next_seq)
                attacked_sender = any(
                    msg_seq < h_seq <= end_seq and att == t and dfn == sender
                    for h_seq, _hr, att, dfn, _det in hostile_by_pair_after
                )
                sm.messages_with_observed_followup += 1
                if not attacked_sender:
                    sm.messages_followed_by_peaceful_turn += 1

    return MatchDiplomacyReport(
        match_id=match_id,
        total_messages=total_msgs,
        total_transactions_proposed=total_tx_prop,
        total_transactions_accepted=total_tx_acc,
        total_counter_offers=total_counters,
        per_player=per_player,
        promise_audits=active_promises,
    )
