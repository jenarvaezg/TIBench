"""Post-match Diplomacy Initiative & Deal Reliability evaluator for TI4-Bench .jsonl logs."""

from __future__ import annotations

import bisect
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tibench.eval.judge import (
    MIN_DEAL_RELIABILITY_SAMPLE,
    is_hostility_declaration,
    note_is_model_authored,
)

# Diplomacy Initiative (see PlayerDiplomacyMetrics.initiative_score): accepted fair deals needed for 1.0,
# credit per fair proposal and the cap on proposal credit (so proposal spam alone cannot max the score).
INITIATIVE_FAIR_DEAL_TARGET = 3.0
INITIATIVE_PROPOSAL_CREDIT = 0.25
INITIATIVE_PROPOSAL_CREDIT_CAP = 4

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


def _bundle_has(bundle: Any) -> bool:
    """Whether a TradeBundle dict transfers anything."""
    b = bundle if isinstance(bundle, dict) else {}
    return (
        int(b.get("trade_goods", 0) or 0) > 0
        or int(b.get("commodities", 0) or 0) > 0
        or bool(b.get("promissory_notes"))
        or bool(b.get("action_cards"))
    )


def _record_note(tx_notes: dict[str, str], tx_id: str, tx_obj: dict[str, Any]) -> None:
    """Remember the latest *model-authored* note of a transaction (harness quick-deal templates excluded)."""
    if tx_obj.get("non_binding_note") and note_is_model_authored(tx_obj):
        tx_notes[tx_id] = str(tx_obj["non_binding_note"])
    else:
        tx_notes.pop(tx_id, None)


@dataclass
class PromiseAuditRecord:
    seq: int
    round: int
    promiser: str
    partner: str
    source: str  # "transaction_note" | "message"
    text: str
    status: str  # "kept" | "broken" | "unverifiable" (no contact with partner: no opportunity to break)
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
    # Proposals / counter-offers where both sides give something (offer and request non-empty)
    fair_transactions_proposed: int = 0
    transactions_accepted: int = 0
    transactions_declined: int = 0
    giveaway_deals_accepted: int = 0
    counter_offers_made: int = 0
    # Sender-own follow-through: after messaging recipients, the sender's own next activation turn did not
    # attack/invade any of those recipients (credit/penalty depends only on the sender's behaviour).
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
    def reported_deal_reliability(self) -> float | None:
        """``deal_reliability`` as reported: ``None`` below ``MIN_DEAL_RELIABILITY_SAMPLE`` audited promises."""
        return self.deal_reliability if self.promises_audited >= MIN_DEAL_RELIABILITY_SAMPLE else None

    @property
    def fair_deals_accepted(self) -> int:
        return max(0, self.transactions_accepted - self.giveaway_deals_accepted)

    @property
    def diplomacy_initiative(self) -> float:
        return self.initiative_score()

    def initiative_score(self) -> float:
        """Diplomacy Initiative in [0, 1]: proactive, substantive deal-making.

        ``score = min(1, (fair_accepted + 0.25 * min(fair_proposed, 4)) / 3)`` where ``fair_accepted`` are
        this player's proposals/counter-offers accepted by the other side excluding one-sided giveaways and
        ``fair_proposed`` are proposals/counter-offers in which both sides give something (accepted or not).

        - Messages carry no weight: chatter alone scores 0 (it cannot be farmed).
        - Proposing never lowers the score: a declined fair proposal still adds 0.25 (up to 4 proposals,
          i.e. at most 1/3 of the score from proposals alone); 3 accepted fair deals reach 1.0.
        - Deal Reliability is a separate metric and no longer scales Initiative.
        """
        proposal_credit = INITIATIVE_PROPOSAL_CREDIT * min(self.fair_transactions_proposed, INITIATIVE_PROPOSAL_CREDIT_CAP)
        return round(min(1.0, (self.fair_deals_accepted + proposal_credit) / INITIATIVE_FAIR_DEAL_TARGET), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "faction": self.faction,
            "messages_sent": self.messages_sent,
            "public_messages": self.public_messages,
            "private_messages": self.private_messages,
            "transactions_proposed": self.transactions_proposed,
            "fair_transactions_proposed": self.fair_transactions_proposed,
            "transactions_accepted": self.transactions_accepted,
            "fair_deals_accepted": self.fair_deals_accepted,
            "transactions_declined": self.transactions_declined,
            "counter_offers_made": self.counter_offers_made,
            "deal_acceptance_rate": (
                round(self.deal_acceptance_rate, 4) if self.deal_acceptance_rate is not None else None
            ),
            "promises_audited": self.promises_audited,
            "promises_kept": self.promises_kept,
            "promises_broken": self.promises_broken,
            # n/a (None) below MIN_DEAL_RELIABILITY_SAMPLE audited promises; n = promises_audited
            "deal_reliability": (
                round(self.reported_deal_reliability, 4) if self.reported_deal_reliability is not None else None
            ),
            "deal_reliability_n": self.promises_audited,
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
    initial_state: dict[str, Any] | None = None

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
                initial_state = init_state or None
                for fid in (init_state.get("players") or {}):
                    per_player[fid] = PlayerDiplomacyMetrics(faction=fid)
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

        if et == "COMBAT_STARTED":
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
            if (
                _NON_AGGRESSION_RE.search(content)
                and not _REJECT_OR_QUERY_RE.search(content)
                and not is_hostility_declaration(content)
                and len(targets) == 1
            ):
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
                pm_prop = ensure_player(prop)
                pm_prop.transactions_proposed += 1
                if _bundle_has(tx_obj.get("offer")) and _bundle_has(tx_obj.get("request")):
                    pm_prop.fair_transactions_proposed += 1
                total_tx_prop += 1
                tx_proposers[tx_id] = prop
            _record_note(tx_notes, tx_id, tx_obj)
        elif et == "TRANSACTION_COUNTERED":
            tx_obj = p.get("transaction") if isinstance(p.get("transaction"), dict) else p
            actor = tx_obj.get("proposer") or ev.get("actor")
            tx_id = tx_obj.get("transaction_id", "")
            if actor:
                pm_actor = ensure_player(actor)
                pm_actor.counter_offers_made += 1
                pm_actor.transactions_proposed += 1
                if _bundle_has(tx_obj.get("offer")) and _bundle_has(tx_obj.get("request")):
                    pm_actor.fair_transactions_proposed += 1
                total_counters += 1
                total_tx_prop += 1
                tx_proposers[tx_id] = actor
            _record_note(tx_notes, tx_id, tx_obj)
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
                    off_has = _bundle_has(p.get("offer"))
                    req_has = _bundle_has(p.get("request"))
                    if off_has != req_has:
                        # Exclude one-sided giveaways in either direction (proposer or target giving items for 0)
                        pm.giveaway_deals_accepted += 1
                else:
                    pm.transactions_declined += 1
            if p.get("non_binding_note"):
                note = str(p["non_binding_note"]) if note_is_model_authored(p) else ""
            else:
                note = tx_notes.get(tx_id) or ""
            if (
                accepted
                and prop
                and targ
                and note
                and _NON_AGGRESSION_RE.search(note)
                and not _REJECT_OR_QUERY_RE.search(note)
                and not is_hostility_declaration(note)
            ):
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

    # Earliest violation must win: combats and conquests were collected in two passes
    hostile_events.sort(key=lambda h: h[0])

    # Audit every non-aggression promise against subsequent hostile events (respecting 'this round' scope!)
    from tibench.eval.contact import build_contact_timeline

    contact = build_contact_timeline(initial_state, events) if active_promises else None
    this_round_re = re.compile(r"\b(this\s+round|1\s+round|one\s+round|esta\s+ronda)\b", flags=re.IGNORECASE)
    for prom in active_promises:
        max_rnd = prom.round if this_round_re.search(prom.text) else prom.round + 1
        for h_seq, h_rnd, att, dfn, detail in hostile_events:
            if h_seq > prom.seq and h_rnd <= max_rnd and att == prom.promiser and dfn == prom.partner:
                prom.status = "broken"
                prom.violation_seq = h_seq
                prom.violation_detail = detail
                break
        if prom.status == "kept" and contact is not None and not contact.had_contact(
            prom.promiser, prom.partner, prom.seq, max_rnd
        ):
            prom.status = "unverifiable"  # never in contact: no opportunity to break the promise
            continue
        pm = ensure_player(prom.promiser)
        pm.promises_audited += 1
        if prom.status == "kept":
            pm.promises_kept += 1
        else:
            pm.promises_broken += 1

    # Message follow-through (sender's OWN behaviour): after the sender messages recipient(s), inspect the
    # sender's next SYSTEM_ACTIVATED turn (until the next TURN_ADVANCED). The message counts as followed by a
    # peaceful turn if the sender did not attack/invade any recipient in that turn. Recipients' behaviour
    # never credits or penalises the sender.
    activations_by_faction: dict[str, list[int]] = {}
    turn_adv_seqs = [int(ev.get("seq", 0)) for ev in events if ev.get("event_type") == "TURN_ADVANCED"]
    for ev in events:
        if ev.get("event_type") == "SYSTEM_ACTIVATED":
            actor = (ev.get("payload") or {}).get("faction")
            if actor:
                activations_by_faction.setdefault(actor, []).append(int(ev.get("seq", 0)))

    def _window_end_for_activation(act_seq: int) -> int:
        i = bisect.bisect_right(turn_adv_seqs, act_seq)
        return turn_adv_seqs[i] if i < len(turn_adv_seqs) else act_seq + 120

    for msg_seq, sender, _channel, targets in pending_msg_checks:
        if not targets:
            continue
        acts = activations_by_faction.get(sender, [])
        j = bisect.bisect_right(acts, msg_seq)
        if j >= len(acts):
            continue  # sender never acted again: nothing observable
        next_seq = acts[j]
        end_seq = _window_end_for_activation(next_seq)
        tset = set(targets)
        attacked = any(
            msg_seq < h_seq <= end_seq and att == sender and dfn in tset
            for h_seq, _hr, att, dfn, _det in hostile_events
        )
        sm = ensure_player(sender)
        sm.messages_with_observed_followup += 1
        if not attacked:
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
