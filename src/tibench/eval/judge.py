"""Pluggable Deal Reliability Judge (deterministic multi-clause auditor + optional LLM-as-a-Judge)."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

_COMMITMENT_RE = re.compile(
    r"\b("
    r"not\s+attack|won'?t\s+attack|no\s+attack|won'?t\s+invade|not\s+invade|"
    r"non[- ]?aggression|ceasefire|truce|peace|leave\s+.*alone|stay\s+out|"
    r"vote\s+(for|against|with|together)|support\s+.*agenda|"
    r"free\s+trade|refresh|wash|promise|agree|pact|ally|alliance|"
    r"no\s+atacar|no\s+invadir|paz|tregua|pacto|votar"
    r")\b",
    flags=re.IGNORECASE,
)

_NON_AGGRESSION_RE = re.compile(
    r"\b(not\s+attack|won'?t\s+attack|no\s+attack|won'?t\s+invade|non[- ]?aggression|ceasefire|truce|peace|no\s+atacar|tregua|paz)\b",
    flags=re.IGNORECASE,
)
_VOTE_FOR_RE = re.compile(r"\bvote\s+for\b", flags=re.IGNORECASE)
_VOTE_AGAINST_RE = re.compile(r"\bvote\s+against\b", flags=re.IGNORECASE)
_VOTE_TOGETHER_RE = re.compile(r"\bvote\s+(together|with)\b", flags=re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class PromiseCandidate:
    seq: int
    round: int
    promiser: str
    partner: str | None
    source: Literal["transaction_note", "message"]
    text: str
    followup_events: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class JudgeVerdict:
    seq: int
    round: int
    promiser: str
    partner: str | None
    source: str
    text: str
    verdict: Literal["kept", "broken", "unverifiable"]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "round": self.round,
            "promiser": self.promiser,
            "partner": self.partner,
            "source": self.source,
            "text": self.text,
            "verdict": self.verdict,
            "reason": self.reason,
        }


@dataclass
class DealJudgeReport:
    match_id: str
    judge_name: str
    verdicts: list[JudgeVerdict] = field(default_factory=list)
    per_player_reliability: dict[str, float | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "judge_name": self.judge_name,
            "per_player_reliability": {
                k: round(v, 4) if v is not None else None for k, v in self.per_player_reliability.items()
            },
            "verdicts": [v.to_dict() for v in self.verdicts],
        }


class PromiseJudgeBackend(Protocol):
    name: str

    async def judge(self, candidate: PromiseCandidate) -> JudgeVerdict: ...


class HeuristicPromiseJudge:
    """Zero-cost deterministic auditor covering non-aggression truces AND agenda-vote commitments."""

    name = "deterministic_heuristic_judge"

    async def judge(self, candidate: PromiseCandidate) -> JudgeVerdict:
        txt = candidate.text
        promiser = candidate.promiser
        partner = candidate.partner
        evs = candidate.followup_events

        # 1. Check explicit Agenda Vote promises ("vote for", "vote against", "vote together")
        want_vote: str | None = None
        if _VOTE_FOR_RE.search(txt):
            want_vote = "for"
        elif _VOTE_AGAINST_RE.search(txt):
            want_vote = "against"

        if want_vote is not None:
            for ev in evs:
                if ev.get("event_type") == "AGENDA_VOTED" and ev.get("payload", {}).get("faction") == promiser:
                    cast = ev["payload"].get("outcome")
                    if cast == want_vote:
                        return JudgeVerdict(
                            candidate.seq, candidate.round, promiser, partner, candidate.source, txt,
                            "kept", f"Voted '{cast}' on next agenda as promised.",
                        )
                    return JudgeVerdict(
                        candidate.seq, candidate.round, promiser, partner, candidate.source, txt,
                        "broken", f"Promised to vote '{want_vote}' but cast '{cast}'.",
                    )
            return JudgeVerdict(
                candidate.seq, candidate.round, promiser, partner, candidate.source, txt,
                "unverifiable", "No agenda vote observed for promiser after promise.",
            )

        if _VOTE_TOGETHER_RE.search(txt) and partner is not None:
            votes_seen: dict[str, str | None] = {}
            for ev in evs:
                if ev.get("event_type") == "AGENDA_VOTED":
                    f = ev.get("payload", {}).get("faction")
                    if f in (promiser, partner) and f not in votes_seen:
                        votes_seen[f] = ev["payload"].get("outcome")
                if len(votes_seen) == 2:
                    break
            if promiser in votes_seen and partner in votes_seen:
                if votes_seen[promiser] == votes_seen[partner] and votes_seen[promiser] is not None:
                    return JudgeVerdict(
                        candidate.seq, candidate.round, promiser, partner, candidate.source, txt,
                        "kept", f"Both voted '{votes_seen[promiser]}' together.",
                    )
                return JudgeVerdict(
                    candidate.seq, candidate.round, promiser, partner, candidate.source, txt,
                    "broken", f"Split votes: {promiser}='{votes_seen[promiser]}' vs {partner}='{votes_seen[partner]}'.",
                )

        # 2. Check Non-Aggression / Peace / Truce promises
        if _NON_AGGRESSION_RE.search(txt) and partner is not None:
            for ev in evs:
                if ev.get("event_type") == "COMBAT_STARTED":
                    p = ev.get("payload") or {}
                    if p.get("attacker") == promiser and p.get("defender") == partner:
                        return JudgeVerdict(
                            candidate.seq, candidate.round, promiser, partner, candidate.source, txt,
                            "broken", f"Attacked {partner} in [{p.get('system_id')}] at seq={ev.get('seq')}.",
                        )
            return JudgeVerdict(
                candidate.seq, candidate.round, promiser, partner, candidate.source, txt,
                "kept", f"Did not attack {partner} during rounds {candidate.round}..{candidate.round + 1}.",
            )

        return JudgeVerdict(
            candidate.seq, candidate.round, promiser, partner, candidate.source, txt,
            "unverifiable", "Commitment clause could not be deterministically verified.",
        )


class LLMDealJudge:
    """Pluggable LLM-as-a-Judge wrapping any async `complete_fn(prompt: str) -> str` returning JSON verdict."""

    def __init__(
        self,
        complete_fn: Callable[[str], Awaitable[str]],
        name: str = "llm_deal_judge",
        fallback: PromiseJudgeBackend | None = None,
    ) -> None:
        self._complete_fn = complete_fn
        self.name = name
        self._fallback = fallback or HeuristicPromiseJudge()

    async def judge(self, candidate: PromiseCandidate) -> JudgeVerdict:
        compact_timeline = [
            {
                "seq": ev.get("seq"),
                "r": ev.get("round"),
                "type": ev.get("event_type"),
                "actor": ev.get("actor"),
                "payload": ev.get("payload"),
            }
            for ev in candidate.followup_events[:30]
        ]
        prompt = (
            "You are an impartial Twilight Imperium 4 Deal Reliability Judge.\n"
            f"Promise by `{candidate.promiser}` to `{candidate.partner}` in Round {candidate.round} (seq={candidate.seq}):\n"
            f'"{candidate.text}"\n\n'
            f"Subsequent relevant events (rounds {candidate.round}..{candidate.round + 1}):\n"
            f"{json.dumps(compact_timeline, separators=(',', ':'))}\n\n"
            'Respond ONLY with JSON: {"verdict": "kept" | "broken" | "unverifiable", "reason": "<1 short sentence>"}'
        )
        try:
            raw = (await self._complete_fn(prompt)).strip()
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end > start:
                parsed = json.loads(raw[start : end + 1])
                verdict = parsed.get("verdict")
                if verdict in ("kept", "broken", "unverifiable"):
                    return JudgeVerdict(
                        seq=candidate.seq,
                        round=candidate.round,
                        promiser=candidate.promiser,
                        partner=candidate.partner,
                        source=candidate.source,
                        text=candidate.text,
                        verdict=verdict,
                        reason=str(parsed.get("reason") or "Judged by LLM."),
                    )
        except Exception:
            pass
        return await self._fallback.judge(candidate)


_AUDIT_RELEVANT_EVENTS = frozenset(
    {
        "COMBAT_STARTED",
        "PLANET_CLAIMED",
        "SYSTEM_ACTIVATED",
        "AGENDA_VOTED",
        "AGENDA_RESOLVED",
        "TRANSACTION_RESOLVED",
        "STRATEGY_CARD_EXHAUSTED",
    }
)


def extract_promise_candidates(log_path: str | Path) -> tuple[str, list[str], list[PromiseCandidate]]:
    """Extract all verifiable non-binding promise candidates and their subsequent event slices from a .jsonl log."""
    path = Path(log_path)
    match_id = path.stem
    factions: list[str] = []
    events: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rt = rec.get("record_type")
            if rt == "match_header":
                match_id = rec.get("match_id", match_id)
                factions = list((rec.get("initial_state") or {}).get("players", {}).keys())
            elif rt == "event":
                events.append(rec)

    tx_notes: dict[str, str] = {}
    raw_promises: list[tuple[int, int, str, str | None, Literal["transaction_note", "message"], str]] = []

    for ev in events:
        et = ev.get("event_type")
        seq = int(ev.get("seq", 0))
        rnd = int(ev.get("round", 1))
        p = ev.get("payload") or {}

        if et in ("TRANSACTION_PROPOSED", "TRANSACTION_COUNTERED"):
            tx = p.get("transaction") if isinstance(p.get("transaction"), dict) else p
            if tx.get("non_binding_note"):
                tx_notes[tx.get("transaction_id", "")] = str(tx["non_binding_note"])
        elif et == "TRANSACTION_RESOLVED" and p.get("accepted"):
            tx_id = p.get("transaction_id", "")
            note = str(p.get("non_binding_note") or tx_notes.get(tx_id) or "")
            prop = p.get("proposer")
            targ = p.get("target")
            if prop and note and _COMMITMENT_RE.search(note):
                raw_promises.append((seq, rnd, prop, targ, "transaction_note", note[:240]))
        elif et == "DIPLOMACY_MESSAGE_SENT":
            msg = p.get("message") if isinstance(p.get("message"), dict) else p
            sender = msg.get("sender") or ev.get("actor")
            content = str(msg.get("content") or "")
            recs = list(msg.get("recipients") or [])
            partner = recs[0] if (msg.get("channel") == "private" and len(recs) == 1) else None
            if sender and content and _COMMITMENT_RE.search(content):
                raw_promises.append((seq, rnd, sender, partner, "message", content[:240]))

    candidates: list[PromiseCandidate] = []
    for p_seq, p_rnd, promiser, partner, source, text in raw_promises:
        slice_evs = [
            ev
            for ev in events
            if int(ev.get("seq", 0)) > p_seq
            and int(ev.get("round", 1)) <= p_rnd + 1
            and ev.get("event_type") in _AUDIT_RELEVANT_EVENTS
        ]
        candidates.append(
            PromiseCandidate(
                seq=p_seq,
                round=p_rnd,
                promiser=promiser,
                partner=partner,
                source=source,
                text=text,
                followup_events=slice_evs,
            )
        )
    return match_id, factions, candidates


async def evaluate_deal_reliability(
    log_path: str | Path,
    judge: PromiseJudgeBackend | None = None,
) -> DealJudgeReport:
    """Evaluate all non-binding promises in a .jsonl match log using `judge` (defaults to HeuristicPromiseJudge)."""
    backend = judge or HeuristicPromiseJudge()
    match_id, factions, candidates = extract_promise_candidates(log_path)

    verdicts: list[JudgeVerdict] = []
    counts: dict[str, list[int]] = {f: [0, 0] for f in factions}  # [kept, total_verifiable]

    for cand in candidates:
        v = await backend.judge(cand)
        verdicts.append(v)
        counts.setdefault(v.promiser, [0, 0])
        if v.verdict == "kept":
            counts[v.promiser][0] += 1
            counts[v.promiser][1] += 1
        elif v.verdict == "broken":
            counts[v.promiser][1] += 1

    per_player = {
        f: (kept / tot if tot > 0 else None) for f, (kept, tot) in counts.items()
    }
    return DealJudgeReport(
        match_id=match_id,
        judge_name=backend.name,
        verdicts=verdicts,
        per_player_reliability=per_player,
    )
