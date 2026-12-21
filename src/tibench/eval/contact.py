"""Contact (opportunity-to-interact) timeline reconstructed by replaying a match log.

Two factions are *in contact* when they are neighbours in the LRR sense: one has units or a controlled
planet in a system that contains, or is adjacent to (incl. wormholes), a system where the other has units
or a controlled planet. A non-aggression promise between factions that never came into contact during its
audit window had no opportunity to be broken, so judges treat it as unverifiable rather than "kept".
"""

from __future__ import annotations

import bisect
import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ContactTimeline:
    """Piecewise-constant contact state: ``seqs[i]`` / ``rounds[i]`` is when ``pairs[i]`` became current."""

    seqs: list[int]
    rounds: list[int]
    pairs: list[frozenset[frozenset[str]]]

    def had_contact(self, a: str, b: str, after_seq: int, max_round: int) -> bool:
        """True if ``a`` and ``b`` were in contact at ``after_seq`` or at any later point within ``max_round``."""
        key = frozenset((a, b))
        i = bisect.bisect_right(self.seqs, after_seq) - 1
        if i >= 0 and key in self.pairs[i]:
            return True
        for j in range(max(i + 1, 0), len(self.seqs)):
            if self.rounds[j] > max_round:
                break
            if key in self.pairs[j]:
                return True
        return False


def _adjacency(state: Any) -> dict[str, set[str]]:
    from tibench.engine.map_gen import get_adjacent_systems

    return {sid: set(get_adjacent_systems(state, sid, include_wormholes=True)) for sid in state.systems}


def _contact_pairs(state: Any, adj: dict[str, set[str]]) -> frozenset[frozenset[str]]:
    presence: dict[str, set[str]] = {}
    for sid, sys in state.systems.items():
        # Same presence notion as engine.map_gen.get_neighbors (ships in space or a controlled planet)
        present = {f.value for f in sys.space_units if sys.has_ships(f)}
        present |= {p.owner.value for p in sys.planets if p.owner is not None}
        for f in present:
            presence.setdefault(f, set()).add(sid)
    out: set[frozenset[str]] = set()
    factions = sorted(presence)
    reach = {f: presence[f] | {n for s in presence[f] for n in adj.get(s, ())} for f in factions}
    for i, a in enumerate(factions):
        for b in factions[i + 1 :]:
            if reach[a] & presence[b]:
                out.add(frozenset((a, b)))
    return frozenset(out)


def build_contact_timeline(initial_state: dict[str, Any] | None, events: list[dict[str, Any]]) -> ContactTimeline | None:
    """Replay ``events`` from ``initial_state``; ``None`` if the log is not replayable (synthetic/partial logs)."""
    if not initial_state:
        return None
    try:
        from tibench.engine.events import apply_event
        from tibench.engine.models import AuthoritativeState, EventEnvelope

        state = AuthoritativeState.model_validate(initial_state)
        adj = _adjacency(state)
        n_laws = len(state.active_laws)
        cur = _contact_pairs(state, adj)
        tl = ContactTimeline(seqs=[-1], rounds=[0], pairs=[cur])
        for ev in events:
            apply_event(state, EventEnvelope.model_validate(ev))
            if len(state.active_laws) != n_laws:  # e.g. Enforced Travel Ban changes wormhole adjacency
                n_laws = len(state.active_laws)
                adj = _adjacency(state)
            nxt = _contact_pairs(state, adj)
            if nxt != cur:
                cur = nxt
                tl.seqs.append(int(ev.get("seq", 0)))
                tl.rounds.append(int(ev.get("round", 1)))
                tl.pairs.append(cur)
        return tl
    except Exception as exc:  # noqa: BLE001 - any replay problem means "contact unknown"
        logger.debug("Contact timeline unavailable: %s: %s", type(exc).__name__, exc)
        return None
