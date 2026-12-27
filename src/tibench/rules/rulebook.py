"""Deterministic zero-latency TI4-Lite rulebook & game-catalog lookup for LLM agents."""

from __future__ import annotations

import re
from typing import Any

from tibench.rules.cards import ACTION_CARDS, AGENDAS, OBJECTIVES, PROMISSORY_NOTES, STRATEGY_CARDS
from tibench.rules.factions import FACTIONS
from tibench.rules.techs import TECHNOLOGIES
from tibench.rules.units import BASE_UNIT_SPECS, FACTION_FLAGSHIP_SPECS

CORE_RULES_ENTRIES: dict[str, str] = {
    "scoring": (
        "Status Phase: each player may score at most 1 revealed Public Objective (requires controlling all Home planets) "
        "and 1 Status Phase Secret Objective. Max 3 total Secret Objectives (scored + in hand). First to 10 VP wins immediately; "
        "otherwise the game ends immediately when a 6th Stage II Public Objective would be revealed (LRR 81.2)."
    ),
    "status_phase": (
        "Status Phase steps: (1) Score Objectives in initiative order (up to 1 Public if you control all Home planets + 1 Status Secret), "
        "(2) Reveal 1 new Public Objective (Stage I R1-R5, Stage II after), (3) Draw Action Cards (1, or 2 w/ Neural Motivator; hand limit 7), "
        "(4) Remove Command Tokens, (5) Gain & Redistribute Tokens (+2, +3 w/ Hyper Metabolism or Sol Versatile), (6) Ready planets, (7) Repair, (8) Return Strategy Cards."
    ),
    "mecatol_custodians": (
        "Mecatol Rex (system 18_mecatol, 1R/6I): before Custodians is claimed, landing infantry on Mecatol costs 6 ready "
        "Influence (or Trade Goods), grants +1 VP immediately, and unlocks the Agenda Phase at the end of every Status Phase."
    ),
    "combat": (
        "Space Combat order: (1) Space Cannon Offense (PDS II / Xxcha Flagship), (2) Anti-Fighter Barrage (Destroyers), "
        "(3) Start-of-round abilities (Morale Boost +1, Skilled Retreat, Barony Munitions Reserves 2TG reroll, Hacan Wrath of Kenara), "
        "(4) Combat rolls (d10 + mod >= combat), (5) Assign hits (Sustain Damage -> opponent may play Direct Hit), "
        "(6) Repair (Duranium Armor / Barony Flagship), (7) Retreat (defender then attacker to adjacent friendly system without enemy ships)."
    ),
    "bombardment_planetary_shield": (
        "Before Ground Combat, Dreadnoughts and Flagships fire Bombardment against enemy ground forces on invaded planets. "
        "PDS provides Planetary Shield blocking Bombardment. Plasma Scoring adds +1 die to Bombardment and Space Cannon."
    ),
    "agenda_voting": (
        "After Custodians is claimed, 2 Agendas are resolved each Status Phase. Players vote in clockwise order from left of Speaker "
        "(Speaker votes last). Exhaust planets for their Influence as votes (Trade Goods cannot be spent directly on votes except via Bribery). "
        "Imperial Rider prevents voting on that agenda and grants +1 VP if your predicted outcome wins."
    ),
    "tiebreakers": (
        "When the game ends without anyone reaching the VP goal (round limit or public objectives exhausted), players are ranked by "
        "VP, then (1) more scored objectives, (2) more controlled planets, (3) more Trade Goods, (4) initiative order "
        "(lowest Strategy Card number held; if none, clockwise from the Speaker). If several players reach the VP goal "
        "simultaneously, the one earliest in initiative order wins."
    ),
    "space_cannon": (
        "PDS fires Space Cannon Defense at invading ground forces in its system. PDS II (and Xxcha Flagship) also fire "
        "Space Cannon Offense into adjacent systems against arriving fleets. Graviton Laser System forces Space Cannon Offense "
        "hits onto non-fighter ships first, spilling excess hits to Fighters."
    ),
    "capacity_fleet_supply": (
        "Non-fighter ships in any system cannot exceed your Fleet Supply tokens (+2 for Barony). "
        "Fighters and Infantry in space must fit within ship Capacity (+3 fighter support per friendly Space Dock in the system). "
        "Capacity is enforced on both departure and arrival systems."
    ),
    "production_blockade": (
        "Space Dock Production limit = planet resources + 2. Sarween Tools reduces total production cost by 1. "
        "A Space Dock in a system containing enemy ships is BLOCKADED and may only produce Infantry (no ships)."
    ),
    "anomalies_wormholes": (
        "Supernova: impassable. Asteroid Field: impassable unless you own Antimass Deflectors. "
        "Nebula: stops movement on entry, leaving caps move to 1, defender gets +1 in space combat (ignored under Shared Research law). "
        "Gravity Rift: +1 move when exiting/passing through, but each ship rolls d10 and is destroyed on 1-3. "
        "Alpha wormholes are mutually adjacent; Beta wormholes are mutually adjacent (unless Enforced Travel Ban law)."
    ),
    "diplomacy_transactions": (
        "Neighbors (or anyone with Hacan via Guild Ships) may execute 1 binding transaction per pair per turn. "
        "Transactions MUST exchange at least 1 item (Trade Goods, Commodities, max 1 Promissory Note per side, or Action Cards if Hacan is involved). "
        "Received Commodities immediately flip into Trade Goods. Support for the Throne grants +1 VP immediately and is returned (-1 VP) if you activate the issuer's system."
    ),
}


def _build_index() -> list[tuple[str, str, str]]:
    """Build deterministic `(id, category, summary)` entries across all rules and catalogs."""
    entries: list[tuple[str, str, str]] = []
    for k, v in CORE_RULES_ENTRIES.items():
        entries.append((k, "rule", v))
    for fid, fdef in FACTIONS.items():
        fs = FACTION_FLAGSHIP_SPECS[fid]
        entries.append(
            (
                fid.value,
                "faction",
                f"{fdef.name} (home={fdef.home_system_id}, comm={fdef.commodities}, starting_techs={list(fdef.starting_techs)}). "
                f"Flagship {fdef.flagship_name}: cost={fs.cost} cb={fs.combat}x{fs.combat_dice} mv={fs.move} cap={fs.capacity}. "
                f"Abilities: {' '.join(fdef.abilities)}",
            )
        )
    for ut, spec in BASE_UNIT_SPECS.items():
        entries.append(
            (
                ut.value,
                "unit",
                f"Unit {ut.value}: cost={spec.cost} cb={spec.combat}x{spec.combat_dice} mv={spec.move} cap={spec.capacity} "
                f"sustain={spec.sustain_damage} bombard={spec.bombardment_value}x{spec.bombardment_dice} "
                f"afb={spec.afb_value}x{spec.afb_dice} sc={spec.space_cannon_value}x{spec.space_cannon_dice} limit={spec.plastic_limit}",
            )
        )
    for sc_id, sc in STRATEGY_CARDS.items():
        entries.append(
            (
                sc_id.value,
                "strategy_card",
                f"#{sc.initiative} {sc.name}: Primary: {sc.primary_summary} | Secondary: {sc.secondary_summary}",
            )
        )
    for tid, tdef in TECHNOLOGIES.items():
        prereqs = ", ".join(f"{k.value}:{v}" for k, v in tdef.prerequisites.items()) or "none"
        entries.append(
            (tid, "technology", f"{tdef.name} ({tdef.color.value}, prereqs={prereqs}): {tdef.description}")
        )
    for cid, cdef in ACTION_CARDS.items():
        entries.append(
            (cid, "action_card", f"{cdef.name} [timing={cdef.timing.value}]: {cdef.description}")
        )
    for oid, odef in OBJECTIVES.items():
        entries.append(
            (oid, "objective", f"{odef.name} ({odef.stage.value}, +{odef.vp} VP): {odef.description}")
        )
    for aid, adef in AGENDAS.items():
        entries.append(
            (aid, "agenda", f"{adef.name} ({adef.kind.value}, {adef.outcome_type.value}): {adef.description}")
        )
    for nt, ndef in PROMISSORY_NOTES.items():
        desc = ndef if isinstance(ndef, str) else f"{getattr(ndef, 'name', nt.value)}: {getattr(ndef, 'description', ndef)}"
        entries.append((nt.value, "promissory_note", f"{nt.value}: {desc}"))
    return entries


_RULE_INDEX: list[tuple[str, str, str]] = _build_index()


_STOPWORDS = frozenset({"to", "in", "on", "of", "by", "do", "is", "it", "or", "at", "as", "an", "be", "if", "no", "so", "up"})


def lookup_rule(query: str, max_results: int = 3) -> dict[str, Any]:
    """Deterministic keyword & exact-ID lookup across TI4-Lite rules, factions, units, techs, and cards."""
    q_raw = query.strip().lower()
    if not q_raw:
        return {"query": query, "matches": [], "hint": "Provide a card/tech/faction/rule name, e.g. 'gravity_drive' or 'bombardment'."}

    q_norm = re.sub(r"[^a-z0-9_]+", "_", q_raw).strip("_")
    tokens = [t for t in re.split(r"[^a-z0-9]+", q_raw) if len(t) >= 2 and t not in _STOPWORDS]

    scored: list[tuple[int, str, str, str]] = []
    for eid, cat, text in _RULE_INDEX:
        low_id = eid.lower()
        low_txt = text.lower()
        id_words = set(re.split(r"[^a-z0-9]+", low_id))
        txt_words = set(re.split(r"[^a-z0-9]+", low_txt))
        score = 0
        if q_norm == low_id or q_raw == low_id:
            score += 100
        elif q_norm in id_words or (len(q_norm) >= 4 and q_norm in low_id):
            score += 45
        if len(q_raw) >= 4 and q_raw in low_txt:
            score += 20
        for tok in tokens:
            if tok in id_words:
                score += 20
            elif len(tok) >= 4 and any(w.startswith(tok) for w in id_words):
                score += 14
            elif tok in txt_words:
                score += 8
            elif len(tok) >= 5 and any(w.startswith(tok) for w in txt_words):
                score += 4
        if score > 0:
            scored.append((score, eid, cat, text))

    scored.sort(key=lambda x: (-x[0], x[1]))
    top = [
        {"id": eid, "category": cat, "summary": text[:280]}
        for _, eid, cat, text in scored[: max(1, min(3, max_results))]
    ]
    return {"query": query, "matches": top}
