"""Variant B 3-Block Prompt Caching builder: shared cross-player Blocks 1+2, closed options, legal domains & diplomacy."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from tibench.engine.legal_domain import compute_legal_domain
from tibench.engine.map_gen import get_adjacent_systems, hex_distance
from tibench.engine.models import (
    AuthoritativeState,
    EventEnvelope,
    PendingDecision,
    ValidationErrorDetail,
)
from tibench.engine.player_view import build_player_view
from tibench.harness.options import ClosedOption, build_closed_options
from tibench.harness.tools import (
    ALLOWED_TOOLS_BY_DECISION,
    AUXILIARY_TOOLS,
    ToolSpec,
    get_game_tool_specs,
)
from tibench.rules.cards import STRATEGY_CARDS
from tibench.rules.factions import FACTIONS
from tibench.rules.types import FactionId
from tibench.rules.units import BASE_UNIT_SPECS, FACTION_FLAGSHIP_SPECS

UNIT_SHORT: dict[str, str] = {
    "flagship": "FS",
    "dreadnought": "DN",
    "carrier": "CA",
    "cruiser": "CR",
    "destroyer": "DD",
    "fighter": "FF",
    "infantry": "IN",
    "pds": "PDS",
    "space_dock": "SD",
}


@dataclass(frozen=True, slots=True)
class PromptBlocks:
    """Volatility-ordered prompt blocks optimized for provider & local KV prefix caching."""

    static_system: str       # Block 1: Shared rules + Variant B protocol (identical across ALL players)
    semi_static_context: str # Block 2 (combined): Shared public round summaries + compact board + public round events
    dynamic_prompt: str      # Block 3: Faction dossier, private hand, closed options / legal domain, chat & budget
    tools: list[ToolSpec]    # Static 15-tool catalog pinned alongside Block 1
    round_static_context: str = ""  # Block 2a: Immutable for the entire round (Anthropic Breakpoint 3!)
    round_events_log: str = ""      # Block 2b: Append-only public events of current round (does NOT bust Breakpoint 3)

    def static_prefix_hash(self) -> str:
        return hashlib.sha256(self.static_system.encode("utf-8")).hexdigest()[:16]

    def cacheable_prefix_hash(self) -> str:
        raw = self.static_system + "\n---\n" + self.semi_static_context
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def build_static_system_prompt(
    faction: FactionId | None = None,
    num_players: int = 6,
    max_rounds: int = 9,
    vp_to_win: int = 10,
    max_aux_calls_per_turn: int = 4,
) -> str:
    """Build Block 1 (Static): concise, shared byte-for-byte across ALL seats for maximum KV-cache reuse."""
    del faction

    unit_lines = [
        f"{utype.value}:c={spec.cost},cb={spec.combat},mv={spec.move},cap={spec.capacity},lim={spec.plastic_limit or 'inf'}"
        + (",sustain" if spec.sustain_damage else "")
        + (f",afb={spec.afb_value}x{spec.afb_dice}" if spec.afb_value else "")
        + (f",bomb={spec.bombardment_value}x{spec.bombardment_dice}" if spec.bombardment_value else "")
        + (f",sc={spec.space_cannon_value}" if spec.space_cannon_value else "")
        for utype, spec in BASE_UNIT_SPECS.items()
    ]

    sc_lines = [
        f"{sc.initiative}.{sc.card_id.value}: {sc.primary_summary}"
        for sc in sorted(STRATEGY_CARDS.values(), key=lambda x: x.initiative)
    ]

    return "\n".join(
        [
            f"You are an expert TI4-Lite v1 strategic & diplomatic agent ({num_players}p, first to {vp_to_win} VP wins, max {max_rounds} rounds).",
            "PHASES: Strategy->Action->Status->Agenda(after Mecatol Custodians: 6 Inf -> +1 VP).",
            f"Strategy: {'2 cards/player (4p)' if num_players == 4 else '1 card/player'}; unpicked +1 TG. Must exhaust all Strategy Cards before pass_turn.",
            "TACTICAL FLOW: 1) activate_system -> 2) move_ships (respect capacity & fleet_supply) -> 3) Space Cannon/Combat -> 4) commit_ground_forces -> 5) produce_units at Space Dock.",
            f"DIPLOMACY: Up to {max_aux_calls_per_turn} aux calls/turn (inspect_system, lookup_rule, send_message, propose_transaction). Trades are binding; non_binding_note promises are non-binding.",
            "OPTIONS: When Block 3 shows LEGAL OPTIONS, call choose_option(option_id) with an exact listed ID.",
            "ANOMALIES: Supernova=blocked; Asteroid=needs antimass_deflectors; Nebula=stops move/+1 def; Rift=+1 mv(1-3 loss). Scoring Public Obj requires controlling Home.",
            "UNITS: " + " | ".join(unit_lines),
            "STRATEGY CARDS: " + " | ".join(sc_lines),
            "TECHS: 4 colors (B/G/R/Y) + unit upgrades; use lookup_rule(tech_id) for exact prereqs/effects.",
            "WINNING: Expand early, contest Mecatol (>=6 Inf), score Public & Secret Objectives every round, guard Home, and block the VP leader.",
        ]
    )


_SC_SHORT: dict[str, str] = {
    "leadership": "lead",
    "diplomacy": "dip",
    "politics": "pol",
    "construction": "con",
    "trade": "trd",
    "warfare": "war",
    "technology": "tec",
    "imperial": "imp",
}


def _format_live_table_standings(state: AuthoritativeState) -> str:
    """Ultra-compact (~60 tokens in 6P) real-time public scoreboard sorted by VP descending.

    Contains ONLY official TI4 public table information (never private card/secret IDs):
    VP, TG, Commodities, T/F/S command tokens, action-card & secret hand counts,
    strategy card status (`*` = exhausted), passed flag, and face-up Support for the Throne.
    """
    parts: list[str] = []
    for fid, pl in sorted(state.players.items(), key=lambda kv: (-kv[1].vp, kv[0].value)):
        sc_str = ",".join(
            f"{_SC_SHORT.get(c.value, c.value)}{'*' if c in pl.exhausted_strategy_cards else ''}"
            for c in pl.strategy_cards
        )
        sup = f",sup=[{','.join(s.value for s in pl.support_from)}]" if pl.support_from else ""
        pass_tag = ",PASS" if pl.passed else ""
        parts.append(
            f"{fid.value}:{pl.vp}VP,{pl.trade_goods}TG,{pl.commodities}Cm,"
            f"T{pl.tactic_tokens}/F{pl.fleet_tokens}/S{pl.strategy_tokens},"
            f"ac{len(pl.action_cards)},sec{len(pl.secret_objectives)},"
            f"sc=[{sc_str}]{sup}{pass_tag}"
        )
    return " | ".join(parts)


def _format_compact_board(state: AuthoritativeState) -> str:
    """Ultra-compact, deterministic, privacy-safe public board snapshot."""
    header = (
        f"R{state.round} spk={state.speaker.value} cust={'Y' if state.custodians_claimed else 'N'}"
        + (f" laws=[{','.join(law.agenda_id + ':' + law.elected_outcome for law in state.active_laws)}]" if state.active_laws else "")
    )

    lines = [header, "MAP:"]
    for sid in sorted(state.systems.keys()):
        sys = state.systems[sid]
        adj = ",".join(get_adjacent_systems(state, sid, include_wormholes=True))
        tags = f"d{hex_distance(sys.coords, (0, 0))}"
        if sys.anomaly:
            tags += f",{sys.anomaly.value}"
        if sys.wormhole:
            tags += f",wh:{sys.wormhole.value[0]}"
        parts = [f"{sid}({tags}) adj:{adj}", *_system_state_parts(sys)]
        lines.append(" | ".join(parts))

    return "\n".join(lines)


def _fmt_units(units: dict[Any, int]) -> str:
    return ",".join(
        f"{c}{UNIT_SHORT.get(getattr(u, 'value', u), getattr(u, 'value', u))}"
        for u, c in sorted(units.items(), key=lambda kv: str(getattr(kv[0], "value", kv[0])))
        if c > 0
    )


def _system_state_parts(sys: Any, *, with_static: bool = True) -> list[str]:
    """Public planet (owner/units) and space-fleet parts of one system's compact board line."""
    parts: list[str] = []
    if sys.planets:
        p_strs = []
        for p in sys.planets:
            u_str = _fmt_units(p.units)
            own = p.owner.value if p.owner else "-"
            meta_tags = []
            if with_static and p.trait is not None:
                meta_tags.append(p.trait.value[0].upper())
            if with_static and p.tech_specialty is not None:
                meta_tags.append("T:" + p.tech_specialty.value[0].upper())
            if u_str:
                meta_tags.append(u_str)
            extra = ("," + ",".join(meta_tags)) if meta_tags else ""
            res = f"{p.resources}R/{p.influence}I," if with_static else ""
            p_strs.append(f"{p.planet_id}({res}{own}{extra})")
        parts.append("P:" + ";".join(p_strs))

    ship_strs = []
    for fid, fl in sorted(sys.space_units.items(), key=lambda kv: kv[0].value):
        if fl.is_empty():
            continue
        ship_strs.append(f"{fid.value}[{_fmt_units(fl.units)}]")
    if ship_strs:
        parts.append("S:" + " ".join(ship_strs))
    return parts


def _board_state_by_system(state: AuthoritativeState) -> dict[str, str]:
    """Compact per-system public state (owners, ground units, ships) used to diff the board mid-round."""
    return {
        sid: " | ".join(_system_state_parts(sys, with_static=False)) or "empty"
        for sid, sys in sorted(state.systems.items())
    }


MAX_BOARD_DELTA_SYSTEMS = 14


def _format_board_delta(start: dict[str, str], now: dict[str, str]) -> list[str]:
    """Systems whose public state changed since the round-start snapshot (current state shown)."""
    changed = [f"{sid}: {now[sid]}" for sid in sorted(now) if start.get(sid) != now[sid]]
    if len(changed) > MAX_BOARD_DELTA_SYSTEMS:
        extra = len(changed) - MAX_BOARD_DELTA_SYSTEMS
        changed = changed[:MAX_BOARD_DELTA_SYSTEMS] + [f"+{extra} more changed (use inspect_system)"]
    return changed


def _format_public_event_line(event: EventEnvelope) -> str | None:
    """Format an event into a compact, 100% public line (identical across all seats for shared KV cache)."""
    t = event.event_type
    p = event.payload
    if t in (
        "TACTICAL_STATE_UPDATED",
        "TURN_ADVANCED",
        "SECONDARY_QUEUE_SET",
        "NEGOTIATION_QUEUE_UPDATED",
        "STATUS_SCORE_STEP_DONE",
        "REACTIVE_WINDOW_PUSHED",
        "REACTIVE_WINDOW_UPDATED",
        "REACTIVE_WINDOW_POPPED",
        "AGENDA_STATE_UPDATED",
        # Micro-bookkeeping already reflected in round snapshots / standings (saves ~45% Block 2 tokens in 6P!)
        "PLANETS_EXHAUSTED",
        "PLANETS_READIED",
        "TOKENS_UPDATED",
        "TRADE_GOODS_CHANGED",
        "COMMODITIES_CHANGED",
        "UNITS_REPAIRED",
        "UNIT_DAMAGED",
        "UNITS_LANDED",
        "STRATEGY_CARDS_RETURNED",
        "COMMAND_TOKENS_CLEARED",
        "COMBAT_STARTED",
        "COMBAT_ROUND_RESOLVED",
        "AFB_RESOLVED",
        "BOMBARDMENT_RESOLVED",
        "SPACE_CANNON_FIRED",
        "SPACE_CANNON_DEFENSE_FIRED",
        "TRANSACTION_PROPOSED",
        "TRANSACTION_COUNTERED",
    ):
        return None
    if t == "SECONDARY_RESOLVED":
        if not p.get("accepted"):
            return None
        return f"#{event.seq} {p['faction']} sec:{p['card_id']}"
    if t == "STRATEGY_CARD_EXHAUSTED":
        return f"#{event.seq} {p['faction']} primary:{p['card_id']}"
    if t == "ACTION_CARD_DRAWN":
        return f"#{event.seq} {p['faction']} drew {len(p.get('card_ids', []))} action card(s)"
    if t == "SECRET_OBJECTIVE_DRAWN":
        return f"#{event.seq} {p['faction']} drew 1 secret objective"
    if t == "DIPLOMACY_MESSAGE_SENT":
        msg = p["message"]
        if msg["channel"] == "private":
            return None  # Private messages NEVER enter shared public Block 2!
        return f"#{event.seq} [PUBLIC {msg['sender']}]: {msg['content'][:120]}"
    if t == "TRANSACTION_RESOLVED":
        if not p.get("accepted"):
            return f"#{event.seq} deal {p['proposer']}<->{p['target']} declined"
        return f"#{event.seq} DEAL {p['proposer']}<->{p['target']} ACCEPTED"
    if t == "STRATEGY_CARD_PICKED":
        return f"#{event.seq} {p['faction']} picked {p['card_id']}"
    if t == "SYSTEM_ACTIVATED":
        return f"#{event.seq} {p['faction']} act [{p['system_id']}]"
    if t == "SHIPS_MOVED":
        moved: dict[str, int] = {}
        for m in p.get("moves", []):
            for u, c in (m.get("units") or {}).items():
                moved[u] = moved.get(u, 0) + int(c)
            for c in (m.get("pickup_infantry") or {}).values():
                moved["infantry"] = moved.get("infantry", 0) + int(c)
        srcs = sorted({m.get("from_system", "?") for m in p.get("moves", [])})
        src_note = f" from {','.join(srcs)}" if srcs else ""
        u_note = f" {_fmt_units(moved)}" if moved else ""
        return f"#{event.seq} {p['faction']} moved{u_note}->[{p['to_system']}]{src_note}"
    if t == "UNITS_DESTROYED":
        where = p.get("planet_id") or p.get("system_id", "?")
        return f"#{event.seq} {p.get('faction', event.actor)} lost {_fmt_units(p.get('units') or {})}@{where}"
    if t == "ACTION_CARD_PLAYED":
        prm = p.get("params") or {}
        tgt = [
            f"{k}={prm[k]}"
            for k in ("system_id", "planet_id", "target_faction", "tech_id", "outcome", "trade_goods", "retreat_to")
            if isinstance(prm.get(k), (str, int)) and str(prm.get(k))
        ]
        return f"#{event.seq} {p['faction']} played {p['card_id']}" + (f"({','.join(tgt)})" if tgt else "")
    if t == "AGENDA_VOTED":
        if p.get("rider"):
            return f"#{event.seq} {p['faction']} imperial_rider on {p['rider']}"
        if p.get("outcome") is None:
            return f"#{event.seq} {p['faction']} abstained"
        return f"#{event.seq} {p['faction']} voted {p.get('votes', 0)} for {p['outcome']}"
    if t == "PLANET_CLAIMED":
        return f"#{event.seq} {p['faction']} took {p['planet_id']}"
    if t == "CUSTODIANS_CLAIMED":
        return f"#{event.seq} {p['faction']} CUSTODIANS(+1VP)"
    if t == "UNITS_PRODUCED":
        return f"#{event.seq} {p['faction']} built {p['units']}@{p['planet_id']}"
    if t == "COMBAT_ENDED":
        return f"#{event.seq} combat[{p['system_id']}]->{p.get('winner')}"
    if t == "TECH_RESEARCHED":
        return f"#{event.seq} {p['faction']}+tech:{p['tech_id']}"
    if t == "OBJECTIVE_SCORED":
        return f"#{event.seq} {p['faction']} SCORED {p['objective_id']}(+{p['vp_gained']}VP)"
    if t == "OBJECTIVE_REVEALED":
        return f"#{event.seq} pub_obj:{p['objective_id']}({p['stage']})"
    if t == "VP_CHANGED":
        return f"#{event.seq} {p['faction']} VP{p['delta']:+d}({p['reason']})"
    if t == "AGENDA_RESOLVED":
        return f"#{event.seq} agenda:{p['agenda_id']}={p['winning_outcome']}"
    if t == "PLAYER_PASSED":
        return f"#{event.seq} {p['faction']} pass"
    if t == "PHASE_CHANGED":
        return f"#{event.seq} phase->{p['phase']}(R{p.get('round', event.round)})"
    return f"#{event.seq} {event.actor or 'sys'}:{t}"


HYBRID_OPTION_DECISIONS: frozenset[str] = frozenset(
    {
        "move_ships",
        "commit_ground_forces",
        "produce_units",
        "combat_assign_hits",
        "respond_transaction",
        "negotiation_window",
    }
)


def _hit_source_label(legal_domain: dict[str, Any]) -> str:
    """Space Cannon hits can target a non-active player (LRR 77.2): say so instead of implying a combat turn."""
    src = legal_domain.get("source")
    if src == "space_cannon":
        return "incoming Space Cannon (enemy PDS fire; you may not be the active player) "
    return ""


def _decision_call_guide(
    decision: PendingDecision,
    legal_domain: dict[str, Any],
    closed_options: list[ClosedOption] | None,
    aux_budget_remaining: int,
    already_messaged: bool = False,
) -> str:
    """Return a concise, exact Variant B tool guide for the current decision."""
    k = decision.kind
    if closed_options is not None:
        opt_lines = [f"  {o.option_id}: {o.label}" for o in closed_options]
        first_opt = closed_options[0].option_id
        if k == "negotiation_window" and not already_messaged:
            header = 'NEGOTIATION OPTIONS (call `send_message` to lobby/coordinate, OR `choose_option({"option_id": "<id>"})` for an exact ID below):'
        elif len(closed_options) == 1:
            header = f'LEGAL OPTION (only valid choice — call choose_option({{"option_id": "{first_opt}"}})):'
        else:
            header = 'LEGAL OPTIONS (100% engine-validated — evaluate ALL options and call choose_option({"option_id": "<id>"}) with an exact ID below):'
        lines = [header, *opt_lines]
        if k == "select_strategy_card":
            lines.append(
                'IMPORTANT: Call `choose_option({"option_id": "<id>"})` with the exact ID of the best card for your VP/faction plan (do NOT call `play_strategy_card`).'
            )
        elif k == "play_reactive":
            pass_id = closed_options[-1].option_id
            lines.append(
                f'IMPORTANT: To decline/pass this reactive window, call `choose_option({{"option_id": "{pass_id}"}})` — do NOT call `pass_turn`! '
                "Save Sabotage for high-value threats, not minor cards."
            )
        elif k == "respond_transaction":
            tx = decision.context["transaction"]
            lines.append(
                "TRADE GUARDRAIL: NEVER give away Trade Goods, Action Cards, or Support for the Throne (+1 VP!) for 0 in return unless stopping the VP leader."
            )
            if tx.get("counter_count", 0) < 1:
                my_tg = int(legal_domain.get("your_trade_goods", 0))
                my_cm = int(legal_domain.get("your_commodities", 0))
                p_tg = int(legal_domain.get("partner_trade_goods", 0))
                p_cm = int(legal_domain.get("partner_commodities", 0))
                if (my_cm > 0 or my_tg > 0) and (p_cm > 0 or p_tg > 0):
                    ex_off = '{"commodities": 1}' if my_cm > 0 else '{"trade_goods": 1}'
                    ex_req = '{"commodities": 1}' if p_cm > 0 else '{"trade_goods": 1}'
                    ex_call = f'respond_transaction({{"decision": "counter_offer", "offer": {ex_off}, "request": {ex_req}}})'
                else:
                    ex_call = 'respond_transaction({"decision": "counter_offer", "offer": {...}, "request": {...}})'
                lines.append(
                    f"OR send 1 non-empty counter-offer via `{ex_call}` "
                    f"(MUST include `decision`, NO `target_player`, all counts >= 0 NEVER negative! Requesting commodities gives you TG). Balances: "
                    f"you={my_tg}TG/{my_cm}Cm; {legal_domain.get('partner_faction')}={p_tg}TG/{p_cm}Cm; "
                    f"action_cards allowed={legal_domain.get('can_trade_action_cards', False)}."
                )
        elif k == "move_ships":
            lines.append(
                f"Target [{legal_domain['target_system']}], fleet supply room: {legal_domain['remaining_fleet_supply_room']}. "
                "Prefer `choose_option` above; or use custom `move_ships` strictly from `reachable_sources` respecting ship capacity."
            )
        elif k == "commit_ground_forces":
            lines.append(
                "Prefer `choose_option` above; or call custom `commit_ground_forces` using only planets inside `legal_domain.planets`."
            )
        elif k == "produce_units":
            lines.append(
                f"Budget {legal_domain['total_budget']} (+{legal_domain['sarween_tools_discount']} Sarween), fleet room {legal_domain['remaining_fleet_supply_room']}. "
                "Prefer `choose_option` above; or call custom `produce_units` respecting plastic/production limits."
            )
        elif k == "combat_assign_hits":
            lines.append(
                f"Must assign {legal_domain['hits']} {_hit_source_label(legal_domain)}hit(s) across `your_ships`. "
                "Prefer `choose_option` above (guaranteed legal)."
            )
        elif k == "negotiation_window":
            reason = legal_domain.get("reason", "diplomacy")
            leader = legal_domain.get("vp_leader", {})
            partners = legal_domain.get("eligible_transaction_partners", [])
            finish_id = closed_options[-1].option_id
            has_quick_deals = len(closed_options) > 1
            deal_hint = f"pick a quick deal (`OPT_0`..`OPT_{len(closed_options) - 2}`) or " if has_quick_deals else ""
            p_bal = ", ".join(
                f"{p['faction']}({p['trade_goods']}TG,{p['commodities']}Cm,{p['vp']}VP)"
                for p in partners
            ) or "none"
            lines.append(
                f"BALANCES: You({decision.player_id.value})={legal_domain.get('your_trade_goods', 0)}TG/{legal_domain.get('your_commodities', 0)}Cm | "
                f"Partners: {p_bal} | All trade counts >= 0 (NEVER negative); requesting commodities gives you TG."
            )
            if leader and int(leader.get("vp", 0)) >= 7 and leader.get("faction") != decision.player_id.value:
                lines.append(
                    f"COALITION ALERT: {leader['faction']} is at {leader['vp']} VP (close to winning!) — coordinate rivals to block them!"
                )
            if already_messaged:
                lines.append(
                    f"Message sent! Now either {deal_hint}propose a non-empty `propose_transaction`, "
                    f'or call `choose_option({{"option_id": "{finish_id}"}})` to finish your negotiation turn.'
                )
            elif reason == "trade_refresh":
                lines.append(
                    "TRADE NEGOTIATION: Fresh commodities are worthless until traded to become Trade Goods! "
                    f'You may speak first (`send_message`), {deal_hint}propose a non-empty deal, or `choose_option({{"option_id": "{finish_id}"}})` to stay silent.'
                )
            elif reason == "agenda_debate":
                adesc = legal_domain.get("agenda_description") or ""
                lines.append(
                    f"AGENDA DEBATE on [{legal_domain.get('agenda_id')}] ({adesc}): Prefer lobbying allies via "
                    f'`send_message({{"channel": "public", "content": "..."}})` to coordinate votes/stop the leader, {deal_hint}or `choose_option({{"option_id": "{finish_id}"}})` to proceed.'
                )
            else:
                lines.append(
                    f"DIPLOMACY WINDOW (VP leader: {leader.get('faction')} at {leader.get('vp')} VP): "
                    f'Prefer 1 concise `send_message` (coalition, truce, or threat) before trading, {deal_hint}or `choose_option({{"option_id": "{finish_id}"}})` to stay silent.'
                )
        return "\n".join(lines)

    if k == "action_turn":
        unex = legal_domain.get("unexhausted_strategy_cards", [])
        raw_act = legal_domain.get("activatable_systems", [])
        neutral_inv = [
            s["system_id"] for s in raw_act if s.get("can_carry_infantry") and s.get("unowned_planets", 0) > 0
        ]
        dock_sys = [s["system_id"] for s in raw_act if s.get("has_friendly_dock")]
        act_sys = [s["system_id"] for s in raw_act]
        comps = legal_domain.get("component_actions", [])
        tx_partners = legal_domain.get("eligible_transaction_partners", [])
        can_pass = legal_domain.get("can_pass", False)
        lines = [
            f"Unexhausted SCs: {unex} | Can pass: {can_pass} | Aux budget: {aux_budget_remaining}",
            f"Quick targets — Neutral invadable: {neutral_inv} | Friendly Docks: {dock_sys}",
        ]
        if act_sys:
            lines.append('  -> Expand/attack/produce: activate_system({"system_id": "<choose_from_above>"})')
        if unex:
            lines.append(
                '  -> Play strategy card: play_strategy_card({"card_id": "<choose_from_unexhausted>", ...}) '
                "(per-card args in the tool schema; technology REQUIRES target=tech_id)"
            )
        if comps:
            lines.append(f'  -> Playable components: {comps} via play_component({{"component_id": "<choose_component>"}})')
        if tx_partners and aux_budget_remaining > 0:
            lines.append(
                f'  -> Optional Diplomacy (partners: {tx_partners}, 1 budget): send_message({{"channel": "public", "content": "..."}}) '
                'or propose_transaction({"target_player": "<partner>", "offer": {...}, "request": {...}}) (check table_live TG/Cm!)'
            )
        if can_pass:
            lines.append("  -> Or pass_turn({}) to end your Action Phase.")
        return "\n".join(lines)

    if k == "move_ships":
        srcs = legal_domain.get("reachable_sources", [])
        room = legal_domain.get("remaining_fleet_supply_room", 0)
        lines = [
            f"Moving into [{legal_domain['target_system']}]. Fleet supply room: {room} non-fighter ship(s).",
            "RULE: Only ships with capacity>0 (e.g. carrier/dreadnought/flagship) can carry fighters or pickup_infantry; never exceed reachable_ships counts.",
            'Format: move_ships({"moves": [{"from_system": "<src>", "units": {"carrier": 1, "fighter": 2}, "pickup_infantry": {"<own_planet>": 2}}]})',
            'To skip movement (e.g. only producing here): move_ships({"moves": []})',
        ]
        if srcs:
            s0 = srcs[0]
            rships = s0.get("reachable_ships", {})
            # Prefer a capacity-bearing ship so the concrete example is ALWAYS 100% legal!
            cap_ships = [u for u, info in rships.items() if info.get("capacity", 0) > 0]
            first_ship = cap_ships[0] if cap_ships else next(iter(rships.keys()), None)
            if first_ship:
                ship_cap = rships[first_ship].get("capacity", 0)
                first_inf_p = next(iter(s0.get("pickable_infantry", {}).keys()), None)
                pick_str = f', "pickup_infantry": {{"{first_inf_p}": 1}}' if (first_inf_p and ship_cap > 0) else ""
                lines.append(
                    f'Concrete legal example: move_ships({{"moves": [{{"from_system": "{s0["from_system"]}", "units": {{"{first_ship}": 1}}{pick_str}}}]}})'
                )
        return "\n".join(lines)

    if k == "commit_ground_forces":
        planets = legal_domain.get("planets", [])
        inf = legal_domain.get("infantry_in_space", 0)
        p_ids = [p["planet_id"] for p in planets]
        sample_p = p_ids[0] if p_ids else "<planet_id>"
        return (
            f"Planets ONLY inside active system [{legal_domain['system_id']}]: {p_ids} | Infantry in space: {inf}.\n"
            f'Example: commit_ground_forces({{"landings": [{{"planet_id": "{sample_p}", "infantry": {max(1, inf)}}}]}})'
        )

    if k == "produce_units":
        docks = legal_domain.get("space_docks", [])
        sample_p = docks[0]["planet_id"] if docks else "<planet_id>"
        return (
            f"Budget: {legal_domain['total_budget']} (+{legal_domain['sarween_tools_discount']} Sarween) | Fleet room: {legal_domain['remaining_fleet_supply_room']}.\n"
            f'Example: produce_units({{"builds": [{{"planet_id": "{sample_p}", "units": {{"cruiser": 1, "infantry": 2}}}}]}})\n'
            'Or skip building: produce_units({"builds": []})'
        )

    if k == "vote_agenda":
        outs = legal_domain.get("valid_outcomes", ["for", "against"])
        avail_inf = int(legal_domain.get("available_influence", 0))
        has_rider = bool(legal_domain.get("has_imperial_rider", False))
        adesc = legal_domain.get("agenda_description") or ""
        header = f"Agenda [{legal_domain.get('agenda_id')}]: {adesc}\n" if adesc else ""
        if avail_inf <= 0:
            rider_hint = f' or play Imperial Rider: vote_agenda({{"play_imperial_rider": "{outs[0]}"}})' if has_rider else ""
            return (
                header
                + f"Valid outcomes: {outs} | Ready influence available: 0 (you CANNOT cast votes!).\n"
                + f'Call abstain: vote_agenda({{"outcome": null}}){rider_hint}'
            )
        return (
            header
            + f"Valid outcomes: {outs} | Ready influence available: {avail_inf} (max votes={avail_inf}) | Has Imperial Rider: {has_rider}.\n"
            + f'Example vote: vote_agenda({{"outcome": "{outs[0]}", "votes": {min(avail_inf, max(1, avail_inf // 2))}}}) (votes REQUIRED, planets auto-exhausted)\n'
            + 'Example abstain: vote_agenda({"outcome": null})'
        )

    if k == "combat_assign_hits":
        hits = legal_domain.get("hits", 1)
        return (
            f"Assign EXACTLY {hits} {_hit_source_label(legal_domain)}hit(s) across YOUR ships in [{legal_domain['system_id']}].\n"
            'Example: assign_combat_hits({"assign_hits": [{"unit_type": "fighter", "action": "destroy", "count": 1}]})'
        )

    if k == "redistribute_tokens":
        tot = int(legal_domain.get("total_tokens", 8))
        mf = int(legal_domain.get("max_fleet", 16))
        ex_f = min(3, mf, tot)
        ex_s = min(2, max(0, tot - ex_f))
        ex_t = max(0, tot - ex_f - ex_s)
        return (
            f"CONSTRAINT: tactic + fleet + strategy MUST equal EXACTLY {tot}, and fleet <= {mf}.\n"
            f'Example: redistribute_tokens({{"tactic": {ex_t}, "fleet": {ex_f}, "strategy": {ex_s}}})'
        )

    return ""


class ThreeBlockPromptBuilder:
    """Per-agent Variant B prompt builder with shared cross-player Blocks 1+2 and bounded context."""

    def __init__(
        self, faction: FactionId, initial_state: AuthoritativeState, *, max_aux_calls_per_turn: int = 4
    ) -> None:
        self.faction = faction
        # Block 1 must be byte-identical across seats: max_aux_calls_per_turn is a global match setting.
        self._static_system = build_static_system_prompt(
            faction=None,
            num_players=initial_state.num_players,
            max_rounds=initial_state.max_rounds,
            vp_to_win=initial_state.vp_to_win,
            max_aux_calls_per_turn=max_aux_calls_per_turn,
        )
        self._tools = get_game_tool_specs()
        fdef = FACTIONS[faction]
        fs = FACTION_FLAGSHIP_SPECS[faction]
        self._faction_dossier = (
            f"YOU ARE {fdef.name} (`{faction.value}`, home=`{fdef.home_system_id}`, comm_max={fdef.commodities}, "
            f"flagship={fdef.flagship_name} cb={fs.combat}x{fs.combat_dice} cap={fs.capacity}). "
            f"Abilities: {' '.join(fdef.abilities)}"
        )
        self._current_round = initial_state.round
        self._completed_round_summaries: list[str] = []
        self._round_start_snapshot = _format_compact_board(initial_state)
        self._round_start_board = _board_state_by_system(initial_state)
        self._current_round_events: list[str] = []
        self._dropped_round_events: int = 0
        self._round_highlights: list[str] = []

    def observe_events(self, events: list[EventEnvelope], state_after: AuthoritativeState) -> None:
        """Append public events to current round log; compact deterministically on round change."""
        for ev in events:
            if ev.event_type == "PHASE_CHANGED" and ev.payload.get("round", self._current_round) > self._current_round:
                vp_line = ", ".join(
                    f"{f.value}={pl.vp}VP"
                    for f, pl in sorted(state_after.players.items(), key=lambda kv: kv[0].value)
                )
                highlights = "; ".join(self._round_highlights[:12]) if self._round_highlights else "no major events"
                self._completed_round_summaries.append(f"R{self._current_round}: [{vp_line}] | {highlights}")
                self._current_round = ev.payload["round"]
                self._round_start_snapshot = _format_compact_board(state_after)
                self._round_start_board = _board_state_by_system(state_after)
                self._current_round_events = []
                self._dropped_round_events = 0
                self._round_highlights = []
                continue

            line = _format_public_event_line(ev)
            if line is not None:
                self._current_round_events.append(line)
                if len(self._current_round_events) > 36:
                    # Chunked rolling compaction (every 14 events) guarantees 6P stays far below 8192-ctx cliff
                    if self._current_round_events and self._current_round_events[0].startswith("[... "):
                        real_events = self._current_round_events[1:]
                    else:
                        real_events = self._current_round_events
                    self._dropped_round_events += max(0, len(real_events) - 22)
                    self._current_round_events = [
                        f"[... {self._dropped_round_events} earlier R{self._current_round} events compacted ...]"
                    ] + real_events[-22:]

            t = ev.event_type
            p = ev.payload
            if t == "OBJECTIVE_SCORED":
                self._round_highlights.append(f"{p['faction']} scored {p['objective_id']}(+{p['vp_gained']}VP)")
            elif t == "CUSTODIANS_CLAIMED":
                self._round_highlights.append(f"{p['faction']} Custodians")
            elif t == "COMBAT_ENDED":
                self._round_highlights.append(f"combat[{p['system_id']}]->{p.get('winner')}")
            elif t == "AGENDA_RESOLVED":
                self._round_highlights.append(f"agenda:{p['agenda_id']}={p['winning_outcome']}")
            elif t == "TECH_RESEARCHED":
                self._round_highlights.append(f"{p['faction']}+tech:{p['tech_id']}")
            elif t == "TRANSACTION_RESOLVED" and p.get("accepted"):
                self._round_highlights.append(f"deal:{p['proposer']}<->{p['target']}")

    def build_blocks(
        self,
        state: AuthoritativeState,
        decision: PendingDecision,
        retry_errors: list[ValidationErrorDetail] | None = None,
        *,
        aux_results: list[dict[str, Any]] | None = None,
        aux_budget_remaining: int = 4,
    ) -> PromptBlocks:
        """Assemble the 3 volatility-ordered prompt blocks (Blocks 1 & 2 identical across all seats)."""
        static_parts: list[str] = []
        if self._completed_round_summaries:
            static_parts.append("=== PREVIOUS ROUNDS ===")
            static_parts.extend(self._completed_round_summaries[-3:])
        static_parts.append(f"=== ROUND {self._current_round} START (PUBLIC) ===")
        static_parts.append(self._round_start_snapshot)
        round_static = "\n".join(static_parts)

        events_parts: list[str] = [f"=== ROUND {self._current_round} EVENTS ==="]
        if self._current_round_events:
            events_parts.extend(self._current_round_events)
        round_events = "\n".join(events_parts)
        semi_static = round_static + "\n" + round_events

        # Block 3: Dynamic (bounded context <= ~1,100 tokens!)
        view = build_player_view(state, self.faction, decision)
        closed_opts = build_closed_options(state, decision)
        legal_dom = compute_legal_domain(state, decision)

        # Rolling window of last 12 diplomacy messages visible to this faction (privacy-filtered!)
        visible_msgs = [
            {
                "r": m.round,
                "ch": m.channel,
                "from": m.sender.value,
                "to": [r.value for r in m.recipients] if m.channel == "private" else "all",
                "text": m.content,
            }
            for m in state.diplomacy_messages
            if m.channel == "public" or m.sender == self.faction or self.faction in m.recipients
        ][-12:]

        allowed_all = list(ALLOWED_TOOLS_BY_DECISION.get(decision.kind, ()))
        is_warfare_secondary = (
            decision.kind == "resolve_secondary" and decision.context.get("card_id") == "warfare"
        )
        if decision.kind == "resolve_secondary" and not is_warfare_secondary:
            allowed_all = [t for t in allowed_all if t != "produce_units"]
        if aux_budget_remaining <= 0:
            allowed_tools = [t for t in allowed_all if t not in AUXILIARY_TOOLS]
        else:
            allowed_tools = allowed_all

        compact_domain: dict[str, Any]
        if decision.kind == "play_reactive":
            # Preserve full reactive window context so LLM knows WHAT it is Sabotaging / Direct Hitting / Vetoing!
            compact_domain = {
                "kind": decision.kind,
                "window_type": decision.context.get("window_type"),
                "window_context": decision.context.get("window_context", {}),
            }
        elif decision.kind == "combat_retreat":
            cb_sid = decision.context.get("system_id")
            fleets_here = {}
            if cb_sid and cb_sid in state.systems:
                for f_id, fl in state.systems[cb_sid].space_units.items():
                    if not fl.is_empty():
                        fleets_here[f_id.value] = {u.value: c for u, c in fl.units.items() if c > 0}
            compact_domain = {
                "kind": decision.kind,
                "system_id": cb_sid,
                "round_num": decision.context.get("round_num"),
                "fleets_in_combat": fleets_here,
                "valid_retreat_systems": decision.context.get("valid_retreat_systems", []),
            }
        elif closed_opts is not None and decision.kind not in HYBRID_OPTION_DECISIONS:
            compact_domain = {"kind": decision.kind}
        elif decision.kind == "action_turn":
            # Strip duplicate planet details (already in Block 2 MAP). EVERY legal activatable system is listed
            # (6P can have 30+): hiding legal options would bias the benchmark. Compact `id[tags]` encoding with
            # default-valued tags omitted keeps the token cost low; dock systems and Mecatol go last (recency).
            compact_domain = dict(legal_dom)
            if (
                "technology" not in compact_domain.get("unexhausted_strategy_cards", [])
                and "focused_research" not in compact_domain.get("component_actions", [])
            ):
                compact_domain.pop("eligible_techs", None)
            all_act = list(legal_dom.get("activatable_systems", []))
            pinned_entries = [
                s for s in all_act if s.get("has_friendly_dock") or s.get("system_id") == "18_mecatol"
            ]
            pinned_ids = {s["system_id"] for s in pinned_entries}
            other_entries = [s for s in all_act if s["system_id"] not in pinned_ids]
            selected_act = other_entries + pinned_entries
            compact_act: list[str] = []
            for s in selected_act:
                tags = [f"d{s['distance_from_home']}", f"m{s['distance_to_mecatol']}"]
                if s["unowned_planets"] > 0:
                    tags.append(f"unown:{s['unowned_planets']}")
                if s["enemy_ships"] > 0:
                    pwr = f"(atk{s['atk_pwr']}vdef{s['def_pwr']})" if "atk_pwr" in s else ""
                    tags.append(f"enemy:{s['enemy_ships']}{pwr}")
                if s.get("has_friendly_dock"):
                    tags.append("dock")
                if s.get("can_carry_infantry"):
                    tags.append("inv")
                if s.get("needs_flank"):
                    tags.append("flank")
                compact_act.append(f"{s['system_id']}[{','.join(tags)}]")
            compact_domain["activatable_systems"] = compact_act
        else:
            compact_domain = legal_dom

        compact_you = dict(view["you"])
        compact_you.pop("scored_objectives", None)
        if compact_you.get("action_cards"):
            if decision.kind in ("action_turn", "play_reactive", "vote_agenda", "combat_assign_hits"):
                compact_you["action_cards"] = [
                    {"id": ac["id"], "t": ac["timing"], "d": (ac.get("desc") or "")[:36]}
                    for ac in compact_you["action_cards"]
                ]
            else:
                compact_you["action_cards"] = [ac["id"] for ac in compact_you["action_cards"]]
        if compact_you.get("secret_objectives"):
            compact_you["secret_objectives"] = [
                {"id": so["id"], "vp": so["vp"], "prog": so.get("progress", ""), "desc": so["description"]}
                for so in compact_you["secret_objectives"]
            ]

        omit_pub_desc = decision.kind in (
            "move_ships",
            "commit_ground_forces",
            "combat_assign_hits",
            "combat_retreat",
            "play_reactive",
        )
        compact_pub_objs: list[dict[str, Any]] = []
        for o in view["public_objectives"]:
            scored_by = o.get("scored_by", [])
            you_scored = self.faction.value in scored_by
            if you_scored:
                compact_pub_objs.append({"id": o["id"], "vp": o["vp"], "you_scored": True})
                continue
            entry: dict[str, Any] = {
                "id": o["id"],
                "vp": o["vp"],
                "scorable": o["scorable_now_by_you"],
                "prog": o.get("progress", ""),
            }
            if not omit_pub_desc:
                entry["desc"] = (o.get("description") or "")[:68]
            if scored_by:
                entry["scored_by"] = scored_by
            compact_pub_objs.append(entry)

        mec_p = state.systems["18_mecatol"].planets[0]
        mec_status = (
            "OPEN (Custodians: 6 inf+TG)"
            if not state.custodians_claimed
            else f"held by {mec_p.owner.value if mec_p.owner else 'unowned'}"
        )
        dyn_payload: dict[str, Any] = {
            "round": state.round,
            "phase": state.phase.value,
            "speaker": state.speaker.value,
            "mecatol": mec_status,
            "table_live": _format_live_table_standings(state),
            "you": compact_you,
            "public_objectives": compact_pub_objs,
            "legal_domain": compact_domain,
        }
        board_delta = _format_board_delta(self._round_start_board, _board_state_by_system(state))
        if board_delta:
            # Block 2 MAP is the round-START snapshot; this is the CURRENT public state of every system changed since
            dyn_payload["board_changed_since_round_start"] = board_delta
        if visible_msgs:
            dyn_payload["recent_diplomacy"] = visible_msgs
        if aux_results:
            dyn_payload["aux_tool_results_this_turn"] = aux_results

        already_messaged = any(r.get("tool") == "send_message" for r in (aux_results or []))
        guide = _decision_call_guide(
            decision, legal_dom, closed_opts, aux_budget_remaining, already_messaged=already_messaged
        )
        dyn_lines = [
            f"=== YOUR FACTION & PRIVATE STATE ({self.faction.value}) ===",
            self._faction_dossier,
            _canonical_json(dyn_payload),
            f"ACTION REQUIRED: `{decision.kind}`. Call EXACTLY ONE of: {allowed_tools}.",
        ]
        if guide:
            dyn_lines.append(guide)
        if is_warfare_secondary:
            dyn_lines.append(
                'OR custom Warfare build at your home Space Dock: produce_units({"builds": [{"planet_id": "<home_dock_planet>", '
                '"units": {"cruiser": 1}}]}) (costs 1 strat token + resources).'
            )
        if retry_errors:
            dyn_lines.append("=== VALIDATION ERROR FROM PREVIOUS ATTEMPT (MUST FIX) ===")
            for idx, err in enumerate(retry_errors, start=1):
                dyn_lines.append(
                    f"Attempt {idx} rejected -> {err.error}: {err.detail}"
                    + (f" | Hint: {err.hint}" if err.hint else "")
                )

        return PromptBlocks(
            static_system=self._static_system,
            semi_static_context=semi_static,
            dynamic_prompt="\n".join(dyn_lines),
            tools=self._tools,
            round_static_context=round_static,
            round_events_log=round_events,
        )
