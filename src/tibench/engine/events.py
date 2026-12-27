"""Pure deterministic Event Sourcing applier for AuthoritativeState (100% TI4-Lite v1)."""

from __future__ import annotations

from typing import Any

from tibench.engine.models import (
    ActiveLaw,
    AuthoritativeState,
    DiplomacyMessage,
    EventEnvelope,
    PendingTransaction,
    ReactiveWindow,
    TacticalContext,
)
from tibench.rules.types import (
    SHIP_TYPES,
    FactionId,
    Phase,
    PromissoryNoteType,
    StrategyCardId,
    UnitType,
)


def _transfer_bundle(
    state: AuthoritativeState,
    sender: FactionId,
    receiver: FactionId,
    bundle: dict,
) -> None:
    """Apply one side of an atomic TradeBundle transfer deterministically."""
    pl_s = state.players[sender]
    pl_r = state.players[receiver]

    tg = int(bundle.get("trade_goods", 0))
    if tg > 0:
        pl_s.trade_goods = max(0, pl_s.trade_goods - tg)
        pl_r.trade_goods += tg

    comm = int(bundle.get("commodities", 0))
    if comm > 0:
        pl_s.commodities = max(0, pl_s.commodities - comm)
        # Commodities given in a transaction convert into Trade Goods for the receiver!
        pl_r.trade_goods += comm

    for note in bundle.get("promissory_notes", []):
        if note in pl_s.promissory_notes_held:
            pl_s.promissory_notes_held.remove(note)
        if note not in pl_r.promissory_notes_held:
            pl_r.promissory_notes_held.append(note)
        # Support for the Throne immediately places face-up (+1 VP) if receiver != issuer
        issuer_str, note_type = note.split(":", 1)
        issuer = FactionId(issuer_str)
        if note_type == PromissoryNoteType.SUPPORT_FOR_THE_THRONE.value:
            if receiver != issuer and issuer not in pl_r.support_from:
                pl_r.support_from.append(issuer)
                pl_r.vp += 1
            elif receiver == issuer and issuer in pl_s.support_from:
                pl_s.support_from.remove(issuer)
                pl_s.vp = max(0, pl_s.vp - 1)

    for cid in bundle.get("action_cards", []):
        if cid in pl_s.action_cards:
            pl_s.action_cards.remove(cid)
            pl_r.action_cards.append(cid)


def apply_event(state: AuthoritativeState, event: EventEnvelope) -> None:
    """Apply a single EventEnvelope deterministically to `state` in place.

    Every state mutation in the engine MUST flow through this function so that
    `replay_match()` reproduces bit-for-bit identical `state_hash` values.
    """
    etype = event.event_type
    p = event.payload
    state.event_seq = event.seq

    if etype == "PHASE_CHANGED":
        state.phase = Phase(p["phase"])
        if state.phase != Phase.AGENDA:
            state.agenda_public_execution_blocked.clear()
        if "round" in p:
            state.round = p["round"]
        if "turn_order" in p:
            state.turn_order = [FactionId(f) for f in p["turn_order"]]
        if "active_player_idx" in p:
            state.active_player_idx = p["active_player_idx"]
        if "strategy_pick_queue" in p:
            state.strategy_pick_queue = [FactionId(f) for f in p["strategy_pick_queue"]]
        if "status_score_queue" in p:
            state.status_score_queue = [FactionId(f) for f in p["status_score_queue"]]
        if "status_redistribute_queue" in p:
            state.status_redistribute_queue = [FactionId(f) for f in p["status_redistribute_queue"]]
        if "agenda_remaining_in_phase" in p:
            state.agenda_remaining_in_phase = p["agenda_remaining_in_phase"]
        if p.get("reset_passed"):
            for pl in state.players.values():
                pl.passed = False
        state.transactions_this_turn.clear()
        state.turn_start_checked = False
        state.diplomacy_window_id = f"r{state.round}_{state.phase.value}_{event.seq}"
        state.message_counts_window.clear()
        state.proposal_counts_window.clear()

    elif etype == "STRATEGY_CARD_PICKED":
        faction = FactionId(p["faction"])
        card_id = StrategyCardId(p["card_id"])
        tg = p.get("trade_goods_gained", 0)
        pl = state.players[faction]
        pl.strategy_cards.append(card_id)
        if tg > 0:
            pl.trade_goods += tg
        state.strategy_card_trade_goods[card_id] = 0
        state.strategy_disgraced_card.pop(faction, None)
        if state.strategy_pick_queue and state.strategy_pick_queue[0] == faction:
            state.strategy_pick_queue.pop(0)

    elif etype == "STRATEGY_CARD_DISGRACED":
        faction = FactionId(p["faction"])
        card_id = StrategyCardId(p["card_id"])
        tg_refund = p.get("trade_goods_refunded", 0)
        pl = state.players[faction]
        if card_id in pl.strategy_cards:
            pl.strategy_cards.remove(card_id)
        if tg_refund > 0:
            pl.trade_goods = max(0, pl.trade_goods - tg_refund)
            state.strategy_card_trade_goods[card_id] = tg_refund
        state.strategy_disgraced_card[faction] = card_id
        # Put player back at front of strategy_pick_queue to pick a different card
        state.strategy_pick_queue.insert(0, faction)

    elif etype == "STRATEGY_CARD_TRADE_GOODS_ADDED":
        for cid in p["card_ids"]:
            sc = StrategyCardId(cid)
            state.strategy_card_trade_goods[sc] = state.strategy_card_trade_goods.get(sc, 0) + 1

    elif etype == "STRATEGY_CARD_EXHAUSTED":
        faction = FactionId(p["faction"])
        card_id = StrategyCardId(p["card_id"])
        pl = state.players[faction]
        if card_id not in pl.exhausted_strategy_cards:
            pl.exhausted_strategy_cards.append(card_id)

    elif etype == "STRATEGY_CARDS_RETURNED":
        for pl in state.players.values():
            pl.strategy_cards.clear()
            pl.exhausted_strategy_cards.clear()
            pl.free_trade_secondary = False
        state.strategy_disgraced_card.clear()
        state.qdn_checked = False

    elif etype == "STRATEGY_CARDS_SWAPPED":
        f1 = FactionId(p["faction_a"])
        f2 = FactionId(p["faction_b"])
        c1 = StrategyCardId(p["card_a"])
        c2 = StrategyCardId(p["card_b"])
        pl1 = state.players[f1]
        pl2 = state.players[f2]
        if c1 in pl1.strategy_cards:
            pl1.strategy_cards.remove(c1)
        if c2 in pl2.strategy_cards:
            pl2.strategy_cards.remove(c2)
        if c2 not in pl1.strategy_cards:
            pl1.strategy_cards.append(c2)
        if c1 not in pl2.strategy_cards:
            pl2.strategy_cards.append(c1)
        state.qdn_checked = True

    elif etype == "QDN_CHECKED":
        state.qdn_checked = True

    elif etype == "SYSTEM_ACTIVATED":
        faction = FactionId(p["faction"])
        sys = state.systems[p["system_id"]]
        if p.get("spend_tactic_token", True):
            state.players[faction].tactic_tokens -= 1
        if faction not in sys.command_tokens:
            sys.command_tokens.append(faction)

    elif etype == "COMMAND_TOKEN_PLACED":
        faction = FactionId(p["faction"])
        sys = state.systems[p["system_id"]]
        if faction not in sys.command_tokens:
            sys.command_tokens.append(faction)

    elif etype == "COMMAND_TOKEN_REMOVED":
        faction = FactionId(p["faction"])
        sys = state.systems[p["system_id"]]
        if faction in sys.command_tokens:
            sys.command_tokens.remove(faction)

    elif etype == "COMMAND_TOKENS_CLEARED":
        for sys in state.systems.values():
            sys.command_tokens.clear()

    elif etype == "SHIPS_MOVED":
        faction = FactionId(p["faction"])
        to_sys = state.systems[p["to_system"]]
        dst_fleet = to_sys.get_fleet(faction)
        for m in p["moves"]:
            from_sys = state.systems[m["from_system"]]
            src_fleet = from_sys.get_fleet(faction)
            for u_str, cnt in m["units"].items():
                if cnt <= 0:
                    continue
                utype = UnitType(u_str)
                src_fleet.units[utype] = src_fleet.units.get(utype, 0) - cnt
                dmg_avail = src_fleet.damaged.get(utype, 0)
                rem_after = max(0, src_fleet.units[utype])
                dmg_moved = max(0, dmg_avail - rem_after)
                if dmg_moved > 0:
                    src_fleet.damaged[utype] = dmg_avail - dmg_moved
                    dst_fleet.damaged[utype] = dst_fleet.damaged.get(utype, 0) + dmg_moved
                dst_fleet.units[utype] = dst_fleet.units.get(utype, 0) + cnt
            for pid, inf_cnt in m.get("pickup_infantry", {}).items():
                if inf_cnt <= 0:
                    continue
                planet = from_sys.get_planet(pid)
                if planet is not None:
                    planet.units[UnitType.INFANTRY] = max(
                        0, planet.units.get(UnitType.INFANTRY, 0) - inf_cnt
                    )
                    planet.clean()
                dst_fleet.units[UnitType.INFANTRY] = dst_fleet.units.get(UnitType.INFANTRY, 0) + inf_cnt
            from_sys.clean_fleets()
        for loss in p.get("rift_losses", []):
            utype = UnitType(loss["unit_type"])
            cnt = loss["count"]
            dst_fleet.units[utype] = max(0, dst_fleet.units.get(utype, 0) - cnt)
        to_sys.clean_fleets()

    elif etype == "UNITS_LANDED":
        faction = FactionId(p["faction"])
        sys = state.systems[p["system_id"]]
        fleet = sys.get_fleet(faction)
        for land in p["landings"]:
            pid = land["planet_id"]
            cnt = land["infantry"]
            fleet.units[UnitType.INFANTRY] = max(0, fleet.units.get(UnitType.INFANTRY, 0) - cnt)
            planet = sys.get_planet(pid)
            if planet is not None and not land.get("contested", False):
                planet.units[UnitType.INFANTRY] = planet.units.get(UnitType.INFANTRY, 0) + cnt
        sys.clean_fleets()

    elif etype == "PLANET_CLAIMED":
        faction = FactionId(p["faction"])
        found = state.find_planet(p["planet_id"])
        assert found is not None
        _, planet = found
        old_owner = planet.owner
        planet.owner = faction
        planet.exhausted = True
        if "set_infantry" in p:
            planet.units[UnitType.INFANTRY] = p["set_infantry"]
        if old_owner is not None and old_owner != faction:
            planet.units.pop(UnitType.PDS, None)
            planet.units.pop(UnitType.SPACE_DOCK, None)
        planet.clean()
        for law in state.active_laws:
            if law.agenda_id == "holy_planet_of_ixth" and law.elected_outcome == planet.planet_id:
                if old_owner is not None and old_owner != faction:
                    state.players[old_owner].vp = max(0, state.players[old_owner].vp - 1)
                if old_owner != faction:
                    state.players[faction].vp += 1

    elif etype == "CUSTODIANS_CLAIMED":
        faction = FactionId(p["faction"])
        state.custodians_claimed = True
        state.custodians_claimed_by = faction
        for pid in p.get("spent_planets", []):
            found = state.find_planet(pid)
            if found:
                found[1].exhausted = True
        state.players[faction].trade_goods -= p.get("spent_tg", 0)
        state.players[faction].vp += 1

    elif etype == "UNITS_PRODUCED":
        faction = FactionId(p["faction"])
        sys = state.systems[p["system_id"]]
        planet = sys.get_planet(p["planet_id"])
        fleet = sys.get_fleet(faction)
        for u_str, cnt in p["units"].items():
            if cnt <= 0:
                continue
            utype = UnitType(u_str)
            if utype == UnitType.INFANTRY and planet is not None:
                planet.units[UnitType.INFANTRY] = planet.units.get(UnitType.INFANTRY, 0) + cnt
            else:
                fleet.units[utype] = fleet.units.get(utype, 0) + cnt
        for pid in p.get("spent_planets", []):
            found = state.find_planet(pid)
            if found:
                found[1].exhausted = True
        state.players[faction].trade_goods -= p.get("spent_tg", 0)
        sys.clean_fleets()

    elif etype == "UNITS_DESTROYED":
        faction = FactionId(p["faction"])
        sys = state.systems[p["system_id"]]
        pid = p.get("planet_id")
        if pid:
            planet = sys.get_planet(pid)
            if planet is not None:
                for u_str, cnt in p["units"].items():
                    utype = UnitType(u_str)
                    planet.units[utype] = max(0, planet.units.get(utype, 0) - cnt)
                planet.clean()
        else:
            fleet = sys.get_fleet(faction)
            dmg_rm = p.get("damaged_destroyed") or {}
            for u_str, cnt in sorted(p["units"].items()):
                utype = UnitType(u_str)
                fleet.units[utype] = max(0, fleet.units.get(utype, 0) - cnt)
                if u_str in dmg_rm and utype in fleet.damaged:
                    fleet.damaged[utype] = max(0, fleet.damaged[utype] - int(dmg_rm[u_str]))
                if (
                    cnt > 0
                    and utype in SHIP_TYPES
                    and state.tactical is not None
                    and state.tactical.combat is not None
                    and state.ruleset not in ("lite-1", "lite-2")
                    and utype not in state.tactical.combat.destroyed_ship_types
                ):
                    state.tactical.combat.destroyed_ship_types.append(utype)
                    state.tactical.combat.destroyed_ship_types.sort(key=lambda u: u.value)
            sys.clean_fleets()

    elif etype == "UNIT_DAMAGED":
        faction = FactionId(p["faction"])
        sys = state.systems[p["system_id"]]
        fleet = sys.get_fleet(faction)
        utype = UnitType(p["unit_type"])
        fleet.damaged[utype] = min(
            fleet.units.get(utype, 0),
            fleet.damaged.get(utype, 0) + p["count"],
        )

    elif etype == "UNITS_REPAIRED":
        if p.get("all_players"):
            for sys in state.systems.values():
                for fleet in sys.space_units.values():
                    fleet.damaged.clear()
        else:
            faction = FactionId(p["faction"])
            sys = state.systems[p["system_id"]]
            fleet = sys.space_units.get(faction)
            if fleet is not None:
                if "unit_type" in p:
                    utype = UnitType(p["unit_type"])
                    fleet.damaged[utype] = max(0, fleet.damaged.get(utype, 0) - p.get("count", 1))
                    fleet.clean()
                else:
                    fleet.damaged.clear()

    elif etype == "SHIPS_RETREATED":
        faction = FactionId(p["faction"])
        from_sys = state.systems[p["from_system"]]
        to_sys = state.systems[p["to_system"]]
        src = from_sys.space_units.pop(faction, None)
        if src is not None:
            dst = to_sys.get_fleet(faction)
            for utype, cnt in src.units.items():
                dst.units[utype] = dst.units.get(utype, 0) + cnt
            for utype, cnt in src.damaged.items():
                dst.damaged[utype] = dst.damaged.get(utype, 0) + cnt
            to_sys.clean_fleets()
        if p.get("place_token", True) and faction not in to_sys.command_tokens:
            to_sys.command_tokens.append(faction)

    elif etype == "STRUCTURE_PLACED":
        faction = FactionId(p["faction"])
        sys = state.systems[p["system_id"]]
        planet = sys.get_planet(p["planet_id"])
        assert planet is not None
        utype = UnitType(p["unit_type"])
        planet.units[utype] = planet.units.get(utype, 0) + 1
        if p.get("place_token") and faction not in sys.command_tokens:
            sys.command_tokens.append(faction)

    elif etype == "INFANTRY_PLACED":
        found = state.find_planet(p["planet_id"])
        assert found is not None
        _, planet = found
        planet.units[UnitType.INFANTRY] = planet.units.get(UnitType.INFANTRY, 0) + p["count"]

    elif etype == "SHIPS_PLACED":
        faction = FactionId(p["faction"])
        sys = state.systems[p["system_id"]]
        fleet = sys.get_fleet(faction)
        for u_str, cnt in p["units"].items():
            if cnt > 0:
                utype = UnitType(u_str)
                fleet.units[utype] = fleet.units.get(utype, 0) + cnt
        sys.clean_fleets()

    elif etype == "INFANTRY_RESPAWN_ROLLED":
        faction = FactionId(p["faction"])
        successes = int(p.get("successes", 0))
        if successes > 0:
            state.players[faction].respawning_infantry += successes

    elif etype == "INFANTRY_RESPAWNED":
        faction = FactionId(p["faction"])
        pl = state.players[faction]
        cnt = int(p.get("count", 0))
        pid = p.get("planet_id")
        if pid and cnt > 0:
            found = state.find_planet(pid)
            if found is not None:
                found[1].units[UnitType.INFANTRY] = found[1].units.get(UnitType.INFANTRY, 0) + cnt
        pl.respawning_infantry = 0

    elif etype == "TECH_EXHAUSTED":
        faction = FactionId(p["faction"])
        tid = p["tech_id"]
        pl = state.players[faction]
        if tid not in pl.exhausted_technologies:
            pl.exhausted_technologies.append(tid)

    elif etype == "TECHS_READIED":
        if p.get("all_players"):
            for pl_obj in state.players.values():
                pl_obj.exhausted_technologies.clear()
        else:
            faction = FactionId(p["faction"])
            for tid in p.get("tech_ids", []):
                if tid in state.players[faction].exhausted_technologies:
                    state.players[faction].exhausted_technologies.remove(tid)

    elif etype == "ACTION_COUNT_UPDATED":
        faction = FactionId(p["faction"])
        state.players[faction].actions_taken_this_turn = int(p["actions_taken"])

    elif etype == "INFANTRY_MOVED":
        for mv in p.get("moves", []):
            src = state.find_planet(mv["from_planet"])
            dst = state.find_planet(mv["to_planet"])
            cnt = int(mv["count"])
            if src is not None and dst is not None and cnt > 0:
                src_p = src[1]
                dst_p = dst[1]
                actual = min(cnt, src_p.unit_count(UnitType.INFANTRY))
                if actual > 0:
                    src_p.units[UnitType.INFANTRY] = src_p.unit_count(UnitType.INFANTRY) - actual
                    src_p.clean()
                    dst_p.units[UnitType.INFANTRY] = dst_p.unit_count(UnitType.INFANTRY) + actual

    elif etype == "TECH_RESEARCHED":
        faction = FactionId(p["faction"])
        pl = state.players[faction]
        if p["tech_id"] not in pl.technologies:
            pl.technologies.append(p["tech_id"])
        # spent_planets pay the cost; specialty_planets were exhausted to skip prerequisites (LRR 90.14)
        for pid in list(p.get("spent_planets", [])) + list(p.get("specialty_planets", [])):
            found = state.find_planet(pid)
            if found:
                found[1].exhausted = True
        pl.trade_goods -= p.get("spent_tg", 0)

    elif etype == "PLANETS_EXHAUSTED":
        for pid in p["planet_ids"]:
            found = state.find_planet(pid)
            if found:
                found[1].exhausted = True

    elif etype == "PLANETS_READIED":
        if p.get("all_players"):
            for sys in state.systems.values():
                for pl_obj in sys.planets:
                    pl_obj.exhausted = False
        else:
            for pid in p.get("planet_ids", []):
                found = state.find_planet(pid)
                if found:
                    found[1].exhausted = False

    elif etype == "TRADE_GOODS_CHANGED":
        faction = FactionId(p["faction"])
        pl = state.players[faction]
        if "set_value" in p:
            pl.trade_goods = max(0, p["set_value"])
        else:
            pl.trade_goods = max(0, pl.trade_goods + p["delta"])

    elif etype == "COMMODITIES_CHANGED":
        faction = FactionId(p["faction"])
        state.players[faction].commodities = max(0, p["value"])

    elif etype == "FREE_TRADE_GRANTED":
        for f_str in p["factions"]:
            state.players[FactionId(f_str)].free_trade_secondary = True

    elif etype == "TOKENS_UPDATED":
        faction = FactionId(p["faction"])
        pl = state.players[faction]
        pl.tactic_tokens = p["tactic"]
        pl.fleet_tokens = p["fleet"]
        pl.strategy_tokens = p["strategy"]
        if p.get("pop_redistribute_queue"):
            if state.status_redistribute_queue and state.status_redistribute_queue[0] == faction:
                state.status_redistribute_queue.pop(0)

    elif etype == "ACTION_CARD_DRAWN":
        faction = FactionId(p["faction"])
        pl = state.players[faction]
        for cid in p["card_ids"]:
            if state.action_card_deck and state.action_card_deck[0] == cid:
                state.action_card_deck.pop(0)
            elif cid in state.action_card_deck:
                state.action_card_deck.remove(cid)
            pl.action_cards.append(cid)

    elif etype == "ACTION_CARD_DECK_RESHUFFLED":
        state.action_card_deck = list(p["new_deck"])
        state.action_card_discard.clear()

    elif etype == "ACTION_CARD_PLAYED":
        faction = FactionId(p["faction"])
        cid = p["card_id"]
        pl = state.players[faction]
        if cid in pl.action_cards:
            pl.action_cards.remove(cid)
        state.action_card_discard.append(cid)

    elif etype == "ACTION_CARD_DISCARDED":
        faction = FactionId(p["faction"])
        pl = state.players[faction]
        for cid in p["card_ids"]:
            if cid in pl.action_cards:
                pl.action_cards.remove(cid)
                state.action_card_discard.append(cid)

    elif etype == "SECRET_OBJECTIVE_DRAWN":
        faction = FactionId(p["faction"])
        oid = p["objective_id"]
        if oid in state.secret_objective_deck:
            state.secret_objective_deck.remove(oid)
        state.players[faction].secret_objectives.append(oid)

    elif etype == "OBJECTIVE_REVEALED":
        oid = p["objective_id"]
        stage = p["stage"]
        if stage == "stage_i" and oid in state.stage_i_deck:
            state.stage_i_deck.remove(oid)
        elif stage == "stage_ii" and oid in state.stage_ii_deck:
            state.stage_ii_deck.remove(oid)
        if oid not in state.revealed_public_objectives:
            state.revealed_public_objectives.append(oid)
        if p.get("bonus") and oid not in state.bonus_public_objectives:
            state.bonus_public_objectives.append(oid)

    elif etype == "OBJECTIVE_SCORED":
        faction = FactionId(p["faction"])
        pl = state.players[faction]
        oid = p["objective_id"]
        if oid not in pl.scored_objectives:
            pl.scored_objectives.append(oid)
        if oid in pl.secret_objectives:
            pl.secret_objectives.remove(oid)
        pl.vp += p["vp_gained"]
        for pid in p.get("spent_planets", []):
            found = state.find_planet(pid)
            if found:
                found[1].exhausted = True
        pl.trade_goods -= p.get("spent_tg", 0)
        pl.tactic_tokens -= p.get("spent_tactic", 0)
        pl.strategy_tokens -= p.get("spent_strategy", 0)

    elif etype == "STATUS_SCORE_STEP_DONE":
        faction = FactionId(p["faction"])
        if state.status_score_queue and state.status_score_queue[0] == faction:
            state.status_score_queue.pop(0)

    elif etype == "VP_CHANGED":
        faction = FactionId(p["faction"])
        state.players[faction].vp = max(0, state.players[faction].vp + p["delta"])

    elif etype == "SPEAKER_CHANGED":
        state.speaker = FactionId(p["new_speaker"])

    elif etype == "PLAYER_PASSED":
        faction = FactionId(p["faction"])
        state.players[faction].passed = True

    elif etype == "TURN_ADVANCED":
        state.active_player_idx = p["active_player_idx"]
        state.turn_start_checked = False
        for pl_obj in state.players.values():
            pl_obj.actions_taken_this_turn = 0
        state.transactions_this_turn.clear()
        state.diplomacy_window_id = f"r{state.round}_turn_{event.seq}"
        state.message_counts_window.clear()
        state.proposal_counts_window.clear()

    elif etype == "SECONDARY_QUEUE_SET":
        state.secondary_queue = list(p["queue"])

    elif etype == "NEGOTIATION_QUEUE_UPDATED":
        state.negotiation_queue = [FactionId(f) for f in p["queue"]]
        state.negotiation_context = dict(p.get("context") or {})
        if p.get("reset_window_id"):
            state.diplomacy_window_id = str(p["reset_window_id"])
            state.message_counts_window = {}
            state.proposal_counts_window = {}

    elif etype == "SECONDARY_RESOLVED":
        faction = FactionId(p["faction"])
        if state.secondary_queue and state.secondary_queue[0]["player_id"] == faction.value:
            state.secondary_queue.pop(0)
        if p.get("spend_strategy_token"):
            state.players[faction].strategy_tokens -= 1

    elif etype == "TACTICAL_STATE_UPDATED":
        if p["tactical"] is None:
            state.tactical = None
        else:
            state.tactical = TacticalContext.model_validate(p["tactical"])

    elif etype == "REACTIVE_WINDOW_PUSHED":
        state.reactive_stack.append(ReactiveWindow.model_validate(p["window"]))

    elif etype == "REACTIVE_WINDOW_UPDATED":
        if state.reactive_stack:
            state.reactive_stack[-1] = ReactiveWindow.model_validate(p["window"])

    elif etype == "REACTIVE_WINDOW_POPPED":
        if state.reactive_stack:
            state.reactive_stack.pop()

    elif etype == "MILITARY_SUPPORT_CHECKED":
        state.turn_start_checked = True

    elif etype == "PROMISSORY_NOTE_PLAYED_FACEUP":
        note = p["note"]
        holder = FactionId(p["holder"])
        pl_h = state.players[holder]
        if note in pl_h.promissory_notes_held:
            pl_h.promissory_notes_held.remove(note)
        if note not in pl_h.play_area_promissory_notes:
            pl_h.play_area_promissory_notes.append(note)

    elif etype == "PROMISSORY_NOTE_RETURNED":
        note = p["note"]
        holder = FactionId(p["holder"])
        issuer = FactionId(p["issuer"])
        pl_h = state.players[holder]
        pl_i = state.players[issuer]
        if note in pl_h.promissory_notes_held:
            pl_h.promissory_notes_held.remove(note)
        if note in pl_h.play_area_promissory_notes:
            pl_h.play_area_promissory_notes.remove(note)
        if note not in pl_i.promissory_notes_held:
            pl_i.promissory_notes_held.append(note)
        if p.get("revoke_support") and issuer in pl_h.support_from:
            pl_h.support_from.remove(issuer)
            pl_h.vp = max(0, pl_h.vp - 1)

    elif etype == "LAW_DISCARDED":
        aid = p["agenda_id"]
        state.active_laws = [law for law in state.active_laws if law.agenda_id != aid]

    elif etype == "TRANSACTION_PROPOSED":
        state.pending_transaction = PendingTransaction.model_validate(p["transaction"])
        proposer = state.pending_transaction.proposer
        state.proposal_counts_window[proposer] = state.proposal_counts_window.get(proposer, 0) + 1

    elif etype == "TRANSACTION_COUNTERED":
        state.pending_transaction = PendingTransaction.model_validate(p["transaction"])

    elif etype == "TRANSACTION_RESOLVED":
        tx = state.pending_transaction
        state.pending_transaction = None
        if p.get("accepted") and tx is not None:
            _transfer_bundle(state, tx.proposer, tx.target, tx.offer.model_dump(mode="json"))
            _transfer_bundle(state, tx.target, tx.proposer, tx.request.model_dump(mode="json"))
            pair = tuple(sorted((tx.proposer, tx.target), key=lambda f: f.value))
            state.transactions_this_turn.append((pair[0], pair[1]))

    elif etype == "DIPLOMACY_MESSAGE_SENT":
        msg = DiplomacyMessage.model_validate(p["message"])
        state.diplomacy_messages.append(msg)
        state.message_counts_window[msg.sender] = state.message_counts_window.get(msg.sender, 0) + 1

    elif etype == "AGENDA_DECK_REORDERED":
        state.agenda_deck = list(p["new_deck"])

    elif etype == "AGENDA_REVEALED":
        aid = p["agenda_id"]
        if aid in state.agenda_deck:
            state.agenda_deck.remove(aid)
        state.current_agenda_id = aid
        state.agenda_when_revealed_checked = p.get("when_revealed_checked", False)
        state.agenda_political_secrets = [FactionId(f) for f in p.get("political_secrets", [])]
        state.agenda_bribery_checked = False
        state.agenda_riders_checked = False
        state.agenda_vote_queue = [FactionId(f) for f in p["vote_queue"]]
        state.agenda_votes = {}
        state.agenda_player_votes = {}
        state.agenda_riders = {}
        state.agenda_rider_cards = []
        state.transactions_this_turn.clear()
        state.diplomacy_window_id = f"r{state.round}_agenda_{aid}_{event.seq}"
        state.message_counts_window.clear()
        state.proposal_counts_window.clear()

    elif etype == "AGENDA_STATE_UPDATED":
        if "when_revealed_checked" in p:
            state.agenda_when_revealed_checked = p["when_revealed_checked"]
        if "bribery_checked" in p:
            state.agenda_bribery_checked = p["bribery_checked"]
        if "riders_checked" in p:
            state.agenda_riders_checked = p["riders_checked"]
        if "political_secret_target" in p:
            tf = FactionId(p["political_secret_target"])
            if tf not in state.agenda_political_secrets:
                state.agenda_political_secrets.append(tf)
            state.agenda_vote_queue = [f for f in state.agenda_vote_queue if f != tf]
        if "public_execution_blocked" in p:
            pf = FactionId(p["public_execution_blocked"])
            if pf not in state.agenda_public_execution_blocked:
                state.agenda_public_execution_blocked.append(pf)
            state.agenda_vote_queue = [f for f in state.agenda_vote_queue if f != pf]
        if "discard_current" in p and p["discard_current"]:
            state.current_agenda_id = None
            state.agenda_vote_queue.clear()
            state.agenda_votes.clear()
            state.agenda_player_votes.clear()
            state.agenda_riders.clear()
            state.agenda_rider_cards.clear()
            state.agenda_political_secrets.clear()
            state.agenda_when_revealed_checked = False
            state.agenda_bribery_checked = False

    elif etype == "AGENDA_VOTED":
        faction = FactionId(p["faction"])
        if state.agenda_vote_queue and state.agenda_vote_queue[0] == faction:
            state.agenda_vote_queue.pop(0)
        for pid in p.get("exhausted_planets", []):
            found = state.find_planet(pid)
            if found:
                found[1].exhausted = True
        if p.get("rider"):
            state.agenda_riders[faction] = p["rider"]
        elif p.get("outcome") is not None and p.get("votes", 0) > 0:
            out = p["outcome"]
            v = p["votes"]
            state.agenda_votes[out] = state.agenda_votes.get(out, 0) + v
            state.agenda_player_votes[faction] = (out, v)

    elif etype == "AGENDA_RIDER_ADDED":
        rider_f = FactionId(p["faction"])
        state.agenda_riders[rider_f] = p["outcome"]
        if p.get("card_id"):
            entry: dict[str, Any] = {
                "faction": rider_f.value,
                "card_id": str(p["card_id"]),
                "outcome": str(p["outcome"]),
            }
            if p.get("params"):
                entry["params"] = dict(p["params"])
            state.agenda_rider_cards.append(entry)
        if p.get("forfeit_vote"):
            state.agenda_vote_queue = [f for f in state.agenda_vote_queue if f != rider_f]

    elif etype == "AGENDA_BRIBERY_ADDED":
        faction = FactionId(p["faction"])
        tg_spent = int(p["trade_goods"])
        out = p["outcome"]
        state.players[faction].trade_goods = max(0, state.players[faction].trade_goods - tg_spent)
        state.agenda_votes[out] = state.agenda_votes.get(out, 0) + tg_spent
        prev_out, prev_v = state.agenda_player_votes.get(faction, (out, 0))
        state.agenda_player_votes[faction] = (prev_out, prev_v + tg_spent)

    elif etype == "AGENDA_EXTRA_VOTES_ADDED":
        faction = FactionId(p["faction"])
        extra = int(p["votes"])
        out = p["outcome"]
        state.agenda_votes[out] = state.agenda_votes.get(out, 0) + extra
        prev_out, prev_v = state.agenda_player_votes.get(faction, (out, 0))
        state.agenda_player_votes[faction] = (prev_out, prev_v + extra)

    elif etype == "AGENDA_RESOLVED":
        state.current_agenda_id = None
        state.agenda_vote_queue.clear()
        state.agenda_votes.clear()
        state.agenda_player_votes.clear()
        state.agenda_riders.clear()
        state.agenda_rider_cards.clear()
        state.agenda_political_secrets.clear()
        state.agenda_when_revealed_checked = False
        state.agenda_bribery_checked = False
        state.agenda_remaining_in_phase = max(0, state.agenda_remaining_in_phase - 1)
        if p.get("enacted_law"):
            state.active_laws.append(ActiveLaw.model_validate(p["enacted_law"]))

    elif etype == "GAME_ENDED":
        state.phase = Phase.GAME_OVER
        state.winner = FactionId(p["winner"])
        state.final_rankings = [FactionId(f) for f in p["final_rankings"]]

    # Informational / combat dice events (no extra direct state mutation)
    elif etype in (
        "SPACE_CANNON_FIRED",
        "SPACE_CANNON_DEFENSE_FIRED",
        "AFB_RESOLVED",
        "AMBUSH_RESOLVED",
        "BOMBARDMENT_RESOLVED",
        "COMBAT_STARTED",
        "COMBAT_ROUND_RESOLVED",
        "COMBAT_ENDED",
        "ACTION_CARD_CANCELLED",
        "PARLEY_TRIGGERED",
        "CEASEFIRE_TRIGGERED",
        "MINISTER_OF_PEACE_TRIGGERED",
        "TRADE_AGREEMENT_TRIGGERED",
        "QUASH_TRIGGERED",
        "VETO_TRIGGERED",
    ):
        pass
    else:
        raise ValueError(f"Unhandled event_type in apply_event: {etype}")
