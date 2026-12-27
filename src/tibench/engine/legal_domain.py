"""Pure, read-only legal-domain computation for every PendingDecision (Variant B foundation)."""

from __future__ import annotations

from typing import Any

from tibench.engine.combat import get_valid_retreat_systems
from tibench.engine.map_gen import (
    can_ship_reach,
    count_player_plastic,
    get_neighbors,
    hex_distance,
)
from tibench.engine.models import AuthoritativeState, PendingDecision
from tibench.engine.objectives import (
    available_tech_specialties,
    can_score_objective,
    controlled_planets,
    ignore_war_sun_prereqs,
    ready_resources,
    select_planets_for_spend,
    tech_research_payment,
    tg_spend_value,
)
from tibench.rules.cards import ACTION_CARDS, AGENDAS, OBJECTIVES
from tibench.rules.factions import FACTIONS
from tibench.rules.rulesets import get_ruleset
from tibench.rules.techs import can_research_tech
from tibench.rules.types import (
    NON_FIGHTER_SHIPS,
    SHIP_TYPES,
    AnomalyType,
    FactionId,
    ObjectiveStage,
    PlanetTrait,
    StrategyCardId,
    TimingWindow,
    UnitType,
)
from tibench.rules.units import (
    BASE_UNIT_SPECS,
    can_produce_war_sun,
    get_unit_spec,
    space_dock_production_bonus,
)


def _fleet_supply_limit(state: AuthoritativeState, faction: FactionId) -> int:
    pl = state.players[faction]
    return pl.fleet_tokens + (2 if faction == FactionId.BARONY else 0)


def compute_reachable_sources(
    state: AuthoritativeState,
    faction: FactionId,
    target_system: str,
    flank_speed: bool = False,
) -> dict[str, Any]:
    """Compute exact unlocked source systems, reachable ships, pickable infantry, and fleet supply room."""
    pl = state.players[faction]
    techs = set(pl.technologies)
    has_gd = "gravity_drive" in techs
    has_fighter_ii = "fighter_ii" in techs
    move_bonus = 1 if flank_speed else 0

    target_sys = state.systems[target_system]
    existing_fl = target_sys.space_units.get(faction)
    existing_nf = existing_fl.total_non_fighter_ships() if existing_fl else 0
    existing_excess_f = 0
    if existing_fl is not None and has_fighter_ii:
        cap_here = sum(
            get_unit_spec(u, faction, techs, ruleset=state.ruleset).capacity * c
            for u, c in existing_fl.units.items()
            if u in SHIP_TYPES and c > 0
        )
        dock_here = sum(3 for p in target_sys.planets if p.owner == faction and p.unit_count(UnitType.SPACE_DOCK) > 0)
        existing_excess_f = max(0, existing_fl.count(UnitType.FIGHTER) - dock_here - cap_here)
    fleet_limit = _fleet_supply_limit(state, faction)
    fleet_room = max(0, fleet_limit - existing_nf - existing_excess_f)

    sources: list[dict[str, Any]] = []
    # Every legal move includes >=1 non-fighter ship (or Fighter II moving independently), so with
    # no fleet-supply room at the target no move is legal unless moving Fighter II into existing capacity.
    for sid in sorted(state.systems.keys()) if (fleet_room > 0 or has_fighter_ii) else []:
        if sid == target_system:
            continue
        sys = state.systems[sid]
        if faction in sys.command_tokens:
            continue
        fl = sys.space_units.get(faction)
        if fl is None or (fl.total_non_fighter_ships() == 0 and not (has_fighter_ii and fl.count(UnitType.FIGHTER) > 0)):
            continue

        reachable_ships: dict[str, dict[str, Any]] = {}
        any_capacity = 0
        for utype, cnt in sorted(fl.units.items(), key=lambda kv: kv[0].value):
            if cnt <= 0:
                continue
            if utype not in NON_FIGHTER_SHIPS and not (utype == UnitType.FIGHTER and has_fighter_ii):
                continue
            if utype in NON_FIGHTER_SHIPS and fleet_room <= 0:
                continue
            spec = get_unit_spec(utype, faction, techs, ruleset=state.ruleset)
            ok, rifts = can_ship_reach(state, faction, sid, target_system, spec.move, bonus=move_bonus)
            needs_gd = False
            if not ok and has_gd:
                ok_gd, rifts_gd = can_ship_reach(state, faction, sid, target_system, spec.move, bonus=move_bonus + 1)
                if ok_gd:
                    ok = True
                    rifts = rifts_gd
                    needs_gd = True
            if ok:
                max_movable = 1 if needs_gd else cnt
                reachable_ships[utype.value] = {
                    "max_count": max_movable,
                    "capacity": spec.capacity,
                    "needs_gravity_drive": needs_gd,
                    "gravity_rifts": rifts,
                }
                any_capacity += spec.capacity * max_movable

        if not reachable_ships:
            continue

        pickable_infantry = {
            p.planet_id: p.unit_count(UnitType.INFANTRY)
            for p in sys.planets
            if p.owner == faction and p.unit_count(UnitType.INFANTRY) > 0
        }
        sources.append(
            {
                "from_system": sid,
                "reachable_ships": reachable_ships,
                "fighters_in_space": fl.count(UnitType.FIGHTER),
                "infantry_in_space": fl.count(UnitType.INFANTRY),
                "pickable_infantry": pickable_infantry,
                "max_possible_capacity": any_capacity,
            }
        )

    return {
        "target_system": target_system,
        "flank_speed_active": flank_speed,
        "gravity_drive_available": has_gd,
        "fleet_supply_limit": fleet_limit,
        "existing_non_fighters_at_target": existing_nf,
        "remaining_fleet_supply_room": fleet_room,
        "reachable_sources": sources,
    }


def compute_activatable_systems(state: AuthoritativeState, faction: FactionId) -> list[dict[str, Any]]:
    """Return all unactivated systems where `faction` has reachable ships or a friendly Space Dock."""
    pl = state.players[faction]
    if pl.tactic_tokens < 1:
        return []
    home_coords = state.systems[FACTIONS[faction].home_system_id].coords
    flank_possible = "flank_speed" in pl.action_cards
    results: list[dict[str, Any]] = []
    for sid in sorted(state.systems.keys()):
        sys = state.systems[sid]
        if faction in sys.command_tokens:
            continue
        has_dock = any(p.owner == faction and p.unit_count(UnitType.SPACE_DOCK) > 0 for p in sys.planets) or (
            sys.anomaly == AnomalyType.SUPERNOVA
            and "magmus_reactor" in pl.technologies
            and sys.has_ships(faction)
        )
        reach_base = compute_reachable_sources(state, faction, sid, flank_speed=False)
        reach = compute_reachable_sources(state, faction, sid, flank_speed=True) if flank_possible else reach_base
        # A fleet already in this system carrying infantry can invade a planet here without moving.
        own_fl = sys.space_units.get(faction)
        can_invade_in_place = bool(
            own_fl is not None
            and own_fl.count(UnitType.INFANTRY) > 0
            and own_fl.total_non_fighter_ships() > 0
            and not any(f != faction and fl.total_ships() > 0 for f, fl in sys.space_units.items())
            and any(
                p.owner != faction and p.planet_id in landable_planet_ids(state, faction, sid) for p in sys.planets
            )
        )
        if not has_dock and not reach["reachable_sources"] and not can_invade_in_place:
            continue
        needs_flank = bool(flank_possible and not reach_base["reachable_sources"] and reach["reachable_sources"])
        enemy_ships = sum(
            fl.total_ships() for f, fl in sys.space_units.items() if f != faction
        )
        max_cap = sum(s["max_possible_capacity"] for s in reach["reachable_sources"])
        can_carry_inf = any(
            s["max_possible_capacity"] > 0 and (s["infantry_in_space"] > 0 or bool(s["pickable_infantry"]))
            for s in reach["reachable_sources"]
        )
        unowned_cnt = sum(1 for p in sys.planets if p.owner is None)
        atk_pwr = 0
        def_pwr = 0
        if enemy_ships > 0:
            my_techs = set(pl.technologies)
            nf_rem = int(reach.get("remaining_fleet_supply_room", 0))
            gd_avail = bool(reach.get("gravity_drive_available", False))
            gd_used = False
            # Rank reachable non-fighter ships strongest-first, bounded by fleet supply & 1-ship Gravity Drive cap
            ship_cands: list[tuple[int, int, bool, int]] = []  # (pwr, cap, needs_gd, src_idx)
            for s_idx, src in enumerate(reach["reachable_sources"]):
                for u_str, info in src["reachable_ships"].items():
                    ut = UnitType(u_str)
                    spec = get_unit_spec(ut, faction, my_techs, ruleset=state.ruleset)
                    unit_pwr = max(1, 11 - spec.combat) * spec.combat_dice + (3 if spec.sustain_damage else 0)
                    for _ in range(int(info["max_count"])):
                        ship_cands.append((unit_pwr, int(info["capacity"]), bool(info.get("needs_gravity_drive")), s_idx))
            ship_cands.sort(key=lambda x: (-x[0], x[2]))
            cap_by_src: dict[int, int] = {}
            for unit_pwr, cap_val, needs_gd, s_idx in ship_cands:
                if nf_rem <= 0:
                    break
                if needs_gd:
                    if not gd_avail or gd_used:
                        continue
                    gd_used = True
                nf_rem -= 1
                atk_pwr += unit_pwr
                cap_by_src[s_idx] = cap_by_src.get(s_idx, 0) + cap_val
            fspec = get_unit_spec(UnitType.FIGHTER, faction, my_techs, ruleset=state.ruleset)
            fpwr = max(1, 11 - fspec.combat) * fspec.combat_dice
            for s_idx, cap_avail in cap_by_src.items():
                carry_f = min(int(reach["reachable_sources"][s_idx]["fighters_in_space"]), cap_avail)
                atk_pwr += carry_f * fpwr
            for ef, efl in sys.space_units.items():
                if ef == faction:
                    continue
                etechs = set(state.players[ef].technologies)
                for ut, cnt in efl.units.items():
                    if cnt <= 0 or ut == UnitType.INFANTRY:
                        continue
                    spec = get_unit_spec(ut, ef, etechs, ruleset=state.ruleset)
                    undam = max(0, cnt - efl.damaged.get(ut, 0)) if spec.sustain_damage else 0
                    def_pwr += cnt * max(1, 11 - spec.combat) * spec.combat_dice + undam * 3
        entry_dict: dict[str, Any] = {
            "system_id": sid,
            "distance_from_home": hex_distance(sys.coords, home_coords),
            "distance_to_mecatol": hex_distance(sys.coords, (0, 0)),
            "unowned_planets": unowned_cnt,
            "has_friendly_dock": has_dock,
            "can_invade_in_place": can_invade_in_place,
            "reachable_source_count": len(reach["reachable_sources"]),
            "max_reachable_capacity": max_cap,
            "can_carry_infantry": can_carry_inf,
            "enemy_ships": enemy_ships,
            "planets": [
                {
                    "planet_id": p.planet_id,
                    "res": p.resources,
                    "inf": p.influence,
                    "owner": p.owner.value if p.owner else None,
                    "infantry": p.unit_count(UnitType.INFANTRY),
                    "pds": p.unit_count(UnitType.PDS),
                }
                for p in sys.planets
            ],
        }
        if enemy_ships > 0:
            entry_dict["atk_pwr"] = atk_pwr
            entry_dict["def_pwr"] = def_pwr
        if needs_flank:
            entry_dict["needs_flank"] = True
        results.append(entry_dict)
    # Sort naturally: non-home expansion targets first (nearest slice & unowned planets first), Home Space Dock last
    results.sort(
        key=lambda s: (
            s["distance_from_home"] == 0,
            s["distance_from_home"],
            -s["unowned_planets"],
            s["distance_to_mecatol"],
            s["system_id"],
        )
    )
    return results


def space_capacity_overflow(
    state: AuthoritativeState,
    faction: FactionId,
    system_id: str,
    extra_space_units: dict[UnitType, int] | None = None,
) -> int:
    """Units in space exceeding capacity (same rule as the engine's capacity enforcement).

    Fighters are covered first by friendly Space Docks in the system (3 each), then by ship capacity;
    infantry in space always need ship capacity. `extra_space_units` hypothetically adds units to space.
    """
    sys = state.systems[system_id]
    fleet = sys.space_units.get(faction)
    units: dict[UnitType, int] = dict(fleet.units) if fleet else {}
    for utype, cnt in (extra_space_units or {}).items():
        if cnt:
            units[utype] = max(0, units.get(utype, 0) + cnt)
    techs = set(state.players[faction].technologies)
    cap = sum(
        get_unit_spec(utype, faction, techs, ruleset=state.ruleset).capacity * cnt
        for utype, cnt in sorted(units.items(), key=lambda kv: kv[0].value)
        if utype in SHIP_TYPES and cnt > 0
    )
    dock_support = sum(3 for p in sys.planets if p.owner == faction and p.unit_count(UnitType.SPACE_DOCK) > 0)
    fighters = units.get(UnitType.FIGHTER, 0)
    infantry = units.get(UnitType.INFANTRY, 0)
    if "fighter_ii" in techs:
        # Fighter II: excess fighters count against fleet pool instead of capacity; infantry still need ship capacity.
        inf_overflow = max(0, infantry - cap)
        cap_left = max(0, cap - infantry)
        excess_fighters = max(0, fighters - dock_support - cap_left)
        nf_count = sum(c for u, c in units.items() if u in NON_FIGHTER_SHIPS and c > 0)
        fleet_overflow = max(0, nf_count + excess_fighters - _fleet_supply_limit(state, faction))
        return inf_overflow + fleet_overflow
    return max(0, fighters - dock_support) + infantry - cap


def remaining_fighter_capacity(state: AuthoritativeState, faction: FactionId, system_id: str) -> int:
    """How many extra fighters could be placed in space in `system_id` without exceeding capacity
    (not counting capacity added by ships produced in the same production)."""
    room = 0
    while space_capacity_overflow(state, faction, system_id, {UnitType.FIGHTER: room + 1}) <= 0:
        room += 1
        if room >= 100:
            break
    return room


def compute_production_domain(
    state: AuthoritativeState, faction: FactionId, system_id: str
) -> dict[str, Any]:
    """Compute exact legal Space Docks, budget, Sarween discount, fleet room, and remaining plastic."""
    pl = state.players[faction]
    techs = set(pl.technologies)
    sys = state.systems[system_id]
    prod_bonus = space_dock_production_bonus(techs)
    docks = [
        {"planet_id": p.planet_id, "production_limit": p.resources + prod_bonus}
        for p in sys.planets
        if p.owner == faction and p.unit_count(UnitType.SPACE_DOCK) > 0
    ]
    if sys.anomaly == AnomalyType.SUPERNOVA and "magmus_reactor" in techs and sys.has_ships(faction):
        docks.append({"planet_id": system_id, "production_limit": 5})
    existing_fl = sys.space_units.get(faction)
    existing_nf = existing_fl.total_non_fighter_ships() if existing_fl else 0
    existing_excess_f = 0
    if existing_fl is not None and "fighter_ii" in techs:
        cap_here = sum(
            get_unit_spec(u, faction, techs, ruleset=state.ruleset).capacity * c
            for u, c in existing_fl.units.items()
            if u in SHIP_TYPES and c > 0
        )
        dock_here = sum(3 for p in sys.planets if p.owner == faction and p.unit_count(UnitType.SPACE_DOCK) > 0)
        existing_excess_f = max(0, existing_fl.count(UnitType.FIGHTER) - dock_here - max(0, cap_here - existing_fl.count(UnitType.INFANTRY)))
    fleet_room = max(0, _fleet_supply_limit(state, faction) - existing_nf - existing_excess_f)
    # LRR 14: a blockaded Space Dock (enemy ships in its system, none of yours) cannot produce ships.
    blockaded = any(f != faction and fl.total_ships() > 0 for f, fl in sys.space_units.items())

    remaining_plastic: dict[str, int | str] = {}
    for utype, spec in BASE_UNIT_SPECS.items():
        if utype in (UnitType.PDS, UnitType.SPACE_DOCK):
            continue
        if utype == UnitType.WAR_SUN and not can_produce_war_sun(faction, techs, state.ruleset):
            continue
        if spec.plastic_limit is None:
            remaining_plastic[utype.value] = "unlimited"
        else:
            remaining_plastic[utype.value] = max(0, spec.plastic_limit - count_player_plastic(state, faction, utype))

    tg_val = tg_spend_value(state, faction)
    return {
        "system_id": system_id,
        "space_docks": docks,
        "ready_resources": ready_resources(state, faction),
        "trade_goods": pl.trade_goods,
        "total_budget": ready_resources(state, faction) + pl.trade_goods * tg_val,
        "sarween_tools_discount": 1 if "sarween_tools" in techs else 0,
        **(
            {"regulated_conscription": True}
            if any(law.agenda_id == "regulated_conscription" for law in state.active_laws)
            else {}
        ),
        "remaining_fleet_supply_room": fleet_room,
        "blockaded": blockaded,
        "can_produce_ships": not blockaded,
        "remaining_fighter_capacity": remaining_fighter_capacity(state, faction, system_id),
        "capacity_note": (
            "Fighters are placed in space and need capacity (3 per Space Dock here + ship capacity); "
            "ships produced in the same build add their capacity. Infantry are placed on the Space Dock planet."
        ),
        "remaining_plastic": remaining_plastic,
    }


def can_afford_custodians(state: AuthoritativeState, faction: FactionId) -> bool:
    """Can `faction` pay the 6 influence required to claim the Custodians token right now? (Winnu Blood Ties = free.)"""
    if faction == FactionId.WINNU:
        return True
    return select_planets_for_spend(state, faction, 6, "influence") is not None


def landable_planet_ids(state: AuthoritativeState, faction: FactionId, system_id: str) -> list[str]:
    """Planets of `system_id` that `faction` may commit ground forces to (Mecatol Rex is excluded while the
    Custodians token is unclaimed and the 6-influence cost cannot be paid)."""
    sys = state.systems[system_id]
    out: list[str] = []
    for p in sys.planets:
        if p.planet_id == "mecatol_rex" and not state.custodians_claimed and not can_afford_custodians(state, faction):
            continue
        out.append(p.planet_id)
    return out


def compute_legal_domain(state: AuthoritativeState, decision: PendingDecision) -> dict[str, Any]:
    """Return the exact, read-only legal domain for any PendingDecision."""
    pid = decision.player_id
    pl = state.players[pid]
    kind = decision.kind

    if kind == "select_strategy_card":
        taken = {c for p in state.players.values() for c in p.strategy_cards}
        disgraced = state.strategy_disgraced_card.get(pid)
        avail = [c.value for c in StrategyCardId if c not in taken and c != disgraced]
        return {
            "kind": kind,
            "available_cards": avail,
            "disgraced_card": disgraced.value if disgraced else None,
            "trade_goods_on_cards": {c: state.strategy_card_trade_goods.get(StrategyCardId(c), 0) for c in avail},
        }

    if kind == "discard_action_cards":
        return {
            "kind": kind,
            "hand": list(decision.context.get("hand", [])),
            "excess": int(decision.context.get("excess", 0)),
            "discard_choices": sorted(set(decision.context.get("hand", []))),
        }

    if kind == "play_reactive":
        return {
            "kind": kind,
            "window_id": decision.context.get("window_id"),
            "window_type": decision.context.get("window_type"),
            "options": list(decision.context.get("options", [])),
            "window_context": dict(decision.context.get("window_context", {})),
        }

    if kind == "respond_transaction":
        tx = dict(decision.context.get("transaction", {}))
        proposer_id = FactionId(tx["proposer"])
        prop_pl = state.players[proposer_id]
        return {
            "kind": kind,
            "transaction": tx,
            "your_trade_goods": pl.trade_goods,
            "your_commodities": pl.commodities,
            "your_promissory_notes": list(pl.promissory_notes_held),
            "partner_faction": proposer_id.value,
            "partner_trade_goods": prop_pl.trade_goods,
            "partner_commodities": prop_pl.commodities,
            "can_trade_action_cards": FactionId.HACAN in (pid, proposer_id),
            "can_counter_offer": int(tx.get("counter_count", 0)) < 1,
            "can_accept": bool(decision.context.get("can_accept", True)),
            "proposals_remaining_in_window": max(0, 3 - state.proposal_counts_window.get(pid, 0)),
        }

    if kind == "negotiation_window":
        done_pairs = {tuple(sorted((a.value, b.value))) for a, b in state.transactions_this_turn}
        tc_note = f"{FactionId.HACAN.value}:trade_convoys"
        if pid == FactionId.HACAN or tc_note in pl.play_area_promissory_notes:
            raw_partners = [f for f in state.players if f != pid]
        else:
            raw_partners = list(get_neighbors(state, pid))
            for other_f in state.players:
                if other_f != pid and other_f not in raw_partners:
                    if other_f == FactionId.HACAN or tc_note in state.players[other_f].play_area_promissory_notes:
                        raw_partners.append(other_f)
        partners_info = [
            {
                "faction": f.value,
                "vp": state.players[f].vp,
                "trade_goods": state.players[f].trade_goods,
                "commodities": state.players[f].commodities,
            }
            for f in raw_partners
            if tuple(sorted((pid.value, f.value))) not in done_pairs
        ]
        vp_leader = max(state.players.values(), key=lambda x: (x.vp, -x.seat))
        aid = decision.context.get("agenda_id")
        adef = AGENDAS.get(aid) if aid else None
        return {
            "kind": kind,
            "reason": decision.context.get("reason", "diplomacy"),
            "agenda_id": aid,
            "agenda_description": adef.description if adef else None,
            "your_trade_goods": pl.trade_goods,
            "your_commodities": pl.commodities,
            "your_promissory_notes": list(pl.promissory_notes_held),
            "vp_leader": {"faction": vp_leader.faction.value, "vp": vp_leader.vp},
            "eligible_transaction_partners": partners_info,
            "messages_remaining_in_window": max(0, 3 - state.message_counts_window.get(pid, 0)),
            "proposals_remaining_in_window": max(0, 3 - state.proposal_counts_window.get(pid, 0)),
        }

    if kind == "action_turn":
        unex = [c.value for c in pl.strategy_cards if c not in pl.exhausted_strategy_cards]
        comp_actions: list[str] = []
        mine = controlled_planets(state, pid)
        if pid == FactionId.SOL and pl.strategy_tokens >= 1 and mine:
            comp_actions.append("orbital_drop")
        if pid == FactionId.MUAAT and pl.strategy_tokens >= 1:
            star_forge_systems = [
                sid
                for sid, s in sorted(state.systems.items())
                if (fl := s.space_units.get(pid)) is not None and fl.count(UnitType.WAR_SUN) > 0
            ]
            if star_forge_systems:
                comp_actions.append("star_forge")
            cruiser_limit = get_unit_spec(UnitType.CRUISER, pid, set(pl.technologies), ruleset=state.ruleset).plastic_limit or 8
            inferno_systems = [
                sid
                for sid, s in sorted(state.systems.items())
                if (fl := s.space_units.get(pid)) is not None
                and fl.count(UnitType.FLAGSHIP) > 0
                and fl.total_non_fighter_ships() < _fleet_supply_limit(state, pid)
            ]
            if inferno_systems and count_player_plastic(state, pid, UnitType.CRUISER) < cruiser_limit:
                comp_actions.append("the_inferno")
        else:
            star_forge_systems = []
            inferno_systems = []
        owned_techs = set(pl.technologies)
        exhausted_techs = set(pl.exhausted_technologies)
        x89_targets: list[str] = []
        if "x89_bacterial_weapon" in owned_techs and "x89_bacterial_weapon" not in exhausted_techs:
            for _sid_x, s_x in sorted(state.systems.items()):
                fl_x = s_x.space_units.get(pid)
                if fl_x is None:
                    continue
                has_bomb_x = any(
                    cnt > 0 and get_unit_spec(u, pid, owned_techs, ruleset=state.ruleset).bombardment_value is not None
                    for u, cnt in fl_x.units.items()
                )
                if not has_bomb_x:
                    continue
                for p_x in s_x.planets:
                    if p_x.owner != pid and p_x.unit_count(UnitType.INFANTRY) > 0:
                        x89_targets.append(p_x.planet_id)
            if x89_targets:
                comp_actions.append("x89_bacterial_weapon")
        if (
            "transit_diodes" in owned_techs
            and "transit_diodes" not in exhausted_techs
            and pl.actions_taken_this_turn == 0
            and len(mine) >= 2
            and any(p.unit_count(UnitType.INFANTRY) > 0 for p in mine)
        ):
            comp_actions.append("transit_diodes")
        if (
            "production_biomes" in owned_techs
            and "production_biomes" not in exhausted_techs
            and pl.strategy_tokens >= 1
        ):
            comp_actions.append("production_biomes")
        if "lazax_gate_folding" in owned_techs and "lazax_gate_folding" not in exhausted_techs:
            if any(p.planet_id == "mecatol_rex" for p in mine):
                comp_actions.append("lazax_gate_folding")
        for note in sorted(set(pl.promissory_notes_held)):
            if ":" not in note:
                continue
            issuer_s, ntype_s = note.split(":", 1)
            if issuer_s == pid.value:
                continue
            if ntype_s == "trade_convoys" and note not in pl.play_area_promissory_notes:
                comp_actions.append("trade_convoys")
            elif ntype_s == "promise_of_protection" and note not in pl.play_area_promissory_notes:
                comp_actions.append("promise_of_protection")
            elif ntype_s == "fires_of_the_gashlai":
                muaat_pl = state.players.get(FactionId.MUAAT)
                if muaat_pl is not None and muaat_pl.fleet_tokens >= 1 and "war_sun" not in owned_techs:
                    comp_actions.append("fires_of_the_gashlai")
        specs = available_tech_specialties(state, pid)
        rs_techs = get_ruleset(state.ruleset, require_implemented=False).technologies
        ignore_ws = ignore_war_sun_prereqs(state)
        elig_techs = [
            tid
            for tid in rs_techs
            if can_research_tech(
                tid,
                owned_techs,
                specs,
                ignore_one_non_upgrade_prereq=(pid == FactionId.JOL_NAR),
                faction=pid,
                ruleset=state.ruleset,
                ignore_war_sun_prereqs=ignore_ws,
            )
        ]
        for cid in sorted(set(pl.action_cards)):
            cdef = ACTION_CARDS.get(cid)
            if not cdef or cdef.timing != TimingWindow.COMPONENT_ACTION:
                continue
            if cid == "unexpected_action" and not any(pid in s.command_tokens for s in state.systems.values()):
                continue
            if cid == "mining_initiative" and not mine:
                continue
            if cid == "focused_research" and (pl.trade_goods < 4 or not elig_techs):
                continue
            if cid == "uprising" and not any(
                s.kind != "home" and any(p.owner not in (None, pid) and not p.exhausted for p in s.planets)
                for s in state.systems.values()
            ):
                continue
            if cid == "economic_initiative" and not any(p.trait == PlanetTrait.CULTURAL and p.exhausted for p in mine):
                continue
            if cid == "industrial_initiative" and not any(p.trait == PlanetTrait.INDUSTRIAL for p in mine):
                continue
            if cid == "lucky_shot" and not any(
                any(p.owner == pid for p in s.planets)
                and any(
                    o != pid and any(fl.count(ut) > 0 for ut in (UnitType.DREADNOUGHT, UnitType.CRUISER, UnitType.DESTROYER))
                    for o, fl in s.space_units.items()
                )
                for s in state.systems.values()
            ):
                continue
            if cid == "repeal_law" and not state.active_laws:
                continue
            comp_actions.append(cid)

        # Eligible transaction partners (neighbors or all if Hacan, excluding pairs already transacted this turn)
        done_pairs = {tuple(sorted((a.value, b.value))) for a, b in state.transactions_this_turn}
        tc_note = f"{FactionId.HACAN.value}:trade_convoys"
        if pid == FactionId.HACAN or tc_note in pl.play_area_promissory_notes:
            raw_partners = [f for f in state.players if f != pid]
        else:
            raw_partners = list(get_neighbors(state, pid))
            for other_f in state.players:
                if other_f != pid and other_f not in raw_partners:
                    if other_f == FactionId.HACAN or tc_note in state.players[other_f].play_area_promissory_notes:
                        raw_partners.append(other_f)
        tx_partners = [
            f.value
            for f in raw_partners
            if tuple(sorted((pid.value, f.value))) not in done_pairs
            and (
                pl.trade_goods > 0
                or pl.commodities > 0
                or state.players[f].trade_goods > 0
                or state.players[f].commodities > 0
            )
        ]

        # Factual legal targets for the player's currently unexhausted strategy card(s) and components (#13)
        mine_planets = sorted(p.planet_id for p in controlled_planets(state, pid))
        sc_targets: dict[str, Any] = {}
        for card_str in unex:
            if card_str == StrategyCardId.WARFARE.value:
                sc_targets[card_str] = {
                    "removable_token_systems": sorted(
                        sid for sid, s in state.systems.items() if pid in s.command_tokens
                    )
                }
            elif card_str == StrategyCardId.IMPERIAL.value:
                sc_targets[card_str] = {
                    "scorable_public_objectives": [
                        o for o in state.revealed_public_objectives if can_score_objective(state, pid, o)
                    ]
                }
            elif card_str == StrategyCardId.POLITICS.value:
                sc_targets[card_str] = {
                    "valid_new_speakers": sorted(f.value for f in state.players if f != state.speaker)
                }
            elif card_str == StrategyCardId.DIPLOMACY.value:
                sc_targets[card_str] = {
                    "valid_systems": sorted(
                        sid
                        for sid, s in state.systems.items()
                        if sid != "18_mecatol" and any(p.owner == pid for p in s.planets)
                    ),
                    "exhausted_planets": sorted(p.planet_id for p in controlled_planets(state, pid) if p.exhausted),
                }
            elif card_str == StrategyCardId.CONSTRUCTION.value:
                sd_spec = get_unit_spec(UnitType.SPACE_DOCK, pid, owned_techs, ruleset=state.ruleset)
                pds_spec = get_unit_spec(UnitType.PDS, pid, owned_techs, ruleset=state.ruleset)
                sd_plastic_ok = sd_spec.plastic_limit is None or count_player_plastic(state, pid, UnitType.SPACE_DOCK) < sd_spec.plastic_limit
                pds_plastic_ok = pds_spec.plastic_limit is None or count_player_plastic(state, pid, UnitType.PDS) < pds_spec.plastic_limit
                sc_targets[card_str] = {
                    "your_planets": mine_planets,
                    "legal_space_dock_planets": (
                        sorted(p.planet_id for p in mine if p.unit_count(UnitType.SPACE_DOCK) < 1) if sd_plastic_ok else []
                    ),
                    "legal_pds_planets": (
                        sorted(p.planet_id for p in mine if p.unit_count(UnitType.PDS) < 2) if pds_plastic_ok else []
                    ),
                }
            elif card_str == StrategyCardId.TRADE.value:
                sc_targets[card_str] = {"other_factions": sorted(f.value for f in state.players if f != pid)}

        comp_targets: dict[str, Any] = {}
        if "orbital_drop" in comp_actions:
            comp_targets["orbital_drop"] = {"your_planets": mine_planets}
        if "star_forge" in comp_actions:
            comp_targets["star_forge"] = {"war_sun_systems": star_forge_systems, "choices": ["fighters", "destroyer"]}
        if "the_inferno" in comp_actions:
            comp_targets["the_inferno"] = {"flagship_systems": inferno_systems}
        if "x89_bacterial_weapon" in comp_actions:
            comp_targets["x89_bacterial_weapon"] = {"valid_planets": x89_targets}
        if "transit_diodes" in comp_actions:
            comp_targets["transit_diodes"] = {
                "planets_with_infantry": {p.planet_id: p.unit_count(UnitType.INFANTRY) for p in mine if p.unit_count(UnitType.INFANTRY) > 0},
                "your_planets": mine_planets,
            }
        if "production_biomes" in comp_actions:
            comp_targets["production_biomes"] = {"other_factions": sorted(f.value for f in state.players if f != pid)}
        if "lazax_gate_folding" in comp_actions:
            comp_targets["lazax_gate_folding"] = {"planet_id": "mecatol_rex"}
        if "unexpected_action" in comp_actions:
            comp_targets["unexpected_action"] = {
                "systems_with_your_tokens": sorted(sid for sid, s in state.systems.items() if pid in s.command_tokens)
            }
        if "signal_jamming" in comp_actions:
            comp_targets["signal_jamming"] = {
                "other_factions": sorted(f.value for f in state.players if f != pid)
            }
        if "focused_research" in comp_actions:
            comp_targets["focused_research"] = {"eligible_techs": elig_techs}
        if "uprising" in comp_actions:
            comp_targets["uprising"] = {
                "valid_systems": sorted(
                    sid
                    for sid, s in state.systems.items()
                    if s.kind != "home" and any(p.owner not in (None, pid) and not p.exhausted for p in s.planets)
                )
            }
        if "repeal_law" in comp_actions:
            comp_targets["repeal_law"] = {"active_laws": [law.agenda_id for law in state.active_laws]}
        if "lucky_shot" in comp_actions:
            ls_targets: list[dict[str, str]] = []
            for sid in sorted(state.systems.keys()):
                s = state.systems[sid]
                if not any(p.owner == pid for p in s.planets):
                    continue
                for other, fl in sorted(s.space_units.items(), key=lambda kv: kv[0].value):
                    if other == pid:
                        continue
                    for ut in (UnitType.DREADNOUGHT, UnitType.CRUISER, UnitType.DESTROYER):
                        if fl.count(ut) > 0:
                            ls_targets.append({"system_id": sid, "target_faction": other.value, "unit_type": ut.value})
            comp_targets["lucky_shot"] = {"targets": ls_targets}

        domain: dict[str, Any] = {
            "kind": kind,
            "can_pass": (not unex) or (pl.actions_taken_this_turn >= 1),
            "unexhausted_strategy_cards": unex,
            "eligible_techs": elig_techs,
            "tactic_tokens": pl.tactic_tokens,
            "activatable_systems": compute_activatable_systems(state, pid),
            "component_actions": comp_actions,
            "eligible_transaction_partners": tx_partners,
            "messages_remaining_in_window": max(0, 3 - state.message_counts_window.get(pid, 0)),
            "proposals_remaining_in_window": max(0, 3 - state.proposal_counts_window.get(pid, 0)),
        }
        if sc_targets:
            domain["strategy_card_targets"] = sc_targets
        if comp_targets:
            domain["component_targets"] = comp_targets
        if pl.actions_taken_this_turn >= 1:
            domain["fleet_logistics_second_action"] = True
        return domain

    if kind == "move_ships":
        assert state.tactical is not None
        return {
            "kind": kind,
            **compute_reachable_sources(
                state,
                pid,
                state.tactical.target_system,
                flank_speed=state.tactical.flank_speed_active,
            ),
        }

    if kind == "commit_ground_forces":
        sid = decision.context["system_id"]
        sys = state.systems[sid]
        fl = sys.space_units.get(pid)
        inf_space = fl.count(UnitType.INFANTRY) if fl else 0
        can_pay_cust = can_afford_custodians(state, pid)
        landable = set(landable_planet_ids(state, pid, sid))
        return {
            "kind": kind,
            "system_id": sid,
            "infantry_in_space": inf_space,
            "landable_planets": [p.planet_id for p in sys.planets if p.planet_id in landable],
            "planets": [
                {
                    "planet_id": p.planet_id,
                    "owner": p.owner.value if p.owner else None,
                    "resources": p.resources,
                    "influence": p.influence,
                    "defending_infantry": p.unit_count(UnitType.INFANTRY),
                    "defending_pds": p.unit_count(UnitType.PDS),
                    "requires_custodians_6_inf": p.planet_id == "mecatol_rex" and not state.custodians_claimed,
                    "can_afford_custodians": can_pay_cust,
                    "landable": p.planet_id in landable,
                }
                for p in sys.planets
            ],
        }

    if kind == "produce_units":
        return {"kind": kind, **compute_production_domain(state, pid, decision.context["system_id"])}

    if kind == "combat_assign_hits":
        sid = decision.context["system_id"]
        fl = state.systems[sid].space_units.get(pid)
        return {
            "kind": kind,
            **decision.context,
            "your_ships": {u.value: c for u, c in fl.units.items() if c > 0} if fl else {},
            "your_damaged": {u.value: c for u, c in fl.damaged.items() if c > 0} if fl else {},
        }

    if kind == "combat_retreat":
        sid = decision.context["system_id"]
        return {
            "kind": kind,
            "system_id": sid,
            "valid_retreat_systems": get_valid_retreat_systems(state, pid, sid),
        }

    if kind == "resolve_secondary":
        card = StrategyCardId(decision.context["card_id"])
        extra: dict[str, Any] = {}
        if card == StrategyCardId.TECHNOLOGY:
            owned = set(pl.technologies)
            specs = available_tech_specialties(state, pid)
            sec_cost = 0 if pid == FactionId.JOL_NAR else 4
            rs_techs = get_ruleset(state.ruleset, require_implemented=False).technologies
            ignore_ws = ignore_war_sun_prereqs(state)
            # Eligible AND payable (specialty planets exhausted for prerequisites cannot also pay the cost).
            extra["eligible_techs"] = [
                tid
                for tid in rs_techs
                if can_research_tech(
                    tid,
                    owned,
                    specs,
                    ignore_one_non_upgrade_prereq=(pid == FactionId.JOL_NAR),
                    faction=pid,
                    ruleset=state.ruleset,
                    ignore_war_sun_prereqs=ignore_ws,
                )
                and tech_research_payment(state, pid, tid, sec_cost) is not None
            ]
        elif card == StrategyCardId.WARFARE:
            home_id = FACTIONS[pid].home_system_id
            extra.update(compute_production_domain(state, pid, home_id))
        return {"kind": kind, **decision.context, **extra}

    if kind == "score_objective":
        return {
            "kind": kind,
            "scorable_public": [oid for oid in state.revealed_public_objectives if can_score_objective(state, pid, oid)],
            "scorable_secret": [
                oid
                for oid in pl.secret_objectives
                if OBJECTIVES[oid].stage == ObjectiveStage.SECRET_STATUS and can_score_objective(state, pid, oid)
            ],
        }

    if kind == "redistribute_tokens":
        return {"kind": kind, **decision.context}

    if kind == "vote_agenda":
        aid = decision.context.get("agenda_id")
        adef = AGENDAS.get(aid) if aid else None
        return {
            "kind": kind,
            **decision.context,
            "agenda_description": adef.description if adef else None,
            "ready_planets": [
                {"planet_id": p.planet_id, "influence": p.influence}
                for p in controlled_planets(state, pid)
                if not p.exhausted and p.influence > 0
            ],
            "messages_remaining_in_window": max(0, 3 - state.message_counts_window.get(pid, 0)),
            "proposals_remaining_in_window": max(0, 3 - state.proposal_counts_window.get(pid, 0)),
        }

    return {"kind": kind, **decision.context}
