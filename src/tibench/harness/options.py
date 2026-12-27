"""Deterministic engine-validated closed-option generator (`OPT_0 .. OPT_K`) for TI4-Bench Variant B."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from tibench.engine.combat import (
    auto_assign_hits,
    fleet_total_hp,
    get_valid_retreat_systems,
    validate_hit_assignments,
)
from tibench.engine.legal_domain import (
    compute_legal_domain,
    compute_production_domain,
    compute_reachable_sources,
    landable_planet_ids,
    space_capacity_overflow,
)
from tibench.engine.map_gen import count_player_plastic, get_adjacent_systems
from tibench.engine.models import (
    ActionCommand,
    AuthoritativeState,
    CombatDecisionAction,
    CommitGroundForcesAction,
    DiscardActionCardsAction,
    EndNegotiationAction,
    HitAssignment,
    Landing,
    MoveShipsAction,
    PendingDecision,
    PlayReactiveAction,
    ProduceUnitsAction,
    ProposeTransactionAction,
    ResolveSecondaryAction,
    RespondTransactionAction,
    ScoreObjectiveAction,
    SelectStrategyCardAction,
    TradeBundle,
    UnitBuild,
    UnitMove,
)
from tibench.engine.objectives import (
    available_tech_specialties,
    can_score_objective,
    controlled_planets,
    ignore_war_sun_prereqs,
    ready_influence,
    ready_resources,
    select_planets_for_spend,
    tech_research_payment,
    tg_spend_value,
)
from tibench.rules.cards import ACTION_CARDS, OBJECTIVES, RIDER_CARD_IDS, STRATEGY_CARDS
from tibench.rules.rulesets import get_ruleset
from tibench.rules.techs import TECHNOLOGIES, can_research_tech
from tibench.rules.types import (
    NON_FIGHTER_SHIPS,
    SHIP_TYPES,
    FactionId,
    ObjectiveStage,
    StrategyCardId,
    UnitType,
)
from tibench.rules.units import can_produce_war_sun, get_unit_spec, production_cost


@dataclass(frozen=True, slots=True)
class ClosedOption:
    option_id: str
    label: str
    action: ActionCommand


def peace_accords_candidates(state: AuthoritativeState, pid: FactionId) -> list[str]:
    """Planets Xxcha's Peace Accords may claim (mirrors the engine's deterministic candidate order)."""
    my_sys = {sid for sid, s in state.systems.items() if any(p.owner == pid for p in s.planets)}
    adj: set[str] = set(my_sys)
    for sid in my_sys:
        adj.update(get_adjacent_systems(state, sid, include_wormholes=True))
    return [
        p.planet_id
        for sid in sorted(adj)
        for p in state.systems[sid].planets
        if p.planet_id != "mecatol_rex" and p.owner is None and p.unit_count(UnitType.INFANTRY) == 0
    ]


def _canonical_action_key(action: ActionCommand) -> str:
    return json.dumps(action.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Combat Hit Assignment Options (100% validated via validate_hit_assignments)
# ---------------------------------------------------------------------------


def _format_hit_assignments(assigns: list[HitAssignment]) -> str:
    if not assigns:
        return "none"
    return ", ".join(f"{a.action} {a.count}x {a.unit_type.value}" for a in assigns)


def _enumerate_hit_assignments(
    state: AuthoritativeState,
    pid: FactionId,
    system_id: str,
    hits: int,
    non_fighter_only: bool,
    limit: int = 8,
    *,
    sustain_blocked: bool = False,
) -> list[list[HitAssignment]]:
    sys = state.systems[system_id]
    fl = sys.space_units.get(pid)
    if fl is None:
        return [[]]
    techs = set(state.players[pid].technologies)
    pws = any(law.agenda_id == "publicize_weapon_schematics" for law in state.active_laws)
    required = min(
        hits,
        fleet_total_hp(fl, pid, techs, non_fighter_only, sustain_blocked=sustain_blocked, ruleset=state.ruleset, publicize_weapon_schematics=pws),
    )
    if required <= 0:
        return [[]]

    # Start with canonical auto-assign (sustain first, cheapest ships first)
    results: list[list[HitAssignment]] = []
    seen: set[str] = set()

    def try_add(assigns: list[HitAssignment]) -> None:
        if len(results) >= limit:
            return
        ok, _ = validate_hit_assignments(
            fl, pid, techs, hits, assigns, non_fighter_only, sustain_blocked=sustain_blocked, ruleset=state.ruleset, publicize_weapon_schematics=pws
        )
        if not ok:
            return
        # Canonicalize order for deduplication
        canon = sorted(
            [(a.action, a.unit_type.value, a.count) for a in assigns if a.count > 0]
        )
        key = json.dumps(canon)
        if key not in seen:
            seen.add(key)
            results.append(assigns)

    try_add(
        auto_assign_hits(fl, pid, techs, hits, non_fighter_only, sustain_blocked=sustain_blocked, ruleset=state.ruleset, publicize_weapon_schematics=pws)
    )

    # Build atomic hit-absorption slots ordered by priority variants:
    # Each slot is (unit_type, action, max_count) where sustain is evaluated before destroy of same ship.
    eligible_types = [
        u
        for u in sorted(fl.units.keys(), key=lambda x: x.value)
        if u in SHIP_TYPES and fl.units[u] > 0 and (not non_fighter_only or u in NON_FIGHTER_SHIPS)
    ]
    slots: list[tuple[UnitType, str, int]] = []
    if not sustain_blocked:
        for u in eligible_types:
            spec = get_unit_spec(u, pid, techs, ruleset=state.ruleset, publicize_weapon_schematics=pws)
            if spec.sustain_damage:
                undam = max(0, fl.units[u] - fl.damaged.get(u, 0))
                if undam > 0:
                    slots.append((u, "sustain", undam))
    for u in eligible_types:
        slots.append((u, "destroy", fl.units[u]))

    # Recursive bounded DFS to generate distinct valid hit allocations
    def dfs(idx: int, rem: int, cur: list[HitAssignment]) -> None:
        if len(results) >= limit:
            return
        if rem == 0:
            try_add(list(cur))
            return
        if idx >= len(slots):
            return
        u, act, cap = slots[idx]
        max_take = min(rem, cap)
        # Try taking from max_take down to 0 so sustain/high-absorption options appear first
        for take in range(max_take, -1, -1):
            if take > 0:
                cur.append(HitAssignment(unit_type=u, action=act, count=take))  # type: ignore[arg-type]
                dfs(idx + 1, rem - take, cur)
                cur.pop()
            else:
                dfs(idx + 1, rem, cur)
            if len(results) >= limit:
                return

    dfs(0, required, [])
    return results


def _build_combat_assign_hits_options(
    state: AuthoritativeState, decision: PendingDecision
) -> list[ClosedOption]:
    pid = decision.player_id
    sid = decision.context["system_id"]
    hits = int(decision.context["hits"])
    non_fighter_only = bool(decision.context.get("non_fighter_only", False))
    can_shields = bool(decision.context.get("can_shields_holding", False))
    can_jets = bool(decision.context.get("can_maneuvering_jets", False))
    sb = bool(decision.context.get("sustain_blocked", False))

    opts: list[ClosedOption] = []
    allocs = _enumerate_hit_assignments(state, pid, sid, hits, non_fighter_only, limit=8, sustain_blocked=sb)
    for alloc in allocs:
        opts.append(
            ClosedOption(
                option_id=f"OPT_{len(opts)}",
                label=f"Assign {hits} hit(s): {_format_hit_assignments(alloc)}",
                action=CombatDecisionAction(assign_hits=alloc, use_shields_holding=False),
            )
        )

    if can_shields and hits >= 1:
        rem_hits = max(0, hits - 2)
        sh_allocs = _enumerate_hit_assignments(state, pid, sid, rem_hits, non_fighter_only, limit=2, sustain_blocked=sb)
        for alloc in sh_allocs:
            opts.append(
                ClosedOption(
                    option_id=f"OPT_{len(opts)}",
                    label=f"Play Shields Holding (-2 hits), then assign {rem_hits} hit(s): {_format_hit_assignments(alloc)}",
                    action=CombatDecisionAction(assign_hits=alloc, use_shields_holding=True),
                )
            )

    if can_jets and hits >= 1:
        rem_hits = max(0, hits - 1)
        mj_allocs = _enumerate_hit_assignments(state, pid, sid, rem_hits, non_fighter_only, limit=2, sustain_blocked=sb)
        for alloc in mj_allocs:
            opts.append(
                ClosedOption(
                    option_id=f"OPT_{len(opts)}",
                    label=f"Play Maneuvering Jets (-1 Space Cannon hit), then assign {rem_hits} hit(s): {_format_hit_assignments(alloc)}",
                    action=CombatDecisionAction(assign_hits=alloc, use_maneuvering_jets=True),
                )
            )
    return opts


# ---------------------------------------------------------------------------
# Move Ships Options (100% capacity, fleet supply & Gravity Drive validated)
# ---------------------------------------------------------------------------


def _format_move_plan(moves: list[UnitMove]) -> str:
    if not moves:
        return "Skip movement (move 0 ships)"
    parts: list[str] = []
    for mv in moves:
        u_str = ", ".join(f"{c}x {u.value}" for u, c in sorted(mv.units.items(), key=lambda kv: kv[0].value) if c > 0)
        p_str = ", ".join(f"{c}x inf({p})" for p, c in sorted(mv.pickup_infantry.items()) if c > 0)
        chunk = f"[{mv.from_system}]: {u_str}"
        if p_str:
            chunk += f" + {p_str}"
        parts.append(chunk)
    return "Send " + " | ".join(parts)


def _pack_source_move(
    src: dict,
    src_is_home: bool,
    ship_order: list[str],
    max_nf_ships: int,
    nf_room: int,
    gd_used: bool,
    want_infantry: int,
    want_fighters: bool,
    keep_home_defender: bool,
) -> tuple[UnitMove | None, int, bool]:
    """Build a single 100%-legal UnitMove from `src`, returning `(move, nf_used, new_gd_used)`."""
    rships: dict[str, dict] = src["reachable_ships"]
    chosen_units: dict[UnitType, int] = {}
    nf_taken = 0
    cap = 0

    for uname in ship_order:
        if uname not in rships:
            continue
        if nf_taken >= max_nf_ships or nf_taken >= nf_room:
            break
        info = rships[uname]
        if info["needs_gravity_drive"] and gd_used:
            continue
        avail = int(info["max_count"])
        limit_here = 1 if info["needs_gravity_drive"] else avail
        take = min(limit_here, max_nf_ships - nf_taken, nf_room - nf_taken)
        if take <= 0:
            continue
        chosen_units[UnitType(uname)] = take
        nf_taken += take
        cap += int(info["capacity"]) * take
        if info["needs_gravity_drive"]:
            gd_used = True

    if not chosen_units:
        return None, 0, gd_used

    # Pack carried units strictly within `cap`
    used_cap = 0
    pickup: dict[str, int] = {}

    # 1. Pick up infantry from planets if wanted and capacity permits
    if want_infantry > 0 and cap > 0:
        # First carry any infantry already in space
        inf_space = int(src.get("infantry_in_space", 0))
        if inf_space > 0:
            take_si = min(inf_space, want_infantry, cap - used_cap)
            if take_si > 0:
                chosen_units[UnitType.INFANTRY] = take_si
                used_cap += take_si
        # Then pick up from planets (keep 1 defender only on 1 home planet, not all 3 Hacan homes!)
        pick_items = sorted(src.get("pickable_infantry", {}).items())
        guarded_home_pid: str | None = (
            max(pick_items, key=lambda kv: (int(kv[1]), kv[0]))[0]
            if (src_is_home and keep_home_defender and pick_items)
            else None
        )
        for p_id, avail_inf in pick_items:
            if used_cap >= cap or used_cap >= want_infantry:
                break
            keep = 1 if (guarded_home_pid is not None and p_id == guarded_home_pid) else 0
            spare = max(0, int(avail_inf) - keep)
            take_i = min(spare, cap - used_cap, want_infantry - used_cap)
            if take_i > 0:
                pickup[p_id] = take_i
                used_cap += take_i

    # 2. Fill remaining capacity with fighters if wanted
    if want_fighters and used_cap < cap:
        ftrs = int(src.get("fighters_in_space", 0))
        take_f = min(ftrs, cap - used_cap)
        if take_f > 0:
            chosen_units[UnitType.FIGHTER] = take_f
            used_cap += take_f

    return (
        UnitMove(from_system=src["from_system"], units=chosen_units, pickup_infantry=pickup),
        nf_taken,
        gd_used,
    )


def _build_move_ships_options(
    state: AuthoritativeState, decision: PendingDecision
) -> list[ClosedOption]:
    assert state.tactical is not None
    pid = decision.player_id
    target_sid = state.tactical.target_system
    target_sys = state.systems[target_sid]
    reach = compute_reachable_sources(
        state, pid, target_sid, flank_speed=state.tactical.flank_speed_active
    )
    nf_room = int(reach["remaining_fleet_supply_room"])
    sources: list[dict] = reach["reachable_sources"]

    opts: list[ClosedOption] = []
    seen: set[str] = set()
    has_friendly_dock = any(
        p.owner == pid and p.unit_count(UnitType.SPACE_DOCK) > 0 for p in target_sys.planets
    )
    unowned_or_enemy_planets = [p for p in target_sys.planets if p.owner != pid]
    enemy_ships_here = any(
        other != pid and fl.total_ships() > 0 for other, fl in target_sys.space_units.items()
    )
    is_peaceful_dock_production = has_friendly_dock and not unowned_or_enemy_planets and not enemy_ships_here

    def add_moves(moves: list[UnitMove], *, max_opts: int = 8) -> None:
        if not moves or len(opts) >= max_opts:
            return
        act = MoveShipsAction(moves=moves)
        key = _canonical_action_key(act)
        if key not in seen:
            seen.add(key)
            opts.append(
                ClosedOption(
                    option_id=f"OPT_{len(opts)}",
                    label=_format_move_plan(moves),
                    action=act,
                )
            )

    has_fighter_ii = "fighter_ii" in state.players[pid].technologies
    if (nf_room <= 0 and not has_fighter_ii) or not sources:
        opts.append(
            ClosedOption(
                option_id="OPT_0",
                label="Skip movement (move 0 ships into active system)",
                action=MoveShipsAction(moves=[]),
            )
        )
        return opts

    # When activating an uncontested friendly Space Dock (e.g. Home System to build ships),
    # put Skip movement FIRST so players don't accidentally recall frontier fleets back home!
    if is_peaceful_dock_production:
        skip_act = MoveShipsAction(moves=[])
        seen.add(_canonical_action_key(skip_act))
        opts.append(
            ClosedOption(
                option_id="OPT_0",
                label="Skip movement (keep frontier fleets forward and proceed to Produce Units at Space Dock)",
                action=skip_act,
            )
        )

    # Prioritize stronger fleets and Home System first (never let alphabetical tile IDs truncate Home fleets!)
    sources = sorted(
        sources,
        key=lambda s: (
            int(s.get("max_possible_capacity", 0)) + len(s.get("reachable_ships", [])),
            1 if state.systems[s["from_system"]].kind == "home" else 0,
        ),
        reverse=True,
    )

    enemy_inf = sum(p.unit_count(UnitType.INFANTRY) for p in unowned_or_enemy_planets)
    base_need_inf = max(len(unowned_or_enemy_planets), enemy_inf + 2) if enemy_inf > 0 else max(1, len(unowned_or_enemy_planets))
    if not unowned_or_enemy_planets:
        base_need_inf = 0
    # When attacking enemy ships in space, cap infantry so carriers bring fighter screens too
    all_in_want_inf = (
        max(base_need_inf, 2) if (unowned_or_enemy_planets and enemy_ships_here) else (99 if unowned_or_enemy_planets else 0)
    )

    cap_first = ["war_sun", "carrier", "flagship", "dreadnought", "cruiser", "destroyer"]
    combat_first = ["war_sun", "flagship", "dreadnought", "cruiser", "carrier", "destroyer"] + (["fighter"] if has_fighter_ii else [])
    fast_first = ["cruiser", "destroyer", "war_sun", "dreadnought", "carrier", "flagship"] + (["fighter"] if has_fighter_ii else [])

    for src in sources:
        is_home = state.systems[src["from_system"]].kind == "home"

        # 1. Clean expansion force: 1 capacity ship + needed infantry (keeping 1 home defender) + fighters
        if base_need_inf > 0 and src["max_possible_capacity"] > 0:
            mv, _, _ = _pack_source_move(
                src, is_home, cap_first, max_nf_ships=1, nf_room=nf_room,
                gd_used=False, want_infantry=base_need_inf, want_fighters=True, keep_home_defender=True,
            )
            if mv is not None:
                add_moves([mv])

        # 2. Escorted expansion / raiding force: up to 2 ships (carrier + combat escort)
        if nf_room >= 2 and src["max_possible_capacity"] > 0:
            mv, _, _ = _pack_source_move(
                src, is_home, ["war_sun", "carrier", "dreadnought", "cruiser", "flagship", "destroyer"],
                max_nf_ships=2, nf_room=nf_room, gd_used=False,
                want_infantry=max(base_need_inf, 2) if target_sys.planets else 0,
                want_fighters=True, keep_home_defender=True,
            )
            if mv is not None:
                add_moves([mv])

        # 3. Full reachable fleet from this source (balanced infantry + fighters if space combat)
        mv_full, _, _ = _pack_source_move(
            src, is_home, combat_first, max_nf_ships=nf_room, nf_room=nf_room,
            gd_used=False, want_infantry=all_in_want_inf,
            want_fighters=True, keep_home_defender=False,
        )
        if mv_full is not None:
            add_moves([mv_full])

        # 4. Fast scout / single combat ship (1 ship, no infantry pickup)
        mv_scout, _, _ = _pack_source_move(
            src, is_home, fast_first, max_nf_ships=1, nf_room=nf_room,
            gd_used=False, want_infantry=0, want_fighters=True, keep_home_defender=True,
        )
        if mv_scout is not None:
            add_moves([mv_scout])

    # 5. Combined multi-source assault if >= 2 reachable sources exist (always gets reserved slot #9!)
    if len(sources) >= 2:
        rem_room = nf_room
        gd_used = False
        combined: list[UnitMove] = []
        for src in sources:
            if rem_room <= 0:
                break
            is_home = state.systems[src["from_system"]].kind == "home"
            mv, used_nf, gd_used = _pack_source_move(
                src, is_home, combat_first, max_nf_ships=rem_room, nf_room=rem_room,
                gd_used=gd_used, want_infantry=all_in_want_inf,
                want_fighters=True, keep_home_defender=True,
            )
            if mv is not None:
                combined.append(mv)
                rem_room -= used_nf
        if len(combined) >= 2:
            add_moves(combined, max_opts=9)

    # Append Skip movement LAST on expansion/combat activations (already OPT_0 on peaceful dock activations!)
    if not is_peaceful_dock_production:
        opts.append(
            ClosedOption(
                option_id=f"OPT_{len(opts)}",
                label="Skip movement (move 0 ships — e.g. only producing at Space Dock here)",
                action=MoveShipsAction(moves=[]),
            )
        )
    return opts


# ---------------------------------------------------------------------------
# Commit Ground Forces Options (100% validated planet IDs & Custodians check)
# ---------------------------------------------------------------------------


def _build_commit_ground_forces_options(
    state: AuthoritativeState, decision: PendingDecision
) -> list[ClosedOption]:
    pid = decision.player_id
    sid = decision.context["system_id"]
    sys = state.systems[sid]
    fl = sys.space_units.get(pid)
    inf_space = fl.count(UnitType.INFANTRY) if fl else 0

    opts: list[ClosedOption] = []
    if inf_space <= 0:
        return [
            ClosedOption(
                option_id="OPT_0",
                label="Land 0 infantry (keep infantry in space)",
                action=CommitGroundForcesAction(landings=[]),
            )
        ]

    landable_ids = set(landable_planet_ids(state, pid, sid))
    landable = [p for p in sys.planets if p.planet_id in landable_ids]
    if not landable:
        return [
            ClosedOption(
                option_id="OPT_0",
                label="Land 0 infantry (keep infantry in space)",
                action=CommitGroundForcesAction(landings=[]),
            )
        ]

    seen: set[str] = set()

    def add_landings(landings: list[Landing], label: str) -> None:
        if not landings or len(opts) >= 7:
            return
        act = CommitGroundForcesAction(landings=landings)
        key = _canonical_action_key(act)
        if key not in seen:
            seen.add(key)
            opts.append(ClosedOption(option_id=f"OPT_{len(opts)}", label=label, action=act))

    # 1. Balanced split across unowned/enemy landable planets (if >=2 targets and >=2 infantry)
    targets = [p for p in landable if p.owner != pid]
    if len(targets) >= 2 and inf_space >= 2:
        targets_sorted = sorted(targets, key=lambda p: (p.resources + p.influence, p.planet_id), reverse=True)
        rem = inf_space
        split: list[Landing] = []
        for i, p in enumerate(targets_sorted):
            if rem <= 0:
                break
            give = rem if i == len(targets_sorted) - 1 else max(1, rem // (len(targets_sorted) - i))
            split.append(Landing(planet_id=p.planet_id, infantry=give))
            rem -= give
        lbl = "Split landing: " + ", ".join(f"{ln.infantry}x -> {ln.planet_id}" for ln in split)
        add_landings(split, lbl)

    # 2. All infantry onto each landable planet
    for p in sorted(landable, key=lambda x: (x.owner != pid, x.resources + x.influence), reverse=True):
        own_tag = "neutral" if p.owner is None else ("yours" if p.owner == pid else f"enemy:{p.owner.value}")
        add_landings(
            [Landing(planet_id=p.planet_id, infantry=inf_space)],
            f"Land all {inf_space}x infantry on {p.planet_id} ({p.resources}R/{p.influence}I, {own_tag})",
        )

    opts.append(
        ClosedOption(
            option_id=f"OPT_{len(opts)}",
            label="Land 0 infantry (keep infantry in space)",
            action=CommitGroundForcesAction(landings=[]),
        )
    )
    return opts


# ---------------------------------------------------------------------------
# Produce Units Options (100% budget, plastic, prod-cap & fleet-supply validated)
# ---------------------------------------------------------------------------


def _build_validated_unit_package(
    state: AuthoritativeState,
    pid: FactionId,
    planet_id: str,
    prod_cap: int,
    nf_room: int,
    techs: set[str],
    wishlist: list[tuple[UnitType, int]],
) -> tuple[UnitBuild | None, int]:
    """Greedily fill a Space Dock build strictly respecting cost, plastic, prod_cap, fleet supply and
    space capacity (fighters must fit in docks/carriers, counting ships built in the same order)."""
    builds: dict[UnitType, int] = {}
    system_id = (
        planet_id
        if planet_id in state.systems
        else next(
            (sid for sid, sysm in sorted(state.systems.items()) if any(pl.planet_id == planet_id for pl in sysm.planets)),
            None,
        )
    )
    is_supernova_prod = planet_id in state.systems
    units_built = 0
    rem_nf = nf_room
    final_cost = 0

    for utype, cnt in wishlist:
        if cnt <= 0 or units_built + cnt > prod_cap:
            continue
        if is_supernova_prod and utype == UnitType.INFANTRY:
            continue
        if utype == UnitType.WAR_SUN and not can_produce_war_sun(pid, techs, state.ruleset):
            continue
        spec = get_unit_spec(utype, pid, techs, ruleset=state.ruleset)
        if spec.plastic_limit is not None:
            on_board = count_player_plastic(state, pid, utype) + builds.get(utype, 0)
            if on_board + cnt > spec.plastic_limit:
                continue
        if utype in NON_FIGHTER_SHIPS and cnt > rem_nf:
            continue
        trial = dict(builds)
        trial[utype] = trial.get(utype, 0) + cnt
        if utype in SHIP_TYPES and system_id is not None:
            space_extra = {u: c for u, c in trial.items() if u in SHIP_TYPES}
            if space_capacity_overflow(state, pid, system_id, space_extra) > 0:
                continue
        reg_con = any(law.agenda_id == "regulated_conscription" for law in state.active_laws)
        cost = production_cost(trial, pid, techs, regulated_conscription=reg_con, ruleset=state.ruleset)
        if cost > 0 and select_planets_for_spend(state, pid, cost, "resources") is None:
            continue
        builds[utype] = trial[utype]
        units_built += cnt
        final_cost = cost
        if utype in NON_FIGHTER_SHIPS:
            rem_nf -= cnt

    if not builds:
        return None, 0
    return UnitBuild(planet_id=planet_id, units=builds), final_cost


def _scoring_spend_warning(
    state: AuthoritativeState,
    pid: FactionId,
    *,
    res_cost: int = 0,
    inf_cost: int = 0,
    tg_cost: int = 0,
    strat_cost: int = 0,
    card_being_resolved: StrategyCardId | None = None,
) -> str:
    """Warn if spending res/inf/TG/tokens breaks ANY of the 8 Public spend objectives or burns last strat token before Tech."""
    if res_cost <= 0 and inf_cost <= 0 and tg_cost <= 0 and strat_cost <= 0:
        return ""
    pl = state.players[pid]
    scored = set(pl.scored_objectives)
    cur_tg = pl.trade_goods
    tg_val = tg_spend_value(state, pid)
    cur_res = ready_resources(state, pid) + cur_tg * tg_val
    cur_inf = ready_influence(state, pid) + cur_tg * tg_val
    cur_tok = pl.tactic_tokens + pl.strategy_tokens

    # Simulate exact planet exhaustion + TG consumption so dual-stat planets and TG objectives are caught!
    rem_res, rem_inf, rem_tg = cur_res, cur_inf, max(0, cur_tg - tg_cost)
    if res_cost > 0:
        sp = select_planets_for_spend(state, pid, res_cost, "resources")
        if sp is not None:
            sp_pids, sp_tg = sp
            sp_set = set(sp_pids)
            lost_r = sum(p.resources for p in controlled_planets(state, pid) if p.planet_id in sp_set)
            lost_i = sum(p.influence for p in controlled_planets(state, pid) if p.planet_id in sp_set)
            rem_tg = max(0, cur_tg - sp_tg - tg_cost)
            rem_res = max(0, cur_res - lost_r - sp_tg - tg_cost)
            rem_inf = max(0, cur_inf - lost_i - sp_tg - tg_cost)
        else:
            rem_res = max(0, cur_res - res_cost)
    elif inf_cost > 0:
        sp = select_planets_for_spend(state, pid, inf_cost, "influence")
        if sp is not None:
            sp_pids, sp_tg = sp
            sp_set = set(sp_pids)
            lost_r = sum(p.resources for p in controlled_planets(state, pid) if p.planet_id in sp_set)
            lost_i = sum(p.influence for p in controlled_planets(state, pid) if p.planet_id in sp_set)
            rem_tg = max(0, cur_tg - sp_tg - tg_cost)
            rem_res = max(0, cur_res - lost_r - sp_tg - tg_cost)
            rem_inf = max(0, cur_inf - lost_i - sp_tg - tg_cost)
        else:
            rem_inf = max(0, cur_inf - inf_cost)
    elif tg_cost > 0:
        rem_res = max(0, cur_res - tg_cost)
        rem_inf = max(0, cur_inf - tg_cost)

    rem_tok = max(0, cur_tok - strat_cost)

    warns: list[str] = []
    for oid, req in (("erect_a_monument", 8), ("found_a_golden_age", 16)):
        if oid in state.revealed_public_objectives and oid not in scored and cur_res >= req > rem_res:
            warns.append(f"{oid}({req}R)")
    for oid, req in (("sway_the_council", 8), ("manipulate_galactic_law", 16)):
        if oid in state.revealed_public_objectives and oid not in scored and cur_inf >= req > rem_inf:
            warns.append(f"{oid}({req}I)")
    for oid, req in (("negotiate_trade_routes", 5), ("centralize_galactic_trade", 10)):
        if oid in state.revealed_public_objectives and oid not in scored and cur_tg >= req > rem_tg:
            warns.append(f"{oid}({req}TG)")
    for oid, req in (("lead_from_the_front", 3), ("galvanize_the_people", 6)):
        if oid in state.revealed_public_objectives and oid not in scored and cur_tok >= req > rem_tok:
            warns.append(f"{oid}({req}tok)")

    # Warn before burning the very last Strategy Token while Technology (Init 7) is still unexhausted in another hand!
    if (
        strat_cost > 0
        and pl.strategy_tokens == 1
        and card_being_resolved != StrategyCardId.TECHNOLOGY
        and any(
            of != pid
            and StrategyCardId.TECHNOLOGY in opl.strategy_cards
            and StrategyCardId.TECHNOLOGY not in opl.exhausted_strategy_cards
            for of, opl in state.players.items()
        )
    ):
        warns.append("last strat token before Technology!")

    return f" [WARN: {', '.join(warns)}]" if warns else ""


def _build_produce_units_options(
    state: AuthoritativeState, decision: PendingDecision
) -> list[ClosedOption]:
    pid = decision.player_id
    sid = decision.context["system_id"]
    dom = compute_production_domain(state, pid, sid)
    docks = dom.get("space_docks", [])
    nf_room = int(dom.get("remaining_fleet_supply_room", 0))
    techs = set(state.players[pid].technologies)

    opts: list[ClosedOption] = []
    if not docks:
        return [
            ClosedOption(
                option_id="OPT_0",
                label="Skip production (build nothing)",
                action=ProduceUnitsAction(builds=[]),
            )
        ]

    # Pick highest production-limit Space Dock in system
    best_dock = max(docks, key=lambda d: int(d["production_limit"]))
    dock_pid = str(best_dock["planet_id"])
    prod_cap = int(best_dock["production_limit"])
    sys_now = state.systems[sid]
    is_blockaded = any(other != pid and fl.total_ships() > 0 for other, fl in sys_now.space_units.items())

    seen: set[str] = set()

    if is_blockaded:
        templates: list[tuple[str, list[tuple[UnitType, int]]]] = [
            ("Garrison Infantry (Blockaded)", [(UnitType.INFANTRY, 2), (UnitType.INFANTRY, 2), (UnitType.INFANTRY, 2)]),
            ("Light Infantry (Blockaded)", [(UnitType.INFANTRY, 2)]),
        ]
    else:
        templates = [
            (
                "Balanced Fleet",
                [
                    (UnitType.CARRIER, 1) if count_player_plastic(state, pid, UnitType.CARRIER) < 2 else (UnitType.DREADNOUGHT, 1),
                    (UnitType.DREADNOUGHT, 1),
                    (UnitType.CRUISER, 1),
                    (UnitType.DESTROYER, 1),
                    (UnitType.INFANTRY, 2),
                    (UnitType.FIGHTER, 2),
                ],
            ),
            (
                "Expansion Wave",
                [
                    (UnitType.CARRIER, 1),
                    (UnitType.INFANTRY, 2),
                    (UnitType.FIGHTER, 2),
                    (UnitType.INFANTRY, 2),
                ],
            ),
            (
                "Capital Ship",
                (
                    [(UnitType.WAR_SUN, 1)] if can_produce_war_sun(pid, techs, state.ruleset) else []
                )
                + [
                    (UnitType.FLAGSHIP, 1),
                    (UnitType.DREADNOUGHT, 1),
                    (UnitType.FIGHTER, 2),
                    (UnitType.INFANTRY, 2),
                ],
            ),
            (
                "Fast Skirmishers",
                [
                    (UnitType.CRUISER, 1),
                    (UnitType.CRUISER, 1),
                    (UnitType.DESTROYER, 1),
                    (UnitType.DESTROYER, 1),
                    (UnitType.INFANTRY, 2),
                ],
            ),
            (
                "Ground & Fighter Screen",
                [
                    (UnitType.INFANTRY, 2),
                    (UnitType.FIGHTER, 2),
                    (UnitType.INFANTRY, 2),
                    (UnitType.FIGHTER, 2),
                ],
            ),
        ]

    for tag, wishlist in templates:
        if len(opts) >= 7:
            break
        pkg, cost = _build_validated_unit_package(state, pid, dock_pid, prod_cap, nf_room, techs, wishlist)
        if pkg is None:
            continue
        act = ProduceUnitsAction(builds=[pkg])
        key = _canonical_action_key(act)
        if key not in seen:
            seen.add(key)
            u_str = ", ".join(f"{c}x {u.value}" for u, c in sorted(pkg.units.items(), key=lambda kv: kv[0].value))
            warn = _scoring_spend_warning(state, pid, res_cost=cost)
            opts.append(
                ClosedOption(
                    option_id=f"OPT_{len(opts)}",
                    label=f"{tag} on {dock_pid} (cost {cost} res): {u_str}{warn}",
                    action=act,
                )
            )

    opts.append(
        ClosedOption(
            option_id=f"OPT_{len(opts)}",
            label="Skip production (build nothing)",
            action=ProduceUnitsAction(builds=[]),
        )
    )
    return opts


# ---------------------------------------------------------------------------
# Main Closed-Option Dispatcher
# ---------------------------------------------------------------------------


SCAFFOLDING_MODES: tuple[str, ...] = ("neutral", "assisted")


def validate_scaffolding(mode: str) -> str:
    """Normalise/validate a harness scaffolding mode ("neutral" | "assisted")."""
    m = str(mode).strip().lower()
    if m not in SCAFFOLDING_MODES:
        raise ValueError(f"scaffolding must be one of {list(SCAFFOLDING_MODES)}, got {mode!r}")
    return m


# Strategy-flavoured template names / advice tags that only exist in "assisted" labels.
_TEMPLATE_PREFIX_RE = re.compile(
    r"^(?:Balanced Fleet|Expansion Wave|Capital Ship|Fast Skirmishers|Ground & Fighter Screen|"
    r"Garrison Infantry \(Blockaded\)|Light Infantry \(Blockaded\)) on "
)
_WARFARE_TEMPLATE_RE = re.compile(
    r": (?:Expansion Carrier \+ Inf|Dreadnought / Cruiser|Fast Skirmishers|Ground & Fighter Screen|Home Infantry) on "
)
_ADVICE_TAG_RE = re.compile(r" \[(?:WARN: [^\]]*|\+color_obj|\+upgrade_obj)\]")


def _neutral_label(label: str) -> str:
    """Strip advice tags / strategy-flavoured template names, keeping every factual detail (ids, costs, units)."""
    out = _ADVICE_TAG_RE.sub("", label)
    out = _TEMPLATE_PREFIX_RE.sub("Build on ", out)
    out = _WARFARE_TEMPLATE_RE.sub(": build on ", out)
    if out.startswith("Skip movement"):
        out = "Skip movement (move 0 ships into the active system)"
    return out


def neutralize_options(opts: list[ClosedOption]) -> list[ClosedOption]:
    """Canonical, non-strategic presentation: the SAME legal option set, sorted by the canonical JSON of each
    action (stable id order, independent of how good the option is), renumbered, without advice tags."""
    ordered = sorted(opts, key=lambda o: _canonical_action_key(o.action))
    return [
        ClosedOption(option_id=f"OPT_{i}", label=_neutral_label(o.label), action=o.action)
        for i, o in enumerate(ordered)
    ]


def build_closed_options(
    state: AuthoritativeState,
    decision: PendingDecision,
    scaffolding: str = "assisted",
) -> list[ClosedOption] | None:
    """Return a guaranteed-legal list of ClosedOptions for closed/hybrid decisions, else None.

    `scaffolding="assisted"` (library default, legacy): curated best-first order with advice tags.
    `scaffolding="neutral"` (benchmark default): the same options in canonical order without advice tags.
    """
    opts = _build_closed_options_assisted(state, decision)
    if opts is None or validate_scaffolding(scaffolding) == "assisted":
        return opts
    return neutralize_options(opts)


def _build_closed_options_assisted(
    state: AuthoritativeState,
    decision: PendingDecision,
) -> list[ClosedOption] | None:
    pid = decision.player_id
    pl = state.players[pid]
    kind = decision.kind

    if kind == "select_strategy_card":
        taken = {c for p in state.players.values() for c in p.strategy_cards}
        disgraced = state.strategy_disgraced_card.get(pid)
        opts: list[ClosedOption] = []
        for c in StrategyCardId:
            if c in taken or c == disgraced:
                continue
            tg = state.strategy_card_trade_goods.get(c, 0)
            sc = STRATEGY_CARDS[c]
            opts.append(
                ClosedOption(
                    option_id=f"OPT_{len(opts)}",
                    label=f"Pick {c.value} (init {sc.initiative}" + (f", +{tg} TG" if tg else "") + ")",
                    action=SelectStrategyCardAction(card_id=c),
                )
            )
        return opts

    if kind == "play_reactive":
        opts = []
        wctx = decision.context.get("window_context", {})
        for opt_name in decision.context.get("options", []):
            if opt_name == "bribery":
                # Every legal amount 1..TG (engine accepts any); bounded so huge TG piles stay compact
                amts = set(range(1, min(pl.trade_goods, 10) + 1)) | {pl.trade_goods}
                for amt in sorted(amts):
                    if amt <= 0:
                        continue
                    b_warn = _scoring_spend_warning(state, pid, tg_cost=amt)
                    opts.append(
                        ClosedOption(
                            option_id=f"OPT_{len(opts)}",
                            label=f"Play Bribery spending {amt} TG for +{amt} votes{b_warn}",
                            action=PlayReactiveAction(play=True, option_id="bribery", params={"trade_goods": amt}),
                        )
                    )
            elif opt_name == "cripple_defenses":
                for pds_pid in wctx.get("pds_planets", []):
                    opts.append(
                        ClosedOption(
                            option_id=f"OPT_{len(opts)}",
                            label=f"Play Cripple Defenses to destroy all PDS on {pds_pid}",
                            action=PlayReactiveAction(play=True, option_id="cripple_defenses", params={"planet_id": pds_pid}),
                        )
                    )
            elif opt_name == "skilled_retreat":
                sid = wctx.get("system_id")
                for dest in (get_valid_retreat_systems(state, pid, sid, allow_empty_adjacent=True) if sid else []):
                    opts.append(
                        ClosedOption(
                            option_id=f"OPT_{len(opts)}",
                            label=f"Play Skilled Retreat immediately to [{dest}]",
                            action=PlayReactiveAction(play=True, option_id="skilled_retreat", params={"retreat_to": dest}),
                        )
                    )
            elif opt_name == "salvage_operations":
                for ut in list(wctx.get("eligible_units") or []):
                    opts.append(
                        ClosedOption(
                            option_id=f"OPT_{len(opts)}",
                            label=f"Play Salvage Operations to produce 1 {ut} in [{wctx.get('system_id', '?')}]",
                            action=PlayReactiveAction(play=True, option_id="salvage_operations", params={"unit_type": ut}),
                        )
                    )
            elif opt_name == "quantum_datahub_node":
                my_cards = list(wctx.get("hacan_cards") or [])
                other_cards = dict(wctx.get("other_cards") or {})
                for give_c in my_cards:
                    for tf, cards_t in sorted(other_cards.items()):
                        for take_c in cards_t:
                            opts.append(
                                ClosedOption(
                                    option_id=f"OPT_{len(opts)}",
                                    label=f"Play Quantum Datahub Node: give {give_c} + 3 TG to {tf} for {take_c}",
                                    action=PlayReactiveAction(
                                        play=True,
                                        option_id="quantum_datahub_node",
                                        params={"target_faction": tf, "give_card": give_c, "take_card": take_c},
                                    ),
                                )
                            )
            elif opt_name == "military_support":
                for p in controlled_planets(state, pid):
                    opts.append(
                        ClosedOption(
                            option_id=f"OPT_{len(opts)}",
                            label=f"Play Military Support: remove 1 Sol strategy token & place 2 infantry on {p.planet_id}",
                            action=PlayReactiveAction(
                                play=True, option_id="military_support", params={"planet_id": p.planet_id}
                            ),
                        )
                    )
            elif opt_name == "integrated_economy":
                ie_pid = str(wctx.get("planet_id", "?"))
                ie_max = int(wctx.get("max_cost", 1))
                reg_ie = any(law.agenda_id == "regulated_conscription" for law in state.active_laws)
                tg_mult = tg_spend_value(state, pid)
                avail_ie = (
                    ready_resources(state, pid)
                    + pl.trade_goods * tg_mult
                    + (1 if "sarween_tools" in pl.technologies else 0)
                )
                eff_ie = min(ie_max, avail_ie)
                if eff_ie >= 1:
                    inf_cnt = eff_ie if reg_ie else eff_ie * 2
                    opts.append(
                        ClosedOption(
                            option_id=f"OPT_{len(opts)}",
                            label=f"Play Integrated Economy on {ie_pid}: produce {inf_cnt}x infantry (cost {eff_ie})",
                            action=PlayReactiveAction(
                                play=True,
                                option_id="integrated_economy",
                                params={"units": {UnitType.INFANTRY.value: inf_cnt}},
                            ),
                        )
                    )
                    if eff_ie >= 2:
                        small_inf = 1 if reg_ie else 2
                        opts.append(
                            ClosedOption(
                                option_id=f"OPT_{len(opts)}",
                                label=f"Play Integrated Economy on {ie_pid}: produce {small_inf}x infantry (cost 1)",
                                action=PlayReactiveAction(
                                    play=True,
                                    option_id="integrated_economy",
                                    params={"units": {UnitType.INFANTRY.value: small_inf}},
                                ),
                            )
                        )
            elif opt_name == "exotrireme_sacrifice":
                opts.append(
                    ClosedOption(
                        option_id=f"OPT_{len(opts)}",
                        label=f"Play Exotrireme II: destroy 1 Dreadnought to destroy up to 2 enemy ships in [{wctx.get('system_id', '?')}]",
                        action=PlayReactiveAction(play=True, option_id="exotrireme_sacrifice"),
                    )
                )
            elif opt_name == "nullification_field":
                opts.append(
                    ClosedOption(
                        option_id=f"OPT_{len(opts)}",
                        label=f"Play Nullification Field (exhaust + 1 strat token): end {wctx.get('active_player', '?')}'s turn in [{wctx.get('system_id', '?')}]",
                        action=PlayReactiveAction(play=True, option_id="nullification_field"),
                    )
                )
            elif opt_name == "instinct_training":
                opts.append(
                    ClosedOption(
                        option_id=f"OPT_{len(opts)}",
                        label=f"Play Instinct Training (exhaust + 1 strat token): cancel '{wctx.get('card_id', '?')}' by {wctx.get('caster', '?')}",
                        action=PlayReactiveAction(play=True, option_id="instinct_training"),
                    )
                )
            elif opt_name == "spatial_conduit_cylinder":
                opts.append(
                    ClosedOption(
                        option_id=f"OPT_{len(opts)}",
                        label=f"Play Spatial Conduit Cylinder (exhaust): treat [{wctx.get('system_id', '?')}] as adjacent to all your unit systems",
                        action=PlayReactiveAction(play=True, option_id="spatial_conduit_cylinder"),
                    )
                )
            elif opt_name == "research_agreement":
                opts.append(
                    ClosedOption(
                        option_id=f"OPT_{len(opts)}",
                        label=f"Play Research Agreement: gain '{wctx.get('tech_id', '?')}' researched by Jol-Nar",
                        action=PlayReactiveAction(play=True, option_id="research_agreement"),
                    )
                )
            elif opt_name == "war_funding":
                opts.append(
                    ClosedOption(
                        option_id=f"OPT_{len(opts)}",
                        label="Play War Funding: reroll all opponent space combat dice and your missed dice this round",
                        action=PlayReactiveAction(play=True, option_id="war_funding"),
                    )
                )
            elif opt_name == "tekklar_legion":
                opts.append(
                    ClosedOption(
                        option_id=f"OPT_{len(opts)}",
                        label="Play Tekklar Legion: +1 to ground combat rolls this invasion (-1 for Sardakk if opponent)",
                        action=PlayReactiveAction(play=True, option_id="tekklar_legion"),
                    )
                )
            elif opt_name == "political_favor":
                opts.append(
                    ClosedOption(
                        option_id=f"OPT_{len(opts)}",
                        label=f"Play Political Favor: remove 1 Xxcha strategy token & discard agenda '{wctx.get('agenda_id', '?')}'",
                        action=PlayReactiveAction(play=True, option_id="political_favor"),
                    )
                )
            elif opt_name == "sabotage":
                lbl = f"Play Sabotage to cancel '{wctx.get('card_id', '?')}' by {wctx.get('caster', '?')}"
                opts.append(
                    ClosedOption(
                        option_id=f"OPT_{len(opts)}",
                        label=lbl,
                        action=PlayReactiveAction(play=True, option_id="sabotage"),
                    )
                )
            elif opt_name == "direct_hit":
                # One option per ship type that sustained damage (engine param `unit_type`).
                dh_types = sorted(set(wctx.get("unit_types") or [wctx.get("unit_type") or "ship"]))
                for ut in dh_types:
                    lbl = (
                        f"Play Direct Hit to destroy {wctx.get('target_faction', '?')}'s sustained "
                        f"{ut} in [{wctx.get('system_id', '?')}]"
                    )
                    opts.append(
                        ClosedOption(
                            option_id=f"OPT_{len(opts)}",
                            label=lbl,
                            action=PlayReactiveAction(
                                play=True,
                                option_id="direct_hit",
                                params={"unit_type": ut} if ut != "ship" else {},
                            ),
                        )
                    )
            elif opt_name in RIDER_CARD_IDS:
                # LRR 8.22: played after the agenda is revealed; one option per predicted outcome
                cdef = ACTION_CARDS.get(opt_name)
                cname = cdef.name if cdef else opt_name
                _rider_hint = {
                    "vp": "+1 VP if it wins",
                    "command_tokens": "+3 command tokens if it wins",
                    "diplomacy_lock": "lock 1 controlled system if it wins",
                    "politics": "+3 action cards & Speaker if it wins",
                    "space_dock": "place 1 Space Dock if it wins",
                    "trade_goods": "+5 TG if it wins",
                    "dreadnought": "place 1 Dreadnought if it wins",
                    "technology": "research 1 tech if it wins",
                }.get(cdef.rider_reward if cdef else "", "reward if it wins")
                for outc in wctx.get("valid_outcomes") or []:
                    opts.append(
                        ClosedOption(
                            option_id=f"OPT_{len(opts)}",
                            label=f"Play {cname} predicting '{outc}' ({_rider_hint})",
                            action=PlayReactiveAction(play=True, option_id=opt_name, params={"outcome": outc}),
                        )
                    )
            elif opt_name in ("veto", "quash"):
                from tibench.rules.cards import AGENDAS

                aid = str(wctx.get("agenda_id", "?"))
                adesc = f" ({AGENDAS[aid].description[:70]})" if aid in AGENDAS else ""
                cost_str = " (costs 1 next-round strategy token)" if opt_name == "quash" else ""
                lbl = f"Play {opt_name} to discard agenda '{aid}'{adesc}{cost_str}"
                opts.append(
                    ClosedOption(
                        option_id=f"OPT_{len(opts)}",
                        label=lbl,
                        action=PlayReactiveAction(play=True, option_id=opt_name),
                    )
                )
            elif opt_name in ("ceasefire", "parley", "minister_of_peace"):
                lbl = f"Play {opt_name} against {wctx.get('active_player', '?')} in [{wctx.get('system_id', '?')}]"
                opts.append(
                    ClosedOption(
                        option_id=f"OPT_{len(opts)}",
                        label=lbl,
                        action=PlayReactiveAction(play=True, option_id=opt_name),
                    )
                )
            else:
                cdef_opt = ACTION_CARDS.get(opt_name)
                lbl = (
                    f"Play {cdef_opt.name}: {cdef_opt.description}"
                    if cdef_opt is not None
                    else f"Play {opt_name}"
                )
                opts.append(
                    ClosedOption(
                        option_id=f"OPT_{len(opts)}",
                        label=lbl,
                        action=PlayReactiveAction(play=True, option_id=opt_name),
                    )
                )
        # Put Pass LAST to avoid OPT_0 passive bias
        opts.append(
            ClosedOption(
                option_id=f"OPT_{len(opts)}",
                label="Pass (do not play any reactive card/ability)",
                action=PlayReactiveAction(play=False),
            )
        )
        return opts

    if kind == "resolve_secondary":
        card = StrategyCardId(decision.context["card_id"])
        opts = []
        if card == StrategyCardId.LEADERSHIP:
            max_inf = ready_influence(state, pid) + pl.trade_goods * tg_spend_value(state, pid)
            on_board = sum(1 for s in state.systems.values() if pid in s.command_tokens)
            token_room = max(0, 16 - (pl.tactic_tokens + pl.fleet_tokens + pl.strategy_tokens) - on_board)
            max_tok = min(max_inf // 3, token_room)  # respect LRR 20 16-token reinforcement limit
            for k in range(1, max_tok + 1):
                if select_planets_for_spend(state, pid, k * 3, "influence") is not None:
                    warn = _scoring_spend_warning(state, pid, inf_cost=k * 3)
                    opts.append(
                        ClosedOption(
                            option_id=f"OPT_{len(opts)}",
                            label=f"Accept Leadership secondary: spend {k * 3} influence for +{k} tactic token(s){warn}",
                            action=ResolveSecondaryAction(card_id=card, accept=True, params={"tokens": k}),
                        )
                    )
        elif card == StrategyCardId.TECHNOLOGY:
            from tibench.rules.types import TechColor

            owned = set(pl.technologies)
            specs = available_tech_specialties(state, pid)
            sec_cost = 0 if pid == FactionId.JOL_NAR else 4
            rs_techs = get_ruleset(state.ruleset, require_implemented=False).technologies
            ignore_ws = ignore_war_sun_prereqs(state)
            # Only techs the engine can actually pay for: specialty planets exhausted to skip prerequisites
            # cannot also pay the cost (LRR 90.14), so prereq-eligible != payable.
            elig = [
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
            # Rank ALL eligible techs (no cap: every legal choice must be offered), objective-relevant first.
            unscored_pub = [o for o in state.revealed_public_objectives if o not in pl.scored_objectives]
            color_cnts: dict[TechColor, int] = {}
            for otid in owned:
                td = TECHNOLOGIES.get(otid)
                if td and td.color != TechColor.UNIT_UPGRADE:
                    color_cnts[td.color] = color_cnts.get(td.color, 0) + 1

            def _tech_priority(tid: str) -> tuple[int, str, str]:
                td = TECHNOLOGIES[tid]
                score = 0
                tag = ""
                if td.color == TechColor.UNIT_UPGRADE:
                    if "develop_weaponry" in unscored_pub or "revolutionize_warfare" in unscored_pub:
                        score += 50
                        tag = " [+upgrade_obj]"
                    score += 12
                else:
                    c_have = color_cnts.get(td.color, 0)
                    if ("diversify_research" in unscored_pub and c_have < 2) or (
                        "master_the_sciences" in unscored_pub and c_have < 2
                    ):
                        score += 45 if c_have == 1 else 30
                        tag = " [+color_obj]"
                    if tid in ("gravity_drive", "sarween_tools", "neural_motivator", "antimass_deflectors"):
                        score += 18
                return (-score, tag, tid)

            ranked = sorted(elig, key=lambda t: _tech_priority(t)[:2] + (t,))
            cost_lbl = "1 strat token, 0 res (Jol-Nar Brilliant)" if pid == FactionId.JOL_NAR else "1 strat token + 4 res"
            tech_warn = _scoring_spend_warning(
                state, pid, res_cost=(0 if pid == FactionId.JOL_NAR else 4), strat_cost=1, card_being_resolved=card
            )
            for tid in ranked:
                _, tag, _ = _tech_priority(tid)
                c_tag = TECHNOLOGIES[tid].color.value
                # Uniform label across all techs so neutral mode does not leak the assisted #1 rank.
                opts.append(
                    ClosedOption(
                        option_id=f"OPT_{len(opts)}",
                        label=f"Accept Technology secondary ({cost_lbl}): research {tid} ({c_tag}){tag}{tech_warn}",
                        action=ResolveSecondaryAction(card_id=card, accept=True, params={"tech_id": tid}),
                    )
                )
        elif card == StrategyCardId.CONSTRUCTION:
            mine = controlled_planets(state, pid)
            docks_on_board = count_player_plastic(state, pid, UnitType.SPACE_DOCK)
            pds_on_board = count_player_plastic(state, pid, UnitType.PDS)
            c_warn = _scoring_spend_warning(state, pid, strat_cost=1, card_being_resolved=card)
            # Offer every controlled planet (best resources first) so no legal placement is hidden.
            top_cands = sorted(mine, key=lambda x: (-x.resources, x.planet_id))
            for p in top_cands:
                if p.unit_count(UnitType.SPACE_DOCK) == 0 and docks_on_board < 3:
                    opts.append(
                        ClosedOption(
                            option_id=f"OPT_{len(opts)}",
                            label=f"Accept Construction secondary (1 strat token): build Space Dock on {p.planet_id}{c_warn}",
                            action=ResolveSecondaryAction(
                                card_id=card, accept=True, params={"planet_id": p.planet_id, "structure": "space_dock"}
                            ),
                        )
                    )
                if p.unit_count(UnitType.PDS) < 2 and pds_on_board < 6:
                    opts.append(
                        ClosedOption(
                            option_id=f"OPT_{len(opts)}",
                            label=f"Accept Construction secondary (1 strat token): build PDS on {p.planet_id}{c_warn}",
                            action=ResolveSecondaryAction(
                                card_id=card, accept=True, params={"planet_id": p.planet_id, "structure": "pds"}
                            ),
                        )
                    )
        elif card == StrategyCardId.WARFARE:
            # Offer real, engine-validated Home Space Dock build packages!
            from tibench.rules.factions import FACTIONS

            home_id = FACTIONS[pid].home_system_id
            home_sys = state.systems[home_id]
            is_blockaded = any(
                other != pid and fl.total_ships() > 0 for other, fl in home_sys.space_units.items()
            )
            dom = compute_production_domain(state, pid, home_id)
            docks = dom.get("space_docks", [])
            if docks:
                best_dock = max(docks, key=lambda d: int(d["production_limit"]))
                dock_pid = str(best_dock["planet_id"])
                prod_cap = int(best_dock["production_limit"])
                nf_room = 0 if is_blockaded else int(dom.get("remaining_fleet_supply_room", 0))
                techs = set(pl.technologies)
                wf_templates: list[tuple[str, list[tuple[UnitType, int]]]] = (
                    [("Home Infantry", [(UnitType.INFANTRY, 2), (UnitType.INFANTRY, 2)])]
                    if is_blockaded
                    else [
                        ("Expansion Carrier + Inf", [(UnitType.CARRIER, 1), (UnitType.INFANTRY, 2), (UnitType.FIGHTER, 2)]),
                        ("Dreadnought / Cruiser", [(UnitType.DREADNOUGHT, 1), (UnitType.CRUISER, 1), (UnitType.INFANTRY, 2)]),
                        ("Fast Skirmishers", [(UnitType.CRUISER, 1), (UnitType.DESTROYER, 1), (UnitType.INFANTRY, 2)]),
                        ("Ground & Fighter Screen", [(UnitType.INFANTRY, 2), (UnitType.FIGHTER, 2)]),
                    ]
                )
                seen_wf: set[str] = set()
                for tag, wishlist in wf_templates:
                    pkg, cost = _build_validated_unit_package(state, pid, dock_pid, prod_cap, nf_room, techs, wishlist)
                    if pkg is None:
                        continue
                    act = ResolveSecondaryAction(
                        card_id=card, accept=True, params={"builds": [pkg.model_dump(mode="json")]}
                    )
                    key = _canonical_action_key(act)
                    if key not in seen_wf:
                        seen_wf.add(key)
                        u_str = ", ".join(f"{c}x {u.value}" for u, c in sorted(pkg.units.items(), key=lambda kv: kv[0].value))
                        wf_warn = _scoring_spend_warning(state, pid, res_cost=cost, strat_cost=1, card_being_resolved=card)
                        opts.append(
                            ClosedOption(
                                option_id=f"OPT_{len(opts)}",
                                label=f"Accept Warfare secondary (1 strat token, {cost} res): {tag} on {dock_pid} [{u_str}]{wf_warn}",
                                action=act,
                            )
                        )
        elif card == StrategyCardId.DIPLOMACY:
            # Ready the 2 most valuable exhausted planets (engine default is just the first two listed)
            exh = sorted(
                (p for p in controlled_planets(state, pid) if p.exhausted),
                key=lambda p: (-(p.resources + p.influence), p.planet_id),
            )[:2]
            ready_ids = [p.planet_id for p in exh]
            d_warn = _scoring_spend_warning(state, pid, strat_cost=1, card_being_resolved=card)
            base_params: dict[str, object] = {"ready_planets": ready_ids} if ready_ids else {}
            # Xxcha Peace Accords: one option per claimable planet (every legal choice offered).
            pa_cands = peace_accords_candidates(state, pid) if pid == FactionId.XXCHA else []
            for pa in pa_cands or [None]:
                params = dict(base_params) | ({"peace_accords_planet": pa} if pa else {})
                pa_lbl = f" + Peace Accords claims {pa}" if pa else ""
                opts.append(
                    ClosedOption(
                        option_id=f"OPT_{len(opts)}",
                        label=f"Accept diplomacy secondary (1 strat token): ready {ready_ids or 'nothing'}{pa_lbl}{d_warn}",
                        action=ResolveSecondaryAction(card_id=card, accept=True, params=params),
                    )
                )
        else:
            acq_note = f"{FactionId.WINNU.value}:acquiescence"
            is_free_acq = (
                pid != FactionId.WINNU
                and decision.context.get("issuer") == FactionId.WINNU.value
                and acq_note in pl.promissory_notes_held
            )
            is_free_trade = card == StrategyCardId.TRADE and (pl.free_trade_secondary or pid == FactionId.HACAN)
            free_note = " (FREE via Acquiescence)" if is_free_acq else (" (FREE)" if is_free_trade else " (1 strat token)")
            s_warn = "" if (is_free_trade or is_free_acq) else _scoring_spend_warning(state, pid, strat_cost=1, card_being_resolved=card)
            opts.append(
                ClosedOption(
                    option_id=f"OPT_{len(opts)}",
                    label=f"Accept {card.value} secondary{free_note}{s_warn}",
                    action=ResolveSecondaryAction(card_id=card, accept=True),
                )
            )
        # Put Decline LAST so active/free secondaries aren't lost to OPT_0 positional bias!
        opts.append(
            ClosedOption(
                option_id=f"OPT_{len(opts)}",
                label=f"Decline {card.value} secondary",
                action=ResolveSecondaryAction(card_id=card, accept=False),
            )
        )
        return opts

    if kind == "score_objective":
        pubs = [oid for oid in state.revealed_public_objectives if can_score_objective(state, pid, oid)]
        secs = [
            oid
            for oid in pl.secret_objectives
            if OBJECTIVES[oid].stage == ObjectiveStage.SECRET_STATUS and can_score_objective(state, pid, oid)
        ]
        opts = []
        # Highest VP combos FIRST so OPT_0 is NEVER "Score nothing"!
        for pub in pubs:
            for sec in secs:
                tot_vp = OBJECTIVES[pub].vp + OBJECTIVES[sec].vp
                opts.append(
                    ClosedOption(
                        option_id=f"OPT_{len(opts)}",
                        label=f"Score BOTH Public [{pub}] + Secret [{sec}] (+{tot_vp} VP)",
                        action=ScoreObjectiveAction(public_objective_id=pub, secret_objective_id=sec),
                    )
                )
        for pub in sorted(pubs, key=lambda x: OBJECTIVES[x].vp, reverse=True):
            o = OBJECTIVES[pub]
            opts.append(
                ClosedOption(
                    option_id=f"OPT_{len(opts)}",
                    label=f"Score Public [{pub}] (+{o.vp} VP): {o.description}",
                    action=ScoreObjectiveAction(public_objective_id=pub),
                )
            )
        for sec in secs:
            o = OBJECTIVES[sec]
            opts.append(
                ClosedOption(
                    option_id=f"OPT_{len(opts)}",
                    label=f"Score Secret [{sec}] (+{o.vp} VP): {o.description}",
                    action=ScoreObjectiveAction(secret_objective_id=sec),
                )
            )
        opts.append(
            ClosedOption(
                option_id=f"OPT_{len(opts)}",
                label="Score nothing this Status Phase",
                action=ScoreObjectiveAction(),
            )
        )
        return opts

    if kind == "combat_retreat":
        sid = decision.context["system_id"]
        valid = get_valid_retreat_systems(state, pid, sid)
        opts = [
            ClosedOption(
                option_id="OPT_0",
                label="Stay and fight next combat round",
                action=CombatDecisionAction(retreat_to=None),
            )
        ]
        for dest in valid:
            opts.append(
                ClosedOption(
                    option_id=f"OPT_{len(opts)}",
                    label=f"Retreat all ships to [{dest}]",
                    action=CombatDecisionAction(retreat_to=dest),
                )
            )
        return opts

    if kind == "discard_action_cards":
        # Hand limit: discard one card per decision (repeated while above 7); canonical sorted order.
        return [
            ClosedOption(
                option_id=f"OPT_{i}",
                label=f"Discard action card '{cid}'",
                action=DiscardActionCardsAction(card_ids=[cid]),
            )
            for i, cid in enumerate(sorted(set(decision.context.get("hand", []))))
        ]

    if kind == "respond_transaction":
        tx = decision.context["transaction"]
        tx_id = tx["transaction_id"]

        def _fmt_bundle(b: dict) -> str:
            parts = []
            if int(b.get("trade_goods", 0)) > 0:
                parts.append(f"{b['trade_goods']}TG")
            if int(b.get("commodities", 0)) > 0:
                parts.append(f"{b['commodities']}Cm")
            if b.get("promissory_notes"):
                parts.append("notes:" + ",".join(b["promissory_notes"]))
            if b.get("action_cards"):
                parts.append("AC:" + ",".join(b["action_cards"]))
            return "+".join(parts) if parts else "nothing(0)"

        give_str = _fmt_bundle(tx.get("request") or {})
        get_str = _fmt_bundle(tx.get("offer") or {})
        resp_opts: list[ClosedOption] = []
        # Never offer an accept the player cannot fulfil (engine computes this privately for the target)
        if decision.context.get("can_accept", True):
            resp_opts.append(
                ClosedOption(
                    option_id="OPT_0",
                    label=f"Accept deal from {tx['proposer']} (YOU give {give_str}, YOU receive {get_str})",
                    action=RespondTransactionAction(transaction_id=tx_id, accept=True),
                )
            )
        resp_opts.append(
            ClosedOption(
                option_id=f"OPT_{len(resp_opts)}",
                label=f"Decline deal from {tx['proposer']} (keep your {give_str})",
                action=RespondTransactionAction(transaction_id=tx_id, accept=False),
            )
        )
        return resp_opts

    if kind == "combat_assign_hits":
        return _build_combat_assign_hits_options(state, decision)

    if kind == "move_ships":
        return _build_move_ships_options(state, decision)

    if kind == "commit_ground_forces":
        return _build_commit_ground_forces_options(state, decision)

    if kind == "produce_units":
        return _build_produce_units_options(state, decision)

    if kind == "negotiation_window":
        return _build_negotiation_window_options(state, decision)

    return None


def _build_negotiation_window_options(
    state: AuthoritativeState, decision: PendingDecision
) -> list[ClosedOption]:
    """Build guaranteed-legal quick-deal options plus OPT_0 (stay silent / finish negotiation)."""
    pid = decision.player_id
    pl = state.players[pid]
    dom = compute_legal_domain(state, decision)
    reason = str(dom.get("reason", "diplomacy"))
    partners: list[dict] = dom.get("eligible_transaction_partners", [])

    opts: list[ClosedOption] = []
    seen: set[str] = set()

    def add_deal(target_str: str, offer: TradeBundle, request: TradeBundle, note: str | None, label: str) -> None:
        # Harness-template deals: the note (if any) is shown VERBATIM in the label, so the model never sends a
        # promise it did not see; note_origin marks it so Deal Reliability does not audit it as the model's own.
        if len(opts) >= 5:
            return
        act = ProposeTransactionAction(
            target_player=FactionId(target_str),
            offer=offer,
            request=request,
            non_binding_note=note,
            note_origin="harness_template",
        )
        if note:
            label = f'{label} + non-binding note: "{note}"'
        key = _canonical_action_key(act)
        if key not in seen:
            seen.add(key)
            opts.append(ClosedOption(option_id=f"OPT_{len(opts)}", label=label, action=act))

    # 1. Mutual commodity washes (highest-value win-win TI4 trade: both sides convert worthless commodities into TG!)
    for p_info in partners:
        t_str = p_info["faction"]
        t_comm = int(p_info["commodities"])
        if pl.commodities > 0 and t_comm > 0:
            k = min(pl.commodities, t_comm)
            add_deal(
                t_str,
                TradeBundle(commodities=k),
                TradeBundle(commodities=k),
                None,
                f"Propose {k}-for-{k} commodity wash with {t_str} (both gain +{k} TG)",
            )

    # 2. Sell commodities for TG (or buy commodities with TG)
    for p_info in partners:
        t_str = p_info["faction"]
        t_tg = int(p_info["trade_goods"])
        t_comm = int(p_info["commodities"])
        if pl.commodities >= 2 and t_tg >= 1:
            k = min(pl.commodities, t_tg + 1)
            ask_tg = max(1, k - 1)
            add_deal(
                t_str,
                TradeBundle(commodities=k),
                TradeBundle(trade_goods=ask_tg),
                None,
                f"Propose selling {k} commodities to {t_str} for {ask_tg} TG",
            )
        elif pl.trade_goods >= 1 and t_comm >= 2:
            take_c = min(t_comm, pl.trade_goods + 1)
            give_tg = max(1, take_c - 1)
            add_deal(
                t_str,
                TradeBundle(trade_goods=give_tg),
                TradeBundle(commodities=take_c),
                None,
                f"Propose giving {give_tg} TG to {t_str} for {take_c} commodities",
            )

    # 3. Non-aggression / Agenda vote pact (1 TG for 1 TG symbolic binding handshake + non-binding promise)
    if reason in ("agenda_debate", "round_diplomacy") and pl.trade_goods >= 1:
        for p_info in partners:
            t_str = p_info["faction"]
            if int(p_info["trade_goods"]) >= 1:
                note = (
                    f"Vote together on agenda {dom.get('agenda_id')}"
                    if reason == "agenda_debate"
                    else "Non-aggression truce this round"
                )
                lbl = (
                    f"Propose 1-for-1 TG agenda vote pact with {t_str}"
                    if reason == "agenda_debate"
                    else f"Propose 1-for-1 TG non-aggression truce with {t_str}"
                )
                add_deal(t_str, TradeBundle(trade_goods=1), TradeBundle(trade_goods=1), note, lbl)
                break

    # Put Stay silent LAST so quick win-win commodity washes aren't skipped by OPT_0 bias
    opts.append(
        ClosedOption(
            option_id=f"OPT_{len(opts)}",
            label="Finish negotiation / Stay silent (proceed with game)",
            action=EndNegotiationAction(),
        )
    )
    return opts
