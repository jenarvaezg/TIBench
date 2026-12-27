"""Deterministic combat resolution helpers (Space Cannon, AFB, Bombardment, Space & Ground)."""

from __future__ import annotations

import random
from typing import Any

from tibench.engine.map_gen import get_adjacent_systems
from tibench.engine.models import AuthoritativeState, HitAssignment, SpaceFleet
from tibench.rules.types import (
    NON_FIGHTER_SHIPS,
    SHIP_TYPES,
    AnomalyType,
    FactionId,
    PlanetTrait,
    UnitType,
)
from tibench.rules.units import UnitSpec, get_unit_spec


def _publicize_weapon_schematics_active(state: AuthoritativeState) -> bool:
    return any(law.agenda_id == "publicize_weapon_schematics" for law in state.active_laws)


def _unit_spec(
    state: AuthoritativeState,
    unit_type: UnitType,
    faction: FactionId,
    techs: set[str] | frozenset[str],
) -> UnitSpec:
    return get_unit_spec(
        unit_type,
        faction,
        techs,
        ruleset=state.ruleset,
        publicize_weapon_schematics=_publicize_weapon_schematics_active(state),
    )


def attacker_ignores_planetary_shield(
    state: AuthoritativeState,
    attacker: FactionId,
    system_id: str,
) -> bool:
    """Return True if attacker has a unit in `system_id` that removes Planetary Shield (e.g. War Sun)."""
    fleet = state.systems[system_id].space_units.get(attacker)
    if fleet is None:
        return False
    techs = set(state.players[attacker].technologies)
    for utype, cnt in fleet.units.items():
        if cnt > 0 and _unit_spec(state, utype, attacker, techs).ignores_planetary_shield:
            return True
    return False


def combat_roll_modifier(
    state: AuthoritativeState,
    faction: FactionId,
    system_id: str,
    is_defender: bool,
    morale_boost: bool = False,
    is_space: bool = True,
) -> int:
    """Return additive modifier applied to d10 roll (positive helps attacker/defender hit)."""
    mod = 0
    if faction == FactionId.SARDAKK:
        mod += 1
    elif faction == FactionId.JOL_NAR:
        mod -= 1
    if is_space and is_defender and state.systems[system_id].anomaly == AnomalyType.NEBULA:
        mod += 1
    if morale_boost:
        mod += 1
    return mod


def is_sustain_blocked(state: AuthoritativeState, faction: FactionId, system_id: str) -> bool:
    """Mentak Flagship Fourth Moon: other players' ships in this system cannot use Sustain Damage."""
    if faction == FactionId.MENTAK:
        return False
    sys = state.systems.get(system_id)
    if sys is None:
        return False
    m_fl = sys.space_units.get(FactionId.MENTAK)
    return bool(m_fl is not None and m_fl.count(UnitType.FLAGSHIP) > 0)


def roll_mentak_ambush(
    rng: random.Random,
    state: AuthoritativeState,
    system_id: str,
) -> tuple[list[dict[str, Any]], int]:
    """Mentak Ambush: roll 1 die for up to 2 Cruisers or Destroyers (Cruisers first, better combat value)."""
    fleet = state.systems[system_id].space_units.get(FactionId.MENTAK)
    if fleet is None:
        return [], 0
    techs = set(state.players[FactionId.MENTAK].technologies)
    chosen: list[UnitType] = []
    for utype in (UnitType.CRUISER, UnitType.DESTROYER):
        cnt = fleet.count(utype)
        while cnt > 0 and len(chosen) < 2:
            chosen.append(utype)
            cnt -= 1
    if not chosen:
        return [], 0
    rolls: list[dict[str, Any]] = []
    hits = 0
    for utype in chosen:
        spec = _unit_spec(state, utype, FactionId.MENTAK, techs)
        assert spec.combat is not None
        r = rng.randint(1, 10)
        hit = r >= spec.combat
        if hit:
            hits += 1
        rolls.append({"unit": utype.value, "roll": r, "target": spec.combat, "hit": hit})
    return rolls, hits


def roll_space_combat_side(
    rng: random.Random,
    state: AuthoritativeState,
    faction: FactionId,
    system_id: str,
    is_defender: bool,
    morale_boost: bool = False,
    barony_reroll: bool = False,
    hacan_flagship_bonus: int = 0,
    opponent: FactionId | None = None,
    *,
    war_funding_self: bool = False,
    war_funding_opponent: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Roll combat dice for all ships of `faction` in `system_id`.

    `hacan_flagship_bonus` is the Wrath of Kenara trade-good budget: after a Hacan die misses, if +1 would
    turn it into a hit, 1 TG of the budget is spent to apply +1 to that die (SPEC: +1 per roll, 1 TG each).
    Rolls improved this way carry `"kenara": true` (the caller deducts 1 TG per such roll)."""
    fleet = state.systems[system_id].space_units.get(faction)
    if fleet is None:
        return [], 0
    techs = set(state.players[faction].technologies)
    mod = combat_roll_modifier(state, faction, system_id, is_defender, morale_boost, is_space=True)
    kenara_budget = (
        int(hacan_flagship_bonus) if faction == FactionId.HACAN and fleet.count(UnitType.FLAGSHIP) > 0 else 0
    )

    # Winnu Flagship Salai Sai Corian rolls dice equal to opponent's non-fighter ships in the system
    opp_nf_ships = 0
    if faction == FactionId.WINNU and fleet.count(UnitType.FLAGSHIP) > 0:
        if opponent is not None:
            opp_fl = state.systems[system_id].space_units.get(opponent)
            opp_nf_ships = opp_fl.total_non_fighter_ships() if opp_fl else 0
        else:
            opp_nf_ships = sum(
                ofl.total_non_fighter_ships()
                for of, ofl in state.systems[system_id].space_units.items()
                if of != faction
            )

    rolls: list[dict[str, Any]] = []
    hits = 0
    has_sardakk_fs = faction == FactionId.SARDAKK and fleet.count(UnitType.FLAGSHIP) > 0
    for utype in sorted(fleet.units.keys(), key=lambda u: u.value):
        if utype not in SHIP_TYPES:
            continue
        count = fleet.count(utype)
        if count <= 0:
            continue
        spec = _unit_spec(state, utype, faction, techs)
        if spec.combat is None:
            continue
        # Sardakk Flagship C'Morran N'orr gives +1 to OTHER ships in space combat (not itself)
        unit_mod = mod + (1 if has_sardakk_fs and utype != UnitType.FLAGSHIP else 0)
        dice_count = (
            opp_nf_ships
            if (faction == FactionId.WINNU and utype == UnitType.FLAGSHIP)
            else count * spec.combat_dice
        )
        for _ in range(dice_count):
            r = rng.randint(1, 10)
            hit = (r + unit_mod) >= spec.combat
            rerolled = False
            if not hit and (barony_reroll or war_funding_self):
                r = rng.randint(1, 10)
                hit = (r + unit_mod) >= spec.combat
                rerolled = True
            elif hit and war_funding_opponent:
                # Opponent played War Funding -> rerolls all of this side's dice (when it hurts them, i.e. hits)
                r = rng.randint(1, 10)
                hit = (r + unit_mod) >= spec.combat
                rerolled = True
            kenara = False
            if not hit and kenara_budget > 0 and (r + unit_mod + 1) >= spec.combat:
                hit = True
                kenara = True
                kenara_budget -= 1
            extra_hits = 0
            # Jol-Nar Flagship J.N.S. Hylarim: natural 9 or 10 produces 2 additional hits
            if faction == FactionId.JOL_NAR and utype == UnitType.FLAGSHIP and r >= 9:
                extra_hits = 2
            if hit:
                hits += 1 + extra_hits
            rolls.append(
                {
                    "unit": utype.value,
                    "roll": r,
                    "target": spec.combat,
                    "mod": unit_mod,
                    "hit": hit,
                    "extra_hits": extra_hits,
                    "rerolled": rerolled,
                    **({"kenara": True} if kenara else {}),
                }
            )
    return rolls, hits


def roll_afb_side(
    rng: random.Random,
    state: AuthoritativeState,
    faction: FactionId,
    system_id: str,
) -> tuple[list[dict[str, Any]], int]:
    """Roll Anti-Fighter Barrage dice for Destroyers."""
    fleet = state.systems[system_id].space_units.get(faction)
    if fleet is None:
        return [], 0
    techs = set(state.players[faction].technologies)
    rolls: list[dict[str, Any]] = []
    hits = 0
    for utype, count in sorted(fleet.units.items(), key=lambda kv: kv[0].value):
        if count <= 0:
            continue
        spec = _unit_spec(state, utype, faction, techs)
        if spec.afb_value is None or spec.afb_dice <= 0:
            continue
        for _ in range(count * spec.afb_dice):
            r = rng.randint(1, 10)
            hit = r >= spec.afb_value
            if hit:
                hits += 1
            rolls.append({"unit": utype.value, "roll": r, "target": spec.afb_value, "hit": hit})
    return rolls, hits


def roll_space_cannon_against(
    rng: random.Random,
    state: AuthoritativeState,
    shooter: FactionId,
    target_faction: FactionId,
    target_system_id: str,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Roll Space Cannon Offense from `shooter` against `target_faction` in `target_system_id`.

    Returns (rolls, hits, graviton_non_fighter_only).
    """
    shooter_techs = set(state.players[shooter].technologies)
    target_techs = set(state.players[target_faction].technologies)
    mod = -1 if "antimass_deflectors" in target_techs else 0

    dice_specs: list[tuple[UnitType, int, int]] = []  # (unit, target_val, dice)
    adj_systems = set(get_adjacent_systems(state, target_system_id, include_wormholes=True))

    for sid, sys in state.systems.items():
        in_target = sid == target_system_id
        in_adj = sid in adj_systems
        if not in_target and not in_adj:
            continue
        # PDS on planets
        for p in sys.planets:
            if p.owner == shooter and p.unit_count(UnitType.PDS) > 0:
                spec = _unit_spec(state, UnitType.PDS, shooter, shooter_techs)
                if spec.space_cannon_value is not None and (in_target or spec.space_cannon_range >= 1):
                    dice_specs.append(
                        (UnitType.PDS, spec.space_cannon_value, p.unit_count(UnitType.PDS) * spec.space_cannon_dice)
                    )
        # Xxcha Flagship Space Cannon
        fleet = sys.space_units.get(shooter)
        if fleet and fleet.count(UnitType.FLAGSHIP) > 0:
            spec = _unit_spec(state, UnitType.FLAGSHIP, shooter, shooter_techs)
            if spec.space_cannon_value is not None and (in_target or spec.space_cannon_range >= 1):
                dice_specs.append(
                    (UnitType.FLAGSHIP, spec.space_cannon_value, fleet.count(UnitType.FLAGSHIP) * spec.space_cannon_dice)
                )

    if not dice_specs:
        return [], 0, False

    # Plasma Scoring adds +1 die using best Space Cannon value
    if "plasma_scoring" in shooter_techs:
        best_val = min(v for _, v, _ in dice_specs)
        dice_specs.append((UnitType.PDS, best_val, 1))

    rolls: list[dict[str, Any]] = []
    hits = 0
    for utype, target_val, count in dice_specs:
        for _ in range(count):
            r = rng.randint(1, 10)
            hit = (r + mod) >= target_val
            if hit:
                hits += 1
            rolls.append({"unit": utype.value, "roll": r, "target": target_val, "mod": mod, "hit": hit})

    non_fighter_only = "graviton_laser_system" in shooter_techs
    return rolls, hits, non_fighter_only


def roll_space_cannon_defense(
    rng: random.Random,
    state: AuthoritativeState,
    defender: FactionId,
    attacker: FactionId,
    system_id: str,
    planet_id: str,
) -> tuple[list[dict[str, Any]], int]:
    """Roll Space Cannon Defense from defending PDS on `planet_id` against invading infantry."""
    planet = state.systems[system_id].get_planet(planet_id)
    if planet is None or planet.owner != defender:
        return [], 0
    pds_cnt = planet.unit_count(UnitType.PDS)
    if pds_cnt <= 0:
        return [], 0

    def_techs = set(state.players[defender].technologies)
    att_techs = set(state.players[attacker].technologies)
    spec = _unit_spec(state, UnitType.PDS, defender, def_techs)
    if spec.space_cannon_value is None or spec.space_cannon_dice <= 0:
        return [], 0

    mod = -1 if "antimass_deflectors" in att_techs else 0
    total_dice = pds_cnt * spec.space_cannon_dice + (1 if "plasma_scoring" in def_techs else 0)
    rolls: list[dict[str, Any]] = []
    hits = 0
    for _ in range(total_dice):
        r = rng.randint(1, 10)
        hit = (r + mod) >= spec.space_cannon_value
        if hit:
            hits += 1
        rolls.append(
            {"unit": UnitType.PDS.value, "roll": r, "target": spec.space_cannon_value, "mod": mod, "hit": hit}
        )
    return rolls, hits


def roll_bombardment(
    rng: random.Random,
    state: AuthoritativeState,
    attacker: FactionId,
    system_id: str,
    planet_id: str,
    units: dict[UnitType, int] | None = None,
    plasma_die: bool = True,
    *,
    ignore_planetary_shield: bool = False,
    modifier: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Roll Bombardment dice against `planet_id` if no Planetary Shield blocks it.

    LRR 15.1: each unit bombards only one planet. `units` restricts the bombarding units to the ones
    allocated to this planet (default: the whole fleet); `plasma_die` adds Plasma Scoring's extra die
    (granted once per bombardment, to one planet)."""
    sys = state.systems[system_id]
    planet = sys.get_planet(planet_id)
    if planet is None or planet.unit_count(UnitType.INFANTRY) <= 0:
        return [], 0
    # Conventions of War law blocks Bombardment against units on cultural planets
    if planet.trait == PlanetTrait.CULTURAL and any(
        law.agenda_id == "conventions_of_war" for law in state.active_laws
    ):
        return [], 0
    # Planetary Shield (PDS) blocks Bombardment unless disabled by Disable or removed by War Sun
    ps_ignored = ignore_planetary_shield or attacker_ignores_planetary_shield(state, attacker, system_id)
    if not ps_ignored and planet.unit_count(UnitType.PDS) > 0:
        return [], 0

    fleet = sys.space_units.get(attacker)
    if fleet is None:
        return [], 0
    techs = set(state.players[attacker].technologies)
    dice_specs: list[tuple[UnitType, int, int]] = []
    pool = fleet.units if units is None else {u: min(c, fleet.count(u)) for u, c in units.items()}
    for utype, count in sorted(pool.items(), key=lambda kv: kv[0].value):
        if count <= 0:
            continue
        spec = _unit_spec(state, utype, attacker, techs)
        if spec.bombardment_value is not None and spec.bombardment_dice > 0:
            dice_specs.append((utype, spec.bombardment_value, count * spec.bombardment_dice))

    if not dice_specs:
        return [], 0
    if "plasma_scoring" in techs and plasma_die:
        best_val = min(v for _, v, _ in dice_specs)
        dice_specs.append((UnitType.DREADNOUGHT, best_val, 1))

    rolls: list[dict[str, Any]] = []
    hits = 0
    for utype, target_val, count in dice_specs:
        for _ in range(count):
            r = rng.randint(1, 10)
            hit = (r + modifier) >= target_val
            if hit:
                hits += 1
            entry: dict[str, Any] = {"unit": utype.value, "roll": r, "target": target_val, "hit": hit}
            if modifier != 0:
                entry["mod"] = modifier
            rolls.append(entry)
    return rolls, hits


def roll_ground_combat_side(
    rng: random.Random,
    state: AuthoritativeState,
    faction: FactionId,
    system_id: str,
    infantry_count: int,
    is_defender: bool,
    morale_boost: bool = False,
    *,
    reroll_misses: bool = False,
    extra_mod: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Roll ground combat dice for `infantry_count` Infantry."""
    if infantry_count <= 0:
        return [], 0
    techs = set(state.players[faction].technologies)
    spec = _unit_spec(state, UnitType.INFANTRY, faction, techs)
    assert spec.combat is not None
    mod = combat_roll_modifier(state, faction, system_id, is_defender, morale_boost, is_space=False) + extra_mod

    rolls: list[dict[str, Any]] = []
    hits = 0
    for _ in range(infantry_count):
        r = rng.randint(1, 10)
        hit = (r + mod) >= spec.combat
        rerolled = False
        if not hit and reroll_misses:
            r = rng.randint(1, 10)
            hit = (r + mod) >= spec.combat
            rerolled = True
        if hit:
            hits += 1
        entry: dict[str, Any] = {"unit": UnitType.INFANTRY.value, "roll": r, "target": spec.combat, "mod": mod, "hit": hit}
        if rerolled:
            entry["rerolled"] = True
        rolls.append(entry)
    return rolls, hits


def fleet_total_hp(
    fleet: SpaceFleet,
    faction: FactionId,
    techs: set[str],
    non_fighter_only: bool = False,
    *,
    sustain_blocked: bool = False,
    ruleset: str = "lite-1",
    publicize_weapon_schematics: bool = False,
) -> int:
    """Compute total absorbable hits (ships + undamaged sustain damage capacity).

    Note: Under Graviton Laser System (`non_fighter_only=True`), hits must be assigned to
    non-fighter ships FIRST, and any excess hits spill over to fighters, so total absorbable HP
    is still the entire fleet's HP when called with `non_fighter_only=False` or when computing
    spillover. Pass `non_fighter_only=True` ONLY when specifically querying non-fighter HP.
    """
    sustain_val = 2 if "non_euclidean_shielding" in techs else 1
    total = 0
    for utype, count in fleet.units.items():
        if utype not in SHIP_TYPES or count <= 0:
            continue
        if non_fighter_only and utype not in NON_FIGHTER_SHIPS:
            continue
        spec = get_unit_spec(
            utype,
            faction,
            techs,
            ruleset=ruleset,
            publicize_weapon_schematics=publicize_weapon_schematics,
        )
        total += count
        if spec.sustain_damage and not sustain_blocked:
            undamaged = max(0, count - fleet.damaged.get(utype, 0))
            total += undamaged * sustain_val
    return total


def is_hit_assignment_trivial(
    fleet: SpaceFleet,
    faction: FactionId,
    techs: set[str],
    hits: int,
    non_fighter_only: bool = False,
    *,
    sustain_blocked: bool = False,
    ruleset: str = "lite-1",
    publicize_weapon_schematics: bool = False,
) -> bool:
    """Return True if assigning `hits` has no meaningful strategic choice."""
    if hits <= 0:
        return True
    all_hp = fleet_total_hp(
        fleet,
        faction,
        techs,
        non_fighter_only=False,
        sustain_blocked=sustain_blocked,
        ruleset=ruleset,
        publicize_weapon_schematics=publicize_weapon_schematics,
    )
    if all_hp <= 0 or hits >= all_hp:
        return True
    if non_fighter_only:
        nf_hp = fleet_total_hp(
            fleet,
            faction,
            techs,
            non_fighter_only=True,
            sustain_blocked=sustain_blocked,
            ruleset=ruleset,
            publicize_weapon_schematics=publicize_weapon_schematics,
        )
        # If hits >= non-fighter HP, every non-fighter is destroyed and remaining hits spill strictly to fighters (trivial!)
        if hits >= nf_hp:
            return True
    eligible_types = [
        u for u, c in fleet.units.items()
        if u in SHIP_TYPES and c > 0 and (not non_fighter_only or u in NON_FIGHTER_SHIPS)
    ]
    if not eligible_types:
        return True
    if len(eligible_types) == 1:
        spec = get_unit_spec(
            eligible_types[0],
            faction,
            techs,
            ruleset=ruleset,
            publicize_weapon_schematics=publicize_weapon_schematics,
        )
        # Even with 1 sustain type, sustaining before destroying is strictly dominant
        if sustain_blocked or not spec.sustain_damage or hits <= max(0, fleet.count(eligible_types[0]) - fleet.damaged.get(eligible_types[0], 0)):
            return True
    return False


# Cheap-to-expensive destruction order for auto/heuristic hit assignment
DESTROY_PRIORITY: tuple[UnitType, ...] = (
    UnitType.FIGHTER,
    UnitType.DESTROYER,
    UnitType.CRUISER,
    UnitType.CARRIER,
    UnitType.DREADNOUGHT,
    UnitType.FLAGSHIP,
    UnitType.WAR_SUN,
)


def auto_assign_hits(
    fleet: SpaceFleet,
    faction: FactionId,
    techs: set[str],
    hits: int,
    non_fighter_only: bool = False,
    *,
    sustain_blocked: bool = False,
    ruleset: str = "lite-1",
    publicize_weapon_schematics: bool = False,
) -> list[HitAssignment]:
    """Deterministically generate optimal standard hit assignments (sustain first, then cheapest ship).

    With Graviton Laser System (`non_fighter_only=True`), non-fighter ships absorb hits first;
    only excess hits beyond all non-fighter HP spill over to Fighters.
    """
    assignments: list[HitAssignment] = []
    remaining = hits
    sim_units = dict(fleet.units)
    sim_damaged = dict(fleet.damaged)

    # 1. Sustain damage first on undamaged sustain-capable ships (unless blocked by Mentak Fourth Moon)
    sustain_val = 2 if "non_euclidean_shielding" in techs else 1
    if not sustain_blocked:
        for utype in (UnitType.CARRIER, UnitType.DREADNOUGHT, UnitType.FLAGSHIP, UnitType.WAR_SUN):
            if remaining <= 0:
                break
            if non_fighter_only and utype not in NON_FIGHTER_SHIPS:
                continue
            spec = get_unit_spec(
                utype,
                faction,
                techs,
                ruleset=ruleset,
                publicize_weapon_schematics=publicize_weapon_schematics,
            )
            if not spec.sustain_damage:
                continue
            avail = max(0, sim_units.get(utype, 0) - sim_damaged.get(utype, 0))
            needed_sustains = (remaining + sustain_val - 1) // sustain_val
            take = min(avail, needed_sustains)
            if take > 0:
                assignments.append(HitAssignment(unit_type=utype, action="sustain", count=take))
                sim_damaged[utype] = sim_damaged.get(utype, 0) + take
                remaining = max(0, remaining - take * sustain_val)

    # 2. Destroy cheapest eligible ships (non-fighters first if Graviton Laser System)
    destroy_order = (
        tuple(u for u in DESTROY_PRIORITY if u in NON_FIGHTER_SHIPS) + (UnitType.FIGHTER,)
        if non_fighter_only
        else DESTROY_PRIORITY
    )
    for utype in destroy_order:
        if remaining <= 0:
            break
        avail = sim_units.get(utype, 0)
        take = min(avail, remaining)
        if take > 0:
            assignments.append(HitAssignment(unit_type=utype, action="destroy", count=take))
            sim_units[utype] = avail - take
            remaining -= take

    return assignments


def validate_hit_assignments(
    fleet: SpaceFleet,
    faction: FactionId,
    techs: set[str],
    hits: int,
    assignments: list[HitAssignment],
    non_fighter_only: bool = False,
    *,
    sustain_blocked: bool = False,
    ruleset: str = "lite-1",
    publicize_weapon_schematics: bool = False,
) -> tuple[bool, str]:
    """Validate that `assignments` legally absorb min(hits, fleet_total_hp) hits.

    With Graviton Laser System (`non_fighter_only=True`), hits MUST be assigned to non-fighter
    ships until all non-fighter HP is exhausted; any excess hits spill over to Fighters.
    """
    all_hp = fleet_total_hp(
        fleet,
        faction,
        techs,
        non_fighter_only=False,
        sustain_blocked=sustain_blocked,
        ruleset=ruleset,
        publicize_weapon_schematics=publicize_weapon_schematics,
    )
    nf_hp = (
        fleet_total_hp(
            fleet,
            faction,
            techs,
            non_fighter_only=True,
            sustain_blocked=sustain_blocked,
            ruleset=ruleset,
            publicize_weapon_schematics=publicize_weapon_schematics,
        )
        if non_fighter_only
        else 0
    )
    required = min(hits, all_hp)
    required_nf = min(hits, nf_hp) if non_fighter_only else 0

    sim_units = {u: c for u, c in fleet.units.items() if u in SHIP_TYPES and c > 0}
    sim_damaged = dict(fleet.damaged)
    sustain_val = 2 if "non_euclidean_shielding" in techs else 1

    absorbed = 0
    absorbed_nf = 0
    sustain_used = 0
    for a in assignments:
        if a.unit_type not in SHIP_TYPES:
            return False, f"Cannot assign space combat hit to non-ship '{a.unit_type.value}'."
        spec = get_unit_spec(
            a.unit_type,
            faction,
            techs,
            ruleset=ruleset,
            publicize_weapon_schematics=publicize_weapon_schematics,
        )
        if a.action == "sustain":
            if sustain_blocked:
                return False, "Opponent's Mentak Flagship (Fourth Moon) prevents using Sustain Damage in this system."
            if not spec.sustain_damage:
                return False, f"Unit '{a.unit_type.value}' does not have Sustain Damage."
            undamaged = max(0, sim_units.get(a.unit_type, 0) - sim_damaged.get(a.unit_type, 0))
            if a.count > undamaged:
                return False, f"Only {undamaged} undamaged {a.unit_type.value}(s) available to sustain."
            sim_damaged[a.unit_type] = sim_damaged.get(a.unit_type, 0) + a.count
            sustain_used += a.count
            absorbed += a.count * sustain_val
            if a.unit_type in NON_FIGHTER_SHIPS:
                absorbed_nf += a.count * sustain_val
        else:
            avail = sim_units.get(a.unit_type, 0)
            if a.count > avail:
                return False, f"Only {avail} {a.unit_type.value}(s) available to destroy."
            # Destroying a unit preferentially destroys already-damaged units of that type
            dmg_here = sim_damaged.get(a.unit_type, 0)
            dmg_removed = min(dmg_here, a.count)
            sim_units[a.unit_type] = avail - a.count
            sim_damaged[a.unit_type] = min(max(0, dmg_here - dmg_removed), sim_units[a.unit_type])
            absorbed += a.count
            if a.unit_type in NON_FIGHTER_SHIPS:
                absorbed_nf += a.count

    if non_fighter_only and absorbed_nf < required_nf:
        return (
            False,
            f"Graviton Laser System requires assigning at least {required_nf} hit(s) to non-fighter ships first (assigned {absorbed_nf}).",
        )
    # With Non-Euclidean Shielding (sustain_val == 2), an odd remaining hit count can be over-absorbed by 1 via a single sustain.
    max_allowed = required + (1 if (sustain_val == 2 and sustain_used > 0 and required < all_hp) else 0)
    if absorbed < required or absorbed > max_allowed:
        return False, f"Must assign exactly {required} hit(s), assigned {absorbed}."
    return True, ""


def get_valid_retreat_systems(
    state: AuthoritativeState,
    faction: FactionId,
    system_id: str,
    allow_empty_adjacent: bool = False,
) -> list[str]:
    """Return adjacent systems eligible for retreat (friendly presence unless Skilled Retreat)."""
    techs = set(state.players[faction].technologies)
    valid: list[str] = []
    for adj_id in get_adjacent_systems(state, system_id, include_wormholes=True, for_movement=True):
        sys = state.systems[adj_id]
        if sys.anomaly == AnomalyType.SUPERNOVA:
            continue
        if sys.anomaly == AnomalyType.ASTEROID_FIELD and "antimass_deflectors" not in techs:
            continue
        has_enemy = any(
            other != faction and fleet.total_ships() > 0
            for other, fleet in sys.space_units.items()
        )
        if has_enemy:
            continue
        if allow_empty_adjacent:
            valid.append(adj_id)
            continue
        has_friendly_presence = sys.has_ships(faction) or any(p.owner == faction for p in sys.planets)
        if has_friendly_presence:
            valid.append(adj_id)
    return valid


def allocate_bombardment(
    state: AuthoritativeState,
    attacker: FactionId,
    system_id: str,
    planet_ids: list[str],
    *,
    ignore_planetary_shield: bool = False,
) -> dict[str, dict[UnitType, int]]:
    """LRR 15.1: each bombarding unit fires at ONE planet. Deterministic allocation (TI4-Lite has no
    interactive bombardment step): bombardment-capable units, best bombardment value first, are dealt
    round-robin over the bombardable planets (enemy infantry, no Planetary Shield) in landing order."""
    sys = state.systems[system_id]
    fleet = sys.space_units.get(attacker)
    ps_ignored = ignore_planetary_shield or attacker_ignores_planetary_shield(state, attacker, system_id)
    targets = []
    for pid in planet_ids:
        p = sys.get_planet(pid)
        if p is None or p.owner in (None, attacker) or p.unit_count(UnitType.INFANTRY) <= 0:
            continue
        if not ps_ignored and p.unit_count(UnitType.PDS) > 0:
            continue
        if pid in targets:
            continue
        targets.append(pid)
    alloc: dict[str, dict[UnitType, int]] = {pid: {} for pid in targets}
    if fleet is None or not targets:
        return alloc
    techs = set(state.players[attacker].technologies)
    units: list[tuple[int, str, UnitType]] = []
    for utype, cnt in fleet.units.items():
        spec = _unit_spec(state, utype, attacker, techs)
        if cnt > 0 and spec.bombardment_value is not None and spec.bombardment_dice > 0:
            units.extend((spec.bombardment_value, utype.value, utype) for _ in range(cnt))
    units.sort(key=lambda x: (x[0], x[1]))
    for i, (_, _, utype) in enumerate(units):
        pid = targets[i % len(targets)]
        alloc[pid][utype] = alloc[pid].get(utype, 0) + 1
    return alloc
