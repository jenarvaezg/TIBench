"""Unit specifications, plastic limits, and dynamic stat resolution."""

from __future__ import annotations

from dataclasses import dataclass

from tibench.rules.types import FactionId, UnitType


@dataclass(frozen=True, slots=True)
class UnitSpec:
    unit_type: UnitType
    cost: float  # 0.5 means 2 units per 1 resource
    combat: int | None
    combat_dice: int = 1
    move: int = 0
    capacity: int = 0
    plastic_limit: int | None = None  # None = unlimited (fighters/infantry)
    sustain_damage: bool = False
    afb_value: int | None = None
    afb_dice: int = 0
    bombardment_value: int | None = None
    bombardment_dice: int = 0
    space_cannon_value: int | None = None
    space_cannon_dice: int = 0
    space_cannon_range: int = 0
    planetary_shield: bool = False
    direct_hit_immune: bool = False


BASE_UNIT_SPECS: dict[UnitType, UnitSpec] = {
    UnitType.FLAGSHIP: UnitSpec(
        unit_type=UnitType.FLAGSHIP,
        cost=8.0,
        combat=7,
        combat_dice=2,
        move=1,
        capacity=3,
        plastic_limit=1,
        sustain_damage=True,
    ),
    UnitType.DREADNOUGHT: UnitSpec(
        unit_type=UnitType.DREADNOUGHT,
        cost=4.0,
        combat=5,
        combat_dice=1,
        move=1,
        capacity=1,
        plastic_limit=5,
        sustain_damage=True,
        bombardment_value=5,
        bombardment_dice=1,
    ),
    UnitType.CARRIER: UnitSpec(
        unit_type=UnitType.CARRIER,
        cost=3.0,
        combat=9,
        combat_dice=1,
        move=1,
        capacity=4,
        plastic_limit=4,
    ),
    UnitType.CRUISER: UnitSpec(
        unit_type=UnitType.CRUISER,
        cost=2.0,
        combat=7,
        combat_dice=1,
        move=2,
        capacity=0,
        plastic_limit=8,
    ),
    UnitType.DESTROYER: UnitSpec(
        unit_type=UnitType.DESTROYER,
        cost=1.0,
        combat=9,
        combat_dice=1,
        move=2,
        capacity=0,
        plastic_limit=8,
        afb_value=9,
        afb_dice=2,
    ),
    UnitType.FIGHTER: UnitSpec(
        unit_type=UnitType.FIGHTER,
        cost=0.5,
        combat=9,
        combat_dice=1,
        move=0,
        capacity=0,
        plastic_limit=None,
    ),
    UnitType.INFANTRY: UnitSpec(
        unit_type=UnitType.INFANTRY,
        cost=0.5,
        combat=8,
        combat_dice=1,
        move=0,
        capacity=0,
        plastic_limit=None,
    ),
    UnitType.PDS: UnitSpec(
        unit_type=UnitType.PDS,
        cost=0.0,
        combat=None,
        combat_dice=0,
        move=0,
        capacity=0,
        plastic_limit=6,
        space_cannon_value=6,
        space_cannon_dice=1,
        space_cannon_range=0,
        planetary_shield=True,
    ),
    UnitType.SPACE_DOCK: UnitSpec(
        unit_type=UnitType.SPACE_DOCK,
        cost=0.0,
        combat=None,
        combat_dice=0,
        move=0,
        capacity=3,  # Supports up to 3 fighters in space
        plastic_limit=3,
    ),
}

FACTION_FLAGSHIP_SPECS: dict[FactionId, UnitSpec] = {
    FactionId.SOL: UnitSpec(
        unit_type=UnitType.FLAGSHIP,
        cost=8.0,
        combat=5,
        combat_dice=2,
        move=1,
        capacity=12,
        plastic_limit=1,
        sustain_damage=True,
    ),
    FactionId.HACAN: UnitSpec(
        unit_type=UnitType.FLAGSHIP,
        cost=8.0,
        combat=7,
        combat_dice=2,
        move=1,
        capacity=3,
        plastic_limit=1,
        sustain_damage=True,
    ),
    FactionId.BARONY: UnitSpec(
        unit_type=UnitType.FLAGSHIP,
        cost=8.0,
        combat=5,
        combat_dice=2,
        move=1,
        capacity=3,
        plastic_limit=1,
        sustain_damage=True,
        bombardment_value=5,
        bombardment_dice=3,
    ),
    FactionId.JOL_NAR: UnitSpec(
        unit_type=UnitType.FLAGSHIP,
        cost=8.0,
        combat=6,
        combat_dice=2,
        move=1,
        capacity=3,
        plastic_limit=1,
        sustain_damage=True,
    ),
    FactionId.SARDAKK: UnitSpec(
        unit_type=UnitType.FLAGSHIP,
        cost=8.0,
        combat=6,
        combat_dice=2,
        move=1,
        capacity=3,
        plastic_limit=1,
        sustain_damage=True,
    ),
    FactionId.XXCHA: UnitSpec(
        unit_type=UnitType.FLAGSHIP,
        cost=8.0,
        combat=7,
        combat_dice=2,
        move=1,
        capacity=3,
        plastic_limit=1,
        sustain_damage=True,
        space_cannon_value=5,
        space_cannon_dice=3,
        space_cannon_range=1,
    ),
    FactionId.WINNU: UnitSpec(
        unit_type=UnitType.FLAGSHIP,
        cost=8.0,
        combat=7,
        combat_dice=1,  # Dynamic in combat: rolls dice equal to opponent's non-fighter ships in the system
        move=1,
        capacity=3,
        plastic_limit=1,
        sustain_damage=True,
    ),
    FactionId.MENTAK: UnitSpec(
        unit_type=UnitType.FLAGSHIP,
        cost=8.0,
        combat=7,
        combat_dice=2,
        move=1,
        capacity=3,
        plastic_limit=1,
        sustain_damage=True,
    ),
}


def get_unit_spec(
    unit_type: UnitType,
    faction: FactionId,
    technologies: set[str] | frozenset[str],
) -> UnitSpec:
    """Return effective UnitSpec taking faction flagship and v1 unit upgrades into account."""
    if unit_type == UnitType.FLAGSHIP:
        return FACTION_FLAGSHIP_SPECS[faction]

    if unit_type == UnitType.CARRIER and "carrier_ii" in technologies:
        return UnitSpec(
            unit_type=UnitType.CARRIER,
            cost=3.0,
            combat=9,
            combat_dice=1,
            move=2,
            capacity=6,
            plastic_limit=4,
        )

    if unit_type == UnitType.DREADNOUGHT and "dreadnought_ii" in technologies:
        return UnitSpec(
            unit_type=UnitType.DREADNOUGHT,
            cost=4.0,
            combat=5,
            combat_dice=1,
            move=2,
            capacity=1,
            plastic_limit=5,
            sustain_damage=True,
            bombardment_value=5,
            bombardment_dice=1,
            direct_hit_immune=True,
        )

    if unit_type == UnitType.CRUISER and "cruiser_ii" in technologies:
        return UnitSpec(
            unit_type=UnitType.CRUISER,
            cost=2.0,
            combat=6,
            combat_dice=1,
            move=3,
            capacity=1,
            plastic_limit=8,
        )

    if unit_type == UnitType.PDS and "pds_ii" in technologies:
        return UnitSpec(
            unit_type=UnitType.PDS,
            cost=0.0,
            combat=None,
            combat_dice=0,
            move=0,
            capacity=0,
            plastic_limit=6,
            space_cannon_value=5,
            space_cannon_dice=1,
            space_cannon_range=1,
            planetary_shield=True,
        )

    return BASE_UNIT_SPECS[unit_type]


def production_cost(
    builds: dict[UnitType, int],
    faction: FactionId,
    technologies: set[str],
    *,
    regulated_conscription: bool = False,
) -> int:
    """Compute integer resource cost of a production list (handles 2-for-1 fighters/infantry, or 1-for-1 under Regulated Conscription)."""
    import math

    total = 0.0
    for unit_type, count in builds.items():
        if count <= 0:
            continue
        spec = get_unit_spec(unit_type, faction, technologies)
        if spec.cost == 0.5:
            total += count if regulated_conscription else math.ceil(count / 2)
        else:
            total += spec.cost * count
    cost = int(total)
    if cost > 0 and "sarween_tools" in technologies:
        cost = max(0, cost - 1)
    return cost
