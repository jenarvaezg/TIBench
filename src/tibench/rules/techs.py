"""Compact v1 technology tree (12 technologies: 8 colored base + 4 unit upgrades)."""

from __future__ import annotations

from dataclasses import dataclass

from tibench.rules.types import TechColor


@dataclass(frozen=True, slots=True)
class TechDef:
    tech_id: str
    name: str
    color: TechColor
    prerequisites: dict[TechColor, int]
    description: str


TECHNOLOGIES: dict[str, TechDef] = {
    # Blue (Propulsion)
    "antimass_deflectors": TechDef(
        tech_id="antimass_deflectors",
        name="Antimass Deflectors",
        color=TechColor.BLUE,
        prerequisites={},
        description="Ships may move through and into asteroid fields; -1 to Space Cannon rolls against your ships.",
    ),
    "gravity_drive": TechDef(
        tech_id="gravity_drive",
        name="Gravity Drive",
        color=TechColor.BLUE,
        prerequisites={TechColor.BLUE: 1},
        description="+1 movement to 1 ship per tactical activation.",
    ),
    # Red (Warfare)
    "plasma_scoring": TechDef(
        tech_id="plasma_scoring",
        name="Plasma Scoring",
        color=TechColor.RED,
        prerequisites={},
        description="+1 additional die during Bombardment and Space Cannon.",
    ),
    "duranium_armor": TechDef(
        tech_id="duranium_armor",
        name="Duranium Armor",
        color=TechColor.RED,
        prerequisites={TechColor.RED: 1},
        description="After each combat round, repair 1 damaged unit that did not use Sustain Damage this round.",
    ),
    # Yellow (Cybernetics)
    "sarween_tools": TechDef(
        tech_id="sarween_tools",
        name="Sarween Tools",
        color=TechColor.YELLOW,
        prerequisites={},
        description="Reduce total resource cost by 1 when producing units.",
    ),
    "graviton_laser_system": TechDef(
        tech_id="graviton_laser_system",
        name="Graviton Laser System",
        color=TechColor.YELLOW,
        prerequisites={TechColor.YELLOW: 1},
        description="Hits from your Space Cannon must be assigned to non-fighter ships if possible.",
    ),
    # Green (Biotic)
    "neural_motivator": TechDef(
        tech_id="neural_motivator",
        name="Neural Motivator",
        color=TechColor.GREEN,
        prerequisites={},
        description="Draw 2 action cards during the Status Phase instead of 1.",
    ),
    "hyper_metabolism": TechDef(
        tech_id="hyper_metabolism",
        name="Hyper Metabolism",
        color=TechColor.GREEN,
        prerequisites={TechColor.GREEN: 1},
        description="Gain 3 command tokens during the Status Phase instead of 2.",
    ),
    # Unit Upgrades (4 core upgrades)
    "carrier_ii": TechDef(
        tech_id="carrier_ii",
        name="Carrier II",
        color=TechColor.UNIT_UPGRADE,
        prerequisites={TechColor.BLUE: 2},
        description="Upgrades Carriers to Move 2, Capacity 6.",
    ),
    "dreadnought_ii": TechDef(
        tech_id="dreadnought_ii",
        name="Dreadnought II",
        color=TechColor.UNIT_UPGRADE,
        prerequisites={TechColor.BLUE: 2, TechColor.YELLOW: 1},
        description="Upgrades Dreadnoughts to Move 2 and immunity to Direct Hit.",
    ),
    "cruiser_ii": TechDef(
        tech_id="cruiser_ii",
        name="Cruiser II",
        color=TechColor.UNIT_UPGRADE,
        prerequisites={TechColor.GREEN: 1, TechColor.YELLOW: 1, TechColor.RED: 1},
        description="Upgrades Cruisers to Combat 6, Move 3, Capacity 1.",
    ),
    "pds_ii": TechDef(
        tech_id="pds_ii",
        name="PDS II",
        color=TechColor.UNIT_UPGRADE,
        prerequisites={TechColor.YELLOW: 1, TechColor.RED: 1},
        description="Upgrades PDS to Space Cannon 5 and allows firing into adjacent systems.",
    ),
}


def can_research_tech(
    tech_id: str,
    owned_techs: set[str],
    available_tech_specialties: dict[TechColor, int],
    ignore_one_non_upgrade_prereq: bool = False,
) -> bool:
    """Return True if player satisfies prerequisites for tech_id."""
    if tech_id not in TECHNOLOGIES or tech_id in owned_techs:
        return False
    tech = TECHNOLOGIES[tech_id]
    color_counts: dict[TechColor, int] = {
        TechColor.BLUE: available_tech_specialties.get(TechColor.BLUE, 0),
        TechColor.RED: available_tech_specialties.get(TechColor.RED, 0),
        TechColor.YELLOW: available_tech_specialties.get(TechColor.YELLOW, 0),
        TechColor.GREEN: available_tech_specialties.get(TechColor.GREEN, 0),
    }
    for owned_id in owned_techs:
        owned_def = TECHNOLOGIES.get(owned_id)
        if owned_def and owned_def.color in color_counts:
            color_counts[owned_def.color] += 1

    shortfall = 0
    for req_color, req_count in tech.prerequisites.items():
        shortfall += max(0, req_count - color_counts.get(req_color, 0))

    if ignore_one_non_upgrade_prereq and tech.color != TechColor.UNIT_UPGRADE:
        return shortfall <= 1
    return shortfall == 0
