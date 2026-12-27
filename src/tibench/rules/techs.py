"""Compact v1 technology tree (12 technologies: 8 colored base + 4 unit upgrades)."""

from __future__ import annotations

from dataclasses import dataclass

from tibench.rules.types import FactionId, TechColor


@dataclass(frozen=True, slots=True)
class TechDef:
    tech_id: str
    name: str
    color: TechColor
    prerequisites: dict[TechColor, int]
    description: str
    faction: FactionId | None = None
    exhaustible: bool = False
    replaces_tech: str | None = None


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
    # Additional base unit upgrades (lite-3+)
    "fighter_ii": TechDef(
        tech_id="fighter_ii",
        name="Fighter II",
        color=TechColor.UNIT_UPGRADE,
        prerequisites={TechColor.GREEN: 1, TechColor.BLUE: 1},
        description="Upgrades Fighters to Combat 8, Move 2; may move independently and excess fighters count against fleet pool.",
    ),
    "infantry_ii": TechDef(
        tech_id="infantry_ii",
        name="Infantry II",
        color=TechColor.UNIT_UPGRADE,
        prerequisites={TechColor.GREEN: 2},
        description="Upgrades Infantry to Combat 7; when destroyed, roll 6+ to respawn on a controlled home planet at start of next turn.",
    ),
    "destroyer_ii": TechDef(
        tech_id="destroyer_ii",
        name="Destroyer II",
        color=TechColor.UNIT_UPGRADE,
        prerequisites={TechColor.RED: 2},
        description="Upgrades Destroyers to Combat 8, Move 2, Anti-Fighter Barrage 6(x3).",
    ),
    "space_dock_ii": TechDef(
        tech_id="space_dock_ii",
        name="Space Dock II",
        color=TechColor.UNIT_UPGRADE,
        prerequisites={TechColor.YELLOW: 2},
        description="Upgrades Space Docks to PRODUCTION = planet resources + 4 (supports 3 fighters).",
    ),
    "war_sun": TechDef(
        tech_id="war_sun",
        name="War Sun",
        color=TechColor.UNIT_UPGRADE,
        prerequisites={TechColor.RED: 3, TechColor.YELLOW: 1},
        description="Unlocks War Sun (Cost 12, Combat 3x3, Move 2, Cap 6, Sustain, Bombardment 3x3; removes Planetary Shield).",
    ),
    # Remaining 8 base colored technologies (lite-3+)
    "fleet_logistics": TechDef(
        tech_id="fleet_logistics",
        name="Fleet Logistics",
        color=TechColor.BLUE,
        prerequisites={TechColor.BLUE: 2},
        description="During each of your turns of the action phase, you may perform 2 actions instead of 1.",
    ),
    "light_wave_deflector": TechDef(
        tech_id="light_wave_deflector",
        name="Light/Wave Deflector",
        color=TechColor.BLUE,
        prerequisites={TechColor.BLUE: 3},
        description="Your ships can move through systems that contain other players' ships.",
    ),
    "dacxive_animators": TechDef(
        tech_id="dacxive_animators",
        name="Dacxive Animators",
        color=TechColor.GREEN,
        prerequisites={TechColor.GREEN: 1},
        description="After you win a ground combat, place 1 infantry from reinforcements on that planet.",
    ),
    "x89_bacterial_weapon": TechDef(
        tech_id="x89_bacterial_weapon",
        name="X-89 Bacterial Weapon",
        color=TechColor.GREEN,
        prerequisites={TechColor.GREEN: 3},
        description="ACTION: Exhaust this card and choose 1 planet in a system with your Bombardment ship; destroy all infantry on that planet.",
        exhaustible=True,
    ),
    "magen_defense_grid": TechDef(
        tech_id="magen_defense_grid",
        name="Magen Defense Grid",
        color=TechColor.RED,
        prerequisites={TechColor.RED: 1},
        description="Exhaust at the start of ground combat on a planet with your Planetary Shield; opponent cannot make combat rolls in round 1.",
        exhaustible=True,
    ),
    "assault_cannon": TechDef(
        tech_id="assault_cannon",
        name="Assault Cannon",
        color=TechColor.RED,
        prerequisites={TechColor.RED: 3},
        description="At the start of space combat in a system with 3+ of your non-fighter ships, opponent destroys 1 non-fighter ship.",
    ),
    "transit_diodes": TechDef(
        tech_id="transit_diodes",
        name="Transit Diodes",
        color=TechColor.YELLOW,
        prerequisites={TechColor.YELLOW: 2},
        description="Start of your turn: exhaust to move up to 4 infantry from your planets to other planets you control.",
        exhaustible=True,
    ),
    "integrated_economy": TechDef(
        tech_id="integrated_economy",
        name="Integrated Economy",
        color=TechColor.YELLOW,
        prerequisites={TechColor.YELLOW: 3},
        description="After you gain control of a planet, you may produce units on that planet with combined cost <= its resource value.",
    ),
    # 18 Faction Technologies (9 playable factions x 2, lite-3+)
    # Sol
    "advanced_carrier_ii": TechDef(
        tech_id="advanced_carrier_ii",
        name="Advanced Carrier II",
        color=TechColor.UNIT_UPGRADE,
        prerequisites={TechColor.BLUE: 2},
        description="Sol unit upgrade (replaces Carrier II): Cost 3, Combat 9, Move 2, Capacity 8, Sustain Damage.",
        faction=FactionId.SOL,
        replaces_tech="carrier_ii",
    ),
    "spec_ops_ii": TechDef(
        tech_id="spec_ops_ii",
        name="Spec Ops II",
        color=TechColor.UNIT_UPGRADE,
        prerequisites={TechColor.GREEN: 2},
        description="Sol unit upgrade (replaces Infantry II): Combat 6; when destroyed, roll 5+ to respawn in home system at start of next turn.",
        faction=FactionId.SOL,
        replaces_tech="infantry_ii",
    ),
    # Hacan
    "production_biomes": TechDef(
        tech_id="production_biomes",
        name="Production Biomes",
        color=TechColor.GREEN,
        prerequisites={TechColor.GREEN: 2},
        description="ACTION: Exhaust this card and spend 1 strategy token to gain 4 trade goods and choose 1 other player to gain 2 trade goods.",
        faction=FactionId.HACAN,
        exhaustible=True,
    ),
    "quantum_datahub_node": TechDef(
        tech_id="quantum_datahub_node",
        name="Quantum Datahub Node",
        color=TechColor.YELLOW,
        prerequisites={TechColor.YELLOW: 3},
        description="At the end of the strategy phase, spend 1 strategy token and give another player 3 TG to swap 1 strategy card with them.",
        faction=FactionId.HACAN,
    ),
    # Barony
    "l4_disruptors": TechDef(
        tech_id="l4_disruptors",
        name="L4 Disruptors",
        color=TechColor.YELLOW,
        prerequisites={TechColor.YELLOW: 1},
        description="During an invasion, enemy units cannot use Space Cannon against your units.",
        faction=FactionId.BARONY,
    ),
    "non_euclidean_shielding": TechDef(
        tech_id="non_euclidean_shielding",
        name="Non-Euclidean Shielding",
        color=TechColor.RED,
        prerequisites={TechColor.RED: 2},
        description="When 1 of your units uses Sustain Damage, cancel 2 hits instead of 1.",
        faction=FactionId.BARONY,
    ),
    # Jol-Nar
    "e_res_siphons": TechDef(
        tech_id="e_res_siphons",
        name="E-Res Siphons",
        color=TechColor.YELLOW,
        prerequisites={TechColor.YELLOW: 2},
        description="After another player activates a system that contains 1 or more of your ships, gain 4 trade goods.",
        faction=FactionId.JOL_NAR,
    ),
    "spatial_conduit_cylinder": TechDef(
        tech_id="spatial_conduit_cylinder",
        name="Spatial Conduit Cylinder",
        color=TechColor.BLUE,
        prerequisites={TechColor.BLUE: 2},
        description="Exhaust after activating a system with your units; that system is adjacent to all other systems with your units this activation.",
        faction=FactionId.JOL_NAR,
        exhaustible=True,
    ),
    # Sardakk N'orr
    "valkyrie_particle_weave": TechDef(
        tech_id="valkyrie_particle_weave",
        name="Valkyrie Particle Weave",
        color=TechColor.RED,
        prerequisites={TechColor.RED: 2},
        description="After combat rolls in ground combat, if opponent produced >= 1 hit, you produce 1 additional hit.",
        faction=FactionId.SARDAKK,
    ),
    "exotrireme_ii": TechDef(
        tech_id="exotrireme_ii",
        name="Exotrireme II",
        color=TechColor.UNIT_UPGRADE,
        prerequisites={TechColor.BLUE: 2, TechColor.YELLOW: 1},
        description="Sardakk unit upgrade (replaces Dreadnought II): Move 2, Bomb 4x2, Direct Hit immune; after space combat round may destroy self to destroy up to 2 enemy ships.",
        faction=FactionId.SARDAKK,
        replaces_tech="dreadnought_ii",
    ),
    # Xxcha
    "instinct_training": TechDef(
        tech_id="instinct_training",
        name="Instinct Training",
        color=TechColor.GREEN,
        prerequisites={TechColor.GREEN: 1},
        description="Exhaust and spend 1 strategy token when another player plays an action card to cancel it.",
        faction=FactionId.XXCHA,
        exhaustible=True,
    ),
    "nullification_field": TechDef(
        tech_id="nullification_field",
        name="Nullification Field",
        color=TechColor.YELLOW,
        prerequisites={TechColor.YELLOW: 2},
        description="Exhaust and spend 1 strategy token after another player activates a system with your ships to immediately end their turn.",
        faction=FactionId.XXCHA,
        exhaustible=True,
    ),
    # Winnu
    "lazax_gate_folding": TechDef(
        tech_id="lazax_gate_folding",
        name="Lazax Gate Folding",
        color=TechColor.BLUE,
        prerequisites={TechColor.BLUE: 2},
        description="During tactical actions if you don't control Mecatol Rex, treat it as having alpha & beta wormholes. ACTION: if you control Mecatol Rex, exhaust to place 1 infantry there.",
        faction=FactionId.WINNU,
        exhaustible=True,
    ),
    "hegemonic_trade_policy": TechDef(
        tech_id="hegemonic_trade_policy",
        name="Hegemonic Trade Policy",
        color=TechColor.YELLOW,
        prerequisites={TechColor.YELLOW: 2},
        description="Exhaust when using Production to swap the resource and influence values of 1 planet you control during that production.",
        faction=FactionId.WINNU,
        exhaustible=True,
    ),
    # Mentak
    "salvage_operations": TechDef(
        tech_id="salvage_operations",
        name="Salvage Operations",
        color=TechColor.YELLOW,
        prerequisites={TechColor.YELLOW: 2},
        description="After winning or losing a space combat, gain 1 TG; if you won, may produce 1 ship of any type destroyed during the combat.",
        faction=FactionId.MENTAK,
    ),
    "mirror_computing": TechDef(
        tech_id="mirror_computing",
        name="Mirror Computing",
        color=TechColor.YELLOW,
        prerequisites={TechColor.YELLOW: 3},
        description="When you spend trade goods, each trade good is worth 2 resources or influence instead of 1.",
        faction=FactionId.MENTAK,
    ),
    # Muaat
    "magmus_reactor": TechDef(
        tech_id="magmus_reactor",
        name="Magmus Reactor",
        color=TechColor.RED,
        prerequisites={TechColor.RED: 2},
        description="Your ships can move into supernovas; each supernova containing your units gains PRODUCTION 5.",
        faction=FactionId.MUAAT,
    ),
    "prototype_war_sun_ii": TechDef(
        tech_id="prototype_war_sun_ii",
        name="Prototype War Sun II",
        color=TechColor.UNIT_UPGRADE,
        prerequisites={TechColor.RED: 3, TechColor.YELLOW: 1},
        description="Muaat unit upgrade (replaces War Sun): Cost 10, Combat 3x3, Move 3, Cap 6, Sustain, Bomb 3x3; removes Planetary Shield.",
        faction=FactionId.MUAAT,
        replaces_tech="war_sun",
    ),
}

# In lite-3+ (full base tech tree), Duranium Armor requires RR and Hyper Metabolism requires GG.
_LITE3_PREREQ_OVERRIDES: dict[str, dict[TechColor, int]] = {
    "duranium_armor": {TechColor.RED: 2},
    "hyper_metabolism": {TechColor.GREEN: 2},
}


def get_tech_prerequisites(
    tech_id: str,
    ruleset: str = "lite-1",
    *,
    ignore_war_sun_prereqs: bool = False,
) -> dict[TechColor, int]:
    """Return effective prerequisites for `tech_id` under `ruleset`."""
    if ignore_war_sun_prereqs and tech_id in ("war_sun", "prototype_war_sun_ii"):
        return {}
    if ruleset not in ("lite-1", "lite-2") and tech_id in _LITE3_PREREQ_OVERRIDES:
        return dict(_LITE3_PREREQ_OVERRIDES[tech_id])
    return dict(TECHNOLOGIES[tech_id].prerequisites)


def is_tech_replaced_for_faction(tech_id: str, faction: FactionId | None, ruleset: str = "lite-1") -> bool:
    """Return True if `faction` has a faction unit upgrade that replaces generic `tech_id` in `ruleset`."""
    if faction is None or ruleset in ("lite-1", "lite-2"):
        return False
    for t in TECHNOLOGIES.values():
        if t.faction == faction and t.replaces_tech == tech_id:
            return True
    return False


def can_research_tech(
    tech_id: str,
    owned_techs: set[str],
    available_tech_specialties: dict[TechColor, int],
    ignore_one_non_upgrade_prereq: bool = False,
    *,
    faction: FactionId | None = None,
    ruleset: str = "lite-1",
    ignore_war_sun_prereqs: bool = False,
) -> bool:
    """Return True if player satisfies prerequisites for tech_id."""
    if tech_id not in TECHNOLOGIES or tech_id in owned_techs:
        return False
    tech = TECHNOLOGIES[tech_id]
    if tech.faction is not None and faction is not None and tech.faction != faction:
        return False
    if is_tech_replaced_for_faction(tech_id, faction, ruleset):
        return False
    prereqs = get_tech_prerequisites(tech_id, ruleset, ignore_war_sun_prereqs=ignore_war_sun_prereqs)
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
    for req_color, req_count in prereqs.items():
        shortfall += max(0, req_count - color_counts.get(req_color, 0))

    if ignore_one_non_upgrade_prereq and tech.color != TechColor.UNIT_UPGRADE:
        return shortfall <= 1
    return shortfall == 0
