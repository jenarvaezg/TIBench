"""The 6 base factions of TI4-Lite v1."""

from __future__ import annotations

from dataclasses import dataclass

from tibench.rules.types import FactionId, UnitType


@dataclass(frozen=True, slots=True)
class PlanetDef:
    planet_id: str
    name: str
    resources: int
    influence: int
    trait: str | None = None
    tech_specialty: str | None = None


@dataclass(frozen=True, slots=True)
class FactionDef:
    faction_id: FactionId
    name: str
    short_name: str
    color_hex: str
    commodities: int
    home_system_id: str
    home_planets: tuple[PlanetDef, ...]
    starting_techs: tuple[str, ...]
    starting_space_units: dict[UnitType, int]
    starting_ground_units: dict[str, dict[UnitType, int]]  # planet_id -> units
    flagship_name: str
    abilities: tuple[str, ...]


FACTIONS: dict[FactionId, FactionDef] = {
    FactionId.SOL: FactionDef(
        faction_id=FactionId.SOL,
        name="The Federation of Sol",
        short_name="Sol",
        color_hex="#3b82f6",
        commodities=4,
        home_system_id="home_sol",
        home_planets=(PlanetDef("jord", "Jord", resources=4, influence=2),),
        starting_techs=("neural_motivator", "antimass_deflectors"),
        starting_space_units={
            UnitType.CARRIER: 2,
            UnitType.DESTROYER: 1,
            UnitType.FIGHTER: 3,
        },
        starting_ground_units={
            "jord": {UnitType.INFANTRY: 5, UnitType.SPACE_DOCK: 1},
        },
        flagship_name="Genesis",
        abilities=(
            "Orbital Drop: Component action, spend 1 strategy token to place 2 infantry on a planet you control.",
            "Versatile: Gain 1 additional command token during the Status Phase (+3 total).",
        ),
    ),
    FactionId.HACAN: FactionDef(
        faction_id=FactionId.HACAN,
        name="The Emirates of Hacan",
        short_name="Hacan",
        color_hex="#f59e0b",
        commodities=6,
        home_system_id="home_hacan",
        home_planets=(
            PlanetDef("arretze", "Arretze", resources=2, influence=0),
            PlanetDef("hercant", "Hercant", resources=1, influence=1),
            PlanetDef("kamdorn", "Kamdorn", resources=0, influence=1),
        ),
        starting_techs=("antimass_deflectors", "sarween_tools"),
        starting_space_units={
            UnitType.CARRIER: 2,
            UnitType.CRUISER: 1,
            UnitType.FIGHTER: 2,
        },
        starting_ground_units={
            "arretze": {UnitType.INFANTRY: 1, UnitType.SPACE_DOCK: 1},
            "hercant": {UnitType.INFANTRY: 2},
            "kamdorn": {UnitType.INFANTRY: 1},
        },
        flagship_name="Wrath of Kenara",
        abilities=(
            "Masters of Trade: Do not spend a strategy token for Trade secondary.",
            "Guild Ships: May transact with non-neighbor players.",
            "Arbiters: May include action cards in transactions.",
        ),
    ),
    FactionId.BARONY: FactionDef(
        faction_id=FactionId.BARONY,
        name="The Barony of Letnev",
        short_name="Barony",
        color_hex="#ef4444",
        commodities=2,
        home_system_id="home_barony",
        home_planets=(
            PlanetDef("arc_prime", "Arc Prime", resources=4, influence=0),
            PlanetDef("wren_terra", "Wren Terra", resources=2, influence=1),
        ),
        starting_techs=("antimass_deflectors", "plasma_scoring"),
        starting_space_units={
            UnitType.DREADNOUGHT: 1,
            UnitType.CARRIER: 1,
            UnitType.DESTROYER: 1,
            UnitType.FIGHTER: 1,
        },
        starting_ground_units={
            "arc_prime": {UnitType.INFANTRY: 2, UnitType.SPACE_DOCK: 1},
            "wren_terra": {UnitType.INFANTRY: 1},
        },
        flagship_name="Arc Secundus",
        abilities=(
            "Munitions Reserves: Start of space combat round, spend 2 trade goods to reroll missed combat dice.",
            "Armada: Maximum ships in a system equals Fleet Pool + 2.",
        ),
    ),
    FactionId.JOL_NAR: FactionDef(
        faction_id=FactionId.JOL_NAR,
        name="The Universities of Jol-Nar",
        short_name="Jol-Nar",
        color_hex="#a855f7",
        commodities=4,
        home_system_id="home_jol_nar",
        home_planets=(
            PlanetDef("jol", "Jol", resources=1, influence=2),
            PlanetDef("nar", "Nar", resources=2, influence=3),
        ),
        starting_techs=(
            "neural_motivator",
            "antimass_deflectors",
            "sarween_tools",
            "plasma_scoring",
        ),
        starting_space_units={
            UnitType.DREADNOUGHT: 1,
            UnitType.CARRIER: 2,
            UnitType.FIGHTER: 1,
        },
        starting_ground_units={
            "jol": {UnitType.INFANTRY: 1, UnitType.PDS: 1},
            "nar": {UnitType.INFANTRY: 1, UnitType.PDS: 1, UnitType.SPACE_DOCK: 1},
        },
        flagship_name="J.N.S. Hylarim",
        abilities=(
            "Fragile: Apply -1 to all combat rolls.",
            "Brilliant: When resolving Technology secondary, may resolve primary instead.",
            "Analytical: Ignore 1 prerequisite when researching non-unit-upgrade technologies.",
        ),
    ),
    FactionId.SARDAKK: FactionDef(
        faction_id=FactionId.SARDAKK,
        name="Sardakk N'orr",
        short_name="Sardakk",
        color_hex="#f97316",
        commodities=3,
        home_system_id="home_sardakk",
        home_planets=(
            PlanetDef("tren_lak", "Tren'lak", resources=1, influence=0),
            PlanetDef("quinarra", "Quinarra", resources=3, influence=1),
        ),
        starting_techs=(),
        starting_space_units={
            UnitType.CARRIER: 2,
            UnitType.CRUISER: 1,
        },
        starting_ground_units={
            "tren_lak": {UnitType.INFANTRY: 2, UnitType.PDS: 1},
            "quinarra": {UnitType.INFANTRY: 3, UnitType.SPACE_DOCK: 1},
        },
        flagship_name="C'Morran N'orr",
        abilities=("Unrelenting: Apply +1 to all combat rolls.",),
    ),
    FactionId.XXCHA: FactionDef(
        faction_id=FactionId.XXCHA,
        name="The Xxcha Kingdom",
        short_name="Xxcha",
        color_hex="#10b981",
        commodities=4,
        home_system_id="home_xxcha",
        home_planets=(
            PlanetDef("archon_ren", "Archon Ren", resources=2, influence=3),
            PlanetDef("archon_tau", "Archon Tau", resources=1, influence=1),
        ),
        starting_techs=("graviton_laser_system",),
        starting_space_units={
            UnitType.CARRIER: 1,
            UnitType.CRUISER: 2,
            UnitType.FIGHTER: 3,
        },
        starting_ground_units={
            "archon_ren": {UnitType.INFANTRY: 2, UnitType.PDS: 1, UnitType.SPACE_DOCK: 1},
            "archon_tau": {UnitType.INFANTRY: 2},
        },
        flagship_name="Loncara Ssodu",
        abilities=(
            "Peace Accords: After Diplomacy primary/secondary, gain control of 1 unowned adjacent planet.",
            "Quash: When an agenda is revealed, spend 1 strategy token to discard it and reveal another.",
        ),
    ),
    FactionId.WINNU: FactionDef(
        faction_id=FactionId.WINNU,
        name="The Winnu",
        short_name="Winnu",
        color_hex="#ec4899",
        commodities=3,
        home_system_id="home_winnu",
        home_planets=(PlanetDef("winnu", "Winnu", resources=3, influence=4),),
        starting_techs=("sarween_tools",),
        starting_space_units={
            UnitType.CARRIER: 1,
            UnitType.CRUISER: 1,
            UnitType.FIGHTER: 2,
        },
        starting_ground_units={
            "winnu": {UnitType.INFANTRY: 2, UnitType.PDS: 1, UnitType.SPACE_DOCK: 1},
        },
        flagship_name="Salai Sai Corian",
        abilities=(
            "Blood Ties: You do not have to spend influence to remove the custodians token from Mecatol Rex.",
            "Reclamation: After you resolve a tactical action during which you gained control of Mecatol Rex, place 1 PDS and 1 space dock from your reinforcements on Mecatol Rex.",
        ),
    ),
    FactionId.MENTAK: FactionDef(
        faction_id=FactionId.MENTAK,
        name="The Mentak Coalition",
        short_name="Mentak",
        color_hex="#06b6d4",
        commodities=2,
        home_system_id="home_mentak",
        home_planets=(PlanetDef("moll_primus", "Moll Primus", resources=4, influence=1),),
        starting_techs=("sarween_tools", "plasma_scoring"),
        starting_space_units={
            UnitType.CARRIER: 1,
            UnitType.CRUISER: 2,
            UnitType.FIGHTER: 3,
        },
        starting_ground_units={
            "moll_primus": {UnitType.INFANTRY: 4, UnitType.PDS: 1, UnitType.SPACE_DOCK: 1},
        },
        flagship_name="Fourth Moon",
        abilities=(
            "Ambush: At the start of a space combat, roll 1 die for each of up to 2 of your cruisers or destroyers in the system; opponent assigns hits.",
            "Pillage: After 1 of your neighbors gains trade goods or resolves a transaction and has 3 or more trade goods, take 1 of their trade goods or commodities.",
        ),
    ),
    FactionId.MUAAT: FactionDef(
        faction_id=FactionId.MUAAT,
        name="The Embers of Muaat",
        short_name="Muaat",
        color_hex="#be123c",
        commodities=4,
        home_system_id="home_muaat",
        home_planets=(PlanetDef("muaat", "Muaat", resources=4, influence=1),),
        starting_techs=("plasma_scoring",),
        starting_space_units={
            UnitType.WAR_SUN: 1,
            UnitType.FIGHTER: 2,
        },
        starting_ground_units={
            "muaat": {UnitType.INFANTRY: 4, UnitType.SPACE_DOCK: 1},
        },
        flagship_name="The Inferno",
        abilities=(
            "Star Forge: Component action, spend 1 strategy token to place 2 fighters or 1 destroyer from reinforcements in a system containing 1 or more of your war suns.",
            "Gashlai Physiology: Your ships can move through supernovas.",
        ),
    ),
}

FACTION_ORDER_6P: tuple[FactionId, ...] = (
    FactionId.SOL,
    FactionId.HACAN,
    FactionId.BARONY,
    FactionId.JOL_NAR,
    FactionId.SARDAKK,
    FactionId.XXCHA,
)

FACTION_ORDER_4P: tuple[FactionId, ...] = (
    FactionId.SOL,
    FactionId.HACAN,
    FactionId.BARONY,
    FactionId.XXCHA,
)
