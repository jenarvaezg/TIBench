"""Curated TI4 base galaxy tiles for 4-player and 6-player deterministic map generation."""

from __future__ import annotations

from dataclasses import dataclass

from tibench.rules.factions import PlanetDef
from tibench.rules.types import AnomalyType, PlanetTrait, TechColor, WormholeType


@dataclass(frozen=True, slots=True)
class TileDef:
    tile_id: str
    kind: str  # "mecatol" | "home" | "blue" | "red"
    planets: tuple[PlanetDef, ...] = ()
    anomaly: AnomalyType | None = None
    wormhole: WormholeType | None = None

    @property
    def total_resources(self) -> int:
        return sum(p.resources for p in self.planets)

    @property
    def total_influence(self) -> int:
        return sum(p.influence for p in self.planets)


MECATOL_TILE = TileDef(
    tile_id="18_mecatol",
    kind="mecatol",
    planets=(PlanetDef("mecatol_rex", "Mecatol Rex", resources=1, influence=6),),
)

# 22 curated Blue Planet Tiles (authentic TI4 base tiles covering all traits and tech specialties)
BLUE_TILES: tuple[TileDef, ...] = (
    TileDef("19", "blue", (PlanetDef("wellon", "Wellon", 1, 2, PlanetTrait.INDUSTRIAL, TechColor.YELLOW),)),
    TileDef("20", "blue", (PlanetDef("vefut_ii", "Vefut II", 2, 2, PlanetTrait.HAZARDOUS),)),
    TileDef("21", "blue", (PlanetDef("thibah", "Thibah", 1, 1, PlanetTrait.INDUSTRIAL, TechColor.BLUE),)),
    TileDef("22", "blue", (PlanetDef("tarmann", "Tar'mann", 1, 1, PlanetTrait.INDUSTRIAL, TechColor.GREEN),)),
    TileDef("23", "blue", (PlanetDef("saudor", "Saudor", 2, 2, PlanetTrait.INDUSTRIAL),)),
    TileDef("24", "blue", (PlanetDef("mehar_xull", "Mehar Xull", 1, 3, PlanetTrait.HAZARDOUS, TechColor.RED),)),
    TileDef("25", "blue", (PlanetDef("quann", "Quann", 2, 1, PlanetTrait.CULTURAL),), wormhole=WormholeType.BETA),
    TileDef("26", "blue", (PlanetDef("lodor", "Lodor", 3, 1, PlanetTrait.CULTURAL),), wormhole=WormholeType.ALPHA),
    TileDef("27", "blue", (
        PlanetDef("new_albion", "New Albion", 1, 1, PlanetTrait.INDUSTRIAL, TechColor.GREEN),
        PlanetDef("starpoint", "Starpoint", 3, 1, PlanetTrait.HAZARDOUS),
    )),
    TileDef("28", "blue", (
        PlanetDef("tequ_ran", "Tequ'ran", 2, 0, PlanetTrait.HAZARDOUS),
        PlanetDef("torkan", "Torkan", 0, 3, PlanetTrait.CULTURAL),
    )),
    TileDef("29", "blue", (
        PlanetDef("qucenn", "Qucen'n", 1, 2, PlanetTrait.INDUSTRIAL),
        PlanetDef("rarron", "Rarron", 0, 3, PlanetTrait.CULTURAL),
    )),
    TileDef("30", "blue", (
        PlanetDef("mellon", "Mellon", 0, 2, PlanetTrait.CULTURAL),
        PlanetDef("zohbat", "Zohbat", 3, 1, PlanetTrait.HAZARDOUS),
    )),
    TileDef("31", "blue", (
        PlanetDef("lazar", "Lazar", 1, 0, PlanetTrait.INDUSTRIAL, TechColor.YELLOW),
        PlanetDef("sakulag", "Sakulag", 2, 1, PlanetTrait.HAZARDOUS),
    )),
    TileDef("32", "blue", (
        PlanetDef("dal_bootha", "Dal Bootha", 0, 2, PlanetTrait.CULTURAL),
        PlanetDef("xxehan", "Xxehan", 1, 1, PlanetTrait.CULTURAL),
    )),
    TileDef("33", "blue", (
        PlanetDef("corneeq", "Corneeq", 1, 2, PlanetTrait.CULTURAL),
        PlanetDef("resculon", "Resculon", 2, 0, PlanetTrait.CULTURAL),
    )),
    TileDef("34", "blue", (
        PlanetDef("centauri", "Centauri", 1, 3, PlanetTrait.CULTURAL),
        PlanetDef("gral", "Gral", 1, 1, PlanetTrait.INDUSTRIAL, TechColor.BLUE),
    )),
    TileDef("35", "blue", (
        PlanetDef("bereg", "Bereg", 3, 1, PlanetTrait.HAZARDOUS),
        PlanetDef("lirta_iv", "Lirta IV", 2, 3, PlanetTrait.HAZARDOUS),
    )),
    TileDef("36", "blue", (
        PlanetDef("arnor", "Arnor", 2, 1, PlanetTrait.INDUSTRIAL),
        PlanetDef("lor", "Lor", 1, 2, PlanetTrait.INDUSTRIAL),
    )),
    TileDef("37", "blue", (
        PlanetDef("arinam", "Arinam", 1, 2, PlanetTrait.INDUSTRIAL),
        PlanetDef("meer", "Meer", 0, 4, PlanetTrait.HAZARDOUS, TechColor.RED),
    )),
    TileDef("38", "blue", (
        PlanetDef("abyz", "Abyz", 3, 0, PlanetTrait.HAZARDOUS),
        PlanetDef("fria", "Fria", 2, 0, PlanetTrait.HAZARDOUS),
    )),
    # Extra blue tiles for rich 6-player slices
    TileDef("59", "blue", (PlanetDef("archon_vail", "Archon Vail", 1, 3, PlanetTrait.HAZARDOUS, TechColor.BLUE),)),
    TileDef("62", "blue", (PlanetDef("sem_lore", "Sem-Lore", 3, 2, PlanetTrait.CULTURAL, TechColor.YELLOW),)),
)

# 12 curated Red Tiles (wormholes, anomalies, and empty space)
RED_TILES: tuple[TileDef, ...] = (
    TileDef("39", "red", wormhole=WormholeType.ALPHA),
    TileDef("40", "red", wormhole=WormholeType.BETA),
    TileDef("41", "red", anomaly=AnomalyType.GRAVITY_RIFT),
    TileDef("42", "red", anomaly=AnomalyType.NEBULA),
    TileDef("43", "red", anomaly=AnomalyType.SUPERNOVA),
    TileDef("44", "red", anomaly=AnomalyType.ASTEROID_FIELD),
    TileDef("45", "red", anomaly=AnomalyType.ASTEROID_FIELD),
    TileDef("46", "red"),
    TileDef("47", "red"),
    TileDef("48", "red"),
    TileDef("49", "red"),
    TileDef("50", "red"),
)
