"""Core enumerations and shared type aliases for TI4-Lite v1."""

from __future__ import annotations

from enum import StrEnum


class FactionId(StrEnum):
    SOL = "sol"
    HACAN = "hacan"
    BARONY = "barony"
    JOL_NAR = "jol_nar"
    SARDAKK = "sardakk"
    XXCHA = "xxcha"
    WINNU = "winnu"
    MENTAK = "mentak"
    MUAAT = "muaat"


class UnitType(StrEnum):
    WAR_SUN = "war_sun"
    FLAGSHIP = "flagship"
    DREADNOUGHT = "dreadnought"
    CARRIER = "carrier"
    CRUISER = "cruiser"
    DESTROYER = "destroyer"
    FIGHTER = "fighter"
    INFANTRY = "infantry"
    PDS = "pds"
    SPACE_DOCK = "space_dock"


SHIP_TYPES: frozenset[UnitType] = frozenset(
    {
        UnitType.WAR_SUN,
        UnitType.FLAGSHIP,
        UnitType.DREADNOUGHT,
        UnitType.CARRIER,
        UnitType.CRUISER,
        UnitType.DESTROYER,
        UnitType.FIGHTER,
    }
)

NON_FIGHTER_SHIPS: frozenset[UnitType] = SHIP_TYPES - {UnitType.FIGHTER}

GROUND_FORCE_TYPES: frozenset[UnitType] = frozenset({UnitType.INFANTRY})

STRUCTURE_TYPES: frozenset[UnitType] = frozenset({UnitType.PDS, UnitType.SPACE_DOCK})


class TechColor(StrEnum):
    BLUE = "blue"
    RED = "red"
    YELLOW = "yellow"
    GREEN = "green"
    UNIT_UPGRADE = "unit_upgrade"


class PlanetTrait(StrEnum):
    CULTURAL = "cultural"
    HAZARDOUS = "hazardous"
    INDUSTRIAL = "industrial"


class AnomalyType(StrEnum):
    ASTEROID_FIELD = "asteroid_field"
    NEBULA = "nebula"
    SUPERNOVA = "supernova"
    GRAVITY_RIFT = "gravity_rift"


class WormholeType(StrEnum):
    ALPHA = "alpha"
    BETA = "beta"


class StrategyCardId(StrEnum):
    LEADERSHIP = "leadership"
    DIPLOMACY = "diplomacy"
    POLITICS = "politics"
    CONSTRUCTION = "construction"
    TRADE = "trade"
    WARFARE = "warfare"
    TECHNOLOGY = "technology"
    IMPERIAL = "imperial"


class Phase(StrEnum):
    SETUP = "setup"
    STRATEGY = "strategy"
    ACTION = "action"
    STATUS = "status"
    AGENDA = "agenda"
    GAME_OVER = "game_over"


class TimingWindow(StrEnum):
    COMPONENT_ACTION = "component_action"
    ON_ACTION_CARD_PLAYED = "on_action_card_played"
    ON_SUSTAIN_DAMAGE = "on_sustain_damage"
    START_OF_COMBAT_ROUND = "start_of_combat_round"
    BEFORE_ASSIGN_HITS = "before_assign_hits"
    AFTER_SYSTEM_ACTIVATION = "after_system_activation"
    START_OF_INVASION = "start_of_invasion"
    ON_COMMIT_GROUND_FORCES = "on_commit_ground_forces"
    ON_STRATEGY_CARD_PICKED = "on_strategy_card_picked"
    WHEN_AGENDA_REVEALED = "when_agenda_revealed"
    AFTER_AGENDA_REVEALED = "after_agenda_revealed"
    AFTER_SPEAKER_VOTES = "after_speaker_votes"
    AFTER_PLANET_CLAIMED = "after_planet_claimed"
    END_OF_STRATEGY_PHASE = "end_of_strategy_phase"
    AFTER_COMBAT_ROUND = "after_combat_round"
    AFTER_SPACE_COMBAT = "after_space_combat"
    START_OF_FACTION_TURN = "start_of_faction_turn"
    AFTER_TECH_RESEARCHED = "after_tech_researched"


class ObjectiveStage(StrEnum):
    STAGE_I = "stage_i"
    STAGE_II = "stage_ii"
    SECRET_ACTION = "secret_action"
    SECRET_STATUS = "secret_status"


class AgendaKind(StrEnum):
    LAW = "law"
    DIRECTIVE = "directive"


class AgendaOutcomeType(StrEnum):
    FOR_AGAINST = "for_against"
    ELECT_PLAYER = "elect_player"
    ELECT_PLANET = "elect_planet"


class PromissoryNoteType(StrEnum):
    SUPPORT_FOR_THE_THRONE = "support_for_the_throne"
    CEASEFIRE = "ceasefire"
    TRADE_AGREEMENT = "trade_agreement"
    POLITICAL_SECRET = "political_secret"
    # Faction promissory notes (lite-3+)
    MILITARY_SUPPORT = "military_support"
    TRADE_CONVOYS = "trade_convoys"
    WAR_FUNDING = "war_funding"
    RESEARCH_AGREEMENT = "research_agreement"
    TEKKLAR_LEGION = "tekklar_legion"
    POLITICAL_FAVOR = "political_favor"
    ACQUIESCENCE = "acquiescence"
    PROMISE_OF_PROTECTION = "promise_of_protection"
    FIRES_OF_THE_GASHLAI = "fires_of_the_gashlai"
