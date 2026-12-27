"""Strategy cards, action cards, objectives, agendas, and promissory notes for TI4-Lite v1."""

from __future__ import annotations

from dataclasses import dataclass

from tibench.rules.types import (
    AgendaKind,
    AgendaOutcomeType,
    FactionId,
    ObjectiveStage,
    PromissoryNoteType,
    StrategyCardId,
    TimingWindow,
)


@dataclass(frozen=True, slots=True)
class StrategyCardDef:
    card_id: StrategyCardId
    name: str
    initiative: int
    primary_summary: str
    secondary_summary: str


STRATEGY_CARDS: dict[StrategyCardId, StrategyCardDef] = {
    StrategyCardId.LEADERSHIP: StrategyCardDef(
        card_id=StrategyCardId.LEADERSHIP,
        name="Leadership",
        initiative=1,
        primary_summary="Gain 3 command tokens; may spend 3 influence per additional command token.",
        secondary_summary="Spend 3 influence per command token (no strategy token required).",
    ),
    StrategyCardId.DIPLOMACY: StrategyCardDef(
        card_id=StrategyCardId.DIPLOMACY,
        name="Diplomacy",
        initiative=2,
        primary_summary="Choose a non-Mecatol system you control (others place 1 command token there); ready up to 2 planets.",
        secondary_summary="Spend 1 strategy token to ready up to 2 exhausted planets.",
    ),
    StrategyCardId.POLITICS: StrategyCardDef(
        card_id=StrategyCardId.POLITICS,
        name="Politics",
        initiative=3,
        primary_summary="Choose a new Speaker (other than current), draw 2 action cards, look at top 2 agendas.",
        secondary_summary="Spend 1 strategy token to draw 2 action cards.",
    ),
    StrategyCardId.CONSTRUCTION: StrategyCardDef(
        card_id=StrategyCardId.CONSTRUCTION,
        name="Construction",
        initiative=4,
        primary_summary="Place 1 PDS or 1 Space Dock on a controlled planet, plus 1 additional PDS.",
        secondary_summary="Spend 1 strategy token (placed in system) to build 1 PDS or 1 Space Dock.",
    ),
    StrategyCardId.TRADE: StrategyCardDef(
        card_id=StrategyCardId.TRADE,
        name="Trade",
        initiative=5,
        primary_summary="Gain 3 trade goods, replenish commodities, choose players who may resolve secondary for free.",
        secondary_summary="Spend 1 strategy token (or free if chosen / Hacan) to replenish commodities.",
    ),
    StrategyCardId.WARFARE: StrategyCardDef(
        card_id=StrategyCardId.WARFARE,
        name="Warfare",
        initiative=6,
        primary_summary="Remove 1 of your command tokens from the board and gain it in a pool of your choice; then redistribute your command tokens.",
        secondary_summary="Spend 1 strategy token to produce units in your Home System without activating it.",
    ),
    StrategyCardId.TECHNOLOGY: StrategyCardDef(
        card_id=StrategyCardId.TECHNOLOGY,
        name="Technology",
        initiative=7,
        primary_summary="Research 1 technology for free; may spend 6 resources to research a second.",
        secondary_summary="Spend 1 strategy token and 4 resources to research 1 technology.",
    ),
    StrategyCardId.IMPERIAL: StrategyCardDef(
        card_id=StrategyCardId.IMPERIAL,
        name="Imperial",
        initiative=8,
        primary_summary="Score 1 public objective immediately; gain 1 VP if you control Mecatol Rex, else draw 1 secret objective.",
        secondary_summary="Spend 1 strategy token to draw 1 secret objective.",
    ),
}


@dataclass(frozen=True, slots=True)
class ActionCardDef:
    card_id: str
    name: str
    copies: int
    timing: TimingWindow
    description: str
    rider_reward: str | None = None


ACTION_CARDS: dict[str, ActionCardDef] = {
    "sabotage": ActionCardDef(
        "sabotage", "Sabotage", 4, TimingWindow.ON_ACTION_CARD_PLAYED,
        "Cancel an action card that was just played.",
    ),
    "direct_hit": ActionCardDef(
        "direct_hit", "Direct Hit", 4, TimingWindow.ON_SUSTAIN_DAMAGE,
        "Destroy a ship that just used Sustain Damage (unless Dreadnought II).",
    ),
    "morale_boost": ActionCardDef(
        "morale_boost", "Morale Boost", 2, TimingWindow.START_OF_COMBAT_ROUND,
        "+1 to all your combat rolls during this combat round.",
    ),
    "shields_holding": ActionCardDef(
        "shields_holding", "Shields Holding", 2, TimingWindow.BEFORE_ASSIGN_HITS,
        "Cancel up to 2 hits during space combat.",
    ),
    "skilled_retreat": ActionCardDef(
        "skilled_retreat", "Skilled Retreat", 2, TimingWindow.START_OF_COMBAT_ROUND,
        "Move all your ships from combat to an adjacent system without enemy ships and place a command token there.",
    ),
    "flank_speed": ActionCardDef(
        "flank_speed", "Flank Speed", 2, TimingWindow.AFTER_SYSTEM_ACTIVATION,
        "+1 movement value to all your ships during this tactical action.",
    ),
    "unexpected_action": ActionCardDef(
        "unexpected_action", "Unexpected Action", 2, TimingWindow.COMPONENT_ACTION,
        "Remove 1 of your command tokens from the board and return it to reinforcements.",
    ),
    "imperial_rider": ActionCardDef(
        "imperial_rider", "Imperial Rider", 2, TimingWindow.AFTER_AGENDA_REVEALED,
        "You cannot vote on this agenda. Predict aloud an outcome of this agenda. If your prediction is correct, gain 1 victory point.",
        rider_reward="vp",
    ),
    "mining_initiative": ActionCardDef(
        "mining_initiative", "Mining Initiative", 1, TimingWindow.COMPONENT_ACTION,
        "Gain trade goods equal to the highest resource value among planets you control.",
    ),
    "focused_research": ActionCardDef(
        "focused_research", "Focused Research", 1, TimingWindow.COMPONENT_ACTION,
        "Spend 4 trade goods to research 1 technology.",
    ),
    "rise_of_a_messiah": ActionCardDef(
        "rise_of_a_messiah", "Rise of a Messiah", 1, TimingWindow.COMPONENT_ACTION,
        "Place 1 infantry on each planet you control.",
    ),
    "uprising": ActionCardDef(
        "uprising", "Uprising", 1, TimingWindow.COMPONENT_ACTION,
        "Exhaust all planets of another player in a non-home system and gain trade goods equal to their resources.",
    ),
    "signal_jamming": ActionCardDef(
        "signal_jamming", "Signal Jamming", 1, TimingWindow.COMPONENT_ACTION,
        "Place 1 command token from another player's reinforcements into a non-home system.",
    ),
    "cripple_defenses": ActionCardDef(
        "cripple_defenses", "Cripple Defenses", 1, TimingWindow.START_OF_INVASION,
        "Destroy all PDS units on 1 planet in the active system.",
    ),
    "parley": ActionCardDef(
        "parley", "Parley", 1, TimingWindow.ON_COMMIT_GROUND_FORCES,
        "Return enemy ground forces committed to a planet back to the space area.",
    ),
    "public_disgrace": ActionCardDef(
        "public_disgrace", "Public Disgrace", 1, TimingWindow.ON_STRATEGY_CARD_PICKED,
        "Force a player who just chose a strategy card to choose a different one.",
    ),
    "veto": ActionCardDef(
        "veto", "Veto", 1, TimingWindow.WHEN_AGENDA_REVEALED,
        "Discard the revealed agenda and reveal a new one.",
    ),
    "bribery": ActionCardDef(
        "bribery", "Bribery", 1, TimingWindow.AFTER_SPEAKER_VOTES,
        "Spend any number of trade goods to cast that many additional votes for the outcome you voted for.",
    ),
    # 7 additional TI4 base Agenda Riders (lite-2, #25)
    "leadership_rider": ActionCardDef(
        "leadership_rider", "Leadership Rider", 1, TimingWindow.AFTER_AGENDA_REVEALED,
        "You cannot vote on this agenda. Predict aloud an outcome of this agenda. If your prediction is correct, gain 3 command tokens.",
        rider_reward="command_tokens",
    ),
    "diplomacy_rider": ActionCardDef(
        "diplomacy_rider", "Diplomacy Rider", 1, TimingWindow.AFTER_AGENDA_REVEALED,
        "You cannot vote on this agenda. Predict aloud an outcome of this agenda. If your prediction is correct, choose 1 system that contains a planet you control. Each other player places a command token from their reinforcements in that system.",
        rider_reward="diplomacy_lock",
    ),
    "politics_rider": ActionCardDef(
        "politics_rider", "Politics Rider", 1, TimingWindow.AFTER_AGENDA_REVEALED,
        "You cannot vote on this agenda. Predict aloud an outcome of this agenda. If your prediction is correct, draw 3 action cards and gain the speaker token.",
        rider_reward="politics",
    ),
    "construction_rider": ActionCardDef(
        "construction_rider", "Construction Rider", 1, TimingWindow.AFTER_AGENDA_REVEALED,
        "You cannot vote on this agenda. Predict aloud an outcome of this agenda. If your prediction is correct, place 1 space dock from your reinforcements on a planet you control.",
        rider_reward="space_dock",
    ),
    "trade_rider": ActionCardDef(
        "trade_rider", "Trade Rider", 1, TimingWindow.AFTER_AGENDA_REVEALED,
        "You cannot vote on this agenda. Predict aloud an outcome of this agenda. If your prediction is correct, gain 5 trade goods.",
        rider_reward="trade_goods",
    ),
    "warfare_rider": ActionCardDef(
        "warfare_rider", "Warfare Rider", 1, TimingWindow.AFTER_AGENDA_REVEALED,
        "You cannot vote on this agenda. Predict aloud an outcome of this agenda. If your prediction is correct, place 1 dreadnought from your reinforcements in a system that contains 1 or more of your ships.",
        rider_reward="dreadnought",
    ),
    "technology_rider": ActionCardDef(
        "technology_rider", "Technology Rider", 1, TimingWindow.AFTER_AGENDA_REVEALED,
        "You cannot vote on this agenda. Predict aloud an outcome of this agenda. If your prediction is correct, research 1 technology.",
        rider_reward="technology",
    ),
    # 10 additional TI4 base Action Cards on existing windows (lite-2, #26)
    "economic_initiative": ActionCardDef(
        "economic_initiative", "Economic Initiative", 1, TimingWindow.COMPONENT_ACTION,
        "ACTION: Ready each cultural planet you control.",
    ),
    "industrial_initiative": ActionCardDef(
        "industrial_initiative", "Industrial Initiative", 1, TimingWindow.COMPONENT_ACTION,
        "ACTION: Gain 1 trade good for each industrial planet you control.",
    ),
    "lucky_shot": ActionCardDef(
        "lucky_shot", "Lucky Shot", 1, TimingWindow.COMPONENT_ACTION,
        "ACTION: Destroy 1 dreadnought, cruiser, or destroyer in a system that contains a planet you control.",
    ),
    "repeal_law": ActionCardDef(
        "repeal_law", "Repeal Law", 1, TimingWindow.COMPONENT_ACTION,
        "ACTION: Discard 1 law from play.",
    ),
    "emergency_repairs": ActionCardDef(
        "emergency_repairs", "Emergency Repairs", 1, TimingWindow.START_OF_COMBAT_ROUND,
        "At the start or end of a combat round: Repair all of your units that have SUSTAIN DAMAGE in the active system.",
    ),
    "bunker": ActionCardDef(
        "bunker", "Bunker", 1, TimingWindow.START_OF_INVASION,
        "At the start of an invasion: During this invasion, apply -4 to the result of each BOMBARDMENT roll against planets you control.",
    ),
    "disable": ActionCardDef(
        "disable", "Disable", 1, TimingWindow.START_OF_INVASION,
        "At the start of an invasion in a system that contains 1 or more of your opponents' PDS units: Your opponents' PDS units lose PLANETARY SHIELD and SPACE CANNON during this invasion.",
    ),
    "fire_team": ActionCardDef(
        "fire_team", "Fire Team", 1, TimingWindow.START_OF_INVASION,
        "During ground combat in this invasion: Reroll any missed ground combat dice in the first round.",
    ),
    "maneuvering_jets": ActionCardDef(
        "maneuvering_jets", "Maneuvering Jets", 2, TimingWindow.BEFORE_ASSIGN_HITS,
        "Before you assign hits produced by another player's SPACE CANNON roll: Cancel 1 hit.",
    ),
    "distinguished_councilor": ActionCardDef(
        "distinguished_councilor", "Distinguished Councilor", 1, TimingWindow.AFTER_SPEAKER_VOTES,
        "After you cast votes on an outcome of an agenda: Cast 5 additional votes for that outcome.",
    ),
}

RIDER_CARD_ORDER: tuple[str, ...] = tuple(
    cid for cid, cdef in ACTION_CARDS.items() if cdef.rider_reward is not None
)
RIDER_CARD_IDS: frozenset[str] = frozenset(RIDER_CARD_ORDER)


@dataclass(frozen=True, slots=True)
class ObjectiveDef:
    objective_id: str
    name: str
    stage: ObjectiveStage
    vp: int
    description: str
    spend_resources: int = 0
    spend_influence: int = 0
    spend_trade_goods: int = 0
    spend_tokens: int = 0


OBJECTIVES: dict[str, ObjectiveDef] = {
    # 10 Stage I Public Objectives (1 VP)
    "corner_the_market": ObjectiveDef(
        "corner_the_market", "Corner the Market", ObjectiveStage.STAGE_I, 1,
        "Control 4 planets that each have the same trait.",
    ),
    "develop_weaponry": ObjectiveDef(
        "develop_weaponry", "Develop Weaponry", ObjectiveStage.STAGE_I, 1,
        "Own 2 unit upgrade technologies.",
    ),
    "diversify_research": ObjectiveDef(
        "diversify_research", "Diversify Research", ObjectiveStage.STAGE_I, 1,
        "Own 2 technologies in each of 2 different colors.",
    ),
    "erect_a_monument": ObjectiveDef(
        "erect_a_monument", "Erect a Monument", ObjectiveStage.STAGE_I, 1,
        "Spend 8 resources.", spend_resources=8,
    ),
    "expand_borders": ObjectiveDef(
        "expand_borders", "Expand Borders", ObjectiveStage.STAGE_I, 1,
        "Control 6 planets in non-home systems.",
    ),
    "found_research_outposts": ObjectiveDef(
        "found_research_outposts", "Found Research Outposts", ObjectiveStage.STAGE_I, 1,
        "Control 3 planets that have technology specialties.",
    ),
    "intimidate_council": ObjectiveDef(
        "intimidate_council", "Intimidate Council", ObjectiveStage.STAGE_I, 1,
        "Have 1 or more ships in 2 systems adjacent to Mecatol Rex.",
    ),
    "lead_from_the_front": ObjectiveDef(
        "lead_from_the_front", "Lead from the Front", ObjectiveStage.STAGE_I, 1,
        "Spend a total of 3 tokens from your tactic and/or strategy pools.", spend_tokens=3,
    ),
    "negotiate_trade_routes": ObjectiveDef(
        "negotiate_trade_routes", "Negotiate Trade Routes", ObjectiveStage.STAGE_I, 1,
        "Spend 5 trade goods.", spend_trade_goods=5,
    ),
    "sway_the_council": ObjectiveDef(
        "sway_the_council", "Sway the Council", ObjectiveStage.STAGE_I, 1,
        "Spend 8 influence.", spend_influence=8,
    ),
    # 10 Stage II Public Objectives (2 VP)
    "centralize_galactic_trade": ObjectiveDef(
        "centralize_galactic_trade", "Centralize Galactic Trade", ObjectiveStage.STAGE_II, 2,
        "Spend 10 trade goods.", spend_trade_goods=10,
    ),
    "conquer_the_weak": ObjectiveDef(
        "conquer_the_weak", "Conquer the Weak", ObjectiveStage.STAGE_II, 2,
        "Control 1 planet that is in another player's home system.",
    ),
    "form_galactic_brain_trust": ObjectiveDef(
        "form_galactic_brain_trust", "Form Galactic Brain Trust", ObjectiveStage.STAGE_II, 2,
        "Control 5 planets that have technology specialties.",
    ),
    "found_a_golden_age": ObjectiveDef(
        "found_a_golden_age", "Found a Golden Age", ObjectiveStage.STAGE_II, 2,
        "Spend 16 resources.", spend_resources=16,
    ),
    "galvanize_the_people": ObjectiveDef(
        "galvanize_the_people", "Galvanize the People", ObjectiveStage.STAGE_II, 2,
        "Spend a total of 6 tokens from your tactic and/or strategy pools.", spend_tokens=6,
    ),
    "manipulate_galactic_law": ObjectiveDef(
        "manipulate_galactic_law", "Manipulate Galactic Law", ObjectiveStage.STAGE_II, 2,
        "Spend 16 influence.", spend_influence=16,
    ),
    "master_the_sciences": ObjectiveDef(
        "master_the_sciences", "Master the Sciences", ObjectiveStage.STAGE_II, 2,
        "Own 2 technologies in each of the 4 colors.",
    ),
    "revolutionize_warfare": ObjectiveDef(
        "revolutionize_warfare", "Revolutionize Warfare", ObjectiveStage.STAGE_II, 2,
        "Own 3 unit upgrade technologies.",
    ),
    "subdue_the_galaxy": ObjectiveDef(
        "subdue_the_galaxy", "Subdue the Galaxy", ObjectiveStage.STAGE_II, 2,
        "Control 11 planets in non-home systems.",
    ),
    "unify_the_colonies": ObjectiveDef(
        "unify_the_colonies", "Unify the Colonies", ObjectiveStage.STAGE_II, 2,
        "Control 6 planets that each have the same trait.",
    ),
    # 5 Action Phase Secret Objectives (1 VP)
    "destroy_their_greatest_ship": ObjectiveDef(
        "destroy_their_greatest_ship", "Destroy Their Greatest Ship", ObjectiveStage.SECRET_ACTION, 1,
        "Destroy another player's Flagship.",
    ),
    "spark_a_rebellion": ObjectiveDef(
        "spark_a_rebellion", "Spark a Rebellion", ObjectiveStage.SECRET_ACTION, 1,
        "Win a combat against a player who has the most victory points.",
    ),
    "make_an_example_of_their_world": ObjectiveDef(
        "make_an_example_of_their_world", "Make an Example of Their World", ObjectiveStage.SECRET_ACTION, 1,
        "Use Bombardment to destroy the last of a player's ground forces on a planet.",
    ),
    "turn_their_fleets_to_dust": ObjectiveDef(
        "turn_their_fleets_to_dust", "Turn Their Fleets to Dust", ObjectiveStage.SECRET_ACTION, 1,
        "Use Space Cannon to destroy the last of a player's non-fighter ships in the active system.",
    ),
    "unveil_flagship": ObjectiveDef(
        "unveil_flagship", "Unveil Flagship", ObjectiveStage.SECRET_ACTION, 1,
        "Win a space combat in a system that contains your Flagship.",
    ),
    # 5 Status Phase Secret Objectives (1 VP)
    "become_the_gatekeeper": ObjectiveDef(
        "become_the_gatekeeper", "Become the Gatekeeper", ObjectiveStage.SECRET_STATUS, 1,
        "Have 1 or more ships in a system with an alpha wormhole and 1 or more ships in a system with a beta wormhole.",
    ),
    "control_the_region": ObjectiveDef(
        "control_the_region", "Control the Region", ObjectiveStage.SECRET_STATUS, 1,
        "Have 1 or more ships in 6 systems.",
    ),
    "occupy_the_seat_of_the_empire": ObjectiveDef(
        "occupy_the_seat_of_the_empire", "Occupy the Seat of the Empire", ObjectiveStage.SECRET_STATUS, 1,
        "Control Mecatol Rex and have 3 or more ships in its system.",
    ),
    "learn_the_secrets_of_the_cosmos": ObjectiveDef(
        "learn_the_secrets_of_the_cosmos", "Learn the Secrets of the Cosmos", ObjectiveStage.SECRET_STATUS, 1,
        "Have 1 or more ships in 3 systems that are each adjacent to an anomaly.",
    ),
    "form_a_spy_network": ObjectiveDef(
        "form_a_spy_network", "Form a Spy Network", ObjectiveStage.SECRET_STATUS, 1,
        "Have 5 or more action cards in your hand.",
    ),
    # 9 additional TI4 base Status Phase Secret Objectives (lite-2, #24)
    "cut_supply_lines": ObjectiveDef(
        "cut_supply_lines", "Cut Supply Lines", ObjectiveStage.SECRET_STATUS, 1,
        "Have 1 or more ships in the same system as another player's space dock.",
    ),
    "establish_a_perimeter": ObjectiveDef(
        "establish_a_perimeter", "Establish a Perimeter", ObjectiveStage.SECRET_STATUS, 1,
        "Have 4 PDS units on the game board.",
    ),
    "forge_an_alliance": ObjectiveDef(
        "forge_an_alliance", "Forge an Alliance", ObjectiveStage.SECRET_STATUS, 1,
        "Control 4 cultural planets.",
    ),
    "fuel_the_war_machine": ObjectiveDef(
        "fuel_the_war_machine", "Fuel the War Machine", ObjectiveStage.SECRET_STATUS, 1,
        "Have 3 space docks on the game board.",
    ),
    "gather_a_mighty_fleet": ObjectiveDef(
        "gather_a_mighty_fleet", "Gather a Mighty Fleet", ObjectiveStage.SECRET_STATUS, 1,
        "Have 5 dreadnoughts on the game board.",
    ),
    "master_the_laws_of_physics": ObjectiveDef(
        "master_the_laws_of_physics", "Master the Laws of Physics", ObjectiveStage.SECRET_STATUS, 1,
        "Own 4 technologies of the same color.",
    ),
    "mine_rare_metals": ObjectiveDef(
        "mine_rare_metals", "Mine Rare Metals", ObjectiveStage.SECRET_STATUS, 1,
        "Control 4 hazardous planets.",
    ),
    "monopolize_production": ObjectiveDef(
        "monopolize_production", "Monopolize Production", ObjectiveStage.SECRET_STATUS, 1,
        "Control 4 industrial planets.",
    ),
    "threaten_enemies": ObjectiveDef(
        "threaten_enemies", "Threaten Enemies", ObjectiveStage.SECRET_STATUS, 1,
        "Have 1 or more ships in a system that is adjacent to another player's home system.",
    ),
    "adapt_new_strategies": ObjectiveDef(
        "adapt_new_strategies", "Adapt New Strategies", ObjectiveStage.SECRET_STATUS, 1,
        "Own 2 faction technologies.",
    ),
}


@dataclass(frozen=True, slots=True)
class AgendaDef:
    agenda_id: str
    name: str
    kind: AgendaKind
    outcome_type: AgendaOutcomeType
    description: str


AGENDAS: dict[str, AgendaDef] = {
    # 7 Laws
    "anti_intellectual_revolution": AgendaDef(
        "anti_intellectual_revolution", "Anti-Intellectual Revolution", AgendaKind.LAW, AgendaOutcomeType.FOR_AGAINST,
        "FOR: After a player researches a technology, they must exhaust 1 planet if able. AGAINST: Each player with ≥3 techs loses 1 TG.",
    ),
    "fleet_regulations": AgendaDef(
        "fleet_regulations", "Fleet Regulations", AgendaKind.LAW, AgendaOutcomeType.FOR_AGAINST,
        "FOR: Players cannot have more than 4 tokens in their Fleet Pool. AGAINST: Each player gains 1 command token in Fleet Pool.",
    ),
    "holy_planet_of_ixth": AgendaDef(
        "holy_planet_of_ixth", "Holy Planet of Ixth", AgendaKind.LAW, AgendaOutcomeType.ELECT_PLANET,
        "The controller of the elected planet gains 1 VP (lost if control changes).",
    ),
    "minister_of_commerce": AgendaDef(
        "minister_of_commerce", "Minister of Commerce", AgendaKind.LAW, AgendaOutcomeType.ELECT_PLAYER,
        "The elected player gains this card. After the owner of this card replenishes commodities, they gain 1 trade good for each player that is their neighbor.",
    ),
    "minister_of_peace": AgendaDef(
        "minister_of_peace", "Minister of Peace", AgendaKind.LAW, AgendaOutcomeType.ELECT_PLAYER,
        "The elected player may discard this law to cancel a rival's tactical activation against them.",
    ),
    "enforced_travel_ban": AgendaDef(
        "enforced_travel_ban", "Enforced Travel Ban", AgendaKind.LAW, AgendaOutcomeType.FOR_AGAINST,
        "FOR: Alpha and Beta wormholes have no effect during movement. AGAINST: Players with ships in wormholes gain 1 TG.",
    ),
    "shared_research": AgendaDef(
        "shared_research", "Shared Research", AgendaKind.LAW, AgendaOutcomeType.FOR_AGAINST,
        "FOR: Each player's units can move through nebulae. AGAINST: Speaker places a command token in their home system.",
    ),
    # 8 Directives
    "economic_equality": AgendaDef(
        "economic_equality", "Economic Equality", AgendaKind.DIRECTIVE, AgendaOutcomeType.FOR_AGAINST,
        "FOR: Each player resets trade goods to 5. AGAINST: Each player resets trade goods to 0.",
    ),
    "incentive_program": AgendaDef(
        "incentive_program", "Incentive Program", AgendaKind.DIRECTIVE, AgendaOutcomeType.FOR_AGAINST,
        "FOR: Reveal an additional Stage I public objective. AGAINST: Reveal an additional Stage II public objective.",
    ),
    "mutiny": AgendaDef(
        "mutiny", "Mutiny", AgendaKind.DIRECTIVE, AgendaOutcomeType.FOR_AGAINST,
        "FOR: Each player who voted FOR gains 1 VP. AGAINST: Each player who voted FOR loses 1 VP.",
    ),
    "seed_of_an_empire": AgendaDef(
        "seed_of_an_empire", "Seed of an Empire", AgendaKind.DIRECTIVE, AgendaOutcomeType.FOR_AGAINST,
        "FOR: Players with the most VP gain 1 VP. AGAINST: Players with the fewest VP gain 1 VP.",
    ),
    "subsidized_studies": AgendaDef(
        "subsidized_studies", "Subsidized Studies", AgendaKind.DIRECTIVE, AgendaOutcomeType.FOR_AGAINST,
        "FOR: Players with the fewest technologies gain 1 free eligible tech. AGAINST: Each player with ≥4 techs gains 2 TG.",
    ),
    "arms_reduction": AgendaDef(
        "arms_reduction", "Arms Reduction", AgendaKind.DIRECTIVE, AgendaOutcomeType.FOR_AGAINST,
        "FOR: Players with >2 Dreadnoughts destroy excess down to 2. AGAINST: Each player gains 1 Cruiser in their home system if plastic allows.",
    ),
    "core_mining": AgendaDef(
        "core_mining", "Core Mining", AgendaKind.DIRECTIVE, AgendaOutcomeType.ELECT_PLANET,
        "Destroy half the infantry (rounded up) on the elected planet; its controller gains 4 trade goods.",
    ),
    "colonial_redistribution": AgendaDef(
        "colonial_redistribution", "Colonial Redistribution", AgendaKind.DIRECTIVE, AgendaOutcomeType.ELECT_PLANET,
        "Destroy all infantry on the elected planet; the player with fewest VP gains control of it with 1 infantry.",
    ),
    # 10 additional TI4 base Agendas (5 Laws + 5 Directives, lite-2, #27)
    "conventions_of_war": AgendaDef(
        "conventions_of_war", "Conventions of War", AgendaKind.LAW, AgendaOutcomeType.FOR_AGAINST,
        "FOR: Players cannot use BOMBARDMENT against units that are on cultural planets. AGAINST: Each player that voted 'Against' discards all of their action cards.",
    ),
    "executive_sanctions": AgendaDef(
        "executive_sanctions", "Executive Sanctions", AgendaKind.LAW, AgendaOutcomeType.FOR_AGAINST,
        "FOR: Each player can have a maximum of 3 action cards in their hand. AGAINST: Each player discards 1 random action card from their hand.",
    ),
    "minister_of_exploration": AgendaDef(
        "minister_of_exploration", "Minister of Exploration", AgendaKind.LAW, AgendaOutcomeType.ELECT_PLAYER,
        "The elected player gains this card. When the owner of this card gains control of a planet, they gain 1 trade good.",
    ),
    "minister_of_policy": AgendaDef(
        "minister_of_policy", "Minister of Policy", AgendaKind.LAW, AgendaOutcomeType.ELECT_PLAYER,
        "The elected player gains this card. At the end of the status phase, the owner of this card draws 1 action card.",
    ),
    "regulated_conscription": AgendaDef(
        "regulated_conscription", "Regulated Conscription", AgendaKind.LAW, AgendaOutcomeType.FOR_AGAINST,
        "FOR: When a player produces units, they produce only 1 fighter and infantry for its cost instead of 2. AGAINST: No effect.",
    ),
    "archived_secret": AgendaDef(
        "archived_secret", "Archived Secret", AgendaKind.DIRECTIVE, AgendaOutcomeType.ELECT_PLAYER,
        "The elected player draws 1 secret objective.",
    ),
    "compensated_disarmament": AgendaDef(
        "compensated_disarmament", "Compensated Disarmament", AgendaKind.DIRECTIVE, AgendaOutcomeType.ELECT_PLANET,
        "Destroy each ground force on the elected planet; for each unit that was destroyed, the player who controls that planet gains 1 trade good.",
    ),
    "public_execution": AgendaDef(
        "public_execution", "Public Execution", AgendaKind.DIRECTIVE, AgendaOutcomeType.ELECT_PLAYER,
        "The elected player discards all of their action cards. If they have the speaker token, they give it to the player on their left. The elected player cannot vote on any agendas during this agenda phase.",
    ),
    "swords_to_plowshares": AgendaDef(
        "swords_to_plowshares", "Swords to Plowshares", AgendaKind.DIRECTIVE, AgendaOutcomeType.FOR_AGAINST,
        "FOR: Each player destroys half of their infantry on each planet they control, rounded up, and gains trade goods equal to the number destroyed. AGAINST: Each player places 1 infantry from their reinforcements on each planet they control.",
    ),
    "unconventional_measures": AgendaDef(
        "unconventional_measures", "Unconventional Measures", AgendaKind.DIRECTIVE, AgendaOutcomeType.FOR_AGAINST,
        "FOR: Each player that voted 'For' draws 2 action cards. AGAINST: Each player that voted 'For' discards all of their action cards.",
    ),
    # lite-3 War Sun agenda (#29)
    "publicize_weapon_schematics": AgendaDef(
        "publicize_weapon_schematics", "Publicize Weapon Schematics", AgendaKind.LAW, AgendaOutcomeType.FOR_AGAINST,
        "FOR: If any player owns a war sun technology, all players ignore all prerequisites on war sun technologies; all war suns lose Sustain Damage. AGAINST: Each player that owns a war sun technology discards all of their action cards.",
    ),
}


PROMISSORY_NOTES: dict[PromissoryNoteType, str] = {
    PromissoryNoteType.SUPPORT_FOR_THE_THRONE: "Holder gains +1 VP while held; returned (losing 1 VP) if holder activates a system with issuer's units.",
    PromissoryNoteType.CEASEFIRE: "When issuer activates a system with holder's units, holder may play this to prevent issuer from moving ships into it.",
    PromissoryNoteType.TRADE_AGREEMENT: "When issuer replenishes commodities, all commodities go to holder as trade goods and note returns.",
    PromissoryNoteType.POLITICAL_SECRET: "When an agenda is revealed, holder may play this to prevent issuer from voting or playing action cards on it.",
    # 9 Faction Promissory Notes (lite-3+)
    PromissoryNoteType.MILITARY_SUPPORT: "At the start of Sol's turn: remove 1 token from Sol's strategy pool (if able), place 2 infantry on a planet you control, and return this note.",
    PromissoryNoteType.TRADE_CONVOYS: "ACTION: Place face-up in your play area to transact with non-neighbors. Returned to Hacan if you activate a system with Hacan's units.",
    PromissoryNoteType.WAR_FUNDING: "During space combat: reroll all of your opponent's dice and any number of your own missed dice, then return this note to Barony.",
    PromissoryNoteType.RESEARCH_AGREEMENT: "After Jol-Nar researches a non-faction technology: gain that technology and return this note to Jol-Nar.",
    PromissoryNoteType.TEKKLAR_LEGION: "At the start of an invasion combat: +1 to your ground combat rolls (and -1 to Sardakk's if fighting Sardakk), then return this note to Sardakk.",
    PromissoryNoteType.POLITICAL_FAVOR: "When an agenda is revealed: remove 1 token from Xxcha's strategy pool, discard and replace the agenda, then return this note to Xxcha.",
    PromissoryNoteType.ACQUIESCENCE: "When Winnu resolves a strategic action: resolve the secondary without spending or placing a command token, then return this note to Winnu.",
    PromissoryNoteType.PROMISE_OF_PROTECTION: "ACTION: Place face-up in your play area so Mentak cannot Pillage you. Returned to Mentak if you activate a system with Mentak's units.",
    PromissoryNoteType.FIRES_OF_THE_GASHLAI: "ACTION: Remove 1 token from Muaat's fleet pool, gain your War Sun unit upgrade technology, then return this note to Muaat.",
}

FACTION_PROMISSORY_NOTES: dict[FactionId, PromissoryNoteType] = {
    FactionId.SOL: PromissoryNoteType.MILITARY_SUPPORT,
    FactionId.HACAN: PromissoryNoteType.TRADE_CONVOYS,
    FactionId.BARONY: PromissoryNoteType.WAR_FUNDING,
    FactionId.JOL_NAR: PromissoryNoteType.RESEARCH_AGREEMENT,
    FactionId.SARDAKK: PromissoryNoteType.TEKKLAR_LEGION,
    FactionId.XXCHA: PromissoryNoteType.POLITICAL_FAVOR,
    FactionId.WINNU: PromissoryNoteType.ACQUIESCENCE,
    FactionId.MENTAK: PromissoryNoteType.PROMISE_OF_PROTECTION,
    FactionId.MUAAT: PromissoryNoteType.FIRES_OF_THE_GASHLAI,
}


def build_action_card_deck() -> list[str]:
    """Return the unshuffled list of 30 action card IDs."""
    deck: list[str] = []
    for card_id, card_def in ACTION_CARDS.items():
        deck.extend([card_id] * card_def.copies)
    return deck
