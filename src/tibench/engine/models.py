"""Pydantic v2 data models for GameState, Reactive Windows, Transactions, Diplomacy, Actions, and Events."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from tibench.rules.types import (
    AnomalyType,
    FactionId,
    Phase,
    PlanetTrait,
    StrategyCardId,
    TechColor,
    UnitType,
    WormholeType,
)

MAX_NOTE_CHARS = 400  # Same budget as diplomacy messages
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]+")


def sanitize_player_text(text: str | None) -> str | None:
    """Engine-boundary sanitiser for player-authored free text (messages, deal notes).

    Control characters (incl. CR/LF/TAB and Unicode line/paragraph separators) are replaced by a single
    space and runs of whitespace are collapsed, so player text can never span several lines of a prompt
    or forge log/harness lines.
    """
    if text is None:
        return None
    return " ".join(_CONTROL_RE.sub(" ", text).split())


class SpaceFleet(BaseModel):
    """Ships and carried ground forces in a system's space area for one player."""

    units: dict[UnitType, int] = Field(default_factory=dict)
    damaged: dict[UnitType, int] = Field(default_factory=dict)

    def count(self, unit_type: UnitType) -> int:
        return self.units.get(unit_type, 0)

    def total_ships(self) -> int:
        from tibench.rules.types import SHIP_TYPES

        return sum(c for u, c in self.units.items() if u in SHIP_TYPES and c > 0)

    def total_non_fighter_ships(self) -> int:
        from tibench.rules.types import NON_FIGHTER_SHIPS

        return sum(c for u, c in self.units.items() if u in NON_FIGHTER_SHIPS and c > 0)

    def is_empty(self) -> bool:
        return all(c <= 0 for c in self.units.values())

    def clean(self) -> None:
        self.units = {u: c for u, c in self.units.items() if c > 0}
        self.damaged = {
            u: min(c, self.units.get(u, 0))
            for u, c in self.damaged.items()
            if c > 0 and self.units.get(u, 0) > 0
        }


class PlanetState(BaseModel):
    planet_id: str
    name: str
    resources: int
    influence: int
    trait: PlanetTrait | None = None
    tech_specialty: TechColor | None = None
    owner: FactionId | None = None
    exhausted: bool = False
    units: dict[UnitType, int] = Field(default_factory=dict)

    def unit_count(self, unit_type: UnitType) -> int:
        return self.units.get(unit_type, 0)

    def clean(self) -> None:
        self.units = {u: c for u, c in self.units.items() if c > 0}


class SystemState(BaseModel):
    system_id: str
    tile_id: str
    coords: tuple[int, int]
    ring: int
    kind: str  # "mecatol" | "home" | "blue" | "red"
    home_faction: FactionId | None = None
    anomaly: AnomalyType | None = None
    wormhole: WormholeType | None = None
    planets: list[PlanetState] = Field(default_factory=list)
    space_units: dict[FactionId, SpaceFleet] = Field(default_factory=dict)
    command_tokens: list[FactionId] = Field(default_factory=list)

    def get_planet(self, planet_id: str) -> PlanetState | None:
        for p in self.planets:
            if p.planet_id == planet_id:
                return p
        return None

    def get_fleet(self, faction: FactionId) -> SpaceFleet:
        if faction not in self.space_units:
            self.space_units[faction] = SpaceFleet()
        return self.space_units[faction]

    def has_ships(self, faction: FactionId) -> bool:
        fleet = self.space_units.get(faction)
        return fleet is not None and fleet.total_ships() > 0

    def has_non_fighter_ships(self, faction: FactionId) -> bool:
        fleet = self.space_units.get(faction)
        return fleet is not None and fleet.total_non_fighter_ships() > 0

    def clean_fleets(self) -> None:
        for f in list(self.space_units.keys()):
            self.space_units[f].clean()
            if self.space_units[f].is_empty():
                del self.space_units[f]


class ActiveLaw(BaseModel):
    agenda_id: str
    elected_outcome: str  # "for" | faction_id | planet_id


class TradeBundle(BaseModel):
    """Engine-executable items for an atomic transaction."""

    model_config = ConfigDict(extra="forbid")

    trade_goods: int = Field(default=0, ge=0)
    commodities: int = Field(default=0, ge=0)
    promissory_notes: list[str] = Field(default_factory=list)  # "<issuer>:<note_type>"
    action_cards: list[str] = Field(default_factory=list)      # Hacan Arbiters only


class PendingTransaction(BaseModel):
    transaction_id: str
    proposer: FactionId
    target: FactionId
    offer: TradeBundle
    request: TradeBundle
    non_binding_note: str | None = Field(default=None, max_length=MAX_NOTE_CHARS)
    # "model" = text authored by the player/model; "harness_template" = canned text attached by the
    # harness' quick-deal options (excluded from promise auditing).
    note_origin: Literal["model", "harness_template"] = "model"
    counter_count: int = 0  # Max 1 counter-offer per negotiation (anti-loop)


class DiplomacyMessage(BaseModel):
    seq: int
    round: int
    phase: Phase
    window_id: str
    channel: Literal["public", "private"]
    sender: FactionId
    recipients: list[FactionId]
    content: str


class ReactiveWindow(BaseModel):
    """Stackable, pre-filtered reactive timing window (LIFO for Sabotage & all 18 action cards / notes)."""

    window_id: str
    window_type: str  # TimingWindow value or "on_action_card_played"
    queue: list[dict[str, Any]] = Field(default_factory=list)  # [{"player_id": str, "options": [...]}]
    context: dict[str, Any] = Field(default_factory=dict)
    cancelled: bool = False


class PlayerState(BaseModel):
    faction: FactionId
    seat: int
    vp: int = 0
    tactic_tokens: int = 3
    fleet_tokens: int = 3
    strategy_tokens: int = 2
    trade_goods: int = 0
    commodities: int = 0
    strategy_cards: list[StrategyCardId] = Field(default_factory=list)
    exhausted_strategy_cards: list[StrategyCardId] = Field(default_factory=list)
    passed: bool = False
    technologies: list[str] = Field(default_factory=list)
    action_cards: list[str] = Field(default_factory=list)
    secret_objectives: list[str] = Field(default_factory=list)
    scored_objectives: list[str] = Field(default_factory=list)
    promissory_notes_held: list[str] = Field(default_factory=list)  # "<issuer>:<note_type>"
    support_from: list[FactionId] = Field(default_factory=list)
    free_trade_secondary: bool = False
    # lite-3+ fields (excluded from lite-1 / lite-2 state hashes for bit-for-bit parity)
    exhausted_technologies: list[str] = Field(default_factory=list)
    respawning_infantry: int = 0
    play_area_promissory_notes: list[str] = Field(default_factory=list)
    actions_taken_this_turn: int = 0

    def lowest_initiative(self) -> int:
        from tibench.rules.cards import STRATEGY_CARDS

        if not self.strategy_cards:
            return 99
        return min(STRATEGY_CARDS[c].initiative for c in self.strategy_cards)

    def has_unexhausted_strategy_card(self) -> bool:
        return any(c not in self.exhausted_strategy_cards for c in self.strategy_cards)


class CombatContext(BaseModel):
    system_id: str
    attacker: FactionId
    defender: FactionId
    combat_type: Literal["space", "ground"]
    planet_id: str | None = None
    round_num: int = 1
    afb_done: bool = False
    ambush_done: bool = False
    assault_cannon_done: bool = False
    mentak_fourth_moon_active: bool = False
    start_of_round_checked: int = 0
    round_rolled: bool = False
    retreat_checked_round: int = 0
    retreat_checked_factions: list[FactionId] = Field(default_factory=list)
    pending_hits: dict[FactionId, int] = Field(default_factory=dict)
    pending_non_fighter_hits: dict[FactionId, int] = Field(default_factory=dict)
    attacker_morale_boost: bool = False
    defender_morale_boost: bool = False
    attacker_barony_reroll: bool = False
    defender_barony_reroll: bool = False
    attacker_hacan_flagship_bonus: int = 0  # Wrath of Kenara TG budget for this round (1 TG per +1 die)
    defender_hacan_flagship_bonus: int = 0
    sustained_this_round: dict[FactionId, list[UnitType]] = Field(default_factory=dict)
    # Last combat round whose end-of-round repairs (Duranium Armor / Barony flagship) were applied.
    repairs_done_round: int = 0
    attacker_had_flagship: bool = False
    defender_had_flagship: bool = False
    # lite-3+ combat fields
    exotrireme_checked_round: int = 0
    destroyed_ship_types: list[UnitType] = Field(default_factory=list)
    attacker_war_funding: bool = False
    defender_war_funding: bool = False


class TacticalContext(BaseModel):
    active_player: FactionId
    target_system: str
    stage: Literal[
        "after_activation",
        "movement",
        "space_cannon_offense",
        "space_combat",
        "start_of_invasion",
        "invasion",
        "production",
        "done",
    ]
    # Atomic sub-step flags (Variant B)
    atomic_mode: bool = True
    after_activation_checked: bool = False
    movement_cancelled: bool = False
    flank_speed_active: bool = False
    awaiting_move: bool = False
    space_cannon_done: bool = False
    start_of_invasion_checked: bool = False
    parley_checked: bool = False
    parleyed_planets: list[str] = Field(default_factory=list)
    # Macro-shortcut planned payloads (used when tactical_action shortcut is invoked)
    planned_moves: list[dict[str, Any]] = Field(default_factory=list)
    planned_landings: list[dict[str, Any]] = Field(default_factory=list)
    planned_builds: list[dict[str, Any]] = Field(default_factory=list)
    planned_spend_planets: list[str] = Field(default_factory=list)
    planned_spend_tg: int = 0
    combat_occurred: bool = False
    awaiting_landings: bool = False
    awaiting_production: bool = False
    space_cannon_pending: dict[FactionId, tuple[int, bool]] = Field(default_factory=dict)
    space_cannon_shooter: FactionId | None = None
    # Remaining Space Cannon Offense hit batches still to assign, one per GLS/non-GLS group:
    # [{"hits": int, "non_fighter_only": bool, "shooter": str | None}]
    space_cannon_queue: list[dict[str, Any]] = Field(default_factory=list)
    pds_disabled: bool = False
    bunker_factions: list[FactionId] = Field(default_factory=list)
    fire_team_factions: list[FactionId] = Field(default_factory=list)
    winnu_reclamation_pending: bool = False
    maneuvering_jets_used: bool = False
    spatial_conduit_active: bool = False
    tekklar_legion_faction: FactionId | None = None
    combat: CombatContext | None = None


_LITE_1_TACTICAL_FIELDS: tuple[str, ...] = (
    "pds_disabled",
    "bunker_factions",
    "fire_team_factions",
    "winnu_reclamation_pending",
    "maneuvering_jets_used",
    "spatial_conduit_active",
    "tekklar_legion_faction",
)
_LITE_3_TACTICAL_FIELDS: tuple[str, ...] = (
    "spatial_conduit_active",
    "tekklar_legion_faction",
)
_LITE_1_COMBAT_FIELDS: tuple[str, ...] = (
    "ambush_done",
    "assault_cannon_done",
    "mentak_fourth_moon_active",
    "exotrireme_checked_round",
    "destroyed_ship_types",
    "attacker_war_funding",
    "defender_war_funding",
)
_LITE_3_COMBAT_FIELDS: tuple[str, ...] = (
    "assault_cannon_done",
    "exotrireme_checked_round",
    "destroyed_ship_types",
    "attacker_war_funding",
    "defender_war_funding",
)


_LITE_3_PLAYER_FIELDS: tuple[str, ...] = (
    "exhausted_technologies",
    "respawning_infantry",
    "play_area_promissory_notes",
    "actions_taken_this_turn",
)


def strip_lite2_tactical_fields(tactical_dict: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a serialized TacticalContext without lite-2+ fields for lite-1 parity."""
    cleaned = dict(tactical_dict)
    for k in _LITE_1_TACTICAL_FIELDS:
        cleaned.pop(k, None)
    if isinstance(cleaned.get("combat"), dict):
        c_dict = dict(cleaned["combat"])
        for ck in _LITE_1_COMBAT_FIELDS:
            c_dict.pop(ck, None)
        cleaned["combat"] = c_dict
    return cleaned


def strip_lite3_tactical_fields(tactical_dict: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a serialized TacticalContext without lite-3+ fields for lite-2 parity."""
    cleaned = dict(tactical_dict)
    for k in _LITE_3_TACTICAL_FIELDS:
        cleaned.pop(k, None)
    if isinstance(cleaned.get("combat"), dict):
        c_dict = dict(cleaned["combat"])
        for ck in _LITE_3_COMBAT_FIELDS:
            c_dict.pop(ck, None)
        cleaned["combat"] = c_dict
    return cleaned


class PendingDecision(BaseModel):
    decision_id: str
    kind: Literal[
        "select_strategy_card",
        "action_turn",
        "move_ships",
        "play_reactive",
        "respond_transaction",
        "negotiation_window",
        "combat_assign_hits",
        "combat_retreat",
        "commit_ground_forces",
        "produce_units",
        "resolve_secondary",
        "score_objective",
        "redistribute_tokens",
        "vote_agenda",
        "discard_action_cards",
    ]
    player_id: FactionId
    context: dict[str, Any] = Field(default_factory=dict)


class AuthoritativeState(BaseModel):
    match_id: str
    seed: int
    num_players: int
    ruleset: str = "lite-1"
    max_rounds: int = 9
    vp_to_win: int = 10
    round: int = 1
    phase: Phase = Phase.SETUP
    speaker: FactionId
    turn_order: list[FactionId] = Field(default_factory=list)
    active_player_idx: int = 0
    custodians_claimed: bool = False
    custodians_claimed_by: FactionId | None = None
    systems: dict[str, SystemState] = Field(default_factory=dict)
    players: dict[FactionId, PlayerState] = Field(default_factory=dict)
    strategy_card_trade_goods: dict[StrategyCardId, int] = Field(default_factory=dict)
    revealed_public_objectives: list[str] = Field(default_factory=list)
    bonus_public_objectives: list[str] = Field(default_factory=list)
    stage_i_deck: list[str] = Field(default_factory=list)
    stage_ii_deck: list[str] = Field(default_factory=list)
    secret_objective_deck: list[str] = Field(default_factory=list)
    action_card_deck: list[str] = Field(default_factory=list)
    action_card_discard: list[str] = Field(default_factory=list)
    agenda_deck: list[str] = Field(default_factory=list)
    active_laws: list[ActiveLaw] = Field(default_factory=list)
    # Sub-state queues for clean FSM progression
    strategy_pick_queue: list[FactionId] = Field(default_factory=list)
    strategy_disgraced_card: dict[FactionId, StrategyCardId] = Field(default_factory=dict)
    qdn_checked: bool = False
    turn_start_checked: bool = False
    secondary_queue: list[dict[str, Any]] = Field(default_factory=list)
    status_score_queue: list[FactionId] = Field(default_factory=list)
    status_redistribute_queue: list[FactionId] = Field(default_factory=list)
    agenda_remaining_in_phase: int = 0
    current_agenda_id: str | None = None
    agenda_when_revealed_checked: bool = False
    agenda_political_secrets: list[FactionId] = Field(default_factory=list)
    agenda_bribery_checked: bool = False
    agenda_riders_checked: bool = False
    agenda_vote_queue: list[FactionId] = Field(default_factory=list)
    agenda_votes: dict[str, int] = Field(default_factory=dict)
    agenda_player_votes: dict[FactionId, tuple[str, int]] = Field(default_factory=dict)
    agenda_riders: dict[FactionId, str] = Field(default_factory=dict)
    agenda_rider_cards: list[dict[str, Any]] = Field(default_factory=list)
    agenda_public_execution_blocked: list[FactionId] = Field(default_factory=list)
    tactical: TacticalContext | None = None
    # Reactive timing stack (LIFO: Sabotage, Direct Hit, Ceasefire, Parley, Veto, Quash, etc.)
    reactive_stack: list[ReactiveWindow] = Field(default_factory=list)
    # Transactions & Diplomacy state (100% Event Sourced)
    pending_transaction: PendingTransaction | None = None
    transactions_this_turn: list[tuple[FactionId, FactionId]] = Field(default_factory=list)
    negotiation_queue: list[FactionId] = Field(default_factory=list)
    negotiation_context: dict[str, Any] = Field(default_factory=dict)
    diplomacy_window_id: str = "r1_strategy"
    message_counts_window: dict[FactionId, int] = Field(default_factory=dict)
    proposal_counts_window: dict[FactionId, int] = Field(default_factory=dict)
    diplomacy_messages: list[DiplomacyMessage] = Field(default_factory=list)
    winner: FactionId | None = None
    final_rankings: list[FactionId] = Field(default_factory=list)
    event_seq: int = 0

    def compute_state_hash(self) -> str:
        """Compute deterministic SHA-256 hash of canonical JSON state.

        Excludes ``ruleset`` and newer-ruleset fields when running ``lite-1`` or ``lite-2`` so
        existing logs remain bit-for-bit hash-compatible under ``verify-replay --resimulate``.
        """
        exclude: dict[str, Any] | None
        if self.ruleset == "lite-1":
            exclude = {
                "ruleset": True,
                "agenda_rider_cards": True,
                "agenda_public_execution_blocked": True,
                "qdn_checked": True,
                "turn_start_checked": True,
                "players": {"__all__": dict.fromkeys(_LITE_3_PLAYER_FIELDS, True)},
                "tactical": {
                    **dict.fromkeys(_LITE_1_TACTICAL_FIELDS, True),
                    "combat": dict.fromkeys(_LITE_1_COMBAT_FIELDS, True),
                },
            }
        elif self.ruleset == "lite-2":
            exclude = {
                "qdn_checked": True,
                "turn_start_checked": True,
                "players": {"__all__": dict.fromkeys(_LITE_3_PLAYER_FIELDS, True)},
                "tactical": {
                    **dict.fromkeys(_LITE_3_TACTICAL_FIELDS, True),
                    "combat": dict.fromkeys(_LITE_3_COMBAT_FIELDS, True),
                },
            }
        else:
            exclude = None
        raw = json.dumps(
            self.model_dump(mode="json", exclude=exclude),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return "sha256:" + hashlib.sha256(raw).hexdigest()[:16]

    def find_planet(self, planet_id: str) -> tuple[SystemState, PlanetState] | None:
        for sys in self.systems.values():
            p = sys.get_planet(planet_id)
            if p is not None:
                return sys, p
        return None


# ---------------------------------------------------------------------------
# Action Commands (Atomic Variant B + Compatible Macro Shortcut + Diplomacy)
# ---------------------------------------------------------------------------


def _canonical_order(d: dict[Any, int]) -> dict[Any, int]:
    """Sort a count dict by key so an action's outcome never depends on dict insertion order (an action
    re-read from a canonical-JSON log must replay to the same dice, e.g. gravity-rift roll order)."""
    return {k: d[k] for k in sorted(d, key=str)}


class UnitMove(BaseModel):
    model_config = ConfigDict(extra="forbid")

    from_system: str
    units: dict[UnitType, int]
    pickup_infantry: dict[str, int] = Field(default_factory=dict)  # planet_id -> count

    @field_validator("units", "pickup_infantry")
    @classmethod
    def _canonical(cls, v: dict[Any, int]) -> dict[Any, int]:
        return _canonical_order(v)


class Landing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    planet_id: str
    infantry: int = Field(ge=1)


class UnitBuild(BaseModel):
    model_config = ConfigDict(extra="forbid")

    planet_id: str  # Planet with Space Dock
    units: dict[UnitType, int]

    @field_validator("units")
    @classmethod
    def _canonical(cls, v: dict[Any, int]) -> dict[Any, int]:
        return _canonical_order(v)


class SelectStrategyCardAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: Literal["select_strategy_card"] = "select_strategy_card"
    card_id: StrategyCardId


class ActivateSystemAction(BaseModel):
    """Variant B Step 1: Activate an unactivated system (costs 1 Tactic Token)."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["activate_system"] = "activate_system"
    target_system: str


class MoveShipsAction(BaseModel):
    """Variant B Step 2: Move ships & picked-up infantry into the active system."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["move_ships"] = "move_ships"
    moves: list[UnitMove] = Field(default_factory=list)


class TacticalAction(BaseModel):
    """Backward-compatible macro-shortcut combining activate -> move -> land -> produce."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["tactical_action"] = "tactical_action"
    target_system: str
    moves: list[UnitMove] = Field(default_factory=list)
    land_ground_forces: list[Landing] = Field(default_factory=list)
    produce: list[UnitBuild] = Field(default_factory=list)
    spend_planets: list[str] = Field(default_factory=list)
    spend_trade_goods: int = Field(default=0, ge=0)
    use_flank_speed: bool = False


class CommitGroundForcesAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: Literal["commit_ground_forces"] = "commit_ground_forces"
    landings: list[Landing] = Field(default_factory=list)


class ProduceUnitsAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: Literal["produce_units"] = "produce_units"
    builds: list[UnitBuild] = Field(default_factory=list)
    spend_planets: list[str] = Field(default_factory=list)
    spend_trade_goods: int = Field(default=0, ge=0)


class StrategicAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: Literal["strategic_action"] = "strategic_action"
    card_id: StrategyCardId
    params: dict[str, Any] = Field(default_factory=dict)


class ComponentAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: Literal["component_action"] = "component_action"
    component_id: str  # "orbital_drop" or a COMPONENT_ACTION Action Card id
    params: dict[str, Any] = Field(default_factory=dict)


class DiscardActionCardsAction(BaseModel):
    """Discard action cards down to the hand limit of 7 (LRR 2.6: the owner chooses which)."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["discard_action_cards"] = "discard_action_cards"
    card_ids: list[str] = Field(min_length=1)


class PlayReactiveAction(BaseModel):
    """Respond to an open reactive timing window (pass or play a legal reactive option)."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["play_reactive"] = "play_reactive"
    play: bool = False
    option_id: str | None = None  # e.g. "sabotage", "direct_hit", "ceasefire", "quash", "flank_speed", etc.
    params: dict[str, Any] = Field(default_factory=dict)


class ResolveSecondaryAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: Literal["resolve_secondary"] = "resolve_secondary"
    card_id: StrategyCardId
    accept: bool
    spend_planets: list[str] = Field(default_factory=list)
    spend_trade_goods: int = Field(default=0, ge=0)
    params: dict[str, Any] = Field(default_factory=dict)


class HitAssignment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    unit_type: UnitType
    action: Literal["destroy", "sustain"] = "destroy"
    count: int = Field(default=1, ge=1)


class CombatDecisionAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: Literal["combat_decision"] = "combat_decision"
    assign_hits: list[HitAssignment] = Field(default_factory=list)
    retreat_to: str | None = None
    use_shields_holding: bool = False
    use_maneuvering_jets: bool = False


class ScoreObjectiveAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: Literal["score_objective"] = "score_objective"
    public_objective_id: str | None = None
    secret_objective_id: str | None = None
    spend_planets: list[str] = Field(default_factory=list)
    spend_trade_goods: int = Field(default=0, ge=0)
    spend_tactic_tokens: int = Field(default=0, ge=0)
    spend_strategy_tokens: int = Field(default=0, ge=0)


class RedistributeTokensAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: Literal["redistribute_tokens"] = "redistribute_tokens"
    tactic: int = Field(ge=0)
    fleet: int = Field(ge=0)
    strategy: int = Field(ge=0)


class VoteAgendaAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: Literal["vote_agenda"] = "vote_agenda"
    outcome: str | None = None  # None = abstain
    votes: int | None = Field(default=None, ge=0)  # Optional vote count (engine auto-exhausts minimal planets!)
    exhausted_planets: list[str] = Field(default_factory=list)
    play_imperial_rider: str | None = None  # predicted outcome


class ProposeTransactionAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: Literal["propose_transaction"] = "propose_transaction"
    target_player: FactionId
    offer: TradeBundle = Field(default_factory=TradeBundle)
    request: TradeBundle = Field(default_factory=TradeBundle)
    non_binding_note: str | None = Field(default=None, max_length=MAX_NOTE_CHARS)
    note_origin: Literal["model", "harness_template"] = "model"

    @field_validator("non_binding_note")
    @classmethod
    def _clean_note(cls, v: str | None) -> str | None:
        v = sanitize_player_text(v)
        return v or None


class RespondTransactionAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: Literal["respond_transaction"] = "respond_transaction"
    transaction_id: str
    accept: bool = False
    counter_offer: bool = False
    offer: TradeBundle | None = None      # Responder's offered bundle when counter_offer=True
    request: TradeBundle | None = None    # Responder's requested bundle when counter_offer=True
    non_binding_note: str | None = Field(default=None, max_length=MAX_NOTE_CHARS)
    note_origin: Literal["model", "harness_template"] = "model"

    @field_validator("non_binding_note")
    @classmethod
    def _clean_note(cls, v: str | None) -> str | None:
        v = sanitize_player_text(v)
        return v or None


class SendMessageAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: Literal["send_message"] = "send_message"
    channel: Literal["public", "private"] = "public"
    recipients: list[FactionId] = Field(default_factory=list)
    content: str = Field(min_length=1, max_length=400)

    @field_validator("content")
    @classmethod
    def _clean_content(cls, v: str) -> str:
        cleaned = sanitize_player_text(v) or ""
        if not cleaned:
            raise ValueError("message content is empty after removing control characters/whitespace")
        return cleaned


class EndNegotiationAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: Literal["end_negotiation"] = "end_negotiation"


class PassTurnAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: Literal["pass_turn"] = "pass_turn"


ActionCommand = Annotated[
    SelectStrategyCardAction
    | ActivateSystemAction
    | MoveShipsAction
    | TacticalAction
    | CommitGroundForcesAction
    | ProduceUnitsAction
    | StrategicAction
    | ComponentAction
    | PlayReactiveAction
    | ResolveSecondaryAction
    | CombatDecisionAction
    | ScoreObjectiveAction
    | RedistributeTokensAction
    | VoteAgendaAction
    | ProposeTransactionAction
    | RespondTransactionAction
    | SendMessageAction
    | EndNegotiationAction
    | PassTurnAction
    | DiscardActionCardsAction,
    Field(discriminator="action_type"),
]


class ValidationErrorDetail(BaseModel):
    error: str
    detail: str
    hint: str | None = None


def compute_event_chain_hash(prev_chain_hash: str, record: dict[str, Any]) -> str:
    """Hash-chain link over a full event envelope (schema 2.0 `.jsonl` logs).

    ``sha256(prev_chain_hash + canonical_json(record without chain_hash))``; the chain is seeded with the
    header's ``initial_state_hash``. Unlike ``state_hash`` (state only), it also covers dice payloads,
    actors and every other envelope field, so no logged event can be rewritten without breaking the chain.
    ``record`` is the JSON form of the envelope (``model_dump(mode="json")`` or a parsed log line).
    """
    body = {k: v for k, v in record.items() if k != "chain_hash"}
    # JSON round trip first: non-str dict keys / tuples get the exact form they have in the log file.
    canonical = json.dumps(json.loads(json.dumps(body)), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256((prev_chain_hash + canonical).encode("utf-8")).hexdigest()


class EventEnvelope(BaseModel):
    model_config = ConfigDict(frozen=True)

    record_type: Literal["event"] = "event"
    seq: int
    match_id: str
    round: int
    phase: Phase
    event_type: str
    actor: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    state_hash: str
    # Schema 2.0: link of the per-match hash chain (see compute_event_chain_hash). None in schema 1.0 logs.
    chain_hash: str | None = None


class StepResult(BaseModel):
    ok: bool
    events: list[EventEnvelope] = Field(default_factory=list)
    error: ValidationErrorDetail | None = None
    next_decision: PendingDecision | None = None
