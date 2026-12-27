"""Complete 100% deterministic GameEngine finite state machine for TI4-Lite v1.

Covers:
- Atomic Variant B Tactical Action (activate_system -> after_activation reactive -> move_ships
  -> Space Cannon Offense -> Space Combat with AFB/Morale Boost/Skilled Retreat/Munitions Reserves/
  Shields Holding/Sustain+Direct Hit/Duranium/Retreat -> Cripple Defenses -> commit_ground_forces
  -> Parley -> Custodians -> Bombardment -> Space Cannon Defense -> Ground Combat -> produce_units)
  plus backward-compatible `tactical_action` shortcut.
- LIFO Reactive Timing Stack supporting ALL 18 Action Cards (incl. nested Sabotage),
  ALL 4 Generic Promissory Notes (Support for the Throne, Ceasefire, Trade Agreement, Political Secret),
  Xxcha Quash, Barony Munitions Reserves, Hacan Wrath of Kenara, and Minister of Peace.
- Atomic Transactions (`propose_transaction` / `respond_transaction`) with TradeBundle validation
  (neighbors + Hacan Guild Ships/Arbiters, max 1 tx/pair/turn, max 1 promissory note/side/tx).
- Event-sourced Diplomacy messages (`send_message`, max 3/player/window, 400 chars).
- Pure read-only `get_legal_domain(decision)` for Variant B harness & tools.
"""

from __future__ import annotations

import math
import random
from typing import Any

from pydantic import ValidationError

from tibench.engine.combat import (
    DESTROY_PRIORITY,
    allocate_bombardment,
    attacker_ignores_planetary_shield,
    auto_assign_hits,
    get_valid_retreat_systems,
    is_hit_assignment_trivial,
    is_sustain_blocked,
    roll_afb_side,
    roll_bombardment,
    roll_ground_combat_side,
    roll_mentak_ambush,
    roll_space_cannon_against,
    roll_space_cannon_defense,
    roll_space_combat_side,
    validate_hit_assignments,
)
from tibench.engine.events import apply_event
from tibench.engine.legal_domain import (
    compute_activatable_systems,
    compute_legal_domain,
    compute_production_domain,
    compute_reachable_sources,
    landable_planet_ids,
    space_capacity_overflow,
)
from tibench.engine.map_gen import (
    can_ship_reach,
    count_player_plastic,
    generate_galaxy,
    get_adjacent_systems,
    get_neighbors,
)
from tibench.engine.models import (
    ActionCommand,
    ActivateSystemAction,
    AuthoritativeState,
    CombatContext,
    CombatDecisionAction,
    CommitGroundForcesAction,
    ComponentAction,
    DiplomacyMessage,
    DiscardActionCardsAction,
    EndNegotiationAction,
    EventEnvelope,
    HitAssignment,
    MoveShipsAction,
    PassTurnAction,
    PendingDecision,
    PendingTransaction,
    PlayerState,
    PlayReactiveAction,
    ProduceUnitsAction,
    ProposeTransactionAction,
    ReactiveWindow,
    RedistributeTokensAction,
    ResolveSecondaryAction,
    RespondTransactionAction,
    ScoreObjectiveAction,
    SelectStrategyCardAction,
    SendMessageAction,
    StepResult,
    StrategicAction,
    TacticalAction,
    TacticalContext,
    TradeBundle,
    UnitBuild,
    UnitMove,
    ValidationErrorDetail,
    VoteAgendaAction,
    compute_event_chain_hash,
    strip_lite2_tactical_fields,
    strip_lite3_tactical_fields,
)
from tibench.engine.objectives import (
    available_tech_specialties,
    can_score_objective,
    controlled_planets,
    ready_influence,
    ready_resources,
    select_planets_for_spend,
    tech_research_payment,
    tech_specialty_planets_to_exhaust,
    tg_spend_value,
    validate_spend,
)
from tibench.engine.player_view import build_player_view
from tibench.rules.cards import (
    ACTION_CARDS,
    AGENDAS,
    FACTION_PROMISSORY_NOTES,
    OBJECTIVES,
    RIDER_CARD_IDS,
    RIDER_CARD_ORDER,
)
from tibench.rules.factions import FACTIONS
from tibench.rules.rulesets import DEFAULT_RULESET, get_ruleset, select_factions_for_match
from tibench.rules.techs import TECHNOLOGIES, can_research_tech
from tibench.rules.types import (
    NON_FIGHTER_SHIPS,
    SHIP_TYPES,
    AgendaKind,
    AgendaOutcomeType,
    AnomalyType,
    FactionId,
    ObjectiveStage,
    Phase,
    PlanetTrait,
    PromissoryNoteType,
    StrategyCardId,
    TimingWindow,
    UnitType,
)
from tibench.rules.units import (
    can_produce_war_sun,
    get_unit_spec,
    production_cost,
    space_dock_production_bonus,
)

# DiplomacyBus budget (docs/SPEC.md, README): max messages per player per negotiation window.
MAX_MESSAGES_PER_WINDOW = 3
ACTION_CARD_HAND_LIMIT = 7
COMMAND_TOKEN_LIMIT = 16  # LRR 20: tokens in pools + on the board
MAX_PROPOSALS_PER_WINDOW = 3  # transaction proposals per player per negotiation window (declined ones count)


class ParamError(Exception):
    """Malformed or illegal action params; turned into a validation failure (never a crash)."""

    def __init__(self, code: str, detail: str, hint: str | None = None) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.hint = hint


def _param_int(params: dict[str, Any], key: str, *, minimum: int | None = None) -> int | None:
    """Return params[key] as int (None if absent). Accepts ints and integer strings like "2"."""
    raw = params.get(key)
    if raw is None or raw == "":
        return None
    val: int | None = None
    if isinstance(raw, bool):
        val = None
    elif isinstance(raw, int):
        val = raw
    elif isinstance(raw, float) and raw.is_integer():
        val = int(raw)
    elif isinstance(raw, str):
        try:
            val = int(raw.strip())
        except ValueError:
            val = None
    if val is None:
        raise ParamError("INVALID_PARAMS", f"Param '{key}' must be an integer, got {raw!r}.")
    if minimum is not None and val < minimum:
        raise ParamError("INVALID_PARAMS", f"Param '{key}' must be >= {minimum}, got {val}.")
    return val


def _param_str(params: dict[str, Any], key: str) -> str | None:
    """Return params[key] as str (None if absent or empty string)."""
    raw = params.get(key)
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str):
        raise ParamError("INVALID_PARAMS", f"Param '{key}' must be a string, got {raw!r}.")
    return raw


def _param_str_list(params: dict[str, Any], key: str) -> list[str] | None:
    raw = params.get(key)
    if raw is None:
        return None
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise ParamError("INVALID_PARAMS", f"Param '{key}' must be a list of strings, got {raw!r}.")
    return list(raw)


def _param_choice(params: dict[str, Any], key: str, valid: list[str], what: str) -> str | None:
    """Return params[key] if present and in `valid`; None if absent; ParamError if present but invalid."""
    val = _param_str(params, key)
    if val is None:
        return None
    if val not in valid:
        shown = valid if len(valid) <= 25 else valid[:25] + ["..."]
        raise ParamError("INVALID_PARAMS", f"Invalid {what} '{val}' for param '{key}'.", hint=f"Valid: {shown}")
    return val


class GameEngine:
    """Authoritative, deterministic TI4-Lite v1 game engine with pure Event Sourcing."""

    def __init__(self, state: AuthoritativeState, rng: random.Random, hash_events: bool = True) -> None:
        self.state = state
        self._rng = rng
        self._hash_events = hash_events
        self._pending_events: list[EventEnvelope] = []
        # Schema 2.0 replay integrity: hash chain over full event envelopes (seeded with the initial
        # state hash, i.e. the log header's `initial_state_hash`) and a journal of accepted actions
        # (drained by MatchLogger.write_step into `action` records, re-fed by `verify-replay --resimulate`).
        self._chain_head: str | None = state.compute_state_hash() if hash_events else None
        self._action_journal: list[dict[str, Any]] = []

    @classmethod
    def create(
        cls,
        match_id: str,
        seed: int,
        num_players: int = 6,
        factions: list[FactionId] | None = None,
        max_rounds: int = 9,
        vp_to_win: int = 10,
        hash_events: bool = True,
        ruleset: str = DEFAULT_RULESET,
    ) -> GameEngine:
        """Create and initialize a new deterministic TI4-Bench match under ``ruleset``."""
        rs = get_ruleset(ruleset, require_implemented=True)
        chosen_factions = (
            list(factions) if factions is not None else select_factions_for_match(rs.name, num_players, seed)
        )
        if len(chosen_factions) not in (4, 6):
            raise ValueError(f"TI4-Bench requires 4 or 6 players, got {len(chosen_factions)}.")
        disallowed = [fid.value for fid in chosen_factions if fid not in rs.factions]
        if disallowed:
            raise ValueError(
                f"Factions {disallowed} are not in ruleset {rs.name!r} "
                f"(allowed: {[f.value for f in rs.factions]})."
            )

        rng = random.Random(seed)
        systems = generate_galaxy(seed, chosen_factions)

        stage_i_deck = list(rs.stage_i_objectives)
        stage_ii_deck = list(rs.stage_ii_objectives)
        secret_deck = list(rs.secret_objectives)
        action_deck = rs.build_action_card_deck()
        agenda_deck = list(rs.agendas)

        rng.shuffle(stage_i_deck)
        rng.shuffle(stage_ii_deck)
        rng.shuffle(secret_deck)
        rng.shuffle(action_deck)
        rng.shuffle(agenda_deck)

        revealed_public = [stage_i_deck.pop(0), stage_i_deck.pop(0)]

        players: dict[FactionId, PlayerState] = {}
        for seat, fid in enumerate(chosen_factions):
            fdef = FACTIONS[fid]
            secret = [secret_deck.pop(0)] if secret_deck else []
            notes = [f"{fid.value}:{nt.value}" for nt in rs.promissory_notes]
            if rs.flags.faction_promissory_notes and fid in FACTION_PROMISSORY_NOTES:
                notes.append(f"{fid.value}:{FACTION_PROMISSORY_NOTES[fid].value}")
            players[fid] = PlayerState(
                faction=fid,
                seat=seat,
                vp=0,
                tactic_tokens=3,
                fleet_tokens=3,
                strategy_tokens=2,
                trade_goods=0,
                commodities=0,
                technologies=list(fdef.starting_techs),
                secret_objectives=secret,
                promissory_notes_held=notes,
            )

        speaker = chosen_factions[0]
        pick_queue = cls._build_strategy_pick_queue(chosen_factions, speaker)

        state = AuthoritativeState(
            match_id=match_id,
            seed=seed,
            num_players=len(chosen_factions),
            ruleset=rs.name,
            max_rounds=max_rounds,
            vp_to_win=vp_to_win,
            round=1,
            phase=Phase.STRATEGY,
            speaker=speaker,
            turn_order=list(chosen_factions),
            systems=systems,
            players=players,
            strategy_card_trade_goods={sc: 0 for sc in StrategyCardId},
            revealed_public_objectives=revealed_public,
            stage_i_deck=stage_i_deck,
            stage_ii_deck=stage_ii_deck,
            secret_objective_deck=secret_deck,
            action_card_deck=action_deck,
            agenda_deck=agenda_deck,
            strategy_pick_queue=pick_queue,
        )
        return cls(state, rng, hash_events=hash_events)

    @staticmethod
    def _clockwise_from(factions_by_seat: list[FactionId], start: FactionId) -> list[FactionId]:
        idx = factions_by_seat.index(start)
        return factions_by_seat[idx:] + factions_by_seat[:idx]

    def _factions_by_seat(self) -> list[FactionId]:
        return [p.faction for p in sorted(self.state.players.values(), key=lambda pl: pl.seat)]

    @classmethod
    def _build_strategy_pick_queue(cls, factions_by_seat: list[FactionId], speaker: FactionId) -> list[FactionId]:
        order = cls._clockwise_from(factions_by_seat, speaker)
        if len(factions_by_seat) == 4:
            return order + order
        return order

    # ------------------------------------------------------------------
    # Pure Event Emission
    # ------------------------------------------------------------------

    def _emit(self, event_type: str, actor: FactionId | str | None, payload: dict[str, Any]) -> EventEnvelope:
        seq = self.state.event_seq + 1
        actor_str = actor.value if isinstance(actor, FactionId) else actor
        if self.state.phase == Phase.GAME_OVER:
            # GAME_ENDED is always the last event: anything a handler would still resolve after the game
            # ended (e.g. the rest of an invasion) is dropped, unapplied and unlogged.
            return EventEnvelope(
                seq=self.state.event_seq,
                match_id=self.state.match_id,
                round=self.state.round,
                phase=self.state.phase,
                event_type=event_type,
                actor=actor_str,
                payload=payload,
                state_hash="",
            )
        if event_type == "TACTICAL_STATE_UPDATED" and isinstance(payload.get("tactical"), dict):
            tac_d = payload["tactical"]
            if self.state.ruleset == "lite-1":
                payload = {**payload, "tactical": strip_lite2_tactical_fields(tac_d)}
            elif self.state.ruleset == "lite-2":
                payload = {**payload, "tactical": strip_lite3_tactical_fields(tac_d)}
            elif (
                isinstance(tac_d.get("combat"), dict)
                and self.state.tactical is not None
                and self.state.tactical.combat is not None
                and self.state.tactical.combat.destroyed_ship_types
            ):
                # Preserve destroyed ship types accumulated by UNITS_DESTROYED against stale TacticalContext copies
                merged = sorted(
                    {str(u) for u in (tac_d["combat"].get("destroyed_ship_types") or [])}
                    | {u.value for u in self.state.tactical.combat.destroyed_ship_types}
                )
                if merged != list(tac_d["combat"].get("destroyed_ship_types") or []):
                    new_tac = dict(tac_d)
                    new_tac["combat"] = {**tac_d["combat"], "destroyed_ship_types": merged}
                    payload = {**payload, "tactical": new_tac}
        draft = EventEnvelope(
            seq=seq,
            match_id=self.state.match_id,
            round=self.state.round,
            phase=self.state.phase,
            event_type=event_type,
            actor=actor_str,
            payload=payload,
            state_hash="",
        )
        prev_tg: int | None = None
        pillage_candidate: FactionId | None = None
        if event_type == "TRADE_GOODS_CHANGED" and payload.get("reason") != "mentak_pillage":
            tf = FactionId(payload["faction"])
            if tf in self.state.players:
                prev_tg = self.state.players[tf].trade_goods
                pillage_candidate = tf
        elif event_type == "STRATEGY_CARD_PICKED" and int(payload.get("trade_goods_gained") or 0) > 0:
            tf = FactionId(payload["faction"])
            if tf in self.state.players:
                prev_tg = self.state.players[tf].trade_goods
                pillage_candidate = tf
        apply_event(self.state, draft)
        final = EventEnvelope(
            seq=seq,
            match_id=self.state.match_id,
            round=self.state.round,
            phase=self.state.phase,
            event_type=event_type,
            actor=actor_str,
            payload=payload,
            state_hash=self.state.compute_state_hash() if self._hash_events else "",
        )
        if self._chain_head is not None:
            self._chain_head = compute_event_chain_hash(self._chain_head, final.model_dump(mode="json"))
            final = final.model_copy(update={"chain_hash": self._chain_head})
        self._pending_events.append(final)
        if prev_tg is not None and pillage_candidate is not None and FactionId.MENTAK in self.state.players:
            if self.state.players[pillage_candidate].trade_goods > prev_tg:
                self._maybe_trigger_mentak_pillage(pillage_candidate)
        return final

    def _maybe_trigger_mentak_pillage(self, victim: FactionId) -> None:
        """Mentak Pillage: when a neighbor gains TG or resolves a transaction and has >= 3 TG, take 1 TG (or commodity)."""
        if FactionId.MENTAK not in self.state.players or victim == FactionId.MENTAK:
            return
        if self.state.phase == Phase.GAME_OVER:
            return
        pl_v = self.state.players[victim]
        if pl_v.trade_goods < 3:
            return
        if f"{FactionId.MENTAK.value}:{PromissoryNoteType.PROMISE_OF_PROTECTION.value}" in pl_v.play_area_promissory_notes:
            return
        if victim not in get_neighbors(self.state, FactionId.MENTAK):
            return
        self._emit("TRADE_GOODS_CHANGED", victim, {"faction": victim.value, "delta": -1, "reason": "mentak_pillage"})
        self._emit("TRADE_GOODS_CHANGED", FactionId.MENTAK, {"faction": FactionId.MENTAK.value, "delta": 1, "reason": "mentak_pillage"})

    def _fail(self, code: str, detail: str, hint: str | None = None) -> StepResult:
        return StepResult(
            ok=False,
            events=[],
            error=ValidationErrorDetail(error=code, detail=detail, hint=hint),
            next_decision=self.get_pending_decision(),
        )

    def _ok(self) -> StepResult:
        events = list(self._pending_events)
        self._pending_events.clear()
        return StepResult(
            ok=True,
            events=events,
            error=None,
            next_decision=self.get_pending_decision(),
        )

    # ------------------------------------------------------------------
    # Read-Only Inspection API
    # ------------------------------------------------------------------

    def get_player_view(self, faction: FactionId) -> dict[str, Any]:
        dec = self.get_pending_decision()
        return build_player_view(self.state, faction, dec if dec and dec.player_id == faction else None)

    def get_legal_domain(self, decision: PendingDecision | None = None) -> dict[str, Any] | None:
        dec = decision or self.get_pending_decision()
        if dec is None:
            return None
        return compute_legal_domain(self.state, dec)

    def inspect_system(self, viewer: FactionId, system_id: str) -> dict[str, Any]:
        """Pure read-only deep inspection of a single hex system for the auxiliary `inspect_system` tool."""
        if system_id not in self.state.systems:
            return {"error": "INVALID_SYSTEM", "detail": f"Unknown system '{system_id}'."}
        sys = self.state.systems[system_id]
        reach = compute_reachable_sources(
            self.state,
            viewer,
            system_id,
            flank_speed=("flank_speed" in self.state.players[viewer].action_cards),
        )
        return {
            "system_id": sys.system_id,
            "coords": list(sys.coords),
            "ring": sys.ring,
            "kind": sys.kind,
            "anomaly": sys.anomaly.value if sys.anomaly else None,
            "wormhole": sys.wormhole.value if sys.wormhole else None,
            "adjacent": get_adjacent_systems(self.state, system_id, include_wormholes=True),
            "command_tokens": [f.value for f in sys.command_tokens],
            "locked_for_you": viewer in sys.command_tokens,
            "planets": [
                {
                    "planet_id": p.planet_id,
                    "name": p.name,
                    "resources": p.resources,
                    "influence": p.influence,
                    "trait": p.trait.value if p.trait else None,
                    "tech_specialty": p.tech_specialty.value if p.tech_specialty else None,
                    "owner": p.owner.value if p.owner else None,
                    "exhausted": p.exhausted,
                    "units": {u.value: c for u, c in p.units.items() if c > 0},
                }
                for p in sys.planets
            ],
            "space_units": {
                fid.value: {
                    "units": {u.value: c for u, c in fl.units.items() if c > 0},
                    "damaged": {u.value: c for u, c in fl.damaged.items() if c > 0},
                }
                for fid, fl in sys.space_units.items()
                if not fl.is_empty()
            },
            "your_reachable_sources": reach["reachable_sources"],
            "your_fleet_supply_room": reach["remaining_fleet_supply_room"],
        }

    def get_pending_decision(self) -> PendingDecision | None:
        st = self.state
        if st.phase == Phase.GAME_OVER:
            return None

        # 0. Hand limit (LRR 2.6): a player holding more than the active hand limit (7, or 3 under Executive Sanctions)
        #    must discard down first — after ANY draw or transfer, and the owner chooses which cards.
        hand_limit = self._action_card_hand_limit()
        for f in self._factions_by_seat():
            hand = st.players[f].action_cards
            if len(hand) > hand_limit:
                return PendingDecision(
                    decision_id=f"d_{st.event_seq}_discard_action_cards_{f.value}",
                    kind="discard_action_cards",
                    player_id=f,
                    context={"hand": list(hand), "excess": len(hand) - hand_limit},
                )

        # 1. Pending transaction response takes top priority
        if st.pending_transaction is not None:
            tx = st.pending_transaction
            return PendingDecision(
                decision_id=f"d_{st.event_seq}_respond_transaction_{tx.target.value}",
                kind="respond_transaction",
                player_id=tx.target,
                context={
                    "transaction": tx.model_dump(mode="json"),
                    # Private to the target: can it actually fulfil the request (and the proposer the offer)?
                    "can_accept": self._transaction_fulfillable(tx),
                },
            )

        # 2. Top of LIFO reactive stack takes next priority
        if st.reactive_stack:
            win = st.reactive_stack[-1]
            if win.queue:
                entry = win.queue[0]
                pid = FactionId(entry["player_id"])
                return PendingDecision(
                    decision_id=f"d_{st.event_seq}_play_reactive_{pid.value}",
                    kind="play_reactive",
                    player_id=pid,
                    context={
                        "window_id": win.window_id,
                        "window_type": win.window_type,
                        "options": list(entry["options"]),
                        "window_context": dict(win.context),
                    },
                )

        # 2b. Active Diplomacy Negotiation Window (Trade refresh, Agenda debate, Round 2+ diplomacy)
        if st.negotiation_queue:
            pid = st.negotiation_queue[0]
            return PendingDecision(
                decision_id=f"d_{st.event_seq}_negotiation_window_{pid.value}",
                kind="negotiation_window",
                player_id=pid,
                context=dict(st.negotiation_context),
            )

        # 3. Strategy Phase
        if st.phase == Phase.STRATEGY and st.strategy_pick_queue:
            pid = st.strategy_pick_queue[0]
            taken = {c for pl in st.players.values() for c in pl.strategy_cards}
            disgraced = st.strategy_disgraced_card.get(pid)
            avail = [c.value for c in StrategyCardId if c not in taken and c != disgraced]
            return PendingDecision(
                decision_id=f"d_{st.event_seq}_select_strategy_card_{pid.value}",
                kind="select_strategy_card",
                player_id=pid,
                context={
                    "available_cards": avail,
                    "disgraced_card": disgraced.value if disgraced else None,
                    "trade_goods_on_cards": {
                        c.value: st.strategy_card_trade_goods.get(c, 0)
                        for c in StrategyCardId
                        if c not in taken and c != disgraced
                    },
                },
            )

        # 4. Action Phase
        if st.phase == Phase.ACTION:
            if st.tactical is not None:
                tac = st.tactical
                if tac.awaiting_move:
                    reach = compute_reachable_sources(
                        st, tac.active_player, tac.target_system, flank_speed=tac.flank_speed_active
                    )
                    return PendingDecision(
                        decision_id=f"d_{st.event_seq}_move_ships_{tac.active_player.value}",
                        kind="move_ships",
                        player_id=tac.active_player,
                        context=reach,
                    )
                if tac.space_cannon_pending:
                    target_f = next(iter(tac.space_cannon_pending.keys()))
                    hits, nf_only = tac.space_cannon_pending[target_f]
                    sc_ctx: dict[str, Any] = {
                        "source": "space_cannon",
                        "system_id": tac.target_system,
                        "hits": hits,
                        "non_fighter_only": nf_only,
                    }
                    if "maneuvering_jets" in st.players[target_f].action_cards and not tac.maneuvering_jets_used:
                        sc_ctx["can_maneuvering_jets"] = True
                    if is_sustain_blocked(st, target_f, tac.target_system):
                        sc_ctx["sustain_blocked"] = True
                    return PendingDecision(
                        decision_id=f"d_{st.event_seq}_combat_assign_hits_{target_f.value}",
                        kind="combat_assign_hits",
                        player_id=target_f,
                        context=sc_ctx,
                    )
                if tac.combat is not None:
                    cb = tac.combat
                    if cb.pending_hits:
                        for side in (cb.attacker, cb.defender):
                            if cb.pending_hits.get(side, 0) > 0:
                                cb_ctx: dict[str, Any] = {
                                    "source": "space_combat",
                                    "system_id": cb.system_id,
                                    "hits": cb.pending_hits[side],
                                    "non_fighter_only": False,
                                    "can_shields_holding": "shields_holding" in st.players[side].action_cards,
                                }
                                if self._combat_sustain_blocked(cb, side):
                                    cb_ctx["sustain_blocked"] = True
                                return PendingDecision(
                                    decision_id=f"d_{st.event_seq}_combat_assign_hits_{side.value}",
                                    kind="combat_assign_hits",
                                    player_id=side,
                                    context=cb_ctx,
                                )
                    if cb.round_rolled and cb.retreat_checked_round < cb.round_num:
                        for side in (cb.defender, cb.attacker):
                            if side in cb.retreat_checked_factions:
                                continue
                            valid_ret = get_valid_retreat_systems(st, side, cb.system_id)
                            if valid_ret:
                                return PendingDecision(
                                    decision_id=f"d_{st.event_seq}_combat_retreat_{side.value}",
                                    kind="combat_retreat",
                                    player_id=side,
                                    context={
                                        "system_id": cb.system_id,
                                        "valid_retreat_systems": valid_ret,
                                        "round_num": cb.round_num,
                                    },
                                )
                if tac.awaiting_landings:
                    sys = st.systems[tac.target_system]
                    fleet = sys.space_units.get(tac.active_player)
                    inf_in_space = fleet.count(UnitType.INFANTRY) if fleet else 0
                    return PendingDecision(
                        decision_id=f"d_{st.event_seq}_commit_ground_forces_{tac.active_player.value}",
                        kind="commit_ground_forces",
                        player_id=tac.active_player,
                        context={
                            "system_id": tac.target_system,
                            "infantry_in_space": inf_in_space,
                            "planets": landable_planet_ids(st, tac.active_player, tac.target_system),
                        },
                    )
                if tac.awaiting_production:
                    prod = compute_production_domain(st, tac.active_player, tac.target_system)
                    return PendingDecision(
                        decision_id=f"d_{st.event_seq}_produce_units_{tac.active_player.value}",
                        kind="produce_units",
                        player_id=tac.active_player,
                        context=prod,
                    )

            if st.secondary_queue:
                entry = st.secondary_queue[0]
                pid = FactionId(entry["player_id"])
                return PendingDecision(
                    decision_id=f"d_{st.event_seq}_resolve_secondary_{pid.value}",
                    kind="resolve_secondary",
                    player_id=pid,
                    context=dict(entry),
                )

            if st.turn_order:
                pid = st.turn_order[st.active_player_idx]
                pl = st.players[pid]
                return PendingDecision(
                    decision_id=f"d_{st.event_seq}_action_turn_{pid.value}",
                    kind="action_turn",
                    player_id=pid,
                    context={
                        "can_pass": (not pl.has_unexhausted_strategy_card()) or (pl.actions_taken_this_turn >= 1),
                        "unexhausted_strategy_cards": [
                            c.value for c in pl.strategy_cards if c not in pl.exhausted_strategy_cards
                        ],
                        "tactic_tokens": pl.tactic_tokens,
                        **(
                            {"fleet_logistics_second_action": True}
                            if pl.actions_taken_this_turn >= 1
                            else {}
                        ),
                    },
                )

        # 5. Status Phase
        if st.phase == Phase.STATUS:
            if st.status_score_queue:
                pid = st.status_score_queue[0]
                pl = st.players[pid]
                scorable_pub = [oid for oid in st.revealed_public_objectives if can_score_objective(st, pid, oid)]
                scorable_sec = [
                    oid
                    for oid in pl.secret_objectives
                    if OBJECTIVES[oid].stage == ObjectiveStage.SECRET_STATUS and can_score_objective(st, pid, oid)
                ]
                return PendingDecision(
                    decision_id=f"d_{st.event_seq}_score_objective_{pid.value}",
                    kind="score_objective",
                    player_id=pid,
                    context={"scorable_public": scorable_pub, "scorable_secret": scorable_sec},
                )
            if st.status_redistribute_queue:
                pid = st.status_redistribute_queue[0]
                pl = st.players[pid]
                gain = self._status_token_gain(pid)
                total = pl.tactic_tokens + pl.fleet_tokens + pl.strategy_tokens + gain
                max_fleet = 4 if any(law.agenda_id == "fleet_regulations" for law in st.active_laws) else 16
                return PendingDecision(
                    decision_id=f"d_{st.event_seq}_redistribute_tokens_{pid.value}",
                    kind="redistribute_tokens",
                    player_id=pid,
                    context={"total_tokens": total, "tokens_gained": gain, "max_fleet": max_fleet},
                )

        # 6. Agenda Phase
        if st.phase == Phase.AGENDA and st.current_agenda_id and st.agenda_vote_queue:
            pid = st.agenda_vote_queue[0]
            adef = AGENDAS[st.current_agenda_id]
            return PendingDecision(
                decision_id=f"d_{st.event_seq}_vote_agenda_{pid.value}",
                kind="vote_agenda",
                player_id=pid,
                context={
                    "agenda_id": st.current_agenda_id,
                    "agenda_name": adef.name,
                    "outcome_type": adef.outcome_type.value,
                    "valid_outcomes": self._valid_agenda_outcomes(st.current_agenda_id),
                    "current_tallies": dict(st.agenda_votes),
                    "available_influence": ready_influence(st, pid),
                },
            )

        return None

    # ------------------------------------------------------------------
    # Step Entrypoint
    # ------------------------------------------------------------------

    def step(self, player_id: FactionId, action: ActionCommand) -> StepResult:
        """Validate and apply `action` for `player_id`, advancing the FSM.

        Malformed params never raise: they return a validation error with no state change.
        A rejected step leaves state, RNG and hash chain untouched (retries never shift the dice); a step that
        changed state is journaled for the `.jsonl` `action` record (see `drain_action_journal`).
        """
        seq_before = self.state.event_seq
        rng_before = self._rng.getstate()
        chain_before = self._chain_head
        try:
            result = self._step_guarded(player_id, action)
        except BaseException:
            self._chain_head = chain_before  # callers such as harness _safe_step restore state + RNG
            raise
        if result.ok or self.state.event_seq != seq_before:
            self._action_journal.append(
                {
                    "record_type": "action",
                    "seq_before": seq_before,
                    "player": player_id.value if isinstance(player_id, FactionId) else str(player_id),
                    "action": action.model_dump(mode="json") if hasattr(action, "model_dump") else action,
                }
            )
        else:
            self._rng.setstate(rng_before)
        return result

    def reset_event_chain(self) -> None:
        """Re-seed the event hash chain from the current state (when a log header is written mid-game)."""
        if self._hash_events:
            self._chain_head = self.state.compute_state_hash()
        self._action_journal = []

    def drain_action_journal(self) -> list[dict[str, Any]]:
        """Return (and forget) the `action` records of steps accepted since the last drain, oldest first."""
        out, self._action_journal = self._action_journal, []
        return out

    def _step_guarded(self, player_id: FactionId, action: ActionCommand) -> StepResult:
        self._pending_events.clear()
        try:
            return self._step_inner(player_id, action)
        except ParamError as exc:
            if self._pending_events:
                raise RuntimeError(f"ParamError raised after state mutation: {exc.detail}") from exc
            return self._fail(exc.code, exc.detail, exc.hint)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            if self._pending_events:
                raise
            return self._fail("INVALID_PARAMS", f"Malformed action params: {type(exc).__name__}: {exc}")

    def _step_inner(self, player_id: FactionId, action: ActionCommand) -> StepResult:
        dec = self.get_pending_decision()
        if dec is None:
            return self._fail("GAME_OVER", "The match has already ended.")

        # Non-terminal diplomacy actions allowed during Action Turn, Agenda Voting, or Negotiation Window
        if isinstance(action, SendMessageAction):
            if dec.kind not in ("action_turn", "vote_agenda", "select_strategy_card", "negotiation_window"):
                return self._fail("WRONG_PHASE", "Messages may only be sent during Strategy, Action, Agenda, or Negotiation windows.")
            if dec.player_id != player_id:
                return self._fail("NOT_YOUR_TURN", f"Only the active decision player ({dec.player_id.value}) may initiate messages now.")
            return self._handle_send_message(player_id, action)

        if isinstance(action, ProposeTransactionAction):
            if dec.kind not in ("action_turn", "vote_agenda", "negotiation_window"):
                return self._fail("WRONG_PHASE", "Transactions may only be proposed during Action Turn, Agenda Vote, or Negotiation.")
            if dec.player_id != player_id:
                return self._fail("NOT_YOUR_TURN", f"Expected turn from {dec.player_id.value}, got {player_id.value}.")
            res = self._handle_propose_transaction(player_id, action)
            if res.ok and dec.kind == "negotiation_window":
                self._pop_negotiation_player(player_id)
                res.events.extend(self._pending_events)
                self._pending_events.clear()
                res.next_decision = self.get_pending_decision()
            return res

        if dec.player_id != player_id:
            return self._fail(
                "NOT_YOUR_TURN",
                f"Expected decision '{dec.kind}' from {dec.player_id.value}, got {player_id.value}.",
            )

        kind = dec.kind
        if kind == "discard_action_cards":
            hand_limit = self._action_card_hand_limit()
            if not isinstance(action, DiscardActionCardsAction):
                return self._fail("WRONG_PHASE", f"Expected discard_action_cards (hand limit is {hand_limit} action cards).")
            excess = len(self.state.players[player_id].action_cards) - hand_limit
            if len(action.card_ids) > excess:
                return self._fail("TOO_MANY_CARDS", f"Discard at most {excess} card(s) (down to {hand_limit}).")
            hand_copy = list(self.state.players[player_id].action_cards)
            for cid in action.card_ids:
                if cid not in hand_copy:
                    return self._fail("CARD_NOT_IN_HAND", f"You do not hold action card '{cid}'.")
                hand_copy.remove(cid)
            self._emit(
                "ACTION_CARD_DISCARDED",
                player_id,
                {"faction": player_id.value, "card_ids": list(action.card_ids), "reason": "hand_limit"},
            )
            return self._ok()
        if kind == "negotiation_window":
            if not isinstance(action, EndNegotiationAction):
                return self._fail("WRONG_PHASE", "Expected send_message, propose_transaction, or end_negotiation during negotiation_window.")
            self._pop_negotiation_player(player_id)
            return self._ok()
        if kind == "respond_transaction":
            if not isinstance(action, RespondTransactionAction):
                return self._fail("WRONG_PHASE", "Expected respond_transaction.")
            return self._handle_respond_transaction(player_id, action)

        if kind == "play_reactive":
            if not isinstance(action, PlayReactiveAction):
                return self._fail("WRONG_PHASE", "Expected play_reactive for open reactive timing window.")
            return self._handle_play_reactive(player_id, action)

        if kind == "select_strategy_card":
            if not isinstance(action, SelectStrategyCardAction):
                return self._fail("WRONG_PHASE", "Must use select_strategy_card during Strategy Phase.")
            return self._handle_select_strategy_card(player_id, action)

        if kind == "action_turn":
            if isinstance(action, PassTurnAction):
                return self._handle_pass_turn(player_id)
            if isinstance(action, ActivateSystemAction):
                return self._handle_activate_system(player_id, action)
            if isinstance(action, TacticalAction):
                return self._handle_tactical_action(player_id, action)
            if isinstance(action, StrategicAction):
                return self._handle_strategic_action(player_id, action)
            if isinstance(action, ComponentAction):
                return self._handle_component_action(player_id, action)
            return self._fail(
                "WRONG_PHASE",
                "Expected activate_system, tactical_action, strategic_action, component_action, propose_transaction, send_message, or pass_turn.",
            )

        if kind == "move_ships":
            if not isinstance(action, MoveShipsAction):
                return self._fail("WRONG_PHASE", "Expected move_ships after system activation.")
            return self._handle_move_ships(player_id, action)

        if kind == "combat_assign_hits":
            if not isinstance(action, CombatDecisionAction):
                return self._fail("WRONG_PHASE", "Expected combat_decision to assign hits.")
            return self._handle_combat_assign_hits(player_id, action)

        if kind == "combat_retreat":
            if not isinstance(action, CombatDecisionAction):
                return self._fail("WRONG_PHASE", "Expected combat_decision for retreat choice.")
            return self._handle_combat_retreat(player_id, action)

        if kind == "commit_ground_forces":
            if not isinstance(action, CommitGroundForcesAction):
                return self._fail("WRONG_PHASE", "Expected commit_ground_forces.")
            return self._handle_commit_ground_forces(player_id, action)

        if kind == "produce_units":
            if not isinstance(action, ProduceUnitsAction):
                return self._fail("WRONG_PHASE", "Expected produce_units.")
            return self._handle_produce_units(player_id, action)

        if kind == "resolve_secondary":
            if not isinstance(action, ResolveSecondaryAction):
                return self._fail("WRONG_PHASE", "Expected resolve_secondary.")
            return self._handle_resolve_secondary(player_id, action)

        if kind == "score_objective":
            if not isinstance(action, ScoreObjectiveAction):
                return self._fail("WRONG_PHASE", "Expected score_objective during Status Phase.")
            return self._handle_score_objective(player_id, action)

        if kind == "redistribute_tokens":
            if not isinstance(action, RedistributeTokensAction):
                return self._fail("WRONG_PHASE", "Expected redistribute_tokens during Status Phase.")
            return self._handle_redistribute_tokens(player_id, action)

        if kind == "vote_agenda":
            if not isinstance(action, VoteAgendaAction):
                return self._fail("WRONG_PHASE", "Expected vote_agenda during Agenda Phase.")
            return self._handle_vote_agenda(player_id, action)

        return self._fail("INTERNAL_ERROR", f"Unknown decision kind: {kind}")

    # ------------------------------------------------------------------
    # Diplomacy & Atomic Transactions (100% Event Sourced)
    # ------------------------------------------------------------------

    def _open_negotiation_window(
        self,
        reason: str,
        factions: list[FactionId],
        extra_ctx: dict[str, Any] | None = None,
    ) -> None:
        if not factions:
            return
        ctx: dict[str, Any] = {"reason": reason}
        if extra_ctx:
            ctx.update(extra_ctx)
        self._emit(
            "NEGOTIATION_QUEUE_UPDATED",
            None,
            {
                "queue": [f.value for f in factions],
                "context": ctx,
                "reset_window_id": f"r{self.state.round}_{reason}_{self.state.event_seq + 1}",
            },
        )

    def _pop_negotiation_player(self, player_id: FactionId) -> None:
        if self.state.negotiation_queue and self.state.negotiation_queue[0] == player_id:
            rem = [f.value for f in self.state.negotiation_queue[1:]]
            self._emit(
                "NEGOTIATION_QUEUE_UPDATED",
                player_id,
                {"queue": rem, "context": dict(self.state.negotiation_context) if rem else {}},
            )

    def _maybe_open_trade_negotiation(self) -> None:
        if self.state.phase != Phase.ACTION:
            return
        done_pairs = {tuple(sorted((a.value, b.value))) for a, b in self.state.transactions_this_turn}
        eligible: list[FactionId] = []
        for f in self.state.turn_order:
            if self.state.players[f].commodities <= 0:
                continue
            if f == FactionId.HACAN:
                partners = [o for o in self.state.players if o != f]
            else:
                partners = list(get_neighbors(self.state, f))
                if FactionId.HACAN in self.state.players and FactionId.HACAN not in partners:
                    partners.append(FactionId.HACAN)
            if any(tuple(sorted((f.value, o.value))) not in done_pairs for o in partners):
                eligible.append(f)
        if eligible:
            self._open_negotiation_window("trade_refresh", eligible)

    def _handle_send_message(self, player_id: FactionId, action: SendMessageAction) -> StepResult:
        used = self.state.message_counts_window.get(player_id, 0)
        if used >= MAX_MESSAGES_PER_WINDOW:
            return self._fail(
                "MESSAGE_BUDGET_EXCEEDED",
                f"Maximum {MAX_MESSAGES_PER_WINDOW} messages per player per negotiation window.",
            )
        if action.channel == "private":
            valid_recips = [f for f in action.recipients if f != player_id and f in self.state.players]
            if not valid_recips:
                return self._fail("INVALID_RECIPIENTS", "Private messages require at least one other valid recipient.")
        else:
            valid_recips = [f for f in self.state.players if f != player_id]

        cleaned_content = action.content.strip()
        recip_sig = tuple(sorted(f.value for f in valid_recips))
        # Reject duplicate identical messages sent to the SAME channel/recipients in this window
        if any(
            m.window_id == self.state.diplomacy_window_id
            and m.sender == player_id
            and m.channel == action.channel
            and tuple(sorted(f.value for f in m.recipients)) == recip_sig
            and m.content.strip().lower() == cleaned_content.lower()
            for m in self.state.diplomacy_messages[-12:]
        ):
            return self._fail(
                "DUPLICATE_MESSAGE",
                "You already sent this exact message to the same recipient(s) in this negotiation window.",
                hint="Either propose a binding deal or finish/proceed with your turn instead of repeating yourself.",
            )

        msg = DiplomacyMessage(
            seq=self.state.event_seq + 1,
            round=self.state.round,
            phase=self.state.phase,
            window_id=self.state.diplomacy_window_id,
            channel=action.channel,
            sender=player_id,
            recipients=valid_recips,
            content=cleaned_content,
        )
        self._emit("DIPLOMACY_MESSAGE_SENT", player_id, {"message": msg.model_dump(mode="json")})
        return self._ok()

    def _validate_bundle_structure(self, bundle: TradeBundle, allow_action_cards: bool) -> tuple[bool, str, str]:
        """Structural legality of a bundle that does NOT look at anybody's private holdings."""
        if len(bundle.promissory_notes) > 1:
            return False, "PROMISSORY_LIMIT_EXCEEDED", "Official TI4 rule: max 1 promissory note per side per transaction."
        for note in bundle.promissory_notes:
            issuer_str, _, ntype = note.partition(":")
            if (
                issuer_str not in {f.value for f in self.state.players}
                or ntype not in {t.value for t in PromissoryNoteType}
            ):
                return False, "INVALID_PROMISSORY_NOTE", f"'{note}' is not a valid '<issuer>:<note_type>' promissory note."
        if bundle.action_cards:
            if not allow_action_cards:
                return False, "ARBITERS_REQUIRED", "Only transactions involving Hacan (Arbiters) may include action cards."
            for cid in bundle.action_cards:
                if cid not in ACTION_CARDS:
                    return False, "INVALID_ACTION_CARD", f"Unknown action card '{cid}'."
        return True, "", ""

    def _validate_bundle_public(self, sender: FactionId, bundle: TradeBundle, allow_action_cards: bool) -> tuple[bool, str, str]:
        """Validate the side of a bundle owed by ANOTHER player using only public information.

        Trade goods / commodities are public; promissory notes and action cards in hand are hidden, so they are
        checked only structurally here (anti hand-enumeration). The owner's private holdings are checked when the
        owner accepts (`_validate_bundle`), and a failure there is reported only to the owner.
        """
        pl = self.state.players[sender]
        if bundle.trade_goods > pl.trade_goods:
            extra = (
                f" (they have {pl.commodities} commodities — request `commodities` to receive them as Trade Goods!)"
                if pl.commodities > 0
                else ""
            )
            return False, "INSUFFICIENT_RESOURCES", f"{sender.value} only has {pl.trade_goods} trade goods{extra}."
        if bundle.commodities > pl.commodities:
            extra = f" (they have {pl.trade_goods} trade goods)" if pl.trade_goods > 0 else ""
            return False, "INSUFFICIENT_RESOURCES", f"{sender.value} only has {pl.commodities} commodities{extra}."
        return self._validate_bundle_structure(bundle, allow_action_cards)

    def _validate_bundle(
        self,
        sender: FactionId,
        receiver: FactionId,
        bundle: TradeBundle,
        allow_action_cards: bool,
        *,
        is_offer: bool = False,
    ) -> tuple[bool, str, str]:
        """Full validation of the side of a bundle owed by `sender`, against `sender`'s private holdings.

        Must only be used when `sender` is the acting player (its error text describes the actor's own hand).
        """
        ok, code, msg = self._validate_bundle_structure(bundle, allow_action_cards)
        if not ok:
            return ok, code, msg
        pl = self.state.players[sender]
        if bundle.trade_goods > pl.trade_goods:
            extra = f" (you have {pl.commodities} commodities — offer `commodities` instead!)" if pl.commodities > 0 else ""
            return False, "INSUFFICIENT_RESOURCES", f"You only have {pl.trade_goods} trade goods{extra}."
        if bundle.commodities > pl.commodities:
            extra = f" (you have {pl.trade_goods} trade goods)" if pl.trade_goods > 0 else ""
            return False, "INSUFFICIENT_RESOURCES", f"You only have {pl.commodities} commodities{extra}."
        for note in bundle.promissory_notes:
            if note not in pl.promissory_notes_held:
                return False, "INVALID_PROMISSORY_NOTE", f"You do not hold promissory note '{note}'."
            # Cannot trade away a Support for the Throne that is already face-up in your play area
            issuer_str, ntype = note.split(":", 1)
            if ntype == PromissoryNoteType.SUPPORT_FOR_THE_THRONE.value and FactionId(issuer_str) in pl.support_from:
                return False, "INVALID_PROMISSORY_NOTE", "Cannot trade a face-up Support for the Throne received from another player."
        hand_copy = list(pl.action_cards)
        for cid in bundle.action_cards:
            if cid not in hand_copy:
                return False, "CARD_NOT_IN_HAND", f"You do not hold action card '{cid}'."
            hand_copy.remove(cid)
        return True, "", ""

    def _transaction_fulfillable(self, tx: PendingTransaction) -> bool:
        """Can BOTH sides of a pending transaction be executed right now (private check)?"""
        allow_ac = FactionId.HACAN in (tx.proposer, tx.target)
        ok_o, _, _ = self._validate_bundle(tx.proposer, tx.target, tx.offer, allow_ac, is_offer=True)
        ok_r, _, _ = self._validate_bundle(tx.target, tx.proposer, tx.request, allow_ac)
        return ok_o and ok_r

    @staticmethod
    def _bundle_is_empty(b: TradeBundle) -> bool:
        return (
            b.trade_goods == 0
            and b.commodities == 0
            and not b.promissory_notes
            and not b.action_cards
        )

    def _handle_propose_transaction(
        self, player_id: FactionId, action: ProposeTransactionAction
    ) -> StepResult:
        target = action.target_player
        if target == player_id or target not in self.state.players:
            return self._fail("INVALID_TARGET", f"Invalid transaction target '{target.value}'.")

        # Neighbor check (unless Hacan Guild Ships or Trade Convoys face-up in play area!)
        tc_note = f"{FactionId.HACAN.value}:{PromissoryNoteType.TRADE_CONVOYS.value}"
        has_global_trade = (
            FactionId.HACAN in (player_id, target)
            or tc_note in self.state.players[player_id].play_area_promissory_notes
            or tc_note in self.state.players[target].play_area_promissory_notes
        )
        if not has_global_trade:
            if target not in get_neighbors(self.state, player_id):
                return self._fail(
                    "NOT_NEIGHBORS",
                    f"{player_id.value} and {target.value} are not neighbors (only Hacan or Trade Convoys may transact globally).",
                )

        # Max 1 transaction per pair per turn
        pair = tuple(sorted((player_id, target), key=lambda f: f.value))
        if (pair[0], pair[1]) in self.state.transactions_this_turn:
            return self._fail(
                "TRANSACTION_LIMIT_REACHED",
                f"Already completed a transaction with {target.value} this turn.",
            )

        # Anti-spam: bounded number of proposals per player per negotiation window (declined ones count too)
        if self.state.proposal_counts_window.get(player_id, 0) >= MAX_PROPOSALS_PER_WINDOW:
            return self._fail(
                "PROPOSAL_BUDGET_EXCEEDED",
                f"Maximum {MAX_PROPOSALS_PER_WINDOW} transaction proposals per player per negotiation window.",
            )

        if self._bundle_is_empty(action.offer) and self._bundle_is_empty(action.request):
            return self._fail(
                "EMPTY_TRANSACTION",
                "Transaction must exchange at least 1 item (trade goods, commodities, promissory note, or action card).",
                hint="Include at least 1 item in offer or request, or use send_message / pass.",
            )

        allow_ac = FactionId.HACAN in (player_id, target)
        ok_o, code_o, msg_o = self._validate_bundle(player_id, target, action.offer, allow_ac, is_offer=True)
        if not ok_o:
            return self._fail(code_o, msg_o)
        # Request side: public information + structure only (never reveal the target's hidden hand)
        ok_r, code_r, msg_r = self._validate_bundle_public(target, action.request, allow_ac)
        if not ok_r:
            return self._fail(code_r, msg_r)

        tx = PendingTransaction(
            transaction_id=f"tx_{self.state.event_seq + 1}_{player_id.value}_{target.value}",
            proposer=player_id,
            target=target,
            offer=action.offer,
            request=action.request,
            non_binding_note=action.non_binding_note,
            note_origin=action.note_origin,
        )
        self._emit("TRANSACTION_PROPOSED", player_id, {"transaction": tx.model_dump(mode="json")})
        return self._ok()

    def _handle_respond_transaction(
        self, player_id: FactionId, action: RespondTransactionAction
    ) -> StepResult:
        tx = self.state.pending_transaction
        assert tx is not None
        if action.transaction_id != tx.transaction_id:
            return self._fail(
                "INVALID_TRANSACTION_ID",
                f"Expected transaction_id '{tx.transaction_id}', got '{action.transaction_id}'.",
            )
        allow_ac = FactionId.HACAN in (player_id, tx.proposer)
        if action.counter_offer:
            if tx.counter_count >= 1:
                return self._fail(
                    "COUNTER_OFFER_LIMIT_REACHED",
                    "Maximum 1 counter-offer per negotiation. You must either accept or decline.",
                )
            offer_b = action.offer or TradeBundle()
            req_b = action.request or TradeBundle()
            if self._bundle_is_empty(offer_b) and self._bundle_is_empty(req_b):
                return self._fail(
                    "EMPTY_TRANSACTION",
                    "Counter-offer must exchange at least 1 item (trade goods, commodities, promissory note, or action card).",
                    hint="Specify non-empty offer/request, or respond with decision='accept' or 'decline'.",
                )
            if action.non_binding_note is not None:
                note, origin = action.non_binding_note, action.note_origin
            else:
                note, origin = tx.non_binding_note, tx.note_origin

            def _canon_bundle(b: TradeBundle) -> tuple[int, int, tuple[str, ...], tuple[str, ...]]:
                return (b.trade_goods, b.commodities, tuple(sorted(b.promissory_notes)), tuple(sorted(b.action_cards)))

            if (
                _canon_bundle(offer_b) == _canon_bundle(tx.request)
                and _canon_bundle(req_b) == _canon_bundle(tx.offer)
                and (note or None) == (tx.non_binding_note or None)
            ):
                return self._fail(
                    "IDENTICAL_COUNTER_OFFER",
                    "Counter-offer proposes the exact same exchange as the pending proposal.",
                    hint="Accept the proposal instead (decision='accept'), or change the offer/request terms.",
                )
            ok_o, code_o, msg_o = self._validate_bundle(player_id, tx.proposer, offer_b, allow_ac, is_offer=True)
            if not ok_o:
                return self._fail(code_o, msg_o)
            ok_r, code_r, msg_r = self._validate_bundle_public(tx.proposer, req_b, allow_ac)
            if not ok_r:
                return self._fail(code_r, msg_r)
            counter_tx = PendingTransaction(
                transaction_id=f"tx_{self.state.event_seq + 1}_{player_id.value}_{tx.proposer.value}",
                proposer=player_id,
                target=tx.proposer,
                offer=offer_b,
                request=req_b,
                non_binding_note=note,
                note_origin=origin,
                counter_count=tx.counter_count + 1,
            )
            self._emit("TRANSACTION_COUNTERED", player_id, {"transaction": counter_tx.model_dump(mode="json")})
            return self._ok()

        accepted = bool(action.accept)
        failed = False
        if accepted:
            # The accepting player's own side is checked against its private holdings; the error is shown
            # only to that player (it describes its own hand).
            ok_r, code_r, msg_r = self._validate_bundle(player_id, tx.proposer, tx.request, allow_ac)
            if not ok_r:
                return self._fail(code_r, msg_r, hint="You cannot fulfil this deal: decline it (or counter-offer).")
            ok_o, _, _ = self._validate_bundle(tx.proposer, player_id, tx.offer, allow_ac, is_offer=True)
            if not ok_o:
                # Proposer can no longer pay (should not happen): resolve as a failed, non-executed deal.
                accepted, failed = False, True

        self._emit(
            "TRANSACTION_RESOLVED",
            player_id,
            {
                "transaction_id": tx.transaction_id,
                "proposer": tx.proposer.value,
                "target": tx.target.value,
                "accepted": accepted,
                "failed": failed,
                "offer": tx.offer.model_dump(mode="json"),
                "request": tx.request.model_dump(mode="json"),
                "non_binding_note": tx.non_binding_note,
                "note_origin": tx.note_origin,
            },
        )
        if accepted and FactionId.MENTAK in self.state.players:
            for participant in (tx.proposer, tx.target):
                self._maybe_trigger_mentak_pillage(participant)
        self._check_victory()
        return self._ok()

    # ------------------------------------------------------------------
    # LIFO Reactive Timing Stack (ALL 18 Action Cards, 4 Notes, Quash, etc.)
    # ------------------------------------------------------------------

    def _push_reactive_window(
        self,
        window_type: str,
        candidates: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> bool:
        if not candidates:
            return False
        win = ReactiveWindow(
            window_id=f"rw_{self.state.event_seq + 1}_{window_type}",
            window_type=window_type,
            queue=candidates,
            context=context,
        )
        self._emit("REACTIVE_WINDOW_PUSHED", None, {"window": win.model_dump(mode="json")})
        return True

    def _sabotage_candidates(self, caster: FactionId) -> list[dict[str, Any]]:
        order = self._clockwise_from(self._factions_by_seat(), caster)[1:]
        candidates: list[dict[str, Any]] = []
        for other in order:
            if self.state.phase == Phase.AGENDA and other in self.state.agenda_political_secrets:
                continue
            pl_o = self.state.players[other]
            opts: list[str] = []
            if "sabotage" in pl_o.action_cards:
                opts.append("sabotage")
            if (
                "instinct_training" in pl_o.technologies
                and "instinct_training" not in pl_o.exhausted_technologies
                and pl_o.strategy_tokens >= 1
            ):
                opts.append("instinct_training")
            if opts:
                candidates.append({"player_id": other.value, "options": opts})
        return candidates

    def _open_sabotage_window(
        self,
        caster: FactionId,
        card_id: str,
        params: dict[str, Any],
        resume_tag: str,
        resume_payload: dict[str, Any],
        depth: int = 0,
    ) -> bool:
        """Open a pre-filtered Sabotage window; if nobody holds Sabotage, resolve card immediately."""
        candidates = self._sabotage_candidates(caster) if card_id != "sabotage" else []

        if not candidates or depth >= 4:
            self._resolve_card_effect(caster, card_id, params, resume_tag, resume_payload)
            return False

        self._push_reactive_window(
            TimingWindow.ON_ACTION_CARD_PLAYED.value,
            candidates,
            {
                "caster": caster.value,
                "card_id": card_id,
                "params": params,
                "resume_tag": resume_tag,
                "resume_payload": resume_payload,
                "depth": depth,
            },
        )
        return True

    def _reactive_option_available(self, player_id: FactionId, opt: str) -> bool:
        """Whether `player_id` can still use reactive option `opt` (card in hand / resources / note held)."""
        pl = self.state.players[player_id]
        if opt == "munitions_reserves":
            return pl.trade_goods >= 2
        if opt == "wrath_of_kenara":
            return pl.trade_goods >= 1
        if opt == "quash":
            return pl.strategy_tokens >= 1
        if opt.startswith("political_secret:"):
            issuer = opt.split(":", 1)[1]
            return f"{issuer}:{PromissoryNoteType.POLITICAL_SECRET.value}" in pl.promissory_notes_held
        if opt in ("ceasefire", "minister_of_peace"):
            return True
        return opt in pl.action_cards

    def _consume_reactive_option(self, player_id: FactionId, win: ReactiveWindow, opt: str) -> bool:
        """Remove only `opt` from the acting player's entry of `win` (a working copy of the top window).

        The entry is dropped once no still-usable option remains, so a player may use several distinct
        options in one window (e.g. Morale Boost + Munitions Reserves). Emits REACTIVE_WINDOW_UPDATED and
        returns whether the window still has queued entries.
        """
        if win.queue and win.queue[0].get("player_id") == player_id.value:
            entry = dict(win.queue[0])
            remaining = [o for o in entry["options"] if o != opt and self._reactive_option_available(player_id, o)]
            if remaining:
                entry["options"] = remaining
                win.queue[0] = entry
            else:
                win.queue.pop(0)
        self._emit("REACTIVE_WINDOW_UPDATED", player_id, {"window": win.model_dump(mode="json")})
        return bool(win.queue)

    def _play_reactive_card(
        self,
        player_id: FactionId,
        win: ReactiveWindow,
        opt: str,
        card_params: dict[str, Any],
        resume_tag: str,
        resume_payload: dict[str, Any],
        sabotage_params: dict[str, Any] | None = None,
    ) -> StepResult:
        """Play action card `opt` from a reactive window: discard it, consume the option (closing the window
        when nothing remains queued) and open the Sabotage window (which resolves the card if nobody can)."""
        self._emit("ACTION_CARD_PLAYED", player_id, {"faction": player_id.value, "card_id": opt, "params": card_params})
        if not self._consume_reactive_option(player_id, win, opt):
            self._emit("REACTIVE_WINDOW_POPPED", player_id, {})
        self._open_sabotage_window(
            caster=player_id,
            card_id=opt,
            params=card_params if sabotage_params is None else sabotage_params,
            resume_tag=resume_tag,
            resume_payload=resume_payload,
        )
        return self._ok()

    def _handle_play_reactive(self, player_id: FactionId, action: PlayReactiveAction) -> StepResult:
        win = self.state.reactive_stack[-1].model_copy(deep=True)
        entry = win.queue[0]
        allowed_opts: list[str] = list(entry["options"])

        if not action.play:
            win.queue.pop(0)
            if win.queue:
                self._emit("REACTIVE_WINDOW_UPDATED", player_id, {"window": win.model_dump(mode="json")})
            else:
                self._emit("REACTIVE_WINDOW_UPDATED", player_id, {"window": win.model_dump(mode="json")})
                self._close_top_reactive_window()
            return self._ok()

        opt = action.option_id
        if opt is None or opt not in allowed_opts:
            return self._fail(
                "INVALID_REACTIVE_OPTION",
                f"Option '{opt}' is not valid in window '{win.window_type}'.",
                hint=f"Allowed options: {allowed_opts}",
            )

        wtype = win.window_type

        # 1. Sabotage / Xxcha Instinct Training window (LIFO stackable)
        if wtype == TimingWindow.ON_ACTION_CARD_PLAYED.value and opt == "sabotage":
            self._emit(
                "ACTION_CARD_PLAYED",
                player_id,
                {
                    "faction": player_id.value,
                    "card_id": "sabotage",
                    "params": {
                        "target_card": win.context["card_id"],
                        "caster": win.context.get("caster"),
                        "target_faction": win.context.get("caster"),
                    },
                },
            )
            win.cancelled = True
            win.queue = []
            self._emit("REACTIVE_WINDOW_UPDATED", player_id, {"window": win.model_dump(mode="json")})
            # Official Sabotage text: "Cancel 1 action card played by another player other than Sabotage" —
            # a Sabotage cannot itself be sabotaged, so the cancelled card resolves (as cancelled) right away.
            self._close_top_reactive_window()
            return self._ok()

        if wtype == TimingWindow.ON_ACTION_CARD_PLAYED.value and opt == "instinct_training":
            pl_it = self.state.players[player_id]
            if pl_it.strategy_tokens < 1 or "instinct_training" in pl_it.exhausted_technologies:
                return self._fail("INSUFFICIENT_TOKENS", "Instinct Training requires 1 strategy token and must be ready.")
            self._emit(
                "TOKENS_UPDATED",
                player_id,
                {"faction": player_id.value, "tactic": pl_it.tactic_tokens, "fleet": pl_it.fleet_tokens, "strategy": pl_it.strategy_tokens - 1},
            )
            self._emit("TECH_EXHAUSTED", player_id, {"faction": player_id.value, "tech_id": "instinct_training"})
            win.cancelled = True
            win.queue = []
            self._emit("REACTIVE_WINDOW_UPDATED", player_id, {"window": win.model_dump(mode="json")})
            self._close_top_reactive_window()
            return self._ok()

        # 2. On Strategy Card Picked (Public Disgrace)
        if wtype == TimingWindow.ON_STRATEGY_CARD_PICKED.value and opt == "public_disgrace":
            self._emit("ACTION_CARD_PLAYED", player_id, {"faction": player_id.value, "card_id": "public_disgrace", "params": dict(win.context)})
            win.queue = []
            self._emit("REACTIVE_WINDOW_UPDATED", player_id, {"window": win.model_dump(mode="json")})
            self._emit("REACTIVE_WINDOW_POPPED", player_id, {})
            self._open_sabotage_window(
                caster=player_id,
                card_id="public_disgrace",
                params={},
                resume_tag="public_disgrace",
                resume_payload=dict(win.context),
            )
            return self._ok()

        # 3. After System Activation (Flank Speed, Ceasefire, Minister of Peace)
        if wtype == TimingWindow.AFTER_SYSTEM_ACTIVATION.value:
            if opt == "flank_speed":
                return self._play_reactive_card(player_id, win, opt, {}, "flank_speed", {})

            if opt == "ceasefire":
                active_f = FactionId(win.context["active_player"])
                note = f"{active_f.value}:{PromissoryNoteType.CEASEFIRE.value}"
                self._emit("CEASEFIRE_TRIGGERED", player_id, {"holder": player_id.value, "issuer": active_f.value, "system_id": win.context["system_id"]})
                self._emit("PROMISSORY_NOTE_RETURNED", player_id, {"note": note, "holder": player_id.value, "issuer": active_f.value})
                self._emit("REACTIVE_WINDOW_POPPED", player_id, {})
                self._cancel_tactical_movement()
                return self._ok()

            if opt == "minister_of_peace":
                self._emit("MINISTER_OF_PEACE_TRIGGERED", player_id, {"minister": player_id.value, "system_id": win.context["system_id"]})
                self._emit("LAW_DISCARDED", player_id, {"agenda_id": "minister_of_peace"})
                self._emit("REACTIVE_WINDOW_POPPED", player_id, {})
                self._cancel_tactical_movement()
                return self._ok()

            if opt == "spatial_conduit_cylinder":
                pl_scc = self.state.players[player_id]
                if "spatial_conduit_cylinder" in pl_scc.exhausted_technologies:
                    return self._fail("TECH_EXHAUSTED", "Spatial Conduit Cylinder is already exhausted.")
                self._emit("TECH_EXHAUSTED", player_id, {"faction": player_id.value, "tech_id": "spatial_conduit_cylinder"})
                self._mark_tactical_flag("spatial_conduit_active", True)
                if not self._consume_reactive_option(player_id, win, opt):
                    self._close_top_reactive_window()
                return self._ok()

            if opt == "nullification_field":
                pl_nf = self.state.players[player_id]
                if pl_nf.strategy_tokens < 1 or "nullification_field" in pl_nf.exhausted_technologies:
                    return self._fail("INSUFFICIENT_TOKENS", "Nullification Field requires 1 strategy token and must be ready.")
                self._emit(
                    "TOKENS_UPDATED",
                    player_id,
                    {"faction": player_id.value, "tactic": pl_nf.tactic_tokens, "fleet": pl_nf.fleet_tokens, "strategy": pl_nf.strategy_tokens - 1},
                )
                self._emit("TECH_EXHAUSTED", player_id, {"faction": player_id.value, "tech_id": "nullification_field"})
                self._emit("REACTIVE_WINDOW_POPPED", player_id, {})
                self._emit("TACTICAL_STATE_UPDATED", player_id, {"tactical": None})
                self._advance_to_next_action_player()
                return self._ok()

        # 4. Start of Combat Round (Morale Boost, Skilled Retreat, Munitions Reserves, Wrath of Kenara)
        #    A player may use several of their options in the same window (e.g. Morale Boost + Munitions Reserves).
        if wtype == TimingWindow.START_OF_COMBAT_ROUND.value:
            if opt == "skilled_retreat":
                assert self.state.tactical is not None and self.state.tactical.combat is not None
                valid_ret = get_valid_retreat_systems(
                    self.state, player_id, self.state.tactical.combat.system_id, allow_empty_adjacent=True
                )
                dest = _param_choice(action.params, "retreat_to", valid_ret, "retreat system")
                if dest is None:
                    dest = valid_ret[0] if valid_ret else None
                if dest is None:
                    return self._fail("INVALID_RETREAT", "No valid adjacent retreat system for Skilled Retreat.")
                return self._play_reactive_card(player_id, win, opt, {"retreat_to": dest}, "skilled_retreat", {"retreat_to": dest})

            if opt == "munitions_reserves":
                if self.state.players[player_id].trade_goods < 2:
                    return self._fail("INSUFFICIENT_RESOURCES", "Munitions Reserves requires 2 trade goods.")
                self._emit("TRADE_GOODS_CHANGED", player_id, {"faction": player_id.value, "delta": -2})
                self._set_combat_flag(player_id, "barony_reroll", True)
                if not self._consume_reactive_option(player_id, win, opt):
                    self._close_top_reactive_window()
                return self._ok()

            if opt == "wrath_of_kenara":
                tg_have = self.state.players[player_id].trade_goods
                if tg_have < 1:
                    return self._fail("INSUFFICIENT_RESOURCES", "Wrath of Kenara requires at least 1 trade good.")
                budget = _param_int(action.params, "trade_goods", minimum=1)
                budget = tg_have if budget is None else budget
                if budget > tg_have:
                    return self._fail("INSUFFICIENT_RESOURCES", f"You only have {tg_have} trade goods.")
                # Budget only: 1 TG is spent per die that +1 turns into a hit (charged after the roll).
                self._set_combat_flag(player_id, "hacan_flagship_bonus", budget)
                if not self._consume_reactive_option(player_id, win, opt):
                    self._close_top_reactive_window()
                return self._ok()

            if opt == "war_funding":
                assert self.state.tactical is not None and self.state.tactical.combat is not None
                note = f"{FactionId.BARONY.value}:{PromissoryNoteType.WAR_FUNDING.value}"
                if note not in self.state.players[player_id].promissory_notes_held:
                    return self._fail("CARD_NOT_IN_HAND", "You do not hold Barony's War Funding promissory note.")
                self._emit("PROMISSORY_NOTE_RETURNED", player_id, {"note": note, "holder": player_id.value, "issuer": FactionId.BARONY.value})
                self._set_combat_flag(player_id, "war_funding", True)
                if not self._consume_reactive_option(player_id, win, opt):
                    self._close_top_reactive_window()
                return self._ok()

            if opt == "morale_boost":
                return self._play_reactive_card(player_id, win, opt, {}, "morale_boost", {})

            if opt == "emergency_repairs":
                assert self.state.tactical is not None and self.state.tactical.combat is not None
                return self._play_reactive_card(
                    player_id,
                    win,
                    opt,
                    {"system_id": self.state.tactical.combat.system_id},
                    "emergency_repairs",
                    {"system_id": self.state.tactical.combat.system_id},
                )

        # 5. On Sustain Damage (Direct Hit) — one Direct Hit per ship that sustained damage
        if wtype == TimingWindow.ON_SUSTAIN_DAMAGE.value and opt == "direct_hit":
            targets: list[str] = list(win.context.get("unit_types") or [win.context["unit_type"]])
            chosen = _param_choice(action.params, "unit_type", sorted(set(targets)), "unit type (ship that sustained damage)")
            if chosen is None:
                chosen = targets[0]
            targets.remove(chosen)
            payload = {k: v for k, v in win.context.items() if k != "unit_types"}
            payload["unit_type"] = chosen
            self._emit("ACTION_CARD_PLAYED", player_id, {"faction": player_id.value, "card_id": "direct_hit", "params": payload})
            if targets and self._reactive_option_available(player_id, "direct_hit"):
                # Other sustaining ships remain and another Direct Hit is in hand: keep offering it.
                win.context["unit_types"] = targets
                win.context["unit_type"] = targets[0]
                self._emit("REACTIVE_WINDOW_UPDATED", player_id, {"window": win.model_dump(mode="json")})
            else:
                self._emit("REACTIVE_WINDOW_POPPED", player_id, {})
            self._open_sabotage_window(
                caster=player_id, card_id="direct_hit", params={}, resume_tag="direct_hit", resume_payload=payload
            )
            return self._ok()

        # 6. Start of Invasion (Cripple Defenses, Disable, Bunker, Fire Team)
        if wtype == TimingWindow.START_OF_INVASION.value:
            if opt == "cripple_defenses":
                pds_planets: list[str] = list(win.context.get("pds_planets", []))
                req_pds_pid = _param_choice(action.params, "planet_id", pds_planets, "planet (enemy planet with PDS)")
                target_pid = req_pds_pid if req_pds_pid is not None else pds_planets[0]
                found_p = self.state.find_planet(target_pid)
                target_owner = found_p[1].owner.value if (found_p and found_p[1].owner) else None
                return self._play_reactive_card(
                    player_id,
                    win,
                    opt,
                    {"planet_id": target_pid, "target_faction": target_owner},
                    "cripple_defenses",
                    {"system_id": win.context["system_id"], "planet_id": target_pid},
                    sabotage_params={"planet_id": target_pid},
                )
            if opt == "disable":
                return self._play_reactive_card(
                    player_id,
                    win,
                    opt,
                    {"system_id": win.context["system_id"]},
                    "disable",
                    {"system_id": win.context["system_id"]},
                )
            if opt == "bunker":
                return self._play_reactive_card(
                    player_id,
                    win,
                    opt,
                    {"system_id": win.context["system_id"]},
                    "bunker",
                    {"system_id": win.context["system_id"]},
                )
            if opt == "fire_team":
                return self._play_reactive_card(
                    player_id,
                    win,
                    opt,
                    {"system_id": win.context["system_id"]},
                    "fire_team",
                    {"system_id": win.context["system_id"]},
                )
            if opt == "tekklar_legion":
                note = f"{FactionId.SARDAKK.value}:{PromissoryNoteType.TEKKLAR_LEGION.value}"
                if note not in self.state.players[player_id].promissory_notes_held:
                    return self._fail("CARD_NOT_IN_HAND", "You do not hold Sardakk's Tekklar Legion promissory note.")
                self._emit("PROMISSORY_NOTE_RETURNED", player_id, {"note": note, "holder": player_id.value, "issuer": FactionId.SARDAKK.value})
                self._mark_tactical_flag("tekklar_legion_faction", player_id)
                if not self._consume_reactive_option(player_id, win, opt):
                    self._close_top_reactive_window()
                return self._ok()

        # 7. On Commit Ground Forces (Parley)
        if wtype == TimingWindow.ON_COMMIT_GROUND_FORCES.value and opt == "parley":
            target_pid = win.context["planet_id"]
            return self._play_reactive_card(player_id, win, opt, {"planet_id": target_pid}, "parley", {"planet_id": target_pid})

        # 7b. After Agenda Revealed (Imperial Rider and all lite-2 Riders: predict outcome before votes; cannot vote)
        if wtype == TimingWindow.AFTER_AGENDA_REVEALED.value and opt in RIDER_CARD_IDS:
            valid_out = list(win.context.get("valid_outcomes") or [])
            outcome = _param_choice(action.params, "outcome", valid_out, "agenda outcome")
            if outcome is None:
                if not valid_out:
                    return self._fail("INVALID_OUTCOME", "No valid outcome to predict.")
                outcome = valid_out[0]
            extra_params: dict[str, Any] = {}
            for key in ("system_id", "planet_id", "tech_id"):
                if action.params.get(key) is not None:
                    extra_params[key] = action.params[key]
            # Keep exact lite-1 resume_tag/payload for Imperial Rider under lite-1
            if opt == "imperial_rider" and self.state.ruleset == "lite-1":
                return self._play_reactive_card(
                    player_id, win, opt, {"outcome": outcome}, "imperial_rider", {"outcome": outcome}
                )
            card_params = {"outcome": outcome, **extra_params}
            return self._play_reactive_card(
                player_id,
                win,
                opt,
                card_params,
                "agenda_rider",
                {"card_id": opt, "outcome": outcome, "params": extra_params},
            )

        # 8. When Agenda Revealed (Veto, Xxcha Quash, Political Secret)
        if wtype == TimingWindow.WHEN_AGENDA_REVEALED.value:
            if opt == "veto":
                return self._play_reactive_card(
                    player_id, win, opt, {"agenda_id": win.context["agenda_id"]}, "veto",
                    {"agenda_id": win.context["agenda_id"]}, sabotage_params={},
                )

            if opt == "quash":
                pl = self.state.players[player_id]
                if pl.strategy_tokens < 1:
                    return self._fail("INSUFFICIENT_TOKENS", "Quash requires 1 strategy token.")
                self._emit(
                    "TOKENS_UPDATED",
                    player_id,
                    {"faction": player_id.value, "tactic": pl.tactic_tokens, "fleet": pl.fleet_tokens, "strategy": pl.strategy_tokens - 1},
                )
                self._emit("QUASH_TRIGGERED", player_id, {"faction": player_id.value, "agenda_id": win.context["agenda_id"]})
                # The agenda is replaced: the whole window for it closes (a new one opens for the new agenda).
                self._emit("REACTIVE_WINDOW_POPPED", player_id, {})
                self._discard_and_replace_agenda()
                return self._ok()

            if opt == "political_favor":
                note = f"{FactionId.XXCHA.value}:{PromissoryNoteType.POLITICAL_FAVOR.value}"
                if note not in self.state.players[player_id].promissory_notes_held:
                    return self._fail("CARD_NOT_IN_HAND", "You do not hold Xxcha's Political Favor promissory note.")
                xx_pl = self.state.players[FactionId.XXCHA]
                if xx_pl.strategy_tokens < 1:
                    return self._fail("INSUFFICIENT_TOKENS", "Xxcha has no strategy token for Political Favor.")
                self._emit(
                    "TOKENS_UPDATED",
                    FactionId.XXCHA,
                    {"faction": FactionId.XXCHA.value, "tactic": xx_pl.tactic_tokens, "fleet": xx_pl.fleet_tokens, "strategy": xx_pl.strategy_tokens - 1},
                )
                self._emit("PROMISSORY_NOTE_RETURNED", player_id, {"note": note, "holder": player_id.value, "issuer": FactionId.XXCHA.value})
                self._emit("QUASH_TRIGGERED", player_id, {"faction": player_id.value, "agenda_id": win.context["agenda_id"], "source": "political_favor"})
                self._emit("REACTIVE_WINDOW_POPPED", player_id, {})
                self._discard_and_replace_agenda()
                return self._ok()

            if opt.startswith("political_secret:"):
                issuer = FactionId(opt.split(":", 1)[1])
                note = f"{issuer.value}:{PromissoryNoteType.POLITICAL_SECRET.value}"
                self._emit("PROMISSORY_NOTE_RETURNED", player_id, {"note": note, "holder": player_id.value, "issuer": issuer.value})
                self._emit("AGENDA_STATE_UPDATED", player_id, {"political_secret_target": issuer.value})
                # Remove silenced issuer from remaining queue if they held veto/quash
                win.queue = [q for q in win.queue if q["player_id"] != issuer.value]
                if not self._consume_reactive_option(player_id, win, opt):
                    self._close_top_reactive_window()
                return self._ok()

        # 9. After Speaker Votes (Bribery, Distinguished Councilor)
        if wtype == TimingWindow.AFTER_SPEAKER_VOTES.value:
            if opt == "bribery":
                pl = self.state.players[player_id]
                tg_in = _param_int(action.params, "trade_goods")
                tg_spend = tg_in if tg_in is not None else min(pl.trade_goods, 1)
                if tg_spend <= 0 or tg_spend > pl.trade_goods:
                    return self._fail("INSUFFICIENT_RESOURCES", f"Bribery requires 1..{pl.trade_goods} trade goods, got {tg_spend}.")
                voted_out = self.state.agenda_player_votes[player_id][0]
                bribe = {"trade_goods": tg_spend, "outcome": voted_out}
                return self._play_reactive_card(player_id, win, opt, bribe, "bribery", bribe)
            if opt == "distinguished_councilor":
                voted_out = self.state.agenda_player_votes[player_id][0]
                dc_payload = {"votes": 5, "outcome": voted_out}
                return self._play_reactive_card(
                    player_id, win, opt, dc_payload, "distinguished_councilor", dc_payload
                )

        if wtype == TimingWindow.AFTER_PLANET_CLAIMED.value and opt == "integrated_economy":
            pl = self.state.players[player_id]
            pid = str(win.context["planet_id"])
            sid = str(win.context["system_id"])
            max_cost = int(win.context["max_cost"])
            found = self.state.find_planet(pid)
            if found is None or found[1].owner != player_id:
                return self._fail("INVALID_TARGET", f"Planet '{pid}' is no longer controlled by you.")
            sys = self.state.systems[sid]
            techs = set(pl.technologies)
            raw_units = action.params.get("units")
            if raw_units is None:
                reg = any(law.agenda_id == "regulated_conscription" for law in self.state.active_laws)
                tg_mult = 2 if "mirror_computing" in techs else 1
                avail_res = (
                    ready_resources(self.state, player_id)
                    + pl.trade_goods * tg_mult
                    + (1 if "sarween_tools" in techs else 0)
                )
                eff_budget = max(1, min(max_cost, avail_res))
                max_inf = eff_budget if reg else eff_budget * 2
                raw_units = {UnitType.INFANTRY.value: max_inf}
            if not isinstance(raw_units, dict) or not raw_units:
                return self._fail("INVALID_PARAMS", "integrated_economy requires non-empty `units` dict.")
            parsed_units: dict[UnitType, int] = {}
            new_any_ships = 0
            new_nf_ships = 0
            for u_str, cnt_raw in raw_units.items():
                try:
                    utype = UnitType(str(u_str))
                except ValueError:
                    return self._fail("INVALID_UNIT", f"Unknown unit type '{u_str}'.")
                cnt = int(cnt_raw)
                if cnt <= 0:
                    continue
                if utype in (UnitType.PDS, UnitType.SPACE_DOCK):
                    return self._fail("INVALID_UNIT", f"Cannot produce structure '{utype.value}' with Integrated Economy.")
                if utype == UnitType.WAR_SUN and not can_produce_war_sun(player_id, techs, self.state.ruleset):
                    return self._fail("INVALID_UNIT", "Cannot produce War Sun without War Sun technology.")
                spec = get_unit_spec(utype, player_id, techs, ruleset=self.state.ruleset)
                if spec.plastic_limit is not None and count_player_plastic(self.state, player_id, utype) + cnt > spec.plastic_limit:
                    return self._fail("PLASTIC_LIMIT_EXCEEDED", f"Plastic limit exceeded for {utype.value}.")
                parsed_units[utype] = parsed_units.get(utype, 0) + cnt
                if utype in SHIP_TYPES:
                    new_any_ships += cnt
                if utype in NON_FIGHTER_SHIPS:
                    new_nf_ships += cnt
            if not parsed_units:
                return self._fail("INVALID_PARAMS", "integrated_economy must produce at least 1 unit.")
            is_blockaded = any(other != player_id and fl.total_ships() > 0 for other, fl in sys.space_units.items())
            if is_blockaded and new_any_ships > 0:
                return self._fail("SPACE_DOCK_BLOCKADED", "System is blockaded; only Infantry can be produced.")
            existing_fl = sys.space_units.get(player_id)
            existing_nf = existing_fl.total_non_fighter_ships() if existing_fl else 0
            if new_nf_ships > 0 and existing_nf + new_nf_ships > self._fleet_supply_limit(player_id):
                return self._fail("EXCEEDS_FLEET_SUPPLY", "Production exceeds fleet supply.")
            reg_con = any(law.agenda_id == "regulated_conscription" for law in self.state.active_laws)
            # Check raw combined unit cost against planet's resource value (before Sarween discount)
            raw_cost = production_cost(parsed_units, player_id, techs - {"sarween_tools"}, regulated_conscription=reg_con, ruleset=self.state.ruleset)
            if raw_cost > max_cost:
                return self._fail("PRODUCTION_LIMIT_EXCEEDED", f"Integrated Economy max combined cost on '{pid}' is {max_cost}, got {raw_cost}.")
            pay_cost = production_cost(parsed_units, player_id, techs, regulated_conscription=reg_con, ruleset=self.state.ruleset)
            sp_planets = list(action.params.get("spend_planets") or [])
            sp_tg = int(action.params.get("spend_trade_goods", 0))
            if pay_cost > 0:
                if not sp_planets and sp_tg == 0:
                    auto_pay = select_planets_for_spend(self.state, player_id, pay_cost, "resources")
                    if auto_pay is None:
                        return self._fail("INSUFFICIENT_RESOURCES", f"Need {pay_cost} resources for Integrated Economy.")
                    sp_planets, sp_tg = auto_pay
                else:
                    ok_sp, msg_sp = validate_spend(self.state, player_id, sp_planets, sp_tg, pay_cost, "resources")
                    if not ok_sp:
                        return self._fail("INSUFFICIENT_RESOURCES", msg_sp)
            else:
                sp_planets, sp_tg = [], 0
            self._emit(
                "UNITS_PRODUCED",
                player_id,
                {
                    "faction": player_id.value,
                    "system_id": sid,
                    "planet_id": pid,
                    "units": {u.value: c for u, c in parsed_units.items()},
                    "spent_planets": sp_planets,
                    "spent_tg": sp_tg,
                    "reason": "integrated_economy",
                },
            )
            self._enforce_capacity(sid, player_id)
            self._close_top_reactive_window()
            return self._ok()

        if wtype == TimingWindow.END_OF_STRATEGY_PHASE.value and opt == "quantum_datahub_node":
            pl_q = self.state.players[player_id]
            if pl_q.strategy_tokens < 1 or pl_q.trade_goods < 3:
                return self._fail("INSUFFICIENT_RESOURCES", "Quantum Datahub Node requires 1 strategy token and 3 trade goods.")
            others = [f for f in self._factions_by_seat() if f != player_id and self.state.players[f].strategy_cards]
            req_t = _param_choice(action.params, "target_faction", [f.value for f in others], "other player")
            target_f = FactionId(req_t) if req_t is not None else others[0]
            my_cards = [c.value for c in pl_q.strategy_cards]
            their_cards = [c.value for c in self.state.players[target_f].strategy_cards]
            req_give = _param_choice(action.params, "give_card", my_cards, "strategy card to give")
            req_take = _param_choice(action.params, "take_card", their_cards, "strategy card to take")
            give_c = req_give if req_give is not None else my_cards[0]
            take_c = req_take if req_take is not None else their_cards[0]
            self._emit(
                "TOKENS_UPDATED",
                player_id,
                {"faction": player_id.value, "tactic": pl_q.tactic_tokens, "fleet": pl_q.fleet_tokens, "strategy": pl_q.strategy_tokens - 1},
            )
            self._emit("TRADE_GOODS_CHANGED", player_id, {"faction": player_id.value, "delta": -3, "reason": "quantum_datahub_node"})
            self._emit("TRADE_GOODS_CHANGED", target_f, {"faction": target_f.value, "delta": 3, "reason": "quantum_datahub_node"})
            self._emit(
                "STRATEGY_CARDS_SWAPPED",
                player_id,
                {"faction_a": player_id.value, "card_a": give_c, "faction_b": target_f.value, "card_b": take_c},
            )
            self._close_top_reactive_window()
            return self._ok()

        if wtype == TimingWindow.AFTER_COMBAT_ROUND.value and opt == "exotrireme_sacrifice":
            assert self.state.tactical is not None and self.state.tactical.combat is not None
            cb = self.state.tactical.combat
            sid = cb.system_id
            opp = cb.defender if player_id == cb.attacker else cb.attacker
            my_fl = self.state.systems[sid].space_units.get(player_id)
            opp_fl = self.state.systems[sid].space_units.get(opp)
            if my_fl is None or my_fl.count(UnitType.DREADNOUGHT) <= 0:
                return self._fail("INSUFFICIENT_UNITS", "No Exotrireme II in system to sacrifice.")
            if opp_fl is None or opp_fl.total_ships() <= 0:
                return self._fail("INVALID_TARGET", "Opponent has no ships in system.")
            # Destroy 1 Sardakk Dreadnought
            dmg_self = {UnitType.DREADNOUGHT.value: 1} if my_fl.damaged.get(UnitType.DREADNOUGHT, 0) > 0 else {}
            pay_self: dict[str, Any] = {
                "faction": player_id.value,
                "system_id": sid,
                "units": {UnitType.DREADNOUGHT.value: 1},
                "reason": "exotrireme_sacrifice",
            }
            if dmg_self:
                pay_self["damaged_destroyed"] = dmg_self
            # Choose up to 2 opponent ships (explicit targets or 2 most expensive ships)
            req_targets = action.params.get("targets")
            opp_destroyed: dict[UnitType, int] = {}
            if isinstance(req_targets, list) and req_targets:
                if len(req_targets) > 2:
                    return self._fail("INVALID_PARAMS", "Exotrireme II can destroy at most 2 ships.")
                for u_str in req_targets:
                    try:
                        ut = UnitType(str(u_str))
                    except ValueError:
                        return self._fail("INVALID_UNIT", f"Unknown unit '{u_str}'.")
                    if ut not in SHIP_TYPES or opp_destroyed.get(ut, 0) + 1 > opp_fl.count(ut):
                        return self._fail("INVALID_TARGET", f"Opponent does not have enough '{ut.value}' in system.")
                    opp_destroyed[ut] = opp_destroyed.get(ut, 0) + 1
            else:
                rem = 2
                for ut in reversed(DESTROY_PRIORITY):
                    if rem <= 0:
                        break
                    avail = opp_fl.count(ut)
                    take = min(avail, rem)
                    if take > 0:
                        opp_destroyed[ut] = take
                        rem -= take
            self._emit("UNITS_DESTROYED", player_id, pay_self)
            if opp_destroyed:
                dmg_opp = {
                    u.value: min(c, opp_fl.damaged.get(u, 0))
                    for u, c in opp_destroyed.items()
                    if opp_fl.damaged.get(u, 0) > 0
                }
                pay_opp: dict[str, Any] = {
                    "faction": opp.value,
                    "system_id": sid,
                    "units": {u.value: c for u, c in opp_destroyed.items()},
                    "reason": "exotrireme_sacrifice",
                }
                if dmg_opp:
                    pay_opp["damaged_destroyed"] = dmg_opp
                self._emit("UNITS_DESTROYED", opp, pay_opp)
            self._close_top_reactive_window()
            return self._ok()

        if wtype == TimingWindow.AFTER_SPACE_COMBAT.value and opt == "salvage_operations":
            sid = str(win.context["system_id"])
            eligible: list[str] = list(win.context.get("eligible_units") or [])
            req_u = _param_choice(action.params, "unit_type", eligible, "ship type destroyed in this combat")
            chosen_str = req_u if req_u is not None else (eligible[0] if eligible else None)
            if chosen_str is None:
                return self._fail("INVALID_TARGET", "No eligible ship to produce with Salvage Operations.")
            utype = UnitType(chosen_str)
            pl_so = self.state.players[player_id]
            techs = set(pl_so.technologies)
            reg_con = any(law.agenda_id == "regulated_conscription" for law in self.state.active_laws)
            cost = production_cost({utype: 1}, player_id, techs, regulated_conscription=reg_con, ruleset=self.state.ruleset)
            sp_planets = list(action.params.get("spend_planets") or [])
            sp_tg = int(action.params.get("spend_trade_goods", 0))
            if cost > 0:
                if not sp_planets and sp_tg == 0:
                    auto_pay = select_planets_for_spend(self.state, player_id, cost, "resources")
                    if auto_pay is None:
                        return self._fail("INSUFFICIENT_RESOURCES", f"Need {cost} resources for Salvage Operations.")
                    sp_planets, sp_tg = auto_pay
                else:
                    ok_sp, msg_sp = validate_spend(self.state, player_id, sp_planets, sp_tg, cost, "resources")
                    if not ok_sp:
                        return self._fail("INSUFFICIENT_RESOURCES", msg_sp)
            else:
                sp_planets, sp_tg = [], 0
            self._emit(
                "UNITS_PRODUCED",
                player_id,
                {
                    "faction": player_id.value,
                    "system_id": sid,
                    "planet_id": sid,
                    "units": {utype.value: 1},
                    "spent_planets": sp_planets,
                    "spent_tg": sp_tg,
                    "reason": "salvage_operations",
                },
            )
            self._enforce_capacity(sid, player_id)
            self._close_top_reactive_window()
            return self._ok()

        if wtype == TimingWindow.START_OF_FACTION_TURN.value and opt == "military_support":
            note = f"{FactionId.SOL.value}:{PromissoryNoteType.MILITARY_SUPPORT.value}"
            if note not in self.state.players[player_id].promissory_notes_held:
                return self._fail("CARD_NOT_IN_HAND", "You do not hold Sol's Military Support promissory note.")
            mine = controlled_planets(self.state, player_id)
            if not mine:
                return self._fail("NO_PLANETS", "No controlled planets for Military Support.")
            req_pid = _param_choice(action.params, "planet_id", [p.planet_id for p in mine], "planet you control")
            target_p = next((p for p in mine if p.planet_id == req_pid), mine[0])
            sol_pl = self.state.players[FactionId.SOL]
            if sol_pl.strategy_tokens >= 1:
                self._emit(
                    "TOKENS_UPDATED",
                    FactionId.SOL,
                    {"faction": FactionId.SOL.value, "tactic": sol_pl.tactic_tokens, "fleet": sol_pl.fleet_tokens, "strategy": sol_pl.strategy_tokens - 1},
                )
            self._emit("INFANTRY_PLACED", player_id, {"planet_id": target_p.planet_id, "count": 2, "reason": "military_support"})
            self._emit("PROMISSORY_NOTE_RETURNED", player_id, {"note": note, "holder": player_id.value, "issuer": FactionId.SOL.value})
            self._close_top_reactive_window()
            return self._ok()

        if wtype == TimingWindow.AFTER_TECH_RESEARCHED.value and opt == "research_agreement":
            note = f"{FactionId.JOL_NAR.value}:{PromissoryNoteType.RESEARCH_AGREEMENT.value}"
            if note not in self.state.players[player_id].promissory_notes_held:
                return self._fail("CARD_NOT_IN_HAND", "You do not hold Jol-Nar's Research Agreement promissory note.")
            tech_id = str(win.context["tech_id"])
            self._emit(
                "TECH_RESEARCHED",
                player_id,
                {"faction": player_id.value, "tech_id": tech_id, "spent_planets": [], "spent_tg": 0, "specialty_planets": [], "reason": "research_agreement"},
            )
            self._emit("PROMISSORY_NOTE_RETURNED", player_id, {"note": note, "holder": player_id.value, "issuer": FactionId.JOL_NAR.value})
            self._close_top_reactive_window()
            return self._ok()

        return self._fail("INTERNAL_ERROR", f"Unhandled reactive option '{opt}' in '{wtype}'.")

    def _close_top_reactive_window(self) -> None:
        if not self.state.reactive_stack:
            return
        win = self.state.reactive_stack[-1].model_copy(deep=True)
        self._emit("REACTIVE_WINDOW_POPPED", None, {})

        wtype = win.window_type
        if wtype == TimingWindow.ON_ACTION_CARD_PLAYED.value:
            caster = FactionId(win.context["caster"])
            card_id = win.context["card_id"]
            params = win.context.get("params", {})
            resume_tag = win.context["resume_tag"]
            resume_payload = win.context.get("resume_payload", {})

            if win.cancelled:
                self._emit("ACTION_CARD_CANCELLED", caster, {"caster": caster.value, "card_id": card_id, "resume_tag": resume_tag})
                self._after_card_cancelled(resume_tag)
            else:
                self._resolve_card_effect(caster, card_id, params, resume_tag, resume_payload)
            return

        if wtype == TimingWindow.ON_STRATEGY_CARD_PICKED.value:
            self._after_strategy_card_pick_finalized()
            return

        if wtype == TimingWindow.AFTER_SYSTEM_ACTIVATION.value:
            self._mark_tactical_flag("after_activation_checked", True)
            self._advance_tactical()
            return

        if wtype == TimingWindow.START_OF_COMBAT_ROUND.value:
            if self.state.tactical and self.state.tactical.combat:
                tac = self.state.tactical.model_copy(deep=True)
                assert tac.combat is not None
                tac.combat.start_of_round_checked = tac.combat.round_num
                self._emit("TACTICAL_STATE_UPDATED", None, {"tactical": tac.model_dump(mode="json")})
                self._advance_tactical()
            return

        if wtype == TimingWindow.ON_SUSTAIN_DAMAGE.value:
            self._advance_tactical()
            return

        if wtype == TimingWindow.START_OF_INVASION.value:
            self._mark_tactical_flag("start_of_invasion_checked", True)
            self._advance_tactical()
            return

        if wtype == TimingWindow.ON_COMMIT_GROUND_FORCES.value:
            self._mark_tactical_flag("parley_checked", True)
            self._advance_tactical()
            return

        if wtype == TimingWindow.WHEN_AGENDA_REVEALED.value:
            self._emit("AGENDA_STATE_UPDATED", None, {"when_revealed_checked": True})
            self._continue_agenda_after_reveal()
            return

        if wtype == TimingWindow.AFTER_AGENDA_REVEALED.value:
            self._continue_agenda_after_reveal()
            return

        if wtype == TimingWindow.AFTER_SPEAKER_VOTES.value:
            self._emit("AGENDA_STATE_UPDATED", None, {"bribery_checked": True})
            self._finalize_agenda_after_bribery()
            return

        if wtype == TimingWindow.AFTER_PLANET_CLAIMED.value:
            if self.state.tactical is not None and not self.state.reactive_stack:
                self._advance_tactical()
            elif (
                self.state.phase == Phase.AGENDA
                and self.state.current_agenda_id is None
                and not self.state.reactive_stack
            ):
                self._reveal_next_agenda()
            return

        if wtype == TimingWindow.END_OF_STRATEGY_PHASE.value:
            self._emit("QDN_CHECKED", None, {})
            self._after_strategy_card_pick_finalized()
            return

        if wtype == TimingWindow.AFTER_COMBAT_ROUND.value:
            if self.state.tactical and self.state.tactical.combat:
                tac = self.state.tactical.model_copy(deep=True)
                assert tac.combat is not None
                tac.combat.exotrireme_checked_round = tac.combat.round_num
                self._emit("TACTICAL_STATE_UPDATED", None, {"tactical": tac.model_dump(mode="json")})
                self._advance_tactical()
            return

        if wtype == TimingWindow.AFTER_SPACE_COMBAT.value:
            if self.state.tactical is not None and not self.state.reactive_stack:
                self._advance_tactical()
            return

        if wtype == TimingWindow.START_OF_FACTION_TURN.value:
            self._emit("MILITARY_SUPPORT_CHECKED", None, {})
            self._auto_advance_action_turn()
            return

        if wtype == TimingWindow.AFTER_TECH_RESEARCHED.value:
            # Prune any stacked Research Agreement windows if the holder already spent/lost the note
            ra_note = f"{FactionId.JOL_NAR.value}:{PromissoryNoteType.RESEARCH_AGREEMENT.value}"
            while (
                self.state.reactive_stack
                and self.state.reactive_stack[-1].window_type == TimingWindow.AFTER_TECH_RESEARCHED.value
                and self.state.reactive_stack[-1].queue
            ):
                next_holder = FactionId(self.state.reactive_stack[-1].queue[0]["player_id"])
                if ra_note not in self.state.players[next_holder].promissory_notes_held:
                    self._emit("REACTIVE_WINDOW_POPPED", None, {})
                else:
                    break
            if (
                self.state.phase == Phase.AGENDA
                and self.state.current_agenda_id is None
                and not self.state.reactive_stack
            ):
                self._reveal_next_agenda()
            return

    def _after_card_cancelled(self, resume_tag: str) -> None:
        if resume_tag == "component_action":
            active_f = self.state.turn_order[self.state.active_player_idx]
            self._finish_action_in_turn(active_f)
        elif resume_tag in ("shields_holding", "maneuvering_jets", "flank_speed_macro"):
            if not self.state.reactive_stack:
                self._advance_tactical()
        elif resume_tag in ("imperial_rider", "agenda_rider"):
            # A Sabotaged rider does not cost the player their vote: they stay in the vote queue.
            if not self.state.reactive_stack:
                self._continue_agenda_after_reveal()
        elif resume_tag == "public_disgrace":
            self._after_strategy_card_pick_finalized()
        elif resume_tag in (
            "flank_speed",
            "morale_boost",
            "emergency_repairs",
            "skilled_retreat",
            "direct_hit",
            "cripple_defenses",
            "disable",
            "bunker",
            "fire_team",
            "parley",
        ):
            if self.state.reactive_stack:
                return
            if resume_tag == "flank_speed":
                self._mark_tactical_flag("after_activation_checked", True)
            elif resume_tag in ("cripple_defenses", "disable", "bunker", "fire_team"):
                self._mark_tactical_flag("start_of_invasion_checked", True)
            elif resume_tag == "parley":
                self._mark_tactical_flag("parley_checked", True)
            elif resume_tag in ("morale_boost", "emergency_repairs", "skilled_retreat") and self.state.tactical and self.state.tactical.combat:
                tac = self.state.tactical.model_copy(deep=True)
                assert tac.combat is not None
                tac.combat.start_of_round_checked = tac.combat.round_num
                self._emit("TACTICAL_STATE_UPDATED", None, {"tactical": tac.model_dump(mode="json")})
            self._advance_tactical()
        elif resume_tag == "veto":
            if not self.state.reactive_stack:
                self._emit("AGENDA_STATE_UPDATED", None, {"when_revealed_checked": True})
                self._continue_agenda_after_reveal()
        elif resume_tag in ("bribery", "distinguished_councilor"):
            if not self.state.reactive_stack:
                self._emit("AGENDA_STATE_UPDATED", None, {"bribery_checked": True})
                self._finalize_agenda_after_bribery()

    def _resolve_card_effect(
        self,
        caster: FactionId,
        card_id: str,
        params: dict[str, Any],
        resume_tag: str,
        resume_payload: dict[str, Any],
    ) -> None:
        if resume_tag == "component_action":
            self._execute_component_card_body(caster, card_id, params)
            self._finish_action_in_turn(caster)
            return

        if resume_tag == "public_disgrace":
            self._emit(
                "STRATEGY_CARD_DISGRACED",
                caster,
                {
                    "faction": resume_payload["victim"],
                    "card_id": resume_payload["card_id"],
                    "trade_goods_refunded": resume_payload.get("trade_goods_gained", 0),
                },
            )
            return

        if resume_tag == "shields_holding":
            if self.state.tactical is not None and self.state.tactical.combat is not None:
                tac = self.state.tactical.model_copy(deep=True)
                cb = tac.combat
                assert cb is not None
                if caster in cb.pending_hits:
                    remaining = max(0, cb.pending_hits[caster] - 2)
                    if remaining > 0:
                        cb.pending_hits[caster] = remaining
                    else:
                        del cb.pending_hits[caster]
                    self._emit("TACTICAL_STATE_UPDATED", caster, {"tactical": tac.model_dump(mode="json")})
                if not self.state.reactive_stack:
                    self._advance_tactical()
            return

        if resume_tag == "maneuvering_jets":
            if self.state.tactical is not None and caster in self.state.tactical.space_cannon_pending:
                tac = self.state.tactical.model_copy(deep=True)
                hits_sc, nf_only_sc = tac.space_cannon_pending[caster]
                remaining = max(0, hits_sc - 1)
                tac.maneuvering_jets_used = True
                if remaining > 0:
                    tac.space_cannon_pending[caster] = (remaining, nf_only_sc)
                else:
                    del tac.space_cannon_pending[caster]
                    tac.space_cannon_shooter = None
                    tac.maneuvering_jets_used = False
                self._emit("TACTICAL_STATE_UPDATED", caster, {"tactical": tac.model_dump(mode="json")})
                if not self.state.reactive_stack:
                    self._advance_tactical()
            return

        if resume_tag == "flank_speed_macro":
            self._mark_tactical_flag("flank_speed_active", True)
            if not self.state.reactive_stack:
                self._advance_tactical()
            return

        if resume_tag == "imperial_rider":
            # The rider player cannot vote on this agenda (removed from the vote queue by the event).
            self._emit("AGENDA_RIDER_ADDED", caster, {"faction": caster.value, "outcome": resume_payload["outcome"], "forfeit_vote": True})
            if not self.state.reactive_stack:
                self._continue_agenda_after_reveal()
            return

        if resume_tag == "agenda_rider":
            payload_r: dict[str, Any] = {
                "faction": caster.value,
                "card_id": resume_payload["card_id"],
                "outcome": resume_payload["outcome"],
                "forfeit_vote": True,
            }
            if resume_payload.get("params"):
                payload_r["params"] = dict(resume_payload["params"])
            self._emit("AGENDA_RIDER_ADDED", caster, payload_r)
            if not self.state.reactive_stack:
                self._continue_agenda_after_reveal()
            return

        if resume_tag == "flank_speed":
            self._mark_tactical_flag("flank_speed_active", True)
            if not self.state.reactive_stack:
                self._mark_tactical_flag("after_activation_checked", True)
                self._advance_tactical()
            return

        if resume_tag == "morale_boost":
            self._set_combat_flag(caster, "morale_boost", True)
            if not self.state.reactive_stack:
                if self.state.tactical and self.state.tactical.combat:
                    tac = self.state.tactical.model_copy(deep=True)
                    assert tac.combat is not None
                    tac.combat.start_of_round_checked = tac.combat.round_num
                    self._emit("TACTICAL_STATE_UPDATED", None, {"tactical": tac.model_dump(mode="json")})
                self._advance_tactical()
            return

        if resume_tag == "emergency_repairs":
            sid_er = resume_payload["system_id"]
            fl_er = self.state.systems[sid_er].space_units.get(caster)
            if fl_er is not None:
                for utype, dcnt in sorted(fl_er.damaged.items(), key=lambda kv: kv[0].value):
                    if dcnt > 0:
                        self._emit(
                            "UNITS_REPAIRED",
                            caster,
                            {"faction": caster.value, "system_id": sid_er, "unit_type": utype.value, "count": dcnt},
                        )
            if not self.state.reactive_stack:
                if self.state.tactical and self.state.tactical.combat:
                    tac = self.state.tactical.model_copy(deep=True)
                    assert tac.combat is not None
                    tac.combat.start_of_round_checked = tac.combat.round_num
                    self._emit("TACTICAL_STATE_UPDATED", None, {"tactical": tac.model_dump(mode="json")})
                self._advance_tactical()
            return

        if resume_tag == "skilled_retreat":
            dest = resume_payload["retreat_to"]
            # The retreat ends the combat: any options still pending in the start-of-round window are moot.
            if self.state.reactive_stack and self.state.reactive_stack[-1].window_type == TimingWindow.START_OF_COMBAT_ROUND.value:
                self._emit("REACTIVE_WINDOW_POPPED", None, {})
            assert self.state.tactical is not None and self.state.tactical.combat is not None
            tac = self.state.tactical.model_copy(deep=True)
            cb = tac.combat
            assert cb is not None
            self._gravity_rift_exit_rolls(caster, cb.system_id)
            self._emit(
                "SHIPS_RETREATED",
                caster,
                {
                    "faction": caster.value,
                    "from_system": cb.system_id,
                    "to_system": dest,
                    "place_token": self._source_command_token(caster, dest),
                },
            )
            self._enforce_fleet_supply(dest, caster)
            self._enforce_capacity(dest, caster)
            # Card text: "the space combat ends in a draw" -- nobody wins (no win-the-combat secrets).
            self._finish_space_combat(tac, cb, None, retreated_faction=caster)
            self._advance_tactical()
            return

        if resume_tag == "direct_hit":
            target_f = FactionId(resume_payload["target_faction"])
            sid = resume_payload["system_id"]
            utype = UnitType(resume_payload["unit_type"])
            fl = self.state.systems[sid].space_units.get(target_f)
            if fl and fl.count(utype) > 0:
                dmg_rm = {utype.value: 1} if fl.damaged.get(utype, 0) > 0 else {}
                self._emit(
                    "UNITS_DESTROYED",
                    target_f,
                    {"faction": target_f.value, "system_id": sid, "units": {utype.value: 1}, "damaged_destroyed": dmg_rm},
                )
                cbt = self.state.tactical.combat if self.state.tactical else None
                if not (cbt is not None and cbt.system_id == sid):
                    # Outside combat capacity applies immediately (LRR 16.3: not during combat).
                    self._enforce_capacity(sid, target_f)
                # The destroyed ship no longer counts as having sustained damage this round (Duranium Armor).
                if cbt is not None and cbt.system_id == sid and utype in cbt.sustained_this_round.get(target_f, []):
                    tac_dh = self.state.tactical.model_copy(deep=True)  # type: ignore[union-attr]
                    assert tac_dh.combat is not None
                    tac_dh.combat.sustained_this_round[target_f].remove(utype)
                    self._emit("TACTICAL_STATE_UPDATED", None, {"tactical": tac_dh.model_dump(mode="json")})
            if not self.state.reactive_stack:
                self._advance_tactical()
            return

        if resume_tag == "cripple_defenses":
            sid = resume_payload["system_id"]
            pid = resume_payload["planet_id"]
            planet = self.state.systems[sid].get_planet(pid)
            if planet and planet.owner is not None and planet.unit_count(UnitType.PDS) > 0:
                self._emit(
                    "UNITS_DESTROYED",
                    planet.owner,
                    {
                        "faction": planet.owner.value,
                        "system_id": sid,
                        "planet_id": pid,
                        "units": {UnitType.PDS.value: planet.unit_count(UnitType.PDS)},
                    },
                )
            if not self.state.reactive_stack:
                self._mark_tactical_flag("start_of_invasion_checked", True)
                self._advance_tactical()
            return

        if resume_tag == "disable":
            self._mark_tactical_flag("pds_disabled", True)
            if not self.state.reactive_stack:
                self._mark_tactical_flag("start_of_invasion_checked", True)
                self._advance_tactical()
            return

        if resume_tag == "bunker":
            if self.state.tactical is not None:
                tac = self.state.tactical.model_copy(deep=True)
                if caster not in tac.bunker_factions:
                    tac.bunker_factions.append(caster)
                if not self.state.reactive_stack:
                    tac.start_of_invasion_checked = True
                self._emit("TACTICAL_STATE_UPDATED", caster, {"tactical": tac.model_dump(mode="json")})
            if not self.state.reactive_stack:
                self._advance_tactical()
            return

        if resume_tag == "fire_team":
            if self.state.tactical is not None:
                tac = self.state.tactical.model_copy(deep=True)
                if caster not in tac.fire_team_factions:
                    tac.fire_team_factions.append(caster)
                if not self.state.reactive_stack:
                    tac.start_of_invasion_checked = True
                self._emit("TACTICAL_STATE_UPDATED", caster, {"tactical": tac.model_dump(mode="json")})
            if not self.state.reactive_stack:
                self._advance_tactical()
            return

        if resume_tag == "parley":
            pid = resume_payload["planet_id"]
            self._emit("PARLEY_TRIGGERED", caster, {"faction": caster.value, "planet_id": pid})
            if self.state.tactical is not None:
                tac = self.state.tactical.model_copy(deep=True)
                if pid not in tac.parleyed_planets:
                    tac.parleyed_planets.append(pid)
                if not self.state.reactive_stack:
                    tac.parley_checked = True
                self._emit("TACTICAL_STATE_UPDATED", caster, {"tactical": tac.model_dump(mode="json")})
            if not self.state.reactive_stack:
                self._advance_tactical()
            return

        if resume_tag == "veto":
            self._emit("VETO_TRIGGERED", caster, {"faction": caster.value, "agenda_id": resume_payload["agenda_id"]})
            # Clear any remaining when_agenda_revealed window before replacing agenda
            if self.state.reactive_stack and self.state.reactive_stack[-1].window_type == TimingWindow.WHEN_AGENDA_REVEALED.value:
                self._emit("REACTIVE_WINDOW_POPPED", None, {})
            self._discard_and_replace_agenda()
            return

        if resume_tag == "bribery":
            self._emit(
                "AGENDA_BRIBERY_ADDED",
                caster,
                {
                    "faction": caster.value,
                    "trade_goods": resume_payload["trade_goods"],
                    "outcome": resume_payload["outcome"],
                },
            )
            if not self.state.reactive_stack:
                self._emit("AGENDA_STATE_UPDATED", None, {"bribery_checked": True})
                self._finalize_agenda_after_bribery()
            return

        if resume_tag == "distinguished_councilor":
            self._emit(
                "AGENDA_EXTRA_VOTES_ADDED",
                caster,
                {
                    "faction": caster.value,
                    "votes": int(resume_payload.get("votes", 5)),
                    "outcome": resume_payload["outcome"],
                    "source": "distinguished_councilor",
                },
            )
            if not self.state.reactive_stack:
                self._emit("AGENDA_STATE_UPDATED", None, {"bribery_checked": True})
                self._finalize_agenda_after_bribery()
            return

    def _mark_tactical_flag(self, attr: str, value: Any) -> None:
        if self.state.tactical is None:
            return
        tac = self.state.tactical.model_copy(deep=True)
        setattr(tac, attr, value)
        self._emit("TACTICAL_STATE_UPDATED", None, {"tactical": tac.model_dump(mode="json")})

    def _cancel_tactical_movement(self) -> None:
        if self.state.tactical is None:
            return
        tac = self.state.tactical.model_copy(deep=True)
        tac.movement_cancelled = True
        tac.after_activation_checked = True
        tac.planned_moves = []
        tac.awaiting_move = False
        # SPEC §3.4: Ceasefire / Minister of Peace only prevent moving units INTO the system; the rest of the
        # tactical action (space cannon, combat with units already there, invasion, production) still happens.
        tac.stage = "space_cannon_offense"
        self._emit("TACTICAL_STATE_UPDATED", None, {"tactical": tac.model_dump(mode="json")})
        self._advance_tactical()

    def _set_combat_flag(self, faction: FactionId, suffix: str, value: bool | int) -> None:
        if self.state.tactical is None or self.state.tactical.combat is None:
            return
        tac = self.state.tactical.model_copy(deep=True)
        cb = tac.combat
        assert cb is not None
        prefix = "attacker_" if faction == cb.attacker else "defender_"
        setattr(cb, prefix + suffix, value)
        self._emit("TACTICAL_STATE_UPDATED", faction, {"tactical": tac.model_dump(mode="json")})

    # ------------------------------------------------------------------
    # Strategy Phase
    # ------------------------------------------------------------------

    def _handle_select_strategy_card(
        self, player_id: FactionId, action: SelectStrategyCardAction
    ) -> StepResult:
        taken = {c for pl in self.state.players.values() for c in pl.strategy_cards}
        disgraced = self.state.strategy_disgraced_card.get(player_id)
        if action.card_id == disgraced:
            return self._fail(
                "CARD_DISGRACED",
                f"Public Disgrace prevents you from choosing '{action.card_id.value}' right now.",
            )
        if action.card_id in taken:
            avail = [c.value for c in StrategyCardId if c not in taken and c != disgraced]
            return self._fail(
                "CARD_ALREADY_TAKEN",
                f"Strategy card '{action.card_id.value}' was already selected.",
                hint=f"Available: {avail}",
            )

        tg = self.state.strategy_card_trade_goods.get(action.card_id, 0)
        self._emit(
            "STRATEGY_CARD_PICKED",
            player_id,
            {"faction": player_id.value, "card_id": action.card_id.value, "trade_goods_gained": tg},
        )

        # Open ON_STRATEGY_CARD_PICKED (Public Disgrace) window only if another player holds it and >=1 other card remains
        rem_avail = [c for c in StrategyCardId if c not in (taken | {action.card_id})]
        if rem_avail:
            order = self._clockwise_from(self._factions_by_seat(), player_id)[1:]
            cands = [
                {"player_id": f.value, "options": ["public_disgrace"]}
                for f in order
                if "public_disgrace" in self.state.players[f].action_cards
            ]
            if cands:
                self._push_reactive_window(
                    TimingWindow.ON_STRATEGY_CARD_PICKED.value,
                    cands,
                    {"victim": player_id.value, "card_id": action.card_id.value, "trade_goods_gained": tg},
                )
                return self._ok()

        self._after_strategy_card_pick_finalized()
        return self._ok()

    def _after_strategy_card_pick_finalized(self) -> None:
        if not self.state.strategy_pick_queue:
            if not self.state.qdn_checked and FactionId.HACAN in self.state.players:
                hacan = self.state.players[FactionId.HACAN]
                if (
                    "quantum_datahub_node" in hacan.technologies
                    and hacan.strategy_tokens >= 1
                    and hacan.trade_goods >= 3
                ):
                    self._push_reactive_window(
                        TimingWindow.END_OF_STRATEGY_PHASE.value,
                        [{"player_id": FactionId.HACAN.value, "options": ["quantum_datahub_node"]}],
                        {
                            "hacan_cards": [c.value for c in hacan.strategy_cards],
                            "other_cards": {
                                f.value: [c.value for c in pl.strategy_cards]
                                for f, pl in self.state.players.items()
                                if f != FactionId.HACAN
                            },
                        },
                    )
                    return

            all_taken = {c for pl in self.state.players.values() for c in pl.strategy_cards}
            unpicked = [c.value for c in StrategyCardId if c not in all_taken]
            if unpicked:
                self._emit("STRATEGY_CARD_TRADE_GOODS_ADDED", None, {"card_ids": unpicked})

            turn_order = sorted(
                self.state.players.keys(),
                key=lambda f: (self.state.players[f].lowest_initiative(), self.state.players[f].seat),
            )
            self._emit(
                "PHASE_CHANGED",
                None,
                {
                    "phase": Phase.ACTION.value,
                    "turn_order": [f.value for f in turn_order],
                    "active_player_idx": 0,
                    "reset_passed": True,
                },
            )
            self._auto_advance_action_turn()
            if self.state.phase == Phase.ACTION and self.state.round >= 2:
                hacan_in_game = FactionId.HACAN in self.state.players
                diplo_order = [
                    f for f in turn_order if hacan_in_game or f == FactionId.HACAN or bool(get_neighbors(self.state, f))
                ]
                if diplo_order:
                    self._open_negotiation_window("round_diplomacy", diplo_order)

    # ------------------------------------------------------------------
    # Action Phase: Pass & Turn Advancement
    # ------------------------------------------------------------------

    def _handle_pass_turn(self, player_id: FactionId) -> StepResult:
        pl = self.state.players[player_id]
        if pl.actions_taken_this_turn >= 1:
            # Fleet Logistics: player already took 1 action this turn; PassTurnAction ends their turn without passing the round.
            self._advance_to_next_action_player()
            return self._ok()
        if pl.has_unexhausted_strategy_card():
            return self._fail(
                "MUST_USE_STRATEGY_CARD_BEFORE_PASS",
                "You must play all of your strategy cards before passing.",
            )
        self._emit("PLAYER_PASSED", player_id, {"faction": player_id.value, "auto": False})
        self._advance_to_next_action_player()
        return self._ok()

    def _finish_action_in_turn(self, faction: FactionId) -> None:
        """Finish 1 action during `faction`'s turn; with Fleet Logistics, allow an optional 2nd action."""
        if self._check_victory():
            return
        pl = self.state.players[faction]
        if (
            self.state.phase == Phase.ACTION
            and "fleet_logistics" in pl.technologies
            and pl.actions_taken_this_turn == 0
            and not pl.passed
            and self.state.turn_order
            and self.state.turn_order[self.state.active_player_idx] == faction
        ):
            has_unact = any(faction not in s.command_tokens for s in self.state.systems.values())
            can_second = (
                pl.has_unexhausted_strategy_card()
                or (pl.tactic_tokens > 0 and has_unact)
                or self._has_playable_component_action(faction, actions_taken_override=1)
            )
            if can_second:
                self._emit("ACTION_COUNT_UPDATED", faction, {"faction": faction.value, "actions_taken": 1})
                return
        self._advance_to_next_action_player()

    def _advance_to_next_action_player(self) -> None:
        if self._check_victory():
            return
        st = self.state
        n = len(st.turn_order)
        for offset in range(1, n + 1):
            idx = (st.active_player_idx + offset) % n
            if not st.players[st.turn_order[idx]].passed:
                self._emit("TURN_ADVANCED", None, {"active_player_idx": idx})
                self._auto_advance_action_turn()
                return
        self._enter_status_phase()

    def _auto_advance_action_turn(self) -> None:
        while self.state.phase == Phase.ACTION:
            st = self.state
            if all(pl.passed for pl in st.players.values()):
                self._enter_status_phase()
                return
            pid = st.turn_order[st.active_player_idx]
            pl = st.players[pid]
            if pl.passed:
                self._advance_to_next_action_player()
                return
            self._resolve_start_of_turn_effects(pid)
            # Sol Military Support promissory note: start of Sol's turn
            if pid == FactionId.SOL and not st.turn_start_checked and pl.actions_taken_this_turn == 0:
                ms_note = f"{FactionId.SOL.value}:{PromissoryNoteType.MILITARY_SUPPORT.value}"
                ms_holder = next(
                    (
                        f
                        for f in self._clockwise_from(self._factions_by_seat(), pid)[1:]
                        if ms_note in st.players[f].promissory_notes_held and controlled_planets(st, f)
                    ),
                    None,
                )
                if ms_holder is not None:
                    self._push_reactive_window(
                        TimingWindow.START_OF_FACTION_TURN.value,
                        [{"player_id": ms_holder.value, "options": ["military_support"]}],
                        {"active_player": pid.value},
                    )
                    return
            has_component = self._has_playable_component_action(pid)
            has_unactivated_sys = any(pid not in s.command_tokens for s in st.systems.values())
            can_tactical = pl.tactic_tokens > 0 and has_unactivated_sys
            if not pl.has_unexhausted_strategy_card() and not can_tactical and not has_component:
                self._emit("PLAYER_PASSED", pid, {"faction": pid.value, "auto": True})
                n = len(st.turn_order)
                nxt_idx = None
                for offset in range(1, n + 1):
                    idx = (st.active_player_idx + offset) % n
                    if not st.players[st.turn_order[idx]].passed:
                        nxt_idx = idx
                        break
                if nxt_idx is None:
                    self._enter_status_phase()
                    return
                self._emit("TURN_ADVANCED", None, {"active_player_idx": nxt_idx})
            else:
                return

    def _resolve_start_of_turn_effects(self, faction: FactionId) -> None:
        """Apply automatic start-of-turn effects (e.g. Infantry II / Spec Ops II home respawn)."""
        pl = self.state.players[faction]
        if pl.respawning_infantry > 0:
            home_sys = self.state.systems[FACTIONS[faction].home_system_id]
            controlled_home = sorted(
                (p for p in home_sys.planets if p.owner == faction),
                key=lambda p: (-p.resources, p.planet_id),
            )
            self._emit(
                "INFANTRY_RESPAWNED",
                faction,
                {
                    "faction": faction.value,
                    "planet_id": controlled_home[0].planet_id if controlled_home else None,
                    "count": pl.respawning_infantry,
                },
            )

    def _maybe_roll_infantry_respawn(self, faction: FactionId, count: int) -> None:
        """Roll Infantry II (6+) / Spec Ops II (5+) respawn dice for destroyed infantry."""
        if count <= 0:
            return
        techs = set(self.state.players[faction].technologies)
        if "spec_ops_ii" in techs:
            target = 5
        elif "infantry_ii" in techs:
            target = 6
        else:
            return
        rolls: list[dict[str, Any]] = []
        successes = 0
        for _ in range(count):
            r = self._rng.randint(1, 10)
            ok = r >= target
            if ok:
                successes += 1
            rolls.append({"roll": r, "target": target, "success": ok})
        self._emit(
            "INFANTRY_RESPAWN_ROLLED",
            faction,
            {
                "faction": faction.value,
                "target": target,
                "rolls": rolls,
                "successes": successes,
            },
        )

    def _has_playable_component_action(self, faction: FactionId, actions_taken_override: int | None = None) -> bool:
        pl = self.state.players[faction]
        actions_taken = pl.actions_taken_this_turn if actions_taken_override is None else actions_taken_override
        if faction == FactionId.SOL and pl.strategy_tokens >= 1 and controlled_planets(self.state, faction):
            return True
        if faction == FactionId.MUAAT and pl.strategy_tokens >= 1:
            if any(
                (fl := s.space_units.get(faction)) is not None and fl.count(UnitType.WAR_SUN) > 0
                for s in self.state.systems.values()
            ):
                return True
            cruiser_limit = get_unit_spec(UnitType.CRUISER, faction, set(pl.technologies), ruleset=self.state.ruleset).plastic_limit or 8
            if any(
                (fl := s.space_units.get(faction)) is not None and fl.count(UnitType.FLAGSHIP) > 0
                for s in self.state.systems.values()
            ) and count_player_plastic(self.state, faction, UnitType.CRUISER) < cruiser_limit:
                return True
        if "x89_bacterial_weapon" in pl.technologies and "x89_bacterial_weapon" not in pl.exhausted_technologies:
            if self._x89_candidates(faction):
                return True
        if (
            "transit_diodes" in pl.technologies
            and "transit_diodes" not in pl.exhausted_technologies
            and actions_taken == 0
            and len(controlled_planets(self.state, faction)) >= 2
            and any(p.unit_count(UnitType.INFANTRY) > 0 for p in controlled_planets(self.state, faction))
        ):
            return True
        if (
            "production_biomes" in pl.technologies
            and "production_biomes" not in pl.exhausted_technologies
            and pl.strategy_tokens >= 1
        ):
            return True
        if (
            "lazax_gate_folding" in pl.technologies
            and "lazax_gate_folding" not in pl.exhausted_technologies
            and any(p.owner == faction for p in self.state.systems["18_mecatol"].planets)
        ):
            return True
        if (
            faction != FactionId.HACAN
            and f"{FactionId.HACAN.value}:{PromissoryNoteType.TRADE_CONVOYS.value}" in pl.promissory_notes_held
        ):
            return True
        if (
            faction != FactionId.MENTAK
            and f"{FactionId.MENTAK.value}:{PromissoryNoteType.PROMISE_OF_PROTECTION.value}" in pl.promissory_notes_held
        ):
            return True
        if (
            faction != FactionId.MUAAT
            and FactionId.MUAAT in self.state.players
            and f"{FactionId.MUAAT.value}:{PromissoryNoteType.FIRES_OF_THE_GASHLAI.value}" in pl.promissory_notes_held
            and self.state.players[FactionId.MUAAT].fleet_tokens >= 1
            and "war_sun" not in pl.technologies
        ):
            return True
        for cid in pl.action_cards:
            cdef = ACTION_CARDS.get(cid)
            if cdef is None or cdef.timing != TimingWindow.COMPONENT_ACTION:
                continue
            if cid == "unexpected_action" and any(faction in s.command_tokens for s in self.state.systems.values()):
                return True
            if cid == "mining_initiative" and controlled_planets(self.state, faction):
                return True
            if cid == "focused_research" and pl.trade_goods >= 4 and self._eligible_techs(faction):
                return True
            if cid == "rise_of_a_messiah" and controlled_planets(self.state, faction):
                return True
            if cid == "uprising":
                if any(
                    s.kind != "home" and any(p.owner not in (None, faction) and not p.exhausted for p in s.planets)
                    for s in self.state.systems.values()
                ):
                    return True
            if cid == "signal_jamming":
                if any(s.kind != "home" for s in self.state.systems.values()):
                    return True
        return False

    # ------------------------------------------------------------------
    # Action Phase: Atomic Tactical Action (Variant B) + Macro Shortcut
    # ------------------------------------------------------------------

    def _fleet_supply_limit(self, faction: FactionId) -> int:
        pl = self.state.players[faction]
        return pl.fleet_tokens + (2 if faction == FactionId.BARONY else 0)

    def _check_support_for_the_throne_revocation(self, active: FactionId, target_system: str) -> None:
        pl = self.state.players[active]
        sys = self.state.systems[target_system]
        for issuer in list(pl.support_from):
            has_issuer_units = sys.has_ships(issuer) or any(
                p.owner == issuer and any(c > 0 for c in p.units.values()) for p in sys.planets
            )
            if has_issuer_units:
                note = f"{issuer.value}:{PromissoryNoteType.SUPPORT_FOR_THE_THRONE.value}"
                self._emit(
                    "PROMISSORY_NOTE_RETURNED",
                    active,
                    {"note": note, "holder": active.value, "issuer": issuer.value, "revoke_support": True},
                )
        # Return face-up play area faction promissory notes (Trade Convoys, Promise of Protection) if activating issuer's units
        for note in list(pl.play_area_promissory_notes):
            issuer_str, _ntype = note.split(":", 1)
            issuer = FactionId(issuer_str)
            has_issuer_units = sys.has_ships(issuer) or any(
                p.owner == issuer and any(c > 0 for c in p.units.values()) for p in sys.planets
            )
            if has_issuer_units:
                self._emit(
                    "PROMISSORY_NOTE_RETURNED",
                    active,
                    {"note": note, "holder": active.value, "issuer": issuer.value, "from_play_area": True},
                )
        # Jol-Nar E-Res Siphons: after another player activates a system containing Jol-Nar ships, gain 4 TG.
        for other_f, other_pl in self.state.players.items():
            if other_f != active and "e_res_siphons" in other_pl.technologies and sys.has_ships(other_f):
                self._emit(
                    "TRADE_GOODS_CHANGED",
                    other_f,
                    {"faction": other_f.value, "delta": 4, "reason": "e_res_siphons"},
                )

    def _handle_activate_system(self, player_id: FactionId, action: ActivateSystemAction) -> StepResult:
        st = self.state
        pl = st.players[player_id]
        if pl.tactic_tokens < 1:
            unex = [c.value for c in pl.strategy_cards if c not in pl.exhausted_strategy_cards]
            hint = (
                f"You have 0 tactic tokens; unexhausted strategy cards: {unex}."
                if unex
                else "You have 0 tactic tokens and all strategy cards exhausted; call play_component or pass_turn."
            )
            return self._fail("INSUFFICIENT_TOKENS", "No tactic tokens available to activate a system.", hint=hint)
        if action.target_system not in st.systems:
            act_ids = [s["system_id"] for s in compute_activatable_systems(st, player_id)]
            short_act = str(act_ids[:12]) + (f" (+{len(act_ids) - 12} more)" if len(act_ids) > 12 else "")
            return self._fail(
                "INVALID_SYSTEM",
                f"Unknown system '{action.target_system}'.",
                hint=f"Use a system_id (not a planet_id). Activatable: {short_act}",
            )
        target_sys = st.systems[action.target_system]
        if player_id in target_sys.command_tokens:
            act_ids = [s["system_id"] for s in compute_activatable_systems(st, player_id)]
            short_act = str(act_ids[:12]) + (f" (+{len(act_ids) - 12} more)" if len(act_ids) > 12 else "")
            hint = (
                f"Activatable systems without your token: {short_act}"
                if act_ids
                else "No other activatable systems; call play_strategy_card, play_component, or pass_turn."
            )
            return self._fail(
                "SYSTEM_ALREADY_ACTIVATED",
                f"You already have a command token in system '{action.target_system}'.",
                hint=hint,
            )

        self._emit(
            "SYSTEM_ACTIVATED",
            player_id,
            {"faction": player_id.value, "system_id": action.target_system, "spend_tactic_token": True},
        )
        self._check_support_for_the_throne_revocation(player_id, action.target_system)

        tac = TacticalContext(
            active_player=player_id,
            target_system=action.target_system,
            stage="after_activation",
            atomic_mode=True,
        )
        self._emit("TACTICAL_STATE_UPDATED", player_id, {"tactical": tac.model_dump(mode="json")})
        self._advance_tactical()
        return self._ok()

    def _validate_moves(
        self,
        player_id: FactionId,
        target_system: str,
        moves: list[UnitMove],
        flank_speed_active: bool,
    ) -> tuple[bool, ValidationErrorDetail | None, list[dict[str, Any]], list[tuple[UnitType, int, int]], int]:
        st = self.state
        pl = st.players[player_id]
        techs = set(pl.technologies)
        target_sys = st.systems[target_system]

        move_bonus_all = 1 if flank_speed_active else 0
        gravity_drive_available = "gravity_drive" in techs
        gravity_drive_used = False

        arriving_non_fighters = 0
        arriving_fighters = 0
        arriving_infantry = 0
        arriving_cap = 0
        has_fighter_ii = "fighter_ii" in techs
        rift_checks: list[tuple[UnitType, int, int]] = []  # (ship type, rifts crossed, move-group index)
        used_from_space: dict[tuple[str, UnitType], int] = {}
        used_from_planet: dict[str, int] = {}
        serialized_moves: list[dict[str, Any]] = []

        for mv in moves:
            if mv.from_system not in st.systems:
                reach_sids = [
                    s["from_system"]
                    for s in compute_reachable_sources(st, player_id, target_system, flank_speed=flank_speed_active)[
                        "reachable_sources"
                    ]
                ]
                return False, ValidationErrorDetail(
                    error="INVALID_SYSTEM",
                    detail=f"Unknown origin system '{mv.from_system}'.",
                    hint=f"Reachable source system_ids: {reach_sids}",
                ), [], [], 0
            if mv.from_system == target_system:
                return False, ValidationErrorDetail(error="INVALID_MOVEMENT_PATH", detail="Cannot move ships from target_system to itself."), [], [], 0
            src_sys = st.systems[mv.from_system]
            if player_id in src_sys.command_tokens:
                return False, ValidationErrorDetail(error="SYSTEM_LOCKED", detail=f"Cannot move ships out of '{mv.from_system}' because your command token is there."), [], [], 0
            src_fleet = src_sys.space_units.get(player_id)

            mv_cap = 0
            mv_carried = 0
            for utype, cnt in mv.units.items():
                if cnt <= 0:
                    continue
                if utype not in SHIP_TYPES and utype != UnitType.INFANTRY:
                    return False, ValidationErrorDetail(error="INVALID_UNIT", detail=f"Unit '{utype.value}' cannot move."), [], [], 0
                avail = src_fleet.count(utype) if src_fleet else 0
                already = used_from_space.get((mv.from_system, utype), 0)
                if already + cnt > avail:
                    if utype == UnitType.INFANTRY:
                        pickable = {
                            p.planet_id: p.unit_count(UnitType.INFANTRY)
                            for p in src_sys.planets
                            if p.owner == player_id and p.unit_count(UnitType.INFANTRY) > 0
                        }
                        inf_hint = (
                            f"`units.infantry` is only for infantry already in space ({avail - already} here); "
                            f"put planetary infantry in `pickup_infantry` instead (available: {pickable})."
                            if pickable
                            else f"`units.infantry` is only for infantry already in space ({avail - already} here); omit `infantry` from `units`."
                        )
                        return False, ValidationErrorDetail(
                            error="INSUFFICIENT_UNITS",
                            detail=f"Only {avail - already} {utype.value}(s) available in '{mv.from_system}'.",
                            hint=inf_hint,
                        ), [], [], 0
                    space_avail = {u.value: c for u, c in src_fleet.units.items() if c > 0} if src_fleet else {}
                    return False, ValidationErrorDetail(
                        error="INSUFFICIENT_UNITS",
                        detail=f"Only {avail - already} {utype.value}(s) available in '{mv.from_system}'.",
                        hint=f"Available in '{mv.from_system}' space: {space_avail}",
                    ), [], [], 0
                used_from_space[(mv.from_system, utype)] = already + cnt

                spec = get_unit_spec(utype, player_id, techs, ruleset=st.ruleset)
                if utype in NON_FIGHTER_SHIPS:
                    base_move = spec.move + move_bonus_all
                    reachable, rifts = can_ship_reach(st, player_id, mv.from_system, target_system, spec.move, bonus=move_bonus_all)
                    if not reachable and gravity_drive_available and not gravity_drive_used and cnt == 1:
                        reachable, rifts = can_ship_reach(st, player_id, mv.from_system, target_system, spec.move, bonus=move_bonus_all + 1)
                        if reachable:
                            gravity_drive_used = True
                    elif not reachable and gravity_drive_available and not gravity_drive_used and cnt > 1:
                        return False, ValidationErrorDetail(
                            error="INVALID_MOVEMENT_PATH",
                            detail=f"{cnt}x {utype.value} cannot reach '{target_system}' from '{mv.from_system}' (Gravity Drive only boosts 1 ship).",
                        ), [], [], 0
                    if not reachable:
                        return False, ValidationErrorDetail(
                            error="INVALID_MOVEMENT_PATH",
                            detail=f"{utype.value} (move {base_move}) cannot reach '{target_system}' from '{mv.from_system}'.",
                        ), [], [], 0
                    arriving_non_fighters += cnt
                    mv_cap += spec.capacity * cnt
                    arriving_cap += spec.capacity * cnt
                    if rifts > 0:
                        for _ in range(cnt):
                            rift_checks.append((utype, rifts, len(serialized_moves)))
                elif utype == UnitType.FIGHTER:
                    arriving_fighters += cnt
                    if has_fighter_ii:
                        reachable_f, rifts_f = can_ship_reach(
                            st, player_id, mv.from_system, target_system, spec.move, bonus=move_bonus_all
                        )
                        if not reachable_f and "gravity_drive" in techs and not gravity_drive_used:
                            reachable_gd, rifts_gd = can_ship_reach(
                                st, player_id, mv.from_system, target_system, spec.move, bonus=move_bonus_all + 1
                            )
                            if reachable_gd:
                                gravity_drive_used = True
                                # Gravity Drive applies to 1 fighter; any remaining fighters must be carried
                                if rifts_gd > 0:
                                    rift_checks.append((utype, rifts_gd, len(serialized_moves)))
                                if cnt > 1:
                                    mv_carried += cnt - 1
                            else:
                                mv_carried += cnt
                        elif not reachable_f:
                            mv_carried += cnt
                        elif rifts_f > 0:
                            for _ in range(cnt):
                                rift_checks.append((utype, rifts_f, len(serialized_moves)))
                    else:
                        mv_carried += cnt
                elif utype == UnitType.INFANTRY:
                    mv_carried += cnt
                    arriving_infantry += cnt

            for pid, inf_cnt in mv.pickup_infantry.items():
                if inf_cnt <= 0:
                    continue
                planet = src_sys.get_planet(pid)
                if planet is None or planet.owner != player_id:
                    own_pids = [p.planet_id for p in src_sys.planets if p.owner == player_id]
                    return False, ValidationErrorDetail(
                        error="INVALID_PLANET",
                        detail=f"Cannot pick up infantry from '{pid}' in '{mv.from_system}'.",
                        hint=f"Your planets in '{mv.from_system}': {own_pids}",
                    ), [], [], 0
                avail_inf = planet.unit_count(UnitType.INFANTRY) - used_from_planet.get(pid, 0)
                if inf_cnt > avail_inf:
                    return False, ValidationErrorDetail(error="INSUFFICIENT_UNITS", detail=f"Only {avail_inf} infantry on '{pid}'."), [], [], 0
                used_from_planet[pid] = used_from_planet.get(pid, 0) + inf_cnt
                mv_carried += inf_cnt
                arriving_infantry += inf_cnt

            if mv_carried > mv_cap:
                return False, ValidationErrorDetail(
                    error="INSUFFICIENT_CAPACITY",
                    detail=f"Ships moving from '{mv.from_system}' have capacity {mv_cap}, tried to carry {mv_carried} units.",
                ), [], [], 0

            mv_units = {u.value: c for u, c in mv.units.items() if c > 0}
            mv_pickup = {pid: c for pid, c in mv.pickup_infantry.items() if c > 0}
            if not mv_units and not mv_pickup:
                return False, ValidationErrorDetail(
                    error="EMPTY_MOVE",
                    detail=f"Move from '{mv.from_system}' specifies 0 units.",
                    hint="Omit empty moves or pass moves=[] to skip movement.",
                ), [], [], 0
            serialized_moves.append(
                {
                    "from_system": mv.from_system,
                    "units": mv_units,
                    "pickup_infantry": mv_pickup,
                }
            )

        existing_fleet = target_sys.space_units.get(player_id)
        existing_nf = existing_fleet.total_non_fighter_ships() if existing_fleet else 0
        fleet_limit = self._fleet_supply_limit(player_id)
        if has_fighter_ii and (arriving_non_fighters > 0 or arriving_fighters > 0):
            ex_cap = sum(
                get_unit_spec(u, player_id, techs, ruleset=st.ruleset).capacity * c
                for u, c in (existing_fleet.units.items() if existing_fleet else ())
                if u in SHIP_TYPES and c > 0
            )
            dock_sup = sum(3 for p in target_sys.planets if p.owner == player_id and p.unit_count(UnitType.SPACE_DOCK) > 0)
            tot_inf = (existing_fleet.count(UnitType.INFANTRY) if existing_fleet else 0) + arriving_infantry
            tot_f = (existing_fleet.count(UnitType.FIGHTER) if existing_fleet else 0) + arriving_fighters
            tot_cap = ex_cap + arriving_cap
            cap_left_for_f = max(0, tot_cap - tot_inf)
            excess_f = max(0, tot_f - dock_sup - cap_left_for_f)
            if existing_nf + arriving_non_fighters + excess_f > fleet_limit:
                return False, ValidationErrorDetail(
                    error="EXCEEDS_FLEET_SUPPLY",
                    detail=(
                        f"Target system would have {existing_nf + arriving_non_fighters} non-fighter ships "
                        f"+ {excess_f} unsupported Fighter II(s) (limit {fleet_limit})."
                    ),
                ), [], [], 0
        elif arriving_non_fighters > 0 and existing_nf + arriving_non_fighters > fleet_limit:
            return False, ValidationErrorDetail(
                error="EXCEEDS_FLEET_SUPPLY",
                detail=f"Target system would have {existing_nf + arriving_non_fighters} non-fighter ships (limit {fleet_limit}).",
            ), [], [], 0

        return True, None, serialized_moves, rift_checks, arriving_infantry

    def _execute_serialized_moves(
        self,
        player_id: FactionId,
        target_system: str,
        serialized_moves: list[dict[str, Any]],
        rift_checks: list[tuple[UnitType, int, int]],
    ) -> None:
        if not serialized_moves:
            return
        rift_losses_payload: list[dict[str, Any]] = []
        lost_by_group: dict[int, list[UnitType]] = {}
        for utype, rifts, group in rift_checks:
            for _ in range(rifts):
                roll = self._rng.randint(1, 10)
                if roll <= 3:
                    rift_losses_payload.append({"unit_type": utype.value, "count": 1, "roll": roll})
                    lost_by_group.setdefault(group, []).append(utype)
                    break
        # LRR 41.2 / 95.1: transported units do not roll, but are removed with the ship carrying them. Per move
        # group, cargo that no longer fits in the group's surviving ships is lost (fighters first, then infantry).
        techs = set(self.state.players[player_id].technologies)
        for group in sorted(lost_by_group):
            mv = serialized_moves[group]
            units = {UnitType(u): c for u, c in mv["units"].items()}
            cap_total = sum(get_unit_spec(u, player_id, techs, ruleset=self.state.ruleset).capacity * c for u, c in units.items() if u in NON_FIGHTER_SHIPS)
            cap_lost = sum(get_unit_spec(u, player_id, techs, ruleset=self.state.ruleset).capacity for u in lost_by_group[group])
            fighters = units.get(UnitType.FIGHTER, 0)
            if "fighter_ii" in techs:
                # Fighter II ships that rolled for Gravity Rift move independently and are not transported cargo
                fighters = 0
            infantry = units.get(UnitType.INFANTRY, 0) + sum(mv.get("pickup_infantry", {}).values())
            excess = fighters + infantry - (cap_total - cap_lost)
            for cargo_type, cargo_cnt in ((UnitType.FIGHTER, fighters), (UnitType.INFANTRY, infantry)):
                rm = min(max(excess, 0), cargo_cnt)
                if rm > 0:
                    rift_losses_payload.append({"unit_type": cargo_type.value, "count": rm, "transported": True})
                    excess -= rm
        self._emit(
            "SHIPS_MOVED",
            player_id,
            {
                "faction": player_id.value,
                "to_system": target_system,
                "moves": serialized_moves,
                "rift_losses": rift_losses_payload,
            },
        )
        departed_systems = sorted({m["from_system"] for m in serialized_moves if m.get("from_system") != target_system})
        for from_sid in departed_systems:
            self._enforce_capacity(from_sid, player_id)
        self._enforce_capacity(target_system, player_id)

    def _handle_move_ships(self, player_id: FactionId, action: MoveShipsAction) -> StepResult:
        tac = self.state.tactical
        assert tac is not None and tac.awaiting_move
        ok, err, ser_moves, rift_checks, _ = self._validate_moves(
            player_id, tac.target_system, action.moves, tac.flank_speed_active
        )
        if not ok:
            assert err is not None
            return self._fail(err.error, err.detail, err.hint)

        self._execute_serialized_moves(player_id, tac.target_system, ser_moves, rift_checks)
        tac_copy = tac.model_copy(deep=True)
        tac_copy.awaiting_move = False
        tac_copy.stage = "space_cannon_offense"
        self._emit("TACTICAL_STATE_UPDATED", player_id, {"tactical": tac_copy.model_dump(mode="json")})
        self._advance_tactical()
        return self._ok()

    def _handle_tactical_action(self, player_id: FactionId, action: TacticalAction) -> StepResult:
        """Backward-compatible macro-shortcut: validates upfront, activates, and enters the exact same FSM."""
        st = self.state
        pl = st.players[player_id]

        if pl.tactic_tokens < 1:
            unex = [c.value for c in pl.strategy_cards if c not in pl.exhausted_strategy_cards]
            hint = (
                f"You have 0 tactic tokens; unexhausted strategy cards: {unex}."
                if unex
                else "You have 0 tactic tokens and all strategy cards exhausted; call play_component or pass_turn."
            )
            return self._fail("INSUFFICIENT_TOKENS", "No tactic tokens available to activate a system.", hint=hint)
        if action.target_system not in st.systems:
            act_ids = [s["system_id"] for s in compute_activatable_systems(st, player_id)]
            short_act = str(act_ids[:12]) + (f" (+{len(act_ids) - 12} more)" if len(act_ids) > 12 else "")
            return self._fail(
                "INVALID_SYSTEM",
                f"Unknown system '{action.target_system}'.",
                hint=f"Use a system_id (not a planet_id). Activatable: {short_act}",
            )
        target_sys = st.systems[action.target_system]
        if player_id in target_sys.command_tokens:
            act_ids = [s["system_id"] for s in compute_activatable_systems(st, player_id)]
            short_act = str(act_ids[:12]) + (f" (+{len(act_ids) - 12} more)" if len(act_ids) > 12 else "")
            hint = (
                f"Activatable systems without your token: {short_act}"
                if act_ids
                else "No other activatable systems; call play_strategy_card, play_component, or pass_turn."
            )
            return self._fail(
                "SYSTEM_ALREADY_ACTIVATED",
                f"You already have a command token in system '{action.target_system}'.",
                hint=hint,
            )
        if action.use_flank_speed and "flank_speed" not in pl.action_cards:
            return self._fail("CARD_NOT_IN_HAND", "You do not have 'flank_speed' in hand.")

        ok, err, ser_moves, _rift_checks, arriving_inf = self._validate_moves(
            player_id, action.target_system, action.moves, action.use_flank_speed
        )
        if not ok:
            assert err is not None
            return self._fail(err.error, err.detail, err.hint)

        existing_fleet = target_sys.space_units.get(player_id)
        existing_inf_space = existing_fleet.count(UnitType.INFANTRY) if existing_fleet else 0
        total_inf_space_after = existing_inf_space + arriving_inf
        planned_land_total = sum(land.infantry for land in action.land_ground_forces)
        if planned_land_total > total_inf_space_after:
            return self._fail(
                "INSUFFICIENT_UNITS",
                f"Tried to land {planned_land_total} infantry, only {total_inf_space_after} will be in space.",
            )
        landable_m = landable_planet_ids(st, player_id, action.target_system)
        for land in action.land_ground_forces:
            if target_sys.get_planet(land.planet_id) is None:
                target_pids = [p.planet_id for p in target_sys.planets]
                return self._fail(
                    "INVALID_PLANET",
                    f"Planet '{land.planet_id}' is not in target system '{action.target_system}'.",
                    hint=f"Planets inside target system '{action.target_system}': {target_pids}",
                )
            if land.infantry > 0 and land.planet_id not in landable_m:
                return self._fail(
                    "CUSTODIANS_UNAFFORDABLE",
                    "Landing on Mecatol Rex while the Custodians token is unclaimed requires spending 6 influence, "
                    "which you cannot pay.",
                )

        if action.produce:
            if any(f != player_id and fl.total_ships() > 0 for f, fl in target_sys.space_units.items()):
                return self._fail(
                    "SPACE_DOCK_BLOCKADED",
                    f"Enemy ships are in '{action.target_system}': space combat happens before production, so "
                    "`produce` cannot be planned up-front.",
                    hint="Omit `produce`; if you win the combat you will get a produce_units decision.",
                )
            arriving_units: dict[UnitType, int] = {}
            for mv in ser_moves:
                for u_str, cnt in mv["units"].items():
                    arriving_units[UnitType(u_str)] = arriving_units.get(UnitType(u_str), 0) + int(cnt)
                for cnt in mv["pickup_infantry"].values():
                    arriving_units[UnitType.INFANTRY] = arriving_units.get(UnitType.INFANTRY, 0) + int(cnt)
            # Infantry that will be landed leave space before production
            if planned_land_total > 0:
                arriving_units[UnitType.INFANTRY] = arriving_units.get(UnitType.INFANTRY, 0) - planned_land_total
            ok_p, err_p = self._validate_and_execute_production(
                player_id,
                action.target_system,
                list(action.produce),
                list(action.spend_planets),
                action.spend_trade_goods,
                dry_run=True,
                arriving_space_units=arriving_units,
            )
            if not ok_p:
                assert err_p is not None
                return self._fail(err_p[0], f"Invalid `produce` in tactical_action: {err_p[1]}")

        if action.use_flank_speed:
            self._emit("ACTION_CARD_PLAYED", player_id, {"faction": player_id.value, "card_id": "flank_speed", "params": {}})
        self._emit(
            "SYSTEM_ACTIVATED",
            player_id,
            {"faction": player_id.value, "system_id": action.target_system, "spend_tactic_token": True},
        )
        self._check_support_for_the_throne_revocation(player_id, action.target_system)

        tac = TacticalContext(
            active_player=player_id,
            target_system=action.target_system,
            stage="after_activation",
            atomic_mode=False,
            # Flank Speed only takes effect once it survives the Sabotage window (resolved below).
            flank_speed_active=False,
            planned_moves=ser_moves,
            planned_landings=[land.model_dump(mode="json") for land in action.land_ground_forces],
            planned_builds=[b.model_dump(mode="json") for b in action.produce],
            planned_spend_planets=list(action.spend_planets),
            planned_spend_tg=action.spend_trade_goods,
        )
        self._emit("TACTICAL_STATE_UPDATED", player_id, {"tactical": tac.model_dump(mode="json")})
        if action.use_flank_speed:
            # Resolves immediately (and advances the FSM) when nobody holds Sabotage.
            self._open_sabotage_window(
                caster=player_id,
                card_id="flank_speed",
                params={},
                resume_tag="flank_speed_macro",
                resume_payload={},
            )
            return self._ok()
        self._advance_tactical()
        return self._ok()

    def _enforce_capacity(self, system_id: str, faction: FactionId) -> None:
        sys = self.state.systems[system_id]
        fleet = sys.space_units.get(faction)
        if fleet is None:
            return
        techs = set(self.state.players[faction].technologies)
        cap = 0
        for utype, cnt in fleet.units.items():
            if utype in SHIP_TYPES and cnt > 0:
                cap += get_unit_spec(utype, faction, techs, ruleset=self.state.ruleset).capacity * cnt
        dock_fighter_support = sum(
            3 for p in sys.planets if p.owner == faction and p.unit_count(UnitType.SPACE_DOCK) > 0
        )
        fighters = fleet.count(UnitType.FIGHTER)
        infantry = fleet.count(UnitType.INFANTRY)
        if "fighter_ii" in techs:
            rm_inf = max(0, infantry - cap)
            cap_left = max(0, cap - (infantry - rm_inf))
            excess_f = max(0, fighters - dock_fighter_support - cap_left)
            nf = fleet.total_non_fighter_ships()
            rm_ftr = min(fighters, max(0, nf + excess_f - self._fleet_supply_limit(faction)))
        else:
            uncovered_fighters = max(0, fighters - dock_fighter_support)
            overflow = (uncovered_fighters + infantry) - cap
            if overflow <= 0:
                return
            rm_inf = min(infantry, overflow)
            rm_ftr = min(fighters, overflow - rm_inf)
        destroyed: dict[str, int] = {}
        if rm_inf > 0:
            destroyed[UnitType.INFANTRY.value] = rm_inf
        if rm_ftr > 0:
            destroyed[UnitType.FIGHTER.value] = rm_ftr
        if destroyed:
            self._emit("UNITS_DESTROYED", faction, {"faction": faction.value, "system_id": system_id, "units": destroyed})
            if rm_inf > 0:
                self._maybe_roll_infantry_respawn(faction, rm_inf)

    def _enforce_fleet_supply(self, system_id: str, faction: FactionId) -> None:
        """Prune cheapest excess ships if fleet in `system_id` exceeds fleet supply."""
        sys = self.state.systems[system_id]
        fleet = sys.space_units.get(faction)
        if fleet is None:
            return
        techs = set(self.state.players[faction].technologies)
        limit = self._fleet_supply_limit(faction)
        excess_f = 0
        if "fighter_ii" in techs:
            cap = sum(
                get_unit_spec(u, faction, techs, ruleset=self.state.ruleset).capacity * c
                for u, c in fleet.units.items()
                if u in SHIP_TYPES and c > 0
            )
            dock_sup = sum(3 for p in sys.planets if p.owner == faction and p.unit_count(UnitType.SPACE_DOCK) > 0)
            cap_left = max(0, cap - fleet.count(UnitType.INFANTRY))
            excess_f = max(0, fleet.count(UnitType.FIGHTER) - dock_sup - cap_left)
        excess = fleet.total_non_fighter_ships() + excess_f - limit
        if excess <= 0:
            return
        destroyed: dict[str, int] = {}
        dmg_rm: dict[str, int] = {}
        if excess_f > 0:
            rm_f = min(excess_f, excess)
            if rm_f > 0:
                destroyed[UnitType.FIGHTER.value] = rm_f
                excess -= rm_f
        for utype in DESTROY_PRIORITY:
            if excess <= 0:
                break
            if utype not in NON_FIGHTER_SHIPS:
                continue
            avail = fleet.count(utype)
            take = min(avail, excess)
            if take > 0:
                destroyed[utype.value] = take
                dmg_here = fleet.damaged.get(utype, 0)
                if dmg_here > 0:
                    dmg_rm[utype.value] = min(dmg_here, take)
                excess -= take
        if destroyed:
            payload: dict[str, Any] = {"faction": faction.value, "system_id": system_id, "units": destroyed}
            if dmg_rm:
                payload["damaged_destroyed"] = dmg_rm
            self._emit("UNITS_DESTROYED", faction, payload)
            self._enforce_capacity(system_id, faction)

    def _space_cannon_offense_target(self, shooter: FactionId, active: FactionId, system_id: str) -> FactionId | None:
        """LRR 77.5: other players must target the active player's ships; the active player targets a player
        with ships in the active system (deterministically the first such player clockwise from them)."""
        sys = self.state.systems[system_id]
        if shooter != active:
            return active if sys.has_ships(active) else None
        for other in self._clockwise_from(self._factions_by_seat(), active)[1:]:
            if sys.has_ships(other):
                return other
        return None

    def _apply_hit_assignments_events(
        self,
        faction: FactionId,
        system_id: str,
        assignments: list[HitAssignment],
        direct_hit_opponent: FactionId | None = None,
        *,
        in_combat: bool = False,
    ) -> list[UnitType]:
        """Emit UNIT_DAMAGED / UNITS_DESTROYED and open ON_SUSTAIN_DAMAGE Direct Hit window if applicable.

        `in_combat=True` (space combat rounds): LRR 16.3 — fighters and ground forces do not count against
        capacity during combat; excess is removed at the end of combat (`_finish_space_combat`).
        Returns the unit types that sustained damage AND are still in play (Direct Hit targets).
        """
        sustained: list[UnitType] = []
        destroyed: dict[str, int] = {}
        for a in assignments:
            if a.action == "sustain":
                self._emit(
                    "UNIT_DAMAGED",
                    faction,
                    {"faction": faction.value, "system_id": system_id, "unit_type": a.unit_type.value, "count": a.count},
                )
                sustained.extend([a.unit_type] * a.count)
            else:
                destroyed[a.unit_type.value] = destroyed.get(a.unit_type.value, 0) + a.count
        if destroyed:
            # Preferentially count destroyed ships against already-damaged ships of the same type
            fleet_now = self.state.systems[system_id].space_units.get(faction)
            dmg_rm: dict[str, int] = {}
            if fleet_now is not None:
                for u_str, cnt in destroyed.items():
                    ut = UnitType(u_str)
                    dmg_here = fleet_now.damaged.get(ut, 0)
                    if dmg_here > 0:
                        dmg_rm[u_str] = min(dmg_here, cnt)
            payload: dict[str, Any] = {"faction": faction.value, "system_id": system_id, "units": destroyed}
            if dmg_rm:
                payload["damaged_destroyed"] = dmg_rm
            self._emit("UNITS_DESTROYED", faction, payload)

        if not in_combat:
            self._enforce_capacity(system_id, faction)

        # Only ships that sustained damage and are still in play (damaged) can be Direct Hit targets:
        # a ship sustained and then destroyed in the same assignment is gone.
        if sustained:
            fleet_after = self.state.systems[system_id].space_units.get(faction)
            surviving: list[UnitType] = []
            for ut in dict.fromkeys(sustained):
                still_damaged = fleet_after.damaged.get(ut, 0) if fleet_after is not None else 0
                surviving.extend([ut] * min(sustained.count(ut), still_damaged))
            sustained = surviving

        # Open genuine ON_SUSTAIN_DAMAGE reactive window for opponent holding Direct Hit!
        if direct_hit_opponent is not None and sustained:
            opp = self.state.players[direct_hit_opponent]
            techs = set(self.state.players[faction].technologies)
            if "direct_hit" in opp.action_cards:
                # One Direct Hit may be played per ship that sustained damage (while cards remain in hand).
                targets = [u.value for u in sustained if not get_unit_spec(u, faction, techs, ruleset=self.state.ruleset).direct_hit_immune]
                if targets:
                    self._push_reactive_window(
                        TimingWindow.ON_SUSTAIN_DAMAGE.value,
                        [{"player_id": direct_hit_opponent.value, "options": ["direct_hit"]}],
                        {"target_faction": faction.value, "system_id": system_id, "unit_type": targets[0], "unit_types": targets},
                    )
        return sustained

    def _advance_tactical(self) -> None:
        """Advance the tactical action FSM until a player decision is required or the action ends."""
        while self.state.tactical is not None and self.state.phase == Phase.ACTION and not self.state.reactive_stack:
            tac = self.state.tactical.model_copy(deep=True)
            sys = self.state.systems[tac.target_system]
            active = tac.active_player

            # --- Stage 0: After System Activation (Flank Speed, Ceasefire, Minister of Peace) ---
            if tac.stage == "after_activation":
                if not tac.after_activation_checked:
                    cands: list[dict[str, Any]] = []
                    # Active player Flank Speed / Jol-Nar Spatial Conduit Cylinder
                    act_pl = self.state.players[active]
                    act_opts_aa: list[str] = []
                    if tac.atomic_mode and not tac.flank_speed_active and "flank_speed" in act_pl.action_cards:
                        act_opts_aa.append("flank_speed")
                    if (
                        "spatial_conduit_cylinder" in act_pl.technologies
                        and "spatial_conduit_cylinder" not in act_pl.exhausted_technologies
                        and not tac.spatial_conduit_active
                        and (
                            sys.has_ships(active)
                            or any(p.owner == active and any(c > 0 for c in p.units.values()) for p in sys.planets)
                        )
                    ):
                        act_opts_aa.append("spatial_conduit_cylinder")
                    if act_opts_aa:
                        cands.append({"player_id": active.value, "options": act_opts_aa})
                    # Defenders in target_system: Ceasefire, Minister of Peace, Xxcha Nullification Field
                    order = self._clockwise_from(self._factions_by_seat(), active)[1:]
                    minister_law = next((law for law in self.state.active_laws if law.agenda_id == "minister_of_peace"), None)
                    for other in order:
                        has_units_there = sys.has_ships(other) or any(
                            p.owner == other and any(c > 0 for c in p.units.values()) for p in sys.planets
                        )
                        if not has_units_there:
                            continue
                        opts: list[str] = []
                        ceasefire_note = f"{active.value}:{PromissoryNoteType.CEASEFIRE.value}"
                        if ceasefire_note in self.state.players[other].promissory_notes_held:
                            opts.append("ceasefire")
                        if minister_law and minister_law.elected_outcome == other.value:
                            opts.append("minister_of_peace")
                        pl_o = self.state.players[other]
                        if (
                            sys.has_ships(other)
                            and "nullification_field" in pl_o.technologies
                            and "nullification_field" not in pl_o.exhausted_technologies
                            and pl_o.strategy_tokens >= 1
                        ):
                            opts.append("nullification_field")
                        if opts:
                            cands.append({"player_id": other.value, "options": opts})

                    if cands:
                        self._push_reactive_window(
                            TimingWindow.AFTER_SYSTEM_ACTIVATION.value,
                            cands,
                            {"active_player": active.value, "system_id": tac.target_system},
                        )
                        return

                    tac.after_activation_checked = True
                tac.stage = "space_cannon_offense" if tac.movement_cancelled else "movement"
                self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                continue

            # --- Stage 1: Movement ---
            if tac.stage == "movement":
                if tac.awaiting_move:
                    return
                if tac.atomic_mode:
                    reach = compute_reachable_sources(
                        self.state, active, tac.target_system, flank_speed=tac.flank_speed_active
                    )
                    if reach["reachable_sources"] and (
                        reach["remaining_fleet_supply_room"] > 0
                        or "fighter_ii" in self.state.players[active].technologies
                    ):
                        tac.awaiting_move = True
                        self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                        return
                elif tac.planned_moves:
                    # Execute validated macro-shortcut moves now (with Gravity Rift rolls)
                    parsed_moves = [UnitMove.model_validate(m) for m in tac.planned_moves]
                    ok, _, ser_moves, rift_checks, _ = self._validate_moves(
                        active, tac.target_system, parsed_moves, tac.flank_speed_active
                    )
                    if ok and ser_moves:
                        self._execute_serialized_moves(active, tac.target_system, ser_moves, rift_checks)
                    tac.planned_moves = []

                tac.stage = "space_cannon_offense"
                self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                continue

            # --- Stage 2: Space Cannon Offense ---
            if tac.stage == "space_cannon_offense":
                if tac.space_cannon_pending:
                    return
                if not tac.space_cannon_done:
                    tac.space_cannon_done = True
                    # LRR 77.2: beginning with the active player and proceeding clockwise, each player fires;
                    # each shooter's hits are resolved as their own batch (GLS flag, Direct Hit and
                    # "Turn Their Fleets to Dust" credit stay with that shooter).
                    tac.space_cannon_queue = [
                        {"shooter": f.value} for f in self._clockwise_from(self._factions_by_seat(), active)
                    ]

                paused = False
                while tac.space_cannon_queue:
                    batch = tac.space_cannon_queue.pop(0)
                    b_shooter = FactionId(batch["shooter"])
                    if "hits" not in batch:
                        sc_target = self._space_cannon_offense_target(b_shooter, active, tac.target_system)
                        if sc_target is None:
                            continue
                        rolls, hits, nf_only = roll_space_cannon_against(
                            self._rng, self.state, b_shooter, sc_target, tac.target_system
                        )
                        if rolls:
                            self._emit(
                                "SPACE_CANNON_FIRED",
                                b_shooter,
                                {
                                    "shooter": b_shooter.value,
                                    "target": sc_target.value,
                                    "system_id": tac.target_system,
                                    "rolls": rolls,
                                    "hits": hits,
                                    "non_fighter_only": nf_only,
                                },
                            )
                        if hits <= 0:
                            continue
                        batch = {"shooter": b_shooter.value, "target": sc_target.value, "hits": hits, "non_fighter_only": nf_only}
                    b_target = FactionId(batch.get("target", active.value))
                    b_hits = int(batch["hits"])
                    b_nf = bool(batch["non_fighter_only"])
                    fleet = self.state.systems[tac.target_system].space_units.get(b_target)
                    if fleet is None or fleet.total_ships() <= 0:
                        continue
                    techs = set(self.state.players[b_target].technologies)
                    sc_sb = is_sustain_blocked(self.state, b_target, tac.target_system)
                    pws = self._publicize_weapon_schematics_active()
                    if is_hit_assignment_trivial(fleet, b_target, techs, b_hits, b_nf, sustain_blocked=sc_sb, ruleset=self.state.ruleset, publicize_weapon_schematics=pws) and "maneuvering_jets" not in self.state.players[b_target].action_cards:
                        had_non_fighter = fleet.total_non_fighter_ships() > 0
                        auto_a = auto_assign_hits(fleet, b_target, techs, b_hits, b_nf, sustain_blocked=sc_sb, ruleset=self.state.ruleset, publicize_weapon_schematics=pws)
                        self._apply_hit_assignments_events(b_target, tac.target_system, auto_a, direct_hit_opponent=b_shooter)
                        if had_non_fighter and not self.state.systems[tac.target_system].has_non_fighter_ships(b_target):
                            self._try_score_action_secret(b_shooter, "turn_their_fleets_to_dust")
                        if self.state.reactive_stack:
                            paused = True
                            break
                    else:
                        tac.space_cannon_pending[b_target] = (b_hits, b_nf)
                        tac.space_cannon_shooter = b_shooter
                        paused = True
                        break
                if paused:
                    self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                    return

                tac.stage = "space_combat"
                self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                continue

            # --- Stage 3: Space Combat ---
            if tac.stage == "space_combat":
                if tac.combat is None:
                    enemies = [f for f, fl in sys.space_units.items() if f != active and fl.total_ships() > 0]
                    if not sys.has_ships(active) or not enemies:
                        tac.stage = "start_of_invasion"
                        self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                        continue
                    defender = enemies[0]
                    att_fl = sys.space_units[active]
                    def_fl = sys.space_units[defender]
                    tac.combat_occurred = True
                    tac.combat = CombatContext(
                        system_id=tac.target_system,
                        attacker=active,
                        defender=defender,
                        combat_type="space",
                        round_num=1,
                        attacker_had_flagship=att_fl.count(UnitType.FLAGSHIP) > 0,
                        defender_had_flagship=def_fl.count(UnitType.FLAGSHIP) > 0,
                    )
                    self._emit(
                        "COMBAT_STARTED",
                        active,
                        {"system_id": tac.target_system, "attacker": active.value, "defender": defender.value, "combat_type": "space"},
                    )
                    self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                    continue

                cb = tac.combat
                if cb.pending_hits:
                    return

                # 3a-1. Assault Cannon (simultaneously at start of Space Combat if >= 3 non-fighter ships)
                if not cb.assault_cannon_done:
                    cb.assault_cannon_done = True
                    ac_victims: list[tuple[FactionId, FactionId]] = []  # (shooter, victim)
                    for shooter, victim in ((cb.attacker, cb.defender), (cb.defender, cb.attacker)):
                        s_fl = self.state.systems[cb.system_id].space_units.get(shooter)
                        v_fl = self.state.systems[cb.system_id].space_units.get(victim)
                        if (
                            "assault_cannon" in self.state.players[shooter].technologies
                            and s_fl is not None
                            and s_fl.total_non_fighter_ships() >= 3
                            and v_fl is not None
                            and v_fl.total_non_fighter_ships() >= 1
                        ):
                            ac_victims.append((shooter, victim))
                    if ac_victims:
                        for _shooter, victim in ac_victims:
                            v_fl = self.state.systems[cb.system_id].space_units.get(victim)
                            if v_fl is None:
                                continue
                            # Destroy cheapest non-fighter ship
                            target_u = next(
                                (u for u in DESTROY_PRIORITY if u in NON_FIGHTER_SHIPS and v_fl.count(u) > 0),
                                None,
                            )
                            if target_u is not None:
                                dmg_rm = {target_u.value: 1} if v_fl.damaged.get(target_u, 0) > 0 else {}
                                payload_ac: dict[str, Any] = {
                                    "faction": victim.value,
                                    "system_id": cb.system_id,
                                    "units": {target_u.value: 1},
                                    "reason": "assault_cannon",
                                }
                                if dmg_rm:
                                    payload_ac["damaged_destroyed"] = dmg_rm
                                self._emit("UNITS_DESTROYED", victim, payload_ac)
                        self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                        att_alive_ac = self.state.systems[cb.system_id].has_ships(cb.attacker)
                        def_alive_ac = self.state.systems[cb.system_id].has_ships(cb.defender)
                        if not att_alive_ac or not def_alive_ac:
                            winner_ac = (
                                cb.attacker
                                if att_alive_ac and not def_alive_ac
                                else (cb.defender if def_alive_ac and not att_alive_ac else None)
                            )
                            self._finish_space_combat(tac, cb, winner_ac)
                        continue

                # 3a0. Mentak Ambush once at the start of Space Combat (before AFB / Round 1)
                if not cb.ambush_done and FactionId.MENTAK in (cb.attacker, cb.defender):
                    cb.ambush_done = True
                    opp = cb.defender if cb.attacker == FactionId.MENTAK else cb.attacker
                    amb_rolls, amb_hits = roll_mentak_ambush(self._rng, self.state, cb.system_id)
                    if amb_rolls:
                        self._emit(
                            "AMBUSH_RESOLVED",
                            FactionId.MENTAK,
                            {
                                "attacker": FactionId.MENTAK.value,
                                "target": opp.value,
                                "system_id": cb.system_id,
                                "rolls": amb_rolls,
                                "hits": amb_hits,
                            },
                        )
                        if amb_hits > 0:
                            opp_fl = self.state.systems[cb.system_id].space_units.get(opp)
                            if opp_fl is not None and opp_fl.total_ships() > 0:
                                opp_techs = set(self.state.players[opp].technologies)
                                amb_sb = is_sustain_blocked(self.state, opp, cb.system_id)
                                pws = self._publicize_weapon_schematics_active()
                                if is_hit_assignment_trivial(opp_fl, opp, opp_techs, amb_hits, sustain_blocked=amb_sb, ruleset=self.state.ruleset, publicize_weapon_schematics=pws) and "shields_holding" not in self.state.players[opp].action_cards:
                                    auto_a = auto_assign_hits(opp_fl, opp, opp_techs, amb_hits, sustain_blocked=amb_sb, ruleset=self.state.ruleset, publicize_weapon_schematics=pws)
                                    self._apply_hit_assignments_events(
                                        opp, cb.system_id, auto_a, direct_hit_opponent=FactionId.MENTAK, in_combat=True
                                    )
                                else:
                                    cb.pending_hits[opp] = amb_hits
                    self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                    if cb.pending_hits or self.state.reactive_stack:
                        return
                    # If Ambush wiped out a fleet, end combat immediately BEFORE rolling AFB!
                    att_alive_amb = self.state.systems[cb.system_id].has_ships(cb.attacker)
                    def_alive_amb = self.state.systems[cb.system_id].has_ships(cb.defender)
                    if not att_alive_amb or not def_alive_amb:
                        winner_amb = cb.attacker if att_alive_amb and not def_alive_amb else (cb.defender if def_alive_amb and not att_alive_amb else None)
                        self._finish_space_combat(tac, cb, winner_amb)
                    continue

                # 3a. Anti-Fighter Barrage once before round 1
                if not cb.afb_done:
                    att_alive_pre_afb = self.state.systems[cb.system_id].has_ships(cb.attacker)
                    def_alive_pre_afb = self.state.systems[cb.system_id].has_ships(cb.defender)
                    if not att_alive_pre_afb or not def_alive_pre_afb:
                        winner_pre_afb = cb.attacker if att_alive_pre_afb and not def_alive_pre_afb else (cb.defender if def_alive_pre_afb and not att_alive_pre_afb else None)
                        self._finish_space_combat(tac, cb, winner_pre_afb)
                        continue
                    att_afb_rolls, att_afb_hits = roll_afb_side(self._rng, self.state, cb.attacker, cb.system_id)
                    def_afb_rolls, def_afb_hits = roll_afb_side(self._rng, self.state, cb.defender, cb.system_id)
                    if att_afb_rolls or def_afb_rolls:
                        self._emit(
                            "AFB_RESOLVED",
                            cb.attacker,
                            {
                                "attacker": cb.attacker.value,
                                "defender": cb.defender.value,
                                "system_id": cb.system_id,
                                "attacker_rolls": att_afb_rolls,
                                "defender_rolls": def_afb_rolls,
                                "attacker_hits": att_afb_hits,
                                "defender_hits": def_afb_hits,
                            },
                        )
                        def_fl = self.state.systems[cb.system_id].space_units.get(cb.defender)
                        if att_afb_hits > 0 and def_fl and def_fl.count(UnitType.FIGHTER) > 0:
                            rm = min(att_afb_hits, def_fl.count(UnitType.FIGHTER))
                            self._emit("UNITS_DESTROYED", cb.defender, {"faction": cb.defender.value, "system_id": cb.system_id, "units": {UnitType.FIGHTER.value: rm}})
                        att_fl = self.state.systems[cb.system_id].space_units.get(cb.attacker)
                        if def_afb_hits > 0 and att_fl and att_fl.count(UnitType.FIGHTER) > 0:
                            rm = min(def_afb_hits, att_fl.count(UnitType.FIGHTER))
                            self._emit("UNITS_DESTROYED", cb.attacker, {"faction": cb.attacker.value, "system_id": cb.system_id, "units": {UnitType.FIGHTER.value: rm}})
                    cb.afb_done = True
                    self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                    continue

                # 3d. End-of-round repairs (Duranium Armor, Barony Flagship) — after hits are assigned, exactly once
                # per combat round (also in the final round), even if the FSM is re-entered (e.g. after combat_retreat).
                if cb.round_rolled and cb.repairs_done_round < cb.round_num:
                    for side in (cb.attacker, cb.defender):
                        fl = self.state.systems[cb.system_id].space_units.get(side)
                        if fl is None:
                            continue
                        if side == FactionId.BARONY and fl.damaged.get(UnitType.FLAGSHIP, 0) > 0:
                            self._emit("UNITS_REPAIRED", side, {"faction": side.value, "system_id": cb.system_id, "unit_type": UnitType.FLAGSHIP.value, "count": 1})
                            fl = self.state.systems[cb.system_id].space_units.get(side)
                            if fl is None:
                                continue
                        if "duranium_armor" in self.state.players[side].technologies:
                            # Repair 1 unit damaged BEFORE this round: per type, damaged count minus units
                            # of that type that sustained damage this round.
                            sustained_now = cb.sustained_this_round.get(side, [])
                            for utype in sorted(fl.damaged.keys(), key=lambda u: u.value):
                                dcnt = fl.damaged.get(utype, 0)
                                if dcnt - sustained_now.count(utype) > 0:
                                    self._emit("UNITS_REPAIRED", side, {"faction": side.value, "system_id": cb.system_id, "unit_type": utype.value, "count": 1})
                                    break
                    cb.repairs_done_round = cb.round_num
                    self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})

                # Check if combat ended
                att_alive = self.state.systems[cb.system_id].has_ships(cb.attacker)
                def_alive = self.state.systems[cb.system_id].has_ships(cb.defender)
                if not att_alive or not def_alive or cb.round_num > 30:
                    if cb.round_num > 30 and att_alive and def_alive:
                        att_fl = self.state.systems[cb.system_id].space_units[cb.attacker]
                        self._emit(
                            "UNITS_DESTROYED",
                            cb.attacker,
                            {"faction": cb.attacker.value, "system_id": cb.system_id, "units": {u.value: c for u, c in att_fl.units.items()}},
                        )
                        att_alive = False
                    winner = cb.attacker if att_alive and not def_alive else (cb.defender if def_alive and not att_alive else None)
                    self._finish_space_combat(tac, cb, winner)
                    continue

                # 3b. START_OF_COMBAT_ROUND reactive window (Morale Boost, Skilled Retreat, Munitions Reserves, Wrath of Kenara)
                if cb.start_of_round_checked < cb.round_num:
                    cands: list[dict[str, Any]] = []
                    for side in (cb.attacker, cb.defender):
                        pl_s = self.state.players[side]
                        opts: list[str] = []
                        if "morale_boost" in pl_s.action_cards:
                            opts.append("morale_boost")
                        if "skilled_retreat" in pl_s.action_cards and get_valid_retreat_systems(
                            self.state, side, cb.system_id, allow_empty_adjacent=True
                        ):
                            opts.append("skilled_retreat")
                        if side == FactionId.BARONY and pl_s.trade_goods >= 2:
                            opts.append("munitions_reserves")
                        fl_s = self.state.systems[cb.system_id].space_units.get(side)
                        if "emergency_repairs" in pl_s.action_cards and fl_s and any(c > 0 for c in fl_s.damaged.values()):
                            opts.append("emergency_repairs")
                        if side == FactionId.HACAN and pl_s.trade_goods >= 1 and fl_s and fl_s.count(UnitType.FLAGSHIP) > 0:
                            opts.append("wrath_of_kenara")
                        if (
                            side != FactionId.BARONY
                            and f"{FactionId.BARONY.value}:{PromissoryNoteType.WAR_FUNDING.value}" in pl_s.promissory_notes_held
                        ):
                            opts.append("war_funding")
                        if opts:
                            cands.append({"player_id": side.value, "options": opts})

                    if cands:
                        self._push_reactive_window(
                            TimingWindow.START_OF_COMBAT_ROUND.value,
                            cands,
                            {"system_id": cb.system_id, "round_num": cb.round_num},
                        )
                        return
                    cb.start_of_round_checked = cb.round_num
                    self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                    continue

                # 3c. Roll combat round
                if not cb.round_rolled:
                    # Snapshot Mentak Fourth Moon presence at roll time so simultaneous hit assignment
                    # cannot illegally sustain if Fourth Moon is destroyed earlier in the same round.
                    cb.mentak_fourth_moon_active = (
                        is_sustain_blocked(self.state, cb.attacker, cb.system_id)
                        or is_sustain_blocked(self.state, cb.defender, cb.system_id)
                    )
                    att_rolls, att_hits = roll_space_combat_side(
                        self._rng,
                        self.state,
                        cb.attacker,
                        cb.system_id,
                        False,
                        cb.attacker_morale_boost,
                        cb.attacker_barony_reroll,
                        cb.attacker_hacan_flagship_bonus,
                        opponent=cb.defender,
                        war_funding_self=cb.attacker_war_funding,
                        war_funding_opponent=cb.defender_war_funding,
                    )
                    def_rolls, def_hits = roll_space_combat_side(
                        self._rng,
                        self.state,
                        cb.defender,
                        cb.system_id,
                        True,
                        cb.defender_morale_boost,
                        cb.defender_barony_reroll,
                        cb.defender_hacan_flagship_bonus,
                        opponent=cb.attacker,
                        war_funding_self=cb.defender_war_funding,
                        war_funding_opponent=cb.attacker_war_funding,
                    )
                    self._emit(
                        "COMBAT_ROUND_RESOLVED",
                        cb.attacker,
                        {
                            "system_id": cb.system_id,
                            "combat_type": "space",
                            "round_num": cb.round_num,
                            "attacker_rolls": att_rolls,
                            "defender_rolls": def_rolls,
                            "attacker_hits": att_hits,
                            "defender_hits": def_hits,
                        },
                    )
                    for side_f, side_rolls in ((cb.attacker, att_rolls), (cb.defender, def_rolls)):
                        kenara_spent = sum(1 for r_ in side_rolls if r_.get("kenara"))
                        if kenara_spent:
                            self._emit("TRADE_GOODS_CHANGED", side_f, {"faction": side_f.value, "delta": -kenara_spent, "reason": "wrath_of_kenara"})
                    cb.round_rolled = True
                    cb.sustained_this_round = {}
                    # Reset per-round combat flags
                    cb.attacker_morale_boost = False
                    cb.defender_morale_boost = False
                    cb.attacker_barony_reroll = False
                    cb.defender_barony_reroll = False
                    cb.attacker_hacan_flagship_bonus = 0
                    cb.defender_hacan_flagship_bonus = 0

                    for target_side, opp_side, incoming_hits in (
                        (cb.defender, cb.attacker, att_hits),
                        (cb.attacker, cb.defender, def_hits),
                    ):
                        if incoming_hits <= 0:
                            continue
                        fl = self.state.systems[cb.system_id].space_units.get(target_side)
                        techs = set(self.state.players[target_side].technologies)
                        if fl is None:
                            continue
                        sb = self._combat_sustain_blocked(cb, target_side)
                        pws = self._publicize_weapon_schematics_active()
                        if is_hit_assignment_trivial(fl, target_side, techs, incoming_hits, sustain_blocked=sb, ruleset=self.state.ruleset, publicize_weapon_schematics=pws) and "shields_holding" not in self.state.players[target_side].action_cards:
                            auto_a = auto_assign_hits(fl, target_side, techs, incoming_hits, sustain_blocked=sb, ruleset=self.state.ruleset, publicize_weapon_schematics=pws)
                            sust = self._apply_hit_assignments_events(
                                target_side, cb.system_id, auto_a, direct_hit_opponent=opp_side, in_combat=True
                            )
                            cb.sustained_this_round[target_side] = sust
                        else:
                            cb.pending_hits[target_side] = incoming_hits

                    if self.state.tactical and self.state.tactical.combat:
                        cb.destroyed_ship_types = list(self.state.tactical.combat.destroyed_ship_types)
                    self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                    if cb.pending_hits or self.state.reactive_stack:
                        return
                    continue

                # 3d2. Sardakk Exotrireme II post-round sacrifice window
                if cb.round_rolled and cb.exotrireme_checked_round < cb.round_num:
                    exo_cands: list[dict[str, Any]] = []
                    for side, opp in ((cb.attacker, cb.defender), (cb.defender, cb.attacker)):
                        s_fl = self.state.systems[cb.system_id].space_units.get(side)
                        o_fl = self.state.systems[cb.system_id].space_units.get(opp)
                        if (
                            "exotrireme_ii" in self.state.players[side].technologies
                            and s_fl is not None
                            and s_fl.count(UnitType.DREADNOUGHT) > 0
                            and o_fl is not None
                            and o_fl.total_ships() > 0
                        ):
                            exo_cands.append({"player_id": side.value, "options": ["exotrireme_sacrifice"]})
                    if exo_cands:
                        self._push_reactive_window(
                            TimingWindow.AFTER_COMBAT_ROUND.value,
                            exo_cands,
                            {"system_id": cb.system_id, "round_num": cb.round_num},
                        )
                        return
                    cb.exotrireme_checked_round = cb.round_num

                # 3e. Retreat check (ask defender first, then attacker — do not skip attacker if defender declines)
                if cb.retreat_checked_round < cb.round_num:
                    pending_ret = [
                        side
                        for side in (cb.defender, cb.attacker)
                        if side not in cb.retreat_checked_factions
                        and get_valid_retreat_systems(self.state, side, cb.system_id)
                    ]
                    if pending_ret:
                        self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                        return
                    cb.retreat_checked_round = cb.round_num

                cb.round_num += 1
                cb.round_rolled = False
                cb.mentak_fourth_moon_active = False
                cb.attacker_war_funding = False
                cb.defender_war_funding = False
                cb.retreat_checked_factions = []
                self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                continue

            # --- Stage 4: Start of Invasion (Cripple Defenses, Disable, Bunker, Fire Team) ---
            if tac.stage == "start_of_invasion":
                if not tac.start_of_invasion_checked:
                    fleet = sys.space_units.get(active)
                    inf_in_space = fleet.count(UnitType.INFANTRY) if fleet else 0
                    pds_planets = [
                        p.planet_id for p in sys.planets if p.owner not in (None, active) and p.unit_count(UnitType.PDS) > 0
                    ]
                    enemy_inf_owners = sorted(
                        {
                            p.owner
                            for p in sys.planets
                            if p.owner not in (None, active) and p.unit_count(UnitType.INFANTRY) > 0
                        },
                        key=lambda f: f.value,
                    )
                    inv_cands: list[dict[str, Any]] = []
                    if inf_in_space > 0:
                        act_opts: list[str] = []
                        act_hand = self.state.players[active].action_cards
                        if pds_planets and "cripple_defenses" in act_hand:
                            act_opts.append("cripple_defenses")
                        if pds_planets and "disable" in act_hand:
                            act_opts.append("disable")
                        if enemy_inf_owners and "fire_team" in act_hand:
                            act_opts.append("fire_team")
                        tl_note = f"{FactionId.SARDAKK.value}:{PromissoryNoteType.TEKKLAR_LEGION.value}"
                        if enemy_inf_owners and active != FactionId.SARDAKK and tl_note in self.state.players[active].promissory_notes_held:
                            act_opts.append("tekklar_legion")
                        if act_opts:
                            inv_cands.append({"player_id": active.value, "options": act_opts})
                        for def_f in enemy_inf_owners:
                            def_opts: list[str] = []
                            def_hand = self.state.players[def_f].action_cards
                            if "bunker" in def_hand:
                                def_opts.append("bunker")
                            if "fire_team" in def_hand:
                                def_opts.append("fire_team")
                            if def_f != FactionId.SARDAKK and tl_note in self.state.players[def_f].promissory_notes_held:
                                def_opts.append("tekklar_legion")
                            if def_opts:
                                inv_cands.append({"player_id": def_f.value, "options": def_opts})
                    if inv_cands:
                        self._push_reactive_window(
                            TimingWindow.START_OF_INVASION.value,
                            inv_cands,
                            {"system_id": tac.target_system, "pds_planets": pds_planets},
                        )
                        return
                    tac.start_of_invasion_checked = True
                tac.stage = "invasion"
                self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                continue

            # --- Stage 5: Invasion (Commit Ground Forces -> Parley -> Custodians -> Bombardment -> SC Defense -> Ground Combat) ---
            if tac.stage == "invasion":
                if tac.awaiting_landings:
                    return
                fleet = sys.space_units.get(active)
                inf_in_space = fleet.count(UnitType.INFANTRY) if fleet else 0

                # Auto-land in 0 LLM calls when there is a single unowned non-Mecatol planet
                if (
                    (tac.atomic_mode or tac.combat_occurred)
                    and inf_in_space > 0
                    and len(sys.planets) == 1
                    and sys.planets[0].owner is None
                    and sys.planets[0].planet_id != "mecatol_rex"
                    and not tac.planned_landings
                    and not tac.parley_checked
                ):
                    tac.planned_landings = [{"planet_id": sys.planets[0].planet_id, "infantry": inf_in_space}]
                    tac.parley_checked = True
                # Otherwise ask for commit_ground_forces in atomic mode OR after combat if infantry remain
                elif (tac.atomic_mode or tac.combat_occurred) and inf_in_space > 0 and sys.planets and not tac.planned_landings and not tac.parley_checked:
                    tac.awaiting_landings = True
                    self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                    return

                # Check ON_COMMIT_GROUND_FORCES (Parley) for contested/enemy planets before resolving landings
                if tac.planned_landings and not tac.parley_checked:
                    parley_cands: list[dict[str, Any]] = []
                    parley_planet: str | None = None
                    for land in tac.planned_landings:
                        pid = land["planet_id"]
                        pl_obj = sys.get_planet(pid)
                        if pl_obj and pl_obj.owner not in (None, active):
                            def_f = pl_obj.owner
                            if "parley" in self.state.players[def_f].action_cards:
                                parley_cands.append({"player_id": def_f.value, "options": ["parley"]})
                                parley_planet = pid
                                break
                    if parley_cands and parley_planet is not None:
                        self._push_reactive_window(
                            TimingWindow.ON_COMMIT_GROUND_FORCES.value,
                            parley_cands,
                            {"system_id": tac.target_system, "planet_id": parley_planet, "attacker": active.value},
                        )
                        return
                    tac.parley_checked = True

                if tac.planned_landings and sys.has_ships(active):
                    filtered_landings = [
                        land for land in tac.planned_landings if land["planet_id"] not in tac.parleyed_planets
                    ]
                    if filtered_landings:
                        self._execute_landings(active, tac.target_system, filtered_landings)
                        if self.state.tactical is not None and self.state.tactical.winnu_reclamation_pending:
                            tac.winnu_reclamation_pending = True
                tac.planned_landings = []
                tac.stage = "production"
                self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                continue

            # --- Stage 6: Production ---
            if tac.stage == "production":
                if tac.awaiting_production:
                    return
                has_dock = any(p.owner == active and p.unit_count(UnitType.SPACE_DOCK) > 0 for p in sys.planets) or (
                    sys.anomaly == AnomalyType.SUPERNOVA
                    and "magmus_reactor" in self.state.players[active].technologies
                    and sys.has_ships(active)
                )
                tg_val = 2 if "mirror_computing" in self.state.players[active].technologies else 1
                budget = ready_resources(self.state, active) + self.state.players[active].trade_goods * tg_val
                sarween = 1 if "sarween_tools" in self.state.players[active].technologies else 0
                if has_dock and (tac.atomic_mode or tac.combat_occurred) and not tac.planned_builds and (budget + sarween) >= 1:
                    tac.awaiting_production = True
                    self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                    return

                if has_dock and tac.planned_builds:
                    builds = [UnitBuild.model_validate(b) for b in tac.planned_builds]
                    ok_b, _err_b = self._validate_and_execute_production(
                        active, tac.target_system, builds, tac.planned_spend_planets, tac.planned_spend_tg
                    )
                    if not ok_b and (budget + sarween) >= 1:
                        # Board changed since the up-front check (e.g. Space Cannon losses): ask instead of
                        # silently building nothing.
                        tac.planned_builds = []
                        tac.awaiting_production = True
                        self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                        return
                tac.planned_builds = []
                tac.stage = "done"
                self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": tac.model_dump(mode="json")})
                continue

            # --- Stage 7: Done ---
            if tac.stage == "done":
                if tac.winnu_reclamation_pending and active == FactionId.WINNU:
                    mec_p = self.state.systems["18_mecatol"].get_planet("mecatol_rex")
                    if mec_p is not None and mec_p.owner == FactionId.WINNU:
                        self._place_structure_if_legal(FactionId.WINNU, "mecatol_rex", UnitType.PDS, place_token=False)
                        self._place_structure_if_legal(FactionId.WINNU, "mecatol_rex", UnitType.SPACE_DOCK, place_token=False)
                self._emit("TACTICAL_STATE_UPDATED", active, {"tactical": None})
                self._finish_action_in_turn(active)
                return

    def _finish_space_combat(
        self,
        tac: TacticalContext,
        cb: CombatContext,
        winner: FactionId | None,
        retreated_faction: FactionId | None = None,
    ) -> None:
        self._emit(
            "COMBAT_ENDED",
            winner,
            {"system_id": cb.system_id, "combat_type": "space", "winner": winner.value if winner else None},
        )
        # LRR 16.3: excess fighters/ground forces in space are removed at the END of combat.
        for side in (cb.attacker, cb.defender):
            self._enforce_capacity(cb.system_id, side)
        sys = self.state.systems[cb.system_id]
        # Do NOT award destroy_their_greatest_ship if the flagship survived via retreat!
        if (
            cb.defender_had_flagship
            and retreated_faction != cb.defender
            and (cb.defender not in sys.space_units or sys.space_units[cb.defender].count(UnitType.FLAGSHIP) == 0)
        ):
            self._try_score_action_secret(cb.attacker, "destroy_their_greatest_ship")
        if (
            cb.attacker_had_flagship
            and retreated_faction != cb.attacker
            and (cb.attacker not in sys.space_units or sys.space_units[cb.attacker].count(UnitType.FLAGSHIP) == 0)
        ):
            self._try_score_action_secret(cb.defender, "destroy_their_greatest_ship")

        if winner is not None:
            loser = cb.defender if winner == cb.attacker else cb.attacker
            max_vp = max(pl.vp for pl in self.state.players.values())
            if self.state.players[loser].vp == max_vp and max_vp > 0:
                self._try_score_action_secret(winner, "spark_a_rebellion")
            win_fl = sys.space_units.get(winner)
            if win_fl and win_fl.count(UnitType.FLAGSHIP) > 0:
                self._try_score_action_secret(winner, "unveil_flagship")

        # Sync destroyed_ship_types from authoritative state (updated by apply_event on UNITS_DESTROYED)
        live_destroyed = (
            list(self.state.tactical.combat.destroyed_ship_types)
            if (self.state.tactical is not None and self.state.tactical.combat is not None)
            else list(cb.destroyed_ship_types)
        )
        # Mentak Salvage Operations: +1 TG after winning or losing space combat; if won, may produce 1 destroyed ship type
        for side in (cb.attacker, cb.defender):
            if "salvage_operations" not in self.state.players[side].technologies:
                continue
            self._emit("TRADE_GOODS_CHANGED", side, {"faction": side.value, "delta": 1, "reason": "salvage_operations"})
            if winner == side and live_destroyed:
                pl_s = self.state.players[side]
                techs_s = set(pl_s.technologies)
                reg_c = any(law.agenda_id == "regulated_conscription" for law in self.state.active_laws)
                cur_fl = sys.space_units.get(side)
                cur_nf = cur_fl.total_non_fighter_ships() if cur_fl else 0
                fl_limit = self._fleet_supply_limit(side)
                eligible_so: list[str] = []
                for ut in live_destroyed:
                    if ut not in SHIP_TYPES:
                        continue
                    if ut == UnitType.WAR_SUN and not can_produce_war_sun(side, techs_s, self.state.ruleset):
                        continue
                    spec_u = get_unit_spec(ut, side, techs_s, ruleset=self.state.ruleset)
                    if spec_u.plastic_limit is not None and count_player_plastic(self.state, side, ut) >= spec_u.plastic_limit:
                        continue
                    if ut in NON_FIGHTER_SHIPS and cur_nf + 1 > fl_limit:
                        continue
                    c_u = production_cost({ut: 1}, side, techs_s, regulated_conscription=reg_c, ruleset=self.state.ruleset)
                    if c_u == 0 or select_planets_for_spend(self.state, side, c_u, "resources") is not None:
                        eligible_so.append(ut.value)
                if eligible_so:
                    self._push_reactive_window(
                        TimingWindow.AFTER_SPACE_COMBAT.value,
                        [{"player_id": side.value, "options": ["salvage_operations"]}],
                        {"system_id": cb.system_id, "eligible_units": eligible_so},
                    )

        tac.combat = None
        tac.planned_landings = []
        tac.planned_builds = []
        active_fl = sys.space_units.get(tac.active_player)
        active_holds_space = (
            winner is None
            and retreated_faction is not None
            and retreated_faction != tac.active_player
            and active_fl is not None
            and any(active_fl.count(u) > 0 for u in NON_FIGHTER_SHIPS)
        )
        # A draw via Skilled Retreat by the defender still leaves the active player alone in the system: invasion proceeds.
        # LRR 89: if active player lost/drew space combat in a system where they still control a Space Dock,
        # skip Invasion but still proceed to Production (blockaded docks can still build Infantry; mutual destruction unblocks all builds).
        active_has_dock = any(
            p.owner == tac.active_player and p.unit_count(UnitType.SPACE_DOCK) > 0 for p in sys.planets
        )
        if winner == tac.active_player or active_holds_space:
            tac.stage = "start_of_invasion"
        elif active_has_dock:
            tac.stage = "production"
        else:
            tac.stage = "done"
        self._emit("TACTICAL_STATE_UPDATED", tac.active_player, {"tactical": tac.model_dump(mode="json")})

    def _handle_combat_assign_hits(self, player_id: FactionId, action: CombatDecisionAction) -> StepResult:
        tac = self.state.tactical
        assert tac is not None
        tac_copy = tac.model_copy(deep=True)
        sys = self.state.systems[tac.target_system]
        fleet = sys.space_units.get(player_id)
        techs = set(self.state.players[player_id].technologies)

        if player_id in tac_copy.space_cannon_pending:
            hits, nf_only = tac_copy.space_cannon_pending[player_id]
            shooter = tac_copy.space_cannon_shooter
            if action.use_maneuvering_jets:
                if tac_copy.maneuvering_jets_used:
                    return self._fail("CARD_ALREADY_USED", "Maneuvering Jets was already played against this Space Cannon roll.")
                if "maneuvering_jets" not in self.state.players[player_id].action_cards:
                    return self._fail("CARD_NOT_IN_HAND", "You do not have 'maneuvering_jets'.")
                if self._sabotage_candidates(player_id):
                    self._emit("ACTION_CARD_PLAYED", player_id, {"faction": player_id.value, "card_id": "maneuvering_jets", "params": {}})
                    self._open_sabotage_window(
                        caster=player_id,
                        card_id="maneuvering_jets",
                        params={},
                        resume_tag="maneuvering_jets",
                        resume_payload={},
                    )
                    return self._ok()
                effective_sc_hits = max(0, hits - 1)
            else:
                effective_sc_hits = hits

            sc_sb = is_sustain_blocked(self.state, player_id, tac.target_system)
            if fleet is not None and effective_sc_hits > 0:
                ok, msg = validate_hit_assignments(fleet, player_id, techs, effective_sc_hits, action.assign_hits, nf_only, sustain_blocked=sc_sb, ruleset=self.state.ruleset, publicize_weapon_schematics=self._publicize_weapon_schematics_active())
                if not ok:
                    return self._fail("INVALID_HIT_ASSIGNMENT", msg)

            if action.use_maneuvering_jets:
                self._emit("ACTION_CARD_PLAYED", player_id, {"faction": player_id.value, "card_id": "maneuvering_jets", "params": {}})

            if fleet is not None and effective_sc_hits > 0:
                had_non_fighter = fleet.total_non_fighter_ships() > 0
                self._apply_hit_assignments_events(
                    player_id, tac.target_system, action.assign_hits, direct_hit_opponent=shooter
                )
                if (
                    shooter is not None
                    and had_non_fighter
                    and not self.state.systems[tac.target_system].has_non_fighter_ships(player_id)
                ):
                    self._try_score_action_secret(shooter, "turn_their_fleets_to_dust")
            del tac_copy.space_cannon_pending[player_id]
            tac_copy.space_cannon_shooter = None
            tac_copy.maneuvering_jets_used = False
            self._emit("TACTICAL_STATE_UPDATED", player_id, {"tactical": tac_copy.model_dump(mode="json")})
            self._advance_tactical()
            return self._ok()

        cb = tac_copy.combat
        assert cb is not None and player_id in cb.pending_hits
        hits = cb.pending_hits[player_id]
        # Validate shields_holding AND hit assignments BEFORE emitting any event (no emit-before-fail!)
        if action.use_shields_holding:
            if "shields_holding" not in self.state.players[player_id].action_cards:
                return self._fail("CARD_NOT_IN_HAND", "You do not have 'shields_holding'.")
            if self._sabotage_candidates(player_id):
                # Someone may Sabotage it: play the card, open the Sabotage window and re-ask for the hit
                # assignment afterwards (with 2 fewer hits only if Shields Holding resolved).
                self._emit("ACTION_CARD_PLAYED", player_id, {"faction": player_id.value, "card_id": "shields_holding", "params": {}})
                self._open_sabotage_window(
                    caster=player_id,
                    card_id="shields_holding",
                    params={},
                    resume_tag="shields_holding",
                    resume_payload={},
                )
                return self._ok()
            effective_hits = max(0, hits - 2)
        else:
            effective_hits = hits

        cb_sb = self._combat_sustain_blocked(cb, player_id)
        if fleet is not None and effective_hits > 0:
            ok, msg = validate_hit_assignments(fleet, player_id, techs, effective_hits, action.assign_hits, False, sustain_blocked=cb_sb, ruleset=self.state.ruleset, publicize_weapon_schematics=self._publicize_weapon_schematics_active())
            if not ok:
                return self._fail("INVALID_HIT_ASSIGNMENT", msg)

        if action.use_shields_holding:
            self._emit("ACTION_CARD_PLAYED", player_id, {"faction": player_id.value, "card_id": "shields_holding", "params": {}})

        if fleet is not None and effective_hits > 0:
            opp = cb.defender if player_id == cb.attacker else cb.attacker
            sust = self._apply_hit_assignments_events(
                player_id, cb.system_id, action.assign_hits, direct_hit_opponent=opp, in_combat=True
            )
            cb.sustained_this_round[player_id] = sust

        del cb.pending_hits[player_id]
        self._emit("TACTICAL_STATE_UPDATED", player_id, {"tactical": tac_copy.model_dump(mode="json")})
        self._advance_tactical()
        return self._ok()

    def _gravity_rift_exit_rolls(self, faction: FactionId, system_id: str) -> None:
        """LRR 41.2: every ship that moves out of a gravity rift -- retreats included -- rolls one die; 1-3 removes it.

        Transported units (fighters, ground forces) do not roll; cargo left without capacity is removed by the capacity
        check at the destination. Undamaged copies are removed before damaged ones (deterministic)."""
        sys = self.state.systems[system_id]
        if sys.anomaly != AnomalyType.GRAVITY_RIFT:
            return
        fleet = sys.space_units.get(faction)
        if fleet is None:
            return
        lost: dict[str, int] = {}
        damaged_lost: dict[str, int] = {}
        rolls: list[dict[str, Any]] = []
        for utype in NON_FIGHTER_SHIPS:
            cnt = fleet.count(utype)
            n_lost = 0
            for _ in range(cnt):
                roll = self._rng.randint(1, 10)
                rolls.append({"unit_type": utype.value, "roll": roll})
                if roll <= 3:
                    n_lost += 1
            if n_lost:
                lost[utype.value] = n_lost
                undamaged = cnt - fleet.damaged.get(utype, 0)
                dmg = max(0, n_lost - undamaged)
                if dmg:
                    damaged_lost[utype.value] = dmg
        if not rolls:
            return
        if lost:
            self._emit(
                "UNITS_DESTROYED",
                faction,
                {
                    "faction": faction.value,
                    "system_id": system_id,
                    "units": lost,
                    "damaged_destroyed": damaged_lost,
                    "reason": "gravity_rift_retreat",
                    "rolls": rolls,
                },
            )

    def _handle_combat_retreat(self, player_id: FactionId, action: CombatDecisionAction) -> StepResult:
        tac = self.state.tactical
        assert tac is not None and tac.combat is not None
        tac_copy = tac.model_copy(deep=True)
        cb = tac_copy.combat
        assert cb is not None

        if action.retreat_to is not None:
            valid = get_valid_retreat_systems(self.state, player_id, cb.system_id)
            if action.retreat_to not in valid:
                return self._fail("INVALID_RETREAT", f"Cannot retreat to '{action.retreat_to}'.", hint=f"Valid: {valid}")
            self._gravity_rift_exit_rolls(player_id, cb.system_id)
            self._emit(
                "SHIPS_RETREATED",
                player_id,
                {
                    "faction": player_id.value,
                    "from_system": cb.system_id,
                    "to_system": action.retreat_to,
                    "place_token": self._source_command_token(player_id, action.retreat_to),
                },
            )
            self._enforce_fleet_supply(action.retreat_to, player_id)
            self._enforce_capacity(action.retreat_to, player_id)
            winner = cb.defender if player_id == cb.attacker else cb.attacker
            self._finish_space_combat(tac_copy, cb, winner, retreated_faction=player_id)
            self._advance_tactical()
            return self._ok()

        if player_id not in cb.retreat_checked_factions:
            cb.retreat_checked_factions.append(player_id)
        remaining_ret = [
            side
            for side in (cb.defender, cb.attacker)
            if side not in cb.retreat_checked_factions
            and get_valid_retreat_systems(self.state, side, cb.system_id)
        ]
        if not remaining_ret:
            cb.retreat_checked_round = cb.round_num
        self._emit("TACTICAL_STATE_UPDATED", player_id, {"tactical": tac_copy.model_dump(mode="json")})
        self._advance_tactical()
        return self._ok()

    def _handle_commit_ground_forces(
        self, player_id: FactionId, action: CommitGroundForcesAction
    ) -> StepResult:
        tac = self.state.tactical
        assert tac is not None
        sys = self.state.systems[tac.target_system]
        fleet = sys.space_units.get(player_id)
        avail_inf = fleet.count(UnitType.INFANTRY) if fleet else 0
        req_inf = sum(land.infantry for land in action.landings)
        if req_inf > avail_inf:
            return self._fail("INSUFFICIENT_UNITS", f"Only {avail_inf} infantry in space, tried to land {req_inf}.")
        seen_planets: set[str] = set()
        landable = landable_planet_ids(self.state, player_id, tac.target_system)
        for land in action.landings:
            if land.planet_id in seen_planets:
                return self._fail("DUPLICATE_PLANET", f"Duplicate landing entry for planet '{land.planet_id}'.")
            seen_planets.add(land.planet_id)
            if sys.get_planet(land.planet_id) is None:
                return self._fail(
                    "INVALID_PLANET",
                    f"Planet '{land.planet_id}' not in system '{tac.target_system}'.",
                    hint=f"Planets in '{tac.target_system}': {[p.planet_id for p in sys.planets]}",
                )
            if land.infantry > 0 and land.planet_id not in landable:
                return self._fail(
                    "CUSTODIANS_UNAFFORDABLE",
                    "Landing on Mecatol Rex while the Custodians token is unclaimed requires spending 6 influence, "
                    "which you cannot pay.",
                    hint=f"Landable planets: {landable}",
                )

        tac_copy = tac.model_copy(deep=True)
        tac_copy.awaiting_landings = False
        tac_copy.planned_landings = [land.model_dump(mode="json") for land in action.landings]
        if not action.landings:
            tac_copy.parley_checked = True
            tac_copy.stage = "production"
        self._emit("TACTICAL_STATE_UPDATED", player_id, {"tactical": tac_copy.model_dump(mode="json")})
        self._advance_tactical()
        return self._ok()

    def _execute_landings(
        self, attacker: FactionId, system_id: str, landings: list[dict[str, Any]]
    ) -> None:
        sys = self.state.systems[system_id]
        tac_inv_pre = self.state.tactical
        pds_disabled_pre = bool(tac_inv_pre and tac_inv_pre.pds_disabled)
        bombard_alloc = allocate_bombardment(
            self.state,
            attacker,
            system_id,
            [str(land["planet_id"]) for land in landings if int(land["infantry"]) > 0],
            ignore_planetary_shield=pds_disabled_pre,
        )
        plasma_die_left = True
        for land in landings:
            pid = land["planet_id"]
            cnt = int(land["infantry"])
            planet = sys.get_planet(pid)
            fleet = sys.space_units.get(attacker)
            if planet is None or fleet is None or cnt <= 0:
                continue
            actual_cnt = min(cnt, fleet.count(UnitType.INFANTRY))
            if actual_cnt <= 0:
                continue

            # Mecatol Rex Custodians check (6 Influence; free for Winnu via Blood Ties!)
            if pid == "mecatol_rex" and not self.state.custodians_claimed:
                if attacker == FactionId.WINNU:
                    pay: tuple[list[str], int] | None = ([], 0)
                else:
                    pay = select_planets_for_spend(self.state, attacker, 6, "influence")
                if pay is None:
                    continue
                self._emit("CUSTODIANS_CLAIMED", attacker, {"faction": attacker.value, "spent_planets": pay[0], "spent_tg": pay[1]})
                if self._check_victory():
                    return

            defender = planet.owner
            def_inf = planet.unit_count(UnitType.INFANTRY) if defender not in (None, attacker) else 0
            def_pds = planet.unit_count(UnitType.PDS) if defender not in (None, attacker) else 0

            # Uncontested or friendly reinforcement (no enemy infantry and no enemy PDS)
            if defender in (None, attacker) or (def_inf <= 0 and def_pds <= 0):
                self._emit(
                    "UNITS_LANDED",
                    attacker,
                    {"faction": attacker.value, "system_id": system_id, "landings": [{"planet_id": pid, "infantry": actual_cnt}]},
                )
                if defender != attacker:
                    self._claim_planet(attacker, pid, previous_owner=defender)
                    if self._check_victory():
                        return
                continue

            # Contested planet! Remove attacking infantry from space into invasion force
            assert defender is not None
            self._emit(
                "UNITS_LANDED",
                attacker,
                {"faction": attacker.value, "system_id": system_id, "landings": [{"planet_id": pid, "infantry": actual_cnt, "contested": True}]},
            )
            att_inf = actual_cnt

            tac_inv = self.state.tactical
            pds_disabled = bool(tac_inv and tac_inv.pds_disabled)
            bunker_mod = -4 if (tac_inv and defender in tac_inv.bunker_factions) else 0
            att_fire_team = bool(tac_inv and attacker in tac_inv.fire_team_factions)
            def_fire_team = bool(tac_inv and defender in tac_inv.fire_team_factions)

            # 1. Bombardment (blocked by Planetary Shield / PDS unless Disable played)
            if def_inf > 0 and bombard_alloc.get(pid):
                b_rolls, b_hits = roll_bombardment(
                    self._rng,
                    self.state,
                    attacker,
                    system_id,
                    pid,
                    units=bombard_alloc[pid],
                    plasma_die=plasma_die_left,
                    ignore_planetary_shield=pds_disabled,
                    modifier=bunker_mod,
                )
                if b_rolls:
                    plasma_die_left = False
                if b_rolls:
                    self._emit(
                        "BOMBARDMENT_RESOLVED",
                        attacker,
                        {"attacker": attacker.value, "defender": defender.value, "system_id": system_id, "planet_id": pid, "rolls": b_rolls, "hits": b_hits},
                    )
                    if b_hits > 0:
                        killed = min(b_hits, def_inf)
                        self._emit("UNITS_DESTROYED", defender, {"faction": defender.value, "system_id": system_id, "planet_id": pid, "units": {UnitType.INFANTRY.value: killed}})
                        self._maybe_roll_infantry_respawn(defender, killed)
                        def_inf -= killed
                        if def_inf == 0:
                            self._try_score_action_secret(attacker, "make_an_example_of_their_world")

            # 2. Space Cannon Defense (defending PDS on target planet fire at invading infantry unless Disable or L4 Disruptors)
            l4_active = "l4_disruptors" in self.state.players[attacker].technologies
            if def_pds > 0 and att_inf > 0 and not pds_disabled and not l4_active:
                scd_rolls, scd_hits = roll_space_cannon_defense(self._rng, self.state, defender, attacker, system_id, pid)
                if scd_rolls:
                    self._emit(
                        "SPACE_CANNON_DEFENSE_FIRED",
                        defender,
                        {"defender": defender.value, "attacker": attacker.value, "system_id": system_id, "planet_id": pid, "rolls": scd_rolls, "hits": scd_hits},
                    )
                    scd_killed = min(scd_hits, att_inf)
                    att_inf = max(0, att_inf - scd_killed)
                    if scd_killed > 0:
                        self._maybe_roll_infantry_respawn(attacker, scd_killed)

            # 3. Ground Combat
            ground_winner: FactionId | None = None
            if att_inf > 0 and def_inf > 0:
                self._emit(
                    "COMBAT_STARTED",
                    attacker,
                    {"system_id": system_id, "attacker": attacker.value, "defender": defender.value, "combat_type": "ground", "planet_id": pid},
                )
                magen_skip_r1 = False
                def_pl = self.state.players[defender]
                if (
                    "magen_defense_grid" in def_pl.technologies
                    and "magen_defense_grid" not in def_pl.exhausted_technologies
                    and def_pds > 0
                    and not pds_disabled
                    and not attacker_ignores_planetary_shield(self.state, attacker, system_id)
                ):
                    self._emit(
                        "TECH_EXHAUSTED",
                        defender,
                        {"faction": defender.value, "tech_id": "magen_defense_grid", "reason": "magen_defense_grid"},
                    )
                    magen_skip_r1 = True
                tl_holder = tac_inv.tekklar_legion_faction if tac_inv is not None else None
                att_tl_mod = (1 if tl_holder == attacker else (-1 if (tl_holder == defender and attacker == FactionId.SARDAKK) else 0))
                def_tl_mod = (1 if tl_holder == defender else (-1 if (tl_holder == attacker and defender == FactionId.SARDAKK) else 0))
                rnum = 1
                while att_inf > 0 and def_inf > 0 and rnum <= 30:
                    if rnum == 1 and magen_skip_r1:
                        arolls, ahits = [], 0
                    else:
                        arolls, ahits = roll_ground_combat_side(
                            self._rng,
                            self.state,
                            attacker,
                            system_id,
                            att_inf,
                            False,
                            reroll_misses=(rnum == 1 and att_fire_team),
                            extra_mod=att_tl_mod,
                        )
                    drolls, dhits = roll_ground_combat_side(
                        self._rng,
                        self.state,
                        defender,
                        system_id,
                        def_inf,
                        True,
                        reroll_misses=(rnum == 1 and def_fire_team),
                        extra_mod=def_tl_mod,
                    )
                    # Sardakk Valkyrie Particle Weave: if opponent scored >=1 hit, produce +1 additional hit
                    orig_ahits, orig_dhits = ahits, dhits
                    if orig_dhits > 0 and "valkyrie_particle_weave" in self.state.players[attacker].technologies:
                        ahits += 1
                    if orig_ahits > 0 and "valkyrie_particle_weave" in self.state.players[defender].technologies:
                        dhits += 1
                    self._emit(
                        "COMBAT_ROUND_RESOLVED",
                        attacker,
                        {
                            "system_id": system_id,
                            "combat_type": "ground",
                            "planet_id": pid,
                            "round_num": rnum,
                            "attacker_rolls": arolls,
                            "defender_rolls": drolls,
                            "attacker_hits": ahits,
                            "defender_hits": dhits,
                        },
                    )
                    def_killed = min(ahits, def_inf)
                    att_killed = min(dhits, att_inf)
                    if def_killed > 0:
                        self._emit("UNITS_DESTROYED", defender, {"faction": defender.value, "system_id": system_id, "planet_id": pid, "units": {UnitType.INFANTRY.value: def_killed}})
                        self._maybe_roll_infantry_respawn(defender, def_killed)
                    if att_killed > 0:
                        self._maybe_roll_infantry_respawn(attacker, att_killed)
                    def_inf -= def_killed
                    att_inf -= att_killed
                    rnum += 1

                ground_winner = attacker if att_inf > 0 and def_inf == 0 else (defender if def_inf > 0 else None)
                self._emit("COMBAT_ENDED", ground_winner, {"system_id": system_id, "combat_type": "ground", "planet_id": pid, "winner": ground_winner.value if ground_winner else None})
                if ground_winner is not None:
                    loser = defender if ground_winner == attacker else attacker
                    max_vp = max(pl.vp for pl in self.state.players.values())
                    if self.state.players[loser].vp == max_vp and max_vp > 0:
                        self._try_score_action_secret(ground_winner, "spark_a_rebellion")
                    if ground_winner == defender and "dacxive_animators" in self.state.players[defender].technologies:
                        self._emit("INFANTRY_PLACED", defender, {"planet_id": pid, "count": 1, "reason": "dacxive_animators"})

            if att_inf > 0 and def_inf == 0:
                self._claim_planet(attacker, pid, previous_owner=defender, set_infantry=att_inf)
                if ground_winner == attacker and "dacxive_animators" in self.state.players[attacker].technologies:
                    self._emit("INFANTRY_PLACED", attacker, {"planet_id": pid, "count": 1, "reason": "dacxive_animators"})
                if self._check_victory():
                    return

    def _handle_produce_units(self, player_id: FactionId, action: ProduceUnitsAction) -> StepResult:
        tac = self.state.tactical
        assert tac is not None
        ok, err = self._validate_and_execute_production(
            player_id, tac.target_system, action.builds, action.spend_planets, action.spend_trade_goods
        )
        if not ok:
            assert err is not None
            return self._fail(err[0], err[1])

        tac_copy = tac.model_copy(deep=True)
        tac_copy.awaiting_production = False
        tac_copy.stage = "done"
        self._emit("TACTICAL_STATE_UPDATED", player_id, {"tactical": tac_copy.model_dump(mode="json")})
        self._advance_tactical()
        return self._ok()

    def _validate_and_execute_production(
        self,
        faction: FactionId,
        system_id: str,
        builds: list[UnitBuild],
        spend_planets: list[str],
        spend_tg: int,
        *,
        dry_run: bool = False,
        arriving_space_units: dict[UnitType, int] | None = None,
    ) -> tuple[bool, tuple[str, str] | None]:
        """Validate (and unless `dry_run`, execute) production.

        `arriving_space_units` lets the macro `tactical_action` validate builds up-front against the
        fleet that will be in the system after its planned movement.
        """
        if not builds:
            return True, None
        sys = self.state.systems[system_id]
        arriving = {u: c for u, c in (arriving_space_units or {}).items() if c != 0}
        techs = set(self.state.players[faction].technologies)
        is_blockaded = any(
            other != faction and fl.total_ships() > 0 for other, fl in sys.space_units.items()
        )

        total_units_all: dict[UnitType, int] = {}
        built_per_planet: dict[str, int] = {}
        new_nf_ships = 0
        new_any_ships = 0
        pl_prod = self.state.players[faction]
        htp_ready = (
            "hegemonic_trade_policy" in techs
            and "hegemonic_trade_policy" not in pl_prod.exhausted_technologies
        )
        htp_swapped_planet: str | None = None
        htp_used = False
        prod_bonus = space_dock_production_bonus(techs)
        for b in builds:
            is_magmus = (
                b.planet_id == system_id
                and sys.anomaly == AnomalyType.SUPERNOVA
                and "magmus_reactor" in techs
                and (sys.has_ships(faction) or any(c > 0 for u, c in arriving.items() if u in SHIP_TYPES))
            )
            if is_magmus:
                prod_cap = 5
            else:
                planet = sys.get_planet(b.planet_id)
                if planet is None or planet.owner != faction or planet.unit_count(UnitType.SPACE_DOCK) <= 0:
                    return False, ("NO_SPACE_DOCK", f"Planet '{b.planet_id}' has no friendly Space Dock in '{system_id}'.")
                prod_cap = planet.resources + prod_bonus
                built_here_pre = sum(c for c in b.units.values() if c > 0)
                if built_per_planet.get(b.planet_id, 0) + built_here_pre > prod_cap and htp_ready and planet.influence > planet.resources:
                    if htp_swapped_planet is None or htp_swapped_planet == planet.planet_id:
                        htp_swapped_planet = planet.planet_id
                        htp_used = True
                        prod_cap = planet.influence + prod_bonus
            built_here = sum(c for c in b.units.values() if c > 0)
            built_per_planet[b.planet_id] = built_per_planet.get(b.planet_id, 0) + built_here
            if built_per_planet[b.planet_id] > prod_cap:
                return False, (
                    "PRODUCTION_LIMIT_EXCEEDED",
                    f"Space Dock on '{b.planet_id}' max production is {prod_cap}, tried {built_per_planet[b.planet_id]}.",
                )
            for utype, cnt in b.units.items():
                if cnt <= 0:
                    continue
                if utype in (UnitType.PDS, UnitType.SPACE_DOCK):
                    return False, ("INVALID_UNIT", f"Cannot produce structure '{utype.value}' at Space Dock (use Construction).")
                if is_magmus and utype == UnitType.INFANTRY:
                    return False, ("INVALID_UNIT", "Cannot produce Infantry in an empty Supernova.")
                if utype == UnitType.WAR_SUN and not can_produce_war_sun(faction, techs, self.state.ruleset):
                    return False, ("INVALID_UNIT", "Cannot produce War Sun without War Sun technology (or being Muaat in lite-3+).")
                total_units_all[utype] = total_units_all.get(utype, 0) + cnt
                if utype in SHIP_TYPES:
                    new_any_ships += cnt
                if utype in NON_FIGHTER_SHIPS:
                    new_nf_ships += cnt

        if is_blockaded and new_any_ships > 0:
            return False, (
                "SPACE_DOCK_BLOCKADED",
                f"Space Dock in '{system_id}' is blockaded by enemy ships; only Infantry can be produced.",
            )

        for utype, cnt in total_units_all.items():
            spec = get_unit_spec(utype, faction, techs, ruleset=self.state.ruleset)
            if spec.plastic_limit is not None:
                on_board = count_player_plastic(self.state, faction, utype)
                if on_board + cnt > spec.plastic_limit:
                    return False, (
                        "PLASTIC_LIMIT_EXCEEDED",
                        f"Plastic limit for {utype.value} is {spec.plastic_limit} (have {on_board}, tried +{cnt}).",
                    )

        existing_fl = sys.space_units.get(faction)
        existing_nf = existing_fl.total_non_fighter_ships() if existing_fl else 0
        existing_nf += sum(c for u, c in arriving.items() if u in NON_FIGHTER_SHIPS)
        existing_excess_f = 0
        if "fighter_ii" in techs:
            # Unsupported Fighter IIs already in space count against Fleet Pool (taking into account new ship capacity)
            ex_units: dict[UnitType, int] = dict(existing_fl.units) if existing_fl else {}
            for u, c in arriving.items():
                ex_units[u] = ex_units.get(u, 0) + c
            for u, c in total_units_all.items():
                if u in SHIP_TYPES:
                    ex_units[u] = ex_units.get(u, 0) + c
            cap_after = sum(
                get_unit_spec(u, faction, techs, ruleset=self.state.ruleset).capacity * c
                for u, c in ex_units.items()
                if u in SHIP_TYPES and c > 0
            )
            dock_sup = sum(3 for p in sys.planets if p.owner == faction and p.unit_count(UnitType.SPACE_DOCK) > 0)
            cap_for_f = max(0, cap_after - ex_units.get(UnitType.INFANTRY, 0))
            existing_excess_f = max(0, ex_units.get(UnitType.FIGHTER, 0) - dock_sup - cap_for_f)
        if new_nf_ships > 0 and existing_nf + new_nf_ships + existing_excess_f > self._fleet_supply_limit(faction):
            return False, (
                "EXCEEDS_FLEET_SUPPLY",
                f"Producing {new_nf_ships} non-fighter ships exceeds fleet supply {self._fleet_supply_limit(faction)}.",
            )

        # Capacity: produced fighters go to space and must fit (docks + ship capacity, incl. new ships)
        produced_space = {u: c for u, c in total_units_all.items() if u != UnitType.INFANTRY}
        if produced_space.get(UnitType.FIGHTER, 0) > 0:
            before = space_capacity_overflow(self.state, faction, system_id, arriving)
            after_units = dict(arriving)
            for u, c in produced_space.items():
                after_units[u] = after_units.get(u, 0) + c
            after = space_capacity_overflow(self.state, faction, system_id, after_units)
            if after > max(0, before):
                room = produced_space[UnitType.FIGHTER] - (after - max(0, before))
                return False, (
                    "INSUFFICIENT_CAPACITY",
                    f"Producing {produced_space[UnitType.FIGHTER]} fighter(s) in '{system_id}' exceeds capacity "
                    f"(room for {max(0, room)} incl. capacity of ships built now). Extra fighters would be destroyed.",
                )

        reg_conscription = any(law.agenda_id == "regulated_conscription" for law in self.state.active_laws)
        cost = production_cost(
            total_units_all,
            faction,
            techs,
            regulated_conscription=reg_conscription,
            ruleset=self.state.ruleset,
        )
        if cost > 0:
            if not spend_planets and spend_tg == 0:
                auto_pay = select_planets_for_spend(self.state, faction, cost, "resources", swapped_planet=htp_swapped_planet)
                if auto_pay is None and htp_ready and htp_swapped_planet is None:
                    best_htp = max(
                        (p for p in controlled_planets(self.state, faction) if not p.exhausted and p.influence > p.resources),
                        key=lambda p: (p.influence - p.resources, p.planet_id),
                        default=None,
                    )
                    if best_htp is not None:
                        auto_pay = select_planets_for_spend(self.state, faction, cost, "resources", swapped_planet=best_htp.planet_id)
                        if auto_pay is not None:
                            htp_swapped_planet = best_htp.planet_id
                            htp_used = True
                if auto_pay is None:
                    return False, ("INSUFFICIENT_RESOURCES", f"Need {cost} resources to produce.")
                spend_planets, spend_tg = auto_pay
            else:
                ok, msg = validate_spend(self.state, faction, spend_planets, spend_tg, cost, "resources", swapped_planet=htp_swapped_planet)
                if not ok and htp_ready and htp_swapped_planet is None:
                    best_htp = max(
                        (
                            p
                            for pid in spend_planets
                            if (found := self.state.find_planet(pid)) is not None
                            and (p := found[1]).owner == faction
                            and not p.exhausted
                            and p.influence > p.resources
                        ),
                        key=lambda p: (p.influence - p.resources, p.planet_id),
                        default=None,
                    )
                    if best_htp is not None:
                        ok, msg = validate_spend(self.state, faction, spend_planets, spend_tg, cost, "resources", swapped_planet=best_htp.planet_id)
                        if ok:
                            htp_swapped_planet = best_htp.planet_id
                            htp_used = True
                if not ok:
                    return False, ("INSUFFICIENT_RESOURCES", msg)
        else:
            # Free production (e.g., Sarween Tools): ignore any supplied spend to prevent negative TG / invalid exhaust
            spend_planets = []
            spend_tg = 0

        if dry_run:
            return True, None

        if htp_used:
            self._emit("TECH_EXHAUSTED", faction, {"faction": faction.value, "tech_id": "hegemonic_trade_policy", "planet_id": htp_swapped_planet})

        first = True
        for b in builds:
            clean_u = {u.value: c for u, c in b.units.items() if c > 0}
            if not clean_u:
                continue
            self._emit(
                "UNITS_PRODUCED",
                faction,
                {
                    "faction": faction.value,
                    "system_id": system_id,
                    "planet_id": b.planet_id,
                    "units": clean_u,
                    "spent_planets": spend_planets if first else [],
                    "spent_tg": spend_tg if first else 0,
                },
            )
            first = False
        self._enforce_capacity(system_id, faction)
        return True, None

    # ------------------------------------------------------------------
    # Action Phase: Strategic Actions (All 8 Cards + Secondaries)
    # ------------------------------------------------------------------

    def _eligible_techs(self, faction: FactionId) -> list[str]:
        pl = self.state.players[faction]
        owned = set(pl.technologies)
        specs = available_tech_specialties(self.state, faction)
        rs = get_ruleset(self.state.ruleset, require_implemented=False)
        ignore_ws = self._ignore_war_sun_prereqs()
        return [
            tid
            for tid in rs.technologies
            if can_research_tech(
                tid,
                owned,
                specs,
                ignore_one_non_upgrade_prereq=(faction == FactionId.JOL_NAR),
                faction=faction,
                ruleset=self.state.ruleset,
                ignore_war_sun_prereqs=ignore_ws,
            )
        ]

    def _handle_strategic_action(self, player_id: FactionId, action: StrategicAction) -> StepResult:
        pl = self.state.players[player_id]
        card = action.card_id
        if card not in pl.strategy_cards:
            unex = [c.value for c in pl.strategy_cards if c not in pl.exhausted_strategy_cards]
            hint = (
                f"Your unexhausted strategy cards: {unex}"
                if unex
                else "You have no unexhausted strategy cards; call activate_system, play_component, or pass_turn."
            )
            return self._fail("CARD_NOT_OWNED", f"You do not hold strategy card '{card.value}'.", hint=hint)
        if card in pl.exhausted_strategy_cards:
            unex = [c.value for c in pl.strategy_cards if c not in pl.exhausted_strategy_cards]
            hint = (
                f"Your unexhausted strategy cards: {unex}"
                if unex
                else "All your strategy cards are exhausted; call activate_system, play_component, or pass_turn."
            )
            return self._fail("CARD_ALREADY_EXHAUSTED", f"Strategy card '{card.value}' is already exhausted.", hint=hint)

        params = action.params
        # Validate every provided param BEFORE any state change. Omitted params fall back to a documented
        # deterministic default; provided-but-invalid params are a validation error (never silently replaced).
        plan = self._validate_strategic_params(player_id, card, params)
        self._emit("STRATEGY_CARD_EXHAUSTED", player_id, {"faction": player_id.value, "card_id": card.value})

        if card == StrategyCardId.LEADERSHIP:
            if plan["pay"] is not None:
                pay = plan["pay"]
                if pay[0]:
                    self._emit("PLANETS_EXHAUSTED", player_id, {"faction": player_id.value, "planet_ids": pay[0]})
                if pay[1]:
                    self._emit("TRADE_GOODS_CHANGED", player_id, {"faction": player_id.value, "delta": -pay[1]})
            add_t, add_s, add_f = plan["add_t"], plan["add_s"], plan["add_f"]
            max_fleet = 4 if any(law.agenda_id == "fleet_regulations" for law in self.state.active_laws) else 16
            new_fleet = min(max_fleet, pl.fleet_tokens + add_f)
            overflow = (pl.fleet_tokens + add_f) - new_fleet
            self._emit(
                "TOKENS_UPDATED",
                player_id,
                {"faction": player_id.value, "tactic": pl.tactic_tokens + add_t + overflow, "fleet": new_fleet, "strategy": pl.strategy_tokens + add_s},
            )

        elif card == StrategyCardId.DIPLOMACY:
            target_sys_id = plan["system_id"]
            if target_sys_id is not None:
                for other in self.state.players:
                    # Tokens come from reinforcements, else from a pool (LRR 20.3); none if already there (20.6).
                    if other != player_id and self._source_command_token(other, target_sys_id):
                        self._emit("COMMAND_TOKEN_PLACED", other, {"faction": other.value, "system_id": target_sys_id})
            if plan["ready_planets"]:
                self._emit("PLANETS_READIED", player_id, {"faction": player_id.value, "planet_ids": plan["ready_planets"]})
            if player_id == FactionId.XXCHA:
                self._apply_xxcha_peace_accords(player_id, plan.get("peace_accords_planet"))

        elif card == StrategyCardId.POLITICS:
            self._emit("SPEAKER_CHANGED", player_id, {"new_speaker": plan["new_speaker"]})
            self._draw_action_cards(player_id, 2)
            # Look at top 2 agendas and optionally move either/both to bottom
            agenda_order = plan["agenda_order"]
            if agenda_order is not None and len(self.state.agenda_deck) >= 2:
                deck = list(self.state.agenda_deck)
                top2 = [deck.pop(0), deck.pop(0)]
                tops: list[str] = []
                bots: list[str] = []
                for idx, item in enumerate(top2):
                    pos = agenda_order[idx] if idx < len(agenda_order) else "top"
                    if pos == "bottom":
                        bots.append(item)
                    else:
                        tops.append(item)
                self._emit("AGENDA_DECK_REORDERED", player_id, {"new_deck": tops + deck + bots})

        elif card == StrategyCardId.CONSTRUCTION:
            if plan["planet_id"] is not None:
                self._place_structure_if_legal(player_id, plan["planet_id"], plan["structure"], place_token=False)
                self._place_structure_if_legal(player_id, plan["pds_planet_id"], UnitType.PDS, place_token=False)

        elif card == StrategyCardId.TRADE:
            self._emit("TRADE_GOODS_CHANGED", player_id, {"faction": player_id.value, "delta": 3})
            self._replenish_commodities(player_id)
            if plan["free_players"]:
                self._emit("FREE_TRADE_GRANTED", player_id, {"factions": plan["free_players"]})

        elif card == StrategyCardId.WARFARE:
            chosen_sys = plan["remove_token_system"]
            if chosen_sys:
                self._emit("COMMAND_TOKEN_REMOVED", player_id, {"faction": player_id.value, "system_id": chosen_sys})
            pools_w = plan["pools"]
            if (pools_w["tactic"], pools_w["fleet"], pools_w["strategy"]) != (pl.tactic_tokens, pl.fleet_tokens, pl.strategy_tokens):
                self._emit(
                    "TOKENS_UPDATED",
                    player_id,
                    {"faction": player_id.value, "tactic": pools_w["tactic"], "fleet": pools_w["fleet"], "strategy": pools_w["strategy"]},
                )

        elif card == StrategyCardId.TECHNOLOGY:
            chosen = plan["tech_id"]
            if chosen:
                self._research_tech_with_laws(player_id, chosen, [], 0)
            req_tech2 = plan["second_tech_id"]
            if req_tech2 and req_tech2 in self._eligible_techs(player_id):
                pay2 = self._tech_payment(player_id, req_tech2, 6)
                if pay2 is not None:
                    self._research_tech_with_laws(player_id, req_tech2, pay2[1], pay2[2], specialty_planets=pay2[0])

        elif card == StrategyCardId.IMPERIAL:
            chosen_obj = plan["objective_id"]
            if chosen_obj:
                self._auto_pay_and_score_objective(player_id, chosen_obj)
            if self._check_victory():
                return self._ok()
            mec_planet = self.state.systems["18_mecatol"].planets[0]
            if mec_planet.owner == player_id:
                self._emit("VP_CHANGED", player_id, {"faction": player_id.value, "delta": 1, "reason": "imperial_mecatol"})
                if self._check_victory():
                    return self._ok()
            elif self._total_secrets_count(player_id) < 3 and self.state.secret_objective_deck:
                self._emit("SECRET_OBJECTIVE_DRAWN", player_id, {"faction": player_id.value, "objective_id": self.state.secret_objective_deck[0]})

        order = self._clockwise_from(self._factions_by_seat(), player_id)[1:]
        queue: list[dict[str, Any]] = []
        for other in order:
            if self._can_use_secondary(other, card, active_player=player_id):
                queue.append({"player_id": other.value, "card_id": card.value, "active_player": player_id.value})

        if queue:
            self._emit("SECONDARY_QUEUE_SET", player_id, {"queue": queue})
        else:
            self._finish_action_in_turn(player_id)
            if card == StrategyCardId.TRADE:
                self._maybe_open_trade_negotiation()
        return self._ok()

    def _validate_strategic_params(
        self, player_id: FactionId, card: StrategyCardId, params: dict[str, Any]
    ) -> dict[str, Any]:
        """Parse & validate strategy-card primary params with NO state change. Raises ParamError.

        Returns the resolved plan (explicit choices, or deterministic defaults for omitted params).
        """
        plan: dict[str, Any] = {}
        if card == StrategyCardId.LEADERSHIP:
            extra = _param_int(params, "extra_tokens", minimum=0) or 0
            plan["pay"] = None
            if extra > 0:
                pay = select_planets_for_spend(self.state, player_id, extra * 3, "influence")
                if pay is None:
                    raise ParamError(
                        "INSUFFICIENT_INFLUENCE",
                        f"extra_tokens={extra} needs {extra * 3} influence; you have {ready_influence(self.state, player_id) + self.state.players[player_id].trade_goods}.",
                    )
                plan["pay"] = pay
            room = self._command_token_room(player_id)
            if extra > 0 and 3 + extra > room:
                raise ParamError(
                    "COMMAND_TOKEN_LIMIT",
                    f"You can gain at most {room} more command token(s) (16-token limit, LRR 20); "
                    f"cannot buy extra_tokens={extra}.",
                )
            gain = min(3 + extra, room)
            t_in = _param_int(params, "add_tactic", minimum=0)
            s_in = _param_int(params, "add_strategy", minimum=0)
            if t_in is None and s_in is None:
                add_s = min(1, gain)
                add_t = gain - add_s
            elif t_in is None:
                assert s_in is not None
                add_s = s_in
                add_t = gain - add_s
            elif s_in is None:
                add_t = t_in
                add_s = min(1, gain - add_t)
            else:
                add_t, add_s = t_in, s_in
            add_f = gain - add_t - add_s
            if add_t < 0 or add_s < 0 or add_f < 0:
                raise ParamError(
                    "INVALID_PARAMS",
                    f"Leadership gives {gain} tokens; add_tactic={add_t} + add_strategy={add_s} exceeds it.",
                    hint="add_tactic + add_strategy <= 3 + extra_tokens (the rest goes to the fleet pool).",
                )
            plan.update(add_t=add_t, add_s=add_s, add_f=add_f)

        elif card == StrategyCardId.DIPLOMACY:
            valid_sys = sorted(
                sid
                for sid, sys_ in self.state.systems.items()
                if sid != "18_mecatol" and any(p.owner == player_id for p in sys_.planets)
            )
            plan["system_id"] = _param_choice(params, "system_id", valid_sys, "Diplomacy system (must contain a planet you control, not Mecatol Rex)")
            exhausted_mine = [p.planet_id for p in controlled_planets(self.state, player_id) if p.exhausted]
            req_ready = _param_str_list(params, "ready_planets")
            if req_ready:
                bad = [pid for pid in req_ready if pid not in exhausted_mine]
                if bad or len(req_ready) > 2 or len(set(req_ready)) != len(req_ready):
                    raise ParamError(
                        "INVALID_PARAMS",
                        f"ready_planets must be up to 2 distinct exhausted planets you control; invalid: {bad or req_ready}.",
                        hint=f"Your exhausted planets: {exhausted_mine}",
                    )
                plan["ready_planets"] = req_ready
            else:
                exhausted_mine.sort(
                    key=lambda pid: (self.state.find_planet(pid)[1].resources + self.state.find_planet(pid)[1].influence),  # type: ignore[index]
                    reverse=True,
                )
                plan["ready_planets"] = exhausted_mine[:2]
            plan["peace_accords_planet"] = self._peace_accords_choice(player_id, params)

        elif card == StrategyCardId.POLITICS:
            other_factions = [f for f in self._factions_by_seat() if f != self.state.speaker]
            req_speaker = _param_choice(params, "new_speaker", [f.value for f in other_factions], "new speaker")
            if req_speaker is not None:
                plan["new_speaker"] = req_speaker
            else:
                plan["new_speaker"] = (player_id if player_id in other_factions else other_factions[0]).value
            order = _param_str_list(params, "agenda_order")
            if order is not None and (len(order) > 2 or any(o not in ("top", "bottom") for o in order)):
                raise ParamError("INVALID_PARAMS", f"agenda_order must be up to 2 of 'top'/'bottom', got {order}.")
            plan["agenda_order"] = order

        elif card == StrategyCardId.CONSTRUCTION:
            mine = controlled_planets(self.state, player_id)
            mine_ids = [p.planet_id for p in mine]
            req_pid = _param_choice(params, "planet_id", mine_ids, "planet (must be controlled by you)")
            req_struct = _param_choice(params, "structure", [UnitType.SPACE_DOCK.value, UnitType.PDS.value], "structure")
            req_pds = _param_choice(params, "pds_planet_id", mine_ids, "planet (must be controlled by you)")
            utype = UnitType.PDS if req_struct == UnitType.PDS.value else UnitType.SPACE_DOCK
            if req_pid is not None and not self._can_place_structure(player_id, req_pid, utype):
                legal_p = [pid_c for pid_c in mine_ids if self._can_place_structure(player_id, pid_c, utype)]
                other_utype = UnitType.PDS if utype == UnitType.SPACE_DOCK else UnitType.SPACE_DOCK
                other_legal = [pid_c for pid_c in mine_ids if self._can_place_structure(player_id, pid_c, other_utype)]
                extra_msg = f" Legal planets for {utype.value}: {legal_p}." if legal_p else " Try the other structure type."
                if legal_p:
                    struct_hint = f"Legal planets for {utype.value}: {legal_p}; for {other_utype.value}: {other_legal}."
                elif other_legal:
                    struct_hint = f"No planets can take {utype.value}; use extra='{other_utype.value}' with target from {other_legal}."
                else:
                    struct_hint = "Structure limits reached on all your planets; omit target/extra to exhaust Construction."
                raise ParamError(
                    "INVALID_STRUCTURE_PLACEMENT",
                    f"Cannot place {utype.value} on '{req_pid}' (one Space Dock / two PDS per planet, plastic limits).{extra_msg}",
                    hint=struct_hint,
                )
            target_pid = req_pid if req_pid is not None else (mine_ids[0] if mine_ids else None)
            pds_pid = req_pds if req_pds is not None else target_pid
            if req_pds is not None:
                # Simulate the first placement for the PDS-per-planet / plastic limit check
                extra_pds = 1 if (utype == UnitType.PDS and req_pds == target_pid) else 0
                found = self.state.find_planet(req_pds)
                assert found is not None
                spec = get_unit_spec(UnitType.PDS, player_id, set(self.state.players[player_id].technologies))
                plastic_ok = spec.plastic_limit is None or (
                    count_player_plastic(self.state, player_id, UnitType.PDS) + (1 if utype == UnitType.PDS else 0) < spec.plastic_limit
                )
                if found[1].unit_count(UnitType.PDS) + extra_pds >= 2 or not plastic_ok:
                    legal_pds = (
                        [
                            pid_c
                            for pid_c in mine_ids
                            if (self.state.find_planet(pid_c)[1].unit_count(UnitType.PDS) + (1 if (utype == UnitType.PDS and pid_c == target_pid) else 0)) < 2  # type: ignore[index]
                        ]
                        if plastic_ok
                        else []
                    )
                    pds_hint = f"Legal planets for pds_planet: {legal_pds}" if legal_pds else "Omit pds_planet."
                    raise ParamError(
                        "INVALID_STRUCTURE_PLACEMENT",
                        f"Cannot place the extra PDS on '{req_pds}'.",
                        hint=pds_hint,
                    )
            plan.update(planet_id=target_pid, structure=utype, pds_planet_id=pds_pid)

        elif card == StrategyCardId.TRADE:
            valid_f = [f.value for f in self._factions_by_seat() if f != player_id]
            req_free = _param_str_list(params, "free_players") or []
            bad = [f for f in req_free if f not in valid_f]
            if bad:
                raise ParamError("INVALID_PARAMS", f"Invalid free_players {bad}.", hint=f"Valid: {valid_f}")
            plan["free_players"] = sorted(set(req_free), key=req_free.index)

        elif card == StrategyCardId.WARFARE:
            token_systems = [sid for sid, sys_ in self.state.systems.items() if player_id in sys_.command_tokens]
            req_sys = _param_choice(params, "remove_token_system", token_systems, "system (must hold your command token)")
            plan["remove_token_system"] = req_sys if req_sys is not None else (token_systems[0] if token_systems else None)
            # LRR 99.1: the removed token goes to a pool of the player's choice; 99.2: then redistribute freely.
            pl_w = self.state.players[player_id]
            gain_pool = _param_choice(params, "gain_pool", ["tactic", "fleet", "strategy"], "command pool") or "tactic"
            pools = {"tactic": pl_w.tactic_tokens, "fleet": pl_w.fleet_tokens, "strategy": pl_w.strategy_tokens}
            if plan["remove_token_system"] is not None:
                pools[gain_pool] += 1
            redis = params.get("redistribute")
            if redis is not None and redis != {}:
                if not isinstance(redis, dict) or set(redis) - set(pools):
                    raise ParamError(
                        "INVALID_PARAMS",
                        "Param 'redistribute' must be an object {tactic, fleet, strategy} of non-negative integers.",
                    )
                new_pools = {k: (_param_int(redis, k, minimum=0) if k in redis else pools[k]) for k in pools}
                new_pools_i = {k: int(v) for k, v in new_pools.items() if v is not None}
                if sum(new_pools_i.values()) != sum(pools.values()):
                    raise ParamError(
                        "INVALID_PARAMS",
                        f"Redistribution must keep the total of {sum(pools.values())} command tokens.",
                        hint=f"Current pools after gaining the token: {pools}",
                    )
                max_fleet_w = 4 if any(law.agenda_id == "fleet_regulations" for law in self.state.active_laws) else 16
                if new_pools_i["fleet"] > max_fleet_w:
                    raise ParamError("FLEET_REGULATIONS", f"Fleet pool cannot exceed {max_fleet_w} tokens (Fleet Regulations).")
                biggest = max(
                    (s_.space_units[player_id].total_non_fighter_ships() for s_ in self.state.systems.values() if player_id in s_.space_units),
                    default=0,
                )
                if new_pools_i["fleet"] < biggest:
                    raise ParamError(
                        "INVALID_PARAMS",
                        f"Fleet pool {new_pools_i['fleet']} would be below your largest fleet ({biggest} non-fighter ships).",
                    )
                pools = new_pools_i
            plan["pools"] = pools

        elif card == StrategyCardId.TECHNOLOGY:
            eligible = self._eligible_techs(player_id)
            req_tech = _param_choice(params, "tech_id", eligible, "technology (not eligible / prerequisites unmet)")
            chosen = req_tech if req_tech is not None else (eligible[0] if eligible else None)
            plan["tech_id"] = chosen
            req2 = _param_str(params, "second_tech_id")
            if req2 is not None:
                owned_after = set(self.state.players[player_id].technologies) | ({chosen} if chosen else set())
                specs = available_tech_specialties(self.state, player_id)
                rs_techs = get_ruleset(self.state.ruleset, require_implemented=False).technologies
                if req2 == chosen or req2 not in rs_techs or not can_research_tech(
                    req2,
                    owned_after,
                    specs,
                    ignore_one_non_upgrade_prereq=(player_id == FactionId.JOL_NAR),
                    faction=player_id,
                    ruleset=self.state.ruleset,
                    ignore_war_sun_prereqs=self._ignore_war_sun_prereqs(),
                ):
                    raise ParamError("INVALID_PARAMS", f"second_tech_id '{req2}' is not researchable after '{chosen}'.")
                if select_planets_for_spend(self.state, player_id, 6, "resources") is None:
                    raise ParamError("INSUFFICIENT_RESOURCES", "second_tech_id costs 6 resources.")
                # (the exact specialty-planet / payment split is recomputed after the first tech resolves)
            plan["second_tech_id"] = req2

        elif card == StrategyCardId.IMPERIAL:
            scorable = [oid for oid in self.state.revealed_public_objectives if can_score_objective(self.state, player_id, oid)]
            req_obj = _param_choice(params, "objective_id", scorable, "objective (not scorable by you now)")
            plan["objective_id"] = req_obj if req_obj is not None else (scorable[0] if scorable else None)
        return plan

    def _has_acquiescence_for(self, faction: FactionId, active_player: FactionId | None) -> bool:
        return (
            active_player == FactionId.WINNU
            and faction != FactionId.WINNU
            and f"{FactionId.WINNU.value}:{PromissoryNoteType.ACQUIESCENCE.value}"
            in self.state.players[faction].promissory_notes_held
        )

    def _can_use_secondary(
        self, faction: FactionId, card: StrategyCardId, *, active_player: FactionId | None = None
    ) -> bool:
        pl = self.state.players[faction]
        has_acq = self._has_acquiescence_for(faction, active_player)
        if card == StrategyCardId.LEADERSHIP:
            tg_val = 2 if "mirror_computing" in pl.technologies else 1
            return (ready_influence(self.state, faction) + pl.trade_goods * tg_val) >= 3 and self._command_token_room(faction) > 0
        if card == StrategyCardId.TRADE:
            is_free = pl.free_trade_secondary or faction == FactionId.HACAN or has_acq
            max_comm = FACTIONS[faction].commodities
            return (is_free or pl.strategy_tokens >= 1) and pl.commodities < max_comm
        if pl.strategy_tokens < 1 and not has_acq:
            return False
        if card == StrategyCardId.DIPLOMACY:
            return any(p.exhausted for p in controlled_planets(self.state, faction)) or faction == FactionId.XXCHA
        if card == StrategyCardId.POLITICS:
            return len(self.state.action_card_deck) + len(self.state.action_card_discard) > 0
        if card == StrategyCardId.CONSTRUCTION:
            return any(
                self._can_place_structure(faction, p.planet_id, UnitType.PDS)
                or self._can_place_structure(faction, p.planet_id, UnitType.SPACE_DOCK)
                for p in controlled_planets(self.state, faction)
            )
        if card == StrategyCardId.WARFARE:
            home_id = FACTIONS[faction].home_system_id
            home_sys = self.state.systems[home_id]
            has_dock = any(p.owner == faction and p.unit_count(UnitType.SPACE_DOCK) > 0 for p in home_sys.planets)
            sarween = 1 if "sarween_tools" in pl.technologies else 0
            return has_dock and (ready_resources(self.state, faction) + pl.trade_goods + sarween) >= 1
        if card == StrategyCardId.TECHNOLOGY:
            elig = self._eligible_techs(faction)
            if not elig:
                return False
            cost = 0 if faction == FactionId.JOL_NAR else 4
            return any(self._tech_payment(faction, tid, cost) is not None for tid in elig)
        if card == StrategyCardId.IMPERIAL:
            return self._total_secrets_count(faction) < 3 and len(self.state.secret_objective_deck) > 0
        return False

    def _prune_secondary_queue(self) -> None:
        """Skip queued secondaries that became unusable since the queue was built (e.g. the secret objective or
        action card deck ran out): they are declined automatically, at no cost, instead of being offered."""
        while self.state.secondary_queue and self.state.phase == Phase.ACTION:
            entry = self.state.secondary_queue[0]
            fid = FactionId(entry["player_id"])
            card = StrategyCardId(entry["card_id"])
            act_f = FactionId(entry["active_player"]) if entry.get("active_player") else None
            if self._can_use_secondary(fid, card, active_player=act_f):
                return
            self._emit(
                "SECONDARY_RESOLVED",
                fid,
                {"faction": fid.value, "card_id": card.value, "accepted": False, "spend_strategy_token": False, "auto_skipped": True},
            )

    def _handle_resolve_secondary(self, player_id: FactionId, action: ResolveSecondaryAction) -> StepResult:
        entry = self.state.secondary_queue[0]
        card = StrategyCardId(entry["card_id"])
        if action.card_id != card:
            return self._fail("WRONG_CARD", f"Expected secondary for '{card.value}', got '{action.card_id.value}'.")

        pl = self.state.players[player_id]
        active_sc_player = FactionId(entry["active_player"]) if entry.get("active_player") else None
        if action.accept and not self._can_use_secondary(player_id, card, active_player=active_sc_player):
            # Eligibility is re-checked at resolution: never charge a token for a no-op secondary.
            return self._fail(
                "SECONDARY_NOT_AVAILABLE",
                f"The {card.value} secondary would have no effect for you now (e.g. empty deck / nothing to gain).",
                hint="Decline it (accept=false).",
            )
        if not action.accept:
            self._emit("SECONDARY_RESOLVED", player_id, {"faction": player_id.value, "card_id": card.value, "accepted": False, "spend_strategy_token": False})
            self._prune_secondary_queue()
            if not self.state.secondary_queue:
                active_f = FactionId(entry["active_player"])
                self._finish_action_in_turn(active_f)
                if card == StrategyCardId.TRADE:
                    self._maybe_open_trade_negotiation()
            return self._ok()

        params = action.params
        if card == StrategyCardId.LEADERSHIP:
            tokens_in = _param_int(params, "tokens", minimum=1)
            add_f_in = _param_int(params, "add_fleet", minimum=0) or 0
            add_s_in = _param_int(params, "add_strategy", minimum=0) or 0
            add_t_in = _param_int(params, "add_tactic", minimum=0)
            if tokens_in is None:
                tokens_in = (add_t_in or 0) + add_f_in + add_s_in or 1
            tokens_bought = tokens_in
            # Tokens may go to any pool (default: tactic); add_* must not exceed the tokens bought.
            add_t_sec = tokens_bought - add_f_in - add_s_in if add_t_in is None else add_t_in
            if add_t_sec < 0 or add_t_sec + add_f_in + add_s_in != tokens_bought:
                return self._fail(
                    "INVALID_PARAMS",
                    f"add_tactic + add_fleet + add_strategy must equal tokens ({tokens_bought}).",
                )
            room = self._command_token_room(player_id)
            if tokens_bought > room:
                return self._fail(
                    "COMMAND_TOKEN_LIMIT",
                    f"You can gain at most {room} more command token(s) (16-token limit, LRR 20).",
                )
            max_fleet_l = 4 if any(law.agenda_id == "fleet_regulations" for law in self.state.active_laws) else 16
            if pl.fleet_tokens + add_f_in > max_fleet_l:
                return self._fail("FLEET_REGULATIONS_VIOLATION", f"Fleet pool cannot exceed {max_fleet_l}.")
            cost = tokens_bought * 3
            pay = select_planets_for_spend(self.state, player_id, cost, "influence")
            if pay is None:
                return self._fail("INSUFFICIENT_INFLUENCE", f"Need {cost} influence for {tokens_bought} token(s).")
            self._emit("SECONDARY_RESOLVED", player_id, {"faction": player_id.value, "card_id": card.value, "accepted": True, "spend_strategy_token": False})
            if pay[0]:
                self._emit("PLANETS_EXHAUSTED", player_id, {"faction": player_id.value, "planet_ids": pay[0]})
            if pay[1]:
                self._emit("TRADE_GOODS_CHANGED", player_id, {"faction": player_id.value, "delta": -pay[1]})
            self._emit("TOKENS_UPDATED", player_id, {"faction": player_id.value, "tactic": pl.tactic_tokens + add_t_sec, "fleet": pl.fleet_tokens + add_f_in, "strategy": pl.strategy_tokens + add_s_in})

        elif card == StrategyCardId.TRADE:
            is_free = pl.free_trade_secondary or player_id == FactionId.HACAN
            use_acq = (not is_free) and self._has_acquiescence_for(player_id, active_sc_player)
            spend_tok = not (is_free or use_acq)
            if spend_tok and pl.strategy_tokens < 1:
                return self._fail("INSUFFICIENT_TOKENS", "No strategy token for Trade secondary.")
            if use_acq:
                self._emit(
                    "PROMISSORY_NOTE_RETURNED",
                    player_id,
                    {"note": f"{FactionId.WINNU.value}:{PromissoryNoteType.ACQUIESCENCE.value}", "holder": player_id.value, "issuer": FactionId.WINNU.value},
                )
            self._emit("SECONDARY_RESOLVED", player_id, {"faction": player_id.value, "card_id": card.value, "accepted": True, "spend_strategy_token": spend_tok})
            self._replenish_commodities(player_id)

        else:
            use_acq = self._has_acquiescence_for(player_id, active_sc_player)
            spend_tok = not use_acq
            if spend_tok and pl.strategy_tokens < 1:
                return self._fail("INSUFFICIENT_TOKENS", f"No strategy token for {card.value} secondary.")

            if card == StrategyCardId.TECHNOLOGY:
                eligible = self._eligible_techs(player_id)
                req_t = _param_choice(params, "tech_id", eligible, "technology (not eligible / prerequisites unmet)")
                chosen = req_t if req_t is not None else (eligible[0] if eligible else None)
                if chosen is None:
                    return self._fail("NO_ELIGIBLE_TECH", "No eligible technology to research.")
                cost = 0 if player_id == FactionId.JOL_NAR else 4
                tpay = self._tech_payment(player_id, chosen, cost)
                if tpay is None:
                    return self._fail(
                        "INSUFFICIENT_RESOURCES",
                        f"Need {cost} resources for Technology secondary (tech-specialty planets exhausted to skip "
                        "prerequisites cannot also be spent).",
                    )
                if use_acq:
                    self._emit("PROMISSORY_NOTE_RETURNED", player_id, {"note": f"{FactionId.WINNU.value}:{PromissoryNoteType.ACQUIESCENCE.value}", "holder": player_id.value, "issuer": FactionId.WINNU.value})
                self._emit("SECONDARY_RESOLVED", player_id, {"faction": player_id.value, "card_id": card.value, "accepted": True, "spend_strategy_token": spend_tok})
                self._research_tech_with_laws(player_id, chosen, tpay[1], tpay[2], specialty_planets=tpay[0])

            elif card == StrategyCardId.DIPLOMACY:
                exhausted = [p.planet_id for p in controlled_planets(self.state, player_id) if p.exhausted]
                req_in = _param_str_list(params, "ready_planets")
                if req_in:
                    bad = [pid for pid in req_in if pid not in exhausted]
                    if bad or len(req_in) > 2 or len(set(req_in)) != len(req_in):
                        return self._fail(
                            "INVALID_PARAMS",
                            f"ready_planets must be up to 2 distinct exhausted planets you control; invalid: {bad or req_in}.",
                            hint=f"Your exhausted planets: {exhausted}",
                        )
                req_r = req_in or exhausted[:2]
                pa_planet = self._peace_accords_choice(player_id, params)
                if use_acq:
                    self._emit("PROMISSORY_NOTE_RETURNED", player_id, {"note": f"{FactionId.WINNU.value}:{PromissoryNoteType.ACQUIESCENCE.value}", "holder": player_id.value, "issuer": FactionId.WINNU.value})
                self._emit("SECONDARY_RESOLVED", player_id, {"faction": player_id.value, "card_id": card.value, "accepted": True, "spend_strategy_token": spend_tok})
                if req_r:
                    self._emit("PLANETS_READIED", player_id, {"faction": player_id.value, "planet_ids": req_r})
                if player_id == FactionId.XXCHA:
                    self._apply_xxcha_peace_accords(player_id, pa_planet)

            elif card == StrategyCardId.POLITICS:
                if use_acq:
                    self._emit("PROMISSORY_NOTE_RETURNED", player_id, {"note": f"{FactionId.WINNU.value}:{PromissoryNoteType.ACQUIESCENCE.value}", "holder": player_id.value, "issuer": FactionId.WINNU.value})
                self._emit("SECONDARY_RESOLVED", player_id, {"faction": player_id.value, "card_id": card.value, "accepted": True, "spend_strategy_token": spend_tok})
                self._draw_action_cards(player_id, 2)

            elif card == StrategyCardId.CONSTRUCTION:
                mine = controlled_planets(self.state, player_id)
                if not mine:
                    return self._fail("NO_PLANETS", "No controlled planets for Construction secondary.")
                req_pid = _param_choice(params, "planet_id", [p.planet_id for p in mine], "planet (must be controlled by you)")
                req_struct = _param_choice(params, "structure", [UnitType.SPACE_DOCK.value, UnitType.PDS.value], "structure")
                target_p = next((p for p in mine if p.planet_id == req_pid), mine[0])
                utype = UnitType.SPACE_DOCK if req_struct == UnitType.SPACE_DOCK.value else UnitType.PDS
                if not self._can_place_structure(player_id, target_p.planet_id, utype):
                    return self._fail(
                        "INVALID_STRUCTURE_PLACEMENT",
                        f"Cannot place {utype.value} on '{target_p.planet_id}' (limit reached).",
                    )
                if use_acq:
                    self._emit("PROMISSORY_NOTE_RETURNED", player_id, {"note": f"{FactionId.WINNU.value}:{PromissoryNoteType.ACQUIESCENCE.value}", "holder": player_id.value, "issuer": FactionId.WINNU.value})
                self._emit("SECONDARY_RESOLVED", player_id, {"faction": player_id.value, "card_id": card.value, "accepted": True, "spend_strategy_token": spend_tok})
                self._place_structure_if_legal(player_id, target_p.planet_id, utype, place_token=spend_tok)

            elif card == StrategyCardId.WARFARE:
                home_id = FACTIONS[player_id].home_system_id
                builds_raw = params.get("builds", [])
                if builds_raw is None:
                    builds_raw = []
                if not isinstance(builds_raw, list):
                    return self._fail("INVALID_BUILD_PARAMS", "Warfare secondary `builds` must be a list of {planet_id, units}.")
                try:
                    builds = [UnitBuild.model_validate(b) for b in builds_raw] if builds_raw else []
                except ValidationError as exc:
                    return self._fail("INVALID_BUILD_PARAMS", f"Invalid Warfare secondary builds: {exc}")
                if builds:
                    ok_dry, err_dry = self._validate_and_execute_production(
                        player_id, home_id, builds, action.spend_planets, action.spend_trade_goods, dry_run=True
                    )
                    if not ok_dry:
                        assert err_dry is not None
                        return self._fail(err_dry[0], err_dry[1])
                if use_acq:
                    self._emit("PROMISSORY_NOTE_RETURNED", player_id, {"note": f"{FactionId.WINNU.value}:{PromissoryNoteType.ACQUIESCENCE.value}", "holder": player_id.value, "issuer": FactionId.WINNU.value})
                self._emit("SECONDARY_RESOLVED", player_id, {"faction": player_id.value, "card_id": card.value, "accepted": True, "spend_strategy_token": spend_tok})
                if builds:
                    self._validate_and_execute_production(
                        player_id, home_id, builds, action.spend_planets, action.spend_trade_goods
                    )

            elif card == StrategyCardId.IMPERIAL:
                if use_acq:
                    self._emit("PROMISSORY_NOTE_RETURNED", player_id, {"note": f"{FactionId.WINNU.value}:{PromissoryNoteType.ACQUIESCENCE.value}", "holder": player_id.value, "issuer": FactionId.WINNU.value})
                self._emit("SECONDARY_RESOLVED", player_id, {"faction": player_id.value, "card_id": card.value, "accepted": True, "spend_strategy_token": spend_tok})
                if self._total_secrets_count(player_id) < 3 and self.state.secret_objective_deck:
                    self._emit("SECRET_OBJECTIVE_DRAWN", player_id, {"faction": player_id.value, "objective_id": self.state.secret_objective_deck[0]})

        self._prune_secondary_queue()
        if not self.state.secondary_queue:
            active_f = FactionId(entry["active_player"])
            self._finish_action_in_turn(active_f)
            if card == StrategyCardId.TRADE:
                self._maybe_open_trade_negotiation()
        return self._ok()

    # ------------------------------------------------------------------
    # Action Phase: Component Actions (with LIFO Sabotage support!)
    # ------------------------------------------------------------------

    def _handle_component_action(self, player_id: FactionId, action: ComponentAction) -> StepResult:
        pl = self.state.players[player_id]
        cid = action.component_id
        params = action.params

        if cid == "orbital_drop":
            if player_id != FactionId.SOL:
                return self._fail("INVALID_COMPONENT", "Only Sol may use Orbital Drop.")
            if pl.strategy_tokens < 1:
                return self._fail("INSUFFICIENT_TOKENS", "Orbital Drop requires 1 strategy token.")
            mine = controlled_planets(self.state, player_id)
            if not mine:
                return self._fail("NO_PLANETS", "No controlled planets for Orbital Drop.")
            req_pid = _param_choice(params, "planet_id", [p.planet_id for p in mine], "planet (must be controlled by you)")
            target_p = next((p for p in mine if p.planet_id == req_pid), mine[0])
            self._emit("TOKENS_UPDATED", player_id, {"faction": player_id.value, "tactic": pl.tactic_tokens, "fleet": pl.fleet_tokens, "strategy": pl.strategy_tokens - 1})
            self._emit("INFANTRY_PLACED", player_id, {"planet_id": target_p.planet_id, "count": 2})
            self._finish_action_in_turn(player_id)
            return self._ok()

        if cid == "star_forge":
            if player_id != FactionId.MUAAT:
                return self._fail("INVALID_COMPONENT", "Only Muaat may use Star Forge.")
            if pl.strategy_tokens < 1:
                return self._fail("INSUFFICIENT_TOKENS", "Star Forge requires 1 strategy token.")
            ws_systems = sorted(
                sid
                for sid, s in self.state.systems.items()
                if (fl := s.space_units.get(player_id)) is not None and fl.count(UnitType.WAR_SUN) > 0
            )
            if not ws_systems:
                return self._fail("INVALID_TARGET", "No system contains your War Sun for Star Forge.")
            req_sid = _param_choice(params, "system_id", ws_systems, "system containing your War Sun")
            target_sid = req_sid if req_sid is not None else ws_systems[0]
            choice = _param_choice(params, "choice", ["fighters", "destroyer"], "unit choice ('fighters' or 'destroyer')")
            choice = choice or "fighters"
            if choice == "destroyer":
                dest_limit = get_unit_spec(UnitType.DESTROYER, player_id, set(pl.technologies), ruleset=self.state.ruleset).plastic_limit or 8
                if count_player_plastic(self.state, player_id, UnitType.DESTROYER) >= dest_limit:
                    return self._fail("PLASTIC_LIMIT_EXCEEDED", "No Destroyers left in reinforcements for Star Forge.")
                fl = self.state.systems[target_sid].space_units.get(player_id)
                cur_nf = fl.total_non_fighter_ships() if fl else 0
                if cur_nf + 1 > self._fleet_supply_limit(player_id):
                    return self._fail("EXCEEDS_FLEET_SUPPLY", "Placing a Destroyer here would exceed fleet supply.")
                placed_units = {UnitType.DESTROYER.value: 1}
            else:
                placed_units = {UnitType.FIGHTER.value: 2}
            self._emit("TOKENS_UPDATED", player_id, {"faction": player_id.value, "tactic": pl.tactic_tokens, "fleet": pl.fleet_tokens, "strategy": pl.strategy_tokens - 1})
            self._emit("SHIPS_PLACED", player_id, {"faction": player_id.value, "system_id": target_sid, "units": placed_units, "reason": "star_forge"})
            self._enforce_capacity(target_sid, player_id)
            self._finish_action_in_turn(player_id)
            return self._ok()

        if cid == "the_inferno":
            if player_id != FactionId.MUAAT:
                return self._fail("INVALID_COMPONENT", "Only Muaat may use The Inferno.")
            if pl.strategy_tokens < 1:
                return self._fail("INSUFFICIENT_TOKENS", "The Inferno requires 1 strategy token.")
            fs_sid = next(
                (
                    sid
                    for sid, s in sorted(self.state.systems.items())
                    if (fl := s.space_units.get(player_id)) is not None and fl.count(UnitType.FLAGSHIP) > 0
                ),
                None,
            )
            if fs_sid is None:
                return self._fail("INVALID_TARGET", "The Inferno (Flagship) is not on the board.")
            cruiser_limit = get_unit_spec(UnitType.CRUISER, player_id, set(pl.technologies), ruleset=self.state.ruleset).plastic_limit or 8
            if count_player_plastic(self.state, player_id, UnitType.CRUISER) >= cruiser_limit:
                return self._fail("PLASTIC_LIMIT_EXCEEDED", "No Cruisers left in reinforcements for The Inferno.")
            fl = self.state.systems[fs_sid].space_units.get(player_id)
            cur_nf = fl.total_non_fighter_ships() if fl else 0
            if cur_nf + 1 > self._fleet_supply_limit(player_id):
                return self._fail("EXCEEDS_FLEET_SUPPLY", "Placing a Cruiser here would exceed fleet supply.")
            self._emit("TOKENS_UPDATED", player_id, {"faction": player_id.value, "tactic": pl.tactic_tokens, "fleet": pl.fleet_tokens, "strategy": pl.strategy_tokens - 1})
            self._emit("SHIPS_PLACED", player_id, {"faction": player_id.value, "system_id": fs_sid, "units": {UnitType.CRUISER.value: 1}, "reason": "the_inferno"})
            self._finish_action_in_turn(player_id)
            return self._ok()

        if cid == "x89_bacterial_weapon":
            if "x89_bacterial_weapon" not in pl.technologies:
                return self._fail("INVALID_COMPONENT", "You do not own X-89 Bacterial Weapon.")
            if "x89_bacterial_weapon" in pl.exhausted_technologies:
                return self._fail("TECH_EXHAUSTED", "X-89 Bacterial Weapon is already exhausted.")
            cands = self._x89_candidates(player_id)
            if not cands:
                return self._fail("INVALID_TARGET", "No planet with infantry in a system containing your Bombardment ship.")
            req_pid = _param_choice(params, "planet_id", cands, "planet with infantry in a system with your Bombardment ship")
            target_pid = req_pid if req_pid is not None else cands[0]
            found_p = self.state.find_planet(target_pid)
            assert found_p is not None
            t_sys, t_planet = found_p
            inf_cnt = t_planet.unit_count(UnitType.INFANTRY)
            victim = t_planet.owner
            self._emit("TECH_EXHAUSTED", player_id, {"faction": player_id.value, "tech_id": "x89_bacterial_weapon"})
            if inf_cnt > 0 and victim is not None:
                self._emit(
                    "UNITS_DESTROYED",
                    victim,
                    {"faction": victim.value, "system_id": t_sys.system_id, "planet_id": target_pid, "units": {UnitType.INFANTRY.value: inf_cnt}, "reason": "x89_bacterial_weapon"},
                )
                self._maybe_roll_infantry_respawn(victim, inf_cnt)
            self._finish_action_in_turn(player_id)
            return self._ok()

        if cid == "transit_diodes":
            if "transit_diodes" not in pl.technologies:
                return self._fail("INVALID_COMPONENT", "You do not own Transit Diodes.")
            if "transit_diodes" in pl.exhausted_technologies:
                return self._fail("TECH_EXHAUSTED", "Transit Diodes is already exhausted.")
            if pl.actions_taken_this_turn > 0:
                return self._fail("INVALID_TIMING", "Transit Diodes can only be used at the start of your turn.")
            mine_map = {p.planet_id: p for p in controlled_planets(self.state, player_id)}
            raw_moves = params.get("moves")
            if not isinstance(raw_moves, list) or not raw_moves:
                return self._fail("INVALID_PARAMS", "Transit Diodes requires `moves`: list of {from_planet, to_planet, count}.")
            total_moved = 0
            used_from: dict[str, int] = {}
            clean_moves: list[dict[str, Any]] = []
            for m in raw_moves:
                if not isinstance(m, dict):
                    return self._fail("INVALID_PARAMS", "Each Transit Diodes move must be an object.")
                fp = str(m.get("from_planet", ""))
                tp = str(m.get("to_planet", ""))
                cnt = int(m.get("count", 0))
                if cnt <= 0:
                    continue
                if fp not in mine_map or tp not in mine_map or fp == tp:
                    return self._fail("INVALID_PLANET", f"Invalid Transit Diodes move '{fp}' -> '{tp}'.")
                avail = mine_map[fp].unit_count(UnitType.INFANTRY) - used_from.get(fp, 0)
                if cnt > avail:
                    return self._fail("INSUFFICIENT_UNITS", f"Only {avail} infantry available on '{fp}'.")
                used_from[fp] = used_from.get(fp, 0) + cnt
                total_moved += cnt
                clean_moves.append({"from_planet": fp, "to_planet": tp, "count": cnt})
            if total_moved <= 0 or total_moved > 4:
                return self._fail("INVALID_PARAMS", f"Transit Diodes moves between 1 and 4 infantry (got {total_moved}).")
            self._emit("TECH_EXHAUSTED", player_id, {"faction": player_id.value, "tech_id": "transit_diodes"})
            self._emit("INFANTRY_MOVED", player_id, {"faction": player_id.value, "moves": clean_moves, "reason": "transit_diodes"})
            # Start-of-turn ability: does NOT consume the player's action!
            return self._ok()

        if cid == "production_biomes":
            if "production_biomes" not in pl.technologies:
                return self._fail("INVALID_COMPONENT", "You do not own Production Biomes.")
            if "production_biomes" in pl.exhausted_technologies:
                return self._fail("TECH_EXHAUSTED", "Production Biomes is already exhausted.")
            if pl.strategy_tokens < 1:
                return self._fail("INSUFFICIENT_TOKENS", "Production Biomes requires 1 strategy token.")
            others = [f.value for f in self._factions_by_seat() if f != player_id]
            req_t = _param_choice(params, "target_faction", others, "other player to gain 2 trade goods")
            target_f = FactionId(req_t) if req_t is not None else FactionId(others[0])
            self._emit(
                "TOKENS_UPDATED",
                player_id,
                {"faction": player_id.value, "tactic": pl.tactic_tokens, "fleet": pl.fleet_tokens, "strategy": pl.strategy_tokens - 1},
            )
            self._emit("TECH_EXHAUSTED", player_id, {"faction": player_id.value, "tech_id": "production_biomes"})
            self._emit("TRADE_GOODS_CHANGED", player_id, {"faction": player_id.value, "delta": 4, "reason": "production_biomes"})
            self._emit("TRADE_GOODS_CHANGED", target_f, {"faction": target_f.value, "delta": 2, "reason": "production_biomes"})
            self._finish_action_in_turn(player_id)
            return self._ok()

        if cid == "lazax_gate_folding":
            if "lazax_gate_folding" not in pl.technologies:
                return self._fail("INVALID_COMPONENT", "You do not own Lazax Gate Folding.")
            if "lazax_gate_folding" in pl.exhausted_technologies:
                return self._fail("TECH_EXHAUSTED", "Lazax Gate Folding is already exhausted.")
            mec_p = self.state.systems["18_mecatol"].get_planet("mecatol_rex")
            if mec_p is None or mec_p.owner != player_id:
                return self._fail("INVALID_TARGET", "You must control Mecatol Rex to use Lazax Gate Folding.")
            self._emit("TECH_EXHAUSTED", player_id, {"faction": player_id.value, "tech_id": "lazax_gate_folding"})
            self._emit("INFANTRY_PLACED", player_id, {"planet_id": "mecatol_rex", "count": 1, "reason": "lazax_gate_folding"})
            self._finish_action_in_turn(player_id)
            return self._ok()

        if cid == "trade_convoys":
            note = f"{FactionId.HACAN.value}:{PromissoryNoteType.TRADE_CONVOYS.value}"
            if player_id == FactionId.HACAN or note not in pl.promissory_notes_held:
                return self._fail("CARD_NOT_IN_HAND", "You do not hold Hacan's Trade Convoys promissory note.")
            self._emit("PROMISSORY_NOTE_PLAYED_FACEUP", player_id, {"note": note, "holder": player_id.value, "issuer": FactionId.HACAN.value})
            self._finish_action_in_turn(player_id)
            return self._ok()

        if cid == "promise_of_protection":
            note = f"{FactionId.MENTAK.value}:{PromissoryNoteType.PROMISE_OF_PROTECTION.value}"
            if player_id == FactionId.MENTAK or note not in pl.promissory_notes_held:
                return self._fail("CARD_NOT_IN_HAND", "You do not hold Mentak's Promise of Protection promissory note.")
            self._emit("PROMISSORY_NOTE_PLAYED_FACEUP", player_id, {"note": note, "holder": player_id.value, "issuer": FactionId.MENTAK.value})
            self._finish_action_in_turn(player_id)
            return self._ok()

        if cid == "fires_of_the_gashlai":
            note = f"{FactionId.MUAAT.value}:{PromissoryNoteType.FIRES_OF_THE_GASHLAI.value}"
            if player_id == FactionId.MUAAT or note not in pl.promissory_notes_held:
                return self._fail("CARD_NOT_IN_HAND", "You do not hold Muaat's Fires of the Gashlai promissory note.")
            muaat_pl = self.state.players.get(FactionId.MUAAT)
            if muaat_pl is None or muaat_pl.fleet_tokens < 1:
                return self._fail("INSUFFICIENT_TOKENS", "Muaat has no fleet token to remove for Fires of the Gashlai.")
            self._emit(
                "TOKENS_UPDATED",
                FactionId.MUAAT,
                {"faction": FactionId.MUAAT.value, "tactic": muaat_pl.tactic_tokens, "fleet": muaat_pl.fleet_tokens - 1, "strategy": muaat_pl.strategy_tokens},
            )
            for sid in sorted(self.state.systems):
                if self.state.systems[sid].has_ships(FactionId.MUAAT):
                    self._enforce_fleet_supply(sid, FactionId.MUAAT)
            if "war_sun" not in pl.technologies:
                self._emit(
                    "TECH_RESEARCHED",
                    player_id,
                    {"faction": player_id.value, "tech_id": "war_sun", "spent_planets": [], "spent_tg": 0, "specialty_planets": [], "reason": "fires_of_the_gashlai"},
                )
            self._emit("PROMISSORY_NOTE_RETURNED", player_id, {"note": note, "holder": player_id.value, "issuer": FactionId.MUAAT.value})
            self._finish_action_in_turn(player_id)
            return self._ok()

        if cid not in pl.action_cards or cid not in ACTION_CARDS or ACTION_CARDS[cid].timing != TimingWindow.COMPONENT_ACTION:
            return self._fail("CARD_TIMING_INVALID", f"'{cid}' is not a playable component action in your hand.")

        # Validate preconditions before playing the card
        if cid == "unexpected_action" and not any(player_id in s.command_tokens for s in self.state.systems.values()):
            return self._fail("INVALID_TARGET", "You have no command tokens on the board to remove.")
        if cid == "mining_initiative" and not controlled_planets(self.state, player_id):
            return self._fail("NO_PLANETS", "No controlled planets for Mining Initiative.")
        if cid == "focused_research" and (pl.trade_goods < 4 or not self._eligible_techs(player_id)):
            return self._fail("INSUFFICIENT_RESOURCES", "Focused Research requires 4 TG and an eligible tech.")
        if cid == "uprising":
            if not any(
                s.kind != "home" and any(p.owner not in (None, player_id) and not p.exhausted for p in s.planets)
                for s in self.state.systems.values()
            ):
                return self._fail("INVALID_TARGET", "No non-home system with ready rival planets.")
        if cid == "economic_initiative":
            if not any(p.trait == PlanetTrait.CULTURAL and p.exhausted for p in controlled_planets(self.state, player_id)):
                return self._fail("INVALID_TARGET", "No exhausted cultural planets to ready with Economic Initiative.")
        if cid == "industrial_initiative":
            if not any(p.trait == PlanetTrait.INDUSTRIAL for p in controlled_planets(self.state, player_id)):
                return self._fail("INVALID_TARGET", "No controlled industrial planets for Industrial Initiative.")
        if cid == "lucky_shot":
            if not self._lucky_shot_candidates(player_id):
                return self._fail("INVALID_TARGET", "No rival dreadnought, cruiser, or destroyer in a system with a planet you control.")
        if cid == "repeal_law":
            if not self.state.active_laws:
                return self._fail("INVALID_TARGET", "No active laws in play to repeal.")

        # Provided-but-invalid targets are rejected before the card is played (no silent replacement).
        self._validate_component_params(player_id, cid, params)

        self._emit("ACTION_CARD_PLAYED", player_id, {"faction": player_id.value, "card_id": cid, "params": dict(params)})
        # Open LIFO Sabotage window before executing the card's effect!
        self._open_sabotage_window(
            caster=player_id,
            card_id=cid,
            params=dict(params),
            resume_tag="component_action",
            resume_payload={},
        )
        return self._ok()

    def _x89_candidates(self, faction: FactionId) -> list[str]:
        techs = set(self.state.players[faction].technologies)
        cands: list[str] = []
        for _sid, s in sorted(self.state.systems.items()):
            fl = s.space_units.get(faction)
            if fl is None:
                continue
            has_bomb = any(
                cnt > 0 and get_unit_spec(u, faction, techs, ruleset=self.state.ruleset).bombardment_value is not None
                for u, cnt in fl.units.items()
            )
            if not has_bomb:
                continue
            for p in s.planets:
                if p.owner != faction and p.unit_count(UnitType.INFANTRY) > 0:
                    cands.append(p.planet_id)
        return cands

    def _uprising_candidates(self, player_id: FactionId) -> list[str]:
        return [
            sid
            for sid, s in self.state.systems.items()
            if s.kind != "home" and any(p.owner not in (None, player_id) and not p.exhausted for p in s.planets)
        ]

    def _lucky_shot_candidates(self, player_id: FactionId) -> list[tuple[str, FactionId, UnitType]]:
        """Legal (system_id, target_faction, unit_type) targets for Lucky Shot."""
        out: list[tuple[str, FactionId, UnitType]] = []
        valid_units = (UnitType.DREADNOUGHT, UnitType.CRUISER, UnitType.DESTROYER)
        for sid in sorted(self.state.systems.keys()):
            s = self.state.systems[sid]
            if not any(p.owner == player_id for p in s.planets):
                continue
            for other, fl in sorted(s.space_units.items(), key=lambda kv: kv[0].value):
                if other == player_id:
                    continue
                for ut in valid_units:
                    if fl.count(ut) > 0:
                        out.append((sid, other, ut))
        return out

    def _validate_component_params(self, player_id: FactionId, cid: str, params: dict[str, Any]) -> None:
        """Raise ParamError if a provided component-card param is invalid (omitted -> default)."""
        if cid == "unexpected_action":
            token_sys = [sid for sid, s in self.state.systems.items() if player_id in s.command_tokens]
            _param_choice(params, "system_id", token_sys, "system (must hold your command token)")
        elif cid == "focused_research":
            _param_choice(params, "tech_id", self._eligible_techs(player_id), "technology (not eligible / prerequisites unmet)")
        elif cid == "uprising":
            _param_choice(params, "system_id", self._uprising_candidates(player_id), "system (non-home with ready rival planets)")
        elif cid == "signal_jamming":
            _param_choice(params, "target_faction", [f.value for f in self._factions_by_seat() if f != player_id], "target faction")
            _param_choice(params, "system_id", [sid for sid, s in self.state.systems.items() if s.kind != "home"], "system (non-home)")
        elif cid == "lucky_shot":
            cands = self._lucky_shot_candidates(player_id)
            req_sid = _param_choice(params, "system_id", sorted({sid for sid, _, _ in cands}), "system (with your planet and target ship)")
            req_tf = _param_choice(params, "target_faction", sorted({f.value for _, f, _ in cands}), "target faction")
            req_ut = _param_choice(params, "unit_type", sorted({u.value for _, _, u in cands}), "unit type (dreadnought/cruiser/destroyer)")
            if not any(
                (req_sid is None or c[0] == req_sid)
                and (req_tf is None or c[1].value == req_tf)
                and (req_ut is None or c[2].value == req_ut)
                for c in cands
            ):
                raise ParamError(
                    "INVALID_PARAMS",
                    f"No valid Lucky Shot target matches (system_id={req_sid}, target_faction={req_tf}, unit_type={req_ut}).",
                    hint=f"Valid targets: {[(s, f.value, u.value) for s, f, u in cands[:10]]}",
                )
        elif cid == "repeal_law":
            _param_choice(params, "agenda_id", [law.agenda_id for law in self.state.active_laws], "active law agenda_id")

    def _execute_component_card_body(self, player_id: FactionId, cid: str, params: dict[str, Any]) -> None:
        if cid == "unexpected_action":
            token_sys = [sid for sid, s in self.state.systems.items() if player_id in s.command_tokens]
            if token_sys:
                chosen = params.get("system_id") if params.get("system_id") in token_sys else token_sys[0]
                self._emit("COMMAND_TOKEN_REMOVED", player_id, {"faction": player_id.value, "system_id": chosen})

        elif cid == "mining_initiative":
            mine = controlled_planets(self.state, player_id)
            if mine:
                best = max(p.resources for p in mine)
                self._emit("TRADE_GOODS_CHANGED", player_id, {"faction": player_id.value, "delta": best})

        elif cid == "focused_research":
            eligible = self._eligible_techs(player_id)
            if self.state.players[player_id].trade_goods >= 4 and eligible:
                chosen = params.get("tech_id") if params.get("tech_id") in eligible else eligible[0]
                self._research_tech_with_laws(player_id, chosen, [], 4)

        elif cid == "rise_of_a_messiah":
            for p in controlled_planets(self.state, player_id):
                self._emit("INFANTRY_PLACED", player_id, {"planet_id": p.planet_id, "count": 1})

        elif cid == "uprising":
            candidates = [
                (sid, s)
                for sid, s in self.state.systems.items()
                if s.kind != "home" and any(p.owner not in (None, player_id) and not p.exhausted for p in s.planets)
            ]
            if candidates:
                _chosen_sid, chosen_sys = candidates[0]
                req_sid = params.get("system_id")
                for sid, s in candidates:
                    if sid == req_sid:
                        _chosen_sid, chosen_sys = sid, s
                        break
                exhaust_ids = [p.planet_id for p in chosen_sys.planets if p.owner not in (None, player_id) and not p.exhausted]
                gain = sum(p.resources for p in chosen_sys.planets if p.planet_id in exhaust_ids)
                self._emit("PLANETS_EXHAUSTED", player_id, {"faction": player_id.value, "planet_ids": exhaust_ids})
                self._emit("TRADE_GOODS_CHANGED", player_id, {"faction": player_id.value, "delta": gain})

        elif cid == "signal_jamming":
            non_home = [sid for sid, s in self.state.systems.items() if s.kind != "home"]
            others = [f for f in self.state.players if f != player_id]
            target_f = FactionId(params["target_faction"]) if params.get("target_faction") in {f.value for f in others} else others[0]
            target_sid = params.get("system_id") if params.get("system_id") in non_home else non_home[0]
            if self._source_command_token(target_f, target_sid):
                self._emit("COMMAND_TOKEN_PLACED", target_f, {"faction": target_f.value, "system_id": target_sid})

        elif cid == "economic_initiative":
            to_ready = sorted(
                p.planet_id
                for p in controlled_planets(self.state, player_id)
                if p.trait == PlanetTrait.CULTURAL and p.exhausted
            )
            if to_ready:
                self._emit("PLANETS_READIED", player_id, {"faction": player_id.value, "planet_ids": to_ready})

        elif cid == "industrial_initiative":
            ind_cnt = sum(1 for p in controlled_planets(self.state, player_id) if p.trait == PlanetTrait.INDUSTRIAL)
            if ind_cnt > 0:
                self._emit("TRADE_GOODS_CHANGED", player_id, {"faction": player_id.value, "delta": ind_cnt})

        elif cid == "lucky_shot":
            cands = self._lucky_shot_candidates(player_id)
            if cands:
                req_sid = params.get("system_id")
                req_tf = params.get("target_faction")
                req_ut = params.get("unit_type")
                matched = [
                    c for c in cands
                    if (req_sid is None or c[0] == req_sid)
                    and (req_tf is None or c[1].value == req_tf)
                    and (req_ut is None or c[2].value == req_ut)
                ]
                chosen_sid, chosen_tf, chosen_ut = matched[0] if matched else cands[0]
                fl = self.state.systems[chosen_sid].space_units.get(chosen_tf)
                if fl is not None and fl.count(chosen_ut) > 0:
                    dmg_cnt = fl.damaged.get(chosen_ut, 0)
                    # Destroy undamaged first if available, else damaged
                    dmg_rm = 1 if dmg_cnt >= fl.count(chosen_ut) else 0
                    payload_ls: dict[str, Any] = {
                        "faction": chosen_tf.value,
                        "system_id": chosen_sid,
                        "units": {chosen_ut.value: 1},
                    }
                    if dmg_rm > 0:
                        payload_ls["damaged_destroyed"] = {chosen_ut.value: dmg_rm}
                    self._emit("UNITS_DESTROYED", chosen_tf, payload_ls)
                    self._enforce_capacity(chosen_sid, chosen_tf)

        elif cid == "repeal_law":
            if self.state.active_laws:
                req_aid = params.get("agenda_id")
                chosen_law = next((law for law in self.state.active_laws if law.agenda_id == req_aid), self.state.active_laws[0])
                self._emit("LAW_DISCARDED", player_id, {"agenda_id": chosen_law.agenda_id})
                if chosen_law.agenda_id == "holy_planet_of_ixth" and chosen_law.elected_outcome:
                    found = self.state.find_planet(chosen_law.elected_outcome)
                    if found and found[1].owner is not None:
                        self._emit(
                            "VP_CHANGED",
                            found[1].owner,
                            {"faction": found[1].owner.value, "delta": -1, "reason": "holy_planet_of_ixth_repealed"},
                        )

    # ------------------------------------------------------------------
    # Status Phase
    # ------------------------------------------------------------------

    def _command_token_room(self, faction: FactionId) -> int:
        """LRR 20: each player has 16 command tokens in total (pools + tokens on the board); a player cannot
        gain tokens beyond that."""
        pl = self.state.players[faction]
        on_board = sum(1 for s in self.state.systems.values() if faction in s.command_tokens)
        return max(0, COMMAND_TOKEN_LIMIT - (pl.tactic_tokens + pl.fleet_tokens + pl.strategy_tokens) - on_board)

    def _source_command_token(self, faction: FactionId, system_id: str) -> bool:
        """An effect places `faction`'s command token from reinforcements in `system_id` (retreat, Diplomacy, ...).

        LRR 20.6: no token if one is already there. LRR 20.3: with no token in reinforcements one is taken from the
        command sheet instead (deterministic order: tactic, strategy, fleet; emits TOKENS_UPDATED). Returns whether a
        token should be placed; the caller emits the placement."""
        if faction in self.state.systems[system_id].command_tokens:
            return False
        if self._command_token_room(faction) > 0:
            return True
        pl = self.state.players[faction]
        pools = {"tactic": pl.tactic_tokens, "fleet": pl.fleet_tokens, "strategy": pl.strategy_tokens}
        for pool in ("tactic", "strategy", "fleet"):
            if pools[pool] > 0:
                pools[pool] -= 1
                self._emit("TOKENS_UPDATED", faction, {"faction": faction.value, **pools, "reason": "token_from_command_sheet"})
                if pool == "fleet":
                    for sid in sorted(self.state.systems):
                        self._enforce_fleet_supply(sid, faction)
                return True
        return False

    def _status_token_gain(self, faction: FactionId) -> int:
        gain = 2
        if faction == FactionId.SOL:
            gain += 1
        if "hyper_metabolism" in self.state.players[faction].technologies:
            gain += 1
        return min(gain, self._command_token_room(faction))

    def _enter_status_phase(self) -> None:
        score_queue: list[str] = []
        for fid in self.state.turn_order:
            pl = self.state.players[fid]
            can_pub = any(can_score_objective(self.state, fid, oid) for oid in self.state.revealed_public_objectives)
            can_sec = any(
                OBJECTIVES[oid].stage == ObjectiveStage.SECRET_STATUS and can_score_objective(self.state, fid, oid)
                for oid in pl.secret_objectives
            )
            if can_pub or can_sec:
                score_queue.append(fid.value)

        self._emit("PHASE_CHANGED", None, {"phase": Phase.STATUS.value, "status_score_queue": score_queue})
        if not score_queue:
            self._after_status_scoring()

    def _handle_score_objective(self, player_id: FactionId, action: ScoreObjectiveAction) -> StepResult:
        pl = self.state.players[player_id]

        # Validate BOTH public and secret objectives BEFORE emitting any events (prevents emit-before-fail corruption!)
        if action.public_objective_id is not None:
            oid = action.public_objective_id
            obj_def = OBJECTIVES.get(oid)
            if obj_def is None or obj_def.stage not in (ObjectiveStage.STAGE_I, ObjectiveStage.STAGE_II):
                return self._fail("INVALID_OBJECTIVE", f"'{oid}' is not a revealed Public Objective (Stage I/II).")
            if not can_score_objective(self.state, player_id, oid):
                return self._fail("OBJECTIVE_REQUIREMENTS_NOT_MET", f"Cannot score public objective '{oid}'.")

        if action.secret_objective_id is not None:
            sid = action.secret_objective_id
            sec_def = OBJECTIVES.get(sid)
            if sid not in pl.secret_objectives or sec_def is None or sec_def.stage != ObjectiveStage.SECRET_STATUS:
                return self._fail("INVALID_OBJECTIVE", f"'{sid}' is not a Status Phase secret objective in your hand.")
            if not can_score_objective(self.state, player_id, sid):
                return self._fail("OBJECTIVE_REQUIREMENTS_NOT_MET", f"Cannot score secret objective '{sid}'.")

        has_spend = bool(
            action.spend_planets
            or action.spend_trade_goods
            or action.spend_tactic_tokens
            or action.spend_strategy_tokens
        )
        if has_spend:
            if action.public_objective_id is None:
                return self._fail(
                    "INVALID_SPEND",
                    "Secret objectives have no cost: do not provide spend_* fields.",
                )
            err = self._validate_objective_spend(
                player_id,
                action.public_objective_id,
                list(action.spend_planets),
                action.spend_trade_goods,
                action.spend_tactic_tokens,
                action.spend_strategy_tokens,
            )
            if err is not None:
                return self._fail("INVALID_SPEND", err, hint="Omit all spend_* fields to let the engine auto-pay.")

        if action.public_objective_id is not None:
            self._auto_pay_and_score_objective(
                player_id,
                action.public_objective_id,
                action.spend_planets,
                action.spend_trade_goods,
                action.spend_tactic_tokens,
                action.spend_strategy_tokens,
            )
            if self._check_victory():
                return self._ok()

        if action.secret_objective_id is not None:
            sid = action.secret_objective_id
            self._emit(
                "OBJECTIVE_SCORED",
                player_id,
                {"faction": player_id.value, "objective_id": sid, "vp_gained": OBJECTIVES[sid].vp, "spent_planets": [], "spent_tg": 0, "spent_tactic": 0, "spent_strategy": 0},
            )
            if self._check_victory():
                return self._ok()

        self._emit("STATUS_SCORE_STEP_DONE", player_id, {"faction": player_id.value})
        if not self.state.status_score_queue:
            self._after_status_scoring()
        return self._ok()

    def _after_status_scoring(self) -> None:
        if self._check_victory():
            return
        st = self.state

        bonus_set = set(st.bonus_public_objectives)
        stage_i_revealed = sum(
            1
            for oid in st.revealed_public_objectives
            if oid not in bonus_set and OBJECTIVES[oid].stage == ObjectiveStage.STAGE_I
        )
        stage_ii_revealed = sum(
            1
            for oid in st.revealed_public_objectives
            if oid not in bonus_set and OBJECTIVES[oid].stage == ObjectiveStage.STAGE_II
        )
        if stage_i_revealed < 5 and st.stage_i_deck:
            self._emit("OBJECTIVE_REVEALED", None, {"objective_id": st.stage_i_deck[0], "stage": "stage_i"})
        elif stage_ii_revealed < 5 and st.stage_ii_deck:
            self._emit("OBJECTIVE_REVEALED", None, {"objective_id": st.stage_ii_deck[0], "stage": "stage_ii"})
        else:
            # Official TI4 rule (LRR 81.2): when all 5 Stage I and 5 Stage II Status-phase objectives
            # are already revealed and another would be revealed, the game ends IMMEDIATELY!
            # Winner/rankings: SPEC §3.1 chain (VP -> objectives -> planets -> TG -> initiative), which
            # TI4-Lite applies to every non-threshold game end (cards are still held here).
            self._end_game("public_objectives_exhausted")
            return

        policy_owner = next(
            (law.elected_outcome for law in st.active_laws if law.agenda_id == "minister_of_policy"),
            None,
        )
        for fid in st.turn_order:
            draw_n = 2 if "neural_motivator" in st.players[fid].technologies else 1
            if policy_owner == fid.value:
                draw_n += 1
            self._draw_action_cards(fid, draw_n)
        # Hand limit (7) is enforced after every draw by the top-priority `discard_action_cards` decision.

        self._emit("COMMAND_TOKENS_CLEARED", None, {})
        self._emit(
            "PHASE_CHANGED",
            None,
            {"phase": Phase.STATUS.value, "status_redistribute_queue": [f.value for f in st.turn_order]},
        )

    def _handle_redistribute_tokens(
        self, player_id: FactionId, action: RedistributeTokensAction
    ) -> StepResult:
        pl = self.state.players[player_id]
        expected_total = pl.tactic_tokens + pl.fleet_tokens + pl.strategy_tokens + self._status_token_gain(player_id)
        given_total = action.tactic + action.fleet + action.strategy
        if given_total != expected_total:
            return self._fail("INVALID_TOKEN_SUM", f"Token pools must sum to {expected_total}, got {given_total}.")
        max_fleet = 4 if any(law.agenda_id == "fleet_regulations" for law in self.state.active_laws) else 16
        if action.fleet > max_fleet:
            return self._fail("FLEET_REGULATIONS_VIOLATION", f"Fleet pool cannot exceed {max_fleet}.")

        self._emit(
            "TOKENS_UPDATED",
            player_id,
            {"faction": player_id.value, "tactic": action.tactic, "fleet": action.fleet, "strategy": action.strategy, "pop_redistribute_queue": True},
        )
        for sid in sorted(self.state.systems.keys()):
            if self.state.systems[sid].has_ships(player_id):
                self._enforce_fleet_supply(sid, player_id)
        if not self.state.status_redistribute_queue:
            self._finish_status_phase()
        return self._ok()

    def _finish_status_phase(self) -> None:
        self._emit("PLANETS_READIED", None, {"all_players": True})
        if any(pl.exhausted_technologies for pl in self.state.players.values()):
            self._emit("TECHS_READIED", None, {"all_players": True})
        self._emit("UNITS_REPAIRED", None, {"all_players": True})
        for _sid, sys in self.state.systems.items():
            sol_fl = sys.space_units.get(FactionId.SOL)
            if sol_fl and sol_fl.count(UnitType.FLAGSHIP) > 0:
                sol_planets = [p for p in sys.planets if p.owner == FactionId.SOL]
                if sol_planets:
                    self._emit("INFANTRY_PLACED", FactionId.SOL, {"planet_id": sol_planets[0].planet_id, "count": 1})
        # End-of-game checks happen while players still hold their strategy cards, so the initiative
        # tie-break (LRR 98.7/98.8) can apply; cards are returned only if the game continues.
        if self._check_victory():
            return
        if self.state.round >= self.state.max_rounds:
            self._end_game("max_rounds_reached")
            return
        self._emit("STRATEGY_CARDS_RETURNED", None, {})
        if self.state.custodians_claimed and self._agenda_draw_possible():
            # Two agendas per agenda phase (LRR 7); the deck is reshuffled from the discard pile when it runs out.
            count = 2
            self._emit("PHASE_CHANGED", None, {"phase": Phase.AGENDA.value, "agenda_remaining_in_phase": count})
            self._reveal_next_agenda()
        else:
            self._start_next_round()

    def _start_next_round(self) -> None:
        nxt_round = self.state.round + 1
        pick_queue = self._build_strategy_pick_queue(self._factions_by_seat(), self.state.speaker)
        self._emit(
            "PHASE_CHANGED",
            None,
            {"phase": Phase.STRATEGY.value, "round": nxt_round, "strategy_pick_queue": [f.value for f in pick_queue]},
        )

    # ------------------------------------------------------------------
    # Agenda Phase (Veto, Xxcha Quash, Political Secret, Riders, Bribery)
    # ------------------------------------------------------------------

    def _valid_agenda_outcomes(self, agenda_id: str) -> list[str]:
        adef = AGENDAS[agenda_id]
        if adef.outcome_type == AgendaOutcomeType.FOR_AGAINST:
            return ["for", "against"]
        if adef.outcome_type == AgendaOutcomeType.ELECT_PLAYER:
            return [f.value for f in self._factions_by_seat()]
        if adef.outcome_type == AgendaOutcomeType.ELECT_PLANET:
            planets = [
                p.planet_id
                for s in self.state.systems.values()
                if s.kind != "home"
                for p in s.planets
                if p.planet_id != "mecatol_rex" and p.owner is not None
            ]
            if not planets:
                planets = [p.planet_id for s in self.state.systems.values() for p in s.planets if p.owner is not None]
            return sorted(planets)
        return ["for", "against"]

    def _agenda_discard_pile(self, include_current: bool = False) -> list[str]:
        """Agendas in this ruleset neither in the deck, in play as laws, nor (unless `include_current`) currently being resolved."""
        in_play = {law.agenda_id for law in self.state.active_laws}
        deck = set(self.state.agenda_deck)
        rs_agendas = get_ruleset(self.state.ruleset).agendas
        return [
            aid
            for aid in rs_agendas
            if aid not in deck and aid not in in_play and (include_current or aid != self.state.current_agenda_id)
        ]

    def _agenda_draw_possible(self, include_current: bool = False) -> bool:
        return bool(self.state.agenda_deck) or bool(self._agenda_discard_pile(include_current=include_current))

    def _reshuffle_agenda_discard(self) -> None:
        """Agenda deck empty: shuffle the discard pile to form a new deck (deterministic, seeded RNG)."""
        pile = sorted(self._agenda_discard_pile())
        if not pile:
            return
        self._rng.shuffle(pile)
        self._emit("AGENDA_DECK_REORDERED", None, {"new_deck": pile, "reason": "reshuffle"})

    def _discard_and_replace_agenda(self) -> None:
        self._emit("AGENDA_STATE_UPDATED", None, {"discard_current": True})
        self._reveal_next_agenda()

    def _reveal_next_agenda(self) -> None:
        while self.state.phase == Phase.AGENDA and not self.state.reactive_stack:
            if self.state.agenda_remaining_in_phase > 0 and not self.state.agenda_deck:
                self._reshuffle_agenda_discard()
            if self.state.agenda_remaining_in_phase <= 0 or not self.state.agenda_deck:
                self._emit("PLANETS_READIED", None, {"all_players": True})
                self._start_next_round()
                return

            aid = self.state.agenda_deck[0]
            cw = self._clockwise_from(self._factions_by_seat(), self.state.speaker)
            vote_order = cw[1:] + [cw[0]]
            filtered_order = [
                f.value
                for f in vote_order
                if ready_influence(self.state, f) > 0 and f not in self.state.agenda_public_execution_blocked
            ]
            self._emit("AGENDA_REVEALED", None, {"agenda_id": aid, "vote_queue": filtered_order})

            # Open WHEN_AGENDA_REVEALED reactive window (Veto, Xxcha Quash, Political Secret)
            cands: list[dict[str, Any]] = []
            for f in vote_order:
                pl = self.state.players[f]
                opts: list[str] = []
                if "veto" in pl.action_cards and self._agenda_draw_possible(include_current=True):
                    opts.append("veto")
                if f == FactionId.XXCHA and pl.strategy_tokens >= 1 and self._agenda_draw_possible(include_current=True):
                    opts.append("quash")
                if (
                    f != FactionId.XXCHA
                    and FactionId.XXCHA in self.state.players
                    and f"{FactionId.XXCHA.value}:{PromissoryNoteType.POLITICAL_FAVOR.value}" in pl.promissory_notes_held
                    and self.state.players[FactionId.XXCHA].strategy_tokens >= 1
                    and self._agenda_draw_possible(include_current=True)
                ):
                    opts.append("political_favor")
                for note in pl.promissory_notes_held:
                    issuer_str, ntype = note.split(":", 1)
                    if ntype == PromissoryNoteType.POLITICAL_SECRET.value and issuer_str != f.value:
                        opts.append(f"political_secret:{issuer_str}")
                if opts:
                    cands.append({"player_id": f.value, "options": opts})

            if cands:
                self._push_reactive_window(
                    TimingWindow.WHEN_AGENDA_REVEALED.value,
                    cands,
                    {"agenda_id": aid},
                )
                return

            self._emit("AGENDA_STATE_UPDATED", None, {"when_revealed_checked": True})
            self._continue_agenda_after_reveal()
            return

    def _continue_agenda_after_reveal(self) -> None:
        """After the WHEN_AGENDA_REVEALED window: AFTER_AGENDA_REVEALED window (Imperial Rider), then the
        agenda debate / voting. Riders are predicted before any vote is cast (LRR 8.22)."""
        st = self.state
        if st.phase != Phase.AGENDA or st.current_agenda_id is None or st.reactive_stack:
            return
        if not st.agenda_riders_checked:
            self._emit("AGENDA_STATE_UPDATED", None, {"riders_checked": True})
            cw = self._clockwise_from(self._factions_by_seat(), st.speaker)
            vote_order = cw[1:] + [cw[0]]
            cands = []
            for f in vote_order:
                if f in st.agenda_political_secrets:
                    continue
                hand = st.players[f].action_cards
                rider_opts = [cid for cid in RIDER_CARD_ORDER if cid in hand]
                if rider_opts:
                    cands.append({"player_id": f.value, "options": rider_opts})
            if cands:
                self._push_reactive_window(
                    TimingWindow.AFTER_AGENDA_REVEALED.value,
                    cands,
                    {"agenda_id": st.current_agenda_id, "valid_outcomes": self._valid_agenda_outcomes(st.current_agenda_id)},
                )
                return
        if not st.agenda_vote_queue:
            self._after_agenda_votes_cast()
        elif len(st.agenda_vote_queue) >= 2:
            self._open_negotiation_window(
                "agenda_debate",
                list(st.agenda_vote_queue),
                {"agenda_id": st.current_agenda_id},
            )

    def _handle_vote_agenda(self, player_id: FactionId, action: VoteAgendaAction) -> StepResult:
        aid = self.state.current_agenda_id
        assert aid is not None
        valid_outcomes = self._valid_agenda_outcomes(aid)

        if action.play_imperial_rider is not None:
            # LRR 8.22: Imperial Rider is played "after an agenda is revealed", before any vote is cast, in the
            # AFTER_AGENDA_REVEALED reactive window (play_reactive), never on a vote turn.
            return self._fail(
                "WRONG_TIMING",
                "Imperial Rider is played in the after-agenda-revealed window (before voting), not on your vote turn.",
            )
        if action.outcome is None or (not action.exhausted_planets and (action.votes is None or action.votes <= 0)):
            self._emit("AGENDA_VOTED", player_id, {"faction": player_id.value, "outcome": None, "votes": 0, "exhausted_planets": []})
        else:
            if action.outcome not in valid_outcomes:
                return self._fail("INVALID_OUTCOME", f"Invalid agenda outcome '{action.outcome}'.", hint=f"Valid: {valid_outcomes}")
            exhaust_pids = list(action.exhausted_planets)
            if not exhaust_pids and action.votes is not None and action.votes > 0:
                # Auto-select minimal ready planets whose influence covers `action.votes`
                ready = [p for p in controlled_planets(self.state, player_id) if not p.exhausted and p.influence > 0]
                total_inf = sum(p.influence for p in ready)
                if action.votes > total_inf:
                    return self._fail(
                        "INSUFFICIENT_INFLUENCE",
                        f"Requested {action.votes} votes, but only {total_inf} ready influence is available.",
                    )
                # Prefer high-influence / low-resource planets first (smallest overshoot)
                ready.sort(key=lambda p: (p.influence - p.resources, p.influence, p.planet_id), reverse=True)
                acc = 0
                for pl_obj in ready:
                    if acc >= action.votes:
                        break
                    exhaust_pids.append(pl_obj.planet_id)
                    acc += pl_obj.influence
            if len(set(exhaust_pids)) != len(exhaust_pids):
                return self._fail("DUPLICATE_PLANET", "Duplicate planet in exhausted_planets.")
            votes = 0
            for pid in exhaust_pids:
                found = self.state.find_planet(pid)
                if found is None or found[1].owner != player_id or found[1].exhausted:
                    return self._fail("INVALID_PLANET", f"Planet '{pid}' cannot be exhausted for votes.")
                votes += found[1].influence
            self._emit(
                "AGENDA_VOTED",
                player_id,
                {"faction": player_id.value, "outcome": action.outcome, "votes": votes, "exhausted_planets": exhaust_pids},
            )

        if not self.state.agenda_vote_queue:
            self._after_agenda_votes_cast()
        return self._ok()

    def _after_agenda_votes_cast(self) -> None:
        # Open AFTER_SPEAKER_VOTES (Bribery, Distinguished Councilor) window if any voter holds them
        if not self.state.agenda_bribery_checked:
            cands: list[dict[str, Any]] = []
            for fid in self._clockwise_from(self._factions_by_seat(), self.state.speaker):
                if fid in self.state.agenda_political_secrets:
                    continue
                if fid not in self.state.agenda_player_votes:
                    continue
                opts: list[str] = []
                pl_v = self.state.players[fid]
                if "bribery" in pl_v.action_cards and pl_v.trade_goods >= 1:
                    opts.append("bribery")
                if "distinguished_councilor" in pl_v.action_cards:
                    opts.append("distinguished_councilor")
                if opts:
                    cands.append({"player_id": fid.value, "options": opts})
            if cands:
                self._push_reactive_window(
                    TimingWindow.AFTER_SPEAKER_VOTES.value,
                    cands,
                    {"agenda_id": self.state.current_agenda_id, "current_tallies": dict(self.state.agenda_votes)},
                )
                return
            self._emit("AGENDA_STATE_UPDATED", None, {"bribery_checked": True})
        self._finalize_agenda_after_bribery()

    def _finalize_agenda_after_bribery(self) -> None:
        self._resolve_current_agenda()
        if self.state.phase == Phase.AGENDA and not self.state.reactive_stack:
            self._reveal_next_agenda()

    def _speaker_tiebreak(self, tied: list[str]) -> str:
        """Official rule: on a tie (or if no votes are cast) the speaker decides among the tied outcomes.

        There is no interactive speaker decision in TI4-Lite, so the speaker's choice is made
        deterministically: (1) the outcome the speaker voted for, if tied; (2) for an elect-player
        agenda, the speaker themself, if tied; (3) for For/Against, "against" (status quo — a law never
        passes on a tie/zero votes by default); (4) otherwise the first tied outcome in sorted order.
        """
        sp = self.state.speaker
        sp_vote = self.state.agenda_player_votes.get(sp)
        if sp_vote and sp_vote[0] in tied:
            return sp_vote[0]
        if sp.value in tied:
            return sp.value
        if "against" in tied:
            return "against"
        return sorted(tied)[0]

    def _resolve_current_agenda(self) -> None:
        aid = self.state.current_agenda_id
        assert aid is not None
        adef = AGENDAS[aid]
        valid = self._valid_agenda_outcomes(aid)

        positive = {k: v for k, v in self.state.agenda_votes.items() if v > 0}
        if positive:
            max_v = max(positive.values())
            tied = sorted(k for k, v in positive.items() if v == max_v)
        else:
            # No votes cast: every valid outcome is tied at 0 -> the speaker decides.
            tied = sorted(valid)
        winner_outcome = tied[0] if len(tied) == 1 else self._speaker_tiebreak(tied)

        player_votes = dict(self.state.agenda_player_votes)
        riders = dict(self.state.agenda_riders)
        rider_cards = [dict(r) for r in self.state.agenda_rider_cards]

        enacted_law = None
        if adef.kind == AgendaKind.LAW:
            if adef.outcome_type != AgendaOutcomeType.FOR_AGAINST or winner_outcome == "for":
                enacted_law = {"agenda_id": aid, "elected_outcome": winner_outcome}

        self._emit("AGENDA_RESOLVED", self.state.speaker, {"agenda_id": aid, "winning_outcome": winner_outcome, "enacted_law": enacted_law})

        if aid == "anti_intellectual_revolution" and winner_outcome == "against":
            for fid, pl in self.state.players.items():
                if len(pl.technologies) >= 3 and pl.trade_goods > 0:
                    self._emit("TRADE_GOODS_CHANGED", fid, {"faction": fid.value, "delta": -1})

        elif aid == "fleet_regulations":
            if winner_outcome == "for":
                for fid, pl in self.state.players.items():
                    if pl.fleet_tokens > 4:
                        self._emit("TOKENS_UPDATED", fid, {"faction": fid.value, "tactic": pl.tactic_tokens, "fleet": 4, "strategy": pl.strategy_tokens})
                        for sid in sorted(self.state.systems.keys()):
                            if self.state.systems[sid].has_ships(fid):
                                self._enforce_fleet_supply(sid, fid)
            else:
                for fid, pl in self.state.players.items():
                    if self._command_token_room(fid) <= 0:
                        continue
                    self._emit("TOKENS_UPDATED", fid, {"faction": fid.value, "tactic": pl.tactic_tokens, "fleet": pl.fleet_tokens + 1, "strategy": pl.strategy_tokens})

        elif aid == "holy_planet_of_ixth":
            found = self.state.find_planet(winner_outcome)
            if found and found[1].owner is not None:
                self._emit("VP_CHANGED", found[1].owner, {"faction": found[1].owner.value, "delta": 1, "reason": "holy_planet_of_ixth"})

        elif aid == "enforced_travel_ban" and winner_outcome == "against":
            for fid in self.state.players:
                if any(s.wormhole is not None and s.has_ships(fid) for s in self.state.systems.values()):
                    self._emit("TRADE_GOODS_CHANGED", fid, {"faction": fid.value, "delta": 1})

        elif aid == "shared_research" and winner_outcome == "against":
            sp_home = FACTIONS[self.state.speaker].home_system_id
            if self._source_command_token(self.state.speaker, sp_home):
                self._emit("COMMAND_TOKEN_PLACED", self.state.speaker, {"faction": self.state.speaker.value, "system_id": sp_home})

        elif aid == "economic_equality":
            val = 5 if winner_outcome == "for" else 0
            for fid in self.state.players:
                self._emit("TRADE_GOODS_CHANGED", fid, {"faction": fid.value, "set_value": val})

        elif aid == "incentive_program":
            if winner_outcome == "for" and self.state.stage_i_deck:
                self._emit("OBJECTIVE_REVEALED", None, {"objective_id": self.state.stage_i_deck[0], "stage": "stage_i", "bonus": True})
            elif winner_outcome == "against" and self.state.stage_ii_deck:
                self._emit("OBJECTIVE_REVEALED", None, {"objective_id": self.state.stage_ii_deck[0], "stage": "stage_ii", "bonus": True})

        elif aid == "mutiny":
            delta = 1 if winner_outcome == "for" else -1
            for fid, (voted_out, _) in player_votes.items():
                if voted_out == "for":
                    self._emit("VP_CHANGED", fid, {"faction": fid.value, "delta": delta, "reason": "mutiny"})

        elif aid == "seed_of_an_empire":
            vps = [pl.vp for pl in self.state.players.values()]
            target_vp = max(vps) if winner_outcome == "for" else min(vps)
            for fid, pl in self.state.players.items():
                if pl.vp == target_vp:
                    self._emit("VP_CHANGED", fid, {"faction": fid.value, "delta": 1, "reason": "seed_of_an_empire"})

        elif aid == "subsidized_studies":
            if winner_outcome == "for":
                min_t = min(len(pl.technologies) for pl in self.state.players.values())
                for fid, pl in self.state.players.items():
                    if len(pl.technologies) == min_t:
                        elig = self._eligible_techs(fid)
                        if elig:
                            self._research_tech_with_laws(fid, elig[0], [], 0)
            else:
                for fid, pl in self.state.players.items():
                    if len(pl.technologies) >= 4:
                        self._emit("TRADE_GOODS_CHANGED", fid, {"faction": fid.value, "delta": 2})

        elif aid == "arms_reduction":
            if winner_outcome == "for":
                for fid in self.state.players:
                    excess = count_player_plastic(self.state, fid, UnitType.DREADNOUGHT) - 2
                    if excess > 0:
                        for sid, s in self.state.systems.items():
                            if excess <= 0:
                                break
                            fl = s.space_units.get(fid)
                            if fl and fl.count(UnitType.DREADNOUGHT) > 0:
                                rm = min(excess, fl.count(UnitType.DREADNOUGHT))
                                dmg_rm = min(rm, fl.damaged.get(UnitType.DREADNOUGHT, 0))
                                payload_ar: dict[str, Any] = {"faction": fid.value, "system_id": sid, "units": {UnitType.DREADNOUGHT.value: rm}}
                                if dmg_rm > 0:
                                    payload_ar["damaged_destroyed"] = {UnitType.DREADNOUGHT.value: dmg_rm}
                                self._emit("UNITS_DESTROYED", fid, payload_ar)
                                self._enforce_capacity(sid, fid)
                                excess -= rm
            else:
                for fid in self.state.players:
                    if count_player_plastic(self.state, fid, UnitType.CRUISER) < 8:
                        home_id = FACTIONS[fid].home_system_id
                        home_sys = self.state.systems[home_id]
                        fl = home_sys.space_units.get(fid)
                        nf = fl.total_non_fighter_ships() if fl else 0
                        # Never place a ship where enemy ships are (it would coexist without combat).
                        enemy_present = any(
                            other != fid and ofl.total_ships() > 0 for other, ofl in home_sys.space_units.items()
                        )
                        if nf < self._fleet_supply_limit(fid) and not enemy_present:
                            self._emit(
                                "UNITS_PRODUCED",
                                fid,
                                {"faction": fid.value, "system_id": home_id, "planet_id": home_sys.planets[0].planet_id, "units": {UnitType.CRUISER.value: 1}, "spent_planets": [], "spent_tg": 0},
                            )

        elif aid == "core_mining":
            found = self.state.find_planet(winner_outcome)
            if found:
                sys, pl_obj = found
                inf = pl_obj.unit_count(UnitType.INFANTRY)
                if inf > 0 and pl_obj.owner is not None:
                    rm_cm = math.ceil(inf / 2)
                    self._emit(
                        "UNITS_DESTROYED",
                        pl_obj.owner,
                        {"faction": pl_obj.owner.value, "system_id": sys.system_id, "planet_id": pl_obj.planet_id, "units": {UnitType.INFANTRY.value: rm_cm}},
                    )
                    self._maybe_roll_infantry_respawn(pl_obj.owner, rm_cm)
                if pl_obj.owner is not None:
                    self._emit("TRADE_GOODS_CHANGED", pl_obj.owner, {"faction": pl_obj.owner.value, "delta": 4})

        elif aid == "colonial_redistribution":
            found = self.state.find_planet(winner_outcome)
            if found:
                _sys, pl_obj = found
                min_vp = min(pl.vp for pl in self.state.players.values())
                recipient = next(f for f in self._factions_by_seat() if self.state.players[f].vp == min_vp)
                prev_owner = pl_obj.owner
                self._claim_planet(recipient, pl_obj.planet_id, previous_owner=prev_owner, set_infantry=1)
                # Losing a Space Dock can strand fighters: re-check capacity for everyone in that system.
                for fid_c in sorted(_sys.space_units.keys(), key=lambda f: f.value):
                    self._enforce_capacity(_sys.system_id, fid_c)

        elif aid == "archived_secret":
            elected = FactionId(winner_outcome)
            if self._total_secrets_count(elected) < 3 and self.state.secret_objective_deck:
                self._emit(
                    "SECRET_OBJECTIVE_DRAWN",
                    elected,
                    {"faction": elected.value, "objective_id": self.state.secret_objective_deck[0]},
                )

        elif aid == "compensated_disarmament":
            found = self.state.find_planet(winner_outcome)
            if found:
                sys, pl_obj = found
                inf = pl_obj.unit_count(UnitType.INFANTRY)
                if inf > 0 and pl_obj.owner is not None:
                    self._emit(
                        "UNITS_DESTROYED",
                        pl_obj.owner,
                        {
                            "faction": pl_obj.owner.value,
                            "system_id": sys.system_id,
                            "planet_id": pl_obj.planet_id,
                            "units": {UnitType.INFANTRY.value: inf},
                        },
                    )
                    self._maybe_roll_infantry_respawn(pl_obj.owner, inf)
                    self._emit("TRADE_GOODS_CHANGED", pl_obj.owner, {"faction": pl_obj.owner.value, "delta": inf})

        elif aid == "public_execution":
            elected = FactionId(winner_outcome)
            hand = list(self.state.players[elected].action_cards)
            if hand:
                self._emit("ACTION_CARD_DISCARDED", elected, {"faction": elected.value, "card_ids": hand})
            if self.state.speaker == elected:
                cw = self._clockwise_from(self._factions_by_seat(), elected)
                if len(cw) > 1:
                    self._emit("SPEAKER_CHANGED", elected, {"new_speaker": cw[1].value})
            self._emit("AGENDA_STATE_UPDATED", elected, {"public_execution_blocked": elected.value})

        elif aid == "swords_to_plowshares":
            if winner_outcome == "for":
                for fid in self._factions_by_seat():
                    total_killed = 0
                    for s in self.state.systems.values():
                        for p in s.planets:
                            if p.owner == fid:
                                inf = p.unit_count(UnitType.INFANTRY)
                                if inf > 0:
                                    rm = math.ceil(inf / 2)
                                    self._emit(
                                        "UNITS_DESTROYED",
                                        fid,
                                        {
                                            "faction": fid.value,
                                            "system_id": s.system_id,
                                            "planet_id": p.planet_id,
                                            "units": {UnitType.INFANTRY.value: rm},
                                        },
                                    )
                                    total_killed += rm
                    if total_killed > 0:
                        self._maybe_roll_infantry_respawn(fid, total_killed)
                        self._emit("TRADE_GOODS_CHANGED", fid, {"faction": fid.value, "delta": total_killed})
            else:
                for fid in self._factions_by_seat():
                    for p in controlled_planets(self.state, fid):
                        self._emit("INFANTRY_PLACED", fid, {"planet_id": p.planet_id, "count": 1})

        elif aid == "unconventional_measures":
            for fid, (voted_out, _) in sorted(player_votes.items(), key=lambda kv: kv[0].value):
                if voted_out != "for":
                    continue
                if winner_outcome == "for":
                    self._draw_action_cards(fid, 2)
                else:
                    hand = list(self.state.players[fid].action_cards)
                    if hand:
                        self._emit("ACTION_CARD_DISCARDED", fid, {"faction": fid.value, "card_ids": hand})

        elif aid == "conventions_of_war" and winner_outcome == "against":
            for fid, (voted_out, _) in sorted(player_votes.items(), key=lambda kv: kv[0].value):
                if voted_out == "against":
                    hand = list(self.state.players[fid].action_cards)
                    if hand:
                        self._emit("ACTION_CARD_DISCARDED", fid, {"faction": fid.value, "card_ids": hand})

        elif aid == "executive_sanctions" and winner_outcome == "against":
            for fid in self._factions_by_seat():
                hand = list(self.state.players[fid].action_cards)
                if hand:
                    idx = self._rng.randrange(len(hand))
                    self._emit("ACTION_CARD_DISCARDED", fid, {"faction": fid.value, "card_ids": [hand[idx]]})

        elif aid == "publicize_weapon_schematics" and winner_outcome == "against":
            for fid in self._factions_by_seat():
                pl_f = self.state.players[fid]
                if "war_sun" in pl_f.technologies or "prototype_war_sun_ii" in pl_f.technologies:
                    hand = list(pl_f.action_cards)
                    if hand:
                        self._emit("ACTION_CARD_DISCARDED", fid, {"faction": fid.value, "card_ids": hand})

        # LRR 8.22: riders resolve AFTER the outcome's effect (e.g. Seed of an Empire reads VP totals first).
        # All riders resolve simultaneously; if several players reach the threshold at once, LRR 98.7 decides.
        if rider_cards:
            for entry in sorted(rider_cards, key=lambda r: (r["faction"], r["card_id"])):
                if entry["outcome"] == winner_outcome:
                    self._resolve_rider_reward(
                        FactionId(entry["faction"]),
                        entry["card_id"],
                        entry.get("params") or {},
                    )
        else:
            for fid in sorted(riders, key=lambda f: f.value):
                if riders[fid] == winner_outcome:
                    self._resolve_rider_reward(fid, "imperial_rider", {})

        self._check_victory()

    def _resolve_rider_reward(self, fid: FactionId, card_id: str, params: dict[str, Any]) -> None:
        """Grant the official TI4 base reward for a winning Agenda Rider."""
        cdef = ACTION_CARDS.get(card_id)
        reward = cdef.rider_reward if cdef is not None else "vp"
        pl = self.state.players[fid]

        if reward == "vp":
            self._emit("VP_CHANGED", fid, {"faction": fid.value, "delta": 1, "reason": "imperial_rider"})
            return

        if reward == "command_tokens":
            gain = min(3, self._command_token_room(fid))
            if gain > 0:
                self._emit(
                    "TOKENS_UPDATED",
                    fid,
                    {
                        "faction": fid.value,
                        "tactic": pl.tactic_tokens + gain,
                        "fleet": pl.fleet_tokens,
                        "strategy": pl.strategy_tokens,
                    },
                )
            return

        if reward == "diplomacy_lock":
            controlled_sids = sorted(
                sid for sid, s in self.state.systems.items() if any(p.owner == fid for p in s.planets)
            )
            if not controlled_sids:
                return
            req_sid = params.get("system_id")
            if req_sid in controlled_sids:
                target_sid = str(req_sid)
            else:
                # Deterministic fallback: highest-value controlled system (Mecatol first if controlled)
                target_sid = max(
                    controlled_sids,
                    key=lambda sid: (
                        1 if sid == "18_mecatol" else 0,
                        sum(p.resources + p.influence for p in self.state.systems[sid].planets if p.owner == fid),
                        sid,
                    ),
                )
            for other in self._factions_by_seat():
                if other != fid and self._source_command_token(other, target_sid):
                    self._emit("COMMAND_TOKEN_PLACED", other, {"faction": other.value, "system_id": target_sid})
            return

        if reward == "politics":
            self._draw_action_cards(fid, 3)
            self._emit("SPEAKER_CHANGED", fid, {"new_speaker": fid.value})
            return

        if reward == "space_dock":
            if count_player_plastic(self.state, fid, UnitType.SPACE_DOCK) >= 3:
                return
            cands = [
                p
                for p in controlled_planets(self.state, fid)
                if self._can_place_structure(fid, p.planet_id, UnitType.SPACE_DOCK)
            ]
            if not cands:
                return
            req_pid = params.get("planet_id")
            chosen_p = next((p for p in cands if p.planet_id == req_pid), None)
            if chosen_p is None:
                chosen_p = max(cands, key=lambda p: (p.resources, p.influence, p.planet_id))
            self._place_structure_if_legal(fid, chosen_p.planet_id, UnitType.SPACE_DOCK, place_token=False)
            return

        if reward == "trade_goods":
            self._emit("TRADE_GOODS_CHANGED", fid, {"faction": fid.value, "delta": 5})
            return

        if reward == "dreadnought":
            if count_player_plastic(self.state, fid, UnitType.DREADNOUGHT) >= 5:
                return
            fleet_lim = self._fleet_supply_limit(fid)
            valid_sids: list[str] = []
            for sid in sorted(self.state.systems.keys()):
                s = self.state.systems[sid]
                fl = s.space_units.get(fid)
                if not fl or fl.total_ships() <= 0:
                    continue
                enemy_present = any(o != fid and ofl.total_ships() > 0 for o, ofl in s.space_units.items())
                if not enemy_present and fl.total_non_fighter_ships() < fleet_lim:
                    valid_sids.append(sid)
            if not valid_sids:
                return
            req_sid = params.get("system_id")
            target_sid = str(req_sid) if req_sid in valid_sids else valid_sids[0]
            sys_obj = self.state.systems[target_sid]
            pid_ref = sys_obj.planets[0].planet_id if sys_obj.planets else ""
            self._emit(
                "UNITS_PRODUCED",
                fid,
                {
                    "faction": fid.value,
                    "system_id": target_sid,
                    "planet_id": pid_ref,
                    "units": {UnitType.DREADNOUGHT.value: 1},
                    "spent_planets": [],
                    "spent_tg": 0,
                },
            )
            return

        if reward == "technology":
            elig = self._eligible_techs(fid)
            if not elig:
                return
            req_tid = params.get("tech_id")
            chosen_tid = str(req_tid) if req_tid in elig else elig[0]
            self._research_tech_with_laws(fid, chosen_tid, [], 0)
            return

    # ------------------------------------------------------------------
    # Shared Helpers & Victory Checks
    # ------------------------------------------------------------------

    def _draw_action_cards(self, faction: FactionId, count: int) -> None:
        for _ in range(count):
            if not self.state.action_card_deck and self.state.action_card_discard:
                reshuffled = list(self.state.action_card_discard)
                self._rng.shuffle(reshuffled)
                self._emit("ACTION_CARD_DECK_RESHUFFLED", None, {"new_deck": reshuffled})
            if self.state.action_card_deck:
                cid = self.state.action_card_deck[0]
                self._emit("ACTION_CARD_DRAWN", faction, {"faction": faction.value, "card_ids": [cid]})

    def _replenish_commodities(self, faction: FactionId) -> None:
        max_c = FACTIONS[faction].commodities
        # Check if another player holds this faction's Trade Agreement promissory note!
        ta_note = f"{faction.value}:{PromissoryNoteType.TRADE_AGREEMENT.value}"
        holder = next(
            (other for other, pl in self.state.players.items() if other != faction and ta_note in pl.promissory_notes_held),
            None,
        )
        if holder is not None:
            self._emit("TRADE_AGREEMENT_TRIGGERED", holder, {"holder": holder.value, "issuer": faction.value, "amount": max_c})
            self._emit("TRADE_GOODS_CHANGED", holder, {"faction": holder.value, "delta": max_c})
            self._emit("COMMODITIES_CHANGED", faction, {"faction": faction.value, "value": 0})
            self._emit("PROMISSORY_NOTE_RETURNED", holder, {"note": ta_note, "holder": holder.value, "issuer": faction.value})
        else:
            self._emit("COMMODITIES_CHANGED", faction, {"faction": faction.value, "value": max_c})

        # Minister of Commerce: after the OWNER replenishes commodities, they gain 1 TG per neighbor.
        for law in self.state.active_laws:
            if law.agenda_id == "minister_of_commerce" and law.elected_outcome == faction.value:
                n_neighbors = len(get_neighbors(self.state, faction))
                if n_neighbors > 0:
                    self._emit(
                        "TRADE_GOODS_CHANGED",
                        faction,
                        {"faction": faction.value, "delta": n_neighbors, "reason": "minister_of_commerce"},
                    )

    def _tech_specialty_planets(self, faction: FactionId, tech_id: str, exclude: list[str] | None = None) -> list[str]:
        """Specialty planets to exhaust for `tech_id`'s unmet prerequisites ([] if none / not satisfiable)."""
        spec = tech_specialty_planets_to_exhaust(
            self.state,
            faction,
            tech_id,
            set(self.state.players[faction].technologies),
            exclude=exclude or [],
            ignore_one_non_upgrade_prereq=(faction == FactionId.JOL_NAR),
        )
        return spec or []

    def _tech_payment(self, faction: FactionId, tech_id: str, cost: int) -> tuple[list[str], list[str], int] | None:
        return tech_research_payment(self.state, faction, tech_id, cost)

    def _research_tech_with_laws(
        self,
        faction: FactionId,
        tech_id: str,
        spent_planets: list[str],
        spent_tg: int,
        specialty_planets: list[str] | None = None,
    ) -> None:
        if specialty_planets is None:
            specialty_planets = self._tech_specialty_planets(faction, tech_id, exclude=spent_planets)
        self._emit(
            "TECH_RESEARCHED",
            faction,
            {
                "faction": faction.value,
                "tech_id": tech_id,
                "spent_planets": spent_planets,
                "spent_tg": spent_tg,
                "specialty_planets": specialty_planets,
            },
        )
        if any(law.agenda_id == "anti_intellectual_revolution" for law in self.state.active_laws):
            ready = [p.planet_id for p in controlled_planets(self.state, faction) if not p.exhausted]
            if ready:
                self._emit("PLANETS_EXHAUSTED", faction, {"faction": faction.value, "planet_ids": [ready[0]]})
        # Jol-Nar Research Agreement: non-faction tech researched by Jol-Nar may be copied by holder
        if faction == FactionId.JOL_NAR and TECHNOLOGIES[tech_id].faction is None:
            ra_note = f"{FactionId.JOL_NAR.value}:{PromissoryNoteType.RESEARCH_AGREEMENT.value}"
            ra_holder = None
            ra_granted_tid = tech_id
            for f in self._clockwise_from(self._factions_by_seat(), faction)[1:]:
                if ra_note not in self.state.players[f].promissory_notes_held:
                    continue
                # Map generic unit upgrade to the holder's faction replacement if one exists (LRR 90)
                resolved_tid = next(
                    (
                        ftid
                        for ftid, ftdef in TECHNOLOGIES.items()
                        if ftdef.faction == f and ftdef.replaces_tech == tech_id
                    ),
                    tech_id,
                )
                if resolved_tid not in self.state.players[f].technologies:
                    ra_holder = f
                    ra_granted_tid = resolved_tid
                break
            if ra_holder is not None:
                self._push_reactive_window(
                    TimingWindow.AFTER_TECH_RESEARCHED.value,
                    [{"player_id": ra_holder.value, "options": ["research_agreement"]}],
                    {"tech_id": ra_granted_tid, "issuer": FactionId.JOL_NAR.value},
                )

    def _total_secrets_count(self, faction: FactionId) -> int:
        pl = self.state.players[faction]
        scored_secrets = sum(
            1
            for oid in pl.scored_objectives
            if oid in OBJECTIVES
            and OBJECTIVES[oid].stage in (ObjectiveStage.SECRET_ACTION, ObjectiveStage.SECRET_STATUS)
        )
        return len(pl.secret_objectives) + scored_secrets

    def _can_place_structure(self, faction: FactionId, planet_id: str, unit_type: UnitType) -> bool:
        found = self.state.find_planet(planet_id)
        if found is None:
            return False
        _, planet = found
        if planet.owner != faction:
            return False
        spec = get_unit_spec(unit_type, faction, set(self.state.players[faction].technologies))
        if spec.plastic_limit is not None and count_player_plastic(self.state, faction, unit_type) >= spec.plastic_limit:
            return False
        if unit_type == UnitType.SPACE_DOCK and planet.unit_count(UnitType.SPACE_DOCK) >= 1:
            return False
        if unit_type == UnitType.PDS and planet.unit_count(UnitType.PDS) >= 2:
            return False
        return True

    def _place_structure_if_legal(
        self, faction: FactionId, planet_id: str, unit_type: UnitType, place_token: bool
    ) -> None:
        if not self._can_place_structure(faction, planet_id, unit_type):
            return
        found = self.state.find_planet(planet_id)
        assert found is not None
        sys, _ = found
        if place_token:
            place_token = self._source_command_token(faction, sys.system_id)
        self._emit(
            "STRUCTURE_PLACED",
            faction,
            {"faction": faction.value, "system_id": sys.system_id, "planet_id": planet_id, "unit_type": unit_type.value, "place_token": place_token},
        )

    def _peace_accords_candidates(self, faction: FactionId) -> list[str]:
        """Planets Xxcha's Peace Accords may claim, in deterministic (system id, planet order) order."""
        my_sys_ids = {sid for sid, s in self.state.systems.items() if any(p.owner == faction for p in s.planets)}
        adj_ids: set[str] = set(my_sys_ids)
        for sid in my_sys_ids:
            adj_ids.update(get_adjacent_systems(self.state, sid, include_wormholes=True))
        return [
            p.planet_id
            for sid in sorted(adj_ids)
            for p in self.state.systems[sid].planets
            if p.planet_id != "mecatol_rex" and p.owner is None and p.unit_count(UnitType.INFANTRY) == 0
        ]

    def _peace_accords_choice(self, faction: FactionId, params: dict[str, Any]) -> str | None:
        """Validate the optional `peace_accords_planet` param (Xxcha only); default: first candidate."""
        if faction != FactionId.XXCHA:
            return None
        cands = self._peace_accords_candidates(faction)
        req = _param_choice(params, "peace_accords_planet", cands, "Peace Accords planet (unowned, no units, adjacent)")
        return req if req is not None else (cands[0] if cands else None)

    def _publicize_weapon_schematics_active(self) -> bool:
        return any(law.agenda_id == "publicize_weapon_schematics" for law in self.state.active_laws)

    def _ignore_war_sun_prereqs(self) -> bool:
        return self._publicize_weapon_schematics_active() and any(
            "war_sun" in p.technologies or "prototype_war_sun_ii" in p.technologies
            for p in self.state.players.values()
        )

    def _combat_sustain_blocked(self, cb: CombatContext, faction: FactionId) -> bool:
        """Whether `faction` cannot use Sustain Damage in this combat round (Mentak Fourth Moon)."""
        if faction == FactionId.MENTAK:
            return False
        return cb.mentak_fourth_moon_active or is_sustain_blocked(self.state, faction, cb.system_id)

    def _action_card_hand_limit(self) -> int:
        if any(law.agenda_id == "executive_sanctions" for law in self.state.active_laws):
            return 3
        return ACTION_CARD_HAND_LIMIT

    def _claim_planet(
        self,
        faction: FactionId,
        planet_id: str,
        *,
        previous_owner: FactionId | None,
        set_infantry: int | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "faction": faction.value,
            "planet_id": planet_id,
            "previous_owner": previous_owner.value if previous_owner is not None else None,
        }
        if set_infantry is not None:
            payload["set_infantry"] = set_infantry
        self._emit("PLANET_CLAIMED", faction, payload)
        if previous_owner != faction and any(
            law.agenda_id == "minister_of_exploration" and law.elected_outcome == faction.value
            for law in self.state.active_laws
        ):
            self._emit("TRADE_GOODS_CHANGED", faction, {"faction": faction.value, "delta": 1, "reason": "minister_of_exploration"})
        if (
            faction == FactionId.WINNU
            and planet_id == "mecatol_rex"
            and previous_owner != FactionId.WINNU
            and self.state.tactical is not None
            and self.state.tactical.active_player == FactionId.WINNU
        ):
            self._mark_tactical_flag("winnu_reclamation_pending", True)
        if previous_owner != faction and "integrated_economy" in self.state.players[faction].technologies:
            found_ie = self.state.find_planet(planet_id)
            if found_ie is not None:
                ie_sys, ie_planet = found_ie
                if ie_planet.resources >= 1:
                    pl_ie = self.state.players[faction]
                    ie_budget = (
                        ready_resources(self.state, faction)
                        + pl_ie.trade_goods
                        + (1 if "sarween_tools" in pl_ie.technologies else 0)
                    )
                    if ie_budget >= 1:
                        self._push_reactive_window(
                            TimingWindow.AFTER_PLANET_CLAIMED.value,
                            [{"player_id": faction.value, "options": ["integrated_economy"]}],
                            {"planet_id": planet_id, "system_id": ie_sys.system_id, "max_cost": ie_planet.resources},
                        )

    def _apply_xxcha_peace_accords(self, faction: FactionId, planet_id: str | None = None) -> None:
        cands = self._peace_accords_candidates(faction)
        target = planet_id if planet_id in cands else (cands[0] if cands else None)
        if target is not None:
            self._claim_planet(faction, target, previous_owner=None)

    def _try_score_action_secret(self, faction: FactionId, objective_id: str) -> None:
        pl = self.state.players[faction]
        if objective_id in pl.secret_objectives and objective_id not in pl.scored_objectives:
            self._emit(
                "OBJECTIVE_SCORED",
                faction,
                {"faction": faction.value, "objective_id": objective_id, "vp_gained": OBJECTIVES[objective_id].vp, "spent_planets": [], "spent_tg": 0, "spent_tactic": 0, "spent_strategy": 0},
            )
            self._check_victory()

    def _validate_objective_spend(
        self,
        faction: FactionId,
        objective_id: str,
        sp: list[str],
        stg: int,
        stac: int,
        sstr: int,
    ) -> str | None:
        """Strictly validate an explicit objective payment. Returns an error message or None.

        Only the spend type the objective requires may be used; planets must be controlled and ready; amounts
        must be payable; payment must be exact (token/TG costs) or minimal (planets: no redundant planet and no
        trade goods beyond what the planets leave uncovered).
        """
        obj = OBJECTIVES[objective_id]
        pl = self.state.players[faction]
        if obj.spend_resources > 0 or obj.spend_influence > 0:
            kind = "resources" if obj.spend_resources > 0 else "influence"
            cost = obj.spend_resources or obj.spend_influence
            if stac or sstr:
                return f"'{objective_id}' costs {kind}; command tokens cannot be spent on it."
            ok, msg = validate_spend(self.state, faction, sp, stg, cost, kind)
            if not ok:
                return msg

            def _val(pid: str) -> int:
                planet = self.state.find_planet(pid)[1]  # type: ignore[index]
                return planet.resources if kind == "resources" else planet.influence

            tg_val = tg_spend_value(self.state, faction)
            planet_total = sum(_val(pid) for pid in sp)
            max_tg = math.ceil(max(0, cost - planet_total) / tg_val)
            if stg > max_tg:
                return f"Overpayment: at most {max_tg} trade goods are needed with those planets."
            for pid in sp:
                if planet_total - _val(pid) + stg * tg_val >= cost:
                    return f"Overpayment: planet '{pid}' is not needed to pay {cost} {kind}."
            return None
        if obj.spend_trade_goods > 0:
            if sp or stac or sstr:
                return f"'{objective_id}' costs exactly {obj.spend_trade_goods} trade goods; nothing else can be spent."
            if stg != obj.spend_trade_goods:
                return f"'{objective_id}' costs exactly {obj.spend_trade_goods} trade goods (got {stg})."
            if stg > pl.trade_goods:
                return f"You only have {pl.trade_goods} trade goods."
            return None
        if obj.spend_tokens > 0:
            if sp or stg:
                return f"'{objective_id}' costs {obj.spend_tokens} command tokens; planets/trade goods cannot be spent."
            if stac + sstr != obj.spend_tokens:
                return f"'{objective_id}' costs exactly {obj.spend_tokens} command tokens (got {stac + sstr})."
            if stac > pl.tactic_tokens or sstr > pl.strategy_tokens:
                return "You do not have that many tactic/strategy tokens."
            return None
        return f"'{objective_id}' has no cost: do not provide spend_* fields."

    def _auto_pay_and_score_objective(
        self,
        faction: FactionId,
        objective_id: str,
        spend_planets: list[str] | None = None,
        spend_tg: int = 0,
        spend_tactic: int = 0,
        spend_strategy: int = 0,
    ) -> None:
        obj = OBJECTIVES[objective_id]
        pl = self.state.players[faction]
        explicit = bool(spend_planets or spend_tg or spend_tactic or spend_strategy)
        if explicit and self._validate_objective_spend(
            faction, objective_id, list(spend_planets or []), spend_tg, spend_tactic, spend_strategy
        ) is None:
            self._emit(
                "OBJECTIVE_SCORED",
                faction,
                {"faction": faction.value, "objective_id": objective_id, "vp_gained": obj.vp, "spent_planets": list(spend_planets or []), "spent_tg": spend_tg, "spent_tactic": spend_tactic, "spent_strategy": spend_strategy},
            )
            return
        # Auto-pay: only the spend type the objective needs, chosen by the engine.
        sp: list[str] = []
        stg = 0
        stac = 0
        sstr = 0

        if obj.spend_resources > 0:
            ok, _ = validate_spend(self.state, faction, sp, stg, obj.spend_resources, "resources")
            if not ok:
                pay = select_planets_for_spend(self.state, faction, obj.spend_resources, "resources")
                if pay is None:
                    return
                sp, stg = pay
        elif obj.spend_influence > 0:
            ok, _ = validate_spend(self.state, faction, sp, stg, obj.spend_influence, "influence")
            if not ok:
                pay = select_planets_for_spend(self.state, faction, obj.spend_influence, "influence")
                if pay is None:
                    return
                sp, stg = pay
        elif obj.spend_trade_goods > 0:
            if pl.trade_goods < obj.spend_trade_goods:
                return
            stg = obj.spend_trade_goods
        elif obj.spend_tokens > 0:
            stac = min(pl.tactic_tokens, obj.spend_tokens)
            sstr = obj.spend_tokens - stac
            if sstr > pl.strategy_tokens:
                return

        self._emit(
            "OBJECTIVE_SCORED",
            faction,
            {"faction": faction.value, "objective_id": objective_id, "vp_gained": obj.vp, "spent_planets": sp, "spent_tg": stg, "spent_tactic": stac, "spent_strategy": sstr},
        )

    def _compute_rankings(self) -> list[FactionId]:
        """SPEC §3.1 ranking chain: VP -> objectives scored -> controlled planets -> Trade Goods -> initiative
        order (lowest initiative number held; if neither holds a card, clockwise from the speaker)."""
        seat_order = self._clockwise_from(self._factions_by_seat(), self.state.speaker)
        return sorted(
            self.state.players.keys(),
            key=lambda f: (
                -self.state.players[f].vp,
                -len(self.state.players[f].scored_objectives),
                -len(controlled_planets(self.state, f)),
                -self.state.players[f].trade_goods,
                self.state.players[f].lowest_initiative(),
                seat_order.index(f),
            ),
        )

    def _initiative_tiebreak(self, tied: list[FactionId]) -> FactionId:
        """LRR 98.7: earliest in initiative order among `tied`; if nobody holds a strategy card, the player
        nearest the speaker (including the speaker) in clockwise order."""
        if any(self.state.players[f].strategy_cards for f in tied):
            seat_order = self._clockwise_from(self._factions_by_seat(), self.state.speaker)
            return min(tied, key=lambda f: (self.state.players[f].lowest_initiative(), seat_order.index(f)))
        seat_order = self._clockwise_from(self._factions_by_seat(), self.state.speaker)
        return min(tied, key=seat_order.index)

    def _check_victory(self) -> bool:
        """End the game if someone reached the VP threshold. Callers must invoke this after *all* VP gains that
        happen simultaneously have been applied; ties at/over the threshold are broken by LRR 98.7."""
        if self.state.phase == Phase.GAME_OVER:
            return True
        winners = [f for f, pl in self.state.players.items() if pl.vp >= self.state.vp_to_win]
        if winners:
            self._end_game("vp_threshold_reached", winner=self._initiative_tiebreak(sorted(winners, key=lambda f: f.value)))
            return True
        return False

    def _end_game(self, reason: str, winner: FactionId | None = None) -> None:
        rankings = self._compute_rankings()
        if winner is not None and rankings[0] != winner:
            rankings = [winner] + [f for f in rankings if f != winner]
        self._emit(
            "GAME_ENDED",
            rankings[0],
            {"winner": rankings[0].value, "final_rankings": [f.value for f in rankings], "reason": reason},
        )
