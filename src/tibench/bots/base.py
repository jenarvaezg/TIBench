"""Common agent protocol, safe fallback, and match runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from tibench.engine.combat import auto_assign_hits
from tibench.engine.models import (
    ActionCommand,
    AuthoritativeState,
    CombatDecisionAction,
    CommitGroundForcesAction,
    DiscardActionCardsAction,
    EndNegotiationAction,
    MoveShipsAction,
    PassTurnAction,
    PendingDecision,
    PlayReactiveAction,
    ProduceUnitsAction,
    RedistributeTokensAction,
    ResolveSecondaryAction,
    RespondTransactionAction,
    ScoreObjectiveAction,
    SelectStrategyCardAction,
    StrategicAction,
    VoteAgendaAction,
)
from tibench.engine.replay import MatchLogger
from tibench.engine.state_machine import GameEngine
from tibench.rules.types import FactionId, Phase, StrategyCardId


class AgentProtocol(Protocol):
    name: str

    def choose_action(
        self,
        state: AuthoritativeState,
        decision: PendingDecision,
    ) -> ActionCommand: ...


def safe_fallback_action(state: AuthoritativeState, decision: PendingDecision) -> ActionCommand:
    """Return a guaranteed-legal fallback action for any PendingDecision."""
    pid = decision.player_id
    kind = decision.kind
    pl = state.players[pid]

    if kind == "select_strategy_card":
        avail = decision.context["available_cards"]
        return SelectStrategyCardAction(card_id=StrategyCardId(avail[0]))

    if kind == "action_turn":
        if pl.has_unexhausted_strategy_card():
            unex = [c for c in pl.strategy_cards if c not in pl.exhausted_strategy_cards]
            return StrategicAction(card_id=unex[0])
        return PassTurnAction()

    if kind == "combat_assign_hits":
        sys = state.systems[decision.context["system_id"]]
        fl = sys.space_units.get(pid)
        hits = decision.context["hits"]
        nf_only = decision.context.get("non_fighter_only", False)
        sb = bool(decision.context.get("sustain_blocked", False))
        if fl is None:
            return CombatDecisionAction(assign_hits=[])
        pws = any(law.agenda_id == "publicize_weapon_schematics" for law in state.active_laws)
        assign = auto_assign_hits(
            fl, pid, set(pl.technologies), hits, nf_only, sustain_blocked=sb, ruleset=state.ruleset, publicize_weapon_schematics=pws
        )
        return CombatDecisionAction(assign_hits=assign)

    if kind == "combat_retreat":
        return CombatDecisionAction(retreat_to=None)

    if kind == "move_ships":
        return MoveShipsAction(moves=[])

    if kind == "play_reactive":
        return PlayReactiveAction(play=False)

    if kind == "discard_action_cards":
        # Deterministic default: discard the oldest cards in hand down to the limit.
        hand = list(decision.context.get("hand", []))
        excess = int(decision.context.get("excess", 1))
        return DiscardActionCardsAction(card_ids=hand[:max(1, excess)])

    if kind == "respond_transaction":
        tx_id = decision.context["transaction"]["transaction_id"]
        return RespondTransactionAction(transaction_id=tx_id, accept=False)

    if kind == "negotiation_window":
        return EndNegotiationAction()

    if kind == "commit_ground_forces":
        return CommitGroundForcesAction(landings=[])

    if kind == "produce_units":
        return ProduceUnitsAction(builds=[])

    if kind == "resolve_secondary":
        return ResolveSecondaryAction(card_id=StrategyCardId(decision.context["card_id"]), accept=False)

    if kind == "score_objective":
        return ScoreObjectiveAction()

    if kind == "redistribute_tokens":
        total = decision.context["total_tokens"]
        max_fleet = decision.context["max_fleet"]
        fleet = min(max_fleet, max(2, pl.fleet_tokens), total)
        rem = total - fleet
        strat = min(2, rem)
        tactic = rem - strat
        return RedistributeTokensAction(tactic=tactic, fleet=fleet, strategy=strat)

    if kind == "vote_agenda":
        return VoteAgendaAction(outcome=None, exhausted_planets=[])

    return PassTurnAction()


@dataclass
class MatchSummary:
    match_id: str
    seed: int
    num_players: int
    rounds_played: int
    total_decisions: int
    total_events: int
    illegal_attempts: int
    fallbacks_used: int
    winner: FactionId
    final_rankings: list[FactionId]
    vps: dict[FactionId, int]


def run_match(
    engine: GameEngine,
    agents: dict[FactionId, AgentProtocol],
    logger: MatchLogger | None = None,
    max_retries: int = 3,
    max_decisions: int = 5000,
) -> MatchSummary:
    """Execute a complete match to GAME_OVER, optionally logging every event to .jsonl."""
    if logger is not None:
        logger.write_header(
            engine.state,
            agent_labels={f.value: a.name for f, a in agents.items()},
        )

    total_decisions = 0
    total_events = 0
    illegal_attempts = 0
    fallbacks_used = 0
    last_logged_round = engine.state.round

    while engine.state.phase != Phase.GAME_OVER:
        if total_decisions >= max_decisions:
            raise RuntimeError(
                f"Match {engine.state.match_id} exceeded safety cap of {max_decisions} decisions "
                f"(round={engine.state.round}, phase={engine.state.phase})."
            )
        dec = engine.get_pending_decision()
        if dec is None:
            break

        agent = agents[dec.player_id]
        result = None
        for _attempt in range(max_retries):
            action = agent.choose_action(engine.state, dec)
            result = engine.step(dec.player_id, action)
            if result.ok:
                break
            illegal_attempts += 1

        if result is None or not result.ok:
            fallbacks_used += 1
            fb = safe_fallback_action(engine.state, dec)
            result = engine.step(dec.player_id, fb)
            if not result.ok:
                raise RuntimeError(
                    f"Fallback action failed on {dec.kind} for {dec.player_id}: {result.error}"
                )

        total_decisions += 1
        total_events += len(result.events)

        if logger is not None:
            logger.write_step(engine, result.events)
            if engine.state.round != last_logged_round or engine.state.phase == Phase.GAME_OVER:
                logger.write_round_snapshot(engine.state)
                last_logged_round = engine.state.round

    assert engine.state.winner is not None
    return MatchSummary(
        match_id=engine.state.match_id,
        seed=engine.state.seed,
        num_players=engine.state.num_players,
        rounds_played=engine.state.round,
        total_decisions=total_decisions,
        total_events=total_events,
        illegal_attempts=illegal_attempts,
        fallbacks_used=fallbacks_used,
        winner=engine.state.winner,
        final_rankings=list(engine.state.final_rankings),
        vps={f: pl.vp for f, pl in engine.state.players.items()},
    )
