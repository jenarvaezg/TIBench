"""Async match runner supporting mixed Variant B LLMAgents and local baseline bots."""

from __future__ import annotations

from tibench.bots.base import AgentProtocol, safe_fallback_action
from tibench.engine.replay import MatchLogger
from tibench.engine.state_machine import GameEngine
from tibench.harness.adapters import HarnessInfraError
from tibench.harness.agent import LLMAgent
from tibench.harness.metrics import HarnessMatchReport, PlayerHarnessMetrics
from tibench.rules.types import FactionId, Phase


async def run_harness_match(
    engine: GameEngine,
    participants: dict[FactionId, LLMAgent | AgentProtocol],
    logger: MatchLogger | None = None,
    max_decisions: int = 6000,
    *,
    write_header: bool = True,
) -> HarnessMatchReport:
    """Run a complete match with any mix of Variant B LLMAgents and local bots.

    Raises `HarnessInfraError` (no fallback move is made) when an LLM call fails for infrastructure reasons.
    """
    if logger is not None and write_header:
        logger.write_header(
            engine.state,
            agent_labels={f.value: p.name for f, p in participants.items()},
        )

    bot_metrics: dict[FactionId, PlayerHarnessMetrics] = {}
    llm_agents: list[LLMAgent] = []
    for fid, participant in participants.items():
        if isinstance(participant, LLMAgent):
            llm_agents.append(participant)
        else:
            bot_metrics[fid] = PlayerHarnessMetrics(
                faction=fid,
                provider="local_bot",
                model_id=participant.name,
            )

    total_decisions = 0
    total_events = 0
    last_logged_round = engine.state.round
    # Track remaining auxiliary budget per diplomacy_window_id & player so propose_transaction resumes cleanly
    turn_budget_state: dict[tuple[str, FactionId], int] = {}

    while engine.state.phase != Phase.GAME_OVER:
        if total_decisions >= max_decisions:
            raise RuntimeError(
                f"Match {engine.state.match_id} exceeded safety cap of {max_decisions} decisions."
            )
        dec = engine.get_pending_decision()
        if dec is None:
            break

        actor = participants[dec.player_id]
        if isinstance(actor, LLMAgent):
            bkey = (engine.state.diplomacy_window_id, dec.player_id)
            rem_b = turn_budget_state.get(bkey, actor.max_aux_calls_per_turn)
            try:
                result, new_b = await actor.act(engine, dec, logger=logger, aux_budget_remaining=rem_b)
            except HarnessInfraError as exc:
                # Infra failure is not a move: flush events already applied (e.g. a sent message) and let the
                # caller abort / pause / reschedule the match.
                for agent in llm_agents:
                    agent.observe_events(exc.events, engine.state)
                if logger is not None:
                    for ev in exc.events:
                        logger.write_event(ev)
                raise
            turn_budget_state[bkey] = new_b
        else:
            bm = bot_metrics[dec.player_id]
            bm.total_decisions += 1
            result = None
            for _ in range(3):
                action = actor.choose_action(engine.state, dec)
                result = engine.step(dec.player_id, action)
                if result.ok:
                    break
                bm.illegal_attempts += 1
            if result is None or not result.ok:
                bm.fallbacks_used += 1
                result = engine.step(dec.player_id, safe_fallback_action(engine.state, dec))
                if not result.ok:
                    raise RuntimeError(f"Bot fallback failed on {dec.kind}: {result.error}")

        total_decisions += 1
        total_events += len(result.events)

        for agent in llm_agents:
            agent.observe_events(result.events, engine.state)

        if logger is not None:
            for ev in result.events:
                logger.write_event(ev)
                # Mirror DIPLOMACY_MESSAGE_SENT as a top-level `message` record for viewer & auditing
                if ev.event_type == "DIPLOMACY_MESSAGE_SENT":
                    m = ev.payload["message"]
                    logger.write_message(
                        seq=ev.seq,
                        round_num=ev.round,
                        channel=m["channel"],
                        sender=m["sender"],
                        recipients=m["recipients"],
                        content=m["content"],
                        window_id=m["window_id"],
                    )
            if engine.state.round != last_logged_round or engine.state.phase == Phase.GAME_OVER:
                logger.write_round_snapshot(engine.state)
                last_logged_round = engine.state.round

    assert engine.state.winner is not None
    rankings = list(engine.state.final_rankings)

    per_player: dict[FactionId, PlayerHarnessMetrics] = {}
    for fid, participant in participants.items():
        m = participant.metrics if isinstance(participant, LLMAgent) else bot_metrics[fid]
        m.vp = engine.state.players[fid].vp
        m.rank = rankings.index(fid) + 1
        m.won = fid == engine.state.winner
        per_player[fid] = m

    return HarnessMatchReport(
        match_id=engine.state.match_id,
        seed=engine.state.seed,
        num_players=engine.state.num_players,
        rounds_played=engine.state.round,
        total_decisions=total_decisions,
        total_events=total_events,
        winner=engine.state.winner,
        final_rankings=rankings,
        per_player=per_player,
    )
