"""Unit tests for GameEngine determinism, Event Sourcing replay, validation, and PlayerView privacy."""

from __future__ import annotations

from pathlib import Path

from tibench.bots import HeuristicBot, run_match
from tibench.engine import (
    GameEngine,
    MatchLogger,
    PassTurnAction,
    SelectStrategyCardAction,
    TacticalAction,
    UnitMove,
    build_player_view,
    replay_match,
)
from tibench.rules import FactionId, StrategyCardId, UnitType


def test_deterministic_replay_matches_bit_for_bit(tmp_path: Path) -> None:
    log_path = tmp_path / "match_det.jsonl"
    eng1 = GameEngine.create("det_1", seed=2026, num_players=6)
    agents1 = {f: HeuristicBot(seed=100 + i) for i, f in enumerate(eng1.state.players)}
    with MatchLogger(log_path) as logger:
        sum1 = run_match(eng1, agents1, logger=logger)

    # Re-run exact same seed without logger -> identical final state hash
    eng2 = GameEngine.create("det_1", seed=2026, num_players=6)
    agents2 = {f: HeuristicBot(seed=100 + i) for i, f in enumerate(eng2.state.players)}
    sum2 = run_match(eng2, agents2)

    assert sum1.winner == sum2.winner
    assert sum1.vps == sum2.vps
    assert eng1.state.compute_state_hash() == eng2.state.compute_state_hash()

    # Pure Event Sourcing replay from .jsonl must match every intermediate & final hash
    replayed_state, event_count = replay_match(log_path, verify_hashes=True)
    assert event_count == sum1.total_events
    assert replayed_state.compute_state_hash() == eng1.state.compute_state_hash()


def test_player_view_hides_private_information() -> None:
    eng = GameEngine.create("priv", seed=55, num_players=4)
    # Give distinct action cards to two players
    eng.state.players[FactionId.SOL].action_cards = ["sabotage"]
    eng.state.players[FactionId.HACAN].action_cards = ["direct_hit", "veto"]

    sol_view = build_player_view(eng.state, FactionId.SOL)
    assert [c["id"] for c in sol_view["you"]["action_cards"]] == ["sabotage"]
    # Public info exposes only counts, never card IDs or secret objective IDs of rivals
    hacan_pub = sol_view["players_public"]["hacan"]
    assert hacan_pub["action_card_count"] == 2
    assert "action_cards" not in hacan_pub
    assert "secret_objectives" not in hacan_pub


def test_structured_validation_errors() -> None:
    eng = GameEngine.create("val", seed=11, num_players=4)
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "select_strategy_card"

    # Wrong player
    other = next(f for f in eng.state.players if f != dec.player_id)
    res_wrong = eng.step(other, SelectStrategyCardAction(card_id=StrategyCardId.LEADERSHIP))
    assert not res_wrong.ok and res_wrong.error is not None
    assert res_wrong.error.error == "NOT_YOUR_TURN"

    # Complete strategy picks
    for card in StrategyCardId:
        d = eng.get_pending_decision()
        assert d is not None
        r = eng.step(d.player_id, SelectStrategyCardAction(card_id=card))
        assert r.ok

    # In Action Phase, cannot pass before playing strategy card
    d_act = eng.get_pending_decision()
    assert d_act is not None and d_act.kind == "action_turn"
    r_pass = eng.step(d_act.player_id, PassTurnAction())
    assert not r_pass.ok and r_pass.error is not None
    assert r_pass.error.error == "MUST_USE_STRATEGY_CARD_BEFORE_PASS"

    # Capacity violation check: try moving 3 fighters with a Destroyer (capacity 0)
    sol = FactionId.SOL
    if d_act.player_id == sol:
        adj = [
            sid
            for sid in eng.state.systems
            if sid != "home_sol"
            and abs(eng.state.systems[sid].coords[0] - eng.state.systems["home_sol"].coords[0]) <= 1
            and abs(eng.state.systems[sid].coords[1] - eng.state.systems["home_sol"].coords[1]) <= 1
            and abs(
                (eng.state.systems[sid].coords[0] + eng.state.systems[sid].coords[1])
                - (eng.state.systems["home_sol"].coords[0] + eng.state.systems["home_sol"].coords[1])
            )
            <= 1
        ][0]
        r_cap = eng.step(
            sol,
            TacticalAction(
                target_system=adj,
                moves=[
                    UnitMove(
                        from_system="home_sol",
                        units={UnitType.DESTROYER: 1, UnitType.FIGHTER: 3},
                    )
                ],
            ),
        )
        assert not r_cap.ok and r_cap.error is not None
        assert r_cap.error.error == "INSUFFICIENT_CAPACITY"
