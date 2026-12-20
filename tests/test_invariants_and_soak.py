"""Property-based invariant tests, HeuristicBot vs RandomBot calibration, and 1,000-match soak test."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from tibench.bots import AgentProtocol, HeuristicBot, RandomBot, run_match
from tibench.engine import AuthoritativeState, GameEngine
from tibench.engine.map_gen import count_player_plastic
from tibench.rules import BASE_UNIT_SPECS, FactionId, Phase


def assert_state_invariants(state: AuthoritativeState) -> None:
    """Verify strict physical & economic conservation invariants on a finished state."""
    assert state.phase == Phase.GAME_OVER
    assert state.winner is not None
    assert len(state.final_rankings) == state.num_players
    assert set(state.final_rankings) == set(state.players.keys())

    planet_ids: set[str] = set()
    for sys in state.systems.values():
        for p in sys.planets:
            assert p.planet_id not in planet_ids
            planet_ids.add(p.planet_id)
            for u, c in p.units.items():
                assert c >= 0, f"Negative ground unit count {u}={c} on {p.planet_id}"
        for fid, fl in sys.space_units.items():
            for u, c in fl.units.items():
                assert c >= 0, f"Negative space unit count {u}={c} for {fid}"
            for u, dc in fl.damaged.items():
                assert 0 <= dc <= fl.units.get(u, 0), f"Damaged {u}={dc} exceeds count"

    for fid, pl in state.players.items():
        assert pl.vp >= 0
        assert pl.tactic_tokens >= 0
        assert pl.fleet_tokens >= 0
        assert pl.strategy_tokens >= 0
        assert pl.trade_goods >= 0
        assert pl.commodities >= 0
        for utype, spec in BASE_UNIT_SPECS.items():
            if spec.plastic_limit is not None:
                on_board = count_player_plastic(state, fid, utype)
                assert on_board <= spec.plastic_limit, (
                    f"{fid} exceeded plastic limit for {utype}: {on_board} > {spec.plastic_limit}"
                )


@settings(max_examples=25, deadline=None)
@given(
    seed=st.integers(min_value=1, max_value=100_000),
    num_players=st.sampled_from([4, 6]),
    bot_kind=st.sampled_from(["random", "heuristic", "mixed"]),
)
def test_hypothesis_engine_invariants(seed: int, num_players: int, bot_kind: str) -> None:
    eng = GameEngine.create(f"hyp_{seed}_{num_players}", seed=seed, num_players=num_players, hash_events=False)
    agents: dict[FactionId, AgentProtocol] = {}
    for i, f in enumerate(eng.state.players):
        if bot_kind == "random":
            agents[f] = RandomBot(seed=seed + i)
        elif bot_kind == "heuristic":
            agents[f] = HeuristicBot(seed=seed + i)
        else:
            agents[f] = HeuristicBot(seed=seed + i) if i % 2 == 0 else RandomBot(seed=seed + i)

    summary = run_match(eng, agents)
    assert summary.rounds_played <= eng.state.max_rounds
    assert_state_invariants(eng.state)


def test_heuristic_bot_dominates_random_bot() -> None:
    """Calibration: HeuristicBot must win >85% of matches against RandomBot."""
    heuristic_wins = 0
    total_matches = 40
    for i in range(total_matches):
        seed = 5000 + i
        eng = GameEngine.create(f"cal_{i}", seed=seed, num_players=6, hash_events=False)
        factions = list(eng.state.players.keys())
        # Rotate seat of single HeuristicBot vs 5 RandomBots (or 3 vs 3)
        # 1 HeuristicBot vs 5 RandomBots is an even stronger test of strategic skill!
        h_seat = i % 6
        agents: dict[FactionId, AgentProtocol] = {}
        for seat, fid in enumerate(factions):
            if seat == h_seat:
                agents[fid] = HeuristicBot(seed=seed * 7 + seat, name="Heuristic")
            else:
                agents[fid] = RandomBot(seed=seed * 7 + seat, name="Random")
        summary = run_match(eng, agents)
        if summary.winner == factions[h_seat]:
            heuristic_wins += 1

    win_rate = heuristic_wins / total_matches
    assert win_rate >= 0.85, f"Expected HeuristicBot win rate >= 85% vs 5 RandomBots, got {win_rate:.1%} ({heuristic_wins}/{total_matches})"


def test_soak_1000_matches_no_crashes_or_loops() -> None:
    """Phase 1 DoD: Complete 1,000 full 4p and 6p matches with zero crashes, infinite loops, or invariant violations."""
    total_events = 0
    total_decisions = 0
    for i in range(1000):
        num_players = 6 if i % 2 == 0 else 4
        seed = 10_000 + i
        eng = GameEngine.create(f"soak_{i}", seed=seed, num_players=num_players, hash_events=False)
        agents: dict[FactionId, AgentProtocol] = {}
        for seat, fid in enumerate(eng.state.players):
            # Mix RandomBot and HeuristicBot across the 1,000 matches to stress every code path
            if (i + seat) % 3 == 0:
                agents[fid] = HeuristicBot(seed=seed * 13 + seat)
            else:
                agents[fid] = RandomBot(seed=seed * 13 + seat)
        summary = run_match(eng, agents)
        assert_state_invariants(eng.state)
        total_events += summary.total_events
        total_decisions += summary.total_decisions

    assert total_events > 100_000
    assert total_decisions > 50_000
