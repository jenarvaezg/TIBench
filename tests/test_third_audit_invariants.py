"""Third audit (item 43): per-step invariant checker over bot games and garbage-action fuzzing.

Bounded versions of the soak/fuzz runs used during the audit (the full runs played >=300 games per player count).
"""

from __future__ import annotations

import collections
import random
import typing
from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from tibench.bots import HeuristicBot, RandomBot
from tibench.bots.base import safe_fallback_action
from tibench.engine import GameEngine
from tibench.engine.models import ActionCommand
from tibench.rules.cards import ACTION_CARDS, AGENDAS, OBJECTIVES
from tibench.rules.factions import FACTIONS
from tibench.rules.types import SHIP_TYPES, FactionId, Phase, StrategyCardId, UnitType
from tibench.rules.units import BASE_UNIT_SPECS

SUSTAIN = {u for u, s in BASE_UNIT_SPECS.items() if s.sustain_damage}


def state_violations(engine: GameEngine, n_action_cards: int) -> list[str]:
    """Return every invariant broken by the current state (empty list == healthy)."""
    st = engine.state
    out: list[str] = []
    pend = engine.get_pending_decision() if st.phase != Phase.GAME_OVER else None
    combat_sid = st.tactical.combat.system_id if (st.tactical and st.tactical.combat) else None
    plastic: collections.Counter[tuple[FactionId, UnitType]] = collections.Counter()
    for sid, s in st.systems.items():
        if len(set(s.command_tokens)) != len(s.command_tokens):
            out.append(f"dup_command_token:{sid}")
        if sum(1 for fl in s.space_units.values() if fl.total_ships() > 0) > 1 and st.tactical is None:
            out.append(f"two_fleets_outside_tactical:{sid}")
        for f, fl in s.space_units.items():
            for u, c in fl.units.items():
                if c < 0:
                    out.append(f"neg_space_units:{sid}:{u.value}")
                if u in (UnitType.PDS, UnitType.SPACE_DOCK):
                    out.append(f"structure_in_space:{sid}")
                plastic[(f, u)] += c
            for u, c in fl.damaged.items():
                if c > fl.units.get(u, 0) or (u not in SUSTAIN and c > 0):
                    out.append(f"bad_damage:{sid}:{u.value}")
            if fl.count(UnitType.INFANTRY) > 0 and fl.total_ships() == 0 and sid != combat_sid:
                out.append(f"floating_infantry:{sid}")
            if st.tactical is None and fl.total_non_fighter_ships() > engine._fleet_supply_limit(f):
                out.append(f"fleet_supply:{sid}:{f.value}")
        for p in s.planets:
            for u, c in p.units.items():
                if c < 0 or (c > 0 and p.owner is None) or u in SHIP_TYPES:
                    out.append(f"bad_planet_units:{p.planet_id}:{u.value}")
                if p.owner is not None:
                    plastic[(p.owner, u)] += c
            if p.unit_count(UnitType.SPACE_DOCK) > 1 or p.unit_count(UnitType.PDS) > 2:
                out.append(f"structure_limit:{p.planet_id}")
    for (f, u), c in plastic.items():
        lim = BASE_UNIT_SPECS[u].plastic_limit
        if lim is not None and c > lim:
            out.append(f"plastic:{f.value}:{u.value}")
    n_ac = len(st.action_card_deck) + len(st.action_card_discard)
    notes: collections.Counter[str] = collections.Counter()
    for f, pl in st.players.items():
        for k in ("tactic_tokens", "fleet_tokens", "strategy_tokens", "trade_goods", "commodities", "vp"):
            if getattr(pl, k) < 0:
                out.append(f"neg_{k}:{f.value}")
        if pl.commodities > FACTIONS[f].commodities:
            out.append(f"commodities_cap:{f.value}")
        board_tokens = sum(1 for s in st.systems.values() if f in s.command_tokens)
        if pl.tactic_tokens + pl.fleet_tokens + pl.strategy_tokens + board_tokens > 16:
            out.append(f"command_token_limit:{f.value}")
        n_ac += len(pl.action_cards)
        if len(pl.action_cards) > 7 and not (pend is not None and pend.kind == "discard_action_cards"):
            out.append(f"hand_limit:{f.value}")
        if len(set(pl.scored_objectives)) != len(pl.scored_objectives) or len(set(pl.technologies)) != len(pl.technologies):
            out.append(f"duplicates:{f.value}")
        notes.update(pl.promissory_notes_held)
        if set(pl.exhausted_strategy_cards) - set(pl.strategy_cards):
            out.append(f"exhausted_not_held:{f.value}")
    if any(c > 1 for c in notes.values()):
        out.append("dup_promissory")
    if n_ac != n_action_cards:
        out.append(f"action_card_conservation:{n_ac}!={n_action_cards}")
    return out


def _agents(eng: GameEngine, seed: int) -> dict[FactionId, Any]:
    return {
        f: (HeuristicBot(seed=seed * 31 + i) if i % 2 == 0 else RandomBot(seed=seed * 31 + i))
        for i, f in enumerate(eng.state.players)
    }


def _n_action_cards(eng: GameEngine) -> int:
    st = eng.state
    return len(st.action_card_deck) + len(st.action_card_discard) + sum(len(p.action_cards) for p in st.players.values())


@pytest.mark.parametrize(("seed", "n"), [(s, n) for s in range(11, 17) for n in (4, 6)])
def test_mixed_bot_games_keep_invariants_after_every_step(seed: int, n: int) -> None:
    eng = GameEngine.create(f"inv_{seed}_{n}", seed=seed, num_players=n, hash_events=False)
    agents = _agents(eng, seed)
    n_ac = _n_action_cards(eng)
    steps = 0
    while eng.state.phase != Phase.GAME_OVER:
        dec = eng.get_pending_decision()
        assert dec is not None, "no pending decision before GAME_OVER"
        res = eng.step(dec.player_id, agents[dec.player_id].choose_action(eng.state, dec))
        assert res.ok, f"bot chose an illegal action at {dec.kind}: {res.error}"
        assert state_violations(eng, n_ac) == [], (dec.kind, eng.state.round)
        steps += 1
        assert steps < 20000
    assert eng.state.winner is not None and len(eng.state.final_rankings) == n


# ---------------------------------------------------------------------------
# Garbage-action fuzz: rejected actions never raise and never change state or RNG
# ---------------------------------------------------------------------------

_ADAPTER: TypeAdapter[Any] = TypeAdapter(ActionCommand)
_ACTION_MODELS = {
    m.model_fields["action_type"].default: m for m in typing.get_args(typing.get_args(ActionCommand)[0])
}


def _pool(eng: GameEngine) -> list[Any]:
    st = eng.state
    planets = [p.planet_id for s in st.systems.values() for p in s.planets]
    return (
        list(st.systems)[:12] + planets[:12] + [f.value for f in FactionId] + [c.value for c in StrategyCardId]
        + list(ACTION_CARDS)[:10] + list(AGENDAS)[:5] + list(OBJECTIVES)[:5] + [u.value for u in UnitType]
        + ["for", "against", "top", "bottom", "", "x" * 50, "../etc", "nonexistent", "\u0000"]
        + [-5, -1, 0, 1, 2, 3, 7, 99, 10**9, 2.5, True, None]
    )


# Real param / payload keys read by the engine, so garbage dicts reach deep validation code.
_KEYS = [
    "add_fleet", "add_strategy", "add_tactic", "agenda_order", "extra_tokens", "free_players", "gain_pool",
    "new_speaker", "objective_id", "outcome", "pds_planet_id", "peace_accords_planet", "planet_id", "ready_planets",
    "remove_token_system", "retreat_to", "second_tech_id", "structure", "system_id", "target_faction", "tech_id",
    "tokens", "trade_goods", "unit_type", "builds", "redistribute", "tactic", "fleet", "strategy", "units",
    "commodities", "action_cards", "promissory_notes", "from_system", "infantry", "count", "action",
]


def _rand_value(rng: random.Random, pool: list[Any], depth: int = 0) -> Any:
    r = rng.random()
    if depth < 3 and r < 0.15:
        return [_rand_value(rng, pool, depth + 1) for _ in range(rng.randint(0, 3))]
    if depth < 3 and r < 0.35:
        return {
            (rng.choice(_KEYS) if rng.random() < 0.7 else str(rng.choice(pool))): _rand_value(rng, pool, depth + 1)
            for _ in range(rng.randint(0, 4))
        }
    return rng.choice(pool)


def _garbage_action(rng: random.Random, eng: GameEngine) -> Any | None:
    pool = _pool(eng)
    atype = rng.choice(sorted(_ACTION_MODELS))
    for _ in range(40):  # retry the same type so field-rich actions are as frequent as field-less ones
        payload: dict[str, Any] = {"action_type": atype}
        for key in _ACTION_MODELS[atype].model_fields:
            if key != "action_type" and rng.random() < 0.6:
                payload[key] = _rand_value(rng, pool)
        try:
            return _ADAPTER.validate_python(payload)
        except ValidationError:
            continue
    return None


@pytest.mark.parametrize(("seed", "n"), [(s, n) for s in range(21, 25) for n in (4, 6)])
def test_garbage_actions_never_crash_or_mutate(seed: int, n: int) -> None:
    eng = GameEngine.create(f"fuzz_{seed}_{n}", seed=seed, num_players=n, hash_events=False)
    agents = _agents(eng, seed)
    rng = random.Random(seed)
    accepted_garbage = rejected = 0
    steps = 0
    while eng.state.phase != Phase.GAME_OVER and steps < 1500:
        dec = eng.get_pending_decision()
        assert dec is not None
        if rng.random() < 0.5:
            for _ in range(3):
                act = _garbage_action(rng, eng)
                if act is None:
                    continue
                who = dec.player_id if rng.random() < 0.8 else rng.choice(list(eng.state.players))
                h0, seq0, rng0 = eng.state.compute_state_hash(), eng.state.event_seq, eng._rng.getstate()
                res = eng.step(who, act)  # must never raise
                if res.ok:
                    accepted_garbage += 1  # a random action can happen to be legal; then play continues from there
                    break
                rejected += 1
                assert eng.state.event_seq == seq0 and eng.state.compute_state_hash() == h0
                assert eng._rng.getstate() == rng0
            dec = eng.get_pending_decision()
            if dec is None:
                break
        res = eng.step(dec.player_id, agents[dec.player_id].choose_action(eng.state, dec))
        if not res.ok:
            res = eng.step(dec.player_id, safe_fallback_action(eng.state, dec))
        assert res.ok
        steps += 1
    assert rejected > 100
