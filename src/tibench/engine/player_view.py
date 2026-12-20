"""Filtered, LLM-optimized PlayerView serializer."""

from __future__ import annotations

from typing import Any

from tibench.engine.map_gen import get_adjacent_systems, get_neighbors, hex_distance
from tibench.engine.models import AuthoritativeState, PendingDecision
from tibench.engine.objectives import (
    can_score_objective,
    ready_influence,
    ready_resources,
)
from tibench.rules.cards import ACTION_CARDS, OBJECTIVES
from tibench.rules.factions import FACTIONS
from tibench.rules.types import FactionId, ObjectiveStage


def build_player_view(
    state: AuthoritativeState,
    faction: FactionId,
    decision: PendingDecision | None = None,
) -> dict[str, Any]:
    """Construct the filtered PlayerView that hides other players' secret hands/objectives."""
    me = state.players[faction]
    neighbors = [f.value for f in get_neighbors(state, faction)]

    secret_objs = []
    for oid in me.secret_objectives:
        odef = OBJECTIVES[oid]
        secret_objs.append(
            {
                "id": oid,
                "name": odef.name,
                "stage": odef.stage.value,
                "vp": odef.vp,
                "description": odef.description,
                "scorable_now": can_score_objective(state, faction, oid)
                if odef.stage == ObjectiveStage.SECRET_STATUS
                else False,
            }
        )

    pub_objs = []
    for oid in state.revealed_public_objectives:
        odef = OBJECTIVES[oid]
        scored_by = [f.value for f, pl in state.players.items() if oid in pl.scored_objectives]
        pub_objs.append(
            {
                "id": oid,
                "name": odef.name,
                "stage": odef.stage.value,
                "vp": odef.vp,
                "description": odef.description,
                "scored_by": scored_by,
                "scorable_now_by_you": can_score_objective(state, faction, oid),
            }
        )

    players_public: dict[str, Any] = {}
    for fid, pl in state.players.items():
        players_public[fid.value] = {
            "name": FACTIONS[fid].short_name,
            "seat": pl.seat,
            "vp": pl.vp,
            "passed": pl.passed,
            "tokens": {
                "tactic": pl.tactic_tokens,
                "fleet": pl.fleet_tokens,
                "strategy": pl.strategy_tokens,
            },
            "trade_goods": pl.trade_goods,
            "commodities": pl.commodities,
            "strategy_cards": [
                {"id": c.value, "exhausted": c in pl.exhausted_strategy_cards}
                for c in pl.strategy_cards
            ],
            "technologies": list(pl.technologies),
            "action_card_count": len(pl.action_cards),
            "unscored_secret_count": len(pl.secret_objectives),
            "scored_objectives": list(pl.scored_objectives),
        }

    board: list[dict[str, Any]] = []
    for sid in sorted(state.systems.keys()):
        sys = state.systems[sid]
        planets_json = [
            {
                "id": p.planet_id,
                "name": p.name,
                "res": p.resources,
                "inf": p.influence,
                "trait": p.trait.value if p.trait else None,
                "tech_spec": p.tech_specialty.value if p.tech_specialty else None,
                "owner": p.owner.value if p.owner else None,
                "exhausted": p.exhausted,
                "units": {u.value: c for u, c in p.units.items() if c > 0},
            }
            for p in sys.planets
        ]
        space_json = {
            fid.value: {
                "units": {u.value: c for u, c in fleet.units.items() if c > 0},
                "damaged": {u.value: c for u, c in fleet.damaged.items() if c > 0},
            }
            for fid, fleet in sys.space_units.items()
            if not fleet.is_empty()
        }
        board.append(
            {
                "system_id": sid,
                "coords": list(sys.coords),
                "distance_to_mecatol": hex_distance(sys.coords, (0, 0)),
                "kind": sys.kind,
                "anomaly": sys.anomaly.value if sys.anomaly else None,
                "wormhole": sys.wormhole.value if sys.wormhole else None,
                "adjacent": get_adjacent_systems(state, sid, include_wormholes=True),
                "planets": planets_json,
                "space_units": space_json,
                "command_tokens": [f.value for f in sys.command_tokens],
            }
        )

    view: dict[str, Any] = {
        "match_id": state.match_id,
        "round": state.round,
        "max_rounds": state.max_rounds,
        "phase": state.phase.value,
        "speaker": state.speaker.value,
        "custodians_claimed": state.custodians_claimed,
        "vp_to_win": state.vp_to_win,
        "you": {
            "faction": faction.value,
            "vp": me.vp,
            "tokens": {
                "tactic": me.tactic_tokens,
                "fleet": me.fleet_tokens,
                "strategy": me.strategy_tokens,
            },
            "trade_goods": me.trade_goods,
            "commodities": me.commodities,
            "ready_resources": ready_resources(state, faction),
            "ready_influence": ready_influence(state, faction),
            "neighbors": neighbors,
            "strategy_cards": [
                {"id": c.value, "exhausted": c in me.exhausted_strategy_cards}
                for c in me.strategy_cards
            ],
            "technologies": list(me.technologies),
            "action_cards": [
                {
                    "id": cid,
                    "name": ACTION_CARDS[cid].name,
                    "timing": ACTION_CARDS[cid].timing.value,
                }
                for cid in me.action_cards
                if cid in ACTION_CARDS
            ],
            "secret_objectives": secret_objs,
            "promissory_notes_held": list(me.promissory_notes_held),
        },
        "public_objectives": pub_objs,
        "active_laws": [law.model_dump(mode="json") for law in state.active_laws],
        "players_public": players_public,
        "board": board,
    }
    if decision is not None:
        view["decision"] = decision.model_dump(mode="json")
    return view
