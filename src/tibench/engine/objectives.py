"""Objective evaluation helpers and resource/influence accounting."""

from __future__ import annotations

from collections import Counter

from tibench.engine.map_gen import get_adjacent_systems
from tibench.engine.models import AuthoritativeState, PlanetState
from tibench.rules.cards import OBJECTIVES
from tibench.rules.factions import FACTIONS
from tibench.rules.techs import TECHNOLOGIES
from tibench.rules.types import FactionId, ObjectiveStage, TechColor, WormholeType


def controlled_planets(state: AuthoritativeState, faction: FactionId) -> list[PlanetState]:
    result: list[PlanetState] = []
    for sys in state.systems.values():
        for p in sys.planets:
            if p.owner == faction:
                result.append(p)
    return result


def ready_resources(state: AuthoritativeState, faction: FactionId) -> int:
    return sum(p.resources for p in controlled_planets(state, faction) if not p.exhausted)


def ready_influence(state: AuthoritativeState, faction: FactionId) -> int:
    return sum(p.influence for p in controlled_planets(state, faction) if not p.exhausted)


def controls_home_system(state: AuthoritativeState, faction: FactionId) -> bool:
    home_id = FACTIONS[faction].home_system_id
    home_sys = state.systems[home_id]
    return all(p.owner == faction for p in home_sys.planets)


def available_tech_specialties(state: AuthoritativeState, faction: FactionId) -> dict[TechColor, int]:
    counts: dict[TechColor, int] = {}
    for p in controlled_planets(state, faction):
        if p.tech_specialty is not None and not p.exhausted:
            counts[p.tech_specialty] = counts.get(p.tech_specialty, 0) + 1
    return counts


def can_score_objective(
    state: AuthoritativeState,
    faction: FactionId,
    objective_id: str,
) -> bool:
    """Check whether `faction` currently satisfies the conditions for `objective_id`."""
    player = state.players[faction]
    if objective_id in player.scored_objectives:
        return False
    obj = OBJECTIVES.get(objective_id)
    if obj is None:
        return False

    if obj.stage in (ObjectiveStage.STAGE_I, ObjectiveStage.STAGE_II):
        if objective_id not in state.revealed_public_objectives:
            return False
        if not controls_home_system(state, faction):
            return False

    planets = controlled_planets(state, faction)
    home_id = FACTIONS[faction].home_system_id
    non_home_planets = [
        p
        for sid, sys in state.systems.items()
        if sid != home_id
        for p in sys.planets
        if p.owner == faction
    ]

    # Spend objectives
    if obj.spend_resources > 0:
        return ready_resources(state, faction) + player.trade_goods >= obj.spend_resources
    if obj.spend_influence > 0:
        return ready_influence(state, faction) + player.trade_goods >= obj.spend_influence
    if obj.spend_trade_goods > 0:
        return player.trade_goods >= obj.spend_trade_goods
    if obj.spend_tokens > 0:
        return (player.tactic_tokens + player.strategy_tokens) >= obj.spend_tokens

    # Technology counts
    tech_colors = Counter(
        TECHNOLOGIES[t].color for t in player.technologies if t in TECHNOLOGIES
    )
    unit_upgrades = tech_colors[TechColor.UNIT_UPGRADE]
    colored_counts = [
        tech_colors[c]
        for c in (TechColor.BLUE, TechColor.RED, TechColor.YELLOW, TechColor.GREEN)
    ]

    if objective_id == "corner_the_market":
        traits = Counter(p.trait for p in planets if p.trait is not None)
        return any(c >= 4 for c in traits.values())
    if objective_id == "unify_the_colonies":
        traits = Counter(p.trait for p in planets if p.trait is not None)
        return any(c >= 6 for c in traits.values())
    if objective_id == "develop_weaponry":
        return unit_upgrades >= 2
    if objective_id == "revolutionize_warfare":
        return unit_upgrades >= 3
    if objective_id == "diversify_research":
        return sum(1 for c in colored_counts if c >= 2) >= 2
    if objective_id == "master_the_sciences":
        return all(c >= 2 for c in colored_counts)
    if objective_id == "expand_borders":
        return len(non_home_planets) >= 6
    if objective_id == "subdue_the_galaxy":
        return len(non_home_planets) >= 11
    if objective_id == "found_research_outposts":
        return sum(1 for p in planets if p.tech_specialty is not None) >= 3
    if objective_id == "form_galactic_brain_trust":
        return sum(1 for p in planets if p.tech_specialty is not None) >= 5
    if objective_id == "intimidate_council":
        adj_mecatol = get_adjacent_systems(state, "18_mecatol", include_wormholes=False)
        return sum(1 for sid in adj_mecatol if state.systems[sid].has_ships(faction)) >= 2
    if objective_id == "conquer_the_weak":
        for sys in state.systems.values():
            if sys.kind == "home" and sys.home_faction != faction:
                if any(p.owner == faction for p in sys.planets):
                    return True
        return False

    # Status Phase Secret Objectives
    if objective_id == "become_the_gatekeeper":
        has_alpha = any(
            sys.wormhole == WormholeType.ALPHA and sys.has_ships(faction)
            for sys in state.systems.values()
        )
        has_beta = any(
            sys.wormhole == WormholeType.BETA and sys.has_ships(faction)
            for sys in state.systems.values()
        )
        return has_alpha and has_beta
    if objective_id == "control_the_region":
        return sum(1 for sys in state.systems.values() if sys.has_ships(faction)) >= 6
    if objective_id == "occupy_the_seat_of_the_empire":
        mec = state.systems["18_mecatol"]
        fleet = mec.space_units.get(faction)
        return (
            any(p.owner == faction for p in mec.planets)
            and fleet is not None
            and fleet.total_ships() >= 3
        )
    if objective_id == "learn_the_secrets_of_the_cosmos":
        count = 0
        for sid, sys in state.systems.items():
            if not sys.has_ships(faction):
                continue
            adj_has_anom = any(
                state.systems[asid].anomaly is not None
                for asid in get_adjacent_systems(state, sid, include_wormholes=False)
            )
            if sys.anomaly is not None or adj_has_anom:
                count += 1
        return count >= 3
    if objective_id == "form_a_spy_network":
        return len(player.action_cards) >= 5

    return False


def validate_spend(
    state: AuthoritativeState,
    faction: FactionId,
    spend_planets: list[str],
    spend_tg: int,
    required_amount: int,
    kind: str,  # "resources" | "influence"
) -> tuple[bool, str]:
    """Validate that spending `spend_planets` + `spend_tg` covers `required_amount`."""
    player = state.players[faction]
    if spend_tg < 0 or spend_tg > player.trade_goods:
        return False, f"Invalid trade goods amount {spend_tg} (have {player.trade_goods})."
    if len(set(spend_planets)) != len(spend_planets):
        return False, "Duplicate planet_id in spend_planets."

    total = spend_tg
    for pid in spend_planets:
        found = state.find_planet(pid)
        if found is None:
            return False, f"Unknown planet '{pid}'."
        _, planet = found
        if planet.owner != faction:
            return False, f"You do not control planet '{pid}'."
        if planet.exhausted:
            return False, f"Planet '{pid}' is already exhausted."
        total += planet.resources if kind == "resources" else planet.influence

    if total < required_amount:
        return False, f"Insufficient {kind}: provided {total}, required {required_amount}."
    return True, ""


def select_planets_for_spend(
    state: AuthoritativeState,
    faction: FactionId,
    required: int,
    kind: str,
) -> tuple[list[str], int] | None:
    """Helper for bots/auto-pay: greedily choose ready planets + minimal TG to pay `required`."""
    player = state.players[faction]
    ready = [p for p in controlled_planets(state, faction) if not p.exhausted]
    if kind == "resources":
        # Prefer planets with higher resources-to-influence ratio
        ready.sort(key=lambda p: (p.resources - p.influence, p.resources, p.planet_id), reverse=True)
    else:
        ready.sort(key=lambda p: (p.influence - p.resources, p.influence, p.planet_id), reverse=True)

    chosen: list[str] = []
    acc = 0
    for p in ready:
        if acc >= required:
            break
        val = p.resources if kind == "resources" else p.influence
        if val <= 0:
            continue
        chosen.append(p.planet_id)
        acc += val

    if acc >= required:
        return chosen, 0
    needed_tg = required - acc
    if needed_tg <= player.trade_goods:
        return chosen, needed_tg
    return None
