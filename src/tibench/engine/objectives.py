"""Objective evaluation helpers and resource/influence accounting."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection

from tibench.engine.map_gen import count_player_plastic, get_adjacent_systems
from tibench.engine.models import AuthoritativeState, PlanetState
from tibench.rules.cards import OBJECTIVES
from tibench.rules.factions import FACTIONS
from tibench.rules.techs import TECHNOLOGIES, get_tech_prerequisites
from tibench.rules.types import (
    FactionId,
    ObjectiveStage,
    PlanetTrait,
    TechColor,
    UnitType,
    WormholeType,
)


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


def tech_specialty_planets_to_exhaust(
    state: AuthoritativeState,
    faction: FactionId,
    tech_id: str,
    owned_techs: set[str],
    exclude: Collection[str] = (),
    ignore_one_non_upgrade_prereq: bool = False,
) -> list[str] | None:
    """Ready tech-specialty planets that must be exhausted to research `tech_id` (LRR 90.14).

    Prerequisites already met by owned technologies need no planet. Each remaining prerequisite consumes one
    ready planet with the matching specialty (cheapest planets first, deterministic). Jol-Nar's free
    "ignore one prerequisite" is used before any planet. Returns [] when nothing needs exhausting and None
    when the prerequisites cannot be met.
    """
    tech = TECHNOLOGIES.get(tech_id)
    if tech is None:
        return None
    owned_counts: dict[TechColor, int] = {}
    for oid in owned_techs:
        odef = TECHNOLOGIES.get(oid)
        if odef is not None:
            owned_counts[odef.color] = owned_counts.get(odef.color, 0) + 1
    free_skips = 1 if ignore_one_non_upgrade_prereq and tech.color != TechColor.UNIT_UPGRADE else 0
    ready_spec = sorted(
        (
            p
            for p in controlled_planets(state, faction)
            if p.tech_specialty is not None and not p.exhausted and p.planet_id not in exclude
        ),
        key=lambda p: (p.resources + p.influence, p.planet_id),
    )
    prereqs = get_tech_prerequisites(
        tech_id,
        state.ruleset,
        ignore_war_sun_prereqs=(
            any(law.agenda_id == "publicize_weapon_schematics" for law in state.active_laws)
            and any(
                "war_sun" in p.technologies or "prototype_war_sun_ii" in p.technologies
                for p in state.players.values()
            )
        ),
    )
    chosen: list[str] = []
    for color in sorted(prereqs, key=lambda c: c.value):
        need = max(0, prereqs[color] - owned_counts.get(color, 0))
        skip = min(need, free_skips)
        need -= skip
        free_skips -= skip
        cands = [p.planet_id for p in ready_spec if p.tech_specialty == color][:need]
        if len(cands) < need:
            return None
        chosen.extend(cands)
    return chosen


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
    non_home_planets = [
        p
        for sys in state.systems.values()
        if sys.kind != "home"
        for p in sys.planets
        if p.owner == faction
    ]

    # Spend objectives (Mirror Computing doubles TG value for resource/influence spend, NOT spend_trade_goods)
    tg_val = 2 if "mirror_computing" in player.technologies else 1
    if obj.spend_resources > 0:
        return ready_resources(state, faction) + player.trade_goods * tg_val >= obj.spend_resources
    if obj.spend_influence > 0:
        return ready_influence(state, faction) + player.trade_goods * tg_val >= obj.spend_influence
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
            if adj_has_anom:
                count += 1
        return count >= 3
    if objective_id == "form_a_spy_network":
        return len(player.action_cards) >= 5
    if objective_id == "cut_supply_lines":
        return any(
            sys.has_ships(faction)
            and any(
                p.owner not in (None, faction) and p.unit_count(UnitType.SPACE_DOCK) > 0
                for p in sys.planets
            )
            for sys in state.systems.values()
        )
    if objective_id == "establish_a_perimeter":
        return count_player_plastic(state, faction, UnitType.PDS) >= 4
    if objective_id == "forge_an_alliance":
        return sum(1 for p in planets if p.trait == PlanetTrait.CULTURAL) >= 4
    if objective_id == "fuel_the_war_machine":
        return count_player_plastic(state, faction, UnitType.SPACE_DOCK) >= 3
    if objective_id == "gather_a_mighty_fleet":
        return count_player_plastic(state, faction, UnitType.DREADNOUGHT) >= 5
    if objective_id == "master_the_laws_of_physics":
        return any(c >= 4 for c in colored_counts)
    if objective_id == "mine_rare_metals":
        return sum(1 for p in planets if p.trait == PlanetTrait.HAZARDOUS) >= 4
    if objective_id == "monopolize_production":
        return sum(1 for p in planets if p.trait == PlanetTrait.INDUSTRIAL) >= 4
    if objective_id == "threaten_enemies":
        for sys in state.systems.values():
            if sys.kind == "home" and sys.home_faction not in (None, faction):
                for asid in get_adjacent_systems(state, sys.system_id, include_wormholes=True):
                    if state.systems[asid].has_ships(faction):
                        return True
        return False
    if objective_id == "adapt_new_strategies":
        return (
            sum(1 for t in player.technologies if t in TECHNOLOGIES and TECHNOLOGIES[t].faction is not None)
            >= 2
        )

    return False


def tg_spend_value(state: AuthoritativeState, faction: FactionId) -> int:
    """Resource/influence value of 1 Trade Good spent by `faction` (2 with Mentak Mirror Computing)."""
    return 2 if "mirror_computing" in state.players[faction].technologies else 1


def ignore_war_sun_prereqs(state: AuthoritativeState) -> bool:
    """Whether Publicize Weapon Schematics removes War Sun prerequisites (law active and someone owns War Sun)."""
    return any(law.agenda_id == "publicize_weapon_schematics" for law in state.active_laws) and any(
        "war_sun" in p.technologies or "prototype_war_sun_ii" in p.technologies
        for p in state.players.values()
    )


def objective_progress_str(
    state: AuthoritativeState,
    faction: FactionId,
    objective_id: str,
) -> str:
    """Return an ultra-compact progress string (e.g. 'READY', '4/6 non-home', '11/16 res') for LLM prompts."""
    player = state.players[faction]
    if objective_id in player.scored_objectives:
        return "SCORED"
    obj = OBJECTIVES.get(objective_id)
    if obj is None:
        return "?"
    if obj.stage == ObjectiveStage.SECRET_ACTION:
        return "ACTION_TRIGGER"
    if can_score_objective(state, faction, objective_id):
        return "READY"

    if obj.stage in (ObjectiveStage.STAGE_I, ObjectiveStage.STAGE_II) and not controls_home_system(state, faction):
        return "NEED_HOME"
    tg_val = tg_spend_value(state, faction)
    if obj.spend_resources > 0:
        have = ready_resources(state, faction) + player.trade_goods * tg_val
        tot = sum(p.resources for p in controlled_planets(state, faction)) + player.trade_goods * tg_val
        return f"{have}/{obj.spend_resources} res(tot:{tot})"
    if obj.spend_influence > 0:
        have = ready_influence(state, faction) + player.trade_goods * tg_val
        tot = sum(p.influence for p in controlled_planets(state, faction)) + player.trade_goods * tg_val
        return f"{have}/{obj.spend_influence} inf(tot:{tot})"
    if obj.spend_trade_goods > 0:
        return f"{player.trade_goods}/{obj.spend_trade_goods} TG"
    if obj.spend_tokens > 0:
        have = player.tactic_tokens + player.strategy_tokens
        return f"{have}/{obj.spend_tokens} tok"

    planets = controlled_planets(state, faction)
    non_home = sum(1 for s in state.systems.values() if s.kind != "home" for p in s.planets if p.owner == faction)
    tech_colors = Counter(TECHNOLOGIES[t].color for t in player.technologies if t in TECHNOLOGIES)
    unit_upgrades = tech_colors[TechColor.UNIT_UPGRADE]
    colored_counts = [tech_colors[c] for c in (TechColor.BLUE, TechColor.RED, TechColor.YELLOW, TechColor.GREEN)]

    if objective_id == "corner_the_market":
        tc = Counter(p.trait for p in planets if p.trait is not None)
        if tc:
            bt, bc = tc.most_common(1)[0]
            return f"{bc}/4 {bt.value}"
        return "0/4 same-trait"
    if objective_id == "unify_the_colonies":
        tc = Counter(p.trait for p in planets if p.trait is not None)
        if tc:
            bt, bc = tc.most_common(1)[0]
            return f"{bc}/6 {bt.value}"
        return "0/6 same-trait"
    if objective_id == "develop_weaponry":
        return f"{unit_upgrades}/2 upgrades"
    if objective_id == "revolutionize_warfare":
        return f"{unit_upgrades}/3 upgrades"
    if objective_id == "diversify_research":
        pairs = sum(1 for c in colored_counts if c >= 2)
        return f"{pairs}/2 colors>=2"
    if objective_id == "master_the_sciences":
        pairs = sum(1 for c in colored_counts if c >= 2)
        return f"{pairs}/4 colors>=2"
    if objective_id == "expand_borders":
        return f"{non_home}/6 non-home"
    if objective_id == "subdue_the_galaxy":
        return f"{non_home}/11 non-home"
    if objective_id == "found_research_outposts":
        have = sum(1 for p in planets if p.tech_specialty is not None)
        return f"{have}/3 tech-spec"
    if objective_id == "form_galactic_brain_trust":
        have = sum(1 for p in planets if p.tech_specialty is not None)
        return f"{have}/5 tech-spec"
    if objective_id == "intimidate_council":
        adj_m = get_adjacent_systems(state, "18_mecatol", include_wormholes=False)
        have = sum(1 for sid in adj_m if state.systems[sid].has_ships(faction))
        return f"{have}/2 adj-mecatol"
    if objective_id == "conquer_the_weak":
        return "0/1 rival-home"
    if objective_id == "become_the_gatekeeper":
        ha = any(s.wormhole == WormholeType.ALPHA and s.has_ships(faction) for s in state.systems.values())
        hb = any(s.wormhole == WormholeType.BETA and s.has_ships(faction) for s in state.systems.values())
        return f"alpha:{'Y' if ha else 'N'},beta:{'Y' if hb else 'N'}"
    if objective_id == "control_the_region":
        have = sum(1 for s in state.systems.values() if s.has_ships(faction))
        return f"{have}/6 sys-ships"
    if objective_id == "occupy_the_seat_of_the_empire":
        mec = state.systems["18_mecatol"]
        own = any(p.owner == faction for p in mec.planets)
        fl = mec.space_units.get(faction)
        ships = fl.total_ships() if fl else 0
        return f"mec:{'Y' if own else 'N'},ships:{ships}/3"
    if objective_id == "learn_the_secrets_of_the_cosmos":
        cnt = sum(
            1
            for sid, s in state.systems.items()
            if s.has_ships(faction)
            and any(state.systems[a].anomaly is not None for a in get_adjacent_systems(state, sid, include_wormholes=False))
        )
        return f"{cnt}/3 anom-adj"
    if objective_id == "form_a_spy_network":
        return f"{len(player.action_cards)}/5 ac"
    if objective_id == "cut_supply_lines":
        return "0/1 rival-dock"
    if objective_id == "establish_a_perimeter":
        return f"{count_player_plastic(state, faction, UnitType.PDS)}/4 pds"
    if objective_id == "forge_an_alliance":
        have = sum(1 for p in planets if p.trait == PlanetTrait.CULTURAL)
        return f"{have}/4 cultural"
    if objective_id == "fuel_the_war_machine":
        return f"{count_player_plastic(state, faction, UnitType.SPACE_DOCK)}/3 docks"
    if objective_id == "gather_a_mighty_fleet":
        return f"{count_player_plastic(state, faction, UnitType.DREADNOUGHT)}/5 dreads"
    if objective_id == "master_the_laws_of_physics":
        return f"{max(colored_counts, default=0)}/4 same-color"
    if objective_id == "mine_rare_metals":
        have = sum(1 for p in planets if p.trait == PlanetTrait.HAZARDOUS)
        return f"{have}/4 hazardous"
    if objective_id == "monopolize_production":
        have = sum(1 for p in planets if p.trait == PlanetTrait.INDUSTRIAL)
        return f"{have}/4 industrial"
    if objective_id == "threaten_enemies":
        return "0/1 adj-rival-home"
    if objective_id == "adapt_new_strategies":
        have = sum(1 for t in player.technologies if t in TECHNOLOGIES and TECHNOLOGIES[t].faction is not None)
        return f"{have}/2 faction-techs"
    return "0/1"


def validate_spend(
    state: AuthoritativeState,
    faction: FactionId,
    spend_planets: list[str],
    spend_tg: int,
    required_amount: int,
    kind: str,  # "resources" | "influence"
    *,
    swapped_planet: str | None = None,
) -> tuple[bool, str]:
    """Validate that spending `spend_planets` + `spend_tg` covers `required_amount`."""
    player = state.players[faction]
    if spend_tg < 0 or spend_tg > player.trade_goods:
        return False, f"Invalid trade goods amount {spend_tg} (have {player.trade_goods})."
    if len(set(spend_planets)) != len(spend_planets):
        return False, "Duplicate planet_id in spend_planets."

    tg_val = 2 if "mirror_computing" in player.technologies else 1
    total = spend_tg * tg_val
    for pid in spend_planets:
        found = state.find_planet(pid)
        if found is None:
            return False, f"Unknown planet '{pid}'."
        _, planet = found
        if planet.owner != faction:
            return False, f"You do not control planet '{pid}'."
        if planet.exhausted:
            return False, f"Planet '{pid}' is already exhausted."
        if pid == swapped_planet:
            total += planet.influence if kind == "resources" else planet.resources
        else:
            total += planet.resources if kind == "resources" else planet.influence

    if total < required_amount:
        return False, f"Insufficient {kind}: provided {total}, required {required_amount}."
    return True, ""


def select_planets_for_spend(
    state: AuthoritativeState,
    faction: FactionId,
    required: int,
    kind: str,
    exclude: Collection[str] = (),
    *,
    swapped_planet: str | None = None,
) -> tuple[list[str], int] | None:
    """Helper for bots/auto-pay: greedily choose ready planets + minimal TG to pay `required`."""
    player = state.players[faction]
    ready = [p for p in controlled_planets(state, faction) if not p.exhausted and p.planet_id not in exclude]

    def _p_val(p: PlanetState, k: str) -> int:
        if p.planet_id == swapped_planet:
            return p.influence if k == "resources" else p.resources
        return p.resources if k == "resources" else p.influence

    if kind == "resources":
        # Prefer planets with higher resources-to-influence ratio
        ready.sort(key=lambda p: (_p_val(p, "resources") - _p_val(p, "influence"), _p_val(p, "resources"), p.planet_id), reverse=True)
    else:
        ready.sort(key=lambda p: (_p_val(p, "influence") - _p_val(p, "resources"), _p_val(p, "influence"), p.planet_id), reverse=True)

    chosen: list[str] = []
    acc = 0
    for p in ready:
        if acc >= required:
            break
        val = _p_val(p, kind)
        if val <= 0:
            continue
        chosen.append(p.planet_id)
        acc += val

    if acc >= required:
        return chosen, 0
    tg_val = 2 if "mirror_computing" in player.technologies else 1
    needed_tg = (required - acc + tg_val - 1) // tg_val
    if needed_tg <= player.trade_goods:
        return chosen, needed_tg
    return None


def tech_research_payment(
    state: AuthoritativeState,
    faction: FactionId,
    tech_id: str,
    cost: int,
) -> tuple[list[str], list[str], int] | None:
    """(specialty planets to exhaust, planets spent for resources, trade goods) to research `tech_id` paying
    `cost` resources, or None if impossible. Specialty planets exhausted to skip prerequisites (LRR 90.14)
    cannot also be spent for their resources."""
    spec = tech_specialty_planets_to_exhaust(
        state,
        faction,
        tech_id,
        set(state.players[faction].technologies),
        ignore_one_non_upgrade_prereq=(faction == FactionId.JOL_NAR),
    )
    if spec is None:
        return None
    if cost <= 0:
        return spec, [], 0
    pay = select_planets_for_spend(state, faction, cost, "resources", exclude=spec)
    if pay is None:
        return None
    return spec, pay[0], pay[1]
