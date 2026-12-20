"""Deterministic hex galaxy generator, topology, adjacency, and movement pathfinding."""

from __future__ import annotations

import random
from collections import deque

from tibench.engine.models import AuthoritativeState, PlanetState, SpaceFleet, SystemState
from tibench.rules.factions import FACTION_ORDER_4P, FACTION_ORDER_6P, FACTIONS
from tibench.rules.tiles import BLUE_TILES, MECATOL_TILE, RED_TILES, TileDef
from tibench.rules.types import AnomalyType, FactionId, UnitType, WormholeType

# Axial neighbor direction vectors (pointy-top hex grid)
HEX_DIRECTIONS: tuple[tuple[int, int], ...] = (
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
)


def hex_distance(a: tuple[int, int], b: tuple[int, int]) -> int:
    dq = a[0] - b[0]
    dr = a[1] - b[1]
    return (abs(dq) + abs(dr) + abs(dq + dr)) // 2


def hex_ring(radius: int) -> list[tuple[int, int]]:
    """Return axial coordinates on a hex ring of given radius in deterministic clockwise order."""
    if radius == 0:
        return [(0, 0)]
    results: list[tuple[int, int]] = []
    q, r = HEX_DIRECTIONS[4][0] * radius, HEX_DIRECTIONS[4][1] * radius
    for d in range(6):
        dq, dr = HEX_DIRECTIONS[d]
        for _ in range(radius):
            results.append((q, r))
            q += dq
            r += dr
    return results


def _build_planet_states(tile: TileDef, owner: FactionId | None = None) -> list[PlanetState]:
    return [
        PlanetState(
            planet_id=p.planet_id,
            name=p.name,
            resources=p.resources,
            influence=p.influence,
            trait=p.trait,  # type: ignore[arg-type]
            tech_specialty=p.tech_specialty,  # type: ignore[arg-type]
            owner=owner,
            exhausted=False,
            units={},
        )
        for p in tile.planets
    ]


def generate_galaxy(
    seed: int,
    factions: list[FactionId],
) -> dict[str, SystemState]:
    """Generate a deterministic, slice-balanced 4p (25-hex) or 6p (37-hex) galaxy."""
    num_players = len(factions)
    if num_players not in (4, 6):
        raise ValueError(f"Unsupported player count: {num_players}. Expected 4 or 6.")

    rng = random.Random(seed ^ 0x517CC1B7)

    ring1 = hex_ring(1)  # 6 hexes
    ring2 = hex_ring(2)  # 12 hexes
    ring3 = hex_ring(3)  # 18 hexes

    if num_players == 6:
        # 6 equidistant corners on ring 3: indices 0, 3, 6, 9, 12, 15
        home_coords = [ring3[i] for i in (0, 3, 6, 9, 12, 15)]
        non_home_coords = ring1 + ring2 + [c for c in ring3 if c not in home_coords]
        # 30 non-home slots: 20 blue + 10 red
        n_blue, n_red = 20, 10
    else:
        # 4p symmetric 25-hex galaxy: Mecatol (1) + ring1 (6) + ring2 (12) + 6 outer hexes (4 homes + 2 blue)
        home_indices = (0, 4, 9, 13)
        extra_outer_indices = (2, 11)
        home_coords = [ring3[i] for i in home_indices]
        extra_outer = [ring3[i] for i in extra_outer_indices]
        non_home_coords = ring1 + ring2 + extra_outer
        # 20 non-home slots: 14 blue + 6 red
        n_blue, n_red = 14, 6

    blue_pool = list(BLUE_TILES)
    red_pool = list(RED_TILES)
    rng.shuffle(blue_pool)
    rng.shuffle(red_pool)

    # Guarantee at least one alpha and one beta wormhole on every map for strategic mobility
    selected_blue = blue_pool[:n_blue]
    selected_red = red_pool[:n_red]
    chosen_tiles = selected_blue + selected_red
    for req_wh in (WormholeType.ALPHA, WormholeType.BETA):
        if not any(t.wormhole == req_wh for t in chosen_tiles):
            # Pull a missing wormhole tile from the unselected red or blue pool
            for pool_sel, pool_all in ((selected_red, red_pool), (selected_blue, blue_pool)):
                cand = next((t for t in pool_all[len(pool_sel):] if t.wormhole == req_wh), None)
                if cand is not None:
                    # Swap out a non-wormhole tile from the same color pool
                    swap_idx = next((i for i, t in enumerate(pool_sel) if t.wormhole is None), None)
                    if swap_idx is not None:
                        pool_sel[swap_idx] = cand
                        chosen_tiles = selected_blue + selected_red
                        break

    # Ensure no home system is completely boxed in by Supernovas:
    # place blue tiles preferentially adjacent to home systems, then fill remaining slots.
    home_adjacent_coords: list[tuple[int, int]] = []
    other_coords: list[tuple[int, int]] = []
    for c in non_home_coords:
        if any(hex_distance(c, hc) == 1 for hc in home_coords):
            home_adjacent_coords.append(c)
        else:
            other_coords.append(c)

    # Sort blue tiles by total value and snake-draft them across home-adjacent coords for fairness
    rng.shuffle(chosen_tiles)
    safe_tiles = [t for t in chosen_tiles if t.anomaly != AnomalyType.SUPERNOVA]
    supernovas = [t for t in chosen_tiles if t.anomaly == AnomalyType.SUPERNOVA]

    # Put at least 1 blue planet tile adjacent to each home system
    blue_for_homes = [t for t in safe_tiles if t.kind == "blue"]
    blue_for_homes.sort(key=lambda t: (t.total_resources + t.total_influence, t.tile_id), reverse=True)
    assigned: dict[tuple[int, int], TileDef] = {}
    used_ids: set[str] = set()

    # Give each home system 2 good blue tiles adjacent (1 in 4p if overlapping)
    for hc in home_coords:
        adj = [c for c in home_adjacent_coords if hex_distance(c, hc) == 1 and c not in assigned]
        rng.shuffle(adj)
        for slot in adj[:2]:
            for bt in blue_for_homes:
                if bt.tile_id not in used_ids:
                    assigned[slot] = bt
                    used_ids.add(bt.tile_id)
                    break

    remaining_coords = [c for c in non_home_coords if c not in assigned]
    remaining_tiles = [t for t in safe_tiles if t.tile_id not in used_ids] + supernovas
    rng.shuffle(remaining_coords)
    rng.shuffle(remaining_tiles)

    # Avoid putting Supernova directly adjacent to a Home System
    for t in remaining_tiles:
        if t.anomaly == AnomalyType.SUPERNOVA:
            target_idx = next(
                (i for i, c in enumerate(remaining_coords) if all(hex_distance(c, hc) > 1 for hc in home_coords)),
                0,
            )
            c = remaining_coords.pop(target_idx)
            assigned[c] = t
        else:
            c = remaining_coords.pop(0)
            assigned[c] = t

    systems: dict[str, SystemState] = {}

    # 1. Mecatol Rex at (0, 0)
    systems[MECATOL_TILE.tile_id] = SystemState(
        system_id=MECATOL_TILE.tile_id,
        tile_id=MECATOL_TILE.tile_id,
        coords=(0, 0),
        ring=0,
        kind="mecatol",
        planets=_build_planet_states(MECATOL_TILE, owner=None),
    )

    # 2. Home systems with starting units
    for faction, hcoord in zip(factions, home_coords, strict=True):
        fdef = FACTIONS[faction]
        planets: list[PlanetState] = []
        for pdef in fdef.home_planets:
            start_ground = dict(fdef.starting_ground_units.get(pdef.planet_id, {}))
            planets.append(
                PlanetState(
                    planet_id=pdef.planet_id,
                    name=pdef.name,
                    resources=pdef.resources,
                    influence=pdef.influence,
                    owner=faction,
                    exhausted=False,
                    units=start_ground,
                )
            )
        fleet = SpaceFleet(units=dict(fdef.starting_space_units))
        systems[fdef.home_system_id] = SystemState(
            system_id=fdef.home_system_id,
            tile_id=fdef.home_system_id,
            coords=hcoord,
            ring=3,
            kind="home",
            home_faction=faction,
            planets=planets,
            space_units={faction: fleet},
        )

    # 3. Non-home systems
    for coord, tile in assigned.items():
        systems[tile.tile_id] = SystemState(
            system_id=tile.tile_id,
            tile_id=tile.tile_id,
            coords=coord,
            ring=hex_distance((0, 0), coord),
            kind=tile.kind,
            anomaly=tile.anomaly,
            wormhole=tile.wormhole,
            planets=_build_planet_states(tile, owner=None),
        )

    return systems


def get_adjacent_systems(
    state: AuthoritativeState,
    system_id: str,
    include_wormholes: bool = True,
) -> list[str]:
    """Return sorted list of system_ids adjacent to system_id (geometric + optional wormholes)."""
    origin = state.systems[system_id]
    oq, or_ = origin.coords
    travel_ban = any(law.agenda_id == "enforced_travel_ban" for law in state.active_laws)
    use_wormholes = include_wormholes and not travel_ban and origin.wormhole is not None

    adj: list[str] = []
    for sid, sys in state.systems.items():
        if sid == system_id:
            continue
        if hex_distance((oq, or_), sys.coords) == 1:
            adj.append(sid)
        elif use_wormholes and sys.wormhole == origin.wormhole:
            adj.append(sid)
    adj.sort()
    return adj


def get_neighbors(state: AuthoritativeState, faction: FactionId) -> list[FactionId]:
    """Return sorted list of factions that are neighbors with `faction`."""
    my_systems: set[str] = set()
    for sid, sys in state.systems.items():
        if sys.has_ships(faction) or any(p.owner == faction for p in sys.planets):
            my_systems.add(sid)

    neighbors: set[FactionId] = set()
    for sid in my_systems:
        check_ids = [sid, *get_adjacent_systems(state, sid, include_wormholes=True)]
        for csid in check_ids:
            csys = state.systems[csid]
            for other in state.players:
                if other == faction:
                    continue
                if csys.has_ships(other) or any(p.owner == other for p in csys.planets):
                    neighbors.add(other)
    return sorted(neighbors, key=lambda f: f.value)


def can_ship_reach(
    state: AuthoritativeState,
    faction: FactionId,
    from_system: str,
    to_system: str,
    move_value: int,
) -> tuple[bool, int]:
    """BFS movement check respecting anomalies and enemy ships.

    Returns (reachable, gravity_rifts_exited).
    """
    if from_system == to_system:
        return False, 0
    if move_value <= 0:
        return False, 0

    origin = state.systems[from_system]
    target = state.systems[to_system]
    player = state.players[faction]
    techs = set(player.technologies)
    shared_research = any(law.agenda_id == "shared_research" for law in state.active_laws)

    # Supernova is always impassable
    if target.anomaly == AnomalyType.SUPERNOVA:
        return False, 0
    # Asteroid field requires Antimass Deflectors
    if target.anomaly == AnomalyType.ASTEROID_FIELD and "antimass_deflectors" not in techs:
        return False, 0

    # Leaving a Nebula caps move_value to 1 (unless Shared Research law is active)
    effective_move = move_value
    if origin.anomaly == AnomalyType.NEBULA and not shared_research:
        effective_move = 1

    # BFS state: (current_sys_id, remaining_move, gravity_rifts_crossed)
    # Explore all reachable paths and prefer minimum Gravity Rifts crossed (never detour through a lethal rift!)
    start_bonus = 1 if origin.anomaly == AnomalyType.GRAVITY_RIFT else 0
    start_rifts = 1 if origin.anomaly == AnomalyType.GRAVITY_RIFT else 0
    queue: deque[tuple[str, int, int]] = deque([(from_system, effective_move + start_bonus, start_rifts)])
    # Map (sys_id, rifts) -> best remaining_move to prune dominated states while keeping safer alternatives
    best_remaining: dict[tuple[str, int], int] = {(from_system, start_rifts): effective_move + start_bonus}
    best_target_rifts: int | None = None

    while queue:
        curr, rem, rifts = queue.popleft()
        if rem <= 0:
            continue
        if best_target_rifts is not None and rifts >= best_target_rifts:
            continue
        for nxt in get_adjacent_systems(state, curr, include_wormholes=True):
            nsys = state.systems[nxt]
            if nsys.anomaly == AnomalyType.SUPERNOVA:
                continue
            if nsys.anomaly == AnomalyType.ASTEROID_FIELD and "antimass_deflectors" not in techs:
                continue

            if nxt == to_system:
                if best_target_rifts is None or rifts < best_target_rifts:
                    best_target_rifts = rifts
                if best_target_rifts == 0:
                    return True, 0
                continue

            # Cannot fly THROUGH enemy ships in v1
            has_enemy_ships = any(
                other != faction and fleet.total_ships() > 0
                for other, fleet in nsys.space_units.items()
            )
            if has_enemy_ships:
                continue

            # Nebula stops movement on entry (unless Shared Research law)
            if nsys.anomaly == AnomalyType.NEBULA and not shared_research:
                continue

            nxt_rem = rem - 1
            nxt_rifts = rifts
            if nsys.anomaly == AnomalyType.GRAVITY_RIFT:
                nxt_rem += 1
                nxt_rifts += 1

            # Prune if already reached `nxt` with <= rifts and >= remaining move
            if best_target_rifts is not None and nxt_rifts >= best_target_rifts:
                continue
            key = (nxt, nxt_rifts)
            if nxt_rem > best_remaining.get(key, -1):
                best_remaining[key] = nxt_rem
                queue.append((nxt, nxt_rem, nxt_rifts))

    if best_target_rifts is not None:
        return True, best_target_rifts
    return False, 0


def default_factions_for_count(num_players: int) -> list[FactionId]:
    if num_players == 6:
        return list(FACTION_ORDER_6P)
    if num_players == 4:
        return list(FACTION_ORDER_4P)
    raise ValueError(f"Expected 4 or 6 players, got {num_players}")


def count_player_plastic(state: AuthoritativeState, faction: FactionId, unit_type: UnitType) -> int:
    """Count total units of `unit_type` owned by `faction` on the entire board."""
    total = 0
    for sys in state.systems.values():
        fleet = sys.space_units.get(faction)
        if fleet is not None:
            total += fleet.count(unit_type)
        for p in sys.planets:
            if p.owner == faction:
                total += p.unit_count(unit_type)
    return total
