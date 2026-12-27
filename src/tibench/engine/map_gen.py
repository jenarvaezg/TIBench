"""Deterministic hex galaxy generator, topology, adjacency, and movement pathfinding."""

from __future__ import annotations

import random
from collections import deque

from tibench.engine.models import AuthoritativeState, PlanetState, SpaceFleet, SystemState
from tibench.rules.factions import FACTION_ORDER_4P, FACTION_ORDER_6P, FACTIONS
from tibench.rules.tiles import BLUE_TILES, MECATOL_TILE, RED_TILES, TileDef
from tibench.rules.types import AnomalyType, FactionId, UnitType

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


def _tile_value(tile: TileDef) -> float:
    """Heuristic slice value of a tile for balancing (planets' resources+influence, anomaly penalties)."""
    v = float(tile.total_resources + tile.total_influence)
    v += 0.5 * sum(1 for p in tile.planets if p.tech_specialty is not None)
    if tile.anomaly == AnomalyType.SUPERNOVA:
        v -= 2.0
    elif tile.anomaly is not None:
        v -= 1.0
    if tile.wormhole is not None:
        v += 1.0
    return v


_SLICE_WEIGHTS = {1: 1.0, 2: 0.5, 3: 0.25}
_BALANCE_ITERATIONS = 400


def generate_galaxy(
    seed: int,
    factions: list[FactionId],
) -> dict[str, SystemState]:
    """Generate a deterministic, slice-balanced 4p (25-hex) or 6p (37-hex) galaxy.

    Layout (fully symmetric for every seat):
      - 6p: homes on the 6 corners of ring 3; every home has 3 exclusive adjacent hexes.
      - 4p: homes on ring-3 positions 1, 5, 10, 14 (point- and mirror-symmetric); each home has 2 exclusive
        adjacent hexes; the 2 extra outer hexes (ring-3 corners 3 and 12) sit equidistant (distance 2) between
        two homes and receive 2 of the 4 most valuable blue tiles (SPEC: "sistemas de alto valor").
    Tiles: both wormhole pairs (alpha, beta) are always present; no Supernova adjacent to a home. Tiles
    are placed by a seeded hill-climb that minimises the spread between seats of (a) the value adjacent to
    each home and (b) a distance-weighted slice value (weights 1 / 0.5 / 0.25 at distance 1 / 2 / 3).
    """
    num_players = len(factions)
    if num_players not in (4, 6):
        raise ValueError(f"Unsupported player count: {num_players}. Expected 4 or 6.")

    rng = random.Random(seed ^ 0x517CC1B7)

    ring1 = hex_ring(1)  # 6 hexes
    ring2 = hex_ring(2)  # 12 hexes
    ring3 = hex_ring(3)  # 18 hexes

    extra_outer: list[tuple[int, int]] = []
    if num_players == 6:
        home_coords = [ring3[i] for i in (0, 3, 6, 9, 12, 15)]
        non_home_coords = ring1 + ring2 + [c for c in ring3 if c not in home_coords]
        n_blue, n_red = 20, 10
    else:
        home_coords = [ring3[i] for i in (1, 5, 10, 14)]
        extra_outer = [ring3[i] for i in (3, 12)]
        non_home_coords = ring1 + ring2 + extra_outer
        n_blue, n_red = 14, 6

    blue_pool = list(BLUE_TILES)
    red_pool = list(RED_TILES)
    rng.shuffle(blue_pool)
    rng.shuffle(red_pool)
    selected_blue = blue_pool[:n_blue]
    selected_red = red_pool[:n_red]

    # Every map carries both wormhole pairs (alpha and beta): the original generator guaranteed at least one of
    # each for strategic mobility, and a lone wormhole connects nothing. Missing wormhole tiles replace the last
    # non-wormhole tile of their colour.
    for wh_tile in [t for t in BLUE_TILES + RED_TILES if t.wormhole is not None]:
        sel = selected_blue if wh_tile.kind == "blue" else selected_red
        if wh_tile in sel:
            continue
        swap_idx = next((i for i in range(len(sel) - 1, -1, -1) if sel[i].wormhole is None), None)
        if swap_idx is not None:
            sel[swap_idx] = wh_tile

    tiles = selected_blue + selected_red
    values = [_tile_value(t) for t in tiles]
    n_tiles = len(tiles)
    assert n_tiles == len(non_home_coords)

    # Precomputed geometry
    dist = [[hex_distance(c, h) for h in home_coords] for c in non_home_coords]
    adj_home = [any(d == 1 for d in row) for row in dist]
    extra_idx = [non_home_coords.index(c) for c in extra_outer]

    def score(perm: list[int]) -> float:
        adj_v = [0.0] * num_players
        w_v = [0.0] * num_players
        penalty = 0.0
        for ci, ti in enumerate(perm):
            v = values[ti]
            row = dist[ci]
            if adj_home[ci] and tiles[ti].anomaly == AnomalyType.SUPERNOVA:
                penalty += 1000.0
            for hi in range(num_players):
                d = row[hi]
                if d == 1:
                    adj_v[hi] += v
                w = _SLICE_WEIGHTS.get(d)
                if w:
                    w_v[hi] += w * v
        return (max(adj_v) - min(adj_v)) * 2.0 + (max(w_v) - min(w_v)) + penalty

    # Initial assignment: tile i on coord perm-position; 4p extras take 2 of the top-4 blue tiles.
    order = list(range(n_tiles))
    rng.shuffle(order)
    perm = [-1] * n_tiles
    if extra_idx:
        top_blue = sorted(
            (i for i, t in enumerate(tiles) if t.kind == "blue" and t.wormhole is None),
            key=lambda i: (-values[i], tiles[i].tile_id),
        )[:4]
        rng.shuffle(top_blue)
        for ci, ti in zip(extra_idx, top_blue[:2], strict=True):
            perm[ci] = ti
            order.remove(ti)
    free_coords = [ci for ci in range(n_tiles) if perm[ci] < 0]
    for ci, ti in zip(free_coords, order, strict=True):
        perm[ci] = ti

    # Hill-climb on pairwise swaps between free coordinates (extras stay high-value)
    best = score(perm)
    for _ in range(_BALANCE_ITERATIONS):
        a, b = rng.sample(free_coords, 2)
        perm[a], perm[b] = perm[b], perm[a]
        sc = score(perm)
        if sc <= best:
            best = sc
        else:
            perm[a], perm[b] = perm[b], perm[a]

    assigned: dict[tuple[int, int], TileDef] = {non_home_coords[ci]: tiles[ti] for ci, ti in enumerate(perm)}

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
    *,
    for_movement: bool = False,
) -> list[str]:
    """Return sorted list of system_ids adjacent to system_id (geometric + optional wormholes).

    Enforced Travel Ban (SPEC §3.1: wormholes do not connect systems *for movement*) only removes wormhole
    adjacency when `for_movement=True` (ship movement, retreats); neighbours, space cannon range,
    objectives etc. still see wormhole adjacency.
    """
    origin = state.systems[system_id]
    oq, or_ = origin.coords
    travel_ban = for_movement and any(law.agenda_id == "enforced_travel_ban" for law in state.active_laws)
    use_wormholes = include_wormholes and not travel_ban and origin.wormhole is not None

    # Winnu Lazax Gate Folding: during Winnu's tactical action, if Winnu doesn't control Mecatol Rex,
    # treat 18_mecatol as having both alpha and beta wormholes.
    lazax_active = (
        for_movement
        and include_wormholes
        and not travel_ban
        and state.tactical is not None
        and state.tactical.active_player == FactionId.WINNU
        and "lazax_gate_folding" in state.players[FactionId.WINNU].technologies
        and not any(p.owner == FactionId.WINNU for p in state.systems["18_mecatol"].planets)
    )
    # Jol-Nar Spatial Conduit Cylinder: active system is adjacent to all other systems containing Jol-Nar units.
    scc_active = (
        for_movement
        and state.tactical is not None
        and state.tactical.spatial_conduit_active
    )
    scc_faction = state.tactical.active_player if (scc_active and state.tactical is not None) else None
    scc_target = state.tactical.target_system if (scc_active and state.tactical is not None) else None

    def _has_any_unit(sys_obj: SystemState, fac: FactionId) -> bool:
        if sys_obj.has_ships(fac):
            return True
        return any(p.owner == fac and any(c > 0 for c in p.units.values()) for p in sys_obj.planets)

    adj: list[str] = []
    for sid, sys in state.systems.items():
        if sid == system_id:
            continue
        if hex_distance((oq, or_), sys.coords) == 1:
            adj.append(sid)
        elif use_wormholes and sys.wormhole == origin.wormhole:
            adj.append(sid)
        elif lazax_active and (
            (system_id == "18_mecatol" and sys.wormhole is not None)
            or (sid == "18_mecatol" and origin.wormhole is not None)
        ):
            adj.append(sid)
        elif (
            scc_active
            and scc_faction is not None
            and scc_target is not None
            and (
                (system_id == scc_target and _has_any_unit(sys, scc_faction))
                or (sid == scc_target and _has_any_unit(origin, scc_faction))
            )
        ):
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
    *,
    bonus: int = 0,
) -> tuple[bool, int]:
    """BFS movement check respecting anomalies and enemy ships.

    `move_value` is the ship's printed move; `bonus` are abilities that increase it (Flank Speed, Gravity
    Drive). LRR 59.2: a ship starting in a nebula treats its move value as 1, and other abilities can still
    increase that number (so the bonus is added after the nebula cap).

    Returns (reachable, gravity_rifts_exited).
    """
    if from_system == to_system:
        return False, 0
    if move_value + bonus <= 0:
        return False, 0

    origin = state.systems[from_system]
    target = state.systems[to_system]
    player = state.players[faction]
    techs = set(player.technologies)
    shared_research = any(law.agenda_id == "shared_research" for law in state.active_laws)

    # Supernova is impassable unless Muaat (Gashlai Physiology: move through) or Magmus Reactor (move into & through)
    can_enter_supernova = "magmus_reactor" in techs
    can_pass_supernova = faction == FactionId.MUAAT or can_enter_supernova
    if target.anomaly == AnomalyType.SUPERNOVA and not can_enter_supernova:
        return False, 0
    # Asteroid field requires Antimass Deflectors
    if target.anomaly == AnomalyType.ASTEROID_FIELD and "antimass_deflectors" not in techs:
        return False, 0

    # Leaving a Nebula caps move_value to 1 (unless Shared Research law is active)
    effective_move = move_value
    if origin.anomaly == AnomalyType.NEBULA and not shared_research:
        effective_move = 1
    effective_move += bonus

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
        for nxt in get_adjacent_systems(state, curr, include_wormholes=True, for_movement=True):
            nsys = state.systems[nxt]
            if nsys.anomaly == AnomalyType.SUPERNOVA:
                if nxt == to_system:
                    if not can_enter_supernova:
                        continue
                elif not can_pass_supernova:
                    continue
            if nsys.anomaly == AnomalyType.ASTEROID_FIELD and "antimass_deflectors" not in techs:
                continue

            if nxt == to_system:
                if best_target_rifts is None or rifts < best_target_rifts:
                    best_target_rifts = rifts
                if best_target_rifts == 0:
                    return True, 0
                continue

            # Cannot fly THROUGH enemy ships unless owning Light/Wave Deflector
            if "light_wave_deflector" not in techs:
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
