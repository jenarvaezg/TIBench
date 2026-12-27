"""RandomBot baseline for fuzzing and invariant stress-testing."""

from __future__ import annotations

import random

from tibench.bots.base import safe_fallback_action
from tibench.engine.combat import auto_assign_hits
from tibench.engine.legal_domain import landable_planet_ids, remaining_fighter_capacity
from tibench.engine.map_gen import can_ship_reach, count_player_plastic
from tibench.engine.models import (
    ActionCommand,
    ActivateSystemAction,
    AuthoritativeState,
    CombatDecisionAction,
    CommitGroundForcesAction,
    ComponentAction,
    EndNegotiationAction,
    Landing,
    MoveShipsAction,
    PendingDecision,
    PlayReactiveAction,
    ProduceUnitsAction,
    ProposeTransactionAction,
    RedistributeTokensAction,
    ResolveSecondaryAction,
    RespondTransactionAction,
    ScoreObjectiveAction,
    SelectStrategyCardAction,
    StrategicAction,
    TacticalAction,
    TradeBundle,
    UnitBuild,
    UnitMove,
    VoteAgendaAction,
)
from tibench.engine.objectives import controlled_planets, ready_resources, select_planets_for_spend
from tibench.rules.cards import ACTION_CARDS, OBJECTIVES
from tibench.rules.types import (
    NON_FIGHTER_SHIPS,
    FactionId,
    StrategyCardId,
    TimingWindow,
    UnitType,
)
from tibench.rules.units import (
    can_produce_war_sun,
    get_unit_spec,
    production_cost,
    space_dock_production_bonus,
)


class RandomBot:
    """Picks valid random actions across every phase and mechanic."""

    def __init__(self, seed: int = 0, name: str = "RandomBot") -> None:
        self._rng = random.Random(seed)
        self.name = name

    def choose_action(self, state: AuthoritativeState, decision: PendingDecision) -> ActionCommand:
        pid = decision.player_id
        pl = state.players[pid]
        kind = decision.kind

        if kind == "select_strategy_card":
            avail = decision.context["available_cards"]
            return SelectStrategyCardAction(card_id=StrategyCardId(self._rng.choice(avail)))

        if kind == "play_reactive":
            opts = decision.context.get("options", [])
            if opts and self._rng.random() < 0.55:
                opt = self._rng.choice(opts)
                params: dict[str, object] = {}
                if opt == "bribery":
                    params["trade_goods"] = max(1, min(pl.trade_goods, 2))
                return PlayReactiveAction(play=True, option_id=opt, params=params)
            return PlayReactiveAction(play=False)

        if kind == "respond_transaction":
            tx_id = decision.context["transaction"]["transaction_id"]
            accept = self._rng.random() < 0.5
            return RespondTransactionAction(
                transaction_id=tx_id, accept=accept and bool(decision.context.get("can_accept", True))
            )

        if kind == "negotiation_window":
            return EndNegotiationAction()

        if kind == "move_ships":
            # Randomly pick 0 or 1 reachable source from legal domain context
            sources = decision.context.get("reachable_sources", [])
            room = int(decision.context.get("remaining_fleet_supply_room", 0))
            if sources and room > 0 and self._rng.random() < 0.75:
                src = self._rng.choice(sources)
                units: dict[UnitType, int] = {}
                cap = 0
                gd_used = False
                for u_str, info in src["reachable_ships"].items():
                    if room <= 0:
                        break
                    if info.get("needs_gravity_drive"):
                        if gd_used:
                            continue
                        gd_used = True
                    take = min(info["max_count"], room)
                    if take > 0:
                        utype = UnitType(u_str)
                        units[utype] = take
                        room -= take
                        cap += info["capacity"] * take
                if units:
                    pickup: dict[str, int] = {}
                    used_cap = 0
                    for pid_p, avail_i in src.get("pickable_infantry", {}).items():
                        if used_cap < cap and avail_i > 0:
                            ti = min(avail_i, cap - used_cap)
                            pickup[pid_p] = ti
                            used_cap += ti
                    ftrs = src.get("fighters_in_space", 0)
                    if ftrs > 0 and used_cap < cap:
                        units[UnitType.FIGHTER] = min(ftrs, cap - used_cap)
                    return MoveShipsAction(moves=[UnitMove(from_system=src["from_system"], units=units, pickup_infantry=pickup)])
            return MoveShipsAction(moves=[])

        if kind == "action_turn":
            candidates: list[str] = []
            if pl.has_unexhausted_strategy_card():
                candidates.append("strategic")
            if pl.tactic_tokens > 0:
                candidates.append("tactical")
                candidates.append("activate_atomic")
            if not pl.has_unexhausted_strategy_card():
                candidates.append("pass")
            comp = self._find_component_action(state, pid)
            if comp is not None:
                candidates.append("component")
            tx_prop = self._maybe_random_transaction(state, pid)
            if tx_prop is not None and self._rng.random() < 0.15:
                return tx_prop

            choice = self._rng.choice(candidates)
            if choice == "strategic":
                unex = [c for c in pl.strategy_cards if c not in pl.exhausted_strategy_cards]
                return StrategicAction(card_id=self._rng.choice(unex))
            if choice == "component" and comp is not None:
                return comp
            if choice == "activate_atomic":
                unact = [sid for sid, s in state.systems.items() if pid not in s.command_tokens]
                if unact:
                    return ActivateSystemAction(target_system=self._rng.choice(unact))
            if choice == "tactical":
                tac = self._random_tactical(state, pid)
                if tac is not None:
                    return tac
            return safe_fallback_action(state, decision)

        if kind == "combat_assign_hits":
            sys = state.systems[decision.context["system_id"]]
            fl = sys.space_units.get(pid)
            if fl is None:
                return CombatDecisionAction(assign_hits=[])
            sb = bool(decision.context.get("sustain_blocked", False))
            pws = any(law.agenda_id == "publicize_weapon_schematics" for law in state.active_laws)
            assign = auto_assign_hits(
                fl, pid, set(pl.technologies), decision.context["hits"], decision.context.get("non_fighter_only", False), sustain_blocked=sb, ruleset=state.ruleset, publicize_weapon_schematics=pws
            )
            return CombatDecisionAction(assign_hits=assign)

        if kind == "combat_retreat":
            valid = decision.context.get("valid_retreat_systems", [])
            if valid and self._rng.random() < 0.2:
                return CombatDecisionAction(retreat_to=self._rng.choice(valid))
            return CombatDecisionAction(retreat_to=None)

        if kind == "commit_ground_forces":
            inf = decision.context["infantry_in_space"]
            planets = decision.context["planets"]
            if inf > 0 and planets:
                return CommitGroundForcesAction(landings=[Landing(planet_id=self._rng.choice(planets), infantry=inf)])
            return CommitGroundForcesAction(landings=[])

        if kind == "produce_units":
            docks = decision.context.get("space_docks", [])
            if docks:
                b = self._random_build(state, pid, decision.context["system_id"], docks[0]["planet_id"])
                if b is not None:
                    return ProduceUnitsAction(builds=[b])
            return ProduceUnitsAction(builds=[])

        if kind == "resolve_secondary":
            card = StrategyCardId(decision.context["card_id"])
            accept = self._rng.random() < 0.45
            if card == StrategyCardId.WARFARE and accept:
                return ResolveSecondaryAction(card_id=card, accept=False)
            if card == StrategyCardId.CONSTRUCTION and accept:
                mine = controlled_planets(state, pid)
                pds_cnt = count_player_plastic(state, pid, UnitType.PDS)
                dock_cnt = count_player_plastic(state, pid, UnitType.SPACE_DOCK)
                legal_pds = [p.planet_id for p in mine if p.unit_count(UnitType.PDS) < 2 and pds_cnt < 6]
                legal_dock = [p.planet_id for p in mine if p.unit_count(UnitType.SPACE_DOCK) == 0 and dock_cnt < 3]
                if legal_pds:
                    return ResolveSecondaryAction(
                        card_id=card, accept=True, params={"planet_id": self._rng.choice(legal_pds), "structure": "pds"}
                    )
                if legal_dock:
                    return ResolveSecondaryAction(
                        card_id=card, accept=True, params={"planet_id": self._rng.choice(legal_dock), "structure": "space_dock"}
                    )
                return ResolveSecondaryAction(card_id=card, accept=False)
            return ResolveSecondaryAction(card_id=card, accept=accept)

        if kind == "score_objective":
            pubs = decision.context.get("scorable_public", [])
            secs = decision.context.get("scorable_secret", [])
            pub_pick = self._rng.choice(pubs) if pubs and self._rng.random() < 0.85 else None
            sec_pick = self._rng.choice(secs) if secs and self._rng.random() < 0.85 else None
            # Verify spend conflict if pub is spend-based
            if pub_pick and OBJECTIVES[pub_pick].spend_resources > 0:
                if select_planets_for_spend(state, pid, OBJECTIVES[pub_pick].spend_resources, "resources") is None:
                    pub_pick = None
            return ScoreObjectiveAction(public_objective_id=pub_pick, secret_objective_id=sec_pick)

        if kind == "redistribute_tokens":
            total = decision.context["total_tokens"]
            max_fleet = decision.context["max_fleet"]
            fleet = self._rng.randint(min(2, total), min(max_fleet, total))
            rem = total - fleet
            strat = self._rng.randint(0, min(3, rem))
            tactic = rem - strat
            return RedistributeTokensAction(tactic=tactic, fleet=fleet, strategy=strat)

        if kind == "vote_agenda":
            outcomes = decision.context["valid_outcomes"]
            ready = [p.planet_id for p in controlled_planets(state, pid) if not p.exhausted and p.influence > 0]
            if not ready or self._rng.random() < 0.35:
                return VoteAgendaAction(outcome=None, exhausted_planets=[])
            k = self._rng.randint(1, len(ready))
            return VoteAgendaAction(outcome=self._rng.choice(outcomes), exhausted_planets=self._rng.sample(ready, k))

        return safe_fallback_action(state, decision)

    def _maybe_random_transaction(
        self, state: AuthoritativeState, pid: FactionId
    ) -> ProposeTransactionAction | None:
        from tibench.engine.map_gen import get_neighbors
        from tibench.engine.state_machine import MAX_PROPOSALS_PER_WINDOW

        pl = state.players[pid]
        if state.proposal_counts_window.get(pid, 0) >= MAX_PROPOSALS_PER_WINDOW:
            return None
        done = {tuple(sorted((a.value, b.value))) for a, b in state.transactions_this_turn}
        partners = [f for f in state.players if f != pid] if pid == FactionId.HACAN else get_neighbors(state, pid)
        partners = [f for f in partners if tuple(sorted((pid.value, f.value))) not in done]
        if not partners or (pl.trade_goods == 0 and pl.commodities == 0):
            return None
        target = self._rng.choice(partners)
        offer = TradeBundle(
            trade_goods=1 if pl.trade_goods >= 1 else 0,
            commodities=min(1, pl.commodities),
        )
        req = TradeBundle(trade_goods=1 if state.players[target].trade_goods >= 1 else 0)
        return ProposeTransactionAction(target_player=target, offer=offer, request=req, non_binding_note="Peace for 1 round")

    def _find_component_action(self, state: AuthoritativeState, pid: FactionId) -> ComponentAction | None:
        pl = state.players[pid]
        if pid == FactionId.SOL and pl.strategy_tokens >= 1 and controlled_planets(state, pid):
            return ComponentAction(component_id="orbital_drop")
        for cid in pl.action_cards:
            cdef = ACTION_CARDS.get(cid)
            if cdef and cdef.timing == TimingWindow.COMPONENT_ACTION:
                if cid == "unexpected_action" and any(pid in s.command_tokens for s in state.systems.values()):
                    return ComponentAction(component_id=cid)
                if cid in ("mining_initiative", "rise_of_a_messiah") and controlled_planets(state, pid):
                    return ComponentAction(component_id=cid)
        return None

    def _random_tactical(self, state: AuthoritativeState, pid: FactionId) -> TacticalAction | None:
        pl = state.players[pid]
        techs = set(pl.technologies)
        unactivated = [sid for sid, s in state.systems.items() if pid not in s.command_tokens]
        if not unactivated:
            return None
        self._rng.shuffle(unactivated)

        # Try to find a system we can move ships into OR produce in
        for target_id in unactivated[:12]:
            target_sys = state.systems[target_id]
            moves: list[UnitMove] = []
            moved_inf = 0
            existing_fl = target_sys.space_units.get(pid)
            existing_nf = existing_fl.total_non_fighter_ships() if existing_fl else 0
            fleet_lim = pl.fleet_tokens + (2 if pid == FactionId.BARONY else 0)
            nf_room = max(0, fleet_lim - existing_nf)

            for src_id, src_sys in state.systems.items():
                if src_id == target_id or pid in src_sys.command_tokens:
                    continue
                fl = src_sys.space_units.get(pid)
                if fl is None or fl.total_non_fighter_ships() == 0:
                    continue
                chosen_units: dict[UnitType, int] = {}
                cap = 0
                for utype, cnt in fl.units.items():
                    if utype not in NON_FIGHTER_SHIPS or cnt <= 0 or nf_room <= 0:
                        continue
                    spec = get_unit_spec(utype, pid, techs, ruleset=state.ruleset)
                    ok, _ = can_ship_reach(state, pid, src_id, target_id, spec.move)
                    if ok:
                        take = min(cnt, nf_room)
                        chosen_units[utype] = take
                        nf_room -= take
                        cap += spec.capacity * take
                if not chosen_units:
                    continue
                pickup: dict[str, int] = {}
                used_cap = 0
                # Pick up infantry from planets
                for p in src_sys.planets:
                    if p.owner == pid and p.unit_count(UnitType.INFANTRY) > 0 and used_cap < cap:
                        take_i = min(p.unit_count(UnitType.INFANTRY), cap - used_cap)
                        pickup[p.planet_id] = take_i
                        used_cap += take_i
                        moved_inf += take_i
                # Carry fighters
                ftrs = fl.count(UnitType.FIGHTER)
                if ftrs > 0 and used_cap < cap:
                    take_f = min(ftrs, cap - used_cap)
                    chosen_units[UnitType.FIGHTER] = take_f
                    used_cap += take_f
                moves.append(UnitMove(from_system=src_id, units=chosen_units, pickup_infantry=pickup))
                if len(moves) >= 2:
                    break

            landings: list[Landing] = []
            landable = landable_planet_ids(state, pid, target_id)
            if moved_inf > 0 and landable:
                landings.append(Landing(planet_id=self._rng.choice(landable), infantry=moved_inf))

            builds: list[UnitBuild] = []
            docks = [p for p in target_sys.planets if p.owner == pid and p.unit_count(UnitType.SPACE_DOCK) > 0]
            enemy_here = any(o != pid and efl.total_ships() > 0 for o, efl in target_sys.space_units.items())
            if docks and not enemy_here:
                # Ships arriving with `moves` consume fleet supply before production happens
                b = self._random_build(state, pid, target_id, docks[0].planet_id, nf_room_override=nf_room)
                if b is not None:
                    builds.append(b)

            if moves or builds:
                return TacticalAction(
                    target_system=target_id,
                    moves=moves,
                    land_ground_forces=landings,
                    produce=builds,
                )
        return None

    def _random_build(
        self,
        state: AuthoritativeState,
        pid: FactionId,
        system_id: str,
        planet_id: str,
        nf_room_override: int | None = None,
    ) -> UnitBuild | None:
        pl = state.players[pid]
        techs = set(pl.technologies)
        budget = ready_resources(state, pid) + pl.trade_goods
        if budget < 1:
            return None
        sys = state.systems[system_id]
        planet = sys.get_planet(planet_id)
        is_supernova_prod = planet is None and planet_id == system_id and "magmus_reactor" in techs
        if planet is None and not is_supernova_prod:
            return None
        prod_cap = 5 if is_supernova_prod else (planet.resources + space_dock_production_bonus(techs))
        existing_fl = sys.space_units.get(pid)
        existing_nf = existing_fl.total_non_fighter_ships() if existing_fl else 0
        fleet_lim = pl.fleet_tokens + (2 if pid == FactionId.BARONY else 0)
        nf_room = max(0, fleet_lim - existing_nf) if nf_room_override is None else max(0, nf_room_override)
        fighter_room = remaining_fighter_capacity(state, pid, system_id)

        # Pick 1 affordable unit type (only Infantry if Space Dock is blockaded by enemy ships)
        is_blockaded = any(
            other != pid and fl.total_ships() > 0 for other, fl in sys.space_units.items()
        )
        options = (
            [UnitType.INFANTRY]
            if is_blockaded
            else (
                ([] if is_supernova_prod else [UnitType.INFANTRY])
                + [UnitType.FIGHTER, UnitType.DESTROYER, UnitType.CRUISER, UnitType.CARRIER, UnitType.DREADNOUGHT]
                + ([UnitType.WAR_SUN] if can_produce_war_sun(pid, techs, state.ruleset) else [])
            )
        )
        if is_blockaded and is_supernova_prod:
            return None
        self._rng.shuffle(options)
        for u in options:
            spec = get_unit_spec(u, pid, techs, ruleset=state.ruleset)
            if spec.plastic_limit is not None and count_player_plastic(state, pid, u) >= spec.plastic_limit:
                continue
            if u in NON_FIGHTER_SHIPS and nf_room <= 0:
                continue
            cnt = 2 if spec.cost == 0.5 and prod_cap >= 2 else 1
            if u == UnitType.FIGHTER:
                cnt = min(cnt, fighter_room)
                if cnt <= 0:
                    continue
            reg_con = any(law.agenda_id == "regulated_conscription" for law in state.active_laws)
            cost = production_cost({u: cnt}, pid, techs, regulated_conscription=reg_con, ruleset=state.ruleset)
            if cost <= budget and cnt <= prod_cap:
                return UnitBuild(planet_id=planet_id, units={u: cnt})
        return None
