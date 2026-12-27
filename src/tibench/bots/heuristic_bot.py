"""HeuristicBot strategic baseline for calibration and fast benchmarking."""

from __future__ import annotations

import random

from tibench.bots.base import safe_fallback_action
from tibench.engine.combat import auto_assign_hits
from tibench.engine.legal_domain import remaining_fighter_capacity
from tibench.engine.map_gen import (
    can_ship_reach,
    count_player_plastic,
    get_adjacent_systems,
    get_neighbors,
    hex_distance,
)
from tibench.engine.models import (
    ActionCommand,
    AuthoritativeState,
    CombatDecisionAction,
    CommitGroundForcesAction,
    ComponentAction,
    EndNegotiationAction,
    Landing,
    MoveShipsAction,
    PassTurnAction,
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
from tibench.engine.objectives import (
    available_tech_specialties,
    can_score_objective,
    controlled_planets,
    ready_influence,
    ready_resources,
    tech_research_payment,
)
from tibench.rules.cards import AGENDAS, OBJECTIVES
from tibench.rules.factions import FACTIONS
from tibench.rules.rulesets import get_ruleset
from tibench.rules.techs import TECHNOLOGIES, can_research_tech
from tibench.rules.types import (
    NON_FIGHTER_SHIPS,
    AgendaOutcomeType,
    FactionId,
    ObjectiveStage,
    PlanetTrait,
    StrategyCardId,
    TechColor,
    UnitType,
)
from tibench.rules.units import (
    can_produce_war_sun,
    get_unit_spec,
    production_cost,
    space_dock_production_bonus,
)

TECH_PRIORITY: tuple[str, ...] = (
    "gravity_drive",
    "sarween_tools",
    "neural_motivator",
    "hyper_metabolism",
    "fleet_logistics",
    "light_wave_deflector",
    "advanced_carrier_ii",
    "spec_ops_ii",
    "exotrireme_ii",
    "prototype_war_sun_ii",
    "mirror_computing",
    "non_euclidean_shielding",
    "e_res_siphons",
    "salvage_operations",
    "valkyrie_particle_weave",
    "instinct_training",
    "nullification_field",
    "production_biomes",
    "quantum_datahub_node",
    "lazax_gate_folding",
    "hegemonic_trade_policy",
    "l4_disruptors",
    "spatial_conduit_cylinder",
    "magmus_reactor",
    "carrier_ii",
    "dreadnought_ii",
    "fighter_ii",
    "cruiser_ii",
    "destroyer_ii",
    "infantry_ii",
    "space_dock_ii",
    "war_sun",
    "assault_cannon",
    "plasma_scoring",
    "duranium_armor",
    "dacxive_animators",
    "magen_defense_grid",
    "transit_diodes",
    "integrated_economy",
    "x89_bacterial_weapon",
    "pds_ii",
    "antimass_deflectors",
    "graviton_laser_system",
)


class HeuristicBot:
    """Goal-directed strategic baseline: expands, takes Mecatol, techs up, builds fleets, scores VPs."""

    def __init__(self, seed: int = 0, name: str = "HeuristicBot") -> None:
        self._rng = random.Random(seed)
        self.name = name
        self._truce_partners: dict[int, set[FactionId]] = {}

    def choose_action(self, state: AuthoritativeState, decision: PendingDecision) -> ActionCommand:
        pid = decision.player_id
        pl = state.players[pid]
        kind = decision.kind

        if kind == "select_strategy_card":
            return self._pick_strategy_card(state, pid, decision.context["available_cards"])

        if kind == "play_reactive":
            opts = decision.context.get("options", [])
            for preferred in (
                "direct_hit",
                "parley",
                "ceasefire",
                "cripple_defenses",
                "disable",
                "bunker",
                "emergency_repairs",
                "fire_team",
                "morale_boost",
                "munitions_reserves",
                "wrath_of_kenara",
                "war_funding",
                "tekklar_legion",
                "military_support",
                "research_agreement",
                "exotrireme_sacrifice",
                "salvage_operations",
                "integrated_economy",
                "flank_speed",
                "distinguished_councilor",
                "instinct_training",
                "sabotage",
            ):
                if preferred in opts:
                    return PlayReactiveAction(play=True, option_id=preferred)
            return PlayReactiveAction(play=False)

        if kind == "respond_transaction":
            tx = decision.context["transaction"]

            def _bundle_value(bundle: dict) -> int:
                val = int(bundle.get("trade_goods", 0)) + int(bundle.get("commodities", 0))
                val += 3 * len(bundle.get("action_cards", []))
                for note in bundle.get("promissory_notes", []):
                    # Support for the Throne is worth +1 VP — NEVER trade it away for 3 TG!
                    val += 99 if str(note).endswith(":support_for_the_throne") else 3
                return val

            offer_val = _bundle_value(tx["offer"])
            req_val = _bundle_value(tx["request"])
            if offer_val >= req_val and decision.context.get("can_accept", True):
                note = str(tx.get("non_binding_note") or "").lower()
                if any(w in note for w in ("truce", "peace", "non-aggression")):
                    self._truce_partners.setdefault(state.round, set()).add(FactionId(tx["proposer"]))
                return RespondTransactionAction(transaction_id=tx["transaction_id"], accept=True)
            # Counter-offer a fair mutual commodity wash if allowed (counter_count < 1)!
            if int(tx.get("counter_count", 0)) < 1:
                prop_f = FactionId(tx["proposer"])
                prop_pl = state.players[prop_f]
                if pl.commodities > 0 and prop_pl.commodities > 0:
                    k = min(pl.commodities, prop_pl.commodities)
                    return RespondTransactionAction(
                        transaction_id=tx["transaction_id"],
                        accept=False,
                        counter_offer=True,
                        offer=TradeBundle(commodities=k),
                        request=TradeBundle(commodities=k),
                        non_binding_note="Counter-offer: fair mutual commodity wash and truce this round",
                    )
                if pl.trade_goods >= 1 and prop_pl.commodities >= 1:
                    k = min(pl.trade_goods, prop_pl.commodities)
                    return RespondTransactionAction(
                        transaction_id=tx["transaction_id"],
                        accept=False,
                        counter_offer=True,
                        offer=TradeBundle(trade_goods=k),
                        request=TradeBundle(commodities=k),
                        non_binding_note="Counter-offer: fair 1-for-1 TG for commodities",
                    )
            return RespondTransactionAction(transaction_id=tx["transaction_id"], accept=False)

        if kind == "negotiation_window":
            # Propose mutually beneficial equal commodity wash when available!
            from tibench.engine.state_machine import MAX_PROPOSALS_PER_WINDOW

            if pl.commodities > 0 and state.proposal_counts_window.get(pid, 0) < MAX_PROPOSALS_PER_WINDOW:
                done_pairs = {tuple(sorted((a.value, b.value))) for a, b in state.transactions_this_turn}
                partners = [f for f in state.players if f != pid] if pid == FactionId.HACAN else get_neighbors(state, pid)
                for other in partners:
                    if tuple(sorted((pid.value, other.value))) in done_pairs:
                        continue
                    their_c = state.players[other].commodities
                    if their_c > 0:
                        k = min(pl.commodities, their_c)
                        self._truce_partners.setdefault(state.round, set()).add(other)
                        return ProposeTransactionAction(
                            target_player=other,
                            offer=TradeBundle(commodities=k),
                            request=TradeBundle(commodities=k),
                            non_binding_note="Mutual commodity wash and non-aggression truce this round",
                        )
            return EndNegotiationAction()

        if kind == "move_ships":
            active_sid = (
                decision.context.get("target_system")
                or decision.context.get("system_id")
                or (state.tactical.target_system if state.tactical is not None else None)
            )
            if active_sid is None:
                return MoveShipsAction(moves=[])
            return self._choose_move_ships(state, pid, active_sid)

        if kind == "action_turn":
            return self._choose_action_turn(state, pid, decision)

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
            use_shields = (
                decision.context.get("can_shields_holding", False)
                and decision.context["hits"] >= 2
            )
            use_jets = (
                not use_shields
                and decision.context.get("can_maneuvering_jets", False)
                and decision.context["hits"] >= 1
            )
            if use_shields:
                rem_hits = max(0, decision.context["hits"] - 2)
                nf_only = decision.context.get("non_fighter_only", False)
                assign = auto_assign_hits(fl, pid, set(pl.technologies), rem_hits, nf_only, sustain_blocked=sb, ruleset=state.ruleset, publicize_weapon_schematics=pws) if rem_hits > 0 else []
            elif use_jets:
                rem_hits = max(0, decision.context["hits"] - 1)
                nf_only = decision.context.get("non_fighter_only", False)
                assign = auto_assign_hits(fl, pid, set(pl.technologies), rem_hits, nf_only, sustain_blocked=sb, ruleset=state.ruleset, publicize_weapon_schematics=pws) if rem_hits > 0 else []
            return CombatDecisionAction(
                assign_hits=assign, use_shields_holding=use_shields, use_maneuvering_jets=use_jets
            )

        if kind == "combat_retreat":
            # Retreat only if heavily outgunned (1 ship left vs >=3 enemy ships)
            valid = decision.context.get("valid_retreat_systems", [])
            sys = state.systems[decision.context["system_id"]]
            my_fl = sys.space_units.get(pid)
            my_ships = my_fl.total_ships() if my_fl else 0
            enemy_ships = sum(
                fl.total_ships() for f, fl in sys.space_units.items() if f != pid
            )
            if valid and my_ships == 1 and enemy_ships >= 3:
                return CombatDecisionAction(retreat_to=valid[0])
            return CombatDecisionAction(retreat_to=None)

        if kind == "commit_ground_forces":
            return self._choose_landings(state, pid, decision.context["system_id"], decision.context["infantry_in_space"])

        if kind == "produce_units":
            docks = decision.context.get("space_docks", [])
            if docks:
                b = self._plan_best_build(state, pid, decision.context["system_id"], docks[0]["planet_id"])
                if b is not None:
                    return ProduceUnitsAction(builds=[b])
            return ProduceUnitsAction(builds=[])

        if kind == "resolve_secondary":
            return self._choose_secondary(state, pid, StrategyCardId(decision.context["card_id"]))

        if kind == "score_objective":
            return self._choose_objectives(state, pid, decision.context["scorable_public"], decision.context["scorable_secret"])

        if kind == "redistribute_tokens":
            return self._choose_token_split(state, pid, decision.context["total_tokens"], decision.context["max_fleet"])

        if kind == "vote_agenda":
            return self._choose_agenda_vote(state, pid, decision.context)

        return safe_fallback_action(state, decision)

    def _unscored_public_objectives(self, state: AuthoritativeState, pid: FactionId) -> set[str]:
        scored = set(state.players[pid].scored_objectives)
        return {oid for oid in state.revealed_public_objectives if oid not in scored}

    def _should_preserve_for_status_scoring(self, state: AuthoritativeState, pid: FactionId) -> bool:
        """Avoid burning ready resources/tokens on optional home production if it breaks an unscored Public Objective."""
        pl = state.players[pid]
        unscored = self._unscored_public_objectives(state, pid)
        res_tot = ready_resources(state, pid) + pl.trade_goods
        tok_tot = pl.tactic_tokens + pl.strategy_tokens
        if "erect_a_monument" in unscored and 8 <= res_tot <= 11:
            return True
        if "found_a_golden_age" in unscored and 16 <= res_tot <= 19:
            return True
        if "lead_from_the_front" in unscored and tok_tot == 3:
            return True
        if "galvanize_the_people" in unscored and tok_tot == 6:
            return True
        return False

    def _pick_strategy_card(
        self, state: AuthoritativeState, pid: FactionId, avail_strs: list[str]
    ) -> SelectStrategyCardAction:
        avail = [StrategyCardId(c) for c in avail_strs]
        mec_owner = state.systems["18_mecatol"].planets[0].owner
        can_score_pub = any(can_score_objective(state, pid, oid) for oid in state.revealed_public_objectives)
        unscored = self._unscored_public_objectives(state, pid)
        unscored_secrets = set(state.players[pid].secret_objectives)
        need_tg_obj = bool(unscored & {"negotiate_trade_routes", "centralize_galactic_trade"})
        need_tech_obj = bool(
            (unscored & {"diversify_research", "develop_weaponry", "master_the_sciences", "revolutionize_warfare"})
            or "master_the_laws_of_physics" in unscored_secrets
        )
        need_tok_obj = bool(unscored & {"lead_from_the_front", "galvanize_the_people"})
        need_struct_obj = bool(unscored_secrets & {"establish_a_perimeter", "fuel_the_war_machine"})

        def score_card(c: StrategyCardId) -> float:
            tg = state.strategy_card_trade_goods.get(c, 0)
            base = tg * 1.5
            if c == StrategyCardId.IMPERIAL:
                if mec_owner == pid:
                    base += 16.0
                elif can_score_pub and state.round >= 3:
                    base += 12.0
                else:
                    base += 3.0
            elif c == StrategyCardId.TECHNOLOGY:
                base += (10.5 if state.round <= 4 else 6.0) + (3.5 if need_tech_obj else 0.0)
            elif c == StrategyCardId.LEADERSHIP:
                base += 9.5 + (3.0 if need_tok_obj else 0.0)
            elif c == StrategyCardId.TRADE:
                base += 8.5 + (2.0 if pid == FactionId.HACAN else 0.0) + (4.0 if need_tg_obj else 0.0)
            elif c == StrategyCardId.WARFARE:
                base += 8.0 if state.round <= 2 else 6.5
            elif c == StrategyCardId.POLITICS:
                base += 7.0
            elif c == StrategyCardId.DIPLOMACY:
                base += 6.0 + (2.0 if pid == FactionId.XXCHA else 0.0)
            elif c == StrategyCardId.CONSTRUCTION:
                base += 5.5 + (3.5 if need_struct_obj else 0.0)
            return base + self._rng.random() * 0.1

        best = max(avail, key=score_card)
        return SelectStrategyCardAction(card_id=best)

    def _choose_action_turn(
        self, state: AuthoritativeState, pid: FactionId, decision: PendingDecision
    ) -> ActionCommand:
        pl = state.players[pid]

        # 1. Play high-value Component Actions early
        if pid == FactionId.SOL and pl.strategy_tokens >= 2 and controlled_planets(state, pid):
            home_p = state.systems[FACTIONS[pid].home_system_id].planets[0]
            if home_p.owner == pid:
                return ComponentAction(component_id="orbital_drop", params={"planet_id": home_p.planet_id})
        for cid in ("mining_initiative", "rise_of_a_messiah"):
            if cid in pl.action_cards and controlled_planets(state, pid):
                return ComponentAction(component_id=cid)
        if "focused_research" in pl.action_cards and pl.trade_goods >= 4 and not self._should_preserve_for_status_scoring(state, pid):
            best_t = self._pick_best_tech(state, pid)
            if best_t:
                return ComponentAction(component_id="focused_research", params={"tech_id": best_t})
        if "unexpected_action" in pl.action_cards:
            # Remove our command token from our strongest activated fleet system so it can move again!
            act_fleets = [
                (fl.total_ships(), sid)
                for sid, s in state.systems.items()
                if pid in s.command_tokens and (fl := s.space_units.get(pid)) is not None and fl.total_ships() > 0
            ]
            if act_fleets:
                act_fleets.sort(reverse=True)
                return ComponentAction(component_id="unexpected_action", params={"system_id": act_fleets[0][1]})
        if "uprising" in pl.action_cards:
            rival_sys = [
                (sum(p.resources for p in s.planets if p.owner not in (None, pid) and not p.exhausted), sid)
                for sid, s in state.systems.items()
                if s.kind != "home" and any(p.owner not in (None, pid) and not p.exhausted for p in s.planets)
            ]
            if rival_sys:
                rival_sys.sort(reverse=True)
                if rival_sys[0][0] >= 2:
                    return ComponentAction(component_id="uprising", params={"system_id": rival_sys[0][1]})

        # 2. If holding Imperial and can score or hold Mecatol -> play it immediately!
        if StrategyCardId.IMPERIAL in pl.strategy_cards and StrategyCardId.IMPERIAL not in pl.exhausted_strategy_cards:
            mec_owner = state.systems["18_mecatol"].planets[0].owner
            if mec_owner == pid or any(can_score_objective(state, pid, oid) for oid in state.revealed_public_objectives):
                return self._build_strategic_action(state, pid, StrategyCardId.IMPERIAL)

        # 3. Expand into unowned planets or take Mecatol Rex first if we have tactic tokens
        if pl.tactic_tokens > 0:
            expand_tac = self._plan_expansion_or_attack(state, pid)
            if expand_tac is not None:
                return expand_tac

        # 4. Play unexhausted strategy cards
        unex = [c for c in pl.strategy_cards if c not in pl.exhausted_strategy_cards]
        if unex:
            return self._build_strategic_action(state, pid, unex[0])

        # 5. Produce fleet at home system if we have ready resources & tactic tokens (unless saving for a Public Objective!)
        if (
            pl.tactic_tokens > 0
            and (ready_resources(state, pid) + pl.trade_goods) >= 3
            and not self._should_preserve_for_status_scoring(state, pid)
        ):
            prod_tac = self._plan_home_production(state, pid)
            if prod_tac is not None:
                return prod_tac

        # 6. Otherwise pass
        if not pl.has_unexhausted_strategy_card():
            return PassTurnAction()
        return safe_fallback_action(state, decision)

    def _build_strategic_action(
        self, state: AuthoritativeState, pid: FactionId, card: StrategyCardId
    ) -> StrategicAction:
        params: dict[str, object] = {}
        if card == StrategyCardId.TECHNOLOGY:
            best_t = self._pick_best_tech(state, pid)
            if best_t:
                params["tech_id"] = best_t
        elif card == StrategyCardId.IMPERIAL:
            scorable = [oid for oid in state.revealed_public_objectives if can_score_objective(state, pid, oid)]
            if scorable:
                scorable.sort(key=lambda oid: OBJECTIVES[oid].vp, reverse=True)
                params["objective_id"] = scorable[0]
        elif card == StrategyCardId.POLITICS:
            params["new_speaker"] = pid.value if state.speaker != pid else next(
                f.value for f in state.players if f != state.speaker
            )
        elif card == StrategyCardId.LEADERSHIP:
            # Respect the 16 command-token limit (pools + board): only ask for the tokens that fit.
            me_pl = state.players[pid]
            on_board = sum(1 for s in state.systems.values() if pid in s.command_tokens)
            room = max(0, 16 - (me_pl.tactic_tokens + me_pl.fleet_tokens + me_pl.strategy_tokens) - on_board)
            gain = min(3, room)
            params["add_tactic"] = min(2, gain)
            params["add_strategy"] = min(1, gain - params["add_tactic"])
        elif card == StrategyCardId.CONSTRUCTION:
            mine = controlled_planets(state, pid)
            if mine:
                # Prefer placing a Space Dock on highest-resource planet without one
                no_dock = [p for p in mine if p.unit_count(UnitType.SPACE_DOCK) == 0]
                if no_dock and count_player_plastic(state, pid, UnitType.SPACE_DOCK) < 3:
                    best_p = max(no_dock, key=lambda p: p.resources)
                    params["planet_id"] = best_p.planet_id
                    params["structure"] = UnitType.SPACE_DOCK.value
                else:
                    pds_spec = get_unit_spec(UnitType.PDS, pid, set(state.players[pid].technologies))
                    pds_room = pds_spec.plastic_limit is None or count_player_plastic(state, pid, UnitType.PDS) < pds_spec.plastic_limit
                    pds_ok = [p for p in mine if p.unit_count(UnitType.PDS) < 2] if pds_room else []
                    if pds_ok:
                        best_p = max(pds_ok, key=lambda p: p.resources + p.influence)
                        params["planet_id"] = best_p.planet_id
                        params["structure"] = UnitType.PDS.value
        elif card == StrategyCardId.DIPLOMACY:
            # Protect most valuable non-Mecatol system we control
            best_sid = None
            best_val = -1
            for sid, s in state.systems.items():
                if sid == "18_mecatol":
                    continue
                if any(p.owner == pid for p in s.planets):
                    val = sum(p.resources + p.influence for p in s.planets if p.owner == pid)
                    if val > best_val:
                        best_val = val
                        best_sid = sid
            if best_sid:
                params["system_id"] = best_sid
        return StrategicAction(card_id=card, params=params)

    def _plan_expansion_or_attack(
        self, state: AuthoritativeState, pid: FactionId
    ) -> TacticalAction | None:
        pl = state.players[pid]
        techs = set(pl.technologies)
        fleet_lim = pl.fleet_tokens + (2 if pid == FactionId.BARONY else 0)
        can_pay_custodians = pid == FactionId.WINNU or (ready_influence(state, pid) + pl.trade_goods) >= 6

        best_score = 0.0
        best_action: TacticalAction | None = None

        for target_id, target_sys in state.systems.items():
            if pid in target_sys.command_tokens:
                continue
            if not target_sys.planets:
                continue

            # Evaluate target system desirability
            unowned_planets = [p for p in target_sys.planets if p.owner is None]
            enemy_planets = [p for p in target_sys.planets if p.owner not in (None, pid)]
            if not unowned_planets and not enemy_planets:
                continue

            is_mecatol = target_id == "18_mecatol"
            if is_mecatol and not state.custodians_claimed and not can_pay_custodians:
                continue

            enemy_ships = sum(fl.total_ships() for f, fl in target_sys.space_units.items() if f != pid)
            enemy_inf = sum(p.unit_count(UnitType.INFANTRY) for p in enemy_planets)

            # Gather reachable ships & infantry from unlocked systems
            existing_fl = target_sys.space_units.get(pid)
            existing_nf = existing_fl.total_non_fighter_ships() if existing_fl else 0
            nf_room = max(0, fleet_lim - existing_nf)

            moves: list[UnitMove] = []
            total_sent_ships = 0
            total_sent_inf = 0
            gravity_used = False

            for src_id, src_sys in state.systems.items():
                if src_id == target_id or pid in src_sys.command_tokens:
                    continue
                fl = src_sys.space_units.get(pid)
                if fl is None or fl.total_non_fighter_ships() == 0:
                    continue

                chosen_units: dict[UnitType, int] = {}
                cap = 0
                # Order: war suns/carriers/dreadnoughts/flagships first so we bring capacity + firepower
                for utype in (
                    UnitType.WAR_SUN,
                    UnitType.CARRIER,
                    UnitType.DREADNOUGHT,
                    UnitType.FLAGSHIP,
                    UnitType.CRUISER,
                    UnitType.DESTROYER,
                ):
                    cnt = fl.count(utype)
                    if cnt <= 0 or nf_room <= 0:
                        continue
                    spec = get_unit_spec(utype, pid, techs, ruleset=state.ruleset)
                    ok, _ = can_ship_reach(state, pid, src_id, target_id, spec.move)
                    if not ok and "gravity_drive" in techs and not gravity_used:
                        ok_gd, _ = can_ship_reach(state, pid, src_id, target_id, spec.move, bonus=1)
                        if ok_gd:
                            ok = True
                            cnt = 1
                            gravity_used = True
                    if ok:
                        # For peaceful expansion only send 1 carrier + escort; for combat send full force
                        want = cnt if (enemy_ships > 0 or enemy_inf > 0 or is_mecatol) else min(1, cnt)
                        take = min(want, nf_room)
                        if take > 0:
                            chosen_units[utype] = take
                            nf_room -= take
                            cap += spec.capacity * take
                            total_sent_ships += take

                if not chosen_units:
                    continue

                pickup: dict[str, int] = {}
                used_cap = 0
                # Reserve infantry on home system unless needed (keep at least 1 defender on home planets)
                for p in src_sys.planets:
                    if p.owner == pid and used_cap < cap:
                        avail = p.unit_count(UnitType.INFANTRY)
                        keep = 1 if src_sys.kind == "home" else 0
                        spare = max(0, avail - keep)
                        if spare > 0:
                            need_inf = max(len(unowned_planets), enemy_inf + 2) if (enemy_inf > 0 or is_mecatol) else len(unowned_planets)
                            take_i = min(spare, cap - used_cap, max(1, need_inf))
                            if take_i > 0:
                                pickup[p.planet_id] = take_i
                                used_cap += take_i
                                total_sent_inf += take_i

                # Bring fighters with remaining capacity
                ftrs = fl.count(UnitType.FIGHTER)
                if ftrs > 0 and used_cap < cap:
                    take_f = min(ftrs, cap - used_cap)
                    chosen_units[UnitType.FIGHTER] = take_f
                    used_cap += take_f
                    total_sent_ships += take_f

                moves.append(UnitMove(from_system=src_id, units=chosen_units, pickup_infantry=pickup))

            if not moves or total_sent_inf <= 0:
                continue
            # Honor active non-aggression truces agreed this round (unless taking Mecatol!)
            truce_set = self._truce_partners.get(state.round, set())
            if truce_set and not is_mecatol:
                defenders_here = {
                    o for o, fl in target_sys.space_units.items() if o != pid and fl.total_ships() > 0
                } | {p.owner for p in target_sys.planets if p.owner not in (None, pid)}
                if defenders_here & truce_set:
                    continue
            # Avoid suicidal attacks (factoring Sardakk +1 and Jol-Nar -1 combat modifiers!)
            ship_margin = 0 if pid == FactionId.SARDAKK else (2 if pid == FactionId.JOL_NAR else 1)
            if enemy_ships > 0 and total_sent_ships < enemy_ships + ship_margin:
                continue
            if enemy_inf > 0 and total_sent_inf < enemy_inf + 1:
                continue

            # Score this tactical opportunity (boost planets matching needed Public/Secret Objective traits!)
            unscored_objs = self._unscored_public_objectives(state, pid)
            unscored_secrets = set(pl.secret_objectives)
            trait_bonus = 0.0
            if unscored_objs & {"corner_the_market", "unify_the_colonies"}:
                my_traits: dict[object, int] = {}
                for mp in controlled_planets(state, pid):
                    if mp.trait is not None:
                        my_traits[mp.trait] = my_traits.get(mp.trait, 0) + 1
                best_trait = max(my_traits, key=lambda t: my_traits[t]) if my_traits else None
                if best_trait is not None:
                    trait_bonus = sum(3.0 for p in unowned_planets if p.trait == best_trait)
            for sec_id, wanted_trait in (
                ("forge_an_alliance", PlanetTrait.CULTURAL),
                ("mine_rare_metals", PlanetTrait.HAZARDOUS),
                ("monopolize_production", PlanetTrait.INDUSTRIAL),
            ):
                if sec_id in unscored_secrets:
                    trait_bonus += sum(3.0 for p in unowned_planets + enemy_planets if p.trait == wanted_trait)
            if "cut_supply_lines" in unscored_secrets and any(
                p.owner not in (None, pid) and p.unit_count(UnitType.SPACE_DOCK) > 0 for p in target_sys.planets
            ):
                trait_bonus += 4.0
            if "threaten_enemies" in unscored_secrets and any(
                target_id in get_adjacent_systems(state, s.system_id, include_wormholes=True)
                for s in state.systems.values()
                if s.kind == "home" and s.home_faction not in (None, pid)
            ):
                trait_bonus += 4.0

            val = sum(p.resources + p.influence for p in unowned_planets) * 2.5 + trait_bonus
            val += sum(p.resources + p.influence for p in enemy_planets) * 1.4
            if is_mecatol:
                val += 18.0 if not state.custodians_claimed else 12.0
            val -= enemy_ships * 2.0 + enemy_inf * 1.2
            val -= hex_distance(target_sys.coords, (0, 0)) * 0.3

            if val > best_score:
                best_score = val
                landings = self._distribute_landings(target_sys.planets, pid, total_sent_inf)
                best_action = TacticalAction(
                    target_system=target_id,
                    moves=moves,
                    land_ground_forces=landings,
                )

        return best_action

    def _choose_move_ships(
        self, state: AuthoritativeState, pid: FactionId, target_id: str
    ) -> MoveShipsAction:
        """Select optimal ship moves & infantry pickups into an already-activated system."""
        pl = state.players[pid]
        techs = set(pl.technologies)
        target_sys = state.systems[target_id]
        fleet_lim = pl.fleet_tokens + (2 if pid == FactionId.BARONY else 0)
        existing_fl = target_sys.space_units.get(pid)
        existing_nf = existing_fl.total_non_fighter_ships() if existing_fl else 0
        nf_room = max(0, fleet_lim - existing_nf)

        # If we activated our own Space Dock system purely to produce, don't pull ships away unless enemies present
        enemy_ships = sum(fl.total_ships() for f, fl in target_sys.space_units.items() if f != pid)
        unowned_planets = [p for p in target_sys.planets if p.owner is None]
        enemy_planets = [p for p in target_sys.planets if p.owner not in (None, pid)]
        if enemy_ships == 0 and not unowned_planets and not enemy_planets:
            return MoveShipsAction(moves=[])

        enemy_inf = sum(p.unit_count(UnitType.INFANTRY) for p in enemy_planets)
        is_mecatol = target_id == "18_mecatol"
        moves: list[UnitMove] = []
        gravity_used = False
        for src_id, src_sys in state.systems.items():
            if src_id == target_id or pid in src_sys.command_tokens:
                continue
            fl = src_sys.space_units.get(pid)
            if fl is None or fl.total_non_fighter_ships() == 0:
                continue
            chosen_units: dict[UnitType, int] = {}
            cap = 0
            for utype in (
                UnitType.WAR_SUN,
                UnitType.CARRIER,
                UnitType.DREADNOUGHT,
                UnitType.FLAGSHIP,
                UnitType.CRUISER,
                UnitType.DESTROYER,
            ):
                cnt = fl.count(utype)
                if cnt <= 0 or nf_room <= 0:
                    continue
                spec = get_unit_spec(utype, pid, techs, ruleset=state.ruleset)
                ok, _ = can_ship_reach(state, pid, src_id, target_id, spec.move)
                if not ok and "gravity_drive" in techs and not gravity_used:
                    ok_gd, _ = can_ship_reach(state, pid, src_id, target_id, spec.move, bonus=1)
                    if ok_gd:
                        ok = True
                        cnt = 1
                        gravity_used = True
                if ok:
                    want = cnt if (enemy_ships > 0 or enemy_inf > 0 or is_mecatol) else min(1, cnt)
                    take = min(want, nf_room)
                    if take > 0:
                        chosen_units[utype] = take
                        nf_room -= take
                        cap += spec.capacity * take
            if not chosen_units:
                continue
            pickup: dict[str, int] = {}
            used_cap = 0
            for p in src_sys.planets:
                if p.owner == pid and used_cap < cap:
                    avail = p.unit_count(UnitType.INFANTRY)
                    keep = 1 if src_sys.kind == "home" else 0
                    spare = max(0, avail - keep)
                    if spare > 0:
                        need_inf = max(len(unowned_planets), enemy_inf + 2) if (enemy_inf > 0 or is_mecatol) else max(1, len(unowned_planets))
                        take_i = min(spare, cap - used_cap, need_inf)
                        if take_i > 0:
                            pickup[p.planet_id] = take_i
                            used_cap += take_i
            ftrs = fl.count(UnitType.FIGHTER)
            if ftrs > 0 and used_cap < cap:
                take_f = min(ftrs, cap - used_cap)
                chosen_units[UnitType.FIGHTER] = take_f
                used_cap += take_f
            moves.append(UnitMove(from_system=src_id, units=chosen_units, pickup_infantry=pickup))
        return MoveShipsAction(moves=moves)

    def _distribute_landings(self, planets: list, pid: FactionId, total_inf: int) -> list[Landing]:
        targets = [p for p in planets if p.owner != pid]
        if not targets:
            return []
        targets.sort(key=lambda p: (p.resources + p.influence, p.planet_id), reverse=True)
        landings: list[Landing] = []
        rem = total_inf
        for i, p in enumerate(targets):
            if rem <= 0:
                break
            give = rem if i == len(targets) - 1 else max(1, rem // (len(targets) - i))
            landings.append(Landing(planet_id=p.planet_id, infantry=give))
            rem -= give
        return landings

    def _choose_landings(
        self, state: AuthoritativeState, pid: FactionId, system_id: str, inf_in_space: int
    ) -> CommitGroundForcesAction:
        sys = state.systems[system_id]
        pl = state.players[pid]
        can_pay_cust = pid == FactionId.WINNU or (ready_influence(state, pid) + pl.trade_goods) >= 6
        landable = [
            p
            for p in sys.planets
            if not (p.planet_id == "mecatol_rex" and not state.custodians_claimed and not can_pay_cust)
        ]
        return CommitGroundForcesAction(landings=self._distribute_landings(landable, pid, inf_in_space))

    def _plan_home_production(self, state: AuthoritativeState, pid: FactionId) -> TacticalAction | None:
        # Find best unactivated system with our Space Dock
        for sid, sys in state.systems.items():
            if pid in sys.command_tokens:
                continue
            if any(o != pid and fl.total_ships() > 0 for o, fl in sys.space_units.items()):
                continue
            docks = [p for p in sys.planets if p.owner == pid and p.unit_count(UnitType.SPACE_DOCK) > 0]
            if not docks:
                continue
            build = self._plan_best_build(state, pid, sid, docks[0].planet_id)
            if build is not None:
                return TacticalAction(target_system=sid, produce=[build])
        return None

    def _plan_best_build(
        self, state: AuthoritativeState, pid: FactionId, system_id: str, planet_id: str
    ) -> UnitBuild | None:
        pl = state.players[pid]
        techs = set(pl.technologies)
        tg_val = 2 if "mirror_computing" in techs else 1
        budget = ready_resources(state, pid) + pl.trade_goods * tg_val
        if budget < 2:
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
        nf_room = max(0, fleet_lim - existing_nf)

        builds: dict[UnitType, int] = {}
        units_built = 0

        def try_add(u: UnitType, cnt: int = 1) -> bool:
            nonlocal units_built, nf_room
            if is_supernova_prod and u == UnitType.INFANTRY:
                return False
            if units_built + cnt > prod_cap:
                return False
            if u == UnitType.WAR_SUN and not can_produce_war_sun(pid, techs, state.ruleset):
                return False
            spec = get_unit_spec(u, pid, techs, ruleset=state.ruleset)
            if spec.plastic_limit is not None:
                on_board = count_player_plastic(state, pid, u) + builds.get(u, 0)
                if on_board + cnt > spec.plastic_limit:
                    return False
            if u in NON_FIGHTER_SHIPS and cnt > nf_room:
                return False
            trial = dict(builds)
            trial[u] = trial.get(u, 0) + cnt
            reg_con = any(law.agenda_id == "regulated_conscription" for law in state.active_laws)
            if production_cost(trial, pid, techs, regulated_conscription=reg_con, ruleset=state.ruleset) > budget:
                return False
            builds[u] = trial[u]
            units_built += cnt
            if u in NON_FIGHTER_SHIPS:
                nf_room -= cnt
            return True

        # Build War Sun (if unlocked & affordable), Dreadnought/Carrier, Cruiser/Destroyer, Infantry/Fighters
        if can_produce_war_sun(pid, techs, state.ruleset) and budget >= 10:
            try_add(UnitType.WAR_SUN, 1)
        if "gather_a_mighty_fleet" in pl.secret_objectives and count_player_plastic(state, pid, UnitType.DREADNOUGHT) < 5:
            try_add(UnitType.DREADNOUGHT, 1)
        if count_player_plastic(state, pid, UnitType.CARRIER) < 2:
            try_add(UnitType.CARRIER, 1)
        try_add(UnitType.DREADNOUGHT, 1)
        try_add(UnitType.CRUISER, 1)
        try_add(UnitType.DESTROYER, 1)
        if try_add(UnitType.INFANTRY, 2):
            pass
        # Fighters need capacity: Space Docks here + existing ships + ships built in this same build
        new_cap = sum(get_unit_spec(u, pid, techs, ruleset=state.ruleset).capacity * c for u, c in builds.items() if u in NON_FIGHTER_SHIPS)
        fighter_room = remaining_fighter_capacity(state, pid, system_id) + new_cap
        if fighter_room >= 2:
            try_add(UnitType.FIGHTER, 2)
        elif fighter_room == 1:
            try_add(UnitType.FIGHTER, 1)

        if not builds:
            return None
        return UnitBuild(planet_id=planet_id, units=builds)

    def _pick_best_tech(self, state: AuthoritativeState, pid: FactionId, cost: int = 0) -> str | None:
        pl = state.players[pid]
        owned = set(pl.technologies)
        specs = available_tech_specialties(state, pid)
        ignore_one = pid == FactionId.JOL_NAR
        rs = get_ruleset(state.ruleset, require_implemented=False)
        ignore_ws = any(law.agenda_id == "publicize_weapon_schematics" for law in state.active_laws) and any(
            "war_sun" in p.technologies or "prototype_war_sun_ii" in p.technologies for p in state.players.values()
        )
        eligible = [
            tid
            for tid in rs.technologies
            if can_research_tech(
                tid,
                owned,
                specs,
                ignore_one_non_upgrade_prereq=ignore_one,
                faction=pid,
                ruleset=state.ruleset,
                ignore_war_sun_prereqs=ignore_ws,
            )
            and (cost <= 0 or tech_research_payment(state, pid, tid, cost) is not None)
        ]
        if not eligible:
            return None

        unscored = self._unscored_public_objectives(state, pid)
        # Prioritize unit upgrades when unit-upgrade Public Objectives are active
        if unscored & {"develop_weaponry", "revolutionize_warfare"}:
            upgrades = [tid for tid in eligible if TECHNOLOGIES[tid].color == TechColor.UNIT_UPGRADE]
            if upgrades:
                return upgrades[0]

        # Prioritize completing pairs of 2 techs in a color when Diversify Research / Master the Sciences are active
        if unscored & {"diversify_research", "master_the_sciences"}:
            color_counts: dict[TechColor, int] = {}
            for ot in owned:
                if ot in TECHNOLOGIES and TECHNOLOGIES[ot].color != TechColor.UNIT_UPGRADE:
                    c = TECHNOLOGIES[ot].color
                    color_counts[c] = color_counts.get(c, 0) + 1
            for tid in eligible:
                c = TECHNOLOGIES[tid].color
                if c != TechColor.UNIT_UPGRADE and color_counts.get(c, 0) == 1:
                    return tid

        for tid in TECH_PRIORITY:
            if tid in eligible:
                return tid
        return eligible[0]

    def _choose_secondary(
        self, state: AuthoritativeState, pid: FactionId, card: StrategyCardId
    ) -> ResolveSecondaryAction:
        pl = state.players[pid]
        if card == StrategyCardId.TRADE:
            if pl.free_trade_secondary or pid == FactionId.HACAN:
                return ResolveSecondaryAction(card_id=card, accept=True)
            return ResolveSecondaryAction(card_id=card, accept=False)

        if card == StrategyCardId.TECHNOLOGY:
            best_t = self._pick_best_tech(state, pid, cost=0 if pid == FactionId.JOL_NAR else 4)
            can_afford = pid == FactionId.JOL_NAR or (ready_resources(state, pid) + pl.trade_goods) >= 4
            if best_t and pl.strategy_tokens >= 1 and can_afford:
                return ResolveSecondaryAction(card_id=card, accept=True, params={"tech_id": best_t})
            return ResolveSecondaryAction(card_id=card, accept=False)

        if card == StrategyCardId.LEADERSHIP:
            inf_avail = ready_influence(state, pid)
            if inf_avail >= 3 and pl.tactic_tokens < 4:
                return ResolveSecondaryAction(card_id=card, accept=True, params={"tokens": min(2, inf_avail // 3)})
            return ResolveSecondaryAction(card_id=card, accept=False)

        scored_secrets = sum(
            1
            for oid in pl.scored_objectives
            if oid in OBJECTIVES and OBJECTIVES[oid].stage in (ObjectiveStage.SECRET_ACTION, ObjectiveStage.SECRET_STATUS)
        )
        if card == StrategyCardId.IMPERIAL and (len(pl.secret_objectives) + scored_secrets) < 3 and pl.strategy_tokens >= 2:
            return ResolveSecondaryAction(card_id=card, accept=True)

        if card == StrategyCardId.DIPLOMACY and pl.strategy_tokens >= 2:
            exh = sorted((p for p in controlled_planets(state, pid) if p.exhausted), key=lambda x: x.resources + x.influence, reverse=True)
            if pid == FactionId.XXCHA or sum(p.resources + p.influence for p in exh[:2]) >= 4:
                return ResolveSecondaryAction(
                    card_id=card, accept=True, params={"ready_planets": [p.planet_id for p in exh[:2]]}
                )

        if card == StrategyCardId.POLITICS and pl.strategy_tokens >= 2 and len(pl.action_cards) <= 4:
            return ResolveSecondaryAction(card_id=card, accept=True)

        if card == StrategyCardId.CONSTRUCTION and pl.strategy_tokens >= 2:
            mine = controlled_planets(state, pid)
            docks_n = count_player_plastic(state, pid, UnitType.SPACE_DOCK)
            pds_n = count_player_plastic(state, pid, UnitType.PDS)
            no_dock = sorted((p for p in mine if p.unit_count(UnitType.SPACE_DOCK) == 0), key=lambda x: x.resources, reverse=True)
            if no_dock and docks_n < 3 and no_dock[0].resources >= 2:
                return ResolveSecondaryAction(
                    card_id=card, accept=True, params={"planet_id": no_dock[0].planet_id, "structure": "space_dock"}
                )
            pds_cands = sorted((p for p in mine if p.unit_count(UnitType.PDS) < 2), key=lambda x: x.resources + x.influence, reverse=True)
            if pds_cands and pds_n < 6:
                return ResolveSecondaryAction(
                    card_id=card, accept=True, params={"planet_id": pds_cands[0].planet_id, "structure": "pds"}
                )

        if (
            card == StrategyCardId.WARFARE
            and pl.strategy_tokens >= 2
            and not self._should_preserve_for_status_scoring(state, pid)
            and (ready_resources(state, pid) + pl.trade_goods) >= 4
        ):
            home_id = FACTIONS[pid].home_system_id
            home_sys = state.systems[home_id]
            if not any(o != pid and fl.total_ships() > 0 for o, fl in home_sys.space_units.items()):
                dock_p = next((p for p in home_sys.planets if p.owner == pid and p.unit_count(UnitType.SPACE_DOCK) > 0), None)
                if dock_p is not None:
                    b = self._plan_best_build(state, pid, home_id, dock_p.planet_id)
                    if b is not None:
                        return ResolveSecondaryAction(
                            card_id=card, accept=True, params={"builds": [b.model_dump(mode="json")]}
                        )

        return ResolveSecondaryAction(card_id=card, accept=False)

    def _choose_objectives(
        self, state: AuthoritativeState, pid: FactionId, pubs: list[str], secs: list[str]
    ) -> ScoreObjectiveAction:
        pub_pick = None
        if pubs:
            pubs_sorted = sorted(pubs, key=lambda oid: OBJECTIVES[oid].vp, reverse=True)
            pub_pick = pubs_sorted[0]
        sec_pick = secs[0] if secs else None
        return ScoreObjectiveAction(public_objective_id=pub_pick, secret_objective_id=sec_pick)

    def _choose_token_split(
        self, state: AuthoritativeState, pid: FactionId, total: int, max_fleet: int
    ) -> RedistributeTokensAction:
        # Keep fleet pool at least 3-4 (or max ships in any system), 1-2 strategy tokens, rest tactic
        max_nf = max(
            (fl.total_non_fighter_ships() for s in state.systems.values() if (fl := s.space_units.get(pid))),
            default=3,
        )
        needed_fleet = max(3, max_nf - (2 if pid == FactionId.BARONY else 0))
        fleet = min(max_fleet, needed_fleet, total)
        rem = total - fleet
        strat = min(2, rem)
        tactic = rem - strat
        return RedistributeTokensAction(tactic=tactic, fleet=fleet, strategy=strat)

    def _choose_agenda_vote(
        self, state: AuthoritativeState, pid: FactionId, ctx: dict
    ) -> VoteAgendaAction:
        aid = ctx["agenda_id"]
        adef = AGENDAS[aid]
        outcomes = ctx["valid_outcomes"]
        ready = [p for p in controlled_planets(state, pid) if not p.exhausted and p.influence > 0]
        if not ready:
            return VoteAgendaAction(outcome=None, exhausted_planets=[])

        if adef.outcome_type == AgendaOutcomeType.ELECT_PLAYER:
            if aid == "public_execution":
                rivals = [o for o in outcomes if o != pid.value]
                if rivals:
                    # Target rival with highest VP, then most action cards
                    rivals.sort(
                        key=lambda f: (
                            state.players[FactionId(f)].vp,
                            len(state.players[FactionId(f)].action_cards),
                            f,
                        ),
                        reverse=True,
                    )
                    target = rivals[0]
                else:
                    target = outcomes[0]
            else:
                target = pid.value if pid.value in outcomes else outcomes[0]
        elif adef.outcome_type == AgendaOutcomeType.ELECT_PLANET:
            my_pids = {p.planet_id for p in controlled_planets(state, pid)}
            # Destructive agendas hurt the elected planet's owner -> elect a rival's planet, NEVER our own!
            destructive = aid in ("colonial_redistribution", "core_mining", "demilitarized_zone")
            if destructive:
                rival_opts = [o for o in outcomes if o not in my_pids]
                target = rival_opts[0] if rival_opts else outcomes[0]
            else:
                target = next((o for o in outcomes if o in my_pids), outcomes[0])
        else:
            # FOR_AGAINST heuristic
            if aid in ("seed_of_an_empire",):
                max_vp = max(p.vp for p in state.players.values())
                target = "for" if state.players[pid].vp == max_vp else "against"
            elif aid in ("economic_equality",):
                target = "for" if state.players[pid].trade_goods < 5 else "against"
            elif aid in ("mutiny", "shared_research", "incentive_program"):
                target = "for"
            else:
                target = "against"

        # Spend half of ready influence planets on first agenda so we keep votes for the second
        ready.sort(key=lambda p: p.influence, reverse=True)
        spend = [p.planet_id for p in ready[: max(1, len(ready) // 2)]]
        return VoteAgendaAction(outcome=target, exhausted_planets=spend)
