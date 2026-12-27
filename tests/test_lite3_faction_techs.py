"""TDD tests for all 18 faction technologies (9 playable factions x 2) in lite-3 (#29)."""

from __future__ import annotations

from tibench.engine.combat import auto_assign_hits, fleet_total_hp, validate_hit_assignments
from tibench.engine.map_gen import can_ship_reach, get_adjacent_systems
from tibench.engine.models import (
    ActivateSystemAction,
    ComponentAction,
    HitAssignment,
    MoveShipsAction,
    PlayReactiveAction,
    SelectStrategyCardAction,
    SpaceFleet,
    TacticalAction,
    UnitBuild,
    UnitMove,
)
from tibench.engine.state_machine import GameEngine
from tibench.rules.rulesets import get_ruleset
from tibench.rules.techs import TECHNOLOGIES, can_research_tech
from tibench.rules.types import AnomalyType, FactionId, Phase, StrategyCardId, UnitType
from tibench.rules.units import get_unit_spec, production_cost


def _make_action_engine(
    factions: list[FactionId],
    *,
    seed: int = 42,
) -> GameEngine:
    eng = GameEngine.create("test_ftechs", seed=seed, num_players=len(factions), factions=factions, ruleset="lite-3")
    eng.state.phase = Phase.ACTION
    eng.state.turn_order = list(factions)
    eng.state.active_player_idx = 0
    eng.state.strategy_pick_queue = []
    cards = list(StrategyCardId)
    for i, f in enumerate(factions):
        eng.state.players[f].strategy_cards = [cards[i]]
        eng.state.players[f].exhausted_strategy_cards = []
    return eng


# ---------------------------------------------------------------------------
# Seam 1: Catalog & Faction Exclusivity
# ---------------------------------------------------------------------------


def test_all_18_faction_techs_in_lite3_and_exclusive_to_owner_faction() -> None:
    rs3 = get_ruleset("lite-3")
    rs2 = get_ruleset("lite-2")
    expected: dict[FactionId, tuple[str, str]] = {
        FactionId.SOL: ("advanced_carrier_ii", "spec_ops_ii"),
        FactionId.HACAN: ("production_biomes", "quantum_datahub_node"),
        FactionId.BARONY: ("l4_disruptors", "non_euclidean_shielding"),
        FactionId.JOL_NAR: ("e_res_siphons", "spatial_conduit_cylinder"),
        FactionId.SARDAKK: ("valkyrie_particle_weave", "exotrireme_ii"),
        FactionId.XXCHA: ("instinct_training", "nullification_field"),
        FactionId.WINNU: ("lazax_gate_folding", "hegemonic_trade_policy"),
        FactionId.MENTAK: ("salvage_operations", "mirror_computing"),
        FactionId.MUAAT: ("magmus_reactor", "prototype_war_sun_ii"),
    }
    all_base_colored = {
        "antimass_deflectors", "gravity_drive", "fleet_logistics", "light_wave_deflector",
        "neural_motivator", "dacxive_animators", "hyper_metabolism", "x89_bacterial_weapon",
        "plasma_scoring", "magen_defense_grid", "duranium_armor", "assault_cannon",
        "sarween_tools", "graviton_laser_system", "transit_diodes", "integrated_economy",
    }
    for fac, (t1, t2) in expected.items():
        for tid in (t1, t2):
            assert tid in TECHNOLOGIES
            assert TECHNOLOGIES[tid].faction == fac
            assert tid in rs3.technologies
            assert tid not in rs2.technologies
            assert can_research_tech(tid, all_base_colored, {}, faction=fac, ruleset="lite-3")
            other = FactionId.HACAN if fac != FactionId.HACAN else FactionId.SOL
            assert not can_research_tech(tid, all_base_colored, {}, faction=other, ruleset="lite-3")

    # Replaced generic unit upgrades cannot be researched by the faction with the override in lite-3
    assert not can_research_tech("carrier_ii", all_base_colored, {}, faction=FactionId.SOL, ruleset="lite-3")
    assert not can_research_tech("infantry_ii", all_base_colored, {}, faction=FactionId.SOL, ruleset="lite-3")
    assert not can_research_tech("dreadnought_ii", all_base_colored, {}, faction=FactionId.SARDAKK, ruleset="lite-3")
    assert not can_research_tech("war_sun", all_base_colored, {}, faction=FactionId.MUAAT, ruleset="lite-3")


# ---------------------------------------------------------------------------
# Seam 2: Sol (Advanced Carrier II, Spec Ops II)
# ---------------------------------------------------------------------------


def test_sol_advanced_carrier_ii_and_spec_ops_ii() -> None:
    ac2 = get_unit_spec(UnitType.CARRIER, FactionId.SOL, {"advanced_carrier_ii"}, ruleset="lite-3")
    assert ac2.move == 2 and ac2.capacity == 8 and ac2.sustain_damage is True
    so2 = get_unit_spec(UnitType.INFANTRY, FactionId.SOL, {"spec_ops_ii"}, ruleset="lite-3")
    assert so2.combat == 6


# ---------------------------------------------------------------------------
# Seam 2: Hacan (Production Biomes, Quantum Datahub Node)
# ---------------------------------------------------------------------------


def test_hacan_production_biomes_and_quantum_datahub_node() -> None:
    eng = _make_action_engine([FactionId.HACAN, FactionId.SOL, FactionId.BARONY, FactionId.XXCHA])
    hacan = eng.state.players[FactionId.HACAN]
    sol = eng.state.players[FactionId.SOL]
    hacan.technologies.append("production_biomes")
    hacan.strategy_tokens = 2
    hacan.trade_goods = 0
    sol.trade_goods = 0

    res = eng.step(
        FactionId.HACAN,
        ComponentAction(component_id="production_biomes", params={"target_faction": FactionId.SOL.value}),
    )
    assert res.ok, res.error
    assert hacan.trade_goods == 4
    assert sol.trade_goods == 2
    assert hacan.strategy_tokens == 1
    assert "production_biomes" in hacan.exhausted_technologies

    # Quantum Datahub Node at end of Strategy Phase
    eng2 = GameEngine.create(
        "test_qdn",
        seed=11,
        num_players=4,
        factions=[FactionId.HACAN, FactionId.SOL, FactionId.BARONY, FactionId.XXCHA],
        ruleset="lite-3",
    )
    h2 = eng2.state.players[FactionId.HACAN]
    s2 = eng2.state.players[FactionId.SOL]
    h2.technologies.append("quantum_datahub_node")
    h2.trade_goods = 4
    h2.strategy_tokens = 2
    # Complete strategy card picks (4p -> 8 picks)
    all_cards = list(StrategyCardId)
    while eng2.state.phase == Phase.STRATEGY and not eng2.state.reactive_stack:
        dec = eng2.get_pending_decision()
        assert dec is not None
        taken = {c for pl in eng2.state.players.values() for c in pl.strategy_cards}
        pick = next(c for c in all_cards if c not in taken)
        r = eng2.step(dec.player_id, SelectStrategyCardAction(card_id=pick))
        assert r.ok, r.error
    dec_qdn = eng2.get_pending_decision()
    assert dec_qdn is not None and dec_qdn.kind == "play_reactive" and dec_qdn.player_id == FactionId.HACAN
    h_card = h2.strategy_cards[0]
    s_card = s2.strategy_cards[0]
    r_qdn = eng2.step(
        FactionId.HACAN,
        PlayReactiveAction(
            play=True,
            option_id="quantum_datahub_node",
            params={"target_faction": FactionId.SOL.value, "give_card": h_card.value, "take_card": s_card.value},
        ),
    )
    assert r_qdn.ok, r_qdn.error
    assert s_card in h2.strategy_cards and h_card in s2.strategy_cards
    assert h2.trade_goods == 1 and s2.trade_goods == 3
    assert eng2.state.phase == Phase.ACTION


# ---------------------------------------------------------------------------
# Seam 2: Barony (L4 Disruptors, Non-Euclidean Shielding)
# ---------------------------------------------------------------------------


def test_barony_l4_disruptors_and_non_euclidean_shielding() -> None:
    # Non-Euclidean Shielding: 1 sustain cancels 2 hits
    fl = SpaceFleet(units={UnitType.DREADNOUGHT: 1, UnitType.FIGHTER: 1})
    techs = {"non_euclidean_shielding"}
    assert fleet_total_hp(fl, FactionId.BARONY, techs, ruleset="lite-3") == 4  # 2 ships + 2 sustain hits
    auto = auto_assign_hits(fl, FactionId.BARONY, techs, hits=2, ruleset="lite-3")
    assert auto == [HitAssignment(unit_type=UnitType.DREADNOUGHT, action="sustain", count=1)]
    ok, msg = validate_hit_assignments(fl, FactionId.BARONY, techs, hits=2, assignments=auto, ruleset="lite-3")
    assert ok, msg

    # L4 Disruptors: Space Cannon Defense cannot fire against Barony during invasion
    eng = _make_action_engine([FactionId.BARONY, FactionId.SOL, FactionId.HACAN, FactionId.XXCHA])
    eng.state.players[FactionId.BARONY].technologies.append("l4_disruptors")
    eng.state.custodians_claimed = True
    mec = eng.state.systems["18_mecatol"]
    mec_p = mec.planets[0]
    mec_p.owner = FactionId.XXCHA
    mec_p.units = {UnitType.PDS: 2, UnitType.INFANTRY: 1}
    mec.get_fleet(FactionId.BARONY).units = {UnitType.CARRIER: 1, UnitType.INFANTRY: 4}

    res = eng.step(
        FactionId.BARONY,
        TacticalAction(
            target_system="18_mecatol",
            land_ground_forces=[{"planet_id": "mecatol_rex", "infantry": 4}],  # type: ignore[list-item]
        ),
    )
    assert res.ok, res.error
    assert not any(e.event_type == "SPACE_CANNON_DEFENSE_FIRED" for e in res.events)


# ---------------------------------------------------------------------------
# Seam 2: Jol-Nar (E-Res Siphons, Spatial Conduit Cylinder)
# ---------------------------------------------------------------------------


def test_jol_nar_e_res_siphons_and_spatial_conduit_cylinder() -> None:
    eng = _make_action_engine([FactionId.SOL, FactionId.JOL_NAR, FactionId.HACAN, FactionId.XXCHA])
    jn = eng.state.players[FactionId.JOL_NAR]
    jn.technologies.extend(["e_res_siphons", "spatial_conduit_cylinder"])
    jn.trade_goods = 0

    # Sol activates a system containing Jol-Nar ships -> Jol-Nar gains 4 TG
    eng.state.systems["18_mecatol"].get_fleet(FactionId.JOL_NAR).units[UnitType.CRUISER] = 1
    res = eng.step(FactionId.SOL, ActivateSystemAction(target_system="18_mecatol"))
    assert res.ok, res.error
    assert jn.trade_goods == 4

    # Spatial Conduit Cylinder: Jol-Nar activates a system containing its units, exhausts SCC ->
    # ships from home_jol_nar (distance 3 away!) can reach 18_mecatol in 1 move!
    eng2 = _make_action_engine([FactionId.JOL_NAR, FactionId.SOL, FactionId.HACAN, FactionId.XXCHA])
    jn2 = eng2.state.players[FactionId.JOL_NAR]
    jn2.technologies.append("spatial_conduit_cylinder")
    eng2.state.systems["18_mecatol"].get_fleet(FactionId.JOL_NAR).units[UnitType.FIGHTER] = 1
    eng2.state.systems["home_jol_nar"].get_fleet(FactionId.JOL_NAR).units[UnitType.DREADNOUGHT] = 1
    jn2.fleet_tokens = 4

    r_act = eng2.step(FactionId.JOL_NAR, ActivateSystemAction(target_system="18_mecatol"))
    assert r_act.ok, r_act.error
    dec = eng2.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive" and dec.player_id == FactionId.JOL_NAR
    r_scc = eng2.step(FactionId.JOL_NAR, PlayReactiveAction(play=True, option_id="spatial_conduit_cylinder"))
    assert r_scc.ok, r_scc.error
    assert "spatial_conduit_cylinder" in jn2.exhausted_technologies
    r_mv = eng2.step(
        FactionId.JOL_NAR,
        MoveShipsAction(moves=[UnitMove(from_system="home_jol_nar", units={UnitType.DREADNOUGHT: 1})]),
    )
    assert r_mv.ok, r_mv.error
    assert eng2.state.systems["18_mecatol"].get_fleet(FactionId.JOL_NAR).count(UnitType.DREADNOUGHT) == 1


# ---------------------------------------------------------------------------
# Seam 2: Sardakk N'orr (Valkyrie Particle Weave, Exotrireme II)
# ---------------------------------------------------------------------------


def test_sardakk_valkyrie_particle_weave_and_exotrireme_ii_sacrifice() -> None:
    eng = _make_action_engine([FactionId.SARDAKK, FactionId.SOL, FactionId.HACAN, FactionId.XXCHA], seed=15)
    eng.state.players[FactionId.SARDAKK].technologies.append("valkyrie_particle_weave")
    eng.state.custodians_claimed = True
    mec = eng.state.systems["18_mecatol"]
    mec_p = mec.planets[0]
    mec_p.owner = FactionId.HACAN
    mec_p.units = {UnitType.INFANTRY: 6}
    mec.get_fleet(FactionId.SARDAKK).units = {UnitType.CARRIER: 1, UnitType.INFANTRY: 6}

    res = eng.step(
        FactionId.SARDAKK,
        TacticalAction(
            target_system="18_mecatol",
            land_ground_forces=[{"planet_id": "mecatol_rex", "infantry": 6}],  # type: ignore[list-item]
        ),
    )
    assert res.ok, res.error
    g_rounds = [e for e in res.events if e.event_type == "COMBAT_ROUND_RESOLVED" and e.payload.get("combat_type") == "ground"]
    # Any round where defender scored >= 1 hit must show attacker_hits = rolled_hits + 1!
    checked = False
    for gr in g_rounds:
        if gr.payload["defender_hits"] > 0:
            rolled_att = sum(1 for r in gr.payload["attacker_rolls"] if r["hit"])
            assert gr.payload["attacker_hits"] == rolled_att + 1
            checked = True
    assert checked

    # Exotrireme II: after round 1 of space combat, sacrifice Exotrireme II to destroy 2 enemy ships
    eng2 = _make_action_engine([FactionId.SARDAKK, FactionId.HACAN, FactionId.SOL, FactionId.XXCHA], seed=3)
    eng2.state.players[FactionId.SARDAKK].technologies.append("exotrireme_ii")
    mec2 = eng2.state.systems["18_mecatol"]
    mec2.get_fleet(FactionId.SARDAKK).units = {UnitType.DREADNOUGHT: 2, UnitType.FIGHTER: 4}
    mec2.get_fleet(FactionId.HACAN).units = {UnitType.DREADNOUGHT: 2, UnitType.CARRIER: 1}
    r1 = eng2.step(FactionId.SARDAKK, TacticalAction(target_system="18_mecatol"))
    assert r1.ok, r1.error
    # Resolve any hit assignments until after_combat_round reactive window appears
    saw_exo = False
    for _ in range(15):
        dec = eng2.get_pending_decision()
        if dec is None:
            break
        if dec.kind == "play_reactive" and "exotrireme_sacrifice" in dec.context.get("options", []):
            saw_exo = True
            hacan_ships_before = mec2.get_fleet(FactionId.HACAN).total_ships()
            r_exo = eng2.step(dec.player_id, PlayReactiveAction(play=True, option_id="exotrireme_sacrifice"))
            assert r_exo.ok, r_exo.error
            exo_evs = [e for e in r_exo.events if e.event_type == "UNITS_DESTROYED" and e.payload.get("reason") == "exotrireme_sacrifice"]
            assert any(e.payload["faction"] == FactionId.SARDAKK.value and e.payload["units"] == {UnitType.DREADNOUGHT.value: 1} for e in exo_evs)
            opp_exo = [e for e in exo_evs if e.payload["faction"] == FactionId.HACAN.value]
            assert len(opp_exo) == 1 and sum(opp_exo[0].payload["units"].values()) == min(2, hacan_ships_before)
            break
        if dec.kind == "combat_assign_hits":
            from tibench.engine.combat import auto_assign_hits as _auto
            from tibench.engine.models import CombatDecisionAction
            fl = eng2.state.systems[dec.context["system_id"]].space_units[dec.player_id]
            aa = _auto(fl, dec.player_id, set(eng2.state.players[dec.player_id].technologies), dec.context["hits"], ruleset="lite-3")
            assert eng2.step(dec.player_id, CombatDecisionAction(assign_hits=aa)).ok
        elif dec.kind == "play_reactive":
            assert eng2.step(dec.player_id, PlayReactiveAction(play=False)).ok
        else:
            break
    assert saw_exo


# ---------------------------------------------------------------------------
# Seam 2: Xxcha (Instinct Training, Nullification Field)
# ---------------------------------------------------------------------------


def test_xxcha_instinct_training_and_nullification_field() -> None:
    eng = _make_action_engine([FactionId.SOL, FactionId.XXCHA, FactionId.HACAN, FactionId.BARONY])
    sol = eng.state.players[FactionId.SOL]
    xxcha = eng.state.players[FactionId.XXCHA]
    xxcha.technologies.extend(["instinct_training", "nullification_field"])
    xxcha.strategy_tokens = 2
    sol.action_cards = ["mining_initiative"]
    sol_tg_before = sol.trade_goods

    # Instinct Training cancels Sol's Mining Initiative
    r1 = eng.step(FactionId.SOL, ComponentAction(component_id="mining_initiative"))
    assert r1.ok, r1.error
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive" and dec.player_id == FactionId.XXCHA
    assert "instinct_training" in dec.context.get("options", [])
    r_it = eng.step(FactionId.XXCHA, PlayReactiveAction(play=True, option_id="instinct_training"))
    assert r_it.ok, r_it.error
    assert sol.trade_goods == sol_tg_before
    assert "instinct_training" in xxcha.exhausted_technologies
    assert xxcha.strategy_tokens == 1

    # Nullification Field ends Sol's turn immediately after activating a system with Xxcha ships
    eng.state.active_player_idx = 0
    eng.state.systems["18_mecatol"].get_fleet(FactionId.XXCHA).units[UnitType.CRUISER] = 1
    r2 = eng.step(FactionId.SOL, ActivateSystemAction(target_system="18_mecatol"))
    assert r2.ok, r2.error
    dec2 = eng.get_pending_decision()
    assert dec2 is not None and dec2.kind == "play_reactive" and dec2.player_id == FactionId.XXCHA
    assert "nullification_field" in dec2.context.get("options", [])
    r_nf = eng.step(FactionId.XXCHA, PlayReactiveAction(play=True, option_id="nullification_field"))
    assert r_nf.ok, r_nf.error
    assert "nullification_field" in xxcha.exhausted_technologies
    assert eng.state.tactical is None
    assert eng.state.turn_order[eng.state.active_player_idx] == FactionId.XXCHA


# ---------------------------------------------------------------------------
# Seam 2: Winnu (Lazax Gate Folding, Hegemonic Trade Policy)
# ---------------------------------------------------------------------------


def test_winnu_lazax_gate_folding_and_hegemonic_trade_policy() -> None:
    eng = _make_action_engine([FactionId.WINNU, FactionId.SOL, FactionId.HACAN, FactionId.XXCHA])
    winnu = eng.state.players[FactionId.WINNU]
    winnu.technologies.extend(["lazax_gate_folding", "hegemonic_trade_policy"])

    # Passive Lazax Gate Folding: Mecatol acts as alpha+beta wormhole when Winnu does not control it
    alpha_sid = next(sid for sid, s in eng.state.systems.items() if s.wormhole is not None)
    eng.state.systems[alpha_sid].get_fleet(FactionId.WINNU).units[UnitType.CRUISER] = 1
    r_act = eng.step(FactionId.WINNU, ActivateSystemAction(target_system="18_mecatol"))
    assert r_act.ok, r_act.error
    r_mv = eng.step(
        FactionId.WINNU,
        MoveShipsAction(moves=[UnitMove(from_system=alpha_sid, units={UnitType.CRUISER: 1})]),
    )
    assert r_mv.ok, r_mv.error
    assert eng.state.systems["18_mecatol"].get_fleet(FactionId.WINNU).count(UnitType.CRUISER) == 1

    # Active Lazax Gate Folding: if Winnu controls Mecatol, exhaust to place 1 infantry there
    eng.state.active_player_idx = 0
    mec_p = eng.state.systems["18_mecatol"].planets[0]
    mec_p.owner = FactionId.WINNU
    mec_p.units = {UnitType.INFANTRY: 1}
    r_lgf = eng.step(FactionId.WINNU, ComponentAction(component_id="lazax_gate_folding"))
    assert r_lgf.ok, r_lgf.error
    assert mec_p.unit_count(UnitType.INFANTRY) == 2
    assert "lazax_gate_folding" in winnu.exhausted_technologies

    # Hegemonic Trade Policy: Winnu home planet is 3R / 4I -> swapping gives 4R & production cap 6!
    eng.state.active_player_idx = 0
    winnu.trade_goods = 0
    # Normally Winnu (3R) + Sarween (-1) could spend 4 res total (1 Dreadnought = 4 -> 3 with Sarween),
    # and prod cap = 3 + 2 = 5. With Hegemonic Trade Policy swap (4R / 3I), prod cap = 4 + 2 = 6 and ready res = 4!
    winnu.fleet_tokens = 6
    # Produce 6 fighters (cost 3 - 1 sarween = 2, needs prod cap 6 > 5!)
    r_htp = eng.step(
        FactionId.WINNU,
        TacticalAction(
            target_system="home_winnu",
            produce=[UnitBuild(planet_id="winnu", units={UnitType.INFANTRY: 6})],
        ),
    )
    assert r_htp.ok, r_htp.error
    assert "hegemonic_trade_policy" in winnu.exhausted_technologies


# ---------------------------------------------------------------------------
# Seam 2: Mentak (Salvage Operations, Mirror Computing)
# ---------------------------------------------------------------------------


def test_mentak_mirror_computing_and_salvage_operations() -> None:
    eng = _make_action_engine([FactionId.MENTAK, FactionId.SOL, FactionId.HACAN, FactionId.XXCHA], seed=21)
    mentak = eng.state.players[FactionId.MENTAK]
    mentak.technologies.extend(["mirror_computing", "salvage_operations"])

    # Mirror Computing: 2 TG pay for a 4-resource Dreadnought (3 with Sarween -> 2 TG covers 4 res!)
    mentak.trade_goods = 2
    mentak.fleet_tokens = 6
    eng.state.systems["home_mentak"].planets[0].exhausted = True  # Force paying strictly with TG!
    # Remove sarween so Dreadnought costs exactly 4 resources -> 2 TG with Mirror Computing!
    mentak.technologies.remove("sarween_tools")
    r_mc = eng.step(
        FactionId.MENTAK,
        TacticalAction(
            target_system="home_mentak",
            produce=[UnitBuild(planet_id="moll_primus", units={UnitType.DREADNOUGHT: 1})],
            spend_trade_goods=2,
        ),
    )
    assert r_mc.ok, r_mc.error
    assert mentak.trade_goods == 0
    assert eng.state.systems["home_mentak"].get_fleet(FactionId.MENTAK).count(UnitType.DREADNOUGHT) == 1

    # Salvage Operations: Mentak wins a space combat where a Cruiser was destroyed -> +1 TG and produce 1 Cruiser
    eng.state.active_player_idx = 0
    mentak.trade_goods = 5
    mec = eng.state.systems["18_mecatol"]
    mec.get_fleet(FactionId.MENTAK).units = {UnitType.DREADNOUGHT: 3, UnitType.CRUISER: 1}
    mec.get_fleet(FactionId.HACAN).units = {UnitType.CRUISER: 1}
    r_sc = eng.step(FactionId.MENTAK, TacticalAction(target_system="18_mecatol"))
    assert r_sc.ok, r_sc.error
    all_ev = list(r_sc.events)
    for _ in range(15):
        dec = eng.get_pending_decision()
        if dec is None:
            break
        if dec.kind == "play_reactive" and "salvage_operations" in dec.context.get("options", []):
            break
        if dec.kind == "combat_assign_hits":
            from tibench.engine.models import CombatDecisionAction
            fl = eng.state.systems[dec.context["system_id"]].space_units[dec.player_id]
            aa = auto_assign_hits(fl, dec.player_id, set(eng.state.players[dec.player_id].technologies), dec.context["hits"], ruleset="lite-3")
            rr = eng.step(dec.player_id, CombatDecisionAction(assign_hits=aa))
            assert rr.ok, rr.error
            all_ev.extend(rr.events)
        elif dec.kind == "combat_retreat":
            from tibench.engine.models import CombatDecisionAction
            rr = eng.step(dec.player_id, CombatDecisionAction(retreat_to=None))
            assert rr.ok, rr.error
            all_ev.extend(rr.events)
        elif dec.kind == "play_reactive":
            rr = eng.step(dec.player_id, PlayReactiveAction(play=False))
            assert rr.ok, rr.error
            all_ev.extend(rr.events)
        else:
            break
    # Check Salvage Operations TG gain event
    salvage_tg = [e for e in all_ev if e.event_type == "TRADE_GOODS_CHANGED" and e.payload.get("reason") == "salvage_operations"]
    assert len(salvage_tg) == 1 and salvage_tg[0].payload["delta"] == 1
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive" and dec.player_id == FactionId.MENTAK
    assert "salvage_operations" in dec.context.get("options", [])
    cruisers_before = mec.get_fleet(FactionId.MENTAK).count(UnitType.CRUISER)
    r_so = eng.step(
        FactionId.MENTAK,
        PlayReactiveAction(play=True, option_id="salvage_operations", params={"unit_type": UnitType.CRUISER.value}),
    )
    assert r_so.ok, r_so.error
    assert mec.get_fleet(FactionId.MENTAK).count(UnitType.CRUISER) == cruisers_before + 1


# ---------------------------------------------------------------------------
# Seam 2: Muaat (Magmus Reactor, Prototype War Sun II)
# ---------------------------------------------------------------------------


def test_muaat_magmus_reactor_and_prototype_war_sun_ii() -> None:
    pws2 = get_unit_spec(UnitType.WAR_SUN, FactionId.MUAAT, {"prototype_war_sun_ii"}, ruleset="lite-3")
    assert pws2.cost == 10.0 and pws2.move == 3 and pws2.combat == 3 and pws2.combat_dice == 3
    assert production_cost({UnitType.WAR_SUN: 1}, FactionId.MUAAT, {"prototype_war_sun_ii"}, ruleset="lite-3") == 10

    eng = _make_action_engine([FactionId.MUAAT, FactionId.SOL, FactionId.HACAN, FactionId.XXCHA])
    muaat = eng.state.players[FactionId.MUAAT]
    muaat.technologies.append("magmus_reactor")
    muaat.trade_goods = 10
    muaat.fleet_tokens = 6

    adj = get_adjacent_systems(eng.state, "home_muaat", include_wormholes=False)[0]
    eng.state.systems[adj].anomaly = AnomalyType.SUPERNOVA
    eng.state.systems[adj].planets = []

    # With Magmus Reactor, Muaat ships can move INTO the Supernova
    ok_in, _ = can_ship_reach(eng.state, FactionId.MUAAT, "home_muaat", adj, move_value=1)
    assert ok_in is True

    # And produce up to 5 units inside the Supernova!
    eng.state.systems[adj].get_fleet(FactionId.MUAAT).units = {UnitType.WAR_SUN: 1}
    r_prod = eng.step(
        FactionId.MUAAT,
        TacticalAction(
            target_system=adj,
            produce=[UnitBuild(planet_id=adj, units={UnitType.FIGHTER: 4, UnitType.CRUISER: 1})],
            spend_trade_goods=4,
        ),
    )
    assert r_prod.ok, r_prod.error
    assert eng.state.systems[adj].get_fleet(FactionId.MUAAT).count(UnitType.FIGHTER) == 4
    assert eng.state.systems[adj].get_fleet(FactionId.MUAAT).count(UnitType.CRUISER) == 1
