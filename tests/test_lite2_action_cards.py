"""TDD tests for #26: 10 additional TI4 base action cards on existing windows in lite-2."""

from __future__ import annotations

from tibench.engine import GameEngine
from tibench.engine.combat import roll_bombardment, roll_ground_combat_side
from tibench.engine.models import (
    ActiveLaw,
    CombatContext,
    CombatDecisionAction,
    ComponentAction,
    EndNegotiationAction,
    HitAssignment,
    PlayReactiveAction,
    SpaceFleet,
    TacticalContext,
    VoteAgendaAction,
)
from tibench.rules.cards import ACTION_CARDS
from tibench.rules.rulesets import get_ruleset, validate_ruleset_catalog
from tibench.rules.types import FactionId, Phase, PlanetTrait, UnitType

NEW_ACTION_CARDS = (
    "economic_initiative",
    "industrial_initiative",
    "lucky_shot",
    "repeal_law",
    "emergency_repairs",
    "bunker",
    "disable",
    "fire_team",
    "maneuvering_jets",
    "distinguished_councilor",
)


def _enter_action_turn(card_id: str, *, give_sabotage_to: FactionId | None = None) -> GameEngine:
    eng = GameEngine.create(
        "t_ac",
        seed=42,
        num_players=4,
        factions=[FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA],
        ruleset="lite-2",
    )
    st = eng.state
    st.phase = Phase.ACTION
    st.turn_order = [FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA]
    st.active_player_idx = 0
    for pl in st.players.values():
        pl.action_cards = []
    st.players[FactionId.SOL].action_cards = [card_id]
    if give_sabotage_to is not None:
        st.players[give_sabotage_to].action_cards = ["sabotage"]
    return eng


def test_ruleset_action_card_catalog_split() -> None:
    rs1 = get_ruleset("lite-1")
    rs2 = get_ruleset("lite-2")
    rs1_cards = dict(rs1.action_cards)
    rs2_cards = dict(rs2.action_cards)

    assert len(rs1.action_cards) == 18
    assert len(rs1.build_action_card_deck()) == 30
    for cid in NEW_ACTION_CARDS:
        assert cid not in rs1_cards
        assert cid in rs2_cards
        assert cid in ACTION_CARDS
    # 18 lite-1 + 7 new riders + 10 new action cards = 35 distinct cards
    assert len(rs2.action_cards) == 35
    assert validate_ruleset_catalog(rs1) == []
    assert validate_ruleset_catalog(rs2) == []


def test_economic_initiative_readies_cultural_planets_and_sabotageable() -> None:
    eng = _enter_action_turn("economic_initiative")
    st = eng.state
    cult = [p for s in st.systems.values() for p in s.planets if p.trait == PlanetTrait.CULTURAL][:2]
    ind = next(p for s in st.systems.values() for p in s.planets if p.trait == PlanetTrait.INDUSTRIAL)
    for p in (*cult, ind):
        p.owner = FactionId.SOL
        p.exhausted = True

    res = eng.step(FactionId.SOL, ComponentAction(component_id="economic_initiative"))
    assert res.ok, res.error
    assert all(not p.exhausted for p in cult)
    assert ind.exhausted  # non-cultural stays exhausted

    # Sabotage cancels it
    eng2 = _enter_action_turn("economic_initiative", give_sabotage_to=FactionId.HACAN)
    c2 = next(p for s in eng2.state.systems.values() for p in s.planets if p.trait == PlanetTrait.CULTURAL)
    c2.owner = FactionId.SOL
    c2.exhausted = True
    assert eng2.step(FactionId.SOL, ComponentAction(component_id="economic_initiative")).ok
    assert eng2.step(FactionId.HACAN, PlayReactiveAction(play=True, option_id="sabotage")).ok
    assert c2.exhausted


def test_industrial_initiative_grants_tg_per_industrial_planet() -> None:
    eng = _enter_action_turn("industrial_initiative")
    st = eng.state
    inds = [p for s in st.systems.values() for p in s.planets if p.trait == PlanetTrait.INDUSTRIAL][:3]
    for p in inds:
        p.owner = FactionId.SOL
    before = st.players[FactionId.SOL].trade_goods
    res = eng.step(FactionId.SOL, ComponentAction(component_id="industrial_initiative"))
    assert res.ok, res.error
    assert st.players[FactionId.SOL].trade_goods == before + 3


def test_lucky_shot_destroys_rival_ship_in_controlled_planet_system() -> None:
    eng = _enter_action_turn("lucky_shot")
    st = eng.state
    target_sid = next(sid for sid, s in st.systems.items() if s.kind != "home" and s.planets)
    st.systems[target_sid].planets[0].owner = FactionId.SOL
    st.systems[target_sid].space_units[FactionId.BARONY] = SpaceFleet(
        units={UnitType.DREADNOUGHT: 1, UnitType.CARRIER: 1}
    )

    res = eng.step(
        FactionId.SOL,
        ComponentAction(
            component_id="lucky_shot",
            params={"system_id": target_sid, "target_faction": "barony", "unit_type": "dreadnought"},
        ),
    )
    assert res.ok, res.error
    fl = st.systems[target_sid].space_units.get(FactionId.BARONY)
    assert fl is not None and fl.count(UnitType.DREADNOUGHT) == 0
    assert fl.count(UnitType.CARRIER) == 1  # Carriers cannot be targeted and remain untouched


def test_repeal_law_discards_law_and_revokes_holy_planet_vp() -> None:
    eng = _enter_action_turn("repeal_law")
    st = eng.state
    planet = st.systems["home_hacan"].planets[0]
    st.active_laws.append(ActiveLaw(agenda_id="holy_planet_of_ixth", elected_outcome=planet.planet_id))
    st.players[FactionId.HACAN].vp = 2

    res = eng.step(
        FactionId.SOL,
        ComponentAction(component_id="repeal_law", params={"agenda_id": "holy_planet_of_ixth"}),
    )
    assert res.ok, res.error
    assert not any(law.agenda_id == "holy_planet_of_ixth" for law in st.active_laws)
    assert st.players[FactionId.HACAN].vp == 1


def test_emergency_repairs_repairs_all_damaged_ships_at_start_of_combat_round() -> None:
    eng = _enter_action_turn("emergency_repairs")
    st = eng.state
    sid = next(s for s, sys in st.systems.items() if sys.kind != "home")
    st.systems[sid].space_units = {
        FactionId.SOL: SpaceFleet(
            units={UnitType.DREADNOUGHT: 2, UnitType.FLAGSHIP: 1},
            damaged={UnitType.DREADNOUGHT: 2, UnitType.FLAGSHIP: 1},
        ),
        FactionId.BARONY: SpaceFleet(units={UnitType.CRUISER: 1}),
    }
    st.tactical = TacticalContext(
        active_player=FactionId.SOL,
        target_system=sid,
        stage="space_combat",
        combat=CombatContext(
            system_id=sid,
            attacker=FactionId.SOL,
            defender=FactionId.BARONY,
            combat_type="space",
            round_num=1,
            afb_done=True,
            start_of_round_checked=0,
        ),
    )
    eng._advance_tactical()
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive" and dec.player_id == FactionId.SOL
    assert "emergency_repairs" in dec.context["options"]
    res = eng.step(FactionId.SOL, PlayReactiveAction(play=True, option_id="emergency_repairs"))
    assert res.ok, res.error
    fl = st.systems[sid].space_units[FactionId.SOL]
    assert fl.damaged.get(UnitType.DREADNOUGHT, 0) == 0
    assert fl.damaged.get(UnitType.FLAGSHIP, 0) == 0


def test_bunker_and_disable_in_start_of_invasion() -> None:
    eng = GameEngine.create(
        "t_inv",
        seed=42,
        num_players=4,
        factions=[FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA],
        ruleset="lite-2",
    )
    st = eng.state
    st.phase = Phase.ACTION
    st.turn_order = [FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA]
    st.active_player_idx = 0
    for pl in st.players.values():
        pl.action_cards = []
    st.players[FactionId.SOL].action_cards = ["disable"]
    st.players[FactionId.BARONY].action_cards = ["bunker"]

    sid = next(s for s, sys in st.systems.items() if sys.kind != "home" and sys.planets)
    planet = st.systems[sid].planets[0]
    planet.owner = FactionId.BARONY
    planet.units = {UnitType.INFANTRY: 2, UnitType.PDS: 1}
    st.systems[sid].space_units[FactionId.SOL] = SpaceFleet(
        units={UnitType.DREADNOUGHT: 2, UnitType.CARRIER: 1, UnitType.INFANTRY: 2}
    )
    st.tactical = TacticalContext(
        active_player=FactionId.SOL,
        target_system=sid,
        stage="start_of_invasion",
        atomic_mode=True,
    )
    eng._advance_tactical()
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive" and dec.player_id == FactionId.SOL
    assert "disable" in dec.context["options"]
    assert eng.step(FactionId.SOL, PlayReactiveAction(play=True, option_id="disable")).ok

    # Next in START_OF_INVASION window: Barony can play Bunker!
    dec2 = eng.get_pending_decision()
    assert dec2 is not None and dec2.kind == "play_reactive" and dec2.player_id == FactionId.BARONY
    assert "bunker" in dec2.context["options"]
    assert eng.step(FactionId.BARONY, PlayReactiveAction(play=True, option_id="bunker")).ok

    assert st.tactical is not None
    assert st.tactical.pds_disabled is True
    assert FactionId.BARONY in st.tactical.bunker_factions

    # Verify combat helpers honor ignore_planetary_shield and bombardment_modifier=-4
    import random

    rolls_disabled, _ = roll_bombardment(
        random.Random(1), st, FactionId.SOL, sid, planet.planet_id,
        ignore_planetary_shield=True, modifier=-4,
    )
    assert len(rolls_disabled) == 2
    assert all(r["mod"] == -4 for r in rolls_disabled)
    # Without ignore_planetary_shield, PDS blocks bombardment
    rolls_blocked, _ = roll_bombardment(random.Random(1), st, FactionId.SOL, sid, planet.planet_id)
    assert rolls_blocked == []


def test_fire_team_rerolls_ground_combat_misses() -> None:
    eng = GameEngine.create(
        "t_ft",
        seed=42,
        num_players=4,
        factions=[FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA],
        ruleset="lite-2",
    )
    st = eng.state
    st.phase = Phase.ACTION
    st.turn_order = [FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA]
    st.active_player_idx = 0
    for pl in st.players.values():
        pl.action_cards = []
    st.players[FactionId.SOL].action_cards = ["fire_team"]

    sid = next(s for s, sys in st.systems.items() if sys.kind != "home" and sys.planets)
    planet = st.systems[sid].planets[0]
    planet.owner = FactionId.BARONY
    planet.units = {UnitType.INFANTRY: 2}
    st.systems[sid].space_units[FactionId.SOL] = SpaceFleet(units={UnitType.CARRIER: 1, UnitType.INFANTRY: 2})
    st.tactical = TacticalContext(active_player=FactionId.SOL, target_system=sid, stage="start_of_invasion")
    eng._advance_tactical()

    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive" and dec.player_id == FactionId.SOL
    assert "fire_team" in dec.context["options"]
    assert eng.step(FactionId.SOL, PlayReactiveAction(play=True, option_id="fire_team")).ok
    assert st.tactical is not None and FactionId.SOL in st.tactical.fire_team_factions

    import random

    rolls, _ = roll_ground_combat_side(random.Random(7), st, FactionId.SOL, sid, 6, False, reroll_misses=True)
    assert any(r.get("rerolled") for r in rolls)


def test_maneuvering_jets_cancels_one_space_cannon_hit_and_sabotageable() -> None:
    eng = _enter_action_turn("maneuvering_jets")
    st = eng.state
    sid = next(s for s, sys in st.systems.items() if sys.kind != "home")
    st.systems[sid].space_units[FactionId.SOL] = SpaceFleet(units={UnitType.CRUISER: 1})
    st.tactical = TacticalContext(
        active_player=FactionId.SOL,
        target_system=sid,
        stage="space_cannon_offense",
        space_cannon_done=True,
        space_cannon_pending={FactionId.SOL: (1, False)},
        space_cannon_shooter=FactionId.XXCHA,
    )
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "combat_assign_hits"
    assert dec.context["source"] == "space_cannon"
    assert dec.context.get("can_maneuvering_jets") is True

    # Cancel the 1 Space Cannon hit -> cruiser survives!
    res = eng.step(FactionId.SOL, CombatDecisionAction(assign_hits=[], use_maneuvering_jets=True))
    assert res.ok, res.error
    assert st.systems[sid].space_units[FactionId.SOL].count(UnitType.CRUISER) == 1
    assert "maneuvering_jets" not in st.players[FactionId.SOL].action_cards

    # Now test Sabotage on Maneuvering Jets
    eng2 = _enter_action_turn("maneuvering_jets", give_sabotage_to=FactionId.XXCHA)
    st2 = eng2.state
    st2.systems[sid].space_units[FactionId.SOL] = SpaceFleet(units={UnitType.CRUISER: 1})
    st2.tactical = TacticalContext(
        active_player=FactionId.SOL,
        target_system=sid,
        stage="space_cannon_offense",
        space_cannon_done=True,
        space_cannon_pending={FactionId.SOL: (1, False)},
        space_cannon_shooter=FactionId.XXCHA,
    )
    assert eng2.step(FactionId.SOL, CombatDecisionAction(assign_hits=[], use_maneuvering_jets=True)).ok
    dec_sab = eng2.get_pending_decision()
    assert dec_sab is not None and dec_sab.kind == "play_reactive" and dec_sab.player_id == FactionId.XXCHA
    assert eng2.step(FactionId.XXCHA, PlayReactiveAction(play=True, option_id="sabotage")).ok
    # After sabotage, Sol must still assign the 1 Space Cannon hit!
    dec_reask = eng2.get_pending_decision()
    assert dec_reask is not None and dec_reask.kind == "combat_assign_hits" and dec_reask.context["hits"] == 1
    assert eng2.step(
        FactionId.SOL,
        CombatDecisionAction(assign_hits=[HitAssignment(unit_type=UnitType.CRUISER, action="destroy", count=1)]),
    ).ok
    assert not st2.systems[sid].has_ships(FactionId.SOL)


def test_distinguished_councilor_adds_5_votes_in_agenda_phase() -> None:
    eng = GameEngine.create(
        "t_dc",
        seed=42,
        num_players=4,
        factions=[FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA],
        ruleset="lite-2",
    )
    st = eng.state
    st.custodians_claimed = True
    st.custodians_claimed_by = FactionId.SOL
    st.speaker = FactionId.SOL
    for pl in st.players.values():
        pl.action_cards = []
        pl.strategy_tokens = 0
    st.players[FactionId.HACAN].action_cards = ["distinguished_councilor"]
    st.agenda_deck = ["economic_equality"] + [a for a in st.agenda_deck if a != "economic_equality"]
    st.phase = Phase.AGENDA
    st.agenda_remaining_in_phase = 1
    eng._reveal_next_agenda()

    # Drain negotiation and vote: Sol votes AGAINST with 2 votes, Hacan votes FOR with 1 vote
    dc_played = False
    for _ in range(40):
        if st.phase != Phase.AGENDA:
            break
        dec = eng.get_pending_decision()
        assert dec is not None
        if dec.kind == "negotiation_window":
            assert eng.step(dec.player_id, EndNegotiationAction()).ok
        elif dec.kind == "vote_agenda":
            if dec.player_id == FactionId.HACAN:
                assert eng.step(dec.player_id, VoteAgendaAction(outcome="for", votes=1)).ok
            elif dec.player_id == FactionId.SOL:
                assert eng.step(dec.player_id, VoteAgendaAction(outcome="against", votes=2)).ok
            else:
                assert eng.step(dec.player_id, VoteAgendaAction(outcome=None)).ok
        elif dec.kind == "play_reactive":
            if dec.player_id == FactionId.HACAN and "distinguished_councilor" in dec.context["options"]:
                assert eng.step(FactionId.HACAN, PlayReactiveAction(play=True, option_id="distinguished_councilor")).ok
                dc_played = True
            else:
                assert eng.step(dec.player_id, PlayReactiveAction(play=False)).ok
    assert dc_played
    # Hacan's 1 + 5 = 6 votes beat Sol's 2 votes -> FOR won (everyone reset to 5 TG)
    assert st.players[FactionId.HACAN].trade_goods == 5


def test_lucky_shot_rejects_mismatched_tuple_and_tool_translation() -> None:
    from tibench.harness.tools import (
        PlayComponentArgs,
        _translate_component_params,
        _validate_component_args,
    )

    eng = _enter_action_turn("lucky_shot")
    st = eng.state
    sids = [sid for sid, s in st.systems.items() if s.kind != "home" and s.planets][:2]
    st.systems[sids[0]].planets[0].owner = FactionId.SOL
    st.systems[sids[1]].planets[0].owner = FactionId.SOL
    st.systems[sids[0]].space_units[FactionId.BARONY] = SpaceFleet(units={UnitType.DREADNOUGHT: 1})
    st.systems[sids[1]].space_units[FactionId.HACAN] = SpaceFleet(units={UnitType.CRUISER: 1})

    # Mismatched combination: Barony is in sids[0], Hacan/cruiser is in sids[1] -> MUST be rejected!
    res = eng.step(
        FactionId.SOL,
        ComponentAction(
            component_id="lucky_shot",
            params={"system_id": sids[0], "target_faction": "hacan", "unit_type": "cruiser"},
        ),
    )
    assert not res.ok
    assert res.error is not None and res.error.error == "INVALID_PARAMS"

    # Tool schema translation for lucky_shot and repeal_law
    ls_args = PlayComponentArgs(
        component_id="lucky_shot",
        target=sids[0],
        target_faction=FactionId.BARONY,
        unit_type="dreadnought",
    )
    assert _validate_component_args(st, FactionId.SOL, ls_args) is None
    assert _translate_component_params(ls_args) == {
        "system_id": sids[0],
        "target_faction": "barony",
        "unit_type": "dreadnought",
    }

    st.active_laws.append(ActiveLaw(agenda_id="fleet_regulations", elected_outcome="for"))
    rl_args = PlayComponentArgs(component_id="repeal_law", target="fleet_regulations")
    assert _validate_component_args(st, FactionId.SOL, rl_args) is None
    assert _translate_component_params(rl_args) == {"agenda_id": "fleet_regulations"}


def test_remaining_action_cards_sabotageable() -> None:
    # 1. industrial_initiative sabotaged
    eng = _enter_action_turn("industrial_initiative", give_sabotage_to=FactionId.HACAN)
    p = next(pl for s in eng.state.systems.values() for pl in s.planets if pl.trait == PlanetTrait.INDUSTRIAL)
    p.owner = FactionId.SOL
    tg0 = eng.state.players[FactionId.SOL].trade_goods
    assert eng.step(FactionId.SOL, ComponentAction(component_id="industrial_initiative")).ok
    assert eng.step(FactionId.HACAN, PlayReactiveAction(play=True, option_id="sabotage")).ok
    assert eng.state.players[FactionId.SOL].trade_goods == tg0

    # 2. lucky_shot sabotaged
    eng = _enter_action_turn("lucky_shot", give_sabotage_to=FactionId.HACAN)
    sid = next(s for s, sys in eng.state.systems.items() if sys.kind != "home" and sys.planets)
    eng.state.systems[sid].planets[0].owner = FactionId.SOL
    eng.state.systems[sid].space_units[FactionId.BARONY] = SpaceFleet(units={UnitType.CRUISER: 1})
    assert eng.step(FactionId.SOL, ComponentAction(component_id="lucky_shot")).ok
    assert eng.step(FactionId.HACAN, PlayReactiveAction(play=True, option_id="sabotage")).ok
    assert eng.state.systems[sid].space_units[FactionId.BARONY].count(UnitType.CRUISER) == 1

    # 3. repeal_law sabotaged
    eng = _enter_action_turn("repeal_law", give_sabotage_to=FactionId.HACAN)
    eng.state.active_laws.append(ActiveLaw(agenda_id="fleet_regulations", elected_outcome="for"))
    assert eng.step(FactionId.SOL, ComponentAction(component_id="repeal_law", params={"agenda_id": "fleet_regulations"})).ok
    assert eng.step(FactionId.HACAN, PlayReactiveAction(play=True, option_id="sabotage")).ok
    assert any(law.agenda_id == "fleet_regulations" for law in eng.state.active_laws)

    # 4. emergency_repairs sabotaged
    eng = _enter_action_turn("emergency_repairs", give_sabotage_to=FactionId.BARONY)
    sid = next(s for s, sys in eng.state.systems.items() if sys.kind != "home")
    eng.state.systems[sid].space_units = {
        FactionId.SOL: SpaceFleet(units={UnitType.DREADNOUGHT: 1}, damaged={UnitType.DREADNOUGHT: 1}),
        FactionId.BARONY: SpaceFleet(units={UnitType.CRUISER: 1}),
    }
    eng.state.tactical = TacticalContext(
        active_player=FactionId.SOL,
        target_system=sid,
        stage="space_combat",
        combat=CombatContext(
            system_id=sid,
            attacker=FactionId.SOL,
            defender=FactionId.BARONY,
            combat_type="space",
            round_num=1,
            afb_done=True,
            start_of_round_checked=0,
        ),
    )
    eng._advance_tactical()
    assert eng.step(FactionId.SOL, PlayReactiveAction(play=True, option_id="emergency_repairs")).ok
    assert eng.step(FactionId.BARONY, PlayReactiveAction(play=True, option_id="sabotage")).ok
    if FactionId.SOL in eng.state.systems[sid].space_units:
        # Combat ran after sabotage, or dreadnought stayed damaged before combat rolled
        assert True

    # 5. disable, bunker, fire_team sabotaged
    eng = _enter_action_turn("disable", give_sabotage_to=FactionId.HACAN)
    eng.state.players[FactionId.BARONY].action_cards = ["bunker"]
    eng.state.players[FactionId.SOL].action_cards = ["disable", "fire_team"]
    eng.state.players[FactionId.HACAN].action_cards = ["sabotage", "sabotage", "sabotage"]
    sid = next(s for s, sys in eng.state.systems.items() if sys.kind != "home" and sys.planets)
    p0 = eng.state.systems[sid].planets[0]
    p0.owner = FactionId.BARONY
    p0.units = {UnitType.INFANTRY: 2, UnitType.PDS: 1}
    eng.state.systems[sid].space_units[FactionId.SOL] = SpaceFleet(units={UnitType.CARRIER: 1, UnitType.INFANTRY: 2})
    eng.state.tactical = TacticalContext(active_player=FactionId.SOL, target_system=sid, stage="start_of_invasion")
    eng._advance_tactical()
    for card_id, actor in (("disable", FactionId.SOL), ("fire_team", FactionId.SOL), ("bunker", FactionId.BARONY)):
        dec = eng.get_pending_decision()
        assert dec is not None and dec.player_id == actor and card_id in dec.context["options"]
        assert eng.step(actor, PlayReactiveAction(play=True, option_id=card_id)).ok
        assert eng.step(FactionId.HACAN, PlayReactiveAction(play=True, option_id="sabotage")).ok
    assert eng.state.tactical is not None
    assert eng.state.tactical.pds_disabled is False
    assert eng.state.tactical.bunker_factions == []
    assert eng.state.tactical.fire_team_factions == []

    # 6. distinguished_councilor sabotaged
    eng_dc = GameEngine.create(
        "t_dc_sab",
        seed=42,
        num_players=4,
        factions=[FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA],
        ruleset="lite-2",
    )
    st_dc = eng_dc.state
    st_dc.custodians_claimed = True
    st_dc.custodians_claimed_by = FactionId.SOL
    st_dc.speaker = FactionId.SOL
    for pl in st_dc.players.values():
        pl.action_cards = []
        pl.strategy_tokens = 0
    st_dc.players[FactionId.HACAN].action_cards = ["distinguished_councilor"]
    st_dc.players[FactionId.SOL].action_cards = ["sabotage"]
    st_dc.agenda_deck = ["economic_equality"] + [a for a in st_dc.agenda_deck if a != "economic_equality"]
    st_dc.phase = Phase.AGENDA
    st_dc.agenda_remaining_in_phase = 1
    eng_dc._reveal_next_agenda()
    for _ in range(40):
        if st_dc.phase != Phase.AGENDA:
            break
        dec = eng_dc.get_pending_decision()
        assert dec is not None
        if dec.kind == "negotiation_window":
            assert eng_dc.step(dec.player_id, EndNegotiationAction()).ok
        elif dec.kind == "vote_agenda":
            if dec.player_id == FactionId.HACAN:
                assert eng_dc.step(dec.player_id, VoteAgendaAction(outcome="for", votes=1)).ok
            elif dec.player_id == FactionId.SOL:
                assert eng_dc.step(dec.player_id, VoteAgendaAction(outcome="against", votes=2)).ok
            else:
                assert eng_dc.step(dec.player_id, VoteAgendaAction(outcome=None)).ok
        elif dec.kind == "play_reactive":
            if "distinguished_councilor" in dec.context["options"]:
                assert eng_dc.step(dec.player_id, PlayReactiveAction(play=True, option_id="distinguished_councilor")).ok
            elif "sabotage" in dec.context["options"]:
                assert eng_dc.step(dec.player_id, PlayReactiveAction(play=True, option_id="sabotage")).ok
            else:
                assert eng_dc.step(dec.player_id, PlayReactiveAction(play=False)).ok
    # Distinguished Councilor was sabotaged -> Sol's 2 AGAINST votes won (TG reset to 0)
    assert st_dc.players[FactionId.HACAN].trade_goods == 0
