"""TDD tests for #27: 10 additional TI4 base agendas (5 directives + 5 laws) in lite-2."""

from __future__ import annotations

import random

from tibench.engine import GameEngine
from tibench.engine.combat import roll_bombardment
from tibench.engine.models import (
    ActiveLaw,
    EndNegotiationAction,
    PlayReactiveAction,
    SpaceFleet,
    VoteAgendaAction,
)
from tibench.rules.cards import AGENDAS
from tibench.rules.rulesets import get_ruleset, validate_ruleset_catalog
from tibench.rules.types import FactionId, Phase, PlanetTrait, UnitType
from tibench.rules.units import production_cost

NEW_AGENDAS = (
    "archived_secret",
    "compensated_disarmament",
    "public_execution",
    "swords_to_plowshares",
    "unconventional_measures",
    "conventions_of_war",
    "executive_sanctions",
    "minister_of_exploration",
    "minister_of_policy",
    "regulated_conscription",
)


def _setup_agenda(
    agenda_id: str,
    *,
    second_agenda_id: str | None = None,
    ruleset: str = "lite-2",
) -> GameEngine:
    eng = GameEngine.create(
        "t_ag",
        seed=42,
        num_players=4,
        factions=[FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA],
        ruleset=ruleset,
    )
    st = eng.state
    st.custodians_claimed = True
    st.custodians_claimed_by = FactionId.SOL
    st.speaker = FactionId.SOL
    for pl in st.players.values():
        pl.action_cards = []
        pl.strategy_tokens = 0
    front = [agenda_id] + ([second_agenda_id] if second_agenda_id else [])
    st.agenda_deck = front + [a for a in st.agenda_deck if a not in front]
    st.phase = Phase.AGENDA
    st.agenda_remaining_in_phase = 2 if second_agenda_id else 1
    eng._reveal_next_agenda()
    return eng


def _vote_through_agenda(
    eng: GameEngine,
    votes_by_faction: dict[FactionId, tuple[str | None, int]],
    *,
    stop_after_one: bool = False,
) -> None:
    resolved_count = 0
    start_rem = eng.state.agenda_remaining_in_phase
    for _ in range(80):
        if eng.state.phase != Phase.AGENDA:
            break
        if stop_after_one and eng.state.agenda_remaining_in_phase < start_rem:
            break
        dec = eng.get_pending_decision()
        assert dec is not None
        if dec.kind == "play_reactive":
            assert eng.step(dec.player_id, PlayReactiveAction(play=False)).ok
        elif dec.kind == "negotiation_window":
            assert eng.step(dec.player_id, EndNegotiationAction()).ok
        elif dec.kind == "vote_agenda":
            out, cnt = votes_by_faction.get(dec.player_id, (None, 0))
            res = eng.step(dec.player_id, VoteAgendaAction(outcome=out, votes=cnt if out else None))
            assert res.ok, res.error
            resolved_count += 1
        else:
            break


def test_ruleset_agenda_catalog_split_and_reshuffle_isolation() -> None:
    rs1 = get_ruleset("lite-1")
    rs2 = get_ruleset("lite-2")
    assert len(rs1.agendas) == 15
    assert len(rs2.agendas) == 25
    for aid in NEW_AGENDAS:
        assert aid not in rs1.agendas
        assert aid in rs2.agendas
        assert aid in AGENDAS
    assert validate_ruleset_catalog(rs1) == []
    assert validate_ruleset_catalog(rs2) == []

    # Reshuffling an empty lite-1 agenda deck must ONLY reshuffle lite-1 agendas
    eng1 = GameEngine.create("t_reshuf1", seed=42, num_players=4, ruleset="lite-1")
    eng1.state.agenda_deck = []
    eng1._reshuffle_agenda_discard()
    assert set(eng1.state.agenda_deck) == set(rs1.agendas)

    # Reshuffling lite-2 reshuffles all 25 minus active laws
    eng2 = GameEngine.create("t_reshuf2", seed=42, num_players=4, ruleset="lite-2")
    eng2.state.agenda_deck = []
    eng2.state.active_laws.append(ActiveLaw(agenda_id="fleet_regulations", elected_outcome="for"))
    eng2._reshuffle_agenda_discard()
    assert len(eng2.state.agenda_deck) == 24
    assert "fleet_regulations" not in eng2.state.agenda_deck


def test_archived_secret_draws_secret_for_elected_player() -> None:
    eng = _setup_agenda("archived_secret")
    before = len(eng.state.players[FactionId.HACAN].secret_objectives)
    _vote_through_agenda(eng, {FactionId.SOL: ("hacan", 1)})
    assert len(eng.state.players[FactionId.HACAN].secret_objectives) == before + 1


def test_compensated_disarmament_destroys_infantry_and_pays_tg() -> None:
    eng = _setup_agenda("compensated_disarmament")
    target_p = next(p for s in eng.state.systems.values() if s.kind != "home" for p in s.planets if p.planet_id != "mecatol_rex")
    target_p.owner = FactionId.BARONY
    target_p.units = {UnitType.INFANTRY: 4}
    before_tg = eng.state.players[FactionId.BARONY].trade_goods
    _vote_through_agenda(eng, {FactionId.SOL: (target_p.planet_id, 1)})
    assert target_p.unit_count(UnitType.INFANTRY) == 0
    assert eng.state.players[FactionId.BARONY].trade_goods == before_tg + 4


def test_public_execution_discards_cards_passes_speaker_and_blocks_next_agenda() -> None:
    eng = _setup_agenda("public_execution", second_agenda_id="economic_equality")
    eng.state.players[FactionId.SOL].action_cards = ["sabotage", "flank_speed"]
    assert eng.state.speaker == FactionId.SOL
    _vote_through_agenda(eng, {FactionId.HACAN: ("sol", 1)}, stop_after_one=True)
    # Sol lost all action cards, passed speaker to the next seat (Hacan), and cannot vote on agenda #2
    assert eng.state.players[FactionId.SOL].action_cards == []
    assert eng.state.speaker == FactionId.HACAN
    assert FactionId.SOL not in eng.state.agenda_vote_queue

    # HeuristicBot must NOT vote to publicly execute itself!
    from tibench.bots import HeuristicBot

    eng_bot = _setup_agenda("public_execution")
    bot = HeuristicBot(seed=1)
    vote_act = bot._choose_agenda_vote(
        eng_bot.state,
        FactionId.SOL,
        {"agenda_id": "public_execution", "valid_outcomes": ["sol", "hacan", "barony", "xxcha"]},
    )
    assert vote_act.outcome != "sol"


def test_swords_to_plowshares_for_and_against() -> None:
    # FOR: destroy ceil(inf/2) on each controlled planet and gain TG equal to destroyed
    eng_for = _setup_agenda("swords_to_plowshares")
    sol_jord = eng_for.state.systems["home_sol"].planets[0]
    sol_jord.units[UnitType.INFANTRY] = 5
    before_tg = eng_for.state.players[FactionId.SOL].trade_goods
    _vote_through_agenda(eng_for, {FactionId.SOL: ("for", 1)})
    assert sol_jord.unit_count(UnitType.INFANTRY) == 2  # ceil(5/2) = 3 destroyed
    assert eng_for.state.players[FactionId.SOL].trade_goods == before_tg + 3

    # AGAINST: +1 infantry on every controlled planet
    eng_ag = _setup_agenda("swords_to_plowshares")
    sol_jord2 = eng_ag.state.systems["home_sol"].planets[0]
    before_inf = sol_jord2.unit_count(UnitType.INFANTRY)
    _vote_through_agenda(eng_ag, {FactionId.SOL: ("against", 1)})
    assert sol_jord2.unit_count(UnitType.INFANTRY) == before_inf + 1


def test_unconventional_measures_for_and_against() -> None:
    # FOR: FOR voters draw 2 action cards
    eng_for = _setup_agenda("unconventional_measures")
    _vote_through_agenda(eng_for, {FactionId.SOL: ("for", 1), FactionId.HACAN: ("against", 0)})
    assert len(eng_for.state.players[FactionId.SOL].action_cards) == 2
    assert len(eng_for.state.players[FactionId.HACAN].action_cards) == 0

    # AGAINST: FOR voters discard all action cards
    eng_ag = _setup_agenda("unconventional_measures")
    eng_ag.state.players[FactionId.HACAN].action_cards = ["sabotage", "direct_hit"]
    eng_ag.state.players[FactionId.SOL].action_cards = ["flank_speed"]
    _vote_through_agenda(eng_ag, {FactionId.HACAN: ("for", 1), FactionId.SOL: ("against", 2)})
    assert eng_ag.state.players[FactionId.HACAN].action_cards == []
    assert eng_ag.state.players[FactionId.SOL].action_cards == ["flank_speed"]


def test_conventions_of_war_blocks_cultural_bombardment_and_against_discards() -> None:
    # FOR: law blocks bombardment on cultural planets
    eng = _setup_agenda("conventions_of_war")
    _vote_through_agenda(eng, {FactionId.SOL: ("for", 1)})
    assert any(law.agenda_id == "conventions_of_war" for law in eng.state.active_laws)

    cult_sys, cult_p = next(
        (s, p) for s in eng.state.systems.values() for p in s.planets if p.trait == PlanetTrait.CULTURAL
    )
    haz_sys, haz_p = next(
        (s, p) for s in eng.state.systems.values() for p in s.planets if p.trait == PlanetTrait.HAZARDOUS
    )
    cult_p.owner = FactionId.BARONY
    cult_p.units = {UnitType.INFANTRY: 2}
    cult_sys.space_units[FactionId.SOL] = SpaceFleet(units={UnitType.DREADNOUGHT: 2})
    haz_p.owner = FactionId.BARONY
    haz_p.units = {UnitType.INFANTRY: 2}
    haz_sys.space_units[FactionId.SOL] = SpaceFleet(units={UnitType.DREADNOUGHT: 2})

    assert roll_bombardment(random.Random(1), eng.state, FactionId.SOL, cult_sys.system_id, cult_p.planet_id) == ([], 0)
    rolls_h, _ = roll_bombardment(random.Random(1), eng.state, FactionId.SOL, haz_sys.system_id, haz_p.planet_id)
    assert len(rolls_h) == 2

    # AGAINST: AGAINST voters discard all action cards
    eng2 = _setup_agenda("conventions_of_war")
    eng2.state.players[FactionId.SOL].action_cards = ["sabotage", "direct_hit"]
    _vote_through_agenda(eng2, {FactionId.SOL: ("against", 1)})
    assert eng2.state.players[FactionId.SOL].action_cards == []


def test_executive_sanctions_lowers_hand_limit_to_3_and_against_discards_1() -> None:
    eng = _setup_agenda("executive_sanctions")
    eng.state.players[FactionId.SOL].action_cards = ["sabotage", "direct_hit", "flank_speed", "morale_boost", "parley"]
    _vote_through_agenda(eng, {FactionId.SOL: ("for", 1)})
    assert any(law.agenda_id == "executive_sanctions" for law in eng.state.active_laws)
    # Top-priority discard_action_cards triggers with excess = 5 - 3 = 2!
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "discard_action_cards" and dec.player_id == FactionId.SOL
    assert dec.context["excess"] == 2

    # AGAINST: each player with cards discards 1 random action card
    eng2 = _setup_agenda("executive_sanctions")
    eng2.state.players[FactionId.SOL].action_cards = ["sabotage", "direct_hit"]
    _vote_through_agenda(eng2, {FactionId.SOL: ("against", 1)})
    assert len(eng2.state.players[FactionId.SOL].action_cards) == 1


def test_minister_of_exploration_grants_tg_on_planet_claim() -> None:
    eng = _setup_agenda("minister_of_exploration")
    _vote_through_agenda(eng, {FactionId.SOL: ("hacan", 1)})
    assert any(law.agenda_id == "minister_of_exploration" and law.elected_outcome == "hacan" for law in eng.state.active_laws)

    target_p = next(p for s in eng.state.systems.values() if s.kind != "home" for p in s.planets if p.planet_id != "mecatol_rex")
    before_tg = eng.state.players[FactionId.HACAN].trade_goods
    eng._claim_planet(FactionId.HACAN, target_p.planet_id, previous_owner=None, set_infantry=1)
    assert eng.state.players[FactionId.HACAN].trade_goods == before_tg + 1


def test_minister_of_policy_draws_extra_action_card_in_status_phase() -> None:
    eng = _setup_agenda("minister_of_policy")
    _vote_through_agenda(eng, {FactionId.SOL: ("hacan", 1)})
    assert any(law.agenda_id == "minister_of_policy" and law.elected_outcome == "hacan" for law in eng.state.active_laws)

    eng.state.players[FactionId.HACAN].action_cards = []
    eng.state.players[FactionId.BARONY].action_cards = []
    # Trigger status phase card draw via _after_status_scoring
    eng._after_status_scoring()
    # Hacan has no Neural Motivator (1 base) + 1 from Minister of Policy = 2; Barony has 1
    assert len(eng.state.players[FactionId.HACAN].action_cards) == 2
    assert len(eng.state.players[FactionId.BARONY].action_cards) == 1


def test_regulated_conscription_makes_fighters_and_infantry_cost_1_each() -> None:
    eng = _setup_agenda("regulated_conscription")
    _vote_through_agenda(eng, {FactionId.SOL: ("for", 1)})
    assert any(law.agenda_id == "regulated_conscription" for law in eng.state.active_laws)

    # Normal cost: 2 infantry = 1 resource; under Regulated Conscription: 2 infantry = 2 resources!
    assert production_cost({UnitType.INFANTRY: 2}, FactionId.SOL, set()) == 1
    assert production_cost({UnitType.INFANTRY: 2}, FactionId.SOL, set(), regulated_conscription=True) == 2
    assert production_cost({UnitType.FIGHTER: 3}, FactionId.SOL, set(), regulated_conscription=True) == 3
