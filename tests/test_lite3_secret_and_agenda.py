"""TDD tests for Adapt New Strategies secret objective and Publicize Weapon Schematics agenda in lite-3 (#29)."""

from __future__ import annotations

from tibench.engine.combat import auto_assign_hits, fleet_total_hp
from tibench.engine.models import EndNegotiationAction, SpaceFleet, VoteAgendaAction
from tibench.engine.objectives import can_score_objective, objective_progress_str
from tibench.engine.state_machine import GameEngine
from tibench.rules.cards import AGENDAS, OBJECTIVES
from tibench.rules.rulesets import get_ruleset
from tibench.rules.types import FactionId, Phase, UnitType
from tibench.rules.units import get_unit_spec


def test_adapt_new_strategies_in_lite3_and_scoring_logic() -> None:
    rs2 = get_ruleset("lite-2")
    rs3 = get_ruleset("lite-3")
    assert "adapt_new_strategies" in OBJECTIVES
    assert "adapt_new_strategies" in rs3.secret_objectives
    assert "adapt_new_strategies" not in rs2.secret_objectives
    assert len(rs3.secret_objectives) == 20

    eng = GameEngine.create(
        "test_ans",
        seed=1,
        num_players=4,
        factions=[FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.MUAAT],
        ruleset="lite-3",
    )
    sol = eng.state.players[FactionId.SOL]
    sol.secret_objectives = ["adapt_new_strategies"]
    assert not can_score_objective(eng.state, FactionId.SOL, "adapt_new_strategies")
    assert objective_progress_str(eng.state, FactionId.SOL, "adapt_new_strategies") == "0/2 faction-techs"

    sol.technologies.append("advanced_carrier_ii")
    assert not can_score_objective(eng.state, FactionId.SOL, "adapt_new_strategies")
    assert objective_progress_str(eng.state, FactionId.SOL, "adapt_new_strategies") == "1/2 faction-techs"

    sol.technologies.append("spec_ops_ii")
    assert can_score_objective(eng.state, FactionId.SOL, "adapt_new_strategies")
    assert objective_progress_str(eng.state, FactionId.SOL, "adapt_new_strategies") == "READY"


def test_publicize_weapon_schematics_for_and_against() -> None:
    rs2 = get_ruleset("lite-2")
    rs3 = get_ruleset("lite-3")
    assert "publicize_weapon_schematics" in AGENDAS
    assert "publicize_weapon_schematics" in rs3.agendas
    assert "publicize_weapon_schematics" not in rs2.agendas

    # 1. FOR: Enacts law -> War Suns lose Sustain Damage & if anyone owns a war sun tech, all players ignore war sun prereqs
    eng = GameEngine.create(
        "test_pws_for",
        seed=5,
        num_players=4,
        factions=[FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.MUAAT],
        ruleset="lite-3",
    )
    eng.state.phase = Phase.AGENDA
    eng.state.agenda_remaining_in_phase = 1
    eng.state.agenda_deck = ["publicize_weapon_schematics"]
    eng._reveal_next_agenda()
    while eng.state.negotiation_queue:
        assert eng.step(eng.state.negotiation_queue[0], EndNegotiationAction()).ok
    while eng.state.agenda_vote_queue:
        f = eng.state.agenda_vote_queue[0]
        r = eng.step(f, VoteAgendaAction(outcome="for", votes=1))
        assert r.ok, r.error
    assert any(law.agenda_id == "publicize_weapon_schematics" for law in eng.state.active_laws)

    # All War Suns lose Sustain Damage under Publicize Weapon Schematics
    ws_spec = get_unit_spec(UnitType.WAR_SUN, FactionId.MUAAT, set(), ruleset="lite-3", publicize_weapon_schematics=True)
    assert ws_spec.sustain_damage is False
    fl = SpaceFleet(units={UnitType.WAR_SUN: 1})
    assert fleet_total_hp(fl, FactionId.MUAAT, set(), ruleset="lite-3", publicize_weapon_schematics=True) == 1
    auto = auto_assign_hits(fl, FactionId.MUAAT, set(), hits=1, ruleset="lite-3", publicize_weapon_schematics=True)
    assert auto[0].action == "destroy"

    # Without any war sun tech owned, Sol (no Red/Yellow techs) still cannot research war_sun
    assert "war_sun" not in eng._eligible_techs(FactionId.SOL)
    # Once Muaat owns prototype_war_sun_ii, Sol ignores all prereqs for war_sun!
    eng.state.players[FactionId.MUAAT].technologies.append("prototype_war_sun_ii")
    assert "war_sun" in eng._eligible_techs(FactionId.SOL)

    # 2. AGAINST: Each player who owns a war sun technology discards all of their action cards
    eng2 = GameEngine.create(
        "test_pws_against",
        seed=5,
        num_players=4,
        factions=[FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.MUAAT],
        ruleset="lite-3",
    )
    eng2.state.players[FactionId.MUAAT].technologies.append("prototype_war_sun_ii")
    eng2.state.players[FactionId.MUAAT].action_cards = ["morale_boost", "flank_speed"]
    eng2.state.players[FactionId.SOL].action_cards = ["morale_boost"]
    eng2.state.phase = Phase.AGENDA
    eng2.state.agenda_remaining_in_phase = 1
    eng2.state.agenda_deck = ["publicize_weapon_schematics"]
    eng2._reveal_next_agenda()
    while eng2.state.negotiation_queue:
        assert eng2.step(eng2.state.negotiation_queue[0], EndNegotiationAction()).ok
    while eng2.state.agenda_vote_queue:
        f = eng2.state.agenda_vote_queue[0]
        r = eng2.step(f, VoteAgendaAction(outcome="against", votes=1))
        assert r.ok, r.error
    assert not any(law.agenda_id == "publicize_weapon_schematics" for law in eng2.state.active_laws)
    assert eng2.state.players[FactionId.MUAAT].action_cards == []
    assert eng2.state.players[FactionId.SOL].action_cards == ["morale_boost"]
