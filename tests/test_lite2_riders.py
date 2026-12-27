"""TDD tests for #25: 7 additional TI4 base riders generalized over Imperial Rider."""

from __future__ import annotations

import pytest

from tibench.engine import GameEngine
from tibench.engine.map_gen import count_player_plastic
from tibench.engine.models import (
    EndNegotiationAction,
    PlayReactiveAction,
    VoteAgendaAction,
)
from tibench.harness.options import build_closed_options
from tibench.rules.cards import ACTION_CARDS
from tibench.rules.factions import FACTIONS
from tibench.rules.rulesets import get_ruleset, validate_ruleset_catalog
from tibench.rules.types import FactionId, Phase, TimingWindow, UnitType

ALL_RIDERS = (
    "imperial_rider",
    "leadership_rider",
    "diplomacy_rider",
    "politics_rider",
    "construction_rider",
    "trade_rider",
    "warfare_rider",
    "technology_rider",
)

NEW_RIDERS = tuple(r for r in ALL_RIDERS if r != "imperial_rider")


def _setup_agenda_with_rider(
    rider_card: str,
    *,
    caster: FactionId = FactionId.HACAN,
    give_sabotage_to: FactionId | None = None,
    agenda_id: str = "economic_equality",
) -> GameEngine:
    eng = GameEngine.create(
        "t_rider",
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
    st.players[caster].action_cards = [rider_card]
    if give_sabotage_to is not None:
        st.players[give_sabotage_to].action_cards = ["sabotage"]
    # Put our known agenda on top of the deck and enter Agenda Phase cleanly
    st.agenda_deck = [agenda_id] + [a for a in st.agenda_deck if a != agenda_id]
    st.phase = Phase.AGENDA
    st.agenda_remaining_in_phase = 1
    eng._reveal_next_agenda()
    # Skip any when_agenda_revealed reactive window (e.g. Xxcha Quash) so we land on after_agenda_revealed
    while (dec := eng.get_pending_decision()) is not None and dec.kind == "play_reactive" and dec.context.get("window_type") == "when_agenda_revealed":
        assert eng.step(dec.player_id, PlayReactiveAction(play=False)).ok
    return eng


def _drain_agenda(eng: GameEngine, vote_outcome: str = "for", caster: FactionId = FactionId.HACAN) -> None:
    """Resolve negotiation & votes so `vote_outcome` wins the agenda."""
    guard = 0
    while eng.state.phase == Phase.AGENDA and guard < 60:
        guard += 1
        dec = eng.get_pending_decision()
        assert dec is not None
        if dec.kind == "play_reactive":
            res = eng.step(dec.player_id, PlayReactiveAction(play=False))
        elif dec.kind == "negotiation_window":
            res = eng.step(dec.player_id, EndNegotiationAction())
        elif dec.kind == "vote_agenda":
            # Ensure caster was removed from vote_queue if rider succeeded
            if dec.player_id == FactionId.SOL:
                res = eng.step(dec.player_id, VoteAgendaAction(outcome=vote_outcome, votes=1))
            else:
                res = eng.step(dec.player_id, VoteAgendaAction(outcome=None))
        else:
            break
        assert res.ok, f"Unexpected failure on {dec.kind}: {res.error}"


def test_ruleset_rider_catalog_split() -> None:
    rs1 = get_ruleset("lite-1")
    rs2 = get_ruleset("lite-2")
    rs1_cards = dict(rs1.action_cards)
    rs2_cards = dict(rs2.action_cards)

    assert rs1_cards["imperial_rider"] == 2
    for rid in NEW_RIDERS:
        assert rid not in rs1_cards
        assert rid in rs2_cards
        assert rs2_cards[rid] == 1
        assert rid in ACTION_CARDS
        assert ACTION_CARDS[rid].timing == TimingWindow.AFTER_AGENDA_REVEALED
        assert ACTION_CARDS[rid].rider_reward is not None
    assert rs2_cards["imperial_rider"] == 1
    assert ACTION_CARDS["imperial_rider"].rider_reward == "vp"
    assert validate_ruleset_catalog(rs1) == []
    assert validate_ruleset_catalog(rs2) == []


def test_leadership_rider_reward() -> None:
    eng = _setup_agenda_with_rider("leadership_rider", caster=FactionId.HACAN)
    before_tok = (
        eng.state.players[FactionId.HACAN].tactic_tokens
        + eng.state.players[FactionId.HACAN].fleet_tokens
        + eng.state.players[FactionId.HACAN].strategy_tokens
    )
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive"
    assert "leadership_rider" in dec.context["options"]
    res = eng.step(FactionId.HACAN, PlayReactiveAction(play=True, option_id="leadership_rider", params={"outcome": "for"}))
    assert res.ok, res.error
    assert FactionId.HACAN not in eng.state.agenda_vote_queue

    _drain_agenda(eng, vote_outcome="for")
    after_tok = (
        eng.state.players[FactionId.HACAN].tactic_tokens
        + eng.state.players[FactionId.HACAN].fleet_tokens
        + eng.state.players[FactionId.HACAN].strategy_tokens
    )
    assert after_tok == before_tok + 3


def test_diplomacy_rider_reward() -> None:
    eng = _setup_agenda_with_rider("diplomacy_rider", caster=FactionId.HACAN)
    target_sys = FACTIONS[FactionId.HACAN].home_system_id
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive"
    res = eng.step(
        FactionId.HACAN,
        PlayReactiveAction(play=True, option_id="diplomacy_rider", params={"outcome": "for", "system_id": target_sys}),
    )
    assert res.ok, res.error
    _drain_agenda(eng, vote_outcome="for")
    for other in eng.state.players:
        if other != FactionId.HACAN:
            assert other in eng.state.systems[target_sys].command_tokens


def test_politics_rider_reward() -> None:
    eng = _setup_agenda_with_rider("politics_rider", caster=FactionId.HACAN)
    assert eng.state.speaker == FactionId.SOL
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive"
    res = eng.step(FactionId.HACAN, PlayReactiveAction(play=True, option_id="politics_rider", params={"outcome": "for"}))
    assert res.ok, res.error
    _drain_agenda(eng, vote_outcome="for")
    assert eng.state.speaker == FactionId.HACAN
    assert len(eng.state.players[FactionId.HACAN].action_cards) == 3


def test_construction_rider_reward() -> None:
    eng = _setup_agenda_with_rider("construction_rider", caster=FactionId.HACAN)
    # Hacan controls hercant without a space dock
    assert eng.state.systems["home_hacan"].get_planet("hercant").unit_count(UnitType.SPACE_DOCK) == 0
    before_docks = count_player_plastic(eng.state, FactionId.HACAN, UnitType.SPACE_DOCK)
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive"
    res = eng.step(
        FactionId.HACAN,
        PlayReactiveAction(play=True, option_id="construction_rider", params={"outcome": "for", "planet_id": "hercant"}),
    )
    assert res.ok, res.error
    _drain_agenda(eng, vote_outcome="for")
    assert count_player_plastic(eng.state, FactionId.HACAN, UnitType.SPACE_DOCK) == before_docks + 1
    assert eng.state.systems["home_hacan"].get_planet("hercant").unit_count(UnitType.SPACE_DOCK) == 1


def test_trade_rider_reward() -> None:
    # Use arms_reduction (doesn't overwrite TG like economic_equality)
    eng = _setup_agenda_with_rider("trade_rider", caster=FactionId.HACAN, agenda_id="arms_reduction")
    before_tg = eng.state.players[FactionId.HACAN].trade_goods
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive"
    res = eng.step(FactionId.HACAN, PlayReactiveAction(play=True, option_id="trade_rider", params={"outcome": "for"}))
    assert res.ok, res.error
    _drain_agenda(eng, vote_outcome="for")
    assert eng.state.players[FactionId.HACAN].trade_goods == before_tg + 5


def test_warfare_rider_reward() -> None:
    eng = _setup_agenda_with_rider("warfare_rider", caster=FactionId.HACAN, agenda_id="economic_equality")
    # Ensure fleet pool room in Hacan's home system (starts with 3 non-fighter ships, 3 fleet tokens)
    eng.state.players[FactionId.HACAN].fleet_tokens = 4
    before_dn = count_player_plastic(eng.state, FactionId.HACAN, UnitType.DREADNOUGHT)
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive"
    res = eng.step(
        FactionId.HACAN,
        PlayReactiveAction(play=True, option_id="warfare_rider", params={"outcome": "for", "system_id": "home_hacan"}),
    )
    assert res.ok, res.error
    _drain_agenda(eng, vote_outcome="for")
    assert count_player_plastic(eng.state, FactionId.HACAN, UnitType.DREADNOUGHT) == before_dn + 1


def test_technology_rider_reward() -> None:
    eng = _setup_agenda_with_rider("technology_rider", caster=FactionId.HACAN, agenda_id="economic_equality")
    before_techs = set(eng.state.players[FactionId.HACAN].technologies)
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive"
    res = eng.step(
        FactionId.HACAN,
        PlayReactiveAction(
            play=True,
            option_id="technology_rider",
            params={"outcome": "for", "tech_id": "gravity_drive"},
        ),
    )
    assert res.ok, res.error
    _drain_agenda(eng, vote_outcome="for")
    assert "gravity_drive" in eng.state.players[FactionId.HACAN].technologies
    assert len(eng.state.players[FactionId.HACAN].technologies) == len(before_techs) + 1


def test_rider_wrong_prediction_gives_no_reward() -> None:
    eng = _setup_agenda_with_rider("trade_rider", caster=FactionId.HACAN, agenda_id="arms_reduction")
    before_tg = eng.state.players[FactionId.HACAN].trade_goods
    res = eng.step(FactionId.HACAN, PlayReactiveAction(play=True, option_id="trade_rider", params={"outcome": "against"}))
    assert res.ok, res.error
    _drain_agenda(eng, vote_outcome="for")
    assert eng.state.players[FactionId.HACAN].trade_goods == before_tg


def test_sabotaged_rider_preserves_vote_and_grants_no_reward() -> None:
    eng = _setup_agenda_with_rider(
        "trade_rider",
        caster=FactionId.HACAN,
        give_sabotage_to=FactionId.SOL,
        agenda_id="arms_reduction",
    )
    before_tg = eng.state.players[FactionId.HACAN].trade_goods
    res = eng.step(FactionId.HACAN, PlayReactiveAction(play=True, option_id="trade_rider", params={"outcome": "for"}))
    assert res.ok, res.error

    # Sol sabotages the rider!
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive" and dec.player_id == FactionId.SOL
    assert "sabotage" in dec.context["options"]
    res = eng.step(FactionId.SOL, PlayReactiveAction(play=True, option_id="sabotage"))
    assert res.ok, res.error

    # Hacan MUST still be in the vote queue (Sabotaged rider does not cost their vote)
    assert FactionId.HACAN in eng.state.agenda_vote_queue
    _drain_agenda(eng, vote_outcome="for")
    assert eng.state.players[FactionId.HACAN].trade_goods == before_tg


@pytest.mark.parametrize("rider_id", ALL_RIDERS)
def test_harness_builds_closed_options_for_every_rider(rider_id: str) -> None:
    eng = _setup_agenda_with_rider(rider_id, caster=FactionId.HACAN)
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive"
    opts = build_closed_options(eng.state, dec)
    rider_opts = [o for o in opts if isinstance(o.action, PlayReactiveAction) and o.action.option_id == rider_id]
    assert len(rider_opts) == 2  # "for" and "against"
