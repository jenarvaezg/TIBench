"""TDD tests for all 9 faction promissory notes and face-up play area in lite-3 (#29)."""

from __future__ import annotations

from tibench.engine.models import (
    ActivateSystemAction,
    ComponentAction,
    PassTurnAction,
    PlayReactiveAction,
    ProposeTransactionAction,
    ResolveSecondaryAction,
    StrategicAction,
    TacticalAction,
    TradeBundle,
)
from tibench.engine.state_machine import GameEngine
from tibench.rules.cards import FACTION_PROMISSORY_NOTES, PROMISSORY_NOTES
from tibench.rules.types import FactionId, Phase, PromissoryNoteType, StrategyCardId, UnitType


def _make_action_engine(
    factions: list[FactionId],
    *,
    seed: int = 42,
) -> GameEngine:
    eng = GameEngine.create("test_pns", seed=seed, num_players=len(factions), factions=factions, ruleset="lite-3")
    eng.state.phase = Phase.ACTION
    eng.state.turn_order = list(factions)
    eng.state.active_player_idx = 0
    eng.state.strategy_pick_queue = []
    cards = list(StrategyCardId)
    for i, f in enumerate(factions):
        eng.state.players[f].strategy_cards = [cards[i]]
        eng.state.players[f].exhausted_strategy_cards = []
    return eng


def _give_note(eng: GameEngine, issuer: FactionId, holder: FactionId, note_type: PromissoryNoteType) -> str:
    note = f"{issuer.value}:{note_type.value}"
    pl_i = eng.state.players[issuer]
    pl_h = eng.state.players[holder]
    if note in pl_i.promissory_notes_held:
        pl_i.promissory_notes_held.remove(note)
    if note not in pl_h.promissory_notes_held:
        pl_h.promissory_notes_held.append(note)
    return note


# ---------------------------------------------------------------------------
# Seam 1: Catalog & Initial Deal
# ---------------------------------------------------------------------------


def test_lite3_deals_faction_promissory_note_while_lite2_does_not() -> None:
    assert len(FACTION_PROMISSORY_NOTES) == 9
    for nt in FACTION_PROMISSORY_NOTES.values():
        assert nt in PROMISSORY_NOTES

    eng3 = GameEngine.create(
        "pn_l3",
        seed=1,
        num_players=4,
        factions=[FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.MUAAT],
        ruleset="lite-3",
    )
    assert "sol:military_support" in eng3.state.players[FactionId.SOL].promissory_notes_held
    assert "hacan:trade_convoys" in eng3.state.players[FactionId.HACAN].promissory_notes_held
    assert "barony:war_funding" in eng3.state.players[FactionId.BARONY].promissory_notes_held
    assert "muaat:fires_of_the_gashlai" in eng3.state.players[FactionId.MUAAT].promissory_notes_held

    eng2 = GameEngine.create(
        "pn_l2",
        seed=1,
        num_players=4,
        factions=[FactionId.SOL, FactionId.HACAN, FactionId.BARONY, FactionId.XXCHA],
        ruleset="lite-2",
    )
    assert len(eng2.state.players[FactionId.SOL].promissory_notes_held) == 4


# ---------------------------------------------------------------------------
# Seam 2: Sol — Military Support
# ---------------------------------------------------------------------------


def test_sol_military_support_triggers_at_start_of_sol_turn() -> None:
    eng = _make_action_engine([FactionId.HACAN, FactionId.SOL, FactionId.BARONY, FactionId.XXCHA])
    _give_note(eng, FactionId.SOL, FactionId.HACAN, PromissoryNoteType.MILITARY_SUPPORT)
    sol = eng.state.players[FactionId.SOL]
    sol.strategy_tokens = 2
    hacan_p = eng.state.systems["home_hacan"].planets[0]
    inf_before = hacan_p.unit_count(UnitType.INFANTRY)

    # Hacan passes -> advances to Sol's turn -> Military Support reactive window opens for Hacan!
    eng.state.players[FactionId.HACAN].exhausted_strategy_cards = list(eng.state.players[FactionId.HACAN].strategy_cards)
    r_pass = eng.step(FactionId.HACAN, PassTurnAction())
    assert r_pass.ok, r_pass.error
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive" and dec.player_id == FactionId.HACAN
    assert "military_support" in dec.context.get("options", [])

    r_ms = eng.step(
        FactionId.HACAN,
        PlayReactiveAction(play=True, option_id="military_support", params={"planet_id": hacan_p.planet_id}),
    )
    assert r_ms.ok, r_ms.error
    assert sol.strategy_tokens == 1
    assert hacan_p.unit_count(UnitType.INFANTRY) == inf_before + 2
    assert "sol:military_support" in sol.promissory_notes_held
    assert "sol:military_support" not in eng.state.players[FactionId.HACAN].promissory_notes_held


# ---------------------------------------------------------------------------
# Seam 2: Hacan — Trade Convoys (face-up play area + revocation)
# ---------------------------------------------------------------------------


def test_hacan_trade_convoys_enables_non_neighbor_trade_and_returns_on_activation() -> None:
    eng = _make_action_engine([FactionId.SOL, FactionId.BARONY, FactionId.XXCHA, FactionId.HACAN])
    _give_note(eng, FactionId.HACAN, FactionId.SOL, PromissoryNoteType.TRADE_CONVOYS)
    sol = eng.state.players[FactionId.SOL]
    xxcha = eng.state.players[FactionId.XXCHA]
    sol.trade_goods = 2
    xxcha.trade_goods = 2

    # Play Trade Convoys as a component action -> moves to face-up play area
    r_tc = eng.step(FactionId.SOL, ComponentAction(component_id="trade_convoys"))
    assert r_tc.ok, r_tc.error
    assert "hacan:trade_convoys" in sol.play_area_promissory_notes
    assert "hacan:trade_convoys" not in sol.promissory_notes_held

    # Sol can now propose a transaction with non-neighbor Xxcha!
    eng.state.active_player_idx = 0
    r_tx = eng.step(
        FactionId.SOL,
        ProposeTransactionAction(
            target_player=FactionId.XXCHA,
            offer=TradeBundle(trade_goods=1),
            request=TradeBundle(trade_goods=1),
        ),
    )
    assert r_tx.ok, r_tx.error
    eng.state.pending_transaction = None

    # If Sol activates a system with Hacan's units, Trade Convoys returns to Hacan!
    eng.state.systems["18_mecatol"].get_fleet(FactionId.HACAN).units[UnitType.CRUISER] = 1
    r_act = eng.step(FactionId.SOL, ActivateSystemAction(target_system="18_mecatol"))
    assert r_act.ok, r_act.error
    assert "hacan:trade_convoys" not in sol.play_area_promissory_notes
    assert "hacan:trade_convoys" in eng.state.players[FactionId.HACAN].promissory_notes_held


# ---------------------------------------------------------------------------
# Seam 2: Barony — War Funding
# ---------------------------------------------------------------------------


def test_barony_war_funding_in_space_combat_and_returns() -> None:
    eng = _make_action_engine([FactionId.SOL, FactionId.BARONY, FactionId.HACAN, FactionId.XXCHA], seed=5)
    _give_note(eng, FactionId.BARONY, FactionId.SOL, PromissoryNoteType.WAR_FUNDING)
    mec = eng.state.systems["18_mecatol"]
    mec.get_fleet(FactionId.SOL).units = {UnitType.CRUISER: 2}
    mec.get_fleet(FactionId.HACAN).units = {UnitType.CRUISER: 2}

    r1 = eng.step(FactionId.SOL, TacticalAction(target_system="18_mecatol"))
    assert r1.ok, r1.error
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive" and dec.player_id == FactionId.SOL
    assert "war_funding" in dec.context.get("options", [])

    r_wf = eng.step(FactionId.SOL, PlayReactiveAction(play=True, option_id="war_funding"))
    assert r_wf.ok, r_wf.error
    assert "barony:war_funding" in eng.state.players[FactionId.BARONY].promissory_notes_held
    assert "barony:war_funding" not in eng.state.players[FactionId.SOL].promissory_notes_held


# ---------------------------------------------------------------------------
# Seam 2: Jol-Nar — Research Agreement
# ---------------------------------------------------------------------------


def test_jol_nar_research_agreement_copies_non_faction_tech_and_returns() -> None:
    eng = _make_action_engine([FactionId.JOL_NAR, FactionId.SOL, FactionId.HACAN, FactionId.XXCHA])
    _give_note(eng, FactionId.JOL_NAR, FactionId.HACAN, PromissoryNoteType.RESEARCH_AGREEMENT)
    eng.state.players[FactionId.JOL_NAR].strategy_cards = [StrategyCardId.TECHNOLOGY]
    eng.state.players[FactionId.JOL_NAR].exhausted_strategy_cards = []

    # Jol-Nar researches Gravity Drive (non-faction tech)
    r_tech = eng.step(
        FactionId.JOL_NAR,
        StrategicAction(card_id=StrategyCardId.TECHNOLOGY, params={"tech_id": "gravity_drive"}),
    )
    assert r_tech.ok, r_tech.error
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive" and dec.player_id == FactionId.HACAN
    assert "research_agreement" in dec.context.get("options", [])

    r_ra = eng.step(FactionId.HACAN, PlayReactiveAction(play=True, option_id="research_agreement"))
    assert r_ra.ok, r_ra.error
    assert "gravity_drive" in eng.state.players[FactionId.HACAN].technologies
    assert "jol_nar:research_agreement" in eng.state.players[FactionId.JOL_NAR].promissory_notes_held


# ---------------------------------------------------------------------------
# Seam 2: Sardakk N'orr — Tekklar Legion
# ---------------------------------------------------------------------------


def test_sardakk_tekklar_legion_applies_ground_combat_modifier_and_returns() -> None:
    eng = _make_action_engine([FactionId.SOL, FactionId.SARDAKK, FactionId.HACAN, FactionId.XXCHA], seed=12)
    _give_note(eng, FactionId.SARDAKK, FactionId.SOL, PromissoryNoteType.TEKKLAR_LEGION)
    eng.state.custodians_claimed = True
    mec = eng.state.systems["18_mecatol"]
    mec_p = mec.planets[0]
    mec_p.owner = FactionId.SARDAKK
    mec_p.units = {UnitType.INFANTRY: 3}
    mec.get_fleet(FactionId.SOL).units = {UnitType.CARRIER: 1, UnitType.INFANTRY: 3}

    r1 = eng.step(
        FactionId.SOL,
        TacticalAction(
            target_system="18_mecatol",
            land_ground_forces=[{"planet_id": "mecatol_rex", "infantry": 3}],  # type: ignore[list-item]
        ),
    )
    assert r1.ok, r1.error
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive" and dec.player_id == FactionId.SOL
    assert "tekklar_legion" in dec.context.get("options", [])

    r_tl = eng.step(FactionId.SOL, PlayReactiveAction(play=True, option_id="tekklar_legion"))
    assert r_tl.ok, r_tl.error
    assert "sardakk:tekklar_legion" in eng.state.players[FactionId.SARDAKK].promissory_notes_held
    # Check ground combat round modifier: Sol got +1, Sardakk got -1 (cancelling Sardakk's +1 Unrelenting to 0!)
    g_round = next(
        e for e in r_tl.events if e.event_type == "COMBAT_ROUND_RESOLVED" and e.payload.get("combat_type") == "ground"
    )
    assert g_round.payload["attacker_rolls"][0]["mod"] == 1
    assert g_round.payload["defender_rolls"][0]["mod"] == 0


# ---------------------------------------------------------------------------
# Seam 2: Xxcha — Political Favor
# ---------------------------------------------------------------------------


def test_xxcha_political_favor_replaces_agenda_and_removes_xxcha_token() -> None:
    eng = GameEngine.create(
        "test_pf",
        seed=33,
        num_players=4,
        factions=[FactionId.SOL, FactionId.XXCHA, FactionId.HACAN, FactionId.BARONY],
        ruleset="lite-3",
    )
    _give_note(eng, FactionId.XXCHA, FactionId.SOL, PromissoryNoteType.POLITICAL_FAVOR)
    xxcha = eng.state.players[FactionId.XXCHA]
    xxcha.strategy_tokens = 2
    eng.state.phase = Phase.AGENDA
    eng.state.agenda_remaining_in_phase = 2
    eng._reveal_next_agenda()
    first_agenda = eng.state.current_agenda_id
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "play_reactive"
    # Advance to Sol's turn in WHEN_AGENDA_REVEALED if Xxcha (Quash) is first
    while dec is not None and dec.player_id != FactionId.SOL:
        assert eng.step(dec.player_id, PlayReactiveAction(play=False)).ok
        dec = eng.get_pending_decision()
    assert dec is not None and "political_favor" in dec.context.get("options", [])

    r_pf = eng.step(FactionId.SOL, PlayReactiveAction(play=True, option_id="political_favor"))
    assert r_pf.ok, r_pf.error
    assert xxcha.strategy_tokens == 1
    assert eng.state.current_agenda_id != first_agenda
    assert "xxcha:political_favor" in xxcha.promissory_notes_held


# ---------------------------------------------------------------------------
# Seam 2: Winnu — Acquiescence
# ---------------------------------------------------------------------------


def test_winnu_acquiescence_grants_free_secondary_without_strategy_token() -> None:
    eng = _make_action_engine([FactionId.WINNU, FactionId.SOL, FactionId.HACAN, FactionId.XXCHA])
    _give_note(eng, FactionId.WINNU, FactionId.SOL, PromissoryNoteType.ACQUIESCENCE)
    eng.state.players[FactionId.WINNU].strategy_cards = [StrategyCardId.POLITICS]
    eng.state.players[FactionId.WINNU].exhausted_strategy_cards = []
    sol = eng.state.players[FactionId.SOL]
    sol.strategy_tokens = 0  # Normally cannot resolve Politics secondary!
    ac_before = len(sol.action_cards)

    r_pol = eng.step(
        FactionId.WINNU,
        StrategicAction(card_id=StrategyCardId.POLITICS, params={"new_speaker": FactionId.HACAN.value}),
    )
    assert r_pol.ok, r_pol.error
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "resolve_secondary" and dec.player_id == FactionId.SOL

    r_sec = eng.step(
        FactionId.SOL,
        ResolveSecondaryAction(card_id=StrategyCardId.POLITICS, accept=True),
    )
    assert r_sec.ok, r_sec.error
    assert len(sol.action_cards) == ac_before + 2
    assert sol.strategy_tokens == 0
    assert "winnu:acquiescence" in eng.state.players[FactionId.WINNU].promissory_notes_held


# ---------------------------------------------------------------------------
# Seam 2: Mentak — Promise of Protection
# ---------------------------------------------------------------------------


def test_mentak_promise_of_protection_blocks_pillage_and_returns_on_activation() -> None:
    eng = _make_action_engine([FactionId.SOL, FactionId.MENTAK, FactionId.HACAN, FactionId.XXCHA])
    _give_note(eng, FactionId.MENTAK, FactionId.SOL, PromissoryNoteType.PROMISE_OF_PROTECTION)
    sol = eng.state.players[FactionId.SOL]
    mentak = eng.state.players[FactionId.MENTAK]

    # Play Promise of Protection face-up
    r_pop = eng.step(FactionId.SOL, ComponentAction(component_id="promise_of_protection"))
    assert r_pop.ok, r_pop.error
    assert "mentak:promise_of_protection" in sol.play_area_promissory_notes

    # Make Sol and Mentak neighbors (Mentak on Mecatol, Sol in an adjacent system); trigger Pillage while Sol has 4 TG -> blocked!
    from tibench.engine.map_gen import get_adjacent_systems
    adj_mec = get_adjacent_systems(eng.state, "18_mecatol", include_wormholes=False)[0]
    eng.state.systems[adj_mec].get_fleet(FactionId.SOL).units[UnitType.CRUISER] = 1
    eng.state.systems["18_mecatol"].get_fleet(FactionId.MENTAK).units[UnitType.CRUISER] = 1
    sol.trade_goods = 4
    mentak.trade_goods = 0
    eng._maybe_trigger_mentak_pillage(FactionId.SOL)
    assert sol.trade_goods == 4 and mentak.trade_goods == 0

    # Activating system with Mentak units returns Promise of Protection -> Pillage works again!
    eng.state.active_player_idx = 0
    r_act = eng.step(FactionId.SOL, ActivateSystemAction(target_system="18_mecatol"))
    assert r_act.ok, r_act.error
    assert "mentak:promise_of_protection" not in sol.play_area_promissory_notes
    assert "mentak:promise_of_protection" in mentak.promissory_notes_held
    eng._maybe_trigger_mentak_pillage(FactionId.SOL)
    assert sol.trade_goods == 3 and mentak.trade_goods == 1


# ---------------------------------------------------------------------------
# Seam 2: Muaat — Fires of the Gashlai
# ---------------------------------------------------------------------------


def test_muaat_fires_of_the_gashlai_grants_war_sun_tech_and_removes_muaat_fleet_token() -> None:
    eng = _make_action_engine([FactionId.SOL, FactionId.MUAAT, FactionId.HACAN, FactionId.XXCHA])
    _give_note(eng, FactionId.MUAAT, FactionId.SOL, PromissoryNoteType.FIRES_OF_THE_GASHLAI)
    muaat = eng.state.players[FactionId.MUAAT]
    sol = eng.state.players[FactionId.SOL]
    fleet_before = muaat.fleet_tokens

    r_fg = eng.step(FactionId.SOL, ComponentAction(component_id="fires_of_the_gashlai"))
    assert r_fg.ok, r_fg.error
    assert muaat.fleet_tokens == fleet_before - 1
    assert "war_sun" in sol.technologies
    assert "muaat:fires_of_the_gashlai" in muaat.promissory_notes_held
    assert "muaat:fires_of_the_gashlai" not in sol.promissory_notes_held
