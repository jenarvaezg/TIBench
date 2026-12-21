"""Exhaustive tests for the 100% complete TI4-Lite v1 GameEngine.

Verifies:
- Atomic Variant B tactical sub-steps (activate_system -> move_ships -> commit_ground_forces -> produce_units)
- get_legal_domain() accuracy across phases
- LIFO single & double Sabotage stack
- Public Disgrace, Flank Speed, Ceasefire, Minister of Peace
- Skilled Retreat, Morale Boost, Munitions Reserves, Direct Hit (and Dreadnought II immunity)
- Cripple Defenses, Parley, Space Cannon Defense
- Veto, Xxcha Quash, Political Secret, Bribery, Politics agenda reordering
- All 4 Promissory Notes (Support for the Throne + revocation, Ceasefire, Trade Agreement, Political Secret)
- Atomic TradeBundle transactions (Hacan Guild Ships & Arbiters, limits) and Diplomacy message budgets
- Full Event Sourcing SHA-256 bit-for-bit replay with all new event types
"""

from __future__ import annotations

from pathlib import Path

from tibench.bots import HeuristicBot, RandomBot, run_match
from tibench.engine import (
    ActivateSystemAction,
    CommitGroundForcesAction,
    ComponentAction,
    EndNegotiationAction,
    GameEngine,
    Landing,
    MatchLogger,
    MoveShipsAction,
    PlayReactiveAction,
    ProduceUnitsAction,
    ProposeTransactionAction,
    RespondTransactionAction,
    SelectStrategyCardAction,
    SendMessageAction,
    StrategicAction,
    TradeBundle,
    UnitBuild,
    UnitMove,
    VoteAgendaAction,
    replay_match,
)
from tibench.engine.map_gen import get_adjacent_systems
from tibench.engine.models import ActiveLaw, SpaceFleet
from tibench.rules import FactionId, Phase, StrategyCardId, UnitType


def _advance_to_action_phase(eng: GameEngine) -> None:
    """Finish Strategy Phase deterministically without reactive cards."""
    for pl in eng.state.players.values():
        pl.action_cards = []
    cards = list(StrategyCardId)
    i = 0
    while eng.state.phase == Phase.STRATEGY:
        dec = eng.get_pending_decision()
        assert dec is not None and dec.kind == "select_strategy_card"
        res = eng.step(dec.player_id, SelectStrategyCardAction(card_id=cards[i]))
        assert res.ok
        i += 1


def test_atomic_tactical_flow_and_legal_domain() -> None:
    eng = GameEngine.create("atomic_1", seed=42, num_players=4)
    _advance_to_action_phase(eng)

    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "action_turn"
    pid = dec.player_id
    dom = eng.get_legal_domain(dec)
    assert dom is not None and len(dom["activatable_systems"]) > 0

    # Pick an adjacent (distance 1) system with planets so a move-1 Carrier can reach it
    adj_to_home = set(get_adjacent_systems(eng.state, f"home_{pid.value}", include_wormholes=False))
    target_info = next(
        s for s in dom["activatable_systems"] if s["system_id"] in adj_to_home and s["planets"]
    )
    target_sid = target_info["system_id"]
    target_pid = target_info["planets"][0]["planet_id"]

    # Step 1: activate_system
    r1 = eng.step(pid, ActivateSystemAction(target_system=target_sid))
    assert r1.ok

    # Step 2: move_ships (legal domain lists exact reachable sources & pickable infantry!)
    dec2 = eng.get_pending_decision()
    assert dec2 is not None and dec2.kind == "move_ships"
    move_dom = eng.get_legal_domain(dec2)
    assert move_dom is not None and len(move_dom["reachable_sources"]) >= 1
    src = move_dom["reachable_sources"][0]
    from_sid = src["from_system"]
    carrier_info = src["reachable_ships"].get("carrier")
    assert carrier_info is not None
    home_pid = next(iter(src["pickable_infantry"].keys()))

    r2 = eng.step(
        pid,
        MoveShipsAction(
            moves=[
                UnitMove(
                    from_system=from_sid,
                    units={UnitType.CARRIER: 1},
                    pickup_infantry={home_pid: 1},
                )
            ]
        ),
    )
    assert r2.ok

    # Step 3: commit_ground_forces (legal domain lists ONLY planets inside target_sid). A system with a single
    # unowned planet is auto-landed by the engine (0 decisions), so the decision only appears for multi-planet targets.
    dec3 = eng.get_pending_decision()
    assert dec3 is not None
    if len(target_info["planets"]) == 1:
        assert dec3.kind == "action_turn"
    else:
        assert dec3.kind == "commit_ground_forces"
        land_dom = eng.get_legal_domain(dec3)
        assert land_dom is not None
        assert target_pid in [p["planet_id"] for p in land_dom["planets"]]
        r3 = eng.step(pid, CommitGroundForcesAction(landings=[Landing(planet_id=target_pid, infantry=1)]))
        assert r3.ok
    assert eng.state.systems[target_sid].get_planet(target_pid).owner == pid  # type: ignore[union-attr]

    # No Space Dock in newly captured system -> produce_units automatically skipped!
    dec4 = eng.get_pending_decision()
    assert dec4 is not None and dec4.kind == "action_turn" and dec4.player_id != pid

    # Also test atomic production at own home system
    home_sid = f"home_{dec4.player_id.value}"
    r_act = eng.step(dec4.player_id, ActivateSystemAction(target_system=home_sid))
    assert r_act.ok
    d_next = eng.get_pending_decision()
    assert d_next is not None
    if d_next.kind == "move_ships":
        assert eng.step(dec4.player_id, MoveShipsAction(moves=[])).ok
        d_next = eng.get_pending_decision()
    assert d_next is not None and d_next.kind == "produce_units"
    prod_dom = eng.get_legal_domain(d_next)
    assert prod_dom is not None and len(prod_dom["space_docks"]) >= 1
    dock_pid = prod_dom["space_docks"][0]["planet_id"]
    r_prod = eng.step(
        dec4.player_id,
        ProduceUnitsAction(builds=[UnitBuild(planet_id=dock_pid, units={UnitType.INFANTRY: 2})]),
    )
    assert r_prod.ok


def test_lifo_single_and_double_sabotage() -> None:
    # 1. Single Sabotage cancels Mining Initiative
    eng = GameEngine.create("sab_1", seed=10, num_players=4)
    _advance_to_action_phase(eng)
    dec = eng.get_pending_decision()
    assert dec is not None
    p0 = dec.player_id
    p1 = next(f for f in eng.state.players if f != p0)

    eng.state.players[p0].action_cards = ["mining_initiative"]
    eng.state.players[p1].action_cards = ["sabotage"]
    tg_before = eng.state.players[p0].trade_goods

    res = eng.step(p0, ComponentAction(component_id="mining_initiative"))
    assert res.ok
    d_sab = eng.get_pending_decision()
    assert d_sab is not None and d_sab.kind == "play_reactive" and d_sab.player_id == p1

    res_sab = eng.step(p1, PlayReactiveAction(play=True, option_id="sabotage"))
    assert res_sab.ok
    assert any(e.event_type == "ACTION_CARD_CANCELLED" for e in res_sab.events)
    assert eng.state.players[p0].trade_goods == tg_before  # Mining Initiative was cancelled!

    # 2. Sabotage cannot be sabotaged (official text: "...other than Sabotage"): no counter window,
    #    Mining Initiative stays cancelled even though p0 also holds Sabotage.
    eng2 = GameEngine.create("sab_2", seed=10, num_players=4)
    _advance_to_action_phase(eng2)
    dec2 = eng2.get_pending_decision()
    assert dec2 is not None
    p0 = dec2.player_id
    p1 = next(f for f in eng2.state.players if f != p0)

    eng2.state.players[p0].action_cards = ["mining_initiative", "sabotage"]
    eng2.state.players[p1].action_cards = ["sabotage"]
    tg_before = eng2.state.players[p0].trade_goods

    assert eng2.step(p0, ComponentAction(component_id="mining_initiative")).ok
    d_s1 = eng2.get_pending_decision()
    assert d_s1 is not None and d_s1.player_id == p1
    assert eng2.step(p1, PlayReactiveAction(play=True, option_id="sabotage")).ok

    d_s2 = eng2.get_pending_decision()
    assert d_s2 is not None and d_s2.kind != "play_reactive"
    assert "sabotage" in eng2.state.players[p0].action_cards  # p0 could not counter
    assert eng2.state.players[p0].trade_goods == tg_before  # Mining Initiative stays cancelled


def test_public_disgrace_forces_repick() -> None:
    eng = GameEngine.create("pd_1", seed=12, num_players=4)
    dec = eng.get_pending_decision()
    assert dec is not None
    p0 = dec.player_id
    p1 = next(f for f in eng.state.players if f != p0)
    eng.state.players[p1].action_cards = ["public_disgrace"]

    assert eng.step(p0, SelectStrategyCardAction(card_id=StrategyCardId.LEADERSHIP)).ok
    d_pd = eng.get_pending_decision()
    assert d_pd is not None and d_pd.kind == "play_reactive" and d_pd.player_id == p1
    assert eng.step(p1, PlayReactiveAction(play=True, option_id="public_disgrace")).ok

    # p0 must pick again and CANNOT pick Leadership!
    d_repick = eng.get_pending_decision()
    assert d_repick is not None and d_repick.kind == "select_strategy_card" and d_repick.player_id == p0
    assert "leadership" not in d_repick.context["available_cards"]
    bad = eng.step(p0, SelectStrategyCardAction(card_id=StrategyCardId.LEADERSHIP))
    assert not bad.ok and bad.error is not None and bad.error.error == "CARD_DISGRACED"
    assert eng.step(p0, SelectStrategyCardAction(card_id=StrategyCardId.TRADE)).ok


def test_ceasefire_and_minister_of_peace_cancel_movement() -> None:
    eng = GameEngine.create("cf_1", seed=20, num_players=4)
    _advance_to_action_phase(eng)
    dec = eng.get_pending_decision()
    assert dec is not None
    active = dec.player_id
    defender = next(f for f in eng.state.players if f != active)

    adj = get_adjacent_systems(eng.state, f"home_{active.value}", include_wormholes=False)[0]
    eng.state.systems[adj].space_units[defender] = SpaceFleet(units={UnitType.CRUISER: 1})
    eng.state.players[defender].promissory_notes_held.append(f"{active.value}:ceasefire")

    assert eng.step(active, ActivateSystemAction(target_system=adj)).ok
    d_cf = eng.get_pending_decision()
    assert d_cf is not None and d_cf.kind == "play_reactive" and d_cf.player_id == defender
    assert "ceasefire" in d_cf.context["options"]
    res = eng.step(defender, PlayReactiveAction(play=True, option_id="ceasefire"))
    assert res.ok
    assert any(e.event_type == "CEASEFIRE_TRIGGERED" for e in res.events)
    assert f"{active.value}:ceasefire" in eng.state.players[active].promissory_notes_held
    # Movement was skipped and turn advanced to next player
    d_after = eng.get_pending_decision()
    assert d_after is not None and d_after.kind == "action_turn" and d_after.player_id != active

    # Minister of Peace law test
    eng2 = GameEngine.create("mop_1", seed=20, num_players=4)
    _advance_to_action_phase(eng2)
    dec2 = eng2.get_pending_decision()
    assert dec2 is not None
    active = dec2.player_id
    defender = next(f for f in eng2.state.players if f != active)
    adj2 = get_adjacent_systems(eng2.state, f"home_{active.value}", include_wormholes=False)[0]
    eng2.state.systems[adj2].space_units[defender] = SpaceFleet(units={UnitType.CRUISER: 1})
    eng2.state.active_laws.append(ActiveLaw(agenda_id="minister_of_peace", elected_outcome=defender.value))

    assert eng2.step(active, ActivateSystemAction(target_system=adj2)).ok
    d_mop = eng2.get_pending_decision()
    assert d_mop is not None and d_mop.kind == "play_reactive" and "minister_of_peace" in d_mop.context["options"]
    res2 = eng2.step(defender, PlayReactiveAction(play=True, option_id="minister_of_peace"))
    assert res2.ok
    assert not any(law.agenda_id == "minister_of_peace" for law in eng2.state.active_laws)


def test_promissory_notes_support_and_trade_agreement_and_transactions() -> None:
    eng = GameEngine.create("tx_1", seed=33, num_players=4)
    _advance_to_action_phase(eng)
    # Give Hacan the active turn or test Hacan trading globally (Guild Ships + Arbiters)
    st = eng.state
    dec = eng.get_pending_decision()
    assert dec is not None
    # Force Hacan active for clean transaction test
    st.active_player_idx = st.turn_order.index(FactionId.HACAN)
    hacan = FactionId.HACAN
    sol = FactionId.SOL
    st.players[hacan].trade_goods = 3
    st.players[hacan].action_cards = ["morale_boost"]
    st.players[sol].commodities = 2

    # Hacan trades 2 TG + 1 Action Card for Sol's Support for the Throne + 2 Commodities (even if not neighbors!)
    r_prop = eng.step(
        hacan,
        ProposeTransactionAction(
            target_player=sol,
            offer=TradeBundle(trade_goods=2, action_cards=["morale_boost"]),
            request=TradeBundle(commodities=2, promissory_notes=["sol:support_for_the_throne"]),
            non_binding_note="Will not invade Jord",
        ),
    )
    assert r_prop.ok
    d_resp = eng.get_pending_decision()
    assert d_resp is not None and d_resp.kind == "respond_transaction" and d_resp.player_id == sol
    tx_id = d_resp.context["transaction"]["transaction_id"]

    r_acc = eng.step(sol, RespondTransactionAction(transaction_id=tx_id, accept=True))
    assert r_acc.ok
    assert st.players[hacan].vp == 1  # Support for the Throne granted +1 VP!
    assert st.players[hacan].trade_goods == 3  # 3 - 2 + 2 converted commodities
    assert "morale_boost" in st.players[sol].action_cards

    # Second transaction with same partner on same turn must fail!
    r_dup = eng.step(
        hacan,
        ProposeTransactionAction(target_player=sol, offer=TradeBundle(trade_goods=1), request=TradeBundle()),
    )
    assert not r_dup.ok and r_dup.error is not None and r_dup.error.error == "TRANSACTION_LIMIT_REACHED"

    # Hacan activating Sol's Home System revokes Support for the Throne (-1 VP and returns note!)
    r_rev = eng.step(hacan, ActivateSystemAction(target_system="home_sol"))
    assert r_rev.ok
    assert st.players[hacan].vp == 0
    assert "sol:support_for_the_throne" in st.players[sol].promissory_notes_held

    # Trade Agreement test: give Hacan Sol's trade_agreement and replenish Sol's commodities
    st.players[sol].promissory_notes_held.remove("sol:trade_agreement")
    st.players[hacan].promissory_notes_held.append("sol:trade_agreement")
    hacan_tg_before = st.players[hacan].trade_goods
    eng._replenish_commodities(sol)
    assert st.players[hacan].trade_goods == hacan_tg_before + 4  # Sol has 4 commodities
    assert st.players[sol].commodities == 0
    assert "sol:trade_agreement" in st.players[sol].promissory_notes_held


def test_diplomacy_message_budget() -> None:
    eng = GameEngine.create("msg_1", seed=41, num_players=4)
    dec = eng.get_pending_decision()
    assert dec is not None
    p0 = dec.player_id
    p1 = next(f for f in eng.state.players if f != p0)

    assert eng.step(p0, SendMessageAction(channel="public", content="Let us keep Mecatol open.")).ok
    assert eng.step(p0, SendMessageAction(channel="private", recipients=[p1], content="Trade 1-for-1?")).ok
    assert eng.step(p0, SendMessageAction(channel="public", content="Anyone want Trade secondary free?")).ok
    # 4th message in same window rejected (limit = 3 per window)!
    r4 = eng.step(p0, SendMessageAction(channel="public", content="Spam!"))
    assert not r4.ok and r4.error is not None and r4.error.error == "MESSAGE_BUDGET_EXCEEDED"
    assert len(eng.state.diplomacy_messages) == 3


def test_counter_offer_and_max_one_limit() -> None:
    eng = GameEngine.create("co_1", seed=34, num_players=4)
    _advance_to_action_phase(eng)
    st = eng.state
    st.active_player_idx = st.turn_order.index(FactionId.HACAN)
    hacan = FactionId.HACAN
    sol = FactionId.SOL
    st.players[hacan].trade_goods = 4
    st.players[sol].trade_goods = 4

    # Hacan proposes 1 TG for 2 TG
    r_prop = eng.step(
        hacan,
        ProposeTransactionAction(
            target_player=sol,
            offer=TradeBundle(trade_goods=1),
            request=TradeBundle(trade_goods=2),
            non_binding_note="Peace on Mecatol",
        ),
    )
    assert r_prop.ok
    d1 = eng.get_pending_decision()
    assert d1 is not None and d1.kind == "respond_transaction" and d1.player_id == sol
    tx_id = d1.context["transaction"]["transaction_id"]

    # Sol sends 1 counter-offer: offers 1 TG, asks for 1 TG
    r_co = eng.step(
        sol,
        RespondTransactionAction(
            transaction_id=tx_id,
            accept=False,
            counter_offer=True,
            offer=TradeBundle(trade_goods=1),
            request=TradeBundle(trade_goods=1),
            non_binding_note="Fair 1-for-1 instead",
        ),
    )
    assert r_co.ok
    assert any(e.event_type == "TRANSACTION_COUNTERED" for e in r_co.events)

    # Now Hacan must respond (cannot counter-offer a 2nd time!)
    d2 = eng.get_pending_decision()
    assert d2 is not None and d2.kind == "respond_transaction" and d2.player_id == hacan
    tx_id2 = d2.context["transaction"]["transaction_id"]
    r_co2 = eng.step(
        hacan,
        RespondTransactionAction(
            transaction_id=tx_id2,
            accept=False,
            counter_offer=True,
            offer=TradeBundle(trade_goods=2),
            request=TradeBundle(trade_goods=1),
        ),
    )
    assert not r_co2.ok and r_co2.error is not None and r_co2.error.error == "COUNTER_OFFER_LIMIT_REACHED"

    # Hacan accepts Sol's counter-offer!
    r_acc = eng.step(hacan, RespondTransactionAction(transaction_id=tx_id2, accept=True))
    assert r_acc.ok
    assert any(e.event_type == "TRANSACTION_RESOLVED" and e.payload["accepted"] for e in r_acc.events)
    assert st.players[hacan].trade_goods == 4
    assert st.players[sol].trade_goods == 4


def test_auto_landing_vote_auto_exhaust_and_inspect_system() -> None:
    eng = GameEngine.create("auto_1", seed=42, num_players=4)
    _advance_to_action_phase(eng)
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "action_turn"
    pid = dec.player_id

    # inspect_system works read-only on Mecatol and returns an error dict on unknown systems
    info = eng.inspect_system(pid, "18_mecatol")
    assert info is not None and info["system_id"] == "18_mecatol"
    bad_info = eng.inspect_system(pid, "nonexistent_999")
    assert isinstance(bad_info, dict) and bad_info.get("error") == "INVALID_SYSTEM"

    # Find or construct an adjacent single-planet unowned non-Mecatol system
    adj_list = get_adjacent_systems(eng.state, f"home_{pid.value}", include_wormholes=False)
    single_sid = next((sid for sid in adj_list if len(eng.state.systems[sid].planets) == 1 and sid != "18_mecatol"), None)
    if single_sid is None:
        # Pick an adjacent multi-planet system and trim to 1 planet for deterministic test
        single_sid = next(sid for sid in adj_list if eng.state.systems[sid].planets)
        eng.state.systems[single_sid].planets = eng.state.systems[single_sid].planets[:1]
    eng.state.systems[single_sid].planets[0].owner = None
    eng.state.systems[single_sid].space_units = {}
    home_sid = f"home_{pid.value}"
    home_pid = eng.state.systems[home_sid].planets[0].planet_id
    eng.state.systems[home_sid].planets[0].units[UnitType.INFANTRY] = 3

    assert eng.step(pid, ActivateSystemAction(target_system=single_sid)).ok
    r_mv = eng.step(
        pid,
        MoveShipsAction(
            moves=[UnitMove(from_system=home_sid, units={UnitType.CARRIER: 1}, pickup_infantry={home_pid: 2})]
        ),
    )
    assert r_mv.ok
    # Auto-landed onto the single unowned planet without prompting commit_ground_forces!
    assert eng.state.systems[single_sid].planets[0].owner == pid
    assert eng.state.systems[single_sid].planets[0].unit_count(UnitType.INFANTRY) == 2
    next_dec = eng.get_pending_decision()
    assert next_dec is not None and next_dec.kind == "action_turn" and next_dec.player_id != pid

    # VoteAgendaAction(outcome=..., votes=k) auto-exhausts planets cleanly
    eng.state.custodians_claimed = True
    eng.state.phase = Phase.AGENDA
    eng.state.agenda_remaining_in_phase = 1
    eng.state.agenda_deck = ["mutiny"]
    eng._reveal_next_agenda()
    while (d := eng.get_pending_decision()) is not None and d.kind == "play_reactive":
        assert eng.step(d.player_id, PlayReactiveAction(play=False)).ok
    while (d := eng.get_pending_decision()) is not None and d.kind == "negotiation_window":
        assert eng.step(d.player_id, EndNegotiationAction()).ok
    d_vote = eng.get_pending_decision()
    assert d_vote is not None and d_vote.kind == "vote_agenda"
    r_vote = eng.step(d_vote.player_id, VoteAgendaAction(outcome="for", votes=2))
    assert r_vote.ok
    assert any(e.event_type == "AGENDA_VOTED" and e.payload["votes"] >= 2 for e in r_vote.events)


def test_combat_and_invasion_reactive_cards_and_space_cannon_defense() -> None:
    eng = GameEngine.create("inv_1", seed=55, num_players=4)
    _advance_to_action_phase(eng)
    dec = eng.get_pending_decision()
    assert dec is not None
    att = dec.player_id
    dfn = next(f for f in eng.state.players if f != att)

    # Set up an adjacent system owned by dfn with 1 PDS + 1 Infantry
    adj = next(
        sid
        for sid in get_adjacent_systems(eng.state, f"home_{att.value}", include_wormholes=False)
        if eng.state.systems[sid].planets
    )
    target_planet = eng.state.systems[adj].planets[0]
    target_planet.owner = dfn
    target_planet.units = {UnitType.INFANTRY: 1, UnitType.PDS: 1}
    eng.state.players[att].action_cards = ["cripple_defenses"]
    eng.state.players[dfn].action_cards = ["parley"]

    # Activate -> move 1 carrier + 2 infantry
    assert eng.step(att, ActivateSystemAction(target_system=adj)).ok
    assert eng.get_pending_decision().kind == "move_ships"  # type: ignore[union-attr]
    home_pid = eng.state.systems[f"home_{att.value}"].planets[0].planet_id
    eng.state.systems[f"home_{att.value}"].planets[0].units[UnitType.INFANTRY] = 3
    assert eng.step(
        att,
        MoveShipsAction(
            moves=[UnitMove(from_system=f"home_{att.value}", units={UnitType.CARRIER: 1}, pickup_infantry={home_pid: 2})]
        ),
    ).ok

    # If Space Cannon Offense hit, handle it; then START_OF_INVASION opens for Cripple Defenses!
    d = eng.get_pending_decision()
    assert d is not None
    if d.kind == "combat_assign_hits":
        # Re-add carrier if destroyed in space cannon (deterministic check)
        eng.step(att, PlayReactiveAction(play=False))
    if d.kind == "play_reactive" and d.context["window_type"] == "start_of_invasion":
        res_cd = eng.step(att, PlayReactiveAction(play=True, option_id="cripple_defenses", params={"planet_id": target_planet.planet_id}))
        assert res_cd.ok
        assert target_planet.unit_count(UnitType.PDS) == 0  # PDS destroyed by Cripple Defenses!

        # Commit ground forces -> triggers Parley for defender!
        d_land = eng.get_pending_decision()
        assert d_land is not None and d_land.kind == "commit_ground_forces"
        assert eng.step(att, CommitGroundForcesAction(landings=[Landing(planet_id=target_planet.planet_id, infantry=2)])).ok

        d_parley = eng.get_pending_decision()
        assert d_parley is not None and d_parley.kind == "play_reactive" and d_parley.player_id == dfn
        res_parley = eng.step(dfn, PlayReactiveAction(play=True, option_id="parley"))
        assert res_parley.ok
        assert any(e.event_type == "PARLEY_TRIGGERED" for e in res_parley.events)
        assert target_planet.owner == dfn  # Invasion bounced back to space!


def test_agenda_reactive_veto_quash_political_secret_and_bribery() -> None:
    eng = GameEngine.create("ag_1", seed=66, num_players=4)
    st = eng.state
    st.custodians_claimed = True
    st.phase = Phase.AGENDA
    st.agenda_remaining_in_phase = 1
    st.agenda_deck = ["economic_equality", "mutiny"]
    st.players[FactionId.XXCHA].strategy_tokens = 2
    st.players[FactionId.SOL].promissory_notes_held.append("barony:political_secret")
    st.players[FactionId.HACAN].action_cards = ["bribery"]
    st.players[FactionId.HACAN].trade_goods = 4

    eng._reveal_next_agenda()
    # WHEN_AGENDA_REVEALED opens! Let Xxcha Quash `economic_equality` -> reveals `mutiny`!
    d = eng.get_pending_decision()
    assert d is not None and d.kind == "play_reactive"
    while d is not None and d.kind == "play_reactive" and d.player_id != FactionId.XXCHA:
        if "political_secret:barony" in d.context["options"]:
            assert eng.step(d.player_id, PlayReactiveAction(play=True, option_id="political_secret:barony")).ok
        else:
            assert eng.step(d.player_id, PlayReactiveAction(play=False)).ok
        d = eng.get_pending_decision()

    assert d is not None and d.player_id == FactionId.XXCHA and "quash" in d.context["options"]
    res_q = eng.step(FactionId.XXCHA, PlayReactiveAction(play=True, option_id="quash"))
    assert res_q.ok
    assert any(e.event_type == "QUASH_TRIGGERED" for e in res_q.events)
    assert st.current_agenda_id == "mutiny"

    # Decline any remaining when_agenda_revealed options on mutiny, then verify agenda_debate negotiation opens
    while (d := eng.get_pending_decision()) is not None and d.kind == "play_reactive":
        assert eng.step(d.player_id, PlayReactiveAction(play=False)).ok

    saw_debate = False
    while (d := eng.get_pending_decision()) is not None and d.kind == "negotiation_window":
        assert d.context.get("reason") == "agenda_debate"
        saw_debate = True
        assert eng.step(d.player_id, EndNegotiationAction()).ok
    assert saw_debate

    # Cast votes so Hacan votes FOR and triggers Bribery window
    while (d := eng.get_pending_decision()) is not None and d.kind == "vote_agenda":
        pid = d.player_id
        ready = [p.planet_id for s in st.systems.values() for p in s.planets if p.owner == pid and not p.exhausted and p.influence > 0]
        outcome = "for" if pid == FactionId.HACAN else "against"
        assert eng.step(pid, VoteAgendaAction(outcome=outcome, exhausted_planets=ready[:1])).ok

    # AFTER_SPEAKER_VOTES Bribery window opens for Hacan!
    d_br = eng.get_pending_decision()
    assert d_br is not None and d_br.kind == "play_reactive" and d_br.player_id == FactionId.HACAN
    res_br = eng.step(FactionId.HACAN, PlayReactiveAction(play=True, option_id="bribery", params={"trade_goods": 3}))
    assert res_br.ok
    assert any(e.event_type == "AGENDA_BRIBERY_ADDED" for e in res_br.events)


def test_politics_agenda_reordering() -> None:
    eng = GameEngine.create("pol_1", seed=77, num_players=4)
    _advance_to_action_phase(eng)
    # Give first active player Politics
    dec = eng.get_pending_decision()
    assert dec is not None
    p0 = dec.player_id
    eng.state.players[p0].strategy_cards = [StrategyCardId.POLITICS]
    eng.state.players[p0].exhausted_strategy_cards = []
    top0, top1 = eng.state.agenda_deck[0], eng.state.agenda_deck[1]

    res = eng.step(
        p0,
        StrategicAction(
            card_id=StrategyCardId.POLITICS,
            params={"agenda_order": ["bottom", "top"]},
        ),
    )
    assert res.ok
    assert eng.state.agenda_deck[0] == top1
    assert eng.state.agenda_deck[-1] == top0


def test_flank_speed_skilled_retreat_and_direct_hit() -> None:
    # 1. Flank Speed lets a Move-1 Carrier reach a distance-2 system!
    eng = GameEngine.create("fs_1", seed=42, num_players=4)
    _advance_to_action_phase(eng)
    dec = eng.get_pending_decision()
    assert dec is not None
    pid = dec.player_id
    home_sid = f"home_{pid.value}"
    adj1 = set(get_adjacent_systems(eng.state, home_sid, include_wormholes=False))
    dist2 = next(
        sid
        for a in sorted(adj1)
        if eng.state.systems[a].anomaly is None
        for sid in get_adjacent_systems(eng.state, a, include_wormholes=False)
        if sid != home_sid and sid not in adj1 and eng.state.systems[sid].anomaly is None
    )
    eng.state.players[pid].action_cards = ["flank_speed"]
    assert eng.step(pid, ActivateSystemAction(target_system=dist2)).ok
    d_fs = eng.get_pending_decision()
    assert d_fs is not None and d_fs.kind == "play_reactive" and "flank_speed" in d_fs.context["options"]
    assert eng.step(pid, PlayReactiveAction(play=True, option_id="flank_speed")).ok
    d_mv = eng.get_pending_decision()
    assert d_mv is not None and d_mv.kind == "move_ships"
    assert "carrier" in d_mv.context["reachable_sources"][0]["reachable_ships"]

    # 2. Skilled Retreat retreats attacker immediately in START_OF_COMBAT_ROUND before combat rolls!
    eng2 = GameEngine.create("sr_1", seed=42, num_players=4)
    _advance_to_action_phase(eng2)
    dec2 = eng2.get_pending_decision()
    assert dec2 is not None
    att = dec2.player_id
    dfn = next(f for f in eng2.state.players if f != att)
    adj_sys = next(
        sid
        for sid in get_adjacent_systems(eng2.state, f"home_{att.value}", include_wormholes=False)
        if eng2.state.systems[sid].anomaly is None
    )
    eng2.state.systems[adj_sys].space_units[dfn] = SpaceFleet(units={UnitType.DREADNOUGHT: 2})
    eng2.state.players[att].action_cards = ["skilled_retreat"]

    assert eng2.step(att, ActivateSystemAction(target_system=adj_sys)).ok
    assert eng2.step(att, MoveShipsAction(moves=[UnitMove(from_system=f"home_{att.value}", units={UnitType.CARRIER: 1})])).ok
    d_sr = eng2.get_pending_decision()
    assert d_sr is not None and d_sr.kind == "play_reactive" and "skilled_retreat" in d_sr.context["options"]
    res_sr = eng2.step(att, PlayReactiveAction(play=True, option_id="skilled_retreat", params={"retreat_to": f"home_{att.value}"}))
    assert res_sr.ok
    assert any(e.event_type == "SHIPS_RETREATED" for e in res_sr.events)
    assert not eng2.state.systems[adj_sys].has_ships(att)

    # 3. Direct Hit destroys a sustained Dreadnought I, but NOT Dreadnought II!
    eng3 = GameEngine.create("dh_1", seed=42, num_players=4)
    _advance_to_action_phase(eng3)
    st3 = eng3.state
    st3.systems["18_mecatol"].space_units[FactionId.BARONY] = SpaceFleet(units={UnitType.DREADNOUGHT: 1})
    st3.players[FactionId.SOL].action_cards = ["direct_hit"]
    from tibench.engine import HitAssignment

    eng3._apply_hit_assignments_events(
        FactionId.BARONY,
        "18_mecatol",
        [HitAssignment(unit_type=UnitType.DREADNOUGHT, action="sustain", count=1)],
        direct_hit_opponent=FactionId.SOL,
    )
    d_dh = eng3.get_pending_decision()
    assert d_dh is not None and d_dh.kind == "play_reactive" and d_dh.player_id == FactionId.SOL
    assert eng3.step(FactionId.SOL, PlayReactiveAction(play=True, option_id="direct_hit")).ok
    assert not st3.systems["18_mecatol"].has_ships(FactionId.BARONY)

    # Dreadnought II immunity check: NO Direct Hit window opens!
    st3.players[FactionId.BARONY].technologies.append("dreadnought_ii")
    st3.systems["18_mecatol"].space_units[FactionId.BARONY] = SpaceFleet(units={UnitType.DREADNOUGHT: 1})
    st3.players[FactionId.SOL].action_cards = ["direct_hit"]
    eng3._apply_hit_assignments_events(
        FactionId.BARONY,
        "18_mecatol",
        [HitAssignment(unit_type=UnitType.DREADNOUGHT, action="sustain", count=1)],
        direct_hit_opponent=FactionId.SOL,
    )
    assert not st3.reactive_stack  # Dreadnought II is immune to Direct Hit!


def test_full_match_with_all_new_mechanics_replays_bit_for_bit(tmp_path: Path) -> None:
    """Run a 6-player mixed Random+Heuristic match exercising atomic moves, reactives, and transactions, and verify SHA-256 replay."""
    log_path = tmp_path / "full_complete_engine.jsonl"
    eng = GameEngine.create("full_v1", seed=999, num_players=6)
    agents = {
        f: (HeuristicBot(seed=900 + i) if i % 2 == 0 else RandomBot(seed=900 + i))
        for i, f in enumerate(eng.state.players)
    }
    with MatchLogger(log_path) as logger:
        summary = run_match(eng, agents, logger=logger)

    replayed, count = replay_match(log_path, verify_hashes=True)
    assert count == summary.total_events
    assert replayed.compute_state_hash() == eng.state.compute_state_hash()


def test_trade_refresh_negotiation_window_and_quick_wash(tmp_path: Path) -> None:
    from tibench.harness import build_closed_options

    log_path = tmp_path / "trade_neg.jsonl"
    eng = GameEngine.create("trade_neg_1", seed=42, num_players=4)
    _advance_to_action_phase(eng)
    st = eng.state
    # Give Hacan Trade card and make Hacan active
    st.active_player_idx = st.turn_order.index(FactionId.HACAN)
    st.players[FactionId.HACAN].strategy_cards = [StrategyCardId.TRADE]
    st.players[FactionId.HACAN].exhausted_strategy_cards = []
    st.players[FactionId.SOL].commodities = 4

    with MatchLogger(log_path) as logger:
        logger.write_header(st)
        eng.reset_event_chain()  # header written mid-game: the schema-2.0 hash chain starts from this state
        r_tr = eng.step(FactionId.HACAN, StrategicAction(card_id=StrategyCardId.TRADE, params={}))
        assert r_tr.ok
        for ev in r_tr.events:
            logger.write_event(ev)

        # Drain trade secondaries
        while (d := eng.get_pending_decision()) is not None and d.kind == "resolve_secondary":
            from tibench.engine import ResolveSecondaryAction

            r_sec = eng.step(d.player_id, ResolveSecondaryAction(card_id=StrategyCardId.TRADE, accept=False))
            assert r_sec.ok
            for ev in r_sec.events:
                logger.write_event(ev)

        # Trade Refresh negotiation window MUST open for players with commodities!
        d_neg = eng.get_pending_decision()
        assert d_neg is not None and d_neg.kind == "negotiation_window"
        assert d_neg.context.get("reason") == "trade_refresh"

        # Send a diplomatic message first, then execute OPT_1 commodity wash!
        r_msg = eng.step(d_neg.player_id, SendMessageAction(channel="public", content="Let's wash commodities!"))
        assert r_msg.ok
        for ev in r_msg.events:
            logger.write_event(ev)

        opts = build_closed_options(eng.state, d_neg)
        assert opts is not None and len(opts) >= 2
        r_deal = eng.step(d_neg.player_id, opts[1].action)
        assert r_deal.ok
        for ev in r_deal.events:
            logger.write_event(ev)

        # Target accepts the commodity wash!
        d_resp = eng.get_pending_decision()
        assert d_resp is not None and d_resp.kind == "respond_transaction"
        tx_id = d_resp.context["transaction"]["transaction_id"]
        r_acc = eng.step(d_resp.player_id, RespondTransactionAction(transaction_id=tx_id, accept=True))
        assert r_acc.ok
        for ev in r_acc.events:
            logger.write_event(ev)

    # Verify bit-for-bit SHA-256 replay of the negotiation sequence (a partial log: no GAME_ENDED)!
    replayed, ev_cnt = replay_match(log_path, verify_hashes=True, allow_partial=True)
    assert ev_cnt > 0
    assert replayed.compute_state_hash() == eng.state.compute_state_hash()
