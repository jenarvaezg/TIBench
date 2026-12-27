"""Tests for issue #13: factual schema error hints, tool validation hints, and action_turn legal targets."""

from __future__ import annotations

from tibench.engine import GameEngine
from tibench.engine.legal_domain import compute_legal_domain
from tibench.engine.models import PendingDecision
from tibench.harness.prompt_builder import ThreeBlockPromptBuilder
from tibench.harness.tools import parse_tool_call
from tibench.rules.types import FactionId, Phase, StrategyCardId


def _action_turn_engine(card: StrategyCardId, faction: FactionId = FactionId.SOL) -> tuple[GameEngine, PendingDecision]:
    eng = GameEngine.create("fmt13", seed=42, num_players=4)
    st = eng.state
    st.phase = Phase.ACTION
    st.players[faction].strategy_cards = [card]
    st.players[faction].exhausted_strategy_cards = []
    dec = PendingDecision(decision_id="d1", kind="action_turn", player_id=faction, context={})
    return eng, dec


def test_schema_error_hints_are_targeted_and_factual() -> None:
    # 1. move_ships with planet_id inside units (seen in qwen2.5:7b logs)
    _, _, err = parse_tool_call(
        "move_ships",
        {"moves": [{"from_system": "home_sol", "units": {"carrier": 1, "jord": 2}}]},
        "move_ships",
    )
    assert err is not None and err.error == "SCHEMA_VALIDATION_ERROR"
    assert err.hint is not None and "pickup_infantry" in err.hint

    # 2. play_strategy_card with stringified list (seen in Llama-3.1-8B logs)
    _, _, err2 = parse_tool_call(
        "play_strategy_card",
        {"card_id": "politics", "agenda_order": '["top"]'},
        "action_turn",
    )
    assert err2 is not None and err2.error == "SCHEMA_VALIDATION_ERROR"
    assert err2.hint is not None and "JSON arrays" in err2.hint

    # 3. respond_transaction with forbidden extra key 'target'
    _, _, err3 = parse_tool_call(
        "respond_transaction",
        {"decision": "accept", "target": "sol"},
        "respond_transaction",
        pending_transaction_id="tx1",
    )
    assert err3 is not None and err3.error == "SCHEMA_VALIDATION_ERROR"
    assert err3.hint is not None and "Allowed fields for 'respond_transaction'" in err3.hint


def test_component_and_strategy_arg_hints_list_legal_values() -> None:
    eng, dec = _action_turn_engine(StrategyCardId.WARFARE, FactionId.SOL)
    # Warfare with no tokens on board -> factual hint says omit target
    _, _, err = parse_tool_call(
        "play_strategy_card",
        {"card_id": "warfare", "target": "18_mecatol"},
        "action_turn",
        state=eng.state,
        decision=dec,
    )
    assert err is not None and err.error == "INVALID_TOOL_ARGS"
    assert err.hint is not None and "omit `target`" in err.hint

    # Imperial with a scorable public objective -> hint lists exact scorable IDs
    eng2, dec2 = _action_turn_engine(StrategyCardId.IMPERIAL, FactionId.SOL)
    _, _, err2a = parse_tool_call(
        "play_strategy_card",
        {"card_id": "imperial", "target": "objective_id"},
        "action_turn",
        state=eng2.state,
        decision=dec2,
    )
    assert err2a is not None and err2a.error == "INVALID_TOOL_ARGS"
    assert err2a.hint is not None and "Scorable:" in err2a.hint

    # Imperial with no scorable public objective -> factual hint says omit target
    eng2.state.revealed_public_objectives = []
    _, _, err2 = parse_tool_call(
        "play_strategy_card",
        {"card_id": "imperial", "target": "objective_id"},
        "action_turn",
        state=eng2.state,
        decision=dec2,
    )
    assert err2 is not None and err2.error == "INVALID_TOOL_ARGS"
    assert err2.hint is not None and "omit `target`" in err2.hint

    # orbital_drop passed system_id 'home_sol' instead of planet_id 'jord' -> hint lists controlled planet_ids
    _, _, err3 = parse_tool_call(
        "play_component",
        {"component_id": "orbital_drop", "target": "home_sol"},
        "action_turn",
        state=eng.state,
        decision=dec,
    )
    assert err3 is not None and err3.error == "INVALID_TOOL_ARGS"
    assert err3.hint is not None and "jord" in err3.hint

    # orbital_drop passed target_faction -> factual hint says omit target_faction
    _, _, err4 = parse_tool_call(
        "play_component",
        {"component_id": "orbital_drop", "target": "jord", "target_faction": "sol"},
        "action_turn",
        state=eng.state,
        decision=dec,
    )
    assert err4 is not None and err4.error == "INVALID_TOOL_ARGS"
    assert err4.hint is not None and "Omit `target_faction`" in err4.hint


def test_action_turn_legal_domain_exposes_factual_card_and_component_targets() -> None:
    eng, dec = _action_turn_engine(StrategyCardId.POLITICS, FactionId.SOL)
    dom = compute_legal_domain(eng.state, dec)
    assert "strategy_card_targets" in dom
    assert "politics" in dom["strategy_card_targets"]
    assert "hacan" in dom["strategy_card_targets"]["politics"]["valid_new_speakers"]
    assert "sol" not in dom["strategy_card_targets"]["politics"]["valid_new_speakers"]
    assert "component_targets" in dom and "orbital_drop" in dom["component_targets"]
    assert "jord" in dom["component_targets"]["orbital_drop"]["your_planets"]

    # Neutral prompt stays strictly neutral (no strategic advice / WINNING / Quick targets)
    blocks = ThreeBlockPromptBuilder(FactionId.SOL, eng.state, scaffolding="neutral").build_blocks(eng.state, dec)
    assert "WINNING" not in blocks.static_system
    assert "Quick targets" not in blocks.dynamic_prompt
    assert "omit unused fields" in blocks.dynamic_prompt


def test_schema_hints_for_respond_transaction_strategy_card_pass_and_no_tool() -> None:
    from tibench.engine.models import PassTurnAction
    from tibench.harness.options import ClosedOption

    # 1. respond_transaction given OPT_0 as decision -> tells model to use choose_option
    _, _, err = parse_tool_call(
        "respond_transaction",
        {"decision": "OPT_0"},
        "respond_transaction",
        pending_transaction_id="tx1",
    )
    assert err is not None and err.error == "SCHEMA_VALIDATION_ERROR"
    assert err.hint is not None and "choose_option" in err.hint

    # 2. play_strategy_card(leadership, extra=2) -> card-specific field hint
    _, _, err2 = parse_tool_call(
        "play_strategy_card",
        {"card_id": "leadership", "extra": 2},
        "action_turn",
    )
    assert err2 is not None and err2.error == "SCHEMA_VALIDATION_ERROR"
    assert err2.hint is not None and "For leadership" in err2.hint and "tokens" in err2.hint

    # 3. pass_turn with schema echo -> explicit pass_turn({}) hint
    _, _, err3 = parse_tool_call(
        "pass_turn",
        {"type": "object", "properties": {}},
        "action_turn",
    )
    assert err3 is not None and err3.error == "SCHEMA_VALIDATION_ERROR"
    assert err3.hint is not None and "pass_turn({})" in err3.hint

    # 4. NO_TOOL_CALL with closed_options -> lists valid option_ids
    opts = [ClosedOption(option_id="OPT_0", label="Pass", action=PassTurnAction())]
    _, _, err4 = parse_tool_call(None, None, "select_strategy_card", closed_options=opts)
    assert err4 is not None and err4.error == "NO_TOOL_CALL"
    assert err4.hint is not None and "OPT_0" in err4.hint


def test_engine_factual_hints_for_activation_movement_and_construction() -> None:
    from tibench.engine.models import ActivateSystemAction, StrategicAction, UnitMove
    from tibench.rules.types import UnitType

    eng, dec = _action_turn_engine(StrategyCardId.CONSTRUCTION, FactionId.SOL)
    st = eng.state
    st.turn_order = [FactionId.SOL]
    st.active_player_idx = 0

    # 1. Construction legal_domain splits legal_space_dock_planets vs legal_pds_planets
    dom = compute_legal_domain(st, dec)
    con_t = dom["strategy_card_targets"]["construction"]
    assert "jord" not in con_t["legal_space_dock_planets"]  # jord already has a Space Dock
    assert "jord" in con_t["legal_pds_planets"]

    # 2. Construction INVALID_STRUCTURE_PLACEMENT on jord (default space_dock) -> hints extra='pds'
    res_con = eng.step(
        FactionId.SOL, StrategicAction(card_id=StrategyCardId.CONSTRUCTION, params={"planet_id": "jord"})
    )
    assert not res_con.ok and res_con.error is not None
    assert res_con.error.error == "INVALID_STRUCTURE_PLACEMENT"
    assert res_con.error.hint is not None and "extra='pds'" in res_con.error.hint and "jord" in res_con.error.hint

    # 3. INVALID_SYSTEM (passing planet_id instead of system_id) -> hints system_id + activatable list
    res_sys = eng.step(FactionId.SOL, ActivateSystemAction(target_system="jord"))
    assert not res_sys.ok and res_sys.error is not None
    assert res_sys.error.error == "INVALID_SYSTEM"
    assert res_sys.error.hint is not None and "system_id" in res_sys.error.hint

    # 4. SYSTEM_ALREADY_ACTIVATED -> hints other activatable systems
    st.systems["18_mecatol"].command_tokens.append(FactionId.SOL)
    res_act = eng.step(FactionId.SOL, ActivateSystemAction(target_system="18_mecatol"))
    assert not res_act.ok and res_act.error is not None
    assert res_act.error.error == "SYSTEM_ALREADY_ACTIVATED"
    assert res_act.error.hint is not None and "Activatable" in res_act.error.hint
    st.systems["18_mecatol"].command_tokens.remove(FactionId.SOL)

    # 5. INSUFFICIENT_TOKENS on activate_system -> hints unexhausted strategy cards
    orig_t = st.players[FactionId.SOL].tactic_tokens
    st.players[FactionId.SOL].tactic_tokens = 0
    res_tok = eng.step(FactionId.SOL, ActivateSystemAction(target_system="18_mecatol"))
    assert not res_tok.ok and res_tok.error is not None
    assert res_tok.error.error == "INSUFFICIENT_TOKENS"
    assert res_tok.error.hint is not None and "construction" in res_tok.error.hint
    st.players[FactionId.SOL].tactic_tokens = orig_t

    # 6. CARD_NOT_OWNED -> hints unexhausted strategy cards
    res_card = eng.step(FactionId.SOL, StrategicAction(card_id=StrategyCardId.POLITICS, params={}))
    assert not res_card.ok and res_card.error is not None
    assert res_card.error.error == "CARD_NOT_OWNED"
    assert res_card.error.hint is not None and "construction" in res_card.error.hint

    # 7. move_ships putting planetary infantry in units.infantry -> hints pickup_infantry with exact planet
    from tibench.engine.map_gen import get_adjacent_systems

    adj = get_adjacent_systems(st, "home_sol")[0]
    ok, mv_err, _, _, _ = eng._validate_moves(
        FactionId.SOL,
        adj,
        [UnitMove(from_system="home_sol", units={UnitType.CARRIER: 1, UnitType.INFANTRY: 1})],
        flank_speed_active=False,
    )
    assert not ok and mv_err is not None
    assert mv_err.error == "INSUFFICIENT_UNITS"
    assert mv_err.hint is not None and "pickup_infantry" in mv_err.hint and "jord" in mv_err.hint

