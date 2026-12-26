"""Tests for Variant B AgentHarness: 15 flat tools, closed options, Turn Budget, 3-block caching & 5-match benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tibench.bots import HeuristicBot
from tibench.engine import GameEngine, MatchLogger, SelectStrategyCardAction, replay_match
from tibench.harness import (
    LLMAgent,
    LLMResponse,
    MockLLMAdapter,
    PromptBlocks,
    ThreeBlockPromptBuilder,
    TokenUsage,
    build_closed_options,
    compute_cost_usd,
    get_game_tool_specs,
    parse_tool_call,
    run_harness_match,
)
from tibench.harness.adapters import _sanitize_gemini_schema, _to_anthropic_tools, _to_openai_tools
from tibench.rules import FactionId, StrategyCardId


def test_tool_specs_clean_dereferenced_for_all_providers() -> None:
    specs = get_game_tool_specs()
    assert len(specs) == 16

    for spec in specs:
        dumped = json.dumps(spec.parameters)
        assert "$ref" not in dumped
        assert "$defs" not in dumped
        assert "action_type" not in spec.parameters.get("properties", {})

    oai = _to_openai_tools(specs)
    assert len(oai) == 16
    assert oai[0]["type"] == "function"

    anth = _to_anthropic_tools(specs)
    assert len(anth) == 16
    assert anth[-1]["cache_control"] == {"type": "ephemeral"}

    for spec in specs:
        gem_schema = _sanitize_gemini_schema(spec.parameters)
        assert "anyOf" not in json.dumps(gem_schema)


def test_parse_tool_call_variant_b_and_errors() -> None:
    eng = GameEngine.create("parse_test", seed=42, num_players=4)
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "select_strategy_card"
    opts = build_closed_options(eng.state, dec)
    assert opts is not None and len(opts) == 8

    kind, act, err = parse_tool_call(None, {}, "select_strategy_card", closed_options=opts)
    assert kind is None and act is None and err is not None and err.error == "NO_TOOL_CALL"

    kind, act, err = parse_tool_call("pass_turn", {}, "select_strategy_card", closed_options=opts)
    assert kind is None and act is None and err is not None and err.error == "WRONG_PHASE"

    kind, act, err = parse_tool_call("choose_option", {"option_id": "OPT_99"}, "select_strategy_card", closed_options=opts)
    assert kind is None and act is None and err is not None and err.error == "INVALID_OPTION_ID"

    kind, act, err = parse_tool_call("choose_option", {"option_id": "OPT_0"}, "select_strategy_card", closed_options=opts)
    assert kind == "terminal" and err is None and isinstance(act, SelectStrategyCardAction)
    assert act.card_id == StrategyCardId.LEADERSHIP

    # Auxiliary budget check
    kind, act, err = parse_tool_call("inspect_system", {"system_id": "18_mecatol"}, "select_strategy_card", aux_budget_remaining=1)
    assert kind == "inspect" and err is None and act == {"system_id": "18_mecatol"}

    kind, act, err = parse_tool_call("inspect_system", {"system_id": "18_mecatol"}, "select_strategy_card", aux_budget_remaining=0)
    assert kind is None and err is not None and err.error == "TURN_BUDGET_EXHAUSTED"


def test_three_block_prefix_stability_and_privacy() -> None:
    eng = GameEngine.create("cache_test", seed=42, num_players=4)
    sol_builder = ThreeBlockPromptBuilder(FactionId.SOL, eng.state)
    hacan_builder = ThreeBlockPromptBuilder(FactionId.HACAN, eng.state)

    dec1 = eng.get_pending_decision()
    assert dec1 is not None
    blocks_sol = sol_builder.build_blocks(eng.state, dec1)
    blocks_hacan = hacan_builder.build_blocks(eng.state, dec1)

    # Cross-player shared Block 1 + Block 2 prefix!
    assert blocks_sol.static_prefix_hash() == blocks_hacan.static_prefix_hash()
    assert blocks_sol.semi_static_context == blocks_hacan.semi_static_context

    # Step 1: Sol picks Leadership
    res1 = eng.step(dec1.player_id, SelectStrategyCardAction(card_id=StrategyCardId.LEADERSHIP))
    assert res1.ok
    sol_builder.observe_events(res1.events, eng.state)

    dec2 = eng.get_pending_decision()
    assert dec2 is not None
    blocks2 = sol_builder.build_blocks(eng.state, dec2)
    assert blocks2.static_prefix_hash() == blocks_sol.static_prefix_hash()

    # Step 2: Block 2 grows strictly by append within Round 1!
    res2 = eng.step(dec2.player_id, SelectStrategyCardAction(card_id=StrategyCardId.DIPLOMACY))
    assert res2.ok
    sol_builder.observe_events(res2.events, eng.state)
    dec3 = eng.get_pending_decision()
    assert dec3 is not None
    blocks3 = sol_builder.build_blocks(eng.state, dec3)

    assert blocks3.semi_static_context.startswith(blocks2.semi_static_context), (
        "Block 2 must be strictly append-only within the same round for prefix caching!"
    )

    # Privacy check: rival drawing secret objective & action cards must NOT leak IDs
    from tibench.engine.models import EventEnvelope
    from tibench.rules import Phase

    fake_secret_ev = EventEnvelope(
        seq=999,
        match_id="cache_test",
        round=1,
        phase=Phase.ACTION,
        event_type="SECRET_OBJECTIVE_DRAWN",
        actor="hacan",
        payload={"faction": "hacan", "objective_id": "spark_a_rebellion"},
        state_hash="sha256:0000",
    )
    fake_ac_ev = EventEnvelope(
        seq=1000,
        match_id="cache_test",
        round=1,
        phase=Phase.ACTION,
        event_type="ACTION_CARD_DRAWN",
        actor="hacan",
        payload={"faction": "hacan", "card_ids": ["sabotage", "direct_hit"]},
        state_hash="sha256:0001",
    )
    sol_builder.observe_events([fake_secret_ev, fake_ac_ev], eng.state)
    blocks4 = sol_builder.build_blocks(eng.state, dec3)
    assert "spark_a_rebellion" not in blocks4.semi_static_context
    assert "sabotage" not in blocks4.semi_static_context
    assert "direct_hit" not in blocks4.semi_static_context
    assert "drew 1 secret objective" in blocks4.semi_static_context
    assert "drew 2 action card(s)" in blocks4.semi_static_context


class _ScriptedAdapter:
    provider = "scripted"
    model_id = "mock-heuristic"

    def __init__(self, responses: list[tuple[str | None, dict[str, Any]]]) -> None:
        self._responses = list(responses)
        self.seen_dynamic_prompts: list[str] = []

    async def complete(
        self,
        blocks: PromptBlocks,
        *,
        state: Any = None,
        decision: Any = None,
        attempt: int = 1,
    ) -> LLMResponse:
        self.seen_dynamic_prompts.append(blocks.dynamic_prompt)
        tname, targs = self._responses.pop(0)
        return LLMResponse(
            tool_name=tname,
            tool_args=targs,
            raw_text="",
            usage=TokenUsage(input_tokens=500, cache_read_tokens=2000, output_tokens=40),
            latency_ms=12.5,
            model_id=self.model_id,
            provider=self.provider,
        )


@pytest.mark.asyncio
async def test_turn_budget_auxiliary_tools_and_retry_recovery() -> None:
    eng = GameEngine.create("budget_test", seed=17, num_players=4)
    dec = eng.get_pending_decision()
    assert dec is not None and dec.kind == "select_strategy_card"

    # Auxiliary inspect_system + send_message + 1 wrong tool + recover with choose_option!
    adapter = _ScriptedAdapter(
        [
            ("inspect_system", {"system_id": "18_mecatol"}),
            ("send_message", {"channel": "public", "content": "Looking at Mecatol."}),
            ("pass_turn", {}),  # WRONG_PHASE retry
            ("choose_option", {"option_id": "OPT_6"}),  # Technology!
        ]
    )
    agent = LLMAgent(dec.player_id, adapter, eng.state, max_retries=3, max_aux_calls_per_turn=4)
    res, rem_budget = await agent.act(eng, dec)
    assert res.ok
    assert rem_budget == 2  # Used 2 of 4 aux calls
    assert agent.metrics.inspect_calls == 1
    assert agent.metrics.messages_sent == 1
    assert agent.metrics.aux_calls_used == 2
    assert agent.metrics.illegal_attempts == 1
    assert agent.metrics.fallbacks_used == 0
    assert "WRONG_PHASE" in adapter.seen_dynamic_prompts[3]
    assert "18_mecatol" in adapter.seen_dynamic_prompts[1]

    # Next player fails all 3 attempts -> safe fallback fires!
    dec2 = eng.get_pending_decision()
    assert dec2 is not None
    adapter_fail = _ScriptedAdapter(
        [
            ("choose_option", {"option_id": "OPT_99"}),  # invalid option
            (None, {}),                                  # no tool call
            ("choose_option", {"bad_field": 1}),         # schema error
        ]
    )
    agent2 = LLMAgent(dec2.player_id, adapter_fail, eng.state, max_retries=3)
    res2, _ = await agent2.act(eng, dec2)
    assert res2.ok
    assert agent2.metrics.illegal_attempts == 3
    assert agent2.metrics.fallbacks_used == 1
    assert agent2.metrics.rule_compliance == 0.0
    assert set(agent2.metrics.error_histogram.keys()) == {
        "INVALID_OPTION_ID",
        "NO_TOOL_CALL",
        "SCHEMA_VALIDATION_ERROR",
    }


def test_pricing_computation() -> None:
    usage = TokenUsage(input_tokens=100_000, cache_read_tokens=900_000, output_tokens=50_000)
    cost = compute_cost_usd("gpt-4.1-mini", usage)
    assert cost == pytest.approx(0.21, rel=1e-4)


@pytest.mark.asyncio
async def test_five_full_harness_matches_cache_hit_and_replay(tmp_path: Path) -> None:
    """Variant B DoD: 5 complete 6-player matches verifying >75% Cache Hit Rate, Rule Compliance, and SHA-256 replay."""
    cache_rates: list[float] = []

    for i in range(5):
        seed = 300 + i
        eng = GameEngine.create(f"harness_m{i}", seed=seed, num_players=6)
        participants: dict[FactionId, LLMAgent] = {}
        for seat, fid in enumerate(eng.state.players):
            fault = 0.05 if seat == 0 else 0.0
            adapter = MockLLMAdapter(
                HeuristicBot(seed=seed * 19 + seat),
                model_id="mock-faulty" if fault > 0 else "mock-heuristic",
                fault_rate=fault,
                seed=seed + seat,
            )
            participants[fid] = LLMAgent(fid, adapter, eng.state, max_retries=3)

        log_path = tmp_path / f"harness_m{i}.jsonl"
        with MatchLogger(log_path) as logger:
            report = await run_harness_match(eng, participants, logger=logger)

        cache_rates.append(report.mean_cache_hit_rate)
        assert report.mean_cache_hit_rate >= 0.70, f"Cache hit rate too low: {report.mean_cache_hit_rate:.2%}"
        assert report.mean_rule_compliance >= 0.90, f"Rule compliance too low: {report.mean_rule_compliance:.2%}"
        assert report.total_cost_usd == 0.0 and report.cost_known  # mock adapters are free by design

        replayed, ev_cnt = replay_match(log_path, verify_hashes=True)
        assert ev_cnt == report.total_events
        assert replayed.compute_state_hash() == eng.state.compute_state_hash()

    assert sum(cache_rates) / len(cache_rates) >= 0.75


def test_every_generated_closed_option_is_100_percent_engine_legal() -> None:
    """Exhaustive invariant: EVERY OPT_0..OPT_K across ALL decision kinds MUST return ok=True on engine.step()!"""
    import random

    from tibench.bots import HeuristicBot
    from tibench.engine.models import ActivateSystemAction, TacticalAction
    from tibench.rules import Phase

    eng = GameEngine.create("opt_legality_audit", seed=42, num_players=4, max_rounds=4)
    bots = {f: HeuristicBot(seed=100 + i) for i, f in enumerate(eng.state.players)}
    tested_by_kind: dict[str, int] = {}

    steps = 0
    while eng.state.phase != Phase.GAME_OVER and steps < 350:
        dec = eng.get_pending_decision()
        if dec is None:
            break
        opts = build_closed_options(eng.state, dec)
        if opts is not None:
            assert len(opts) >= 1, f"Empty options for {dec.kind}"
            for opt in opts:
                # Clone authoritative state and verify engine accepts EVERY generated option!
                cloned_state = eng.state.model_copy(deep=True)
                probe = GameEngine(cloned_state, random.Random(999), hash_events=False)
                res = probe.step(dec.player_id, opt.action)
                assert res.ok, (
                    f"Illegal ClosedOption generated for {dec.kind}! "
                    f"opt={opt.option_id} ({opt.label}) -> error={res.error}"
                )
                tested_by_kind[dec.kind] = tested_by_kind.get(dec.kind, 0) + 1

        # Advance main match using atomic tactical flow so move_ships / produce_units / combat_assign_hits trigger!
        act = bots[dec.player_id].choose_action(eng.state, dec)
        if isinstance(act, TacticalAction):
            act = ActivateSystemAction(target_system=act.target_system)
        res_main = eng.step(dec.player_id, act)
        assert res_main.ok
        steps += 1

    # Confirm we audited options across all core decision types
    assert tested_by_kind.get("select_strategy_card", 0) >= 8
    assert tested_by_kind.get("move_ships", 0) >= 10
    assert tested_by_kind.get("produce_units", 0) >= 2
    assert tested_by_kind.get("resolve_secondary", 0) >= 4


def test_prompt_richness_empire_summary_agendas_and_partner_balances() -> None:
    """Verify Block 3 includes objective descriptions, empire_summary, agenda text, and exact partner balances."""
    from tibench.engine import ProposeTransactionAction, TradeBundle
    from tibench.rules import Phase

    eng = GameEngine.create("rich_prompt", seed=42, num_players=4)
    st = eng.state
    for pl in st.players.values():
        pl.action_cards = []
    # Finish strategy phase
    cards = list(StrategyCardId)
    i = 0
    while st.phase == Phase.STRATEGY:
        d = eng.get_pending_decision()
        assert d is not None
        assert eng.step(d.player_id, SelectStrategyCardAction(card_id=cards[i])).ok
        i += 1

    # 1. action_turn Block 3: objective descriptions, empire_summary, compact activatable_systems (home last)
    st.active_player_idx = st.turn_order.index(FactionId.HACAN)
    d_act = eng.get_pending_decision()
    assert d_act is not None and d_act.kind == "action_turn"
    builder = ThreeBlockPromptBuilder(FactionId.HACAN, st)
    blocks_act = builder.build_blocks(st, d_act)
    assert '"empire_summary":' in blocks_act.dynamic_prompt
    assert '"desc":' in blocks_act.dynamic_prompt
    # Hacan's own adjacent slice must appear before 'home_hacan' (neighbours read from the generated map,
    # which changed when the 4p map started guaranteeing both wormhole types)
    from tibench.engine.state_machine import get_adjacent_systems

    nbrs = [s for s in get_adjacent_systems(st, "home_hacan", include_wormholes=True) if s != "18_mecatol"]
    idx_nbr = min((i for i in (blocks_act.dynamic_prompt.find(f"'{s}'") for s in nbrs) if i != -1), default=-1)
    idx_home = blocks_act.dynamic_prompt.find("'home_hacan'")
    assert idx_nbr != -1 and idx_home != -1 and idx_nbr < idx_home

    # 2. respond_transaction Block 3: exact partner TG/commodities & Arbiters flag
    st.players[FactionId.HACAN].trade_goods = 3
    st.players[FactionId.SOL].commodities = 2
    assert eng.step(
        FactionId.HACAN,
        ProposeTransactionAction(
            target_player=FactionId.SOL,
            offer=TradeBundle(trade_goods=1),
            request=TradeBundle(commodities=1),
        ),
    ).ok
    d_tx = eng.get_pending_decision()
    assert d_tx is not None and d_tx.kind == "respond_transaction"
    sol_builder = ThreeBlockPromptBuilder(FactionId.SOL, st)
    blocks_tx = sol_builder.build_blocks(st, d_tx)
    assert "partner_trade_goods" in blocks_tx.dynamic_prompt
    assert "action_cards allowed=True" in blocks_tx.dynamic_prompt

    # 3. agenda_debate & vote_agenda Block 3: include agenda description and 0-influence guard
    st.pending_transaction = None
    st.custodians_claimed = True
    st.phase = Phase.AGENDA
    st.agenda_remaining_in_phase = 1
    st.agenda_deck = ["mutiny"]
    eng._reveal_next_agenda()
    # Decline any reactive window opened on reveal (e.g. Quash, Imperial Rider) before the debate
    from tibench.engine.models import PlayReactiveAction

    while (d_r := eng.get_pending_decision()) is not None and d_r.kind == "play_reactive":
        assert eng.step(d_r.player_id, PlayReactiveAction(play=False)).ok
    d_deb = eng.get_pending_decision()
    assert d_deb is not None and d_deb.kind == "negotiation_window"
    deb_builder = ThreeBlockPromptBuilder(d_deb.player_id, st)
    blocks_deb = deb_builder.build_blocks(st, d_deb)
    assert "AGENDA DEBATE on [mutiny]" in blocks_deb.dynamic_prompt
    assert "BALANCES:" in blocks_deb.dynamic_prompt

    # Drain debate and check vote_agenda with 0 ready influence
    from tibench.engine import EndNegotiationAction

    while (d := eng.get_pending_decision()) is not None and d.kind == "negotiation_window":
        assert eng.step(d.player_id, EndNegotiationAction()).ok
    d_vote = eng.get_pending_decision()
    assert d_vote is not None and d_vote.kind == "vote_agenda"
    # Exhaust all voter's planets to test 0-influence guard
    for s in st.systems.values():
        for p in s.planets:
            if p.owner == d_vote.player_id:
                p.exhausted = True
    d_vote_0 = eng.get_pending_decision()
    assert d_vote_0 is not None
    v_builder = ThreeBlockPromptBuilder(d_vote_0.player_id, st)
    blocks_v0 = v_builder.build_blocks(st, d_vote_0)
    assert "Agenda [mutiny]:" in blocks_v0.dynamic_prompt
    assert "you CANNOT cast votes" in blocks_v0.dynamic_prompt


def test_strict_information_isolation_no_hidden_state_leaks() -> None:
    """Privacy invariant: NO rival secret objectives, unplayed action cards, or third-party private messages ever leak."""
    from tibench.engine import SendMessageAction

    eng = GameEngine.create("privacy_inv", seed=99, num_players=4)
    st = eng.state
    factions = list(st.players.keys())

    # Assign distinct, uniquely identifiable secret objectives & action cards per player
    secret_by_f = {
        FactionId.SOL: "spark_a_rebellion",
        FactionId.HACAN: "become_the_gatekeeper",
        FactionId.BARONY: "destroy_their_greatest_ship",
        FactionId.XXCHA: "occupy_the_seat_of_the_empire",
    }
    ac_by_f = {
        FactionId.SOL: "sabotage",
        FactionId.HACAN: "flank_speed",
        FactionId.BARONY: "cripple_defenses",
        FactionId.XXCHA: "public_disgrace",
    }
    for f in factions:
        st.players[f].secret_objectives = [secret_by_f[f]]
        st.players[f].action_cards = [ac_by_f[f]]

    builders = {f: ThreeBlockPromptBuilder(f, st) for f in factions}

    # Active strategy picker sends a private message to ONE partner with a secret phrase
    dec0 = eng.get_pending_decision()
    assert dec0 is not None
    sender = dec0.player_id
    recipient = next(f for f in factions if f != sender)
    outsiders = [f for f in factions if f not in (sender, recipient)]
    secret_phrase = "PRIVATE_CONSPIRACY_CODE_7741"

    r_msg = eng.step(
        sender,
        SendMessageAction(channel="private", recipients=[recipient], content=secret_phrase),
    )
    assert r_msg.ok
    for b in builders.values():
        b.observe_events(r_msg.events, st)

    dec_now = eng.get_pending_decision()
    assert dec_now is not None

    for viewer in factions:
        blocks = builders[viewer].build_blocks(st, dec_now)
        # Shared Block 2 must NEVER contain the private message or any secret objective / action card!
        assert secret_phrase not in blocks.semi_static_context
        for other_f in factions:
            assert secret_by_f[other_f] not in blocks.semi_static_context
            assert ac_by_f[other_f] not in blocks.semi_static_context

        # Block 3 may ONLY contain `viewer`'s own secrets/cards and private messages involving `viewer`
        assert secret_by_f[viewer] in blocks.dynamic_prompt
        assert ac_by_f[viewer] in blocks.dynamic_prompt
        for other_f in factions:
            if other_f == viewer:
                continue
            assert secret_by_f[other_f] not in blocks.dynamic_prompt, f"Leaked {other_f}'s secret to {viewer}!"
            assert ac_by_f[other_f] not in blocks.dynamic_prompt, f"Leaked {other_f}'s action card to {viewer}!"

        if viewer in outsiders:
            assert secret_phrase not in blocks.dynamic_prompt, f"Leaked private message to outsider {viewer}!"
        else:
            assert secret_phrase in blocks.dynamic_prompt, f"Participant {viewer} missing their own private message!"


def test_six_player_prompt_stays_under_6144_ctx_budget() -> None:
    """6-player 37-hex galaxy prompts MUST stay under ~4,600 text tokens (<=6,000 total with 15 tools) for 8GB VRAM."""
    from tibench.bots import RandomBot

    eng = GameEngine.create("budget_6p", seed=77, num_players=6, max_rounds=6, hash_events=False)
    bots = {f: (HeuristicBot(seed=770 + i) if i < 3 else RandomBot(seed=770 + i)) for i, f in enumerate(eng.state.players)}
    builders = {f: ThreeBlockPromptBuilder(f, eng.state) for f in eng.state.players}
    max_text_tokens = 0
    while eng.state.phase.value != "game_over":
        dec = eng.get_pending_decision()
        if dec is None:
            break
        b = builders[dec.player_id].build_blocks(eng.state, dec)
        tot = (len(b.static_system) + len(b.semi_static_context) + len(b.dynamic_prompt)) // 4
        max_text_tokens = max(max_text_tokens, tot)
        res = eng.step(dec.player_id, bots[dec.player_id].choose_action(eng.state, dec))
        assert res.ok
        for bl in builders.values():
            bl.observe_events(res.events, eng.state)

    assert max_text_tokens <= 4600, f"6P prompt text peaked at ~{max_text_tokens} tokens (too close to 6144 ctx with tools)!"


def test_pricing_and_tournament_cost_estimator() -> None:
    from tibench.harness import ModelPricing, estimate_tournament_cost, register_model_pricing

    register_model_pricing("custom-test-model", ModelPricing(1.0, 0.2, 1.0, 4.0))
    est = estimate_tournament_cost(
        models=["google:gemini-2.5-flash", "openai:gpt-4.1-mini", "ollama:qwen3:8b", "heuristic"],
        num_players=4,
        num_seeds=2,
        duplicate_bridge=True,
    )
    assert est.total_matches == 8
    assert est.total_est_cost_usd > 0
    assert est.total_est_cost_usd < est.total_uncached_cost_usd
    by_spec = {m.model_spec: m for m in est.per_model}
    assert by_spec["ollama:qwen3:8b"].est_cost_usd == 0.0
    assert by_spec["heuristic"].est_cost_usd == 0.0
    assert by_spec["google:gemini-2.5-flash"].cache_savings_pct >= 0.40
    assert "# Dry-Run Cost Estimate" in est.to_markdown()

    # Bare model names without provider prefix must resolve pricing identically (not fall back to $0 local_bot)
    bare_est = estimate_tournament_cost(
        models=["gemini-2.5-flash", "claude-haiku-4-5", "custom-test-model", "random"],
        num_players=4,
        num_seeds=1,
        duplicate_bridge=False,
    )
    bare_by = {m.model_spec: m for m in bare_est.per_model}
    assert bare_by["gemini-2.5-flash"].est_cost_usd > 0
    assert bare_by["claude-haiku-4-5"].est_cost_usd > 0
    assert bare_by["custom-test-model"].est_cost_usd > 0
    assert bare_by["random"].est_cost_usd == 0.0


def test_lookup_rule_and_objective_progress_in_prompt() -> None:
    from tibench.rules.rulebook import lookup_rule

    res = lookup_rule("bombardment")
    assert res["matches"] and "Planetary Shield" in res["matches"][0]["summary"]
    res_f = lookup_rule("jol_nar")
    assert res_f["matches"] and res_f["matches"][0]["id"] == "jol_nar"

    kind, payload, err = parse_tool_call("lookup_rule", {"query": "gravity_drive"}, "action_turn", aux_budget_remaining=2)
    assert err is None and kind == "lookup_rule" and payload == {"query": "gravity_drive"}

    eng = GameEngine.create("prog_check", seed=42, num_players=4)
    dec = eng.get_pending_decision()
    assert dec is not None
    b = ThreeBlockPromptBuilder(dec.player_id, eng.state).build_blocks(eng.state, dec)
    assert '"prog":' in b.dynamic_prompt
    assert '"table_live":' in b.dynamic_prompt


def test_lookup_rule_allowed_in_all_decisions() -> None:
    from tibench.harness.tools import ALLOWED_TOOLS_BY_DECISION

    for decision_kind in ALLOWED_TOOLS_BY_DECISION:
        assert "lookup_rule" in ALLOWED_TOOLS_BY_DECISION[decision_kind], decision_kind
        kind, payload, err = parse_tool_call(
            "lookup_rule",
            {"query": "trade"},
            decision_kind,
            aux_budget_remaining=1,
        )
        assert err is None, (decision_kind, err)
        assert kind == "lookup_rule" and payload == {"query": "trade"}

        _, _, err_exhausted = parse_tool_call(
            "lookup_rule",
            {"query": "trade"},
            decision_kind,
            aux_budget_remaining=0,
        )
        assert err_exhausted is not None and err_exhausted.error == "TURN_BUDGET_EXHAUSTED"





