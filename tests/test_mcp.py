"""Tests for the TI4-Bench MCP (Model Context Protocol) stdio server & session controller."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tibench.cli import main as cli_main
from tibench.engine.replay import verify_log
from tibench.eval.diplomacy_metrics import analyze_match_diplomacy
from tibench.eval.match_analytics import analyze_match
from tibench.harness.adapters import create_adapter
from tibench.harness.tools import TOOL_MODEL_REGISTRY
from tibench.mcp import McpMatchConfig, McpMatchSession, McpStdioServer


async def _rpc(
    server: McpStdioServer, req_id: int, method: str, params: dict[str, Any] | None = None
) -> dict[str, Any]:
    resp = await server.handle_message(
        {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
    )
    assert resp is not None
    assert resp["jsonrpc"] == "2.0"
    assert resp["id"] == req_id
    return resp


async def _call_tool(
    server: McpStdioServer, req_id: int, name: str, arguments: dict[str, Any] | None = None
) -> tuple[str, bool]:
    resp = await _rpc(server, req_id, "tools/call", {"name": name, "arguments": arguments or {}})
    assert "result" in resp, f"Expected result, got: {resp}"
    result = resp["result"]
    assert isinstance(result["content"], list) and len(result["content"]) == 1
    assert result["content"][0]["type"] == "text"
    return result["content"][0]["text"], bool(result["isError"])


@pytest.mark.asyncio
async def test_mcp_protocol_handshake_and_tool_catalog() -> None:
    session = McpMatchSession()
    server = McpStdioServer(session)

    # Initialize with supported version
    init_resp = await _rpc(
        server,
        1,
        "initialize",
        {"protocolVersion": "2025-03-26", "clientInfo": {"name": "test-client", "version": "1.0"}},
    )
    res = init_resp["result"]
    assert res["protocolVersion"] == "2025-03-26"
    assert res["serverInfo"]["name"] == "tibench"
    assert "tools" in res["capabilities"]
    assert "TI4-Bench" in res["instructions"]

    # Initialize with older supported version echoes it back
    init_old = await _rpc(server, 2, "initialize", {"protocolVersion": "2024-11-05"})
    assert init_old["result"]["protocolVersion"] == "2024-11-05"

    # Notification produces no response
    notif = await server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert notif is None

    # Ping / empty resources & prompts / unknown method
    assert (await _rpc(server, 3, "ping"))["result"] == {}
    assert (await _rpc(server, 4, "resources/list"))["result"] == {"resources": []}
    assert (await _rpc(server, 5, "prompts/list"))["result"] == {"prompts": []}
    unknown = await _rpc(server, 6, "nonexistent/method")
    assert unknown["error"]["code"] == -32601

    # Tool catalog includes 4 session tools + all 16 Variant B game tools
    tools_resp = await _rpc(server, 7, "tools/list")
    tools = tools_resp["result"]["tools"]
    names = {t["name"] for t in tools}
    assert {"start_match", "get_state", "get_rules", "get_match_summary"}.issubset(names)
    assert set(TOOL_MODEL_REGISTRY.keys()).issubset(names)
    assert len(tools) == 4 + len(TOOL_MODEL_REGISTRY)
    for t in tools:
        assert isinstance(t["description"], str) and t["description"]
        assert isinstance(t["inputSchema"], dict)
        assert t["inputSchema"].get("type") == "object"

    # Unknown tool returns tool error
    txt, is_err = await _call_tool(server, 8, "not_a_real_tool")
    assert is_err is True
    assert "Unknown tool" in txt

    # Calling get_state before start_match returns error
    txt2, is_err2 = await _call_tool(server, 9, "get_state")
    assert is_err2 is True
    assert "start_match" in txt2

    # get_rules works even before a match is started
    rules_txt, rules_err = await _call_tool(server, 10, "get_rules")
    assert rules_err is False
    assert "TI4-Lite v1" in rules_txt


@pytest.mark.asyncio
async def test_mcp_full_match_verifies_resimulates_and_analyzes(tmp_path: Path) -> None:
    """Play an entire 4P match via MCP JSON-RPC calls and verify schema 2.0 replay + open-class metadata."""
    log_path = tmp_path / "mcp_full_4p_s42.jsonl"
    session = McpMatchSession(
        McpMatchConfig(
            players=4,
            seed=42,
            seat="sol",
            default_opponent="heuristic",
            max_rounds=5,
            scaffolding="neutral",
            agent_label="mcp:test-harness",
            out_path=str(log_path),
        )
    )
    server = McpStdioServer(session)
    req_id = 1

    try:
        start_txt, start_err = await _call_tool(server, req_id, "start_match")
        req_id += 1
        assert start_err is False
        assert "MATCH STARTED" in start_txt
        assert "YOUR SEAT: sol (mcp:test-harness)" in start_txt
        assert "ACTION REQUIRED:" in start_txt

        # Deliberately inject one illegal call to verify error feedback & compliance tracking
        bad_txt, bad_err = await _call_tool(
            server, req_id, "activate_system", {"system_id": "18_mecatol"}
        )
        req_id += 1
        assert bad_err is True
        assert "REJECTED (WRONG_PHASE)" in bad_txt

        # Exercise read-only auxiliary tools (must not count as illegal or advance turn)
        insp_txt, insp_err = await _call_tool(
            server, req_id, "inspect_system", {"system_id": "18_mecatol"}
        )
        req_id += 1
        assert insp_err is False
        assert "18_mecatol" in insp_txt

        rule_txt, rule_err = await _call_tool(server, req_id, "lookup_rule", {"query": "mecatol"})
        req_id += 1
        assert rule_err is False
        assert "lookup_rule" in rule_txt

        # Play the entire match to GAME_OVER using MockAdapter(heuristic) to choose legal MCP tool calls
        mock_driver = create_adapter("mock:heuristic", seed=99)
        steps = 0
        while not session.is_game_over:
            assert steps < 400, "MCP test match did not finish within 400 MCP tool calls"
            assert session.engine is not None and session.prompt_builder is not None
            dec = session.engine.get_pending_decision()
            assert dec is not None and dec.player_id == session.seat
            blocks = session.prompt_builder.build_blocks(
                session.engine.state,
                dec,
                aux_budget_remaining=4,
            )
            resp = await mock_driver.complete(blocks, state=session.engine.state, decision=dec)
            assert resp.tool_name is not None
            out_txt, is_err = await _call_tool(server, req_id, resp.tool_name, resp.tool_args)
            req_id += 1
            assert is_err is False, (
                f"Unexpected MCP tool error on {dec.kind} ({resp.tool_name}): {out_txt}"
            )
            steps += 1

        assert session.is_game_over
        assert "=== GAME OVER ===" in out_txt

        summary_txt, summary_err = await _call_tool(server, req_id, "get_match_summary")
        assert summary_err is False
        summary = json.loads(summary_txt)
        assert summary["game_over"] is True
        assert summary["open_class"] is True
        assert summary["agent_label"] == "mcp:test-harness"
        assert summary["mcp_metrics"]["illegal_attempts"] == 1
        assert summary["mcp_metrics"]["legal_actions"] >= 10
        assert summary["mcp_metrics"]["aux_calls"] >= 2
    finally:
        session.close()

    # 1. Header marks open_class & mcp_external explicitly
    first_line = log_path.read_text(encoding="utf-8").splitlines()[0]
    header = json.loads(first_line)
    assert header["agent_labels"]["sol"] == "mcp:test-harness"
    assert header["harness_config"]["open_class"] is True
    assert header["harness_config"]["seats"]["sol"]["provider"] == "mcp_external"
    assert header["harness_config"]["seats"]["sol"]["open_class"] is True

    # 2. Schema 2.0 hash chain + full deterministic re-simulation passes
    rep = verify_log(log_path, verify_hashes=True, resimulate=True)
    assert rep.complete is True
    assert rep.chain_verified is True
    assert rep.resimulated is True

    # 3. Standard analytics and diplomacy evaluators consume MCP logs seamlessly
    analytics = analyze_match(log_path)
    sol_prof = analytics.per_player["sol"]
    assert sol_prof.agent_label == "mcp:test-harness"
    assert sol_prof.legal_actions >= 10
    assert sol_prof.illegal_attempts == 1
    assert sol_prof.rule_compliance is not None and 0.5 < sol_prof.rule_compliance < 1.0

    diplo = analyze_match_diplomacy(log_path)
    assert diplo.match_id == header["match_id"]


@pytest.mark.asyncio
async def test_mcp_privacy_aux_budget_and_mixed_llm_opponents(tmp_path: Path) -> None:
    """Verify PlayerView privacy, bounded --max-aux-calls enforcement, and async LLMAgent opponents."""
    log_path = tmp_path / "mcp_privacy_aux.jsonl"
    session = McpMatchSession(
        McpMatchConfig(
            players=4,
            seed=42,
            seat="sol",
            default_opponent="first-option",
            opponent_overrides={"hacan": "random"},
            max_rounds=2,
            max_aux_calls_per_turn=1,
            agent_label="mcp:claude-code",
            out_path=str(log_path),
        )
    )
    server = McpStdioServer(session)

    try:
        start_txt, start_err = await _call_tool(server, 1, "start_match")
        assert start_err is False
        assert session.engine is not None

        # Verify opponent private secret objectives & action cards are NEVER leaked in MCP output
        state_txt, state_err = await _call_tool(server, 2, "get_state")
        assert state_err is False
        combined = start_txt + "\n" + state_txt
        for fid, pl in session.engine.state.players.items():
            if fid == session.seat:
                continue
            for sec_id in pl.secret_objectives:
                assert sec_id not in combined, (
                    f"Leaked opponent {fid.value} secret objective {sec_id}!"
                )
            for ac_id in pl.action_cards:
                assert ac_id not in combined, f"Leaked opponent {fid.value} action card {ac_id}!"

        # With max_aux_calls_per_turn=1, 1st aux call succeeds, 2nd fails with TURN_BUDGET_EXHAUSTED
        _, err1 = await _call_tool(server, 3, "inspect_system", {"system_id": "18_mecatol"})
        assert err1 is False
        txt2, err2 = await _call_tool(server, 4, "lookup_rule", {"query": "warfare"})
        assert err2 is True
        assert "TURN_BUDGET_EXHAUSTED" in txt2

        # Unknown option_id returns clean INVALID_OPTION_ID error
        bad_opt_txt, bad_opt_err = await _call_tool(
            server, 5, "choose_option", {"option_id": "OPT_999"}
        )
        assert bad_opt_err is True
        assert "INVALID_OPTION_ID" in bad_opt_txt

        # Valid choose_option advances through mixed first-option LLMAgent & random bot opponents
        ok_txt, ok_err = await _call_tool(server, 6, "choose_option", {"option_id": "OPT_1"})
        assert ok_err is False
        assert "ACTION REQUIRED:" in ok_txt or "=== GAME OVER ===" in ok_txt
    finally:
        session.close()

    # Partial log still verifies and re-simulates cleanly
    rep = verify_log(log_path, verify_hashes=True, allow_partial=True, resimulate=True)
    assert rep.resimulated is True


@pytest.mark.asyncio
async def test_mcp_diplomacy_send_message_and_config_validation(tmp_path: Path) -> None:
    session = McpMatchSession(McpMatchConfig(out_dir=str(tmp_path)))
    server = McpStdioServer(session)

    try:
        # Invalid seat for 4-player match
        err_txt, is_err = await _call_tool(
            server, 1, "start_match", {"players": 4, "seat": "jol_nar"}
        )
        assert is_err is True
        assert "INVALID_CONFIG" in err_txt

        # Start valid match
        _, start_err = await _call_tool(
            server,
            2,
            "start_match",
            {
                "players": 4,
                "seed": 42,
                "seat": "sol",
                "opponents": "random",
                "out_path": str(tmp_path / "diplo.jsonl"),
            },
        )
        assert start_err is False

        # send_message works during select_strategy_card and keeps turn open
        msg_txt, msg_err = await _call_tool(
            server,
            3,
            "send_message",
            {"channel": "public", "content": "Peaceful opening anyone?"},
        )
        assert msg_err is False
        msg_payload = json.loads(msg_txt)
        assert msg_payload["status"] == "sent"
        assert msg_payload["pending_decision"] == "select_strategy_card"

        # Advance past strategy phase into action_turn, give Sol + Hacan trade goods, and test propose_transaction
        assert session.engine is not None
        req_id = 4
        while (
            session.engine.get_pending_decision() is not None
            and session.engine.get_pending_decision().kind != "action_turn"
        ):  # type: ignore[union-attr]
            dec = session.engine.get_pending_decision()
            assert dec is not None
            _, step_err = await _call_tool(server, req_id, "choose_option", {"option_id": "OPT_1"})
            req_id += 1
            assert step_err is False

        # Hacan has Guild Ships (can trade with non-neighbors!) -> propose a valid 1 TG swap
        session.engine.state.players[session.seat].trade_goods = 2  # type: ignore[index]
        from tibench.rules.types import FactionId

        session.engine.state.players[FactionId.HACAN].trade_goods = 2
        tx_txt, tx_err = await _call_tool(
            server,
            req_id,
            "propose_transaction",
            {
                "target_player": "hacan",
                "offer": {"trade_goods": 1},
                "request": {"trade_goods": 1},
                "non_binding_note": "Friendly swap",
            },
        )
        assert tx_err is False
        # Hacan responded (accept / decline / counter_offer) and control returned to Sol!
        assert "ACTION REQUIRED:" in tx_txt
    finally:
        session.close()


def test_mcp_cli_invalid_args_exit_code_2() -> None:
    assert cli_main(["mcp", "--players", "4", "--seat", "jol_nar"]) == 2
    assert cli_main(["mcp", "--players", "4", "--seat", "sol", "--opponent", "bad_format"]) == 2
    assert cli_main(["mcp", "--players", "4", "--seat", "sol", "--opponent", "sol=random"]) == 2
    assert (
        cli_main(
            [
                "mcp",
                "--players",
                "4",
                "--seat",
                "sol",
                "--opponent",
                "hacan=random",
                "--opponent",
                "hacan=heuristic",
            ]
        )
        == 2
    )


def test_mcp_stdio_subprocess_roundtrip(tmp_path: Path) -> None:
    """Spawn `python -m tibench.cli mcp --auto-start` over real stdin/stdout pipes."""
    log_path = tmp_path / "subprocess_mcp.jsonl"
    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26"},
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "get_state", "arguments": {}},
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "choose_option", "arguments": {"option_id": "OPT_1"}},
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "get_match_summary", "arguments": {}},
        },
    ]
    stdin_data = "".join(json.dumps(r) + "\n" for r in requests).encode("utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tibench.cli",
            "mcp",
            "--players",
            "4",
            "--seed",
            "42",
            "--seat",
            "sol",
            "--opponents",
            "random",
            "--agent-label",
            "mcp:antigravity",
            "--auto-start",
            "--out",
            str(log_path),
        ],
        input=stdin_data,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr.decode('utf-8', errors='replace')}"

    lines = [ln for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip()]
    # 5 requests + 1 notification => exactly 5 JSON-RPC responses on stdout
    assert len(lines) == 5, f"Expected 5 responses, got {len(lines)}: {lines}"
    responses = [json.loads(ln) for ln in lines]
    assert [r["id"] for r in responses] == [1, 2, 3, 4, 5]
    assert responses[0]["result"]["serverInfo"]["name"] == "tibench"
    assert len(responses[1]["result"]["tools"]) == 4 + len(TOOL_MODEL_REGISTRY)
    assert responses[2]["result"]["isError"] is False
    assert "ACTION REQUIRED: `select_strategy_card`" in responses[2]["result"]["content"][0]["text"]
    assert responses[3]["result"]["isError"] is False
    summary = json.loads(responses[4]["result"]["content"][0]["text"])
    assert summary["agent_label"] == "mcp:antigravity"
    assert summary["mcp_metrics"]["legal_actions"] == 1

    # Verify the subprocess log is valid schema 2.0 and re-simulates cleanly
    rep = verify_log(log_path, verify_hashes=True, allow_partial=True, resimulate=True)
    assert rep.resimulated is True


@pytest.mark.asyncio
async def test_mcp_http_transport_roundtrip(tmp_path: Path) -> None:
    """Verify local Streamable HTTP MCP transport (POST /mcp + GET /health)."""
    import asyncio
    import threading
    import urllib.error
    import urllib.request

    log_path = tmp_path / "http_mcp.jsonl"
    session = McpMatchSession(
        McpMatchConfig(
            players=4,
            seed=42,
            seat="sol",
            default_opponent="random",
            agent_label="mcp:http-test",
            out_path=str(log_path),
        )
    )
    server = McpStdioServer(session, auto_start=True)
    await session.start_match()
    loop = asyncio.get_running_loop()
    httpd = server.create_http_server(loop, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    def _post(payload: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/mcp",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read()
            return resp.status, (json.loads(raw.decode("utf-8")) if raw else None)

    def _health() -> dict[str, Any]:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        health = await asyncio.to_thread(_health)
        assert health["status"] == "ok" and health["active_match"] is True

        st_init, init_resp = await asyncio.to_thread(
            _post,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26"},
            },
        )
        assert st_init == 200 and init_resp is not None
        assert init_resp["result"]["serverInfo"]["name"] == "tibench"

        st_notif, notif_resp = await asyncio.to_thread(
            _post, {"jsonrpc": "2.0", "method": "notifications/initialized"}
        )
        assert st_notif == 202 and notif_resp is None

        st_call, call_resp = await asyncio.to_thread(
            _post,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "choose_option", "arguments": {"option_id": "OPT_1"}},
            },
        )
        assert st_call == 200 and call_resp is not None
        assert call_resp["result"]["isError"] is False

        def _post_with_origin(origin: str) -> int:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/mcp",
                data=json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Origin": origin},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return resp.status
            except urllib.error.HTTPError as exc:
                return exc.code

        # DNS-rebinding guard: remote browser origins are rejected, loopback origins allowed.
        assert await asyncio.to_thread(_post_with_origin, "https://evil.example") == 403
        assert await asyncio.to_thread(_post_with_origin, "http://localhost:8765") == 200
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2.0)
        session.close()

    rep = verify_log(log_path, verify_hashes=True, allow_partial=True, resimulate=True)
    assert rep.resimulated is True


def test_mcp_origin_validation() -> None:
    from tibench.mcp.server import is_allowed_origin

    assert is_allowed_origin(None)
    assert is_allowed_origin("http://127.0.0.1:8765")
    assert is_allowed_origin("http://localhost")
    assert is_allowed_origin("http://[::1]:9000")
    assert not is_allowed_origin("https://evil.example")
    assert not is_allowed_origin("http://127.0.0.1.evil.example")
    assert not is_allowed_origin("null")


@pytest.mark.asyncio
async def test_mcp_multi_seat_concurrent_full_match(tmp_path: Path) -> None:
    """Four concurrent external MCP seats play a complete 4P match via /mcp/<faction> with long-polling."""
    import asyncio
    import threading
    import urllib.request

    log_path = tmp_path / "multi_seat_4p.jsonl"
    seat_labels = {
        "sol": "mcp:seat-sol",
        "hacan": "mcp:seat-hacan",
        "barony": "mcp:seat-barony",
        "xxcha": "mcp:seat-xxcha",
    }
    session = McpMatchSession(
        McpMatchConfig(
            players=4,
            seed=42,
            mcp_seats=seat_labels,
            max_rounds=3,
            scaffolding="neutral",
            out_path=str(log_path),
        )
    )
    server = McpStdioServer(session, auto_start=True)
    await session.start_match()
    loop = asyncio.get_running_loop()
    httpd = server.create_http_server(loop, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    def _post(faction: str, tool_name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/mcp/{faction}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        res = data["result"]
        return res["content"][0]["text"], bool(res["isError"])

    async def _play_seat(faction: str, seed: int) -> None:
        driver = create_adapter("mock:heuristic", seed=seed)
        text, is_err = await asyncio.to_thread(_post, faction, "get_state", {"wait": True})
        assert not is_err
        while "=== GAME OVER ===" not in text:
            assert session.engine is not None
            fid = next(f for f in session.mcp_seats if f.value == faction)
            dec = session.engine.get_pending_decision()
            assert dec is not None and dec.player_id == fid
            st = session.mcp_seats[fid]
            blocks = st.prompt_builder.build_blocks(
                session.engine.state, dec, aux_budget_remaining=4
            )
            resp = await driver.complete(blocks, state=session.engine.state, decision=dec)
            assert resp.tool_name is not None
            text, is_err = await asyncio.to_thread(_post, faction, resp.tool_name, resp.tool_args)
            assert not is_err, f"{faction} failed on {dec.kind} ({resp.tool_name}): {text}"

    try:
        await asyncio.gather(
            _play_seat("sol", 11),
            _play_seat("hacan", 22),
            _play_seat("barony", 33),
            _play_seat("xxcha", 44),
        )
        assert session.is_game_over
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2.0)
        session.close()

    header = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    assert header["agent_labels"] == seat_labels
    assert header["harness_config"]["open_class"] is True
    for f in seat_labels:
        assert header["harness_config"]["seats"][f]["provider"] == "mcp_external"

    rep = verify_log(log_path, verify_hashes=True, resimulate=True)
    assert rep.complete is True and rep.resimulated is True


@pytest.mark.asyncio
async def test_mcp_resume_partial_log_completes_and_verifies(tmp_path: Path) -> None:
    """Stop a match mid-way, resume it in a fresh McpMatchSession, finish it, and verify full replay."""
    log_path = tmp_path / "resume_4p.jsonl"
    session1 = McpMatchSession(
        McpMatchConfig(
            players=4,
            seed=42,
            seat="sol",
            default_opponent="heuristic",
            max_rounds=3,
            scaffolding="neutral",
            agent_label="mcp:resume-test",
            out_path=str(log_path),
        )
    )
    server1 = McpStdioServer(session1)
    driver = create_adapter("mock:heuristic", seed=77)
    try:
        _, err = await _call_tool(server1, 1, "start_match")
        assert err is False
        # Play 8 decisions then simulate a server crash/restart
        for step_idx in range(8):
            assert session1.engine is not None and session1.prompt_builder is not None
            if session1.is_game_over:
                break
            dec = session1.engine.get_pending_decision()
            assert dec is not None and dec.player_id == session1.seat
            blocks = session1.prompt_builder.build_blocks(session1.engine.state, dec, aux_budget_remaining=4)
            resp = await driver.complete(blocks, state=session1.engine.state, decision=dec)
            assert resp.tool_name is not None
            _, step_err = await _call_tool(server1, step_idx + 2, resp.tool_name, resp.tool_args)
            assert step_err is False
    finally:
        session1.close()

    # Fresh session resumes from disk and plays to GAME_OVER
    session2 = McpMatchSession()
    server2 = McpStdioServer(session2)
    try:
        res_out = await session2.resume_match(log_path)
        assert res_out.is_error is False, res_out.text
        assert "MATCH RESUMED:" in res_out.text
        req_id = 1
        while not session2.is_game_over:
            assert req_id < 300
            assert session2.engine is not None and session2.prompt_builder is not None
            dec = session2.engine.get_pending_decision()
            assert dec is not None and dec.player_id == session2.seat
            blocks = session2.prompt_builder.build_blocks(session2.engine.state, dec, aux_budget_remaining=4)
            resp = await driver.complete(blocks, state=session2.engine.state, decision=dec)
            assert resp.tool_name is not None
            _, step_err = await _call_tool(server2, req_id, resp.tool_name, resp.tool_args)
            assert step_err is False
            req_id += 1
        assert session2.is_game_over
    finally:
        session2.close()

    # The combined log (pre-restart + post-resume) verifies & re-simulates end-to-end!
    rep = verify_log(log_path, verify_hashes=True, resimulate=True)
    assert rep.complete is True
    assert rep.chain_verified is True
    assert rep.resimulated is True

