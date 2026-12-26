"""Zero-dependency MCP (Model Context Protocol) JSON-RPC 2.0 stdio server for TI4-Bench."""

from __future__ import annotations

import asyncio
import http.server
import json
import sys
import threading
from typing import Any, BinaryIO

from tibench.harness.tools import TOOL_MODEL_REGISTRY, get_game_tool_specs
from tibench.mcp.session import McpMatchSession, ToolCallOutcome

SERVER_NAME = "tibench"
SERVER_VERSION = "0.1.0"
DEFAULT_PROTOCOL_VERSION = "2025-03-26"
SUPPORTED_PROTOCOL_VERSIONS = frozenset(
    {
        "2024-11-05",
        "2025-03-26",
        "2025-06-18",
        "2025-11-25",
    }
)

SERVER_INSTRUCTIONS = (
    "You are connected to TI4-Bench (TI4-Lite v1) in open-class MCP mode. "
    "Call `get_state` if a match was auto-started, or `start_match` to begin a new match. "
    "On each turn, inspect the ACTION REQUIRED line and call one of the allowed game tools "
    "(e.g., `choose_option`, `activate_system`, `move_ships`, `commit_ground_forces`, "
    "`produce_units`, `play_strategy_card`, `play_component`, `assign_combat_hits`, "
    "`redistribute_tokens`, `vote_agenda`, `respond_transaction`, or `pass_turn`). "
    "After every terminal action, opponent turns advance automatically and the response returns "
    "the new events plus your next pending decision until GAME_OVER."
)

_SESSION_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "start_match",
        "description": (
            "Start (or restart) a TI4-Lite v1 match with you seated as the MCP player against bots or LLMs. "
            "Returns match metadata, the compact rules reference, the starting map, and your first decision."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "players": {
                    "type": "integer",
                    "enum": [4, 6],
                    "description": "Number of players (4 or 6). Defaults to server CLI config.",
                },
                "seed": {
                    "type": "integer",
                    "description": "Deterministic galaxy/deck/dice seed. Defaults to server CLI config.",
                },
                "seat": {
                    "type": "string",
                    "enum": ["sol", "hacan", "barony", "jol_nar", "sardakk", "xxcha"],
                    "description": "Faction you will play (must be seated for the chosen player count).",
                },
                "opponents": {
                    "type": "string",
                    "description": "Default opponent spec: heuristic, random, first-option, mock:heuristic, ollama:<model>, etc.",
                },
                "seat_overrides": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": 'Optional per-opponent faction overrides, e.g. {"hacan": "random"}.',
                },
                "max_rounds": {
                    "type": "integer",
                    "description": "Maximum rounds (default 9).",
                },
                "ruleset": {
                    "type": "string",
                    "enum": ["lite-1", "lite-2"],
                    "description": "Closed ruleset preset (default lite-1).",
                },
                "scaffolding": {
                    "type": "string",
                    "enum": ["neutral", "assisted"],
                    "description": "Option ordering & prompt hints mode (default neutral).",
                },
                "max_aux_calls": {
                    "type": ["integer", "null"],
                    "description": "Optional per-turn aux budget (omit or null for unlimited read-only inspect/lookup).",
                },
                "agent_label": {
                    "type": "string",
                    "description": "Label recorded in the .jsonl log header (e.g. mcp:claude-code, mcp:antigravity).",
                },
                "match_id": {
                    "type": "string",
                    "description": "Optional explicit match_id.",
                },
                "out_path": {
                    "type": "string",
                    "description": "Optional explicit output .jsonl path.",
                },
            },
        },
    },
    {
        "name": "get_state",
        "description": (
            "Return the full current round map, round events, live table standings, your private faction state, "
            "and the current pending decision + legal options."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_rules": {
                    "type": "boolean",
                    "description": "If true, prepend the compact TI4-Lite v1 rules reference.",
                },
                "wait": {
                    "type": "boolean",
                    "description": "In multi-seat matches, block until it is your turn or GAME_OVER (avoids polling).",
                },
                "wait_timeout": {
                    "type": "number",
                    "description": "Optional max seconds to wait when wait=true.",
                },
            },
        },
    },
    {
        "name": "get_rules",
        "description": "Return the compact TI4-Lite v1 rules, unit stats, strategy cards, and notation reference.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "get_match_summary",
        "description": "Return JSON summary of the current match (round, phase, VPs, MCP metrics, log path).",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
]


def build_mcp_tools() -> list[dict[str, Any]]:
    """Build the full MCP `tools/list` catalog: 4 session tools + all 16 Variant B game tools."""
    tools = list(_SESSION_TOOL_SPECS)
    for spec in get_game_tool_specs():
        tools.append(
            {
                "name": spec.name,
                "description": spec.description,
                "inputSchema": spec.parameters,
            }
        )
    return tools


_LOCAL_ORIGIN_HOSTS = frozenset({"localhost", "127.0.0.1", "[::1]", "::1"})


def is_allowed_origin(origin: str | None) -> bool:
    """Allow requests without an Origin header (CLI/agent clients) or from a loopback origin only.

    MCP Streamable HTTP servers must validate ``Origin`` to prevent DNS-rebinding attacks where a
    remote web page drives a local server through the user's browser.
    """
    if origin is None:
        return True
    from urllib.parse import urlsplit

    try:
        host = urlsplit(origin.strip()).hostname
    except ValueError:
        return False
    if host is None:
        return False
    return host.lower() in _LOCAL_ORIGIN_HOSTS


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


class McpStdioServer:
    """MCP JSON-RPC 2.0 server dispatching tool calls onto a :class:`McpMatchSession`."""

    def __init__(
        self,
        session: McpMatchSession,
        *,
        auto_start: bool = False,
        resume_log: str | None = None,
    ) -> None:
        self.session = session
        self.auto_start = auto_start
        self.resume_log = resume_log
        self._tools = build_mcp_tools()
        self._initialized = False

    async def handle_message(
        self, message: Any, *, seat_id: str | None = None
    ) -> dict[str, Any] | None:
        """Process one decoded JSON-RPC 2.0 message; return response dict or None for notifications."""
        if not isinstance(message, dict):
            return _jsonrpc_error(None, -32600, "Invalid Request: expected JSON object.")

        req_id = message.get("id")
        is_notification = "id" not in message
        method = message.get("method")
        if not isinstance(method, str):
            if is_notification:
                return None
            return _jsonrpc_error(req_id, -32600, "Invalid Request: missing string 'method'.")

        params = message.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            if is_notification:
                return None
            return _jsonrpc_error(req_id, -32602, "Invalid params: expected JSON object.")

        # Notifications (no id -> never emit a response)
        if is_notification:
            if method == "notifications/initialized":
                self._initialized = True
            return None

        if method == "initialize":
            client_version = params.get("protocolVersion")
            proto = (
                client_version
                if isinstance(client_version, str) and client_version in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                    "instructions": SERVER_INSTRUCTIONS,
                },
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": self._tools})

        if method == "resources/list":
            return _jsonrpc_result(req_id, {"resources": []})

        if method == "prompts/list":
            return _jsonrpc_result(req_id, {"prompts": []})

        if method == "tools/call":
            return await self._handle_tool_call(req_id, params, seat_id=seat_id)

        return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")

    async def _handle_tool_call(
        self,
        req_id: Any,
        params: dict[str, Any],
        *,
        seat_id: str | None = None,
    ) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name:
            return _jsonrpc_error(
                req_id, -32602, "Invalid params: 'name' must be a non-empty string."
            )
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return _jsonrpc_error(
                req_id, -32602, "Invalid params: 'arguments' must be a JSON object."
            )

        try:
            outcome = await self._dispatch_tool(name, arguments, seat_id=seat_id)
        except Exception as exc:
            outcome = ToolCallOutcome(
                f"INTERNAL_ERROR ({type(exc).__name__}): {exc}",
                is_error=True,
            )

        return _jsonrpc_result(
            req_id,
            {
                "content": [{"type": "text", "text": outcome.text}],
                "isError": outcome.is_error,
            },
        )

    async def _dispatch_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        seat_id: str | None = None,
    ) -> ToolCallOutcome:
        if name == "start_match":
            return await self.session.start_match(arguments, seat_id=seat_id)
        if name == "get_state":
            raw_to = arguments.get("wait_timeout")
            wait_timeout = float(raw_to) if raw_to is not None else None
            return await self.session.get_state(
                include_rules=bool(arguments.get("include_rules", False)),
                wait=bool(arguments.get("wait", False)),
                wait_timeout=wait_timeout,
                seat_id=seat_id,
            )
        if name == "get_rules":
            return self.session.get_rules(seat_id=seat_id)
        if name == "get_match_summary":
            return self.session.get_match_summary(seat_id=seat_id)
        if name in TOOL_MODEL_REGISTRY:
            return await self.session.call_game_tool(name, arguments, seat_id=seat_id)
        return ToolCallOutcome(
            f"Unknown tool '{name}'. Call tools/list to see available tools.",
            is_error=True,
        )

    async def run_stdio(
        self,
        *,
        stdin: BinaryIO | None = None,
        stdout: BinaryIO | None = None,
    ) -> None:
        """Serve newline-delimited JSON-RPC 2.0 messages over stdio until EOF."""
        in_stream = stdin if stdin is not None else sys.stdin.buffer
        out_stream = stdout if stdout is not None else sys.stdout.buffer

        try:
            if self.resume_log and not self.session.is_active:
                res = await self.session.resume_match(self.resume_log)
                if res.is_error:
                    print(f"ERROR resuming MCP match: {res.text}", file=sys.stderr, flush=True)
                    raise RuntimeError(res.text)
                print(res.text, file=sys.stderr, flush=True)
            elif self.auto_start and not self.session.is_active:
                res = await self.session.start_match()
                if res.is_error:
                    print(f"ERROR auto-starting MCP match: {res.text}", file=sys.stderr, flush=True)
                    raise RuntimeError(res.text)

            while True:
                raw_line = await asyncio.to_thread(in_stream.readline)
                if not raw_line:
                    break
                text = raw_line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    msg = json.loads(text)
                except ValueError as exc:
                    resp = _jsonrpc_error(None, -32700, f"Parse error: {exc}")
                else:
                    resp = await self.handle_message(msg)
                if resp is not None:
                    wire = (
                        json.dumps(resp, ensure_ascii=False, separators=(",", ":")) + "\n"
                    ).encode("utf-8")
                    out_stream.write(wire)
                    out_stream.flush()
        finally:
            self.session.close()

    async def handle_message_locked(
        self,
        message: Any,
        *,
        seat_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Concurrent-safe entry point for HTTP transport (session synchronizes via asyncio.Condition)."""
        return await self.handle_message(message, seat_id=seat_id)

    def create_http_server(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        host: str = "127.0.0.1",
        port: int = 8766,
    ) -> http.server.ThreadingHTTPServer:
        """Create a Streamable HTTP JSON-RPC 2.0 server bound to `host:port` (POST /mcp or POST /mcp/<faction>)."""
        mcp_server = self

        class _McpHTTPHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                # Keep logs off stdout; suppress routine access logs.
                return

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
                    "utf-8"
                )
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path == "/health":
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "server": SERVER_NAME,
                            "version": SERVER_VERSION,
                            **mcp_server.session.health_snapshot(),
                        },
                    )
                    return
                self.send_error(404)

            def do_POST(self) -> None:
                if not is_allowed_origin(self.headers.get("Origin")):
                    self._send_json(
                        403, _jsonrpc_error(None, -32600, "Forbidden: non-local Origin.")
                    )
                    return
                path = self.path.split("?", 1)[0].rstrip("/") or "/"
                seat_id: str | None = None
                if path in ("/mcp", "/"):
                    seat_id = None
                elif path.startswith("/mcp/"):
                    rest = path[len("/mcp/") :]
                    if not rest or "/" in rest:
                        self.send_error(404)
                        return
                    seat_id = rest
                else:
                    self.send_error(404)
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(
                        400, _jsonrpc_error(None, -32700, "Invalid Content-Length header.")
                    )
                    return
                raw = self.rfile.read(max(0, length))
                try:
                    msg = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError) as exc:
                    self._send_json(400, _jsonrpc_error(None, -32700, f"Parse error: {exc}"))
                    return
                fut = asyncio.run_coroutine_threadsafe(
                    mcp_server.handle_message_locked(msg, seat_id=seat_id),
                    loop,
                )
                resp = fut.result()
                if resp is None:
                    self.send_response(202)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self._send_json(200, resp)

        return http.server.ThreadingHTTPServer((host, port), _McpHTTPHandler)

    async def run_http(self, *, host: str = "127.0.0.1", port: int = 8766) -> None:
        """Serve MCP JSON-RPC 2.0 over local HTTP (POST /mcp) until interrupted."""
        loop = asyncio.get_running_loop()
        httpd: http.server.ThreadingHTTPServer | None = None
        thread: threading.Thread | None = None
        try:
            if self.resume_log and not self.session.is_active:
                res = await self.session.resume_match(self.resume_log)
                if res.is_error:
                    print(f"ERROR resuming MCP match: {res.text}", file=sys.stderr, flush=True)
                    raise RuntimeError(res.text)
                print(res.text, file=sys.stderr, flush=True)
            elif self.auto_start and not self.session.is_active:
                res = await self.session.start_match()
                if res.is_error:
                    print(f"ERROR auto-starting MCP match: {res.text}", file=sys.stderr, flush=True)
                    raise RuntimeError(res.text)

            httpd = self.create_http_server(loop, host=host, port=port)
            actual_port = httpd.server_address[1]
            print(
                f"TI4-Bench MCP HTTP server listening at http://{host}:{actual_port}/mcp",
                file=sys.stderr,
                flush=True,
            )
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            while thread.is_alive():
                await asyncio.sleep(0.25)
        finally:
            if httpd is not None:
                httpd.shutdown()
                httpd.server_close()
            if thread is not None:
                thread.join(timeout=2.0)
            self.session.close()
