"""MCP (Model Context Protocol) server and session controller for external agent harnesses.

Allows external harnesses such as Claude Code or Antigravity to play TI4-Bench matches in
open-class mode while preserving authoritative engine validation, asymmetric PlayerView privacy,
and schema 2.0 event-sourced .jsonl logs (verifiable with ``verify-replay --resimulate``).
"""

from tibench.mcp.server import McpStdioServer, build_mcp_tools
from tibench.mcp.session import McpMatchConfig, McpMatchSession, ToolCallOutcome

__all__ = [
    "McpMatchConfig",
    "McpMatchSession",
    "McpStdioServer",
    "ToolCallOutcome",
    "build_mcp_tools",
]
