"""Small shims so the same code runs on the MCP Python SDK 1.x and 2.x.

2.x renamed FastMCP to MCPServer, switched result fields to snake_case and takes
timeouts as float seconds instead of timedelta.
"""
from __future__ import annotations

import datetime
from typing import Any

try:  # SDK 2.x
    from mcp.server.mcpserver import MCPServer as _Server

    MCP_V2 = True
except ImportError:  # SDK 1.x
    from mcp.server.fastmcp import FastMCP as _Server

    MCP_V2 = False


def make_server(name: str, instructions: str):
    return _Server(name, instructions=instructions)


def timeout_value(seconds: float) -> Any:
    return float(seconds) if MCP_V2 else datetime.timedelta(seconds=float(seconds))


def result_is_error(result: Any) -> bool:
    return bool(getattr(result, "is_error", None) or getattr(result, "isError", None))


def result_text(result: Any) -> str:
    """All text content of a tool result, joined."""
    parts = []
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            parts.append(text)
    return "\n".join(parts)


def tool_schema(tool: Any) -> dict:
    """Input JSON schema of a listed tool (attribute name differs between SDK versions)."""
    return getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {"type": "object", "properties": {}}
