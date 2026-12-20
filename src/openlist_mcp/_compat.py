"""Compatibility shim for the mcp SDK's FastMCP → MCPServer rename.

mcp 2.0.0 renamed the ``FastMCP`` class to ``MCPServer`` and moved it from
``mcp.server.fastmcp`` to ``mcp.server.mcpserver``. The class keeps the same
constructor keywords (``name``, ``instructions``), the same ``.tool()``
decorator, and the same ``.run()`` entry point, so a single import shim is all
that is needed to support both major versions.

Import ``FastMCP`` and ``ToolAnnotations`` presets from this module instead
of from the SDK directly.
"""

from __future__ import annotations

try:  # mcp >= 2.0
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP  # type: ignore[no-redef,attr-defined]

from mcp.types import ToolAnnotations


def _annotations(
    *,
    read_only: bool,
    destructive: bool,
    idempotent: bool,
    open_world: bool | None = None,
) -> ToolAnnotations:
    """Build ToolAnnotations via camelCase aliases so both mcp 1.x and 2.x work."""
    payload: dict[str, bool] = {
        "readOnlyHint": read_only,
        "destructiveHint": destructive,
        "idempotentHint": idempotent,
    }
    if open_world is not None:
        payload["openWorldHint"] = open_world
    return ToolAnnotations.model_validate(payload)


# Reusable MCP ToolAnnotations presets across all tool modules.
READ_ONLY = _annotations(read_only=True, destructive=False, idempotent=True)
READ_ONLY_EXTERNAL = _annotations(
    read_only=True, destructive=False, idempotent=True, open_world=True
)
ADDITIVE = _annotations(read_only=False, destructive=False, idempotent=False)
ADDITIVE_EXTERNAL = _annotations(
    read_only=False, destructive=False, idempotent=False, open_world=True
)
ADDITIVE_IDEMPOTENT = _annotations(read_only=False, destructive=False, idempotent=True)
DESTRUCTIVE = _annotations(read_only=False, destructive=True, idempotent=False)
DESTRUCTIVE_IDEMPOTENT = _annotations(read_only=False, destructive=True, idempotent=True)

__all__ = [
    "ADDITIVE",
    "ADDITIVE_EXTERNAL",
    "ADDITIVE_IDEMPOTENT",
    "DESTRUCTIVE",
    "DESTRUCTIVE_IDEMPOTENT",
    "READ_ONLY",
    "READ_ONLY_EXTERNAL",
    "FastMCP",
    "ToolAnnotations",
]
