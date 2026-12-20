"""Verify every registered MCP tool declares valid ToolAnnotations."""

from __future__ import annotations

import pytest

from openlist_mcp._compat import FastMCP, ToolAnnotations
from openlist_mcp.tools.admin import register_admin_tools
from openlist_mcp.tools.advanced import register_advanced_tools
from openlist_mcp.tools.auth import register_auth_tools, register_public_tools
from openlist_mcp.tools.fs import register_fs_tools
from openlist_mcp.tools.share import register_share_tools
from openlist_mcp.tools.task import register_task_tools
from openlist_mcp.tools.transfer import register_transfer_tools


def _register_everything(server: object) -> None:
    register_public_tools(server)  # type: ignore[arg-type]
    register_auth_tools(server)  # type: ignore[arg-type]
    register_fs_tools(server)  # type: ignore[arg-type]
    register_transfer_tools(server)  # type: ignore[arg-type]
    register_task_tools(server)  # type: ignore[arg-type]
    register_share_tools(server)  # type: ignore[arg-type]
    register_admin_tools(server)  # type: ignore[arg-type]
    register_advanced_tools(server)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_all_registered_tools_have_annotations() -> None:
    server = FastMCP(name="test-annotations")
    _register_everything(server)
    tools = await server.list_tools()

    assert len(tools) == 98
    by_name = {tool.name: tool for tool in tools}
    for name, tool in by_name.items():
        ann = tool.annotations
        assert isinstance(ann, ToolAnnotations), f"{name} is missing ToolAnnotations"
        assert ann.read_only_hint is not None, f"{name} missing readOnlyHint"
        assert ann.destructive_hint is not None, f"{name} missing destructiveHint"
        assert ann.idempotent_hint is not None, f"{name} missing idempotentHint"

    # Spot-check representative read-only, additive, destructive, and external tools.
    assert by_name["list_files"].annotations.read_only_hint is True
    assert by_name["get_me"].annotations.read_only_hint is True
    assert by_name["content_preview"].annotations.read_only_hint is True
    assert by_name["content_preview"].annotations.open_world_hint is True
    assert by_name["offline_download"].annotations.open_world_hint is True
    assert by_name["batch_download"].annotations.open_world_hint is True
    assert by_name["create_share"].annotations.destructive_hint is False
    assert by_name["remove"].annotations.destructive_hint is True
    assert by_name["delete_storage"].annotations.destructive_hint is True
    assert by_name["configure_download_client"].annotations.destructive_hint is True
    assert by_name["delete_ssh_key"].annotations.destructive_hint is True
