"""Behavior tests for auth and current-user MCP tools."""

from __future__ import annotations

import pytest

from openlist_mcp.config import get_config


@pytest.mark.asyncio
async def test_update_current_user_requires_confirm(auth_tools) -> None:
    tools, client = auth_tools

    result = await tools["update_current_user"](
        old_password="oldpass",
        password="newpass",
    )

    assert "not performed" in result.lower()
    assert "confirm=true" in result
    assert client.requests == []


@pytest.mark.asyncio
async def test_update_current_user_syncs_password_after_change(auth_tools) -> None:
    tools, client = auth_tools

    result = await tools["update_current_user"](
        old_password="oldpass",
        password="newpass",
        confirm=True,
    )

    assert "password changed" in result
    assert client.requests == [
        ("POST", "me/update", {"json": {"password": "newpass", "old_password": "oldpass"}})
    ]
    assert get_config().password == "newpass"
    assert client.updated_passwords == ["newpass"]


@pytest.mark.asyncio
async def test_update_current_user_respects_readonly_and_allowed_paths(
    auth_tools, monkeypatch
) -> None:
    tools, client = auth_tools
    monkeypatch.setenv("OPENLIST_READONLY", "true")
    monkeypatch.setattr("openlist_mcp.config._config", None)

    with pytest.raises(PermissionError, match="OPENLIST_READONLY"):
        await tools["update_current_user"](base_path="/safe", confirm=True)

    monkeypatch.delenv("OPENLIST_READONLY", raising=False)
    monkeypatch.setenv("OPENLIST_ALLOWED_PATHS", "/safe")
    monkeypatch.setattr("openlist_mcp.config._config", None)

    with pytest.raises(PermissionError, match="outside OPENLIST_ALLOWED_PATHS"):
        await tools["update_current_user"](base_path="/private", confirm=True)

    assert client.requests == []
