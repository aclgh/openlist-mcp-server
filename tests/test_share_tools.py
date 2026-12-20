"""Behavior tests for share management MCP tools."""

from datetime import datetime, timedelta, timezone

import pytest


@pytest.mark.asyncio
async def test_create_share_sends_files_array(share_tools) -> None:
    tools, client = share_tools

    await tools["create_share"](
        files=["/docs/report.pdf", "/docs/summary.csv"],
        pwd="secret",
    )

    assert client.requests == [
        (
            "POST",
            "share/create",
            {
                "json": {
                    "files": ["/docs/report.pdf", "/docs/summary.csv"],
                    "pwd": "secret",
                }
            },
        )
    ]


@pytest.mark.asyncio
async def test_create_share_rejects_empty_files(share_tools) -> None:
    tools, client = share_tools

    result = await tools["create_share"](files=[])

    assert "error" in result.lower() or "must" in result.lower()
    assert client.requests == []


@pytest.mark.asyncio
async def test_update_share_sends_id_and_files(share_tools) -> None:
    tools, client = share_tools

    await tools["update_share"](
        share_id="abc123",
        files=["/docs/report.pdf"],
        pwd="newpass",
    )

    assert client.requests == [
        ("GET", "share/get", {"params": {"id": "abc123"}}),
        (
            "POST",
            "share/update",
            {
                "json": {
                    "id": "abc123",
                    "files": ["/docs/report.pdf"],
                    "pwd": "newpass",
                }
            },
        ),
    ]


@pytest.mark.asyncio
async def test_create_share_resolves_relative_expires(share_tools) -> None:
    tools, client = share_tools
    before = datetime.now(timezone.utc)

    await tools["create_share"](files=["/docs/a.pdf"], expires="+7d")

    after = datetime.now(timezone.utc)
    sent_expires = client.requests[0][2]["json"]["expires"]
    assert sent_expires.endswith("Z")
    parsed = datetime.fromisoformat(sent_expires[:-1] + "+00:00")
    assert before + timedelta(days=7) - timedelta(seconds=2) <= parsed
    assert parsed <= after + timedelta(days=7) + timedelta(seconds=2)


@pytest.mark.asyncio
async def test_create_share_rejects_invalid_expires(share_tools) -> None:
    tools, client = share_tools

    for bad in ["+0d", "+abc", "not-a-date"]:
        with pytest.raises(ValueError):
            await tools["create_share"](files=["/docs/a.pdf"], expires=bad)

    assert client.requests == []


@pytest.mark.asyncio
async def test_update_share_reads_then_merges_and_can_clear_fields(
    share_tools, monkeypatch
) -> None:
    tools, _ = share_tools

    class ExistingShareClient:
        def __init__(self) -> None:
            self.requests: list[tuple[str, str, dict]] = []

        async def request(self, method: str, path: str, **kwargs):
            self.requests.append((method, path, kwargs))
            if path == "share/get":
                return {
                    "id": "s1",
                    "files": ["/docs/a.pdf"],
                    "pwd": "secret",
                    "expires": "2027-01-01T00:00:00Z",
                    "max_accessed": 5,
                    "accessed": 2,
                    "disabled": False,
                    "remark": "old note",
                }
            return {}

    mock_client = ExistingShareClient()

    async def fake_get_client():
        return mock_client

    monkeypatch.setattr("openlist_mcp.tools.share.get_client", fake_get_client)

    # Clear pwd, expires, remark, and set max_accessed=0 (unlimited) while keeping files/accessed
    await tools["update_share"](
        share_id="s1",
        pwd="",
        expires="",
        max_accessed=0,
        remark="",
    )

    update_payload = mock_client.requests[1][2]["json"]
    assert update_payload["id"] == "s1"
    assert update_payload["files"] == ["/docs/a.pdf"]
    assert update_payload["pwd"] == ""
    assert update_payload["expires"] is None
    assert update_payload["max_accessed"] == 0
    assert update_payload["remark"] == ""
    assert update_payload["accessed"] == 2

    # Omitting optional fields preserves existing values
    mock_client.requests.clear()
    await tools["update_share"](share_id="s1", remark="updated only")
    update_payload = mock_client.requests[1][2]["json"]
    assert update_payload["pwd"] == "secret"
    assert update_payload["expires"] == "2027-01-01T00:00:00Z"
    assert update_payload["max_accessed"] == 5
    assert update_payload["remark"] == "updated only"


@pytest.mark.asyncio
async def test_disable_share_sends_query_param(share_tools) -> None:
    tools, client = share_tools

    await tools["disable_share"](share_id="abc123")

    # OpenList reads ?id= from the query string for share/disable, not the body.
    assert client.requests == [("POST", "share/disable", {"params": {"id": "abc123"}})]


@pytest.mark.asyncio
async def test_enable_share_sends_query_param(share_tools) -> None:
    tools, client = share_tools

    await tools["enable_share"](share_id="abc123")

    assert client.requests == [("POST", "share/enable", {"params": {"id": "abc123"}})]


@pytest.mark.asyncio
async def test_delete_share_requires_confirm(share_tools) -> None:
    tools, client = share_tools

    result = await tools["delete_share"](share_id="abc123", confirm=False)

    assert "not performed" in result.lower()
    assert client.requests == []


@pytest.mark.asyncio
async def test_delete_share_with_confirm_uses_query_param(share_tools) -> None:
    tools, client = share_tools

    await tools["delete_share"](share_id="abc123", confirm=True)

    assert client.requests == [("POST", "share/delete", {"params": {"id": "abc123"}})]


@pytest.mark.asyncio
async def test_read_only_blocks_share_write_tools(share_tools, monkeypatch) -> None:
    tools, client = share_tools
    monkeypatch.setenv("OPENLIST_READONLY", "true")
    monkeypatch.setattr("openlist_mcp.config._config", None)

    with pytest.raises(PermissionError, match="OPENLIST_READONLY"):
        await tools["create_share"](files=["/test.txt"])

    assert client.requests == []


@pytest.mark.asyncio
async def test_allowed_paths_blocks_out_of_scope_files(share_tools, monkeypatch) -> None:
    tools, client = share_tools
    monkeypatch.setenv("OPENLIST_ALLOWED_PATHS", "/safe")
    monkeypatch.setattr("openlist_mcp.config._config", None)

    with pytest.raises(PermissionError, match="outside OPENLIST_ALLOWED_PATHS"):
        await tools["create_share"](files=["/private/file.txt"])

    assert client.requests == []
