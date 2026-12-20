"""Behavior tests for filesystem MCP tools."""

import json

import httpx
import pytest

from openlist_mcp.client import OpenListError


@pytest.mark.asyncio
async def test_create_folder_uses_mkdir_without_name_validation(fs_tools) -> None:
    tools, client = fs_tools

    result = await tools["create_folder"]("/projects/new")

    assert result == "Folder created successfully: /projects/new"
    assert client.requests == [("POST", "fs/mkdir", {"json": {"path": "/projects/new"}})]


@pytest.mark.asyncio
async def test_read_only_blocks_write_tools(fs_tools, monkeypatch) -> None:
    tools, client = fs_tools
    monkeypatch.setenv("OPENLIST_READONLY", "true")
    monkeypatch.setattr("openlist_mcp.config._config", None)

    with pytest.raises(PermissionError, match="OPENLIST_READONLY"):
        await tools["create_folder"]("/projects/new")

    assert client.requests == []


@pytest.mark.asyncio
async def test_allowed_paths_blocks_out_of_scope_reads(fs_tools, monkeypatch) -> None:
    tools, client = fs_tools
    monkeypatch.setenv("OPENLIST_ALLOWED_PATHS", "/safe,/team/docs")
    monkeypatch.setattr("openlist_mcp.config._config", None)

    with pytest.raises(PermissionError, match="outside OPENLIST_ALLOWED_PATHS"):
        await tools["list_files"]("/private")

    assert client.requests == []


@pytest.mark.asyncio
async def test_allowed_paths_allows_child_paths(fs_tools, monkeypatch) -> None:
    tools, client = fs_tools
    monkeypatch.setenv("OPENLIST_ALLOWED_PATHS", "/safe")
    monkeypatch.setattr("openlist_mcp.config._config", None)

    await tools["list_files"]("/safe/nested")

    assert client.requests == [
        (
            "POST",
            "fs/list",
            {
                "json": {
                    "path": "/safe/nested",
                    "page": 1,
                    "per_page": 50,
                    "password": "",
                    "refresh": False,
                }
            },
        )
    ]


@pytest.mark.asyncio
async def test_list_files_sends_refresh_flag(fs_tools) -> None:
    tools, client = fs_tools

    await tools["list_files"]("/docs", page=2, per_page=20, refresh=True)

    assert client.requests == [
        (
            "POST",
            "fs/list",
            {
                "json": {
                    "path": "/docs",
                    "page": 2,
                    "per_page": 20,
                    "password": "",
                    "refresh": True,
                }
            },
        )
    ]


@pytest.mark.asyncio
async def test_list_dirs_sends_expected_payload(fs_tools) -> None:
    tools, client = fs_tools

    result = await tools["list_dirs"]("/projects", password="secret", force_root=True)

    assert result == "{}"
    assert client.requests == [
        (
            "POST",
            "fs/dirs",
            {
                "json": {
                    "path": "/projects",
                    "password": "secret",
                    "force_root": True,
                }
            },
        )
    ]


@pytest.mark.asyncio
async def test_rename_validates_new_name(fs_tools) -> None:
    tools, client = fs_tools

    with pytest.raises(ValueError, match="path separators"):
        await tools["rename"]("/projects/old", "../bad")

    assert client.requests == []


@pytest.mark.asyncio
async def test_rename_sends_expected_payload(fs_tools) -> None:
    tools, client = fs_tools

    result = await tools["rename"]("/projects/old", "new")

    assert result == "Renamed successfully: /projects/old -> new"
    assert client.requests == [
        ("POST", "fs/rename", {"json": {"path": "/projects/old", "name": "new"}})
    ]


@pytest.mark.asyncio
async def test_batch_rename_validates_names(fs_tools) -> None:
    tools, client = fs_tools

    with pytest.raises(ValueError, match="path separators"):
        await tools["batch_rename"](
            "/projects",
            [{"src_name": "good.txt", "new_name": "bad/name.txt"}],
        )

    assert client.requests == []


@pytest.mark.asyncio
async def test_batch_rename_sends_expected_payload(fs_tools) -> None:
    tools, client = fs_tools

    result = await tools["batch_rename"](
        "/projects",
        [
            {"src_name": "old-a.txt", "new_name": "new-a.txt"},
            {"src_name": "old-b.txt", "new_name": "new-b.txt"},
        ],
    )

    assert result.startswith("Batch renamed successfully in /projects")
    assert client.requests == [
        (
            "POST",
            "fs/batch_rename",
            {
                "json": {
                    "src_dir": "/projects",
                    "rename_objects": [
                        {"src_name": "old-a.txt", "new_name": "new-a.txt"},
                        {"src_name": "old-b.txt", "new_name": "new-b.txt"},
                    ],
                }
            },
        )
    ]


@pytest.mark.asyncio
async def test_copy_validates_each_name(fs_tools) -> None:
    tools, client = fs_tools

    with pytest.raises(ValueError, match="path separators"):
        await tools["copy"]("/src", "/dst", ["good.txt", "bad/name.txt"])

    assert client.requests == []


@pytest.mark.asyncio
async def test_tree_respects_allowed_paths(fs_tools, monkeypatch) -> None:
    tools, client = fs_tools
    monkeypatch.setenv("OPENLIST_ALLOWED_PATHS", "/safe")
    monkeypatch.setattr("openlist_mcp.config._config", None)

    with pytest.raises(PermissionError, match="outside OPENLIST_ALLOWED_PATHS"):
        await tools["tree"]("/private")

    assert client.requests == []


@pytest.mark.asyncio
async def test_disk_usage_respects_allowed_paths(fs_tools, monkeypatch) -> None:
    tools, client = fs_tools
    monkeypatch.setenv("OPENLIST_ALLOWED_PATHS", "/safe")
    monkeypatch.setattr("openlist_mcp.config._config", None)

    with pytest.raises(PermissionError, match="outside OPENLIST_ALLOWED_PATHS"):
        await tools["disk_usage"]("/private")

    assert client.requests == []


class _TreeClient:
    """In-memory paginated OpenList mock for tree, disk_usage, and mirror tests."""

    def __init__(self, tree: dict[str, list[dict]], failing_paths: set[str] | None = None) -> None:
        self.tree = tree
        self.failing_paths = failing_paths or set()
        self.requests: list[tuple[str, str, dict]] = []

    async def request(self, method: str, path: str, **kwargs):
        self.requests.append((method, path, kwargs))
        if path == "fs/list":
            body = kwargs["json"]
            dir_path = body["path"]
            if dir_path in self.failing_paths:
                raise OpenListError(f"failed to list {dir_path}", code=500)
            items = self.tree.get(dir_path, [])
            page = body["page"]
            per_page = body["per_page"]
            start = (page - 1) * per_page
            return {"content": items[start : start + per_page], "total": len(items)}
        return {}


@pytest.mark.asyncio
async def test_tree_empty_directory_not_reported_as_error(fs_tools, monkeypatch) -> None:
    tools, _ = fs_tools
    mock_client = _TreeClient(
        {
            "/root": [
                {"name": "empty_dir", "is_dir": True, "type": 1, "size": 0},
                {"name": "readme.txt", "is_dir": False, "type": 4, "size": 12},
            ],
            "/root/empty_dir": [],
        }
    )

    async def fake_get_client():
        return mock_client

    monkeypatch.setattr("openlist_mcp.tools.fs.get_client", fake_get_client)

    output = await tools["tree"]("/root")

    assert "📁 empty_dir/" in output
    assert "📄 readme.txt (12 B)" in output
    assert "(error listing)" not in output


@pytest.mark.asyncio
async def test_tree_listing_error_reports_error(fs_tools, monkeypatch) -> None:
    tools, _ = fs_tools
    mock_client = _TreeClient(
        {"/root": [{"name": "broken", "is_dir": True, "type": 1, "size": 0}]},
        failing_paths={"/root/broken"},
    )

    async def fake_get_client():
        return mock_client

    monkeypatch.setattr("openlist_mcp.tools.fs.get_client", fake_get_client)

    output = await tools["tree"]("/root")

    assert "📁 broken/" in output
    assert "(error listing)" in output


@pytest.mark.asyncio
async def test_tree_and_disk_usage_paginate_beyond_200_items(fs_tools, monkeypatch) -> None:
    tools, _ = fs_tools
    items = [
        {"name": f"file_{i:03d}.txt", "is_dir": False, "type": 4, "size": 10} for i in range(250)
    ]
    mock_client = _TreeClient({"/big": items})

    async def fake_get_client():
        return mock_client

    monkeypatch.setattr("openlist_mcp.tools.fs.get_client", fake_get_client)

    tree_out = await tools["tree"]("/big")
    assert "file_000.txt" in tree_out
    assert "file_249.txt" in tree_out

    usage_out = json.loads(await tools["disk_usage"]("/big"))
    assert usage_out["total_files"] == 250
    assert usage_out["total_size"] == 2500


@pytest.mark.asyncio
async def test_mirror_paginates_beyond_200_items_without_false_deletes(
    fs_tools, monkeypatch
) -> None:
    tools, _ = fs_tools
    items = [
        {
            "name": f"file_{i:03d}.bin",
            "is_dir": False,
            "type": 0,
            "size": 100,
            "modified": "2026-01-01T00:00:00Z",
        }
        for i in range(250)
    ]
    mock_client = _TreeClient({"/src": items, "/dst": items})

    async def fake_get_client():
        return mock_client

    monkeypatch.setattr("openlist_mcp.tools.fs.get_client", fake_get_client)

    report = json.loads(await tools["mirror"]("/src", "/dst", mode="mirror", dry_run=True))

    assert report["src_files_total"] == 250
    assert report["dst_files_total"] == 250
    assert report["files_to_copy"] == 0
    assert report["files_to_delete"] == 0


@pytest.mark.asyncio
async def test_mirror_aborts_on_listing_error_preventing_deletes(fs_tools, monkeypatch) -> None:
    tools, _ = fs_tools
    mock_client = _TreeClient(
        {
            "/dst": [{"name": "keep.txt", "is_dir": False, "type": 4, "size": 10}],
        },
        failing_paths={"/src"},
    )

    async def fake_get_client():
        return mock_client

    monkeypatch.setattr("openlist_mcp.tools.fs.get_client", fake_get_client)

    with pytest.raises(OpenListError, match="failed to list /src"):
        await tools["mirror"]("/src", "/dst", mode="mirror", dry_run=False)

    assert not any(path == "fs/remove" for _, path, _ in mock_client.requests)


@pytest.mark.asyncio
async def test_mirror_detects_size_and_mtime_updates(fs_tools, monkeypatch) -> None:
    tools, _ = fs_tools
    mock_client = _TreeClient(
        {
            "/src": [
                {
                    "name": "same.txt",
                    "is_dir": False,
                    "size": 10,
                    "modified": "2026-01-01T00:00:00Z",
                },
                {
                    "name": "resized.txt",
                    "is_dir": False,
                    "size": 25,
                    "modified": "2026-01-01T00:00:00Z",
                },
                {
                    "name": "newer.txt",
                    "is_dir": False,
                    "size": 10,
                    "modified": "2026-02-01T00:00:00Z",
                },
                {
                    "name": "dst_newer.txt",
                    "is_dir": False,
                    "size": 10,
                    "modified": "2026-01-01T00:00:00Z",
                },
            ],
            "/dst": [
                {
                    "name": "same.txt",
                    "is_dir": False,
                    "size": 10,
                    "modified": "2026-01-01T00:00:00Z",
                },
                {
                    "name": "resized.txt",
                    "is_dir": False,
                    "size": 10,
                    "modified": "2026-01-01T00:00:00Z",
                },
                {
                    "name": "newer.txt",
                    "is_dir": False,
                    "size": 10,
                    "modified": "2026-01-01T00:00:00Z",
                },
                {
                    "name": "dst_newer.txt",
                    "is_dir": False,
                    "size": 10,
                    "modified": "2026-03-01T00:00:00Z",
                },
            ],
        }
    )

    async def fake_get_client():
        return mock_client

    monkeypatch.setattr("openlist_mcp.tools.fs.get_client", fake_get_client)

    report = json.loads(await tools["mirror"]("/src", "/dst", mode="push", dry_run=True))

    assert report["files_to_copy"] == 2
    assert report["files_to_update"] == 2
    assert sorted(report["copy_list"]) == ["newer.txt", "resized.txt"]


@pytest.mark.asyncio
async def test_mirror_deletes_deepest_files_before_parent_dirs(fs_tools, monkeypatch) -> None:
    tools, _ = fs_tools
    mock_client = _TreeClient(
        {
            "/src": [],
            "/dst": [
                {"name": "a", "is_dir": True, "size": 0},
                {"name": "top.txt", "is_dir": False, "size": 5},
            ],
            "/dst/a": [
                {"name": "b", "is_dir": True, "size": 0},
                {"name": "x.txt", "is_dir": False, "size": 5},
            ],
            "/dst/a/b": [
                {"name": "c.txt", "is_dir": False, "size": 5},
            ],
        }
    )

    async def fake_get_client():
        return mock_client

    monkeypatch.setattr("openlist_mcp.tools.fs.get_client", fake_get_client)

    report = json.loads(await tools["mirror"]("/src", "/dst", mode="mirror", dry_run=False))

    assert report["deleted"] == 5
    assert report["errors"] == []
    remove_calls = [
        (kwargs["json"]["dir"], kwargs["json"]["names"])
        for _, path, kwargs in mock_client.requests
        if path == "fs/remove"
    ]
    assert remove_calls == [
        ("/dst/a/b", ["c.txt"]),
        ("/dst/a", ["x.txt"]),
        ("/dst/a", ["b"]),
        ("/dst", ["top.txt"]),
        ("/dst", ["a"]),
    ]


class _PreviewClient:
    def __init__(self, get_resp: dict, link_resp: dict | None = None) -> None:
        self.get_resp = get_resp
        self.link_resp = link_resp
        self.requests: list[tuple[str, str, dict]] = []

    async def request(self, method: str, path: str, **kwargs):
        self.requests.append((method, path, kwargs))
        if path == "fs/get":
            return self.get_resp
        if path == "fs/link":
            if self.link_resp is None:
                raise RuntimeError("not admin")
            return self.link_resp
        return {}


def _patch_httpx_transport(monkeypatch, handler):
    real_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(handler)

    def factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr("openlist_mcp.tools.fs.httpx.AsyncClient", factory)


@pytest.mark.asyncio
async def test_content_preview_follows_redirects_and_sends_headers(fs_tools, monkeypatch) -> None:
    tools, _ = fs_tools
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        if str(request.url) == "https://93.184.216.34/redirect":
            return httpx.Response(302, headers={"Location": "https://93.184.216.34/final"})
        assert str(request.url) == "https://93.184.216.34/final"
        return httpx.Response(206, content=b"hello from cdn")

    _patch_httpx_transport(monkeypatch, handler)
    preview_client = _PreviewClient(
        {
            "raw_url": "https://93.184.216.34/redirect",
            "header": {"User-Agent": ["PanClient/2.0"], "Referer": "https://pan.example/"},
        }
    )

    async def fake_get_client():
        return preview_client

    monkeypatch.setattr("openlist_mcp.tools.fs.get_client", fake_get_client)

    result = json.loads(await tools["content_preview"]("/docs/note.txt"))

    assert result["preview"] == "hello from cdn"
    assert len(seen_headers) == 2
    assert seen_headers[1]["user-agent"] == "PanClient/2.0"
    assert seen_headers[1]["referer"] == "https://pan.example/"
    assert seen_headers[1]["range"].startswith("bytes=0-")


@pytest.mark.asyncio
async def test_content_preview_ignores_html_meta_header_and_checks_status(
    fs_tools, monkeypatch
) -> None:
    tools, _ = fs_tools

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, content=b"<html>404 Not Found</html>")

    _patch_httpx_transport(monkeypatch, handler)
    preview_client = _PreviewClient(
        {
            "raw_url": "https://93.184.216.34/missing.txt",
            "header": "<h1>Directory Header</h1>",
        }
    )

    async def fake_get_client():
        return preview_client

    monkeypatch.setattr("openlist_mcp.tools.fs.get_client", fake_get_client)

    result = json.loads(await tools["content_preview"]("/docs/missing.txt"))

    assert result["ok"] is False
    assert "HTTP 404" in result["error"]


@pytest.mark.asyncio
async def test_content_preview_falls_back_to_fs_link_on_403(fs_tools, monkeypatch) -> None:
    tools, _ = fs_tools

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("referer") != "https://pan.example/":
            return httpx.Response(403, content=b"Forbidden")
        return httpx.Response(200, content=b"authorized content")

    _patch_httpx_transport(monkeypatch, handler)
    preview_client = _PreviewClient(
        get_resp={"raw_url": "https://93.184.216.34/file.txt", "header": ""},
        link_resp={
            "url": "https://93.184.216.34/file.txt",
            "header": {"Referer": ["https://pan.example/"]},
        },
    )

    async def fake_get_client():
        return preview_client

    monkeypatch.setattr("openlist_mcp.tools.fs.get_client", fake_get_client)

    result = json.loads(await tools["content_preview"]("/docs/file.txt"))

    assert result["preview"] == "authorized content"
    assert any(path == "fs/link" for _, path, _ in preview_client.requests)


@pytest.mark.asyncio
async def test_content_preview_streams_and_caps_bytes_when_range_ignored(
    fs_tools, monkeypatch
) -> None:
    tools, _ = fs_tools
    chunks_yielded = 0

    class HugeStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal chunks_yielded
            for _ in range(1000):
                chunks_yielded += 1
                yield b"A" * 1024

        async def aclose(self) -> None:
            pass

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=HugeStream())

    _patch_httpx_transport(monkeypatch, handler)
    preview_client = _PreviewClient({"raw_url": "https://93.184.216.34/huge.log"})

    async def fake_get_client():
        return preview_client

    monkeypatch.setattr("openlist_mcp.tools.fs.get_client", fake_get_client)

    result = json.loads(await tools["content_preview"]("/logs/huge.log", max_chars=50))

    assert chunks_yielded < 5
    assert result["total_bytes"] == 200  # max_chars * 4
    assert result["preview"].startswith("A" * 50)
    assert result["preview"].endswith("... (truncated)")


@pytest.mark.asyncio
async def test_content_preview_handles_utf8_multibyte_boundary(fs_tools, monkeypatch) -> None:
    tools, _ = fs_tools
    payload = "你好世界测试".encode()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload)

    _patch_httpx_transport(monkeypatch, handler)
    preview_client = _PreviewClient({"raw_url": "https://93.184.216.34/zh.txt"})

    async def fake_get_client():
        return preview_client

    monkeypatch.setattr("openlist_mcp.tools.fs.get_client", fake_get_client)

    result = json.loads(await tools["content_preview"]("/docs/zh.txt", max_chars=2))

    assert result["preview"] == "你好\n... (truncated)"


@pytest.mark.asyncio
async def test_content_preview_blocks_ssrf_and_unsafe_redirects(fs_tools, monkeypatch) -> None:
    tools, _ = fs_tools
    preview_client = _PreviewClient({"raw_url": "http://169.254.169.254/latest/meta-data"})

    async def fake_get_client():
        return preview_client

    monkeypatch.setattr("openlist_mcp.tools.fs.get_client", fake_get_client)

    with pytest.raises(ValueError, match="private/internal IP"):
        await tools["content_preview"]("/docs/ssrf.txt")

    reached_internal = False

    def redirect_handler(request: httpx.Request) -> httpx.Response:
        nonlocal reached_internal
        if request.url.host == "127.0.0.1":
            reached_internal = True
            return httpx.Response(200, content=b"secret")
        return httpx.Response(302, headers={"Location": "http://127.0.0.1:6379/"})

    _patch_httpx_transport(monkeypatch, redirect_handler)
    preview_client.get_resp = {"raw_url": "https://93.184.216.34/redir"}

    with pytest.raises(ValueError, match="private/internal IP"):
        await tools["content_preview"]("/docs/ssrf-redir.txt")
    assert reached_internal is False


@pytest.mark.asyncio
async def test_content_preview_allows_same_host_local_openlist(fs_tools, monkeypatch) -> None:
    tools, _ = fs_tools
    monkeypatch.setenv("OPENLIST_URL", "http://127.0.0.1:5244")
    monkeypatch.setenv("OPENLIST_ALLOW_HTTP", "true")
    monkeypatch.setattr("openlist_mcp.config._config", None)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"local openlist file")

    _patch_httpx_transport(monkeypatch, handler)
    preview_client = _PreviewClient({"raw_url": "http://127.0.0.1:5244/p/docs/local.txt"})

    async def fake_get_client():
        return preview_client

    monkeypatch.setattr("openlist_mcp.tools.fs.get_client", fake_get_client)

    result = json.loads(await tools["content_preview"]("/docs/local.txt"))

    assert result["preview"] == "local openlist file"
