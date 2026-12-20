"""Tests for OpenList API client."""

import asyncio
from unittest import mock

import pytest
from httpx import Response

from openlist_mcp.client import OpenListClient, OpenListError, get_client


class TestOpenListError:
    """Test cases for OpenListError."""

    def test_error_with_code(self) -> None:
        """Test error with status code."""
        error = OpenListError("Test error", 404)
        assert error.code == 404
        assert error.message == "Test error"
        assert str(error) == "[404] Test error"

    def test_error_default_code(self) -> None:
        """Test error with default status code."""
        error = OpenListError("Test error")
        assert error.code == 500


class TestOpenListClient:
    """Test cases for OpenListClient."""

    @pytest.fixture
    def mock_config(self) -> mock.MagicMock:
        """Create a mock config."""
        config = mock.MagicMock()
        config.base_url = "https://example.com"
        config.api_base = "https://example.com/api"
        config.username = "testuser"
        config.password = "testpass"
        config.is_authenticated = True
        return config

    @pytest.mark.asyncio
    async def test_parse_response_success(self, mock_config: mock.MagicMock) -> None:
        """Test parsing successful response."""
        with mock.patch("openlist_mcp.client.get_config", return_value=mock_config):
            client = OpenListClient()
            response = Response(200, json={"code": 200, "data": {"test": "value"}})
            result = client._parse_response(response)
            assert result == {"code": 200, "data": {"test": "value"}}

    @pytest.mark.asyncio
    async def test_parse_response_http_error(self, mock_config: mock.MagicMock) -> None:
        """Test parsing HTTP error response."""
        with mock.patch("openlist_mcp.client.get_config", return_value=mock_config):
            client = OpenListClient()
            response = Response(404, text="Not found")
            with pytest.raises(OpenListError, match="failed with HTTP 404"):
                client._parse_response(response)

    @pytest.mark.asyncio
    async def test_parse_response_non_json(self, mock_config: mock.MagicMock) -> None:
        """Test parsing non-JSON response."""
        with mock.patch("openlist_mcp.client.get_config", return_value=mock_config):
            client = OpenListClient()
            response = Response(200, text="not json")
            with pytest.raises(OpenListError, match="non-JSON response"):
                client._parse_response(response)

    @pytest.mark.asyncio
    async def test_parse_response_unexpected_type(self, mock_config: mock.MagicMock) -> None:
        """Test parsing response with unexpected type."""
        with mock.patch("openlist_mcp.client.get_config", return_value=mock_config):
            client = OpenListClient()
            response = Response(200, json=["list", "not", "dict"])
            with pytest.raises(OpenListError, match="unexpected response type"):
                client._parse_response(response)

    @pytest.mark.asyncio
    async def test_login_success(self, mock_config: mock.MagicMock) -> None:
        """Test successful login."""
        with mock.patch("openlist_mcp.client.get_config", return_value=mock_config):
            client = OpenListClient()

            mock_response = Response(
                200, json={"code": 200, "data": {"token": "test_token_123", "user": "testuser"}}
            )

            with mock.patch.object(client, "_get_client") as mock_get_client:
                mock_client = mock.AsyncMock()
                mock_client.post = mock.AsyncMock(return_value=mock_response)
                mock_get_client.return_value = mock_client

                result = await client.login()

                assert client._token == "test_token_123"
                assert result == {"token": "test_token_123", "user": "testuser"}

    @pytest.mark.asyncio
    async def test_login_no_credentials(self, mock_config: mock.MagicMock) -> None:
        """Test login without credentials."""
        mock_config.is_authenticated = False
        mock_config.username = ""
        mock_config.password = ""

        with mock.patch("openlist_mcp.client.get_config", return_value=mock_config):
            client = OpenListClient()
            with pytest.raises(
                OpenListError, match="OPENLIST_USERNAME and OPENLIST_PASSWORD are required"
            ):
                await client.login()

    @pytest.mark.asyncio
    async def test_login_wrong_credentials(self, mock_config: mock.MagicMock) -> None:
        """Test login with wrong credentials."""
        with mock.patch("openlist_mcp.client.get_config", return_value=mock_config):
            client = OpenListClient()

            mock_response = Response(200, json={"code": 401, "message": "password is incorrect"})

            with mock.patch.object(client, "_get_client") as mock_get_client:
                mock_client = mock.AsyncMock()
                mock_client.post = mock.AsyncMock(return_value=mock_response)
                mock_get_client.return_value = mock_client

                with pytest.raises(OpenListError, match="password is incorrect"):
                    await client.login()

    @pytest.mark.asyncio
    async def test_ensure_authenticated_already_has_token(
        self, mock_config: mock.MagicMock
    ) -> None:
        """Test ensure_authenticated when token already exists."""
        with mock.patch("openlist_mcp.client.get_config", return_value=mock_config):
            client = OpenListClient()
            client._token = "existing_token"

            # Should not call login
            with mock.patch.object(client, "login") as mock_login:
                await client.ensure_authenticated()
                mock_login.assert_not_called()

    @pytest.mark.asyncio
    async def test_request_success(self, mock_config: mock.MagicMock) -> None:
        """Test successful API request."""
        with mock.patch("openlist_mcp.client.get_config", return_value=mock_config):
            client = OpenListClient()
            client._token = "test_token"

            mock_response = Response(200, json={"code": 200, "data": {"files": []}})

            with mock.patch.object(client, "_get_client") as mock_get_client:
                mock_client = mock.AsyncMock()
                mock_client.request = mock.AsyncMock(return_value=mock_response)
                mock_get_client.return_value = mock_client

                result = await client.request("GET", "fs/list")
                assert result == {"files": []}

    @pytest.mark.asyncio
    async def test_request_no_auth(self, mock_config: mock.MagicMock) -> None:
        """Test API request without authentication."""
        with mock.patch("openlist_mcp.client.get_config", return_value=mock_config):
            client = OpenListClient()

            mock_response = Response(200, json={"code": 200, "data": {"settings": {}}})

            with mock.patch.object(client, "_get_client") as mock_get_client:
                mock_client = mock.AsyncMock()
                mock_client.request = mock.AsyncMock(return_value=mock_response)
                mock_get_client.return_value = mock_client

                result = await client.request("GET", "public/settings", require_auth=False)
                assert result == {"settings": {}}

    @pytest.mark.asyncio
    async def test_get_client_singleton(self, mock_config: mock.MagicMock) -> None:
        """Test that get_client returns a singleton."""
        with mock.patch("openlist_mcp.client.get_config", return_value=mock_config):
            # Reset singleton
            import openlist_mcp.client as client_module

            client_module._client = None

            client1 = await get_client()
            client2 = await get_client()
            assert client1 is client2

    @pytest.mark.asyncio
    async def test_upload_url_encodes_file_path_and_sends_as_task_header(
        self, mock_config: mock.MagicMock
    ) -> None:
        """Upload URL-encodes non-ASCII/% File-Path and sends As-Task in header."""
        with mock.patch("openlist_mcp.client.get_config", return_value=mock_config):
            client = OpenListClient()
            client._token = "test_token"

            mock_response = Response(200, json={"code": 200, "data": {"task": {"id": "t-1"}}})

            with mock.patch.object(client, "_get_client") as mock_get_client:
                mock_http = mock.AsyncMock()
                mock_http.put = mock.AsyncMock(return_value=mock_response)
                mock_get_client.return_value = mock_http

                result = await client.upload(
                    path="/文档",
                    file_content=b"hello",
                    file_name="报告 100%.txt",
                    as_task=True,
                )

                assert result == {"task": {"id": "t-1"}}
                mock_http.put.assert_awaited_once()
                call_args = mock_http.put.call_args
                assert call_args.args[0] == "/fs/put"
                headers = call_args.kwargs["headers"]
                assert headers["File-Path"] == "/%E6%96%87%E6%A1%A3/%E6%8A%A5%E5%91%8A%20100%25.txt"
                assert headers["As-Task"] == "true"

    @pytest.mark.asyncio
    async def test_upload_as_task_false_omits_as_task_header(
        self, mock_config: mock.MagicMock
    ) -> None:
        """Sync upload sends PUT /fs/put without As-Task header."""
        with mock.patch("openlist_mcp.client.get_config", return_value=mock_config):
            client = OpenListClient()
            client._token = "test_token"

            mock_response = Response(200, json={"code": 200, "data": None})

            with mock.patch.object(client, "_get_client") as mock_get_client:
                mock_http = mock.AsyncMock()
                mock_http.put = mock.AsyncMock(return_value=mock_response)
                mock_get_client.return_value = mock_http

                await client.upload(
                    path="/docs/",
                    file_content=b"hello",
                    file_name="plain.txt",
                    as_task=False,
                )

                call_args = mock_http.put.call_args
                assert call_args.args[0] == "/fs/put"
                headers = call_args.kwargs["headers"]
                assert headers["File-Path"] == "/docs/plain.txt"
                assert "As-Task" not in headers

    @pytest.mark.asyncio
    async def test_multipart_init_url_encodes_file_path(self, mock_config: mock.MagicMock) -> None:
        """multipart_init URL-encodes File-Path header while preserving slashes."""
        with mock.patch("openlist_mcp.client.get_config", return_value=mock_config):
            client = OpenListClient()
            client._token = "test_token"

            mock_response = Response(200, json={"code": 200, "data": {"upload_id": "up-1"}})

            with mock.patch.object(client, "_get_client") as mock_get_client:
                mock_http = mock.AsyncMock()
                mock_http.post = mock.AsyncMock(return_value=mock_response)
                mock_get_client.return_value = mock_http

                await client.multipart_init(file_path="/视频/测试 50%.mp4", file_size=1024)

                call_args = mock_http.post.call_args
                assert call_args.args[0] == "/fs/multipart/init"
                headers = call_args.kwargs["headers"]
                assert headers["File-Path"] == "/%E8%A7%86%E9%A2%91/%E6%B5%8B%E8%AF%95%2050%25.mp4"

    @pytest.mark.asyncio
    async def test_concurrent_401_refreshes_token_once_without_clobbering(
        self, mock_config: mock.MagicMock
    ) -> None:
        """Concurrent 401s serialize refresh under lock and reuse the new token."""
        mock_config.has_totp_secret = False
        with mock.patch("openlist_mcp.client.get_config", return_value=mock_config):
            client = OpenListClient()
            client._token = "stale_token"
            login_calls = 0

            async def fake_login(otp_code: str | None = None) -> dict:
                nonlocal login_calls
                login_calls += 1
                await asyncio.sleep(0.02)
                client._token = f"fresh_token_{login_calls}"
                return {"token": client._token}

            async def fake_request(method: str, url: str, **kwargs) -> Response:
                auth = kwargs["headers"].get("Authorization")
                if auth == "stale_token":
                    return Response(200, json={"code": 401, "message": "token expired"})
                if auth == "fresh_token_1":
                    return Response(200, json={"code": 200, "data": {"ok": True, "url": url}})
                return Response(200, json={"code": 401, "message": f"unexpected token {auth}"})

            mock_http = mock.MagicMock()
            mock_http.request = mock.AsyncMock(side_effect=fake_request)

            with (
                mock.patch.object(client, "_get_client", return_value=mock_http),
                mock.patch.object(client, "login", side_effect=fake_login),
            ):
                results = await asyncio.gather(
                    *[client.request("GET", f"task/t{i}/undone") for i in range(5)]
                )

            assert login_calls == 1
            assert client._token == "fresh_token_1"
            assert all(r["ok"] is True for r in results)

    @pytest.mark.asyncio
    async def test_upload_and_multipart_endpoints_retry_after_401(
        self, mock_config: mock.MagicMock, tmp_path
    ) -> None:
        """upload, multipart_form, and multipart_* all refresh token and retry on 401."""
        from openlist_mcp.tools.transfer import _FileChunkStream

        mock_config.has_totp_secret = False
        sample_file = tmp_path / "sample.bin"
        sample_file.write_bytes(b"streamed-bytes")

        async def _verify_call(invoke, http_method: str) -> None:
            with mock.patch("openlist_mcp.client.get_config", return_value=mock_config):
                client = OpenListClient()
                client._token = "expired"
                login_calls = 0

                async def fake_login(otp_code: str | None = None) -> dict:
                    nonlocal login_calls
                    login_calls += 1
                    client._token = "renewed"
                    return {"token": "renewed"}

                async def fake_http(*args, **kwargs) -> Response:
                    if kwargs["headers"].get("Authorization") == "expired":
                        # Consume async content stream on first attempt just like real httpx
                        content = kwargs.get("content")
                        if hasattr(content, "__aiter__"):
                            async for _ in content:
                                pass
                        return Response(200, json={"code": 401, "message": "expired"})
                    content = kwargs.get("content")
                    if hasattr(content, "__aiter__"):
                        collected = b"".join([c async for c in content])
                        assert collected == b"streamed-bytes"
                    return Response(200, json={"code": 200, "data": {"ok": True}})

                mock_http = mock.MagicMock()
                setattr(mock_http, http_method, mock.AsyncMock(side_effect=fake_http))

                with (
                    mock.patch.object(client, "_get_client", return_value=mock_http),
                    mock.patch.object(client, "login", side_effect=fake_login),
                ):
                    result = await invoke(client)

                assert result == {"ok": True}
                assert login_calls == 1

        await _verify_call(lambda c: c.upload("/docs", b"data", "a.txt", as_task=False), "put")
        await _verify_call(
            lambda c: c.upload("/docs", _FileChunkStream(sample_file), "s.bin", as_task=False),
            "put",
        )
        await _verify_call(
            lambda c: c.multipart_form("fs/torrent/upload_parse", "torrent", b"abc", "a.torrent"),
            "post",
        )
        await _verify_call(lambda c: c.multipart_init("/docs/a.bin", 1024), "post")
        await _verify_call(lambda c: c.multipart_chunk("up-1", 0, b"chunk"), "put")
        await _verify_call(lambda c: c.multipart_complete("up-1"), "post")
        await _verify_call(lambda c: c.multipart_status(upload_id="up-1"), "get")
        await _verify_call(lambda c: c.multipart_abort("up-1"), "post")

    @pytest.mark.asyncio
    async def test_upload_one_shot_stream_on_401_refreshes_without_uploading_empty(
        self, mock_config: mock.MagicMock
    ) -> None:
        """One-shot AsyncIterator streams cannot be replayed after 401; raise instead."""
        mock_config.has_totp_secret = False

        async def one_shot():
            yield b"payload"

        with mock.patch("openlist_mcp.client.get_config", return_value=mock_config):
            client = OpenListClient()
            client._token = "expired"

            async def fake_login(otp_code: str | None = None) -> dict:
                client._token = "renewed"
                return {"token": "renewed"}

            mock_http = mock.MagicMock()
            mock_http.put = mock.AsyncMock(
                return_value=Response(200, json={"code": 401, "message": "expired"})
            )

            with (
                mock.patch.object(client, "_get_client", return_value=mock_http),
                mock.patch.object(client, "login", side_effect=fake_login),
                pytest.raises(OpenListError, match="cannot be replayed"),
            ):
                await client.upload("/docs", one_shot(), "gen.bin", as_task=False)

            assert client._token == "renewed"
            assert mock_http.put.await_count == 1
