"""Share management tools for OpenList MCP Server."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from .._compat import (
    ADDITIVE,
    ADDITIVE_IDEMPOTENT,
    DESTRUCTIVE_IDEMPOTENT,
    READ_ONLY,
    FastMCP,
)
from ..client import get_client
from . import enforce_path_allowed, enforce_writable, validate_pagination

_RELATIVE_EXPIRES_RE = re.compile(
    r"^\+\s*(?:(?P<weeks>\d+)w)?\s*(?:(?P<days>\d+)d)?\s*(?:(?P<hours>\d+)h)?"
    r"\s*(?:(?P<minutes>\d+)m)?\s*(?:(?P<seconds>\d+)s)?$",
    re.IGNORECASE,
)

# Fields accepted by OpenList POST /api/share/update (full-record replacement).
_SHARE_UPDATE_FIELDS = (
    "files",
    "expires",
    "pwd",
    "max_accessed",
    "disabled",
    "remark",
    "readme",
    "header",
    "order_by",
    "order_direction",
    "extract_folder",
    "accessed",
    "creator",
)


def _normalize_expires(expires: str) -> str:
    """Convert relative durations (e.g. '+7d', '+24h', '+1d12h') or ISO 8601 into RFC 3339."""
    raw = expires.strip()
    if raw.startswith("+"):
        match = _RELATIVE_EXPIRES_RE.match(raw)
        if not match or not any(match.groupdict().values()):
            raise ValueError(
                f"Invalid relative expiration '{expires}'. "
                "Use formats like '+7d', '+24h', '+30m', '+2w', or '+1d12h'."
            )
        delta = timedelta(
            weeks=int(match.group("weeks") or 0),
            days=int(match.group("days") or 0),
            hours=int(match.group("hours") or 0),
            minutes=int(match.group("minutes") or 0),
            seconds=int(match.group("seconds") or 0),
        )
        if delta <= timedelta(0):
            raise ValueError(f"Relative expiration must be greater than zero: '{expires}'")
        return (datetime.now(timezone.utc) + delta).strftime("%Y-%m-%dT%H:%M:%SZ")

    iso_candidate = f"{raw[:-1]}+00:00" if raw.endswith("Z") else raw
    try:
        dt = datetime.fromisoformat(iso_candidate)
    except ValueError as exc:
        raise ValueError(
            f"Invalid expiration time '{expires}'. "
            "Use ISO 8601 (e.g. '2026-12-31T23:59:59Z') or relative duration (e.g. '+7d')."
        ) from exc
    if dt.tzinfo is None:
        return f"{raw}Z"
    return raw


def register_share_tools(mcp: FastMCP) -> None:
    """Register share management MCP tools."""

    @mcp.tool(annotations=ADDITIVE)
    async def create_share(
        files: list[str],
        pwd: str = "",
        expires: str = "",
        max_accessed: int = 0,
        remark: str = "",
    ) -> str:
        """Create share link(s) for one or more files or folders.

        Each item in files should be a full path on OpenList (e.g. "/documents/report.pdf").
        You can share multiple items in a single share link.

        Args:
            files: List of file/folder paths to include in the share (e.g. ["/docs/report.pdf", "/docs/images"]).
            pwd: Optional password to protect the share link.
            expires: Optional expiration time (ISO 8601 format, e.g. "2026-12-31T23:59:59Z"
                     or relative like "+7d", "+24h", "+30m"). Leave empty for no expiration.
            max_accessed: Maximum number of times the share can be accessed (0 = unlimited).
            remark: Optional remark or note for the share link.

        Returns:
            JSON string with share details including the share URL/id.
        """
        if not files:
            return json.dumps(
                {"ok": False, "error": "At least one file must be specified to create a share."},
                ensure_ascii=False,
            )
        if max_accessed < 0:
            raise ValueError("max_accessed must be greater than or equal to 0")
        for f in files:
            enforce_path_allowed(f)
        enforce_writable("create_share")

        body: dict[str, Any] = {"files": files}
        if pwd:
            body["pwd"] = pwd
        if expires.strip():
            body["expires"] = _normalize_expires(expires)
        if max_accessed > 0:
            body["max_accessed"] = max_accessed
        if remark:
            body["remark"] = remark

        client = await get_client()
        data = await client.request("POST", "share/create", json=body)
        return json.dumps(data, indent=2, ensure_ascii=False)

    @mcp.tool(annotations=READ_ONLY)
    async def get_share_info(share_id: str) -> str:
        """Get detailed information about a specific share link.

        Args:
            share_id: The unique ID of the share to query.

        Returns:
            JSON string with share details.
        """
        client = await get_client()
        data = await client.request("GET", "share/get", params={"id": share_id})
        return json.dumps(data, indent=2, ensure_ascii=False)

    @mcp.tool(annotations=READ_ONLY)
    async def list_shares(page: int = 1, per_page: int = 50) -> str:
        """List all existing share links.

        Args:
            page: Page number for pagination. Defaults to 1.
            per_page: Number of items per page (max 200). Defaults to 50.

        Returns:
            JSON string containing share list with id, path, password status, expiration, etc.
        """
        validate_pagination(page, per_page)
        client = await get_client()
        data = await client.request(
            "GET",
            "share/list",
            params={"page": page, "per_page": per_page},
        )
        return json.dumps(data, indent=2, ensure_ascii=False)

    @mcp.tool(annotations=DESTRUCTIVE_IDEMPOTENT)
    async def update_share(
        share_id: str,
        files: list[str] | None = None,
        pwd: str | None = None,
        expires: str | None = None,
        max_accessed: int | None = None,
        remark: str | None = None,
    ) -> str:
        """Update an existing share link's settings.

        Reads the current share first and merges only the provided fields so
        omitted settings survive. Pass "" for pwd, expires, or remark to clear
        them, and pass 0 for max_accessed to remove the access limit.

        Args:
            share_id: The unique ID of the share to update.
            files: Updated list of file/folder paths (at least one item). Omit to keep existing.
            pwd: New password. Omit (None) to keep existing; pass "" to remove password.
            expires: New expiration time (ISO 8601 or relative like "+7d").
                     Omit (None) to keep existing; pass "" to clear expiration.
            max_accessed: New max access count (0 = unlimited). Omit (None or -1) to keep existing.
            remark: New remark. Omit (None) to keep existing; pass "" to clear remark.

        Returns:
            Success or error message.
        """
        enforce_writable("update_share")
        if max_accessed is not None and max_accessed < -1:
            raise ValueError("max_accessed must be >= 0 (or None/-1 to keep existing)")
        if files is not None:
            if not files:
                return json.dumps(
                    {"ok": False, "error": "At least one file must be specified for a share."},
                    ensure_ascii=False,
                )
            for f in files:
                enforce_path_allowed(f)

        normalized_expires: str | None = None
        if expires is not None and expires.strip():
            normalized_expires = _normalize_expires(expires)

        client = await get_client()
        existing = await client.request("GET", "share/get", params={"id": share_id})

        body: dict[str, Any] = {"id": share_id}
        if isinstance(existing, dict):
            for key in _SHARE_UPDATE_FIELDS:
                if key not in existing:
                    continue
                val = existing[key]
                # OpenList's *time.Time rejects empty string ""; normalize to None/omit.
                if key == "expires" and val == "":
                    val = None
                body[key] = val

        if files is not None:
            body["files"] = files
        elif not body.get("files"):
            return json.dumps(
                {
                    "ok": False,
                    "error": (
                        f"Share '{share_id}' not found or has no files. "
                        "Please provide the files parameter explicitly."
                    ),
                },
                ensure_ascii=False,
            )

        if pwd is not None:
            body["pwd"] = pwd
        if expires is not None:
            body["expires"] = normalized_expires
        if max_accessed is not None and max_accessed >= 0:
            body["max_accessed"] = max_accessed
        if remark is not None:
            body["remark"] = remark

        await client.request("POST", "share/update", json=body)
        return f"Share updated successfully: {share_id}"

    @mcp.tool(annotations=DESTRUCTIVE_IDEMPOTENT)
    async def delete_share(share_id: str, confirm: bool = False) -> str:
        """Delete a share link permanently.

        Unlike disable_share, this removes the share entirely and cannot be undone.

        Args:
            share_id: The unique ID of the share to delete.
            confirm: Must be true to actually delete the share. Defaults to false.

        Returns:
            Success message or confirmation-required message.
        """
        if not confirm:
            return "⚠️ Share deletion not performed. Re-run with confirm=true to delete it."
        enforce_writable("delete_share")
        client = await get_client()
        await client.request("POST", "share/delete", params={"id": share_id})
        return f"Share deleted successfully: {share_id}"

    @mcp.tool(annotations=ADDITIVE_IDEMPOTENT)
    async def enable_share(share_id: str) -> str:
        """Enable a previously disabled share link.

        Args:
            share_id: The unique ID of the share to enable.

        Returns:
            Success or error message.
        """
        enforce_writable("enable_share")
        client = await get_client()
        await client.request("POST", "share/enable", params={"id": share_id})
        return f"Share enabled successfully: {share_id}"

    @mcp.tool(annotations=DESTRUCTIVE_IDEMPOTENT)
    async def disable_share(share_id: str) -> str:
        """Disable (cancel) a share link temporarily without deleting it.

        The share can be re-enabled later using enable_share.

        Args:
            share_id: The unique ID of the share to disable.

        Returns:
            Success or error message.
        """
        enforce_writable("disable_share")
        client = await get_client()
        await client.request("POST", "share/disable", params={"id": share_id})
        return f"Share disabled successfully: {share_id}"
