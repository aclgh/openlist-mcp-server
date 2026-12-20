"""OpenList MCP Tools package."""

import asyncio
import ipaddress
import posixpath
from typing import Any
from urllib.parse import urlparse

from ..config import get_config

# Internal IP ranges that should be blocked for SSRF prevention.
_PRIVATE_NETWORKS = [
    ipaddress.ip_network("127.0.0.0/8"),  # loopback
    ipaddress.ip_network("10.0.0.0/8"),  # RFC 1918
    ipaddress.ip_network("172.16.0.0/12"),  # RFC 1918
    ipaddress.ip_network("192.168.0.0/16"),  # RFC 1918
    ipaddress.ip_network("169.254.0.0/16"),  # link-local
    ipaddress.ip_network("::1/128"),  # IPv6 loopback
    ipaddress.ip_network("fc00::/7"),  # IPv6 unique-local
    ipaddress.ip_network("fe80::/10"),  # IPv6 link-local
]


def _is_private_ip(ip_str: str) -> bool:
    """Check if an IP address string belongs to a private/internal network."""
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return addr.is_unspecified or any(addr in network for network in _PRIVATE_NETWORKS)


async def _reject_internal_url(url: str) -> None:
    """Reject URLs that resolve to internal/private IP addresses (SSRF prevention)."""
    parsed = urlparse(url)
    host = parsed.hostname
    if not host:
        raise ValueError(f"URL has no hostname: {url}")

    # Direct IP check first (no DNS lookup needed)
    try:
        ipaddress.ip_address(host)
        if _is_private_ip(host):
            raise ValueError(
                f"URL points to a private/internal IP address ({host}), "
                "which is not allowed for security reasons."
            )
        return
    except ValueError:
        pass

    try:
        addrinfo = await asyncio.get_running_loop().getaddrinfo(host, None)
    except OSError as exc:
        raise ValueError(
            f"Cannot resolve hostname '{host}' for SSRF check: {exc}. "
            f"If this is a valid external host, try again or use a direct IP URL."
        ) from exc

    for info in addrinfo:
        ip_str = str(info[4][0])
        if _is_private_ip(ip_str):
            raise ValueError(
                f"URL resolves to a private/internal IP address ({ip_str}), "
                "which is not allowed for security reasons."
            )


def validate_path(path: str) -> None:
    """Validate that a path does not contain directory traversal sequences.

    Rejects paths with '..' as a path component to prevent directory traversal.
    Unlike a simple substring match, this only rejects '..' when it appears
    as a standalone component between separators, allowing legitimate names
    like 'backup..2024.tar.gz' or '/foo.v2/bar'. A single trailing slash on
    directory paths (e.g. '/downloads/') is accepted.
    """
    if not path:
        raise ValueError("Path must not be empty")

    normalized_separators = path.replace("\\", "/")

    # Check each path component - reject only exact '..', not filenames containing '..'
    parts = normalized_separators.split("/")
    if ".." in parts:
        raise ValueError(f"Path must not contain directory traversal: {path}")

    if normalized_separators == "/":
        return

    if "//" in normalized_separators:
        raise ValueError(f"Path must not contain unsafe path components: {path}")

    # Allow a single trailing slash (e.g. "/downloads/"), while still rejecting
    # dot segments ("/foo/./bar", "/foo/.") and duplicate slashes.
    candidate = (
        normalized_separators[:-1] if normalized_separators.endswith("/") else normalized_separators
    )

    # OpenList paths are URL/POSIX-style paths, even when the MCP server runs on Windows.
    normalized = posixpath.normpath(candidate)
    if candidate != normalized:
        raise ValueError(f"Path must not contain unsafe path components: {path}")


def enforce_path_allowed(path: str) -> None:
    """Validate a path and enforce optional MCP path allowlist."""
    validate_path(path)
    config = get_config()
    allowed_paths = config.allowed_paths
    if not allowed_paths:
        return

    normalized = path.replace("\\", "/")
    if normalized != "/":
        normalized = posixpath.normpath(normalized)

    for allowed in allowed_paths:
        if allowed == "/" or normalized == allowed or normalized.startswith(f"{allowed}/"):
            return
    raise PermissionError(
        f"Path is outside OPENLIST_ALLOWED_PATHS: {path}. Allowed paths: {', '.join(allowed_paths)}"
    )


def enforce_writable(operation: str) -> None:
    """Block write/high-impact tools when OPENLIST_READONLY is enabled."""
    if get_config().read_only:
        raise PermissionError(f"{operation} is disabled because OPENLIST_READONLY is enabled")


def validate_name(name: str) -> None:
    """Validate that a name is a single file/folder name, not a path."""
    if not name:
        raise ValueError("Name must not be empty")
    if name in (".", ".."):
        raise ValueError(f"Name must not be current or parent directory: {name}")
    if "/" in name or "\\" in name:
        raise ValueError(f"Name must not contain path separators: {name}")


def normalize_names(names: list[str] | str) -> list[str]:
    """Normalize and validate one or more filename-only values."""
    if isinstance(names, str):
        name_list = [name.strip() for name in names.split(",") if name.strip()]
    else:
        name_list = [name.strip() for name in names if name.strip()]

    for name in name_list:
        validate_name(name)
    return name_list


def validate_pagination(page: int, per_page: int, max_per_page: int = 200) -> None:
    """Validate pagination values before forwarding them to OpenList."""
    if page < 1:
        raise ValueError("page must be greater than or equal to 1")
    if per_page < 1 or per_page > max_per_page:
        raise ValueError(f"per_page must be between 1 and {max_per_page}")


_LIST_PAGE_SIZE = 200
_MAX_LIST_PAGES = 500


def _is_dir_item(item: dict[str, Any]) -> bool:
    """Return True if an OpenList fs/list entry represents a directory."""
    is_dir = item.get("is_dir")
    if isinstance(is_dir, bool):
        return is_dir
    return item.get("type") in (1, "dir", "folder")


async def _list_items(
    client: Any,
    path: str,
    password: str = "",
    *,
    raise_on_error: bool = False,
) -> list[dict[str, Any]]:
    """List all items in a directory across all pages.

    Args:
        client: OpenListClient instance.
        path: Directory path to list.
        password: Password if the directory is protected.
        raise_on_error: If True, propagate request errors or page-limit truncation
            instead of returning partial/empty results.
    """
    all_items: list[dict[str, Any]] = []
    page = 1

    while page <= _MAX_LIST_PAGES:
        try:
            data = await client.request(
                "POST",
                "fs/list",
                json={
                    "path": path,
                    "page": page,
                    "per_page": _LIST_PAGE_SIZE,
                    "password": password,
                },
            )
        except Exception:
            if raise_on_error:
                raise
            return all_items

        if not isinstance(data, dict):
            break

        items = data.get("content")
        if items is None:
            items = data.get("value", [])
        if not isinstance(items, list) or not items:
            break

        all_items.extend(items)

        total = data.get("total")
        if isinstance(total, int) and total >= 0:
            if len(all_items) >= total:
                return all_items
        elif len(items) < _LIST_PAGE_SIZE:
            return all_items

        page += 1

    if raise_on_error and page > _MAX_LIST_PAGES:
        raise RuntimeError(
            f"Directory listing for '{path}' exceeded safety limit of {_MAX_LIST_PAGES} pages."
        )

    return all_items


def _human_size(size_bytes: int) -> str:
    """Format a byte count as a human-readable string."""
    if size_bytes == 0:
        return "0 B"
    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    i = 0
    size = float(size_bytes)
    while size >= 1024 and i < len(units) - 1:
        size /= 1024
        i += 1
    return f"{size:.1f} {units[i]}"
