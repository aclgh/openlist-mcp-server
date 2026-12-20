"""Authentication tools for OpenList MCP Server."""

from __future__ import annotations

import json

from .._compat import (
    ADDITIVE_IDEMPOTENT,
    DESTRUCTIVE_IDEMPOTENT,
    READ_ONLY,
    FastMCP,
)
from ..client import OpenList2FAError, OpenListError, _generate_totp, get_client
from ..config import get_config
from . import enforce_path_allowed, enforce_writable


def register_auth_tools(mcp: FastMCP) -> None:
    """Register authentication and current-user MCP tools."""

    @mcp.tool(annotations=ADDITIVE_IDEMPOTENT)
    async def login(otp_code: str = "") -> str:
        """Login to OpenList server using configured credentials.

        If OPENLIST_TOTP_SECRET is configured, the TOTP code will be generated
        automatically and you do not need to provide otp_code.

        If the OpenList account has two-factor authentication (2FA) enabled
        and no OPENLIST_TOTP_SECRET is set, you must provide the TOTP code
        from your authenticator app.

        Args:
            otp_code: TOTP code for 2FA. Leave empty if OPENLIST_TOTP_SECRET
                      is configured or 2FA is not enabled.

        Returns:
            A success message with user info if login is successful.
        """
        config = get_config()
        client = await get_client()
        resolved_otp = otp_code.strip() or None
        if resolved_otp is None and config.has_totp_secret:
            resolved_otp = _generate_totp(config.totp_secret)
        try:
            await client.login(otp_code=resolved_otp)
            return "Login successful. Token acquired."
        except OpenList2FAError:
            if config.has_totp_secret:
                return (
                    "Auto-generated TOTP code was rejected. "
                    "Please check your OPENLIST_TOTP_SECRET value."
                )
            return (
                "2FA is enabled on this OpenList account. "
                "Please re-run login with your TOTP code:\n\n"
                'login(otp_code="123456")'
            )
        except OpenListError as exc:
            return f"Login failed: {exc.message}"

    @mcp.tool(annotations=DESTRUCTIVE_IDEMPOTENT)
    async def logout() -> str:
        """Logout from the OpenList server and invalidate the current token.

        After logout, the next API call will trigger automatic re-login
        using configured credentials.
        """
        client = await get_client()
        await client.request("GET", "auth/logout")
        client.clear_token()
        return "Logged out successfully. Token invalidated."

    @mcp.tool(annotations=READ_ONLY)
    async def get_me() -> str:
        """Get the current authenticated user's profile information.

        Returns user details including username, role, permissions, and 2FA status.
        """
        client = await get_client()
        data = await client.request("GET", "me")
        return json.dumps(data, indent=2, ensure_ascii=False)

    @mcp.tool(annotations=DESTRUCTIVE_IDEMPOTENT)
    async def update_current_user(
        password: str = "",
        old_password: str = "",
        base_path: str = "",
        confirm: bool = False,
    ) -> str:
        """Update the current user's profile (password, base path).

        At least one field must be provided. Changing password requires
        both old_password and password.

        Args:
            password: New password (if changing).
            old_password: Current password (required when changing password).
            base_path: New base path for the user's storage scope.
            confirm: Must be true to actually update profile. Defaults to false.

        Returns:
            Success or error message.
        """
        if not confirm:
            return (
                "⚠️ Profile update not performed. Re-run with confirm=true to update your profile."
            )
        if not password and not base_path:
            return "Nothing to update. Provide at least one field."
        enforce_writable("update_current_user")
        body: dict[str, str] = {}
        if password:
            if not old_password:
                return "old_password is required when changing password."
            body["password"] = password
            body["old_password"] = old_password
        if base_path:
            enforce_path_allowed(base_path)
            body["base_path"] = base_path
        client = await get_client()
        await client.request("POST", "me/update", json=body)
        if password:
            get_config().password = password
            if hasattr(client, "update_password"):
                client.update_password(password)
        msg = []
        if password:
            msg.append("password changed")
        if base_path:
            msg.append(f'base_path set to "{base_path}"')
        return f"Profile updated: {', '.join(msg)}."


def register_public_tools(mcp: FastMCP) -> None:
    """Register public (no-auth) MCP tools."""

    @mcp.tool(annotations=READ_ONLY)
    async def get_public_settings() -> str:
        """Get public settings of the OpenList server.

        Returns information about what authentication methods are available,
        share settings, and other public configuration.

        Returns:
            JSON string of public settings.
        """
        client = await get_client()
        data = await client.request("GET", "public/settings", require_auth=False)
        return json.dumps(data, indent=2, ensure_ascii=False)
