"""API keys.

* ``CHS_API_KEY`` (optional) guards the ordinary APIs that clients and experiments use.
* ``CHS_ADMIN_KEY`` (optional) guards administration: switching services on and off, reading
  logs, raw device commands, and choosing which Home Assistant devices experiments may see or
  control. The admin key is also accepted wherever the ordinary key is.

  When no admin key is set, admin requests are accepted only from the server PC itself
  (a loopback client address), so the console works locally with no setup and LAN machines
  cannot change anything administrative.

Flows call services in-process (httpx's ASGI transport). Those requests carry
``scope["chs.internal"]``, set to a token minted at startup (``app.state.core_internal_token``);
nothing outside the process can set a scope key. The token counts as the ordinary API key, never
as admin.

Keys can be sent as headers or, for clients that can't set headers (EventSource, WebSocket),
as query parameters:

=========  =====================================================  ==================
key        headers                                                query
=========  =====================================================  ==================
ordinary   ``X-API-Key``, ``Authorization: Bearer``               ``?api_key=``
admin      ``X-Admin-Key`` (or the admin key in either of those)  ``?admin_key=``
=========  =====================================================  ==================
"""

from __future__ import annotations

import hmac
import ipaddress

from fastapi import HTTPException, Request, WebSocket, status


def _provided_key(headers, query_params) -> str | None:
    key = headers.get("x-api-key")
    if key:
        return key
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return query_params.get("api_key")


def _provided_admin_keys(headers, query_params) -> list[str]:
    keys = [headers.get("x-admin-key"), query_params.get("admin_key"), _provided_key(headers, query_params)]
    return [k for k in keys if k]


def _same(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode(), b.encode())


def _matches(expected: str | None, provided: str | None) -> bool:
    if not expected:
        return True
    return bool(provided) and _same(provided, expected)


def _is_loopback(host: str | None) -> bool:
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False


def _admin(settings, headers, query_params, client_host: str | None) -> bool:
    expected = getattr(settings, "admin_key", None)
    if expected:
        return any(_same(k, expected) for k in _provided_admin_keys(headers, query_params))
    return _is_loopback(client_host)


def _internal(conn) -> bool:
    """True for an in-process request from a flow (see the module docstring). Grants API-key level only."""
    token = getattr(conn.app.state, "core_internal_token", None)
    provided = conn.scope.get("chs.internal")
    return bool(token) and isinstance(provided, str) and hmac.compare_digest(provided, token)


def is_admin(request: Request) -> bool:
    """True when this request carries the admin key (or, with no admin key set, comes from this PC)."""
    settings = request.app.state.settings
    return _admin(settings, request.headers, request.query_params, request.client.host if request.client else None)


def require_api_key(request: Request) -> None:
    settings = request.app.state.settings
    if _matches(settings.api_key, _provided_key(request.headers, request.query_params)) or _internal(request):
        return
    if getattr(settings, "admin_key", None) and is_admin(request):
        return
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={"code": "unauthorized", "message": "missing or invalid API key"},
    )


def require_admin(request: Request) -> None:
    if is_admin(request):
        return
    settings = request.app.state.settings
    if getattr(settings, "admin_key", None):
        message = "this needs the admin key (X-Admin-Key header or ?admin_key=)"
    else:
        message = ("admin actions are only allowed from the server PC itself while CHS_ADMIN_KEY is unset; "
                   "set CHS_ADMIN_KEY to allow them from the LAN")
    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail={"code": "admin_required", "message": message})


def websocket_authorized(websocket: WebSocket) -> bool:
    settings = websocket.app.state.settings
    if _matches(settings.api_key, _provided_key(websocket.headers, websocket.query_params)) or _internal(websocket):
        return True
    host = websocket.client.host if websocket.client else None
    return bool(getattr(settings, "admin_key", None)) and _admin(settings, websocket.headers, websocket.query_params, host)
