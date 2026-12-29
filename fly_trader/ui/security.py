"""The console has no login: it trusts whoever can reach its port, which is 127.0.0.1 (or a port published on 127.0.0.1).
That alone does not stop a web page open in the operator's browser from talking to it, or limit what a remote/HTTPS
session can invoke, so every request is checked:

- **Host** must be a loopback name (or one listed in CONSOLE_ALLOWED_HOSTS): a DNS-rebinding page arrives with its own
  domain in Host and is refused.
- **State-changing requests** (anything but GET/HEAD/OPTIONS) need the ``X-Fly-Console: 1`` header — a cross-site page
  cannot send it without a CORS preflight this server never approves — and, when the browser says where they come from
  (Origin, Sec-Fetch-Site), they must come from this origin (including scheme).
- **Remote / HTTPS restriction** (no login token): when a request arrives over HTTPS (or forwarded HTTPS with
  CONSOLE_TRUST_PROXY=1) or via a non-loopback Host, ``POST /api/action/<name>`` permits only ``REMOTE_ALLOWED_ACTIONS``.
- **WebSockets** are not covered by CORS at all, so their Origin (scheme + host) and Sec-Fetch-Site must match.
- **Reads of the API** from another site are refused as well (Sec-Fetch-Site / Origin): it could not read them, but it
  could keep the console busy computing them.
"""
from __future__ import annotations

import contextvars
import ipaddress
import json
from urllib.parse import unquote, urlsplit

from .. import config

LOOPBACK = {"localhost", "127.0.0.1", "::1"}
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
HEADER = "x-fly-console"
REMOTE_ALLOWED_ACTIONS = frozenset({"processes.start", "processes.stop", "safety.withdraw"})

_remote_restricted: contextvars.ContextVar[bool] = contextvars.ContextVar("_remote_restricted", default=True)


def _valid_port(port_str: str) -> bool:
    if not port_str or not port_str.isascii() or not port_str.isdigit():
        return False
    port = int(port_str)
    return 1 <= port <= 65535


def _hostname(host: str) -> str:
    """Parse RFC 3986 Host header (``host[:port]`` or ``[ipv6][:port]``), returning ``""`` on any malformed input."""
    if not isinstance(host, str):
        return ""
    host = host.strip().lower()
    if not host:
        return ""
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in host):
        return ""
    if any(ch in host for ch in ("@", "/", "\\", "?", "#")):
        return ""
    if host.startswith("["):
        end = host.find("]")
        if end <= 1:
            return ""
        interior = host[1:end]
        rest = host[end + 1:]
        if rest != "":
            if not rest.startswith(":") or not _valid_port(rest[1:]):
                return ""
        if "%" in interior:
            return ""
        try:
            return str(ipaddress.IPv6Address(interior))
        except ValueError:
            return ""
    if "[" in host or "]" in host:
        return ""
    colons = host.count(":")
    if colons > 1:
        return ""
    if colons == 1:
        name, port_str = host.split(":", 1)
        if not name or not _valid_port(port_str):
            return ""
        return name
    return host


def _headers(scope) -> dict[str, str]:
    return {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}


def _forwarded_proto(headers: dict[str, str]) -> str:
    """Return the rightmost non-empty X-Forwarded-Proto entry (appended by the trusted reverse proxy)."""
    parts = [p.strip().lower() for p in headers.get("x-forwarded-proto", "").split(",") if p.strip()]
    return parts[-1] if parts else ""


def _is_loopback_peer(scope) -> bool:
    """Verify the actual TCP peer IP from ASGI ``scope['client']`` (fails closed as remote if absent/invalid)."""
    client = scope.get("client") if isinstance(scope, dict) else None
    if not client or not isinstance(client, (tuple, list)) or len(client) < 1 or client[0] is None:
        return False
    ip_str = str(client[0]).strip()
    if not ip_str:
        return False
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(ip.is_loopback)


def _effective_scheme(scope, headers: dict[str, str]) -> str:
    if config.CONSOLE_TRUST_PROXY:
        xfp = _forwarded_proto(headers)
        if xfp == "wss":
            return "https"
        if xfp == "ws":
            return "http"
        if xfp in ("http", "https"):
            return xfp
    raw = str(scope.get("scheme") or "http").lower()
    if raw == "wss":
        return "https"
    if raw == "ws":
        return "http"
    return raw


def allowed_hosts() -> set[str]:
    return LOOPBACK | {h.strip().lower() for h in (config.env_str("CONSOLE_ALLOWED_HOSTS") or "").split(",") if h.strip()}


def is_remote_restricted(scope) -> bool:
    """True when the request came from a non-loopback peer, over HTTPS (or trusted proxy HTTPS), or a non-loopback Host."""
    if not _is_loopback_peer(scope):
        return True
    headers = _headers(scope)
    if str(scope.get("scheme") or "").lower() in ("https", "wss"):
        return True
    if _hostname(headers.get("host", "")) not in LOOPBACK:
        return True
    if config.CONSOLE_TRUST_PROXY:
        if _forwarded_proto(headers) in ("https", "wss"):
            return True
    return False


def is_action_allowed(scope, action_name: str) -> bool:
    """Whether ``POST /api/action/<action_name>`` is allowed under this request's origin/transport scope."""
    if not is_remote_restricted(scope):
        return True
    return action_name in REMOTE_ALLOWED_ACTIONS


def set_current_remote_restricted(restricted: bool) -> contextvars.Token:
    return _remote_restricted.set(bool(restricted))


def reset_current_remote_restricted(token: contextvars.Token) -> None:
    _remote_restricted.reset(token)


def current_remote_restricted() -> bool:
    return bool(_remote_restricted.get())


def same_origin(origin: str | None, host: str, scheme: str | None = None) -> bool:
    if not origin:
        return True                                    # not a browser (curl, tests): nothing to forge
    if origin == "null":
        return False
    parsed = urlsplit(origin)
    if parsed.scheme not in ("http", "https") or parsed.username or parsed.password:
        return False
    if scheme is not None:
        exp = "https" if scheme.lower() in ("https", "wss") else "http"
        if parsed.scheme.lower() != exp:
            return False
    return parsed.netloc.lower() == host.strip().lower()


def refusal(scope) -> str | None:
    """Why this request is refused, or None."""
    headers = _headers(scope)
    host = headers.get("host", "")
    if _hostname(host) not in allowed_hosts():
        return f"host {host!r} is not allowed (set CONSOLE_ALLOWED_HOSTS to reach the console by that name)"
    origin = headers.get("origin")
    eff_scheme = _effective_scheme(scope, headers)
    if scope["type"] == "websocket":
        if not same_origin(origin, host, scheme=eff_scheme):
            return "cross-origin WebSocket refused"
        sfs = headers.get("sec-fetch-site")
        if sfs and sfs not in ("same-origin", "none"):
            return "cross-site WebSocket refused"
        return None
    path = scope.get("path", "")
    if scope.get("method", "GET") in SAFE_METHODS:
        # a page elsewhere cannot read the answers, but it could still make the console compute them (the expensive topics
        # would tie up the threads every control needs): the API answers only this origin's own requests
        if path.startswith("/api/") and (headers.get("sec-fetch-site") in ("cross-site", "same-site") or not same_origin(origin, host, scheme=eff_scheme)):
            return "cross-site read of the API refused"
        return None
    if headers.get(HEADER) != "1":
        return f"missing {HEADER} header"
    if not same_origin(origin, host, scheme=eff_scheme):
        return "cross-origin request refused"
    if headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
        return "cross-site request refused"
    if path.startswith("/api/action/"):
        action_name = unquote(path[len("/api/action/"):])
        if is_remote_restricted(scope) and action_name not in REMOTE_ALLOWED_ACTIONS:
            return f"action {action_name!r} is not allowed on remote or HTTPS connections"
    return None


class Guard:
    """ASGI middleware applying ``refusal`` to every HTTP request and WebSocket."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        why = refusal(scope)
        if why is None:
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008, "reason": why[:120]})
            return
        body = json.dumps({"ok": False, "error": why}).encode()
        await send({"type": "http.response.start", "status": 403,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})
