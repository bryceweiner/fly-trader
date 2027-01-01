"""fly-trader operator console: one process that hosts the worker threads (ops/supervisor.py) and serves the React
dashboard (console/, built into ui/static/console), its JSON API and the WebSocket that keeps every page live.

It never runs trading logic itself: every control writes a Postgres row or signals a worker thread. Routes:
  /ws                          the WebSocket (hub.py)
  /api/meta                    what this install has turned on (markets, Kalshi) — the menu reads it
  /api/topic/<name>?params=    one read, the same function the WebSocket pushes
  /api/action/<name>           one write (POST, JSON body)
  /api/brain/...               the brain view's binary files (activity per minute, a neuron's history)
  /static/brain/...            the neuron geometry (generated into ui/static/brain)
  everything else              the dashboard (index.html; React routes the path)
"""
from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.staticfiles import StaticFiles

from .. import config
from ..agent import live_first
from ..logging_setup import scrub
from . import runtime
from .hub import ACTIONS, MAX_PARAMS_BYTES, MAX_WS_CLIENTS, ActionError, Hub, run_action, run_topic
from .jsonio import dumps, loads
from .security import Guard, REMOTE_ALLOWED_ACTIONS, is_action_allowed, is_remote_restricted

log = logging.getLogger(__name__)
MAX_BODY_BYTES = 65_536
SECURITY_HEADERS = (
    (b"x-frame-options", b"DENY"),
    (b"content-security-policy", b"default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; object-src 'none'; base-uri 'self'"),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
)


class SecurityHeaders:
    """ASGI middleware setting strict security headers on every HTTP response."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers") or [])
                existing = {k.lower() for k, _ in headers}
                for k, v in SECURITY_HEADERS:
                    if k not in existing:
                        headers.append((k, v))
                message = {**message, "headers": headers}
            await send(message)

        return await self.app(scope, receive, send_with_headers)


async def _read_bounded_body(request: Request, limit: int = MAX_BODY_BYTES) -> bytes | None:
    """Read request body up to ``limit`` bytes; returns ``None`` if oversized."""
    cl = request.headers.get("content-length")
    if cl is not None:
        try:
            if int(cl) > limit:
                return None
        except ValueError:
            raise ValueError("invalid content-length") from None
    chunks = bytearray()
    async for chunk in request.stream():
        if len(chunks) + len(chunk) > limit:
            return None
        chunks.extend(chunk)
    return bytes(chunks)
STATIC_DIR = Path(__file__).parent / "static"
CONSOLE_DIR = STATIC_DIR / "console"
GEOMETRY_DIR = STATIC_DIR / "brain"
NOT_BUILT = """<!doctype html><meta charset="utf-8"><title>fly-trader</title>
<body style="background:#16141a;color:#eee;font:16px system-ui;padding:3rem">
<h1>The console is not built</h1><p>Build it once: <code>cd console &amp;&amp; npm ci &amp;&amp; npm run build</code>
(it writes fly_trader/ui/static/console). The workers are running regardless.</p>"""


class JSONBytes(Response):
    media_type = "application/json"

    def render(self, content) -> bytes:
        return dumps(content)


def create_app(*, hosts_workers: bool = True) -> FastAPI:
    runtime.HOSTS_WORKERS = hosts_workers
    from . import api  # noqa: F401  (registers every topic and action)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        hub = app.state.hub = Hub(); loop = asyncio.get_running_loop()
        poke = lambda: loop.call_soon_threadsafe(hub.poke)     # noqa: E731  a live order booked or marked: every panel now
        live_first.on_change(poke)
        try:
            yield
        finally:
            live_first.off_change(poke)
            app.state.hub.close()
            if hosts_workers:
                await stop_workers()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None, default_response_class=JSONBytes)
    app.add_middleware(Guard)
    app.add_middleware(SecurityHeaders)

    @app.get("/api/meta")
    async def meta(request: Request):
        restricted = is_remote_restricted(request.scope)
        data = await _in_thread(request, api.meta.meta, {"remote_restricted": restricted})
        if isinstance(data, Response):
            return data
        return {
            **data,
            "remote_restricted": restricted,
            "allowed_actions": sorted(REMOTE_ALLOWED_ACTIONS) if restricted else sorted(ACTIONS),
        }

    @app.get("/api/topic/{name}")
    async def get_topic(name: str, request: Request, params: str | None = None):
        if params is not None and len(params.encode("utf-8")) > MAX_PARAMS_BYTES:
            return JSONResponse({"ok": False, "error": f"params too large (max {MAX_PARAMS_BYTES} bytes)"}, status_code=413)
        try:
            p = loads(params) if params else {}
        except ValueError:
            return JSONResponse({"ok": False, "error": "params must be JSON"}, status_code=400)
        parsed = p if isinstance(p, dict) else {}
        if name == "meta":
            parsed = {"remote_restricted": is_remote_restricted(request.scope)}
        return await _in_thread(request, run_topic, name, parsed)

    @app.post("/api/action/{name}")
    async def post_action(name: str, request: Request):
        restricted = is_remote_restricted(request.scope)
        if not is_action_allowed(request.scope, name):
            return JSONResponse({"ok": False, "error": f"action {name!r} is not allowed on remote or HTTPS connections"}, status_code=403)
        try:
            raw = await _read_bounded_body(request, MAX_BODY_BYTES)
        except ValueError:
            return JSONResponse({"ok": False, "error": "invalid Content-Length header"}, status_code=400)
        if raw is None:
            return JSONResponse({"ok": False, "error": f"body too large (max {MAX_BODY_BYTES} bytes)"}, status_code=413)
        try:
            body = loads(raw or b"{}")
        except ValueError:
            return JSONResponse({"ok": False, "error": "body must be JSON"}, status_code=400)
        res = await _in_thread(
            request,
            lambda n, b, r: run_action(n, b, remote_restricted=r),
            name,
            body if isinstance(body, dict) else {},
            restricted,
            executor=request.app.state.hub.control_executor,
        )
        if isinstance(res, Response):
            return res
        request.app.state.hub.poke()
        return {"ok": True, **res}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        if len(websocket.app.state.hub.clients) >= MAX_WS_CLIENTS:
            await websocket.close(code=1013, reason="too many clients")
            return
        await websocket.accept()
        await websocket.app.state.hub.serve(websocket)

    api.brain.routes(app)
    app.mount("/static/brain", StaticFiles(directory=GEOMETRY_DIR, check_dir=False), name="brain")
    app.mount("/assets", StaticFiles(directory=CONSOLE_DIR / "assets", check_dir=False), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    async def spa(path: str):
        if path.startswith(("api/", "ws", "static/")):
            return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
        f = CONSOLE_DIR / path
        if path and ".." not in path and f.is_file() and f.resolve().is_relative_to(CONSOLE_DIR.resolve()):
            return FileResponse(f)                 # favicon, fonts and images at the build's root
        index = CONSOLE_DIR / "index.html"
        if not index.exists():
            return HTMLResponse(NOT_BUILT)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    return app


async def stop_workers() -> None:
    """Stop every worker thread and drain any lazily constructed live mirrors. Runs in the app's shutdown, because
    uvicorn re-raises the SIGTERM it caught once the server has stopped: code after uvicorn.run() never runs on a signal."""
    import asyncio
    from ..ops import supervisor
    if supervisor._SUP is not None:
        await asyncio.to_thread(supervisor._SUP.stop_all)
    try:
        await asyncio.to_thread(live_first.stop_mirrors)
    except Exception:
        log.exception("failed to stop live mirrors during shutdown")


async def _in_thread(request: Request, fn, *args, executor=None):
    """Run a read or a write in the hub's threads (psycopg is synchronous); refusals and errors become JSON with a status."""
    import asyncio
    loop = asyncio.get_running_loop()
    pool = executor if executor is not None else request.app.state.hub.executor
    try:
        return await loop.run_in_executor(pool, fn, *args)
    except runtime.ObserverMode as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=409)
    except ActionError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=e.status)
    except Exception as e:
        log.exception("console request failed")
        return JSONResponse({"ok": False, "error": scrub(f"{type(e).__name__}: {e}")[:600]}, status_code=500)


def default_host() -> str:
    """CONSOLE_HOST, else 127.0.0.1 — except inside a container, where the console must listen on the container's own
    interface for the published port to reach it (compose publishes it on the host's 127.0.0.1 only). Decided here, not in
    the image: a self-updated install keeps its old image and only receives this code."""
    h = config.env_str("CONSOLE_HOST")
    if h:
        return h
    return "0.0.0.0" if Path("/.dockerenv").exists() or Path("/run/.containerenv").exists() else "127.0.0.1"


def _preload_torch() -> None:
    """Import ``torch`` and ``sklearn`` synchronously on the main thread before worker threads start.

    Python exposes ``sys.modules['torch']`` while ``torch/__init__.py`` is still executing (before ``Tensor`` is bound);
    preloading here prevents worker threads (``runner``, ``train``) and ``create_app()`` from racing on the first import.
    ``sklearn`` gets the same treatment: its submodules (``ensemble``, ``linear_model``, ``covariance``) are imported
    lazily inside worker threads, and a first import of sklearn racing a first import of torch has crashed the engine
    on startup often enough to cost a full restart window.
    """
    import torch  # noqa: F401
    import torch.nn  # noqa: F401
    import sklearn.ensemble  # noqa: F401
    import sklearn.linear_model  # noqa: F401
    import sklearn.covariance  # noqa: F401


def run(port: int = 8501, host: str | None = None, observe: bool = False) -> None:
    """`fly-trader ui`: start the autostart workers in THIS process, then serve the console in the main thread until
    SIGINT/SIGTERM, then stop every worker. ``observe`` serves the dashboard without hosting workers (a preview)."""
    import uvicorn
    host = host or default_host()
    runtime.PORT = int(port)
    sup = None
    if not observe:
        from ..db import schema
        from ..ops.supervisor import get_supervisor
        schema.apply_schema()           # idempotent: tables added to the schema exist before any worker uses them
        _preload_torch()
        sup = get_supervisor()
        try:
            started = sup.autostart()
        except Exception as e:
            started = []; log.exception("autostart failed: %s", scrub(str(e)))
        log.info("console pid=%d autostarted=%s", os.getpid(), started)
    else:
        from ..logging_setup import setup
        setup("console-observer")
    app = create_app(hosts_workers=not observe)
    try:
        uvicorn.run(app, host=host, port=port, log_config=None, access_log=False, timeout_graceful_shutdown=5, ws_ping_interval=20)
    finally:                     # reached when uvicorn fails to start; on SIGTERM/SIGINT the app's shutdown has stopped them
        if sup is not None:
            sup.stop_all()
            try:
                live_first.stop_mirrors()
            except Exception:
                log.exception("failed to stop live mirrors during shutdown")
