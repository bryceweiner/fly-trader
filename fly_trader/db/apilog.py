"""Persist every external API call to ``api_calls``. Never stores keys; never breaks the caller."""
from __future__ import annotations

import json
import logging
import re

from .connection import transaction
from ..logging_setup import scrub

log = logging.getLogger(__name__)
_SECRET_KEY_RE = re.compile(
    r"(?:^|[_-])(?:private[-_]?key|privkey|secret|password|passwd|pwd|api[-_]?key|"
    r"(?:api|access|refresh|auth|bearer|relay|bot|csrf|session)[-_]?token|seed)$",
    re.IGNORECASE,
)


def record_api_call(service: str, endpoint: str, method: str = "GET", status: int | None = None,
                    latency_ms: int | None = None, ok: bool = True, error: str | None = None,
                    request: dict | None = None, response_bytes: int | None = None) -> None:
    try:
        req_json = None
        if request is not None:
            sanitized = _scrub_obj(_finite(request))
            raw = scrub(json.dumps(sanitized, default=str))
            try:
                req_json = json.loads(raw)
            except ValueError:
                req_json = sanitized
        with transaction() as conn:
            conn.execute(
                "INSERT INTO api_calls (service, endpoint, method, status, latency_ms, ok, error, request, response_bytes) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (service, scrub(endpoint) if endpoint is not None else None, method, status, latency_ms, ok,
                 scrub(error) if error else None,
                 json.dumps(req_json) if req_json is not None else None, response_bytes),
            )
    except Exception as e:  # a DB hiccup must never break an API call
        log.warning("api_calls insert failed: %s", type(e).__name__)


def _finite(x):
    if isinstance(x, float) and (x != x or x in (float("inf"), float("-inf"))):
        return None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


def _scrub_obj(x):
    if isinstance(x, str):
        return scrub(x)
    if isinstance(x, dict):
        return {
            scrub(str(k)): ("<redacted>" if v is not None and _SECRET_KEY_RE.search(str(k)) else _scrub_obj(v))
            for k, v in x.items()
        }
    if isinstance(x, (list, tuple)):
        return [_scrub_obj(v) for v in x]
    return x


def record_event(level: str, source: str, message: str, detail: dict | None = None) -> None:
    try:
        detail_json = None
        if detail is not None:
            sanitized = _scrub_obj(_finite(detail))
            detail_json = scrub(json.dumps(sanitized, default=str))
            try:
                json.loads(detail_json)
            except ValueError:
                detail_json = json.dumps(sanitized, default=str)
        with transaction() as conn:
            conn.execute(
                "INSERT INTO events (level, source, message, detail) VALUES (%s,%s,%s,%s)",
                (level, source, scrub(message), detail_json),
            )
    except Exception as e:
        log.warning("events insert failed: %s", type(e).__name__)
