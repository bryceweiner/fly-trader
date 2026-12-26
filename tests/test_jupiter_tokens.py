"""Unit tests for JupiterTokens rate-limit pacing, header-aware 429 retries, and secret scrubbing."""
from __future__ import annotations

import email.utils
import math

import httpx
import pytest

from fly_trader.chain import jupiter_tokens as jt


def test_retry_after_s_headers_and_fallback(monkeypatch):
    monkeypatch.setattr(jt.time, "time", lambda: 1_800_000_000.0)
    assert jt.retry_after_s({"Retry-After": "12"}, 0) == 12.0
    assert jt.retry_after_s({"retry-after": "999"}, 0, max_wait_s=30.0) == 30.0
    assert jt.retry_after_s({"Retry-After": "0.1"}, 0) == 0.5
    http_date = email.utils.formatdate(1_800_000_007.0, usegmt=True)
    assert math.isclose(jt.retry_after_s({"Retry-After": http_date}, 0), 7.0, abs_tol=1.0)
    # x-ratelimit-reset supports both delta seconds and Unix epoch timestamps
    assert jt.retry_after_s({"x-ratelimit-reset": "9"}, 0) == 9.0
    assert jt.retry_after_s({"x-ratelimit-reset": "1800000015"}, 0) == 15.0
    # Stale reset / missing headers fall back to exponential backoff (2, 4, 8, 16)
    assert jt.retry_after_s({"x-ratelimit-reset": "1799999990"}, 1) == 4.0
    assert jt.retry_after_s({}, 0) == 2.0
    assert jt.retry_after_s({}, 3) == 16.0
    assert jt.retry_after_s({}, 10, max_wait_s=30.0) == 30.0


def test_jupiter_tokens_defaults_to_burst_1_and_honors_429_retry_after(monkeypatch):
    recorded: list[dict] = []
    sleeps: list[float] = []
    clock = [100.0]
    acquires = [0]
    calls = [0]

    monkeypatch.setattr(jt, "record_api_call", lambda *a, **kw: recorded.append({"args": a, "kw": kw}))
    monkeypatch.setattr(jt.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(jt.time, "sleep", lambda dt: (sleeps.append(dt), clock.__setitem__(0, clock[0] + dt)))

    def handler(req: httpx.Request) -> httpx.Response:
        calls[0] += 1
        if calls[0] == 1:
            return httpx.Response(429, headers={"Retry-After": "7"})
        return httpx.Response(200, json=[{"id": "Mint1"}])

    cli = jt.JupiterTokens(api_key="jup_test_secret_123456", rps=8.0)
    assert cli.bucket.capacity == 1.0  # avoids firing 8 calls at once on a 10-minute background refresh
    orig_acquire = cli.bucket.acquire
    cli.bucket.acquire = lambda: (acquires.__setitem__(0, acquires[0] + 1), orig_acquire())[1]
    cli.client = httpx.Client(transport=httpx.MockTransport(handler), headers={"x-api-key": cli.api_key})

    got = cli.search("Mint1")
    assert got == [{"id": "Mint1"}]
    assert calls[0] == 2
    assert acquires[0] == 2  # retries re-acquire the token bucket
    assert sleeps == [7.0]
    assert recorded[-1]["args"][3] == 200


def test_jupiter_tokens_exhausted_429_raises_without_leaking_key_or_final_sleep(monkeypatch):
    recorded: list[dict] = []
    sleeps: list[float] = []
    clock = [100.0]
    monkeypatch.setattr(jt, "record_api_call", lambda *a, **kw: recorded.append({"args": a, "kw": kw}))
    monkeypatch.setattr(jt.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(jt.time, "sleep", lambda dt: (sleeps.append(dt), clock.__setitem__(0, clock[0] + dt)))

    cli = jt.JupiterTokens(api_key="jup_super_secret_999999", rps=8.0)
    cli.client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(429, headers={"Retry-After": "3"})),
        headers={"x-api-key": cli.api_key},
    )

    with pytest.raises(httpx.HTTPStatusError) as exc:
        cli._get("/search", {"query": "Mint1"}, retries=2)
    assert exc.value.response.status_code == 429
    assert "jup_super_secret_999999" not in str(exc.value)
    assert sleeps == [3.0, 3.0]  # no wasted sleep after final attempt
    assert recorded[-1]["args"][3] == 429
    assert "jup_super_secret_999999" not in str(recorded[-1]["args"][6])


def test_jupiter_tokens_uses_dedicated_tokens_rps_default(monkeypatch):
    monkeypatch.setattr(jt.config, "JUPITER_RPS", 8.0)
    monkeypatch.setattr(jt.config, "JUPITER_TOKENS_RPS", 0.5)
    cli = jt.JupiterTokens(api_key="jup_test_secret_123456")
    assert cli.bucket.rate == 0.5
    assert cli.bucket.capacity == 1.0
