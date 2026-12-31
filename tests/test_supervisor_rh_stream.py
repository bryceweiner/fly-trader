"""Regression test for GitHub issue #3: Supervisor._entry must resolve every worker in WORKERS."""
from __future__ import annotations

from fly_trader import config
from fly_trader.ops import supervisor


def test_supervisor_entry_resolves_every_worker_including_rh_stream(monkeypatch):
    monkeypatch.setattr(config, "RH_ENABLED", True)
    monkeypatch.setattr(config, "RH_LIVE_ENABLED", False)
    monkeypatch.setattr(config, "RH_BOT_ADDRESS", "")
    for name in supervisor.WORKERS:
        fn = supervisor._entry(name)
        assert callable(fn), f"supervisor._entry({name!r}) did not return a callable"
