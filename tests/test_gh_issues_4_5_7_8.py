"""Regression tests for GitHub issues #4, #5, #7, and #8.

- #4: ``meta`` surfaces ``autoupdate.update_status`` for UI rebuild/recreate prompts.
- #5: Canonical Dexscreener URLs (``wallets.dexscreener``) exposed on markets, inspector, overview, and trades.
- #7: Canonical per-position value/P&L/return math (``book_stats.position_metrics``) on open & closed positions.
- #8: ``server.run()`` preloads ``torch`` on the main thread before ``sup.autostart()`` spawns worker threads, and
  ``processes.workers`` exposes scrubbed tracebacks on crashed cards.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from fly_trader import config
from fly_trader.db.connection import transaction
from fly_trader.ops import book_stats, supervisor, wallets
from fly_trader.ui import server


# ---------------------------------------------------------------- #8: torch preload before autostart + traceback on card
def test_server_run_preloads_torch_before_autostart(monkeypatch):
    order: list[str] = []

    class FakeSup:
        def autostart(self):
            order.append("autostart")
            return ["runner", "train"]

        def stop_all(self):
            order.append("stop_all")

    import uvicorn
    from fly_trader.db import schema

    monkeypatch.setattr(schema, "apply_schema", lambda: order.append("schema"))
    monkeypatch.setattr(server, "_preload_torch", lambda: order.append("preload_torch"))
    monkeypatch.setattr(supervisor, "get_supervisor", lambda: FakeSup())
    monkeypatch.setattr(server, "create_app", lambda **kw: order.append("create_app") or object())
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: order.append("uvicorn"))
    monkeypatch.setattr(server.live_first, "stop_mirrors", lambda: order.append("stop_mirrors"))

    server.run(port=8599, host="127.0.0.1", observe=False)
    assert order.index("preload_torch") < order.index("autostart") < order.index("create_app") < order.index("uvicorn")


def test_processes_workers_exposes_scrubbed_traceback_for_crashed_worker(console, monkeypatch):
    fake_tb = (
        "AttributeError: partially initialized module 'torch' has no attribute 'Tensor'\n"
        "Traceback (most recent call last):\n"
        "  File '/app/fly_trader/ops/supervisor.py', line 150, in _run\n"
        "AttributeError: partially initialized module 'torch'"
    )
    monkeypatch.setattr(
        console.sup,
        "status",
        lambda: {
            n: {
                "alive": False,
                "started_at": None,
                "stopped_at": None,
                "error": fake_tb if n == "runner" else None,
                "stopping": False,
            }
            for n in console.sup.workers
        },
    )
    d = console.topic("processes.workers").json()
    cards = {w["name"]: w for g in d["groups"] for w in g["workers"]}
    assert cards["runner"]["state"] == "crashed"
    assert cards["runner"]["error"].startswith("AttributeError: partially initialized module 'torch'")
    assert "Traceback (most recent call last):" in (cards["runner"]["traceback"] or "")
    assert cards["discover"]["traceback"] is None


# ---------------------------------------------------------------- #5: Dexscreener URLs
def test_dexscreener_urls_by_chain_and_testnet(monkeypatch):
    mint = "JCeg6MbyU5HxA86zg4Uc53BUTh6UKNyqeeoy98Popump"
    evm_addr = "0x1234567890abcdef1234567890abcdef12345678"
    assert wallets.dexscreener("sol", mint) == f"https://dexscreener.com/solana/{mint}"
    assert wallets.dexscreener("ely", evm_addr) == f"https://dexscreener.com/elysium/{evm_addr}"
    monkeypatch.setattr(config, "RH_TESTNET", False)
    assert wallets.dexscreener("rh", evm_addr) == f"https://dexscreener.com/robinhood/{evm_addr}"
    monkeypatch.setattr(config, "RH_TESTNET", True)
    assert wallets.dexscreener("rh", evm_addr) is None
    assert wallets.dexscreener("sol", "") is None
    assert wallets.dexscreener("unknown", mint) is None


# ---------------------------------------------------------------- #7: Canonical position_metrics math
def test_position_metrics_open_closed_partial_and_edge_cases():
    # Issue #7 exact example: cost 0.0222, +5% -> value 0.02331, pnl +0.00111
    open_m = book_stats.position_metrics(
        status="open", cost_sol=0.0222, entry_price=1.0e-6, last_mark_price=1.05e-6
    )
    assert open_m["cost"] == pytest.approx(0.0222)
    assert open_m["value"] == pytest.approx(0.02331)
    assert open_m["pnl"] == pytest.approx(0.00111)
    assert open_m["ret"] == pytest.approx(0.05)

    # Rugged to 0 price -> value 0.0, ret -1.0, pnl -cost
    rug_m = book_stats.position_metrics(
        status="open", cost_sol=0.0222, entry_price=1.0e-6, last_mark_price=0.0
    )
    assert rug_m["value"] == pytest.approx(0.0)
    assert rug_m["pnl"] == pytest.approx(-0.0222)
    assert rug_m["ret"] == pytest.approx(-1.0)

    # Missing or non-finite mark/entry -> None value/pnl/ret
    miss_m = book_stats.position_metrics(
        status="open", cost_sol=0.0222, entry_price=1.0e-6, last_mark_price=None
    )
    assert miss_m == {"cost": pytest.approx(0.0222), "value": None, "pnl": None, "ret": None}
    nan_m = book_stats.position_metrics(
        status="open", cost_sol=0.0222, entry_price=1.0e-6, last_mark_price=float("nan")
    )
    assert nan_m["value"] is None and nan_m["ret"] is None

    # Closed position with partial exit uses initial_cost_sol so cost + pnl == value
    part_m = book_stats.position_metrics(
        status="closed", cost_sol=0.02, initial_cost_sol=0.04, realized_sol=0.004
    )
    assert part_m["cost"] == pytest.approx(0.04)
    assert part_m["value"] == pytest.approx(0.044)
    assert part_m["pnl"] == pytest.approx(0.004)
    assert part_m["ret"] == pytest.approx(0.10)


def test_inspector_overview_and_trades_expose_value_and_dexscreener(console):
    mint = ("Gh7Mint" + uuid.uuid4().hex)[:44]
    book = f"replay_gh7_{uuid.uuid4().hex[:6]}"
    now = datetime.now(timezone.utc)
    ids: list[int] = []
    with transaction() as conn:
        ids.append(
            conn.execute(
                "INSERT INTO positions (book, mint, qty, cost_sol, initial_cost_sol, entry_price, last_mark_price, status, opened_at) "
                "VALUES ('paper_selector', %s, 100, 0.0222, 0.0222, 1e-6, 1.05e-6, 'open', %s) RETURNING id",
                (mint, now - timedelta(minutes=5)),
            ).fetchone()["id"]
        )
        ids.append(
            conn.execute(
                "INSERT INTO positions (book, mint, qty, cost_sol, initial_cost_sol, entry_price, exit_price, realized_sol, status, opened_at, closed_at) "
                "VALUES (%s, %s, 100, 0.0222, 0.0222, 1e-6, 1.05e-6, 0.00111, 'closed', %s, %s) RETURNING id",
                (book, mint, now - timedelta(hours=2), now - timedelta(hours=1)),
            ).fetchone()["id"]
        )
    try:
        # Overview open positions
        ob = console.topic("overview.book", chain="sol").json()
        ov_row = next(r for r in ob["positions"] if r["mint"] == mint)
        assert ov_row["cost"] == pytest.approx(0.0222)
        assert ov_row["value"] == pytest.approx(0.02331)
        assert ov_row["pnl"] == pytest.approx(0.00111)
        assert ov_row["ret"] == pytest.approx(5.0)
        assert ov_row["dexscreener"] == f"https://dexscreener.com/solana/{mint}"

        # Inspector token
        insp = console.topic("inspector.token", chain="sol", mint=mint).json()
        assert insp["dexscreener"] == f"https://dexscreener.com/solana/{mint}"
        insp_open = next(p for p in insp["positions"] if p["book"] == "paper_selector")
        assert insp_open["value_sol"] == pytest.approx(0.02331)
        assert insp_open["marked_pnl_sol"] == pytest.approx(0.00111)
        assert insp_open["return"] == pytest.approx(0.05)

        # Trades closed
        tc = console.topic("trades.closed", chain="sol", book=book).json()
        (c_row,) = tc["rows"]
        assert c_row["cost"] == pytest.approx(0.0222)
        assert c_row["value"] == pytest.approx(0.02331)
        assert c_row["pnl"] == pytest.approx(0.00111)
        assert c_row["ret"] == pytest.approx(5.0)
        assert c_row["dexscreener"] == f"https://dexscreener.com/solana/{mint}"

        # Meta carries dexscreener_base and update status (#4, #5)
        m = console.topic("meta").json()
        sol_m = next(x for x in m["markets"] if x["chain"] == "sol")
        assert sol_m["dexscreener_base"] == "https://dexscreener.com/solana"
        assert "update" in m and "state" in m["update"]
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM positions WHERE id = ANY(%s)", (ids,))


# ---------------------------------------------------------------- #4: Frontend renders update status & Dexscreener/value
def test_console_sources_wire_update_status_dexscreener_and_position_value():
    root = Path(__file__).resolve().parents[1] / "console" / "src"
    layout = (root / "components" / "Layout.tsx").read_text()
    assert "meta?.update?.state === 'restart_required'" in layout
    assert "docker compose up -d --force-recreate fly" in layout
    assert "docker compose up -d --build" in layout

    insp = (root / "fly" / "Inspector.tsx").read_text()
    assert "Dexscreener" in insp and 'target="_blank"' in insp and "value_sol" in insp

    overview_tsx = (root / "pages" / "Overview.tsx").read_text()
    assert "Open on Dexscreener" in overview_tsx and "key: 'value'" in overview_tsx

    trades_tsx = (root / "pages" / "Trades.tsx").read_text()
    assert "Open on Dexscreener" in trades_tsx and "key: 'value'" in trades_tsx

    procs_tsx = (root / "pages" / "Processes.tsx").read_text()
    assert "w.traceback" in procs_tsx
