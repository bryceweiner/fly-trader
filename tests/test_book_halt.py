"""A paper race book's own kill switch, peak re-basing, per-network drawdown thresholds, and ignore toggle."""
from datetime import datetime, timedelta, timezone

import pytest

from fly_trader import config
from fly_trader.agent import rails
from fly_trader.db.connection import transaction


@pytest.fixture(autouse=True)
def _clean_drawdown_state():
    """Save and restore drawdown policies, book halts, circuit rows, and events written by tests."""
    keys = list(rails.DRAWDOWN_KEY.values())
    books = ("paper_fly", "paper_selector", "paper_rh_fly")
    with transaction() as conn:
        saved_ui = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM ui_settings WHERE key = ANY(%s)", (keys,)).fetchall()}
        saved_books = {r["book"]: dict(r) for r in conn.execute("SELECT * FROM book_state WHERE book = ANY(%s)", (list(books),)).fetchall()}
        saved_circ = {r["id"]: dict(r) for r in conn.execute("SELECT * FROM circuit_state WHERE id IN (1, 2, 3)").fetchall()}
        ce0 = conn.execute("SELECT COALESCE(max(id), 0) AS m FROM circuit_events").fetchone()["m"]
        ev0 = conn.execute("SELECT COALESCE(max(id), 0) AS m FROM events").fetchone()["m"]
        conn.execute("DELETE FROM ui_settings WHERE key = ANY(%s)", (keys,))
    try:
        yield
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM ui_settings WHERE key = ANY(%s)", (keys,))
            for k, v in saved_ui.items():
                import json
                conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s::jsonb)", (k, json.dumps(v) if not isinstance(v, str) else v))
            conn.execute("DELETE FROM book_state WHERE book = ANY(%s)", (list(books),))
            for b, r in saved_books.items():
                conn.execute("INSERT INTO book_state (book, halted, reason, peak, updated_at) VALUES (%s,%s,%s,%s,%s)",
                             (b, r["halted"], r["reason"], r["peak"], r["updated_at"]))
            for cid, r in saved_circ.items():
                conn.execute("UPDATE circuit_state SET fail_count=%s, tripped=%s, kill_switch=%s, kill_reason=%s, peak_wealth=%s, entries_paused=%s WHERE id=%s",
                             (r["fail_count"], r["tripped"], r["kill_switch"], r["kill_reason"], r["peak_wealth"], r["entries_paused"], cid))
            conn.execute("DELETE FROM wealth_marks WHERE beat_id IN (-990001, -990002)")
            conn.execute("DELETE FROM circuit_events WHERE id > %s", (ce0,))
            conn.execute("DELETE FROM events WHERE id > %s AND source = 'rails'", (ev0,))


def test_book_drawdown_halts_only_that_book(db_conn, monkeypatch):
    monkeypatch.setattr(config, "KILL_SWITCH_DRAWDOWN", 0.30)
    with transaction() as conn:
        conn.execute("DELETE FROM book_state WHERE book IN ('paper_fly','paper_selector')")
        kill_before = rails.load_circuit(conn).kill_switch
        assert not rails.check_book_drawdown(conn, "paper_fly", 4.0, 5.0)              # -20 %: fine
        assert rails.check_book_drawdown(conn, "paper_fly", 3.4, 5.0)                  # -32 %: halted
        assert rails.check_book_drawdown(conn, "paper_fly", 5.0, 5.0)                  # stays halted until cleared
        assert not rails.book_halted(conn, "paper_selector")
        assert rails.load_circuit(conn).kill_switch == kill_before                      # the live circuit is untouched
    rails.clear_book_halt("paper_fly")
    with transaction() as conn:
        assert not rails.book_halted(conn, "paper_fly")


def test_clear_book_halt_rebases_peak(monkeypatch):
    monkeypatch.setattr(config, "KILL_SWITCH_DRAWDOWN", 0.30)
    old_ts = datetime.now(timezone.utc) - timedelta(hours=2)
    with transaction() as conn:
        conn.execute("DELETE FROM book_state WHERE book = 'paper_fly'")
        conn.execute("INSERT INTO wealth_marks (beat_id, book, ts, wealth, peak, drawdown, n_open) VALUES (-990001, 'paper_fly', %s, 6.44, 6.44, 0.0, 0)", (old_ts,))
        assert rails.check_book_drawdown(conn, "paper_fly", 4.50, 6.44)
        assert rails.book_halted(conn, "paper_fly")
    rails.clear_book_halt("paper_fly")
    with transaction() as conn:
        rebase = rails.book_rebase_at(conn, "paper_fly")
        assert rebase is not None and rebase > old_ts
        pk_row = conn.execute("SELECT max(wealth) AS pk FROM wealth_marks WHERE book = 'paper_fly' AND (%s::timestamptz IS NULL OR ts > %s)", (rebase, rebase)).fetchone()
        peak = max(float(pk_row["pk"] or 0.0), 4.50)
        assert abs(peak - 4.50) < 1e-6
        assert not rails.check_book_drawdown(conn, "paper_fly", 4.50, peak)


def test_per_network_drawdown_threshold_unhalt_and_ignore(monkeypatch):
    monkeypatch.setattr(config, "KILL_SWITCH_DRAWDOWN", 0.30)
    monkeypatch.setattr(config, "RH_KILL_SWITCH_DRAWDOWN", 0.30)
    with transaction() as conn:
        conn.execute("DELETE FROM book_state WHERE book IN ('paper_fly', 'paper_rh_fly')")
        conn.execute("UPDATE circuit_state SET kill_switch = false, kill_kind = NULL, kill_reason = NULL, peak_wealth = NULL WHERE id IN (1, 3)")
    # Per-network limits: Solana 50%, RH 15%
    rails.set_drawdown_policy(rails.SOLANA_CIRCUIT, limit=0.50)
    rails.set_drawdown_policy(rails.RH_CIRCUIT, limit=0.15)
    with transaction() as conn:
        assert not rails.check_book_drawdown(conn, "paper_fly", 3.0, 5.0)              # -40 % < 50 %: ok on SOL
        assert rails.check_book_drawdown(conn, "paper_rh_fly", 0.80, 1.0, unit="ETH")  # -20 % >= 15 %: halted on RH
        assert rails.check_drawdown(conn, 0.80, 1.0, circuit_id=rails.RH_CIRCUIT, unit="ETH")
        assert rails.load_circuit(conn, rails.RH_CIRCUIT).kill_switch
        assert not rails.load_circuit(conn, rails.SOLANA_CIRCUIT).kill_switch
    # Un-halt RH clears both RH paper halt and RH drawdown kill switch
    res = rails.unhalt_drawdown(rails.RH_CIRCUIT)
    assert res == {"books": ["paper_rh_fly"], "kill_switch": True}
    with transaction() as conn:
        assert not rails.book_halted(conn, "paper_rh_fly")
        assert not rails.load_circuit(conn, rails.RH_CIRCUIT).kill_switch
    # Non-drawdown kill switch (e.g. /panic) is NEVER cleared by unhalt_drawdown
    with transaction() as conn:
        conn.execute("UPDATE circuit_state SET kill_switch = true, kill_reason = 'Telegram /panic' WHERE id = 1")
    res_panic = rails.unhalt_drawdown(rails.SOLANA_CIRCUIT)
    assert res_panic == {"books": [], "kill_switch": False}
    with transaction() as conn:
        assert rails.load_circuit(conn, rails.SOLANA_CIRCUIT).kill_switch
        conn.execute("UPDATE circuit_state SET kill_switch = false, kill_kind = NULL, kill_reason = NULL WHERE id = 1")
    # Ignore drawdown halt on Solana: clears active halts and blocks future drawdown halts (live + paper)
    with transaction() as conn:
        assert rails.check_book_drawdown(conn, "paper_fly", 2.0, 5.0)                  # -60 % >= 50 %: halts
        assert rails.check_drawdown(conn, 2.0, 5.0, circuit_id=rails.SOLANA_CIRCUIT)
    pol = rails.set_drawdown_policy(rails.SOLANA_CIRCUIT, ignore=True)
    assert pol["ignore"] is True and pol["cleared_books"] == ["paper_fly"] and pol["kill_cleared"] is True
    with transaction() as conn:
        assert not rails.book_halted(conn, "paper_fly")
        assert not rails.check_book_drawdown(conn, "paper_fly", 0.1, 5.0)              # -98 % ignored!
        assert not rails.check_drawdown(conn, 0.1, 5.0, circuit_id=rails.SOLANA_CIRCUIT)
    # Re-enabling ignore=False records a drawdown_rebase timestamp
    pol2 = rails.set_drawdown_policy(rails.SOLANA_CIRCUIT, ignore=False)
    assert pol2["ignore"] is False
    with transaction() as conn:
        assert rails.kill_rebase_at(conn, rails.SOLANA_CIRCUIT) is not None
        assert rails.book_rebase_at(conn, "paper_fly") is not None
