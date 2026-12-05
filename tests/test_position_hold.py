"""Per-strategy holds in the book: a 10-minute and a 240-minute position exit at their own times; a row a filter
blocks is recorded with the filter's reason; a call without the new arguments behaves as before."""
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from fly_trader import config
from fly_trader.agent import paper_trading
from fly_trader.db.connection import transaction
from fly_trader.execution import ledger
from fly_trader.execution.broker_paper import PaperBroker

BOOK = "replay_hold_test"


def _ctx(conn, m1, mints, price=1.0, lag_s=0.0):
    return SimpleNamespace(conn=conn, m1=m1, m1_epoch=m1.timestamp(), agg={m: {} for m in mints}, prices={m: price for m in mints}, resqs={m: 1000.0 for m in mints},
                           fees={}, last_resq=lambda m: 1000.0, mcap=lambda m, p: 1e6, fee=lambda m: None, cost_label=lambda m, label: label, lag_s=lag_s)


def _info(m):
    return {"resq": 1000.0, "pool": "P" + m, "age_h": 10.0, "price": 1.0, "mcap": 1e6, "decimals": 6, "program_label": None, "fee_rate": None}


def test_per_position_holds_and_filter_reasons(db_conn, monkeypatch):
    monkeypatch.setattr(config, "CAPITAL_SOL", 5.0)
    table = [{"lo": 0.0, "n": 100, "mean": 0.02, "win": 0.7, "kelly": 0.4}]
    run = str(uuid.uuid4()); broker = PaperBroker(BOOK); m0 = datetime(2026, 9, 10, 12, 0, tzinfo=timezone.utc)
    with transaction() as conn:
        conn.execute("DELETE FROM positions WHERE book = %s", (BOOK,)); conn.execute("DELETE FROM wealth_marks WHERE book = %s", (BOOK,))
        conn.execute("UPDATE circuit_state SET kill_switch = false, entries_paused = false WHERE id = 1")
        mints = ["SHORTpump", "LONGpump", "BLOCKpump"]
        st = paper_trading.trade_minute(_ctx(conn, m0, mints), book=BOOK, run_id=run, beat_no=1, broker=broker, kind="selector", mints=mints,
                                        infos=[_info(m) for m in mints], scores=np.array([0.05, 0.05, 0.05]), threshold=np.array([0.01, 0.01, 0.01]), table=None,
                                        horizon_s=7200.0, rows=paper_trading.Rows(holds=np.array([600.0, 14400.0, 600.0]), strategies=np.array(["capitulation", "breakout", "ev"], dtype=object),
                                        allow=np.array([True, True, False]), reasons=np.array(["trade", "trade", "dump veto"], dtype=object), tables=[table] * 3))
        assert st["entered"] == 2
        blk = conn.execute("SELECT rail FROM decisions WHERE run_id = %s AND kind = 'blocked' AND mint = 'BLOCKpump'", (run,)).fetchone()
        assert blk["rail"] == "dump veto"
        holds = {p["mint"]: (p["hold_s"], p["strategy"]) for p in ledger.open_positions(conn, BOOK)}
        assert holds == {"SHORTpump": (600.0, "capitulation"), "LONGpump": (14400.0, "breakout")}
        for minutes, left in ((11, {"LONGpump"}), (241, set())):
            m1 = m0 + timedelta(minutes=minutes)
            paper_trading.trade_minute(_ctx(conn, m1, mints), book=BOOK, run_id=run, beat_no=2, broker=broker, kind="selector", mints=[], infos=[], scores=np.array([]),
                                       threshold=0.01, table=None, horizon_s=7200.0)
            assert {p["mint"] for p in ledger.open_positions(conn, BOOK)} == left
        # the scalar call of the single-strategy engine: the book's horizon applies
        paper_trading.trade_minute(_ctx(conn, m0 + timedelta(minutes=300), ["OLDpump"]), book=BOOK, run_id=run, beat_no=3, broker=broker, kind="selector",
                                   mints=["OLDpump"], infos=[_info("OLDpump")], scores=np.array([0.05]), threshold=0.01, table=table, horizon_s=7200.0)
        p = ledger.open_positions(conn, BOOK)[0]
        assert p["mint"] == "OLDpump" and p["hold_s"] is None and p["strategy"] is None
        conn.execute("DELETE FROM positions WHERE book = %s", (BOOK,)); conn.execute("DELETE FROM wealth_marks WHERE book = %s", (BOOK,))
        conn.execute("DELETE FROM decisions WHERE run_id = %s", (run,)); conn.execute("DELETE FROM fills WHERE book = %s", (BOOK,))


def test_a_minute_traded_long_after_its_end_takes_no_entries_but_its_exits_run(db_conn, monkeypatch):
    """A lagging stream hands the books minutes long gone: a buy at a minutes-old price would be filled live at a newer one
    (+1.44 % adverse at 240 s), so neither book enters on it; exits still run. A fresh minute's entry hands the live mirror
    its fill's all-in price."""
    monkeypatch.setattr(config, "CAPITAL_SOL", 5.0); monkeypatch.setattr(config, "ENTRY_MAX_LAG_S", 90.0)
    table = [{"lo": 0.0, "n": 100, "mean": 0.02, "win": 0.7, "kelly": 0.4}]
    run = str(uuid.uuid4()); broker = PaperBroker(BOOK); m0 = datetime(2026, 9, 11, 12, 0, tzinfo=timezone.utc)
    with transaction() as conn:
        conn.execute("DELETE FROM positions WHERE book = %s", (BOOK,)); conn.execute("DELETE FROM wealth_marks WHERE book = %s", (BOOK,))
        conn.execute("UPDATE circuit_state SET kill_switch = false, entries_paused = false WHERE id = 1")
        st = paper_trading.trade_minute(_ctx(conn, m0, ["DUEpump"]), book=BOOK, run_id=run, beat_no=1, broker=broker, kind="selector", mints=["DUEpump"],
                                        infos=[_info("DUEpump")], scores=np.array([0.05]), threshold=0.01, table=table, horizon_s=600.0)
        e = st["entries"][0]; p = ledger.open_positions(conn, BOOK)[0]
        assert st["entered"] == 1 and e["ref_price"] == pytest.approx(float(p["cost_sol"]) / (int(p["qty"]) / 1e6)) and e["ref_price"] > 1.0
        st = paper_trading.trade_minute(_ctx(conn, m0 + timedelta(minutes=11), ["DUEpump", "NEWpump"], lag_s=120.0), book=BOOK, run_id=run, beat_no=2, broker=broker,
                                        kind="selector", mints=["NEWpump"], infos=[_info("NEWpump")], scores=np.array([0.05]), threshold=0.01, table=table, horizon_s=600.0)
        rail = conn.execute("SELECT rail FROM decisions WHERE run_id = %s AND kind = 'blocked' AND mint = 'NEWpump'", (run,)).fetchone()["rail"]
        assert st["exited"] == 1 and st["entered"] == 0 and st["blocked"] == "stale minute" and rail == "stale minute" and ledger.open_positions(conn, BOOK) == []
        conn.execute("DELETE FROM positions WHERE book = %s", (BOOK,)); conn.execute("DELETE FROM wealth_marks WHERE book = %s", (BOOK,))
        conn.execute("DELETE FROM decisions WHERE run_id = %s", (run,)); conn.execute("DELETE FROM fills WHERE book = %s", (BOOK,))


def test_live_money_first_the_entries_go_out_before_any_paper_trade_is_booked(db_conn, monkeypatch):
    """The plan decides the minute without booking it: the live hook gets the entries while the position due this minute
    is still open and the new one is not booked yet; the booking then writes what the plan quoted, and the plan's cash
    counted the due sale's proceeds."""
    monkeypatch.setattr(config, "CAPITAL_SOL", 5.0)
    table = [{"lo": 0.0, "n": 100, "mean": 0.02, "win": 0.7, "kelly": 0.4}]
    run = str(uuid.uuid4()); broker = PaperBroker(BOOK); m0 = datetime(2026, 9, 12, 12, 0, tzinfo=timezone.utc); seen = {}
    with transaction() as conn:
        conn.execute("DELETE FROM positions WHERE book = %s", (BOOK,)); conn.execute("DELETE FROM wealth_marks WHERE book = %s", (BOOK,))
        conn.execute("UPDATE circuit_state SET kill_switch = false, entries_paused = false WHERE id = 1")
        paper_trading.trade_minute(_ctx(conn, m0, ["DUEpump"]), book=BOOK, run_id=run, beat_no=1, broker=broker, kind="selector", mints=["DUEpump"],
                                   infos=[_info("DUEpump")], scores=np.array([0.05]), threshold=0.01, table=table, horizon_s=600.0)

        def hook(beat_id, entries):
            seen["open"] = {p["mint"] for p in ledger.open_positions(conn, BOOK)}
            seen["entries"] = [(e["mint"], dict(conn.execute("SELECT kind, beat_id FROM decisions WHERE id = %s", (e["decision_id"],)).fetchone())) for e in entries]
            seen["beat"] = beat_id
            return {"sent": len(entries)}
        cash0 = ledger.paper_cash(conn, BOOK)
        ctx = _ctx(conn, m0 + timedelta(minutes=10), ["DUEpump", "NEWpump"], price=1.1)
        plan = paper_trading.plan_minute(ctx, book=BOOK, run_id=run, beat_no=2, broker=broker, kind="selector", mints=["NEWpump"], infos=[_info("NEWpump")],
                                         scores=np.array([0.05]), threshold=0.01, table=table, horizon_s=600.0)
        quoted = plan["exits"][0][3]
        conn.execute("DELETE FROM decisions WHERE beat_id = %s", (plan["beat_id"],)); conn.execute("DELETE FROM beats WHERE id = %s", (plan["beat_id"],))
        st = paper_trading.trade_minute(ctx, book=BOOK, run_id=run, beat_no=2, broker=broker, kind="selector", mints=["NEWpump"], infos=[_info("NEWpump")],
                                        scores=np.array([0.05]), threshold=0.01, table=table, horizon_s=600.0, on_entries=hook)
        due = conn.execute("SELECT realized_sol, cost_sol FROM positions WHERE book = %s AND mint = 'DUEpump'", (BOOK,)).fetchone()
        new = ledger.open_positions(conn, BOOK); cash1 = ledger.paper_cash(conn, BOOK)
        conn.execute("DELETE FROM positions WHERE book = %s", (BOOK,)); conn.execute("DELETE FROM wealth_marks WHERE book = %s", (BOOK,))
        conn.execute("DELETE FROM decisions WHERE run_id = %s", (run,)); conn.execute("DELETE FROM fills WHERE book = %s", (BOOK,))
    assert seen["open"] == {"DUEpump"} and seen["beat"] == st["beat_id"]          # the hook ran before the due sale and the new buy were booked
    assert seen["entries"] == [("NEWpump", {"kind": "selector_enter", "beat_id": st["beat_id"]})] and st["live"] == {"sent": 1}
    assert st["exited"] == 1 and st["entered"] == 1 and [p["mint"] for p in new] == ["NEWpump"]
    assert float(due["realized_sol"]) + float(due["cost_sol"]) == pytest.approx(quoted)                    # the sale booked what the plan counted on
    assert st["entries"][0]["ref_price"] == pytest.approx(float(new[0]["cost_sol"]) / (int(new[0]["qty"]) / 1e6))
    assert cash1 == pytest.approx(cash0 + quoted - float(new[0]["cost_sol"]))


def test_a_row_only_the_seat_holder_buys_is_planned_for_the_wallet_and_never_booked(db_conn, monkeypatch):
    """While the selector holds the seat, a teacher trade the fly's learning vetoes stays out of the fly's paper book but is
    planned for the wallet (agent/fly_session.py): its own entry decision, quoted and sized; the book records the veto as why
    it did not buy, books only its own pick and pays for that alone. A row the selector itself blocks goes nowhere."""
    monkeypatch.setattr(config, "CAPITAL_SOL", 5.0)
    table = [{"lo": 0.0, "n": 100, "mean": 0.02, "win": 0.7, "kelly": 0.4}]; veto = "learned veto: score 0.020 < bootstrap 0.050 - 0.02"
    run = str(uuid.uuid4()); broker = PaperBroker(BOOK); m0 = datetime(2026, 9, 14, 12, 0, tzinfo=timezone.utc); mints = ["KEEPpump", "VETOpump", "DUMPpump"]
    with transaction() as conn:
        conn.execute("DELETE FROM positions WHERE book = %s", (BOOK,)); conn.execute("DELETE FROM wealth_marks WHERE book = %s", (BOOK,))
        conn.execute("UPDATE circuit_state SET kill_switch = false, entries_paused = false WHERE id = 1")
        cash0 = ledger.paper_cash(conn, BOOK)
        st = paper_trading.trade_minute(_ctx(conn, m0, mints), book=BOOK, run_id=run, beat_no=1, broker=broker, kind="fly", mints=mints,
                                        infos=[_info(m) for m in mints], scores=np.array([0.05] * 3), threshold=0.01, table=table, horizon_s=600.0,
                                        rows=paper_trading.Rows(allow=np.array([True, False, False]), reasons=np.array(["trade", veto, "selector: dump veto"], dtype=object),
                                                                live_allow=np.array([True, True, False])))
        rows = conn.execute("SELECT mint, kind, rail, book_targets FROM decisions WHERE run_id = %s ORDER BY id", (run,)).fetchall()
        opened = ledger.open_positions(conn, BOOK); cash1 = ledger.paper_cash(conn, BOOK)
        conn.execute("DELETE FROM positions WHERE book = %s", (BOOK,)); conn.execute("DELETE FROM wealth_marks WHERE book = %s", (BOOK,))
        conn.execute("DELETE FROM decisions WHERE run_id = %s", (run,)); conn.execute("DELETE FROM fills WHERE book = %s", (BOOK,))
    live = {e["mint"]: e for e in st["entries"]}
    assert set(live) == {"KEEPpump", "VETOpump"} and live["VETOpump"]["live_only"] and "live_only" not in live["KEEPpump"]
    assert st["entered"] == 1 and [p["mint"] for p in opened] == ["KEEPpump"]                 # the paper book bought only its own pick
    assert cash1 == pytest.approx(cash0 - float(opened[0]["cost_sol"]))                        # and paid for that alone
    assert [(r["kind"], r["rail"], r["book_targets"]) for r in rows if r["mint"] == "VETOpump"] == [("blocked", veto, None), ("fly_enter", None, None)]
    assert live["VETOpump"]["size_sol"] > 0 and live["VETOpump"]["ref_price"] > 1.0 and live["VETOpump"]["hold_s"] is None
    assert [r["kind"] for r in rows if r["mint"] == "DUMPpump"] == ["blocked"]                 # the selector's own block: no entry anywhere


def test_a_paper_quote_is_what_the_booking_writes(db_conn):
    broker = PaperBroker(BOOK); kw = dict(res_quote_sol=500.0, program_label=None, pool_fee=0.0125)
    q = broker.quote_buy(size_sol=0.2, price=1e-6, mcap_sol=1000.0, decimals=6, **kw)
    with transaction() as conn:
        conn.execute("DELETE FROM positions WHERE book = %s", (BOOK,))
        f = broker.buy(conn, decision_id=None, mint="QUOTEpump", pool="P", size_sol=0.2, price=1e-6, mcap_sol=1000.0, decimals=6, **kw)
        p = ledger.open_positions(conn, BOOK)[0]
        sale = broker.quote_sell(position=p, price=1.2e-6, mcap_sol=1200.0, **kw)
        s = broker.sell(conn, position=p, decision_id=None, price=1.2e-6, mcap_sol=1200.0, forced_kind=None, **kw)
        conn.execute("DELETE FROM positions WHERE book = %s", (BOOK,)); conn.execute("DELETE FROM fills WHERE book = %s", (BOOK,))
    assert q.ok and q.position_id is None and (q.price, q.token_delta, q.fee_sol) == (f.price, f.token_delta, f.fee_sol)
    assert sale == pytest.approx(s.sol_delta) and not broker.quote_buy(size_sol=0.2, price=None, mcap_sol=None, decimals=6, **kw).ok


def test_the_plan_judges_each_token_it_keeps_again_at_the_minutes_price(db_conn, monkeypatch):
    """A token the book keeps is judged again every minute it has a row (a live mirror retries a failed entry only on a buy
    again, agent/fly_live.py): a buy carries paper's fill at this minute's price for what the book paid, anything else why not."""
    monkeypatch.setattr(config, "CAPITAL_SOL", 5.0)
    table = [{"lo": 0.0, "n": 100, "mean": 0.02, "win": 0.7, "kelly": 0.4}]
    run = str(uuid.uuid4()); broker = PaperBroker(BOOK); m0 = datetime(2026, 9, 13, 12, 0, tzinfo=timezone.utc); kept = ["HELDpump", "LOWpump", "VETOpump"]
    with transaction() as conn:
        conn.execute("DELETE FROM positions WHERE book = %s", (BOOK,)); conn.execute("DELETE FROM wealth_marks WHERE book = %s", (BOOK,))
        conn.execute("UPDATE circuit_state SET kill_switch = false, entries_paused = false WHERE id = 1")
        st = paper_trading.trade_minute(_ctx(conn, m0, kept), book=BOOK, run_id=run, beat_no=1, broker=broker, kind="selector", mints=kept,
                                        infos=[_info(m) for m in kept], scores=np.array([0.05] * 3), threshold=0.01, table=table, horizon_s=600.0)
        ref0 = {e["mint"]: e["ref_price"] for e in st["entries"]}
        mints = kept + ["NEWpump"]
        plan = paper_trading.plan_minute(_ctx(conn, m0 + timedelta(minutes=1), mints, price=1.1), book=BOOK, run_id=run, beat_no=2, broker=broker, kind="selector",
                                         mints=mints, infos=[{**_info(m), "price": 1.1} for m in mints], scores=np.array([0.05, 0.005, 0.05, 0.05]), threshold=0.01,
                                         table=table, horizon_s=600.0, rows=paper_trading.Rows(allow=np.array([True, True, False, True]),
                                                                                               reasons=np.array(["trade", "trade", "dump veto", "trade"], dtype=object)))
        conn.execute("DELETE FROM positions WHERE book = %s", (BOOK,)); conn.execute("DELETE FROM wealth_marks WHERE book = %s", (BOOK,))
        conn.execute("DELETE FROM decisions WHERE run_id = %s", (run,)); conn.execute("DELETE FROM fills WHERE book = %s", (BOOK,))
    again = plan["rebuy"]
    assert st["entered"] == 3 and set(again) == set(kept)                                   # NEWpump is not kept: a plain entry or pick
    assert (again["HELDpump"]["score"], again["HELDpump"]["threshold"], again["HELDpump"]["table"]) == (0.05, 0.01, table)
    assert again["HELDpump"]["ref_price"] == pytest.approx(1.1 * ref0["HELDpump"])          # the same size at this minute's price
    assert again["LOWpump"] == {"score": 0.005, "threshold": 0.01, "why": "score 0.005 < 0.010"}
    assert again["VETOpump"] == {"score": 0.05, "threshold": 0.01, "why": "dump veto"}
