"""The console's Overview page and the 3D brain (fly_trader/ui/api/{overview,brain}.py): the narrative says what the
Streamlit page said, the book's metrics, this minute's scoring, the race (hidden, racing, handed over) and the open
positions answer on either chain; wealth lines are thinned but keep their last mark; the brain topics keep the payload
contract (version 1 and the two-fly version 2 with /static/brain index URLs), and the playback endpoints serve a
minute's raw int8 activity and one neuron's day."""
from __future__ import annotations

import base64
import contextlib
import json
import re
import uuid
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from psycopg.types.json import Jsonb

from fly_trader import config, markets
from fly_trader.brain import activity, geometry
from fly_trader.db.connection import transaction
from fly_trader.ui.api import brain, overview
from tests.test_fly_brain_view import _npz, _tsv

MINT_A = "FLYmintAAAA1111111111111111111111111111pump"
MINT_B = "FLYmintBBBB2222222222222222222222222222pump"


@contextlib.contextmanager
def setting(key: str, value):
    """ui_settings[key] = value (None: absent) for the block, then the row as it was."""
    with transaction() as c:
        old = c.execute("SELECT value, updated_at FROM ui_settings WHERE key = %s", (key,)).fetchone()
        c.execute("DELETE FROM ui_settings WHERE key = %s", (key,))
        if value is not None:
            c.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s)", (key, Jsonb(value)))
    try:
        yield
    finally:
        with transaction() as c:
            c.execute("DELETE FROM ui_settings WHERE key = %s", (key,))
            if old:
                c.execute("INSERT INTO ui_settings (key, value, updated_at) VALUES (%s, %s, %s)", (key, Jsonb(old["value"]), old["updated_at"]))


@contextlib.contextmanager
def quiet(*extra: str):
    """No fly, no selector blob, no training, no handover on either chain: the state a stopped install shows."""
    keys = ("fly_status", "fly_status_rh", "selector_status", "selector_status_rh", "training_status", "handover", "handover_rh") + extra
    with contextlib.ExitStack() as st:
        for k in keys:
            st.enter_context(setting(k, None))
        yield


@contextlib.contextmanager
def seeded(marks=(), positions=()):
    """Insert wealth marks ``(beat_id, book, ts, wealth, exposure, n_open, drawdown)`` and positions (dicts), remove them after."""
    ids = []
    with transaction() as c:
        for beat, book, ts, w, exp, n_open, dd in marks:
            c.execute("INSERT INTO wealth_marks (beat_id, book, ts, wealth, exposure, n_open, drawdown) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                      (beat, book, ts, w, exp, n_open, dd))
        for p in positions:
            cols = list(p)
            ids.append(c.execute(f"INSERT INTO positions ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))}) RETURNING id",
                                 [p[k] for k in cols]).fetchone()["id"])
    try:
        yield ids
    finally:
        with transaction() as c:
            c.execute("DELETE FROM wealth_marks WHERE beat_id = ANY(%s)", ([m[0] for m in marks],))
            c.execute("DELETE FROM positions WHERE id = ANY(%s)", (ids,))


def _ok(r):
    assert r.status_code == 200, r.text
    return r.json()


# ---------------------------------------------------------------- the narrative
def _state(**kw) -> dict:
    s = {"model": {"id": 154, "run": {"threshold": 0.115, "horizon_min": 120},
                   "meta": {"trained_through": "2026-10-02", "horizon_min": 120, "model": {"min_age_h": 6.0, "min_resq_sol": 10.0, "min_vol_15m_sol": 5.0}}},
         "market": markets.SOL, "live_money": False, "trading_why": "Trading every minute.", "fly": {"stage": "trading", "line": 0.161}, "handover": None,
         "training": False, "train_status": {}}
    s = {**s, **kw}
    m = s["market"]                                                      # as ui/state.system_state: the wallet's, else the seat's paper book
    s.setdefault("money_book", m.live_book if s["live_money"] else (m.fly_book if s["handover"] else m.selector_book))
    return s


def test_narrative_says_what_the_streamlit_page_said(monkeypatch):
    monkeypatch.setattr(overview, "pinned_snapshot", lambda chain=None: None)
    paras = overview.narrative(_state()).split("\n\n")
    assert paras[0] == ("**Trading every minute.** The selector is paper trading with model **#154** (trained through 2026-10-02). Every minute it predicts the net "
                        "120-minute return of each PumpSwap token that traded, at least 6.0 hours past graduation, with a pool of at least 10.0 SOL and 5.0 SOL traded "
                        "in the last 15 minutes, and buys those predicted to make at least **+11.5%** — sized by how certain the model is (up to "
                        f"{markets.SOL.max_position_fraction():.0%} of the bankroll, never the {markets.SOL.gas_reserve():g} SOL gas reserve) — and sells it **120 minutes** "
                        "later. No real money is at risk.")
    assert "you pinned it" not in paras[1] and len(paras) == 3
    assert paras[2] == ("**The plastic fly** races the selector on its own paper book: it buys at a predicted +16.1% and learns every minute from each scored "
                        "token's realized return, two hours later.")
    monkeypatch.setattr(overview, "pinned_snapshot", lambda chain=None: 154)
    paras = overview.narrative(_state(live_money=True, handover={"at": "x"}, training=True, train_status={"stage": "training", "step": 3, "total": 10})).split("\n\n")
    assert paras[0].endswith("Trades spend real SOL from the bot wallet.")
    assert paras[1].endswith(" **It trades because you pinned it** (`fly-trader pin-selector`); unpin it to let a current model take over.")
    assert paras[0].startswith("**Trading every minute.** The selector races the fly on paper with model **#154**")
    assert paras[2].startswith("**The plastic fly** holds the seat and trades the bot wallet live; its paper book is the mirror.") and paras[3] == "Training is running: training (3/10)."
    live = overview.narrative(_state(live_money=True)).split("\n\n")                   # live money without the handover (LIVE_WITHOUT_HANDOVER)
    assert "The selector picks what the bot wallet trades, live, with model **#154**" in live[0] and "paper trading" not in live[0]
    assert live[-1].startswith("**The plastic fly** trades the bot wallet live: it buys what the selector buys") and live[-1].endswith("races the selector for the seat.")
    sel_live = overview.narrative(_state(live_money=True, selector_live=True)).split("\n\n")   # selector in live seat while fly races on paper
    assert "The selector picks what the bot wallet trades, live, with model **#154**" in sel_live[0]
    assert sel_live[-1].startswith("**The plastic fly** races the selector on its own paper book to earn the live seat:")
    rh = overview.narrative(_state(market=markets.RH, fly={}, trading_why="The trading engine is stopped.")).split("\n\n")
    assert "graduated Pons pool on Robinhood Chain (prices in ETH" in rh[0] and f"a pool of at least {markets.RH.min_resq():.3g} ETH" in rh[0]
    assert rh[-1] == "**The trading engine is stopped.** Start the trading engine on the Processes page to trade."
    assert overview.narrative(_state(model=None, fly={"stage": "not trading"}, trading_why="X.")) == "**X.** Start the trading engine on the Processes page to trade."


# ---------------------------------------------------------------- summary, this minute, race, book
def test_summary_metrics_follow_the_selector_book(console):
    with quiet():
        base = _ok(console.topic("overview.summary", chain="sol"))
        marks = [(-81001, "paper_selector", "2100-01-01 00:00+00", 5.1, 0.1, 1, 0.0), (-81002, "paper_selector", "2100-01-01 00:01+00", 5.2, 0.2, 1, 0.0),
                 (-81003, "paper_selector", "2100-01-01 00:02+00", 5.3, 0.25, 2, 0.0123)]
        now = datetime.now(timezone.utc)
        pos = [{"book": "paper_selector", "mint": MINT_A, "status": "closed", "realized_sol": 0.2, "cost_sol": 0.5, "closed_at": now},
               {"book": "paper_selector", "mint": MINT_B, "status": "closed", "realized_sol": -0.05, "cost_sol": 0.5, "closed_at": now},
               {"book": "paper_selector", "mint": "OPENmint1", "status": "open", "cost_sol": 0.15, "opened_at": now},
               {"book": "paper_selector", "mint": "OPENmint2", "status": "open", "cost_sol": 0.10, "opened_at": now}]
        with seeded(marks, pos):
            d = _ok(console.topic("overview.summary", chain="sol"))
            t = _ok(console.topic("trades.summary", chain="sol", book="paper_selector"))
    cap = markets.SOL.capital()
    assert d["market"]["chain"] == "sol" and d["market"]["unit"] == "SOL" and d["capital"] == cap
    assert d["narrative"] == "**The trading engine is stopped.** Start the trading engine on the Processes page to trade."
    assert d["marked"] and d["wealth"] == 5.3 and d["exposure"] == 0.25 and d["n_open"] == 2 and d["drawdown"] == pytest.approx(0.0123)
    assert d["closed"] == base["closed"] + 2 and d["wins"] == base["wins"] + 1 and d["pnl"] == pytest.approx((base["pnl"] or 0) + 0.15)
    assert d["win_rate"] == pytest.approx(d["wins"] / d["closed"])
    assert (t["metrics"]["n"], t["metrics"]["wins"], t["metrics"]["open"], t["metrics"]["open_cost"]) == (d["closed"], d["wins"], d["n_open"], pytest.approx(d["open_cost"]))
    assert t["metrics"]["win_rate"] == pytest.approx(d["win_rate"]) and t["metrics"]["realized"] == pytest.approx(d["pnl"])
    assert d["spark"][-1] == 5.3 and len(d["spark"]) <= 180 and len(d["dd_spark"]) == len(d["spark"])
    assert d["pnl_spark"][-2:] == pytest.approx([d["pnl"] + 0.05, d["pnl"]])            # cumulative, ending at the total (the −0.05 trade closed last)
    assert d["wealth_help"] == f"Started at {cap:g} SOL; open positions valued net of exit costs."


def test_this_minute_from_the_selector_blob(console):
    blob = {"minute": "2026-10-16T14:53:00+00:00", "mints_traded": 411, "eligible": 150, "score_max": 0.21, "threshold": 0.115, "picks": 1, "entered": 1, "exited": 2,
            "latency_s": 9.2, "top_scores": [[MINT_A, 0.21], [MINT_B, 0.05]]}
    with quiet():
        d = _ok(console.topic("overview.minute", chain="sol"))
        assert d["minute"] is None and d["runner"] is False and d["top"] == []
        console.sup.alive_set.add("runner")
        with transaction() as c:
            c.execute("INSERT INTO corpus_meta (mint, symbol) VALUES (%s, 'FLY') ON CONFLICT (mint) DO UPDATE SET symbol = 'FLY'", (MINT_A,))
        try:
            with setting("selector_status", blob):
                d = _ok(console.topic("overview.minute", chain="sol"))
        finally:
            with transaction() as c:
                c.execute("DELETE FROM corpus_meta WHERE mint = %s", (MINT_A,))
    assert d["runner"] is True and d["minute_hm"] == "14:53" and d["scored_at"]
    assert (d["mints_traded"], d["eligible"], d["score_max"], d["threshold"], d["picks"], d["entered"], d["exited"], d["latency_s"]) == (411, 150, 0.21, 0.115, 1, 1, 2, 9.2)
    assert d["top"] == [{"mint": MINT_A, "token": f"FLY · {MINT_A[:4]}…", "score": 0.21}, {"mint": MINT_B, "token": f"{MINT_B[:6]}…", "score": 0.05}]
    assert d["trading"] == "holding" and d["trading_why"].startswith("The market feed is stale")          # the feed thread is not running
    mk = markets.SOL
    assert d["eligible_help"] == f"Pool ≥ {mk.min_resq():.3g} SOL and ≥ {mk.min_vol_15m():.3g} SOL traded in the last 15 minutes."


def test_race_hidden_racing_and_handed_over(console, monkeypatch):
    with quiet():
        real = overview.marks
        monkeypatch.setattr(overview, "marks", lambda *a, **k: [])
        assert _ok(console.topic("overview.race", chain="sol")) == {"hidden": True, "unit": "SOL"}
        monkeypatch.setattr(overview, "marks", real)
        base = {m["book"]: m for m in _ok(console.topic("overview.race", chain="sol")).get("metrics") or []}
        now = datetime.now(timezone.utc)
        marks = [(-82001, "paper_selector", now - timedelta(days=3), 5.0, 0, 0, 0), (-82002, "paper_fly", now - timedelta(days=3), 5.0, 0, 0, 0),
                 (-82003, "paper_selector", now - timedelta(days=1), 5.4, 0, 0, 0), (-82004, "paper_fly", now - timedelta(days=1), 5.2, 0, 0, 0)]
        pos = [{"book": b, "mint": m, "status": "closed", "realized_sol": r, "cost_sol": 0.5, "closed_at": now - timedelta(days=2)}
               for b, m, r in (("paper_selector", MINT_A, 0.4), ("paper_fly", MINT_A, 0.1), ("paper_fly", MINT_B, 0.1), ("paper_fly", "OLDmint", 9.0))]
        pos[-1]["closed_at"] = now - timedelta(days=20)                                    # outside the 14 days
        with seeded(marks, pos), setting("fly_status", {"stage": "trading", "race_started_at": (now - timedelta(days=3)).timestamp()}):
            d = _ok(console.topic("overview.race", chain="sol"))
            with setting("handover", {"at": (now - timedelta(hours=3)).isoformat(), "fly_pnl_sol": 0.5, "selector_pnl_sol": 0.25, "days": 14}):
                h = _ok(console.topic("overview.race", chain="sol"))
                review = {"at": (now - timedelta(hours=1)).timestamp(), "at_iso": (now - timedelta(hours=1)).isoformat(), "lead": "fly",
                          "window_from": (now - timedelta(days=1)).timestamp(), "fly_return": 0.2, "selector_return": 0.8}
                with setting("handover_review", review):                    # the seat review's window: both books from its start
                    w = _ok(console.topic("overview.race", chain="sol"))
    assert d["hidden"] is False and d["handover"] is False and d["success"] is None
    assert re.fullmatch(rf"The fly takes the lead when it returns more per SOL staked than the selector over the last 14 days, with at least {config.HANDOVER_MIN_TRADES} "
                        rf"trades after {config.HANDOVER_MIN_RACE_DAYS:g} day{'s' if config.HANDOVER_MIN_RACE_DAYS != 1 else ''} of racing · racing for \d+\.\d days\.", d["caption"])
    m = {x["book"]: x for x in d["metrics"]}
    assert [x["title"].split(" · ")[0] for x in d["metrics"]] == ["Selector", "Fly"]           # "14 days", or "since" the race began
    assert m["paper_selector"]["n"] == base.get("paper_selector", {}).get("n", 0) + 1 and m["paper_fly"]["n"] == base.get("paper_fly", {}).get("n", 0) + 2
    assert m["paper_fly"]["pnl"] == pytest.approx((base.get("paper_fly", {}).get("pnl") or 0) + 0.2)
    assert 1 <= len(d["days"]) <= 15 and all(len(x["daily"]) == len(d["days"]) for x in d["metrics"])
    assert sum(m["paper_fly"]["daily"]) == pytest.approx(m["paper_fly"]["pnl"]) and sum(m["paper_selector"]["daily"]) == pytest.approx(m["paper_selector"]["pnl"])
    names = [s["name"] for s in d["series"]]
    assert names == [b for b in ("paper_selector", "paper_fly", "live") if b in names] and {"paper_selector", "paper_fly"} <= set(names)
    assert m["paper_fly"]["ret"] is not None and m["paper_selector"]["ret"] is not None
    assert h["handover"] is True and h["caption"] is None and [x["title"] for x in h["metrics"]][-1].startswith("Live · ")
    wm = {x["book"]: x for x in w["metrics"]}                                  # the seeded trades closed 2 days ago: before the window
    assert w["success"] is None and w["caption"].startswith("The fly leads, re-checked every 24 h on return per SOL staked over the window")
    assert "the fly +20.00 % per SOL staked vs the selector's +80.00 %" in w["caption"]
    assert all(x["title"].startswith(("Selector · since", "Fly · since", "Live · since")) for x in w["metrics"])
    assert wm["paper_selector"]["n"] <= base.get("paper_selector", {}).get("n", 0) and wm["paper_fly"]["n"] <= base.get("paper_fly", {}).get("n", 0)
    assert len(w["days"]) == 2 and all(len(x["daily"]) == 2 for x in w["metrics"])
    # Regression: a window spanning 13d22h crosses 15 UTC calendar days (partial start day included)
    span_since = now - timedelta(days=13, hours=22)
    span_pos = [{"book": "paper_fly", "mint": "SPANmint1", "status": "closed", "realized_sol": 0.123, "cost_sol": 1.0,
                 "closed_at": span_since + timedelta(minutes=5)}]
    with quiet(), seeded([], span_pos), setting("fly_status", {"stage": "trading", "race_started_at": span_since.timestamp()}), setting("handover_review", None):
        sp = _ok(console.topic("overview.race", chain="sol"))
    spm = {x["book"]: x for x in sp["metrics"]}
    assert sum(spm["paper_fly"]["daily"]) == pytest.approx(spm["paper_fly"]["pnl"])
    assert h["success"] == ("The fly took the selector's seat 3.0 h ago: +0.5 SOL vs +0.25 SOL over 14 days. "
                            "Live trading waits for LIVE_ENABLED=1, the live prerequisites and a funded wallet.")


def test_achievements_reports_every_seat_gate(console, monkeypatch, tmp_path):
    """overview.achievements mirrors FlyBook._handover_check and try_start gate by gate."""
    from fly_trader.train import fly_selector
    monkeypatch.setattr(config, "HANDOVER_DAYS", 14)
    monkeypatch.setattr(config, "HANDOVER_MIN_RACE_DAYS", 1.0)
    monkeypatch.setattr(config, "HANDOVER_MIN_TRADES", 2)
    monkeypatch.setattr(config, "HANDOVER_BEAT_SELECTOR", True)
    monkeypatch.setattr(config, "SEAT_REVIEW_HOURS", 24.0)
    now = datetime.now(timezone.utc)
    fake_boot = tmp_path / "fly_sol.pt"
    fake_boot.write_bytes(b"pt")
    good_meta = {"chain": "sol", "gates_ok": True, "data": fly_selector.fly_version("sol")}
    bad_meta = {"chain": "sol", "gates_ok": False, "gate_failures": ["low mbon share"], "data": fly_selector.fly_version("sol")}
    with transaction() as conn:
        run_id = str(uuid.uuid4())
        conn.execute("INSERT INTO runs (run_id, kind, config, status) VALUES (%s, 'fly_selector', '{}', 'done')", (run_id,))
        missing_id = conn.execute(
            "INSERT INTO brain_snapshots (run_id, path, kind, note) VALUES (%s, %s, 'fly_selector', %s) RETURNING id",
            (run_id, str(tmp_path / "missing.pt"), json.dumps(good_meta)),
        ).fetchone()["id"]
    # Isolate from leftover fly_selector snapshots inserted by prior pytest sessions whose temp files remain on disk.
    orig_latest = fly_selector.latest_paper_admissible

    def _scoped_latest(conn, chain="sol", _min_id=missing_id):
        row = orig_latest(conn, chain=chain)
        return row if (row is not None and int(row["id"]) >= _min_id) else None

    monkeypatch.setattr(fly_selector, "latest_paper_admissible", _scoped_latest)
    try:
        with quiet(), setting("fly_status", {}), setting("handover", None), setting("handover_review", None):
            d0 = _ok(console.topic("overview.achievements", chain="sol"))
        g0 = {g["key"]: g for g in d0["gates"]}
        assert d0["cleared"] == 0 and d0["total"] == 5 and d0["eligible"] is False and d0["seat_held"] is False
        assert g0["bootstrap"]["passed"] is False and g0["bootstrap"]["detail"] == "bootstrap file missing"
        assert g0["racing"]["passed"] is False and g0["holdout"]["passed"] is False
        assert g0["trades"]["passed"] is False and g0["performance"]["passed"] is False

        with transaction() as conn:
            conn.execute("UPDATE brain_snapshots SET path = %s, note = %s WHERE id = %s",
                         (str(fake_boot), json.dumps(bad_meta), missing_id))
        with quiet(), setting("fly_status", {"stage": "trading", "race_started_at": (now - timedelta(hours=12)).timestamp()}), \
                setting("handover", None), setting("handover_review", None):
            d1 = _ok(console.topic("overview.achievements", chain="sol"))
        g1 = {g["key"]: g for g in d1["gates"]}
        assert g1["bootstrap"]["passed"] is False and "low mbon share" in g1["bootstrap"]["detail"]
        assert g1["racing"]["passed"] is True and g1["holdout"]["passed"] is False and "12." in g1["holdout"]["detail"]

        with transaction() as conn:
            conn.execute("UPDATE brain_snapshots SET note = %s WHERE id = %s", (json.dumps(good_meta), missing_id))
        pos = [
            {"book": "paper_fly", "mint": MINT_A, "status": "closed", "realized_sol": 0.10, "cost_sol": 0.50, "closed_at": now - timedelta(hours=6)},
            {"book": "paper_fly", "mint": MINT_B, "status": "closed", "realized_sol": 0.05, "cost_sol": 0.50, "closed_at": now - timedelta(hours=4)},
            {"book": "paper_selector", "mint": MINT_A, "status": "closed", "realized_sol": 0.02, "cost_sol": 0.50, "closed_at": now - timedelta(hours=5)},
        ]
        review = {"at": (now - timedelta(hours=1)).timestamp(), "at_iso": (now - timedelta(hours=1)).isoformat(), "lead": "selector",
                  "window_from": (now - timedelta(days=2)).timestamp()}
        with quiet(), seeded([], pos), setting("fly_status", {"stage": "trading", "race_started_at": (now - timedelta(days=3)).timestamp()}), \
                setting("handover", None), setting("handover_review", review):
            d2 = _ok(console.topic("overview.achievements", chain="sol"))
            r2 = _ok(console.topic("overview.race", chain="sol"))
        g2 = {g["key"]: g for g in d2["gates"]}
        assert d2["eligible"] is True and d2["cleared"] == 5 and d2["seat_held"] is False and d2["review_due"] is False
        assert g2["bootstrap"]["passed"] is True and f"#{missing_id}" in g2["bootstrap"]["detail"]
        assert g2["holdout"]["passed"] is True and g2["trades"]["passed"] is True and g2["trades"]["detail"] == "2 / 2"
        assert g2["performance"]["passed"] is True and "+15.00% vs +4.00%" in g2["performance"]["detail"]
        # overview.race and overview.achievements share one single source of truth
        rm2 = {m["book"]: m for m in r2["metrics"]}
        assert r2["since"] == d2["since"] and rm2["paper_fly"]["n"] == 2 and sum(rm2["paper_fly"]["daily"]) == pytest.approx(rm2["paper_fly"]["pnl"])

        # Tie within 0.25 pp: challenger CANNOT take seat (red), incumbent KEEPS seat (green)
        tie_pos = [
            {"book": "paper_fly", "mint": MINT_A, "status": "closed", "realized_sol": 0.0327, "cost_sol": 1.0, "closed_at": now - timedelta(hours=4)},
            {"book": "paper_fly", "mint": MINT_B, "status": "closed", "realized_sol": 0.0327, "cost_sol": 1.0, "closed_at": now - timedelta(hours=3)},
            {"book": "paper_selector", "mint": MINT_A, "status": "closed", "realized_sol": 0.0320, "cost_sol": 1.0, "closed_at": now - timedelta(hours=4)},
        ]
        with quiet(), seeded([], tie_pos), setting("fly_status", {"stage": "trading", "race_started_at": (now - timedelta(days=3)).timestamp()}), \
                setting("handover", None), setting("handover_review", review):
            dt_ch = _ok(console.topic("overview.achievements", chain="sol"))
        with quiet(), seeded([], tie_pos), setting("fly_status", {"stage": "trading", "race_started_at": (now - timedelta(days=3)).timestamp()}), \
                setting("handover", {"at": now.isoformat(), "bootstrap": missing_id}), setting("handover_review", review):
            dt_inc = _ok(console.topic("overview.achievements", chain="sol"))
        g_ch = {g["key"]: g for g in dt_ch["gates"]}
        g_inc = {g["key"]: g for g in dt_inc["gates"]}
        assert dt_ch["eligible"] is False and g_ch["performance"]["passed"] is False and "needs > 0.25 pp" in g_ch["performance"]["detail"]
        assert dt_inc["seat_held"] is True and dt_inc["eligible"] is True and g_inc["performance"]["passed"] is True and "tie holds seat" in g_inc["performance"]["detail"]

        # Incumbent behind beyond tie band -> red "will lose seat"
        lose_pos = [
            {"book": "paper_fly", "mint": MINT_A, "status": "closed", "realized_sol": 0.01, "cost_sol": 1.0, "closed_at": now - timedelta(hours=4)},
            {"book": "paper_fly", "mint": MINT_B, "status": "closed", "realized_sol": 0.01, "cost_sol": 1.0, "closed_at": now - timedelta(hours=3)},
            {"book": "paper_selector", "mint": MINT_A, "status": "closed", "realized_sol": 0.05, "cost_sol": 1.0, "closed_at": now - timedelta(hours=4)},
        ]
        with quiet(), seeded([], lose_pos), setting("fly_status", {"stage": "trading", "race_started_at": (now - timedelta(days=3)).timestamp()}), \
                setting("handover", {"at": now.isoformat(), "bootstrap": missing_id}), setting("handover_review", review):
            dt_lose = _ok(console.topic("overview.achievements", chain="sol"))
        g_lose = {g["key"]: g for g in dt_lose["gates"]}
        assert dt_lose["seat_held"] is True and dt_lose["eligible"] is False
        assert g_lose["performance"]["passed"] is False and "will lose seat" in g_lose["performance"]["detail"]

        # Seat held + RH isolation (no RH bootstrap/trades seeded)
        with quiet(), setting("fly_status", {"stage": "trading", "race_started_at": (now - timedelta(days=3)).timestamp()}), \
                setting("handover", {"at": now.isoformat(), "bootstrap": missing_id}), \
                setting("fly_status_rh", {"stage": "trading", "race_started_at": (now - timedelta(days=3)).timestamp()}), \
                setting("handover_rh", None), setting("handover_rh_review", None):
            d3 = _ok(console.topic("overview.achievements", chain="sol"))
            drh = _ok(console.topic("overview.achievements", chain="rh"))
        assert d3["seat_held"] is True
        grh = {g["key"]: g for g in drh["gates"]}
        assert drh["seat_held"] is False and grh["bootstrap"]["passed"] is False and grh["trades"]["detail"] == "0 / 2"
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM brain_snapshots WHERE id = %s", (missing_id,))
            conn.execute("DELETE FROM runs WHERE run_id = %s", (run_id,))


def test_book_lists_open_positions_and_the_wealth_line(console):
    now = datetime.now(timezone.utc)
    pos = [{"book": "paper_selector", "mint": MINT_A, "status": "open", "cost_sol": 0.5, "entry_price": 1.0, "last_mark_price": 1.1, "hold_s": 1800,
            "opened_at": now - timedelta(minutes=10)},
           {"book": "paper_selector", "mint": MINT_B, "status": "open", "cost_sol": 0.25, "entry_price": None, "last_mark_price": None, "hold_s": None,
            "opened_at": now - timedelta(minutes=12), "strategy": "capitulation"}]
    marks = [(-83001, "paper_selector", "2100-01-02 00:00+00", 6.0, 0, 0, 0), (-83002, "paper_selector", "2100-01-02 00:01+00", 6.5, 0, 0, 0)]
    with quiet(), seeded(marks, pos):
        d = _ok(console.topic("overview.book", chain="sol"))
    assert d["unit"] == "SOL" and d["history"][-2:] == [["2100-01-02T00:00:00+00:00", 6.0], ["2100-01-02T00:01:00+00:00", 6.5]]
    rows = {r["mint"]: r for r in d["positions"]}
    a, b = rows[MINT_A], rows[MINT_B]
    assert a["token"] == f"{MINT_A[:6]}…" and a["strategy"] == "—" and a["held_min"] == pytest.approx(10, abs=0.2) and a["exits_in_min"] == pytest.approx(20, abs=0.2)
    assert a["cost"] == 0.5 and a["ret"] == pytest.approx(10.0)
    assert b["strategy"] == "capitulation" and b["ret"] is None and b["exits_in_min"] == pytest.approx(30 - 12, abs=0.2)     # no hold_s: the model's horizon, else 30


def test_sell_now_sells_a_live_position_through_its_chains_mirror(console, monkeypatch):
    """Sell Now (``overview.sell_now``): refused while the wallet may not sign (a test never signs) and for a position not
    open in the chain's live book; else the chain's mirror sells it, and the message says what the booked sale brought."""
    from types import SimpleNamespace

    from fly_trader.agent import live_first

    class Mirror:
        sold: list = []

        def sell_now(self, conn, position_id):          # the sale, filled and booked at once: +0.01 SOL on 0.2
            self.sold.append(position_id)
            conn.execute("UPDATE positions SET status = 'closed', closed_at = now(), realized_sol = 0.01 WHERE id = %s", (position_id,))
            return 0

        def sale_result(self, did, timeout):
            return SimpleNamespace(ok=True, error=None)

    pos = [{"book": "live", "mint": MINT_A, "status": "open", "cost_sol": 0.2, "entry_price": 1.0, "opened_at": datetime.now(timezone.utc)}]
    monkeypatch.setitem(live_first._MIRRORS, "sol", Mirror())
    with seeded(positions=pos) as (pid,):
        r = console.act("overview.sell_now", {"chain": "sol", "position_id": pid})
        assert r.status_code == 409 and "may not sign" in r.json()["error"] and Mirror.sold == []
        monkeypatch.setattr(live_first, "signing_refused", lambda chain: None)
        assert console.act("overview.sell_now", {"chain": "sol", "position_id": -1}).status_code == 404
        monkeypatch.setattr(config, "RH_ENABLED", True)
        assert console.act("overview.sell_now", {"chain": "rh", "position_id": pid}).status_code == 404       # not in Robinhood Chain's live book
        d = _ok(console.act("overview.sell_now", {"chain": "sol", "position_id": pid}))
        assert d["message"] == f"Sold {MINT_A[:6]}…: +0.01 SOL (+5.0%)" and d["booked"] and Mirror.sold == [pid]
        r = console.act("overview.sell_now", {"chain": "sol", "position_id": pid})
        assert r.status_code == 409 and "no longer open" in r.json()["error"] and Mirror.sold == [pid]


def test_wealth_lines_are_thinned_but_end_at_the_last_mark():
    t0 = datetime(2100, 2, 1, tzinfo=timezone.utc)
    marks = [(-84000 - i, "test_overview_thin", t0 + timedelta(minutes=i), 1.0 + i / 100, 0, 0, 0) for i in range(60)]
    with seeded(marks):
        raw = overview.marks(["test_overview_thin"], points=100)
        thin = overview.marks(["test_overview_thin"], points=10)
    assert len(raw) == 60 and [r["wealth"] for r in raw] == [m[3] for m in marks]
    assert 8 <= len(thin) <= 12 and thin[-1]["ts"] == marks[-1][2] and thin[-1]["wealth"] == pytest.approx(marks[-1][3])
    assert [r["ts"] for r in thin] == sorted(r["ts"] for r in thin)


def test_overview_answers_on_robinhood_chain(console, monkeypatch):
    """The page follows the chain picker: Robinhood Chain's books and unit (test_rh_ui rendered overview.py on both chains)."""
    monkeypatch.setattr(config, "RH_ENABLED", True)
    with quiet():
        s = _ok(console.topic("overview.summary", chain="rh"))
        m = _ok(console.topic("overview.minute", chain="rh"))
        r = _ok(console.topic("overview.race", chain="rh"))
        b = _ok(console.topic("overview.book", chain="rh"))
    assert s["market"]["chain"] == "rh" and s["market"]["selector_book"] == "paper_rh_selector" and s["wealth_help"].endswith("ETH; open positions valued net of exit costs.")
    assert m["unit"] == "ETH" and "ETH traded in the last 15 minutes" in m["eligible_help"]
    assert r["unit"] == "ETH" and b["unit"] == "ETH"
    monkeypatch.setattr(config, "RH_ENABLED", False)                                          # RH off: the picker's choice falls back to Solana
    assert _ok(console.topic("overview.summary", chain="rh"))["market"]["chain"] == "sol"


# ---------------------------------------------------------------- setups by day
def test_a_tokens_picks_are_one_setup_until_a_gap_and_its_trades_count_on_their_day():
    t = datetime(2026, 10, 10, 3, 0, tzinfo=timezone.utc)
    picks = [("paper_selector", "A", t, True), ("paper_selector", "A", t + timedelta(minutes=10), False),          # one setup, taken
             ("paper_selector", "A", t + timedelta(minutes=50), False),                                            # 40 minutes on: a new one, vetoed
             ("paper_selector", "B", t + timedelta(hours=20, minutes=55), False), ("paper_selector", "B", t + timedelta(hours=21, minutes=10), True),   # over midnight
             ("paper_rh_selector", "C", t, True)]
    per = overview.setups_by_day(picks)
    assert per[("paper_selector", t.date())] == {"setups": 3, "trades": 1}
    assert per[("paper_selector", (t + timedelta(days=1)).date())] == {"setups": 0, "trades": 1}
    assert per[("paper_rh_selector", t.date())] == {"setups": 1, "trades": 1}
    assert overview._is_pick("selector_enter", None) and overview._is_pick("blocked", "dump veto (P(≤-17 %) ≥ 0.43)")
    assert not overview._is_pick("blocked", "held") and not overview._is_pick("selector_exit", None)


def test_setups_topic_counts_todays_picks_and_marks_the_days_the_selector_did_not_run(console, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PG_ARCHIVE_DIR", tmp_path)                                    # no reset archives
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0); run = str(uuid.uuid4()); mint = f"FLYsetup{uuid.uuid4().hex[:8]}"
    book = {"book": "paper_selector"}
    with transaction() as c:
        c.execute("INSERT INTO runs (run_id, kind, config) VALUES (%s, 'selector', %s)", (run, Jsonb(book)))
        c.execute("INSERT INTO beats (run_id, ts, beat_no) VALUES (%s, %s, 1)", (run, now))
        c.execute("INSERT INTO decisions (ts, kind, mint, detail) VALUES (%s, 'selector_enter', %s, %s)", (now, mint, Jsonb(book)))
        c.execute("INSERT INTO decisions (ts, kind, mint, rail, reason, detail) VALUES (%s, 'blocked', %s, 'held', 'selector pick not taken', %s)",
                  (now + timedelta(minutes=1), mint, Jsonb(book)))                              # a re-pick of the held token: no new setup
    try:
        before = {r["day"]: r for r in _ok(console.topic("overview.setups"))["chains"][0]["days"]}
        with transaction() as c:
            c.execute("DELETE FROM decisions WHERE mint = %s", (mint,))
        after = {r["day"]: r for r in _ok(console.topic("overview.setups"))["chains"][0]["days"]}
    finally:
        with transaction() as c:
            c.execute("DELETE FROM decisions WHERE mint = %s", (mint,)); c.execute("DELETE FROM beats WHERE run_id = %s", (run,))
            c.execute("DELETE FROM runs WHERE run_id = %s", (run,))
    today = now.date().isoformat()
    assert len(before) == 30 and list(before)[-1] == today and before[today]["ran"] > 0
    assert (before[today]["setups"] - after[today]["setups"], before[today]["trades"] - after[today]["trades"]) == (1, 1)
    quiet_day = (now - timedelta(days=29)).date().isoformat()
    assert before[quiet_day]["ran"] > 0 or before[quiet_day]["setups"] is None                 # no bar on a day the selector book did not run



def test_after_the_handover_the_setups_are_the_flys(console, monkeypatch, tmp_path):
    """A paper-only install handed over on 2026-11-04 and its chart showed no setups after it while the fly traded every day: the
    selector book stops at the handover, so from then on the chart counts the fly book's picks and minutes."""
    monkeypatch.setattr(config, "PG_ARCHIVE_DIR", tmp_path)
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0); at = now - timedelta(minutes=30)
    runs = {"paper_selector": str(uuid.uuid4()), "paper_fly": str(uuid.uuid4())}; tag = uuid.uuid4().hex[:8]
    with transaction() as c:
        saved = c.execute("SELECT value FROM ui_settings WHERE key = 'handover'").fetchone()
        c.execute("INSERT INTO ui_settings (key, value) VALUES ('handover', %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                  (Jsonb({"at": at.isoformat(), "chain": "sol"}),))
        for book, run in runs.items():
            c.execute("INSERT INTO runs (run_id, kind, config) VALUES (%s, %s, %s)", (run, "selector" if book == "paper_selector" else "fly", Jsonb({"book": book})))
        c.execute("INSERT INTO beats (run_id, ts, beat_no) VALUES (%s, %s, 1)", (runs["paper_selector"], at - timedelta(minutes=5)))
        c.execute("INSERT INTO beats (run_id, ts, beat_no) VALUES (%s, %s, 1)", (runs["paper_fly"], now))
        c.execute("INSERT INTO decisions (ts, kind, mint, detail) VALUES (%s, 'selector_enter', %s, %s)", (at - timedelta(minutes=5), f"SELbefore{tag}", Jsonb({"book": "paper_selector"})))
        c.execute("INSERT INTO decisions (ts, kind, mint, detail) VALUES (%s, 'fly_enter', %s, %s)", (at - timedelta(minutes=4), f"FLYbefore{tag}", Jsonb({"book": "paper_fly"})))
        c.execute("INSERT INTO decisions (ts, kind, mint, detail) VALUES (%s, 'fly_enter', %s, %s)", (now, f"FLYafter{tag}", Jsonb({"book": "paper_fly"})))
    try:
        d = _ok(console.topic("overview.setups"))["chains"][0]
        with transaction() as c:
            c.execute("DELETE FROM decisions WHERE mint LIKE %s", (f"%{tag}",))
        base = _ok(console.topic("overview.setups"))["chains"][0]
    finally:
        with transaction() as c:
            c.execute("DELETE FROM decisions WHERE mint LIKE %s", (f"%{tag}",))
            for run in runs.values():
                c.execute("DELETE FROM beats WHERE run_id = %s", (run,)); c.execute("DELETE FROM runs WHERE run_id = %s", (run,))
            if saved:
                c.execute("UPDATE ui_settings SET value = %s WHERE key = 'handover'", (Jsonb(saved["value"]),))
            else:
                c.execute("DELETE FROM ui_settings WHERE key = 'handover'")
    today = now.date().isoformat()
    assert d["seat"] == {"book": "fly", "since": at.isoformat()}
    assert (d["setups"] - base["setups"], d["trades"] - base["trades"]) == (2, 2)     # the selector's before, the fly's after; not the fly's before
    assert {r["day"]: r for r in d["days"]}[today]["ran"] > 0


def test_after_the_handover_the_money_pages_show_the_flys_book(console):
    """A paper-only install handed over on 2026-11-04 and trades on paper: its Overview and Trades page kept showing the stopped
    selector book (5.42 SOL, no trade since) while its fly traded every day. Without live money the pages show the paper
    book in the seat: the selector's, the fly's after the handover."""
    with transaction() as c:
        saved = c.execute("SELECT value FROM ui_settings WHERE key = 'handover'").fetchone()
        c.execute("DELETE FROM ui_settings WHERE key = 'handover'")
    try:
        before = (_ok(console.topic("overview.summary"))["book"], _ok(console.topic("overview.book"))["book"], _ok(console.topic("trades.books"))["default"])
        with transaction() as c:
            c.execute("INSERT INTO ui_settings (key, value) VALUES ('handover', %s)", (Jsonb({"at": "2026-11-04T08:00:00+00:00", "chain": "sol"}),))
        after = (_ok(console.topic("overview.summary"))["book"], _ok(console.topic("overview.book"))["book"], _ok(console.topic("trades.books"))["default"])
        summary_book = _ok(console.topic("trades.summary"))["book"]                      # no book asked: the money's
    finally:
        with transaction() as c:
            c.execute("DELETE FROM ui_settings WHERE key = 'handover'")
            if saved:
                c.execute("INSERT INTO ui_settings (key, value) VALUES ('handover', %s)", (Jsonb(saved["value"]),))
    assert before == ("paper_selector",) * 3 and after == ("paper_fly",) * 3 and summary_book == "paper_fly"

# ---------------------------------------------------------------- the brain
T0 = datetime(2026, 10, 16, 14, 0, tzinfo=timezone.utc).timestamp()
META = {"connectome_sha256": "abc", "connectome_file": "c.npz", "n": 6, "pop_ranges": {"KC": [0, 2], "MBON_APP": [2, 3], "MBON_AV": [3, 4]}, "coverage": {"centroid": 2}}
META_FULL = {"connectome_sha256": "abc", "connectome_file": "c.npz", "n": 8, "pop_ranges": {"KC": [0, 2], "MBON_APP": [2, 3], "MBON_AV": [3, 4]},
             "flies": {"memecoin": {"n": 6, "index": "index_memecoin.bin"}, "kalshi": {"n": 6, "index": "index_kalshi.bin"}}}


@pytest.fixture
def brain_dirs(tmp_path, monkeypatch):
    """Each active fly's activity and state directories under tmp_path, the brain caches cleared."""
    d = {"memecoin": (tmp_path / "act", tmp_path / "plastic"), "hl": (tmp_path / "act_hl", tmp_path / "plastic_hl")}
    monkeypatch.setattr(config, "BRAIN_DIR", tmp_path)
    monkeypatch.setattr(brain, "_dirs", lambda fly: d[fly])
    monkeypatch.setattr(brain, "activity_dir", lambda: d["memecoin"][0])
    monkeypatch.setattr(brain, "geometry", lambda: META)
    for fn in (brain.minutes, brain.activity_at, brain.neuron_history):
        fn.cache_clear()
    return d


def _write(d, minute: int, values, *, n_rows=40, n_cand=7, connectome="c.npz"):
    activity.write(d, T0 + 60 * minute, np.asarray(values, dtype=np.int8), n_rows=n_rows, n_cand=n_cand, connectome=connectome)


def test_activity_endpoint_serves_a_minute_as_raw_int8(console, brain_dirs):
    d = brain_dirs["memecoin"][0]
    _write(d, 0, [1, 2, 3, 4, 5, 6]); _write(d, 1, [-127, 0, 127, 9, 8, 7], n_cand=0)
    r = console.get("/api/brain/activity/memecoin/20261016T1401")
    assert r.status_code == 200 and r.headers["content-type"] == "application/octet-stream"
    assert np.frombuffer(r.content, dtype=np.int8).tolist() == [-127, 0, 127, 9, 8, 7]
    assert (r.headers["x-minute"], r.headers["x-rows"], r.headers["x-candidates"], r.headers["x-connectome"]) == ("2026-10-16T14:01:00+00:00", "40", "0", "c.npz")
    assert "immutable" in r.headers["cache-control"]
    for bad in ("/api/brain/activity/memecoin/20261016T1402", "/api/brain/activity/memecoin/..%2F..%2Fx", "/api/brain/activity/memecoin/2026101", "/api/brain/activity/dog/20261016T1401"):
        assert console.get(bad).status_code == 404, bad
    assert console.get("/api/brain/activity/kalshi/20261016T1401").status_code == 404         # the Kalshi fly keeps its own minutes


def test_neuron_endpoint_returns_a_neurons_day(console, brain_dirs):
    d = brain_dirs["memecoin"][0]
    assert _ok(console.get("/api/brain/neuron/memecoin/0"))["series"] == []                    # no minutes on disk
    for k in range(3):
        _write(d, k, [k, 10 * k, -k, 0, 0, 0], n_cand=k)
    brain.minutes.cache_clear()
    r = _ok(console.get("/api/brain/neuron/memecoin/1"))
    assert r["fly"] == "memecoin" and r["index"] == 1
    assert r["series"] == [{"t": f"2026-10-16T14:0{k}:00+00:00", "v": 10 * k, "candidates": k} for k in range(3)]
    assert console.get("/api/brain/neuron/memecoin/99").status_code == 404                     # beyond the sub-graph: 404
    assert console.get("/api/brain/neuron/memecoin/-1").status_code == 404
    assert console.get("/api/brain/neuron/kalshi/1").status_code == 404                        # retired Kalshi fly: 404
    assert console.get("/api/brain/neuron/dog/1").status_code == 404


def test_brain_memecoin_topic_keeps_the_version_1_contract(console, brain_dirs):
    d = brain_dirs["memecoin"][0]
    with quiet():
        p = _ok(console.topic("brain.memecoin", mode="bootstrap"))
        assert p["message"] == "The fly is not running: this is the resting brain." and p["activity_b64"] is None and p["minutes"] == []
        _write(d, 0, [0] * 6); _write(d, 1, [1, -2, 3, -4, 5, -6])
        brain.minutes.cache_clear()
        with setting("fly_status", {"stage": "trading", "bootstrap": 987654321, "channels": {"ev": [0.0, None], "capitulation": [0.0001, 1.0]},
                                    "drift_by_strategy": {"ev": 0.0, "capitulation": 0.0002}}):
            p = _ok(console.topic("brain.memecoin", mode="24h"))
    assert p["version"] == 1 and p["fly"] == "memecoin" and p["running"] is True and p["message"] is None
    assert p["geometry"] == {"url": "/static/brain/geometry.bin?v=abc", "meta_url": "/static/brain/geometry.json?v=abc", "sha": "abc", "n": 6}
    assert p["minutes"] == ["20261016T1400", "20261016T1401"] and p["stamp"] == "20261016T1401" and p["minute"] == "2026-10-16T14:01:00+00:00"
    assert np.frombuffer(base64.b64decode(p["activity_b64"]), dtype=np.int8).tolist() == [1, -2, 3, -4, 5, -6] and (p["rows"], p["candidates"]) == (40, 7)
    assert p["strategies"] == ["ev", "capitulation"] and p["emphasis"] == ["KC", "MBON_APP", "MBON_AV", "MBON_OTHER"]
    assert p["pathways"]["mode"] == "24h" and p["pathways"]["items"] == [] and p["pathways"]["note"] == "the fly's bootstrap file is missing"
    rest = ("drift ev 0.00%, capitulation 0.02% · no KC→MBON synapse has changed yet · the fly's bootstrap file is missing · "
            "ev: channel does not learn (α = 0), so its pathways never change · 2 neurons without a recorded position sit at their population's centroid")
    assert p["caption_rest"] == rest and p["caption"] == "16 Oct 14:01 UTC: mean activity over 7 candidate rows of 40 eligible · " + rest
    assert p["fly_detail"]["bootstrap"] == 987654321
    assert console.topic("brain.memecoin", mode="bogus").status_code == 400


def test_brain_memecoin_topic_flags_a_foreign_connectome_and_a_missing_geometry(console, brain_dirs, monkeypatch):
    _write(brain_dirs["memecoin"][0], 0, [1] * 6, connectome="other.npz")
    with quiet():
        p = _ok(console.topic("brain.memecoin"))
        assert p["activity_b64"] is None and p["minute"] is None and p["message"] == "this minute's activity was recorded on another connectome"
        assert p["minutes"] == ["20261016T1400"] and p["pathways"]["key"] == "bootstrap:none"

        def gone():
            raise FileNotFoundError("connectome missing")
        monkeypatch.setattr(brain, "geometry", gone)
        assert _ok(console.topic("brain.memecoin")) == {"version": 1, "unavailable": "No brain to draw: connectome missing"}


def test_brain_flies_topic_is_retired(console, brain_dirs):
    r = console.topic("brain.flies", mode="bootstrap")
    assert r.status_code == 400 and "no topic" in r.json()["error"].lower()


def test_full_geometry_maps_each_fly_into_the_whole_brain(tmp_path, monkeypatch):
    """The whole-brain geometry the flies view draws carries a sub→full index map per fly (ported from test_kalshi_ui)."""
    npz, tsv, out = tmp_path / "c.npz", tmp_path / "ann.tsv", tmp_path / "static"
    _npz(npz, "sha-f"); _tsv(tsv)
    monkeypatch.setattr(geometry, "FLY_EXCLUDES", {"memecoin": ("VISUAL",), "kalshi": ("OTHER",)})
    m = geometry.build_full_geometry(out, npz, tsv)
    xyz = np.frombuffer((out / "geometry_full.bin").read_bytes(), dtype=np.float32).reshape(-1, 3)
    assert m["n"] == 8 and xyz.shape == (8, 3) and m["excluded"] == [] and m["pop_ranges"]["VISUAL"] == [4, 6]
    mi = np.frombuffer((out / m["flies"]["memecoin"]["index"]).read_bytes(), dtype=np.int32); ki = np.frombuffer((out / m["flies"]["kalshi"]["index"]).read_bytes(), dtype=np.int32)
    assert mi.tolist() == [0, 1, 2, 3, 6, 7] and m["flies"]["memecoin"]["n"] == 6 and ki.tolist() == [0, 1, 2, 3, 4, 5] and m["flies"]["kalshi"]["n"] == 6
    mt = (out / "geometry_full.bin").stat().st_mtime_ns
    assert geometry.build_full_geometry(out, npz, tsv) == m and (out / "geometry_full.bin").stat().st_mtime_ns == mt
    assert geometry.build_geometry(out, npz, tsv)["n"] == 6 and (out / "geometry.bin").exists()


def test_funded_live_wallet_stays_visible_when_fly_not_trading(console, monkeypatch):
    """A funded live wallet (and its open live positions / Sell Now) stays visible on Overview & Trades even when
    the chain's fly is temporarily 'not trading' (e.g. waiting on a per-chain replay)."""
    from fly_trader.chain import cluster_guard
    from fly_trader.ui import state as ui_state
    monkeypatch.setattr(config, "LIVE_WITHOUT_HANDOVER", True)
    monkeypatch.setattr(cluster_guard, "signing_allowed", lambda: True)
    with quiet():
        console.sup.alive_set.add("runner")
        marks = [(-83001, "live", "2100-01-01 00:00+00", 4.5, 0.2, 1, 0.1)]
        pos = [{"book": "live", "mint": MINT_A, "status": "open", "cost_sol": 0.2}]
        with seeded(marks, pos), setting("fly_status", {"stage": "not trading", "detail": "waiting on replay"}):
            st = ui_state.system_state(markets.SOL)
            assert st["live_money"] is False
            assert st["live_wallet"] is True
            assert st["live_open"] >= 1
            assert st["money_book"] == "live"
            summary = _ok(console.topic("overview.summary", chain="sol"))
            book = _ok(console.topic("overview.book", chain="sol"))
            widgets = {w["key"]: w for w in ui_state.memecoin_widgets()}
            assert summary["live"] is True and summary["book"] == "live" and summary["label"] == "Live wealth"
            assert book["live"] is True and book["book"] == "live" and any(p["mint"] == MINT_A for p in book["positions"])
            assert widgets["money"]["value"] == "Live · exits only"
        with seeded(marks, []), setting("fly_status", {"stage": "not trading", "detail": "waiting on replay"}):
            widgets = {w["key"]: w for w in ui_state.memecoin_widgets()}
            assert widgets["money"]["value"] in ("Live · paused", "Live · exits only")
        with seeded(marks, []), setting("fly_status", {"stage": "not trading", "detail": "waiting on replay"}), \
                setting("selector_status", {"stage": "warming up", "live_trading": True, "snapshot": 1730}):
            st = ui_state.system_state(markets.SOL)
            assert st["selector_warming"] is True and st["trading"] == "starting" and st["money_book"] == "live"
            widgets = {w["key"]: w for w in ui_state.memecoin_widgets()}
            assert widgets["money"]["value"] == "Live · warming up"
        with seeded(marks, []), setting("fly_status", {"stage": "not trading", "detail": "waiting on replay"}), \
                setting("selector_status", {"stage": "trading", "live_trading": True, "snapshot": 1730}):
            st = ui_state.system_state(markets.SOL)
            assert st["live_money"] is True and st["selector_live"] is True and st["money_book"] == "live"
            widgets = {w["key"]: w for w in ui_state.memecoin_widgets()}
            assert widgets["money"]["value"] == "Live"
            assert widgets["seat"]["value"] == "Selector holds it"


def test_fallback_live_fly_shows_live_when_selector_waiting_for_model(console, monkeypatch):
    """When LIVE_WITHOUT_HANDOVER is on and no selector qualified (selector_status* = 'waiting for a model'),
    a trading FlyBook holds live execution as fallback (minute_engine.sync_live_owners), so Money must show
    'Live' with the fly bootstrap rather than falsely showing 'Live · paused'."""
    from fly_trader import evm
    from fly_trader.chain import cluster_guard
    from fly_trader.ui import state as ui_state

    monkeypatch.setattr(config, "LIVE_WITHOUT_HANDOVER", True)
    monkeypatch.setattr(evm.EvmChainSpec, "live_prerequisites_missing", lambda self: [])
    monkeypatch.setattr(cluster_guard, "signing_allowed", lambda: True)
    with quiet():
        console.sup.alive_set.add("runner")
        marks = [(-83010, "live_rh", "2100-01-01 00:00+00", 0.368, 0.0, 0, 0.0)]
        wait_sel = {"chain": "rh", "stage": "waiting for a model", "detail": "no model has qualified to trade yet"}
        live_fly = {"chain": "rh", "stage": "trading", "bootstrap": 2478, "line": 0.126, "live": {"stage": "trading live"}}
        with seeded(marks, []), setting("selector_status_rh", wait_sel), setting("fly_status_rh", live_fly):
            st = ui_state.system_state(markets.RH)
            assert st["live_money"] is True
            assert st["fly_live"] is True
            assert st["selector_live"] is False
            assert st["money_book"] == "live_rh"
            widgets = {w["key"]: w for w in ui_state.rh_widgets()}
            assert widgets["money"]["value"] == "Live"
            assert widgets["money"]["sub"] == "real ETH · fly #2478"
            assert widgets["seat"]["value"] == "Fly holds it"
            assert "fallback" in widgets["seat"]["sub"]
            narr = overview.narrative(st)
            assert "trades the bot wallet live as fallback" in narr
            assert "buys what the selector buys" not in narr

        # Same fallback live-fly path on Solana when selector_status is 'waiting for a model'.
        sol_marks = [(-83011, "live", "2100-01-01 00:00+00", 4.5, 0.0, 0, 0.0)]
        sol_wait_sel = {"chain": "sol", "stage": "waiting for a model", "detail": "no model has qualified to trade yet"}
        sol_live_fly = {"chain": "sol", "stage": "trading", "bootstrap": 2518, "line": 0.147, "live": {"stage": "trading live"}}
        with seeded(sol_marks, []), setting("selector_status", sol_wait_sel), setting("fly_status", sol_live_fly):
            st = ui_state.system_state(markets.SOL)
            assert st["live_money"] is True and st["fly_live"] is True and st["money_book"] == "live"
            widgets = {w["key"]: w for w in ui_state.memecoin_widgets()}
            assert widgets["money"]["value"] == "Live"
            assert widgets["money"]["sub"] == "real SOL · fly #2518"
            assert widgets["seat"]["value"] == "Fly holds it"
            assert "fallback" in widgets["seat"]["sub"]

        # If fly's own live hook reports live gated, do NOT claim live_money=True.
        gated_fly = {**live_fly, "live": {"stage": "live gated: RH_LIVE_ENABLED=0"}}
        with seeded(marks, []), setting("selector_status_rh", wait_sel), setting("fly_status_rh", gated_fly):
            st = ui_state.system_state(markets.RH)
            assert st["live_money"] is False and st["fly_live"] is False
            widgets = {w["key"]: w for w in ui_state.rh_widgets()}
            assert widgets["money"]["value"] == "Live · paused"

        # If a selector newly qualifies and is warming up, stale fly_status_rh must NOT mask 'Live · warming up'.
        warming_sel = {"chain": "rh", "stage": "warming up", "live_trading": True, "snapshot": 9001}
        with seeded(marks, []), setting("selector_status_rh", warming_sel), setting("fly_status_rh", live_fly):
            st = ui_state.system_state(markets.RH)
            assert st["fly_live"] is False and st["selector_warming"] is True and st["live_money"] is False
            widgets = {w["key"]: w for w in ui_state.rh_widgets()}
            assert widgets["money"]["value"] == "Live · warming up"
            assert widgets["seat"]["value"] == "Selector holds it"

        # With LIVE_WITHOUT_HANDOVER=0 and no handover, neither trades live even if fly_status_rh is trading.
        monkeypatch.setattr(config, "LIVE_WITHOUT_HANDOVER", False)
        with seeded(marks, []), setting("selector_status_rh", wait_sel), setting("fly_status_rh", live_fly):
            st = ui_state.system_state(markets.RH)
            assert st["live_money"] is False and st["fly_live"] is False and st["live_wallet"] is False
            widgets = {w["key"]: w for w in ui_state.rh_widgets()}
            assert widgets["money"]["value"] == "Paper"
            assert "seat" not in widgets
