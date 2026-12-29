"""Shared reads for the operator console: one place that answers what the system is doing — trading or not, training or
not, paper or live money, which model is loaded — so every page says it the same way. Pure functions returning data;
the React pages render it (fly_trader/ui/api/* exposes them as topics)."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from .. import config, markets
from ..db.queries import q, q1
from ..logging_setup import scrub
from ..train.selector import chain_ok, data_version, is_current, is_deployable
from . import runtime
from .cache import ttl_cache

STALE_FEED_S = 180            # agent/minute_engine.py: no entries or exits when the newest complete minute is older

WORKER_INFO = {   # name → (title, icon, what it does, role)
    "runner": ("Trading engine", "candlestick", "Scores every traded token once a minute with the selector and the plastic fly, trades their books and lets the fly learn.", "trade"),
    "pumpstream": ("Market feed", "sensors", "Streams every PumpSwap trade from pumpapi.io into 1-minute candles. The trading engine reads these.", "trade"),
    "train": ("Trainer", "model_training", "On demand: builds decision points from the archive, backtests day by day and saves a new model.", "train"),
    "replay": ("History archive", "history", "Downloads the hourly trade archive and builds the training feature set.", "train"),
    "discover": ("Token stats", "query_stats", "Records Jupiter stats (holders, organic score, top-holder share) every 10 minutes for every token the selector can trade: history for future model inputs.", "optional"),
    "rh_stream": ("Robinhood Chain feed", "sensors", "Indexes Pons launches, graduations and Uniswap v4 swaps from Robinhood Chain into 1-minute rows in ETH (backfill from Pons V2, then live). The engine's Robinhood books read these.", "trade"),
    "ely_stream": ("Elysium feed", "sensors", "Indexes Montra launches, graduations and Uniswap v4 swaps from Elysium L2 into 1-minute rows in HYPE (backfill from Montra launch, then live). The engine's Elysium books read these.", "trade"),
    "hl_engine": ("Hyperliquid v2", "bx-line-chart", "Unified Hyperliquid Perpetuals v2.0 contract engine (WS feed, Parquet recorder, alpha/edge/risk, WAL cloid router, markouts, drift monitor & reconciler).", "trade"),
    "hl_spot_stream": ("Hyperliquid — Spot feed", "sensors", "Streams native Hyperliquid Spot candles, trades, and L2 order books into daily Parquet shards and refreshes spot universe snapshots.", "trade"),
}
WORKER_TYPE = {"runner": "memecoins", "pumpstream": "memecoins", "train": "memecoins", "replay": "memecoins", "discover": "memecoins", "rh_stream": "memecoins", "ely_stream": "memecoins",
               "hl_engine": "perps", "hl_spot_stream": "spot"}
ROLE_LABEL = {"trade": "needed to trade", "train": "needed to train", "optional": "optional"}
KALSHI_WORKERS = ("kalshi_runner", "kalshi_stream", "kalshi_train", "kalshi_history")
SPOT_WORKERS = ("hl_spot_stream",)
KALSHI_BOOKS = {"paper_kalshi_taker": "Taker · paper", "paper_kalshi_maker": "Maker · paper", "live_kalshi_taker": "Taker · live", "live_kalshi_maker": "Maker · live"}


def hl_enabled() -> bool:
    return bool(config.HL_ENABLED)


def hl_has_account() -> bool:
    """Whether a Hyperliquid wallet address is configured."""
    return bool(str(config.HL_WALLET_ADDRESS or "").strip())


def rh_spot_visible() -> bool:
    """True when RH Spot is enabled OR any open live RH Spot position/unsettled tx/intent exists."""
    from ..agent import live_first
    return bool(config.RH_SPOT_ENABLED or live_first.has_open_rh_spot())


def kalshi_enabled() -> bool:
    """Kalshi prediction markets were officially deprecated and retired (2026-12-21)."""
    return False


def worker_order() -> list[str]:
    from ..ops.supervisor import WORKERS
    names = ("runner", "pumpstream", "rh_stream", "ely_stream", "hl_spot_stream", *(["hl_engine"] if hl_enabled() else []), "train", "replay", "discover")
    return [n for n in names if n in WORKERS and (bool(config.HL_SPOT_ENABLED) or n not in SPOT_WORKERS)]


# ---------------------------------------------------------------- formatting (server-side sentences)
def jv(v) -> dict:
    if isinstance(v, dict):
        return v
    try:
        return json.loads(v or "{}")
    except (TypeError, ValueError):
        return {}


def setting(key: str) -> tuple[dict, datetime | None]:
    r = q1("SELECT value, updated_at FROM ui_settings WHERE key = %s", (key,))
    return (jv(r["value"]), r["updated_at"]) if r else ({}, None)


def ago(ts) -> str:
    if ts is None:
        return "—"
    if isinstance(ts, str):
        ts = datetime.fromisoformat(ts)
    s = max(0.0, (datetime.now(timezone.utc) - ts).total_seconds())
    return f"{s:.0f} s ago" if s < 120 else f"{s / 60:.0f} min ago" if s < 7200 else f"{s / 3600:.1f} h ago" if s < 172800 else f"{s / 86400:.0f} d ago"


def until(iso: str | None) -> str:
    if not iso:
        return "—"
    s = (datetime.fromisoformat(iso) - datetime.now(timezone.utc)).total_seconds()
    return "due now" if s <= 0 else f"in {s / 3600:.0f} h" if s < 172800 else f"in {s / 86400:.1f} days"


def amount(x, unit: str = "SOL", nd: int = 4, signed: bool = False) -> str:
    """A book amount in its market's unit (SOL on Solana, ETH on Robinhood Chain)."""
    return "—" if x is None else f"{float(x):{'+' if signed else ''},.{nd}f} {unit}"


def pct(x, nd: int = 2, signed: bool = True) -> str:
    return "—" if x is None else f"{float(x) * 100:{'+' if signed else ''}.{nd}f}%"


def usd(x, nd: int = 2, signed: bool = False) -> str:
    return "—" if x is None else f"{'+' if signed and float(x) >= 0 else ''}{'-' if float(x) < 0 else ''}${abs(float(x)):,.{nd}f}"


def market_param(params: dict) -> markets.MarketSpec:
    """The memecoin chain a topic is asked about (``chain``: sol | rh); Solana by default and when RH is off."""
    chain = params.get("chain") or "sol"
    for m in markets.enabled():
        if m.chain == chain:
            return m
    return markets.SOL


def market_info(m: markets.MarketSpec) -> dict:
    return {"chain": m.chain, "name": m.name, "unit": m.unit, "selector_book": m.selector_book, "fly_book": m.fly_book, "live_book": m.live_book,
            "books": list(m.books), "capital": m.capital()}


# ---------------------------------------------------------------- models
_NOTE_OBJ = re.compile(r'"(walk_forward|random_baseline|fly|gbm|random)": (\{[^{}]*\})')
_NOTE_SCALAR = re.compile(r'"(threshold|trained_through|horizon_min|line|costs|rows|days|fly_beats_gbm)": ("[^"]*"|[-0-9.eE]+|true|false)')


def parse_note(note) -> dict:
    """A snapshot's note (JSON; older notes were cut at 900 characters, so fall back to the fields that survive)."""
    try:
        return json.loads(note or "{}")
    except (TypeError, ValueError):
        out = {k: json.loads(v) for k, v in _NOTE_SCALAR.findall(note or "")}
        for k, v in _NOTE_OBJ.findall(note or ""):
            try:
                out[k] = json.loads(v)
            except ValueError:
                pass
        return out


def _snap(r) -> dict | None:
    return {**r, "meta": parse_note(r["note"])} if r else None


def snapshot(sid: int) -> dict | None:
    return _snap(q1("SELECT id, ts, kind, note FROM brain_snapshots WHERE id = %s", (sid,)))


def latest_snapshot(kind: str = "selector", deployable: bool = False, chain: str | None = None) -> dict | None:
    """The newest snapshot of this kind trained on the current data definitions (older ones are never loaded);
    with ``chain`` restricted to snapshots trained for that chain, and with ``deployable`` only one whose backtest
    qualified it to trade (train/selector.chain_ok: each chain its own selector)."""
    for r in q("SELECT id, ts, kind, note FROM brain_snapshots WHERE kind = %s ORDER BY id DESC LIMIT 50", (kind,)):
        s = _snap(r)
        if (is_deployable if deployable else is_current)(s["meta"], chain=chain) and (not deployable or chain is None or chain_ok(s["meta"], chain)[0]):
            return s
    return None


def loaded_model(market: markets.MarketSpec | None = None) -> dict | None:
    """The selector at work on a market (default Solana), with its backtest and its newest session's settings: the fly's
    gate (fly_status*: ``gate``, the selector every buy of the fly needs), else the selector book's own report. Not the
    newest runs row marked running: a session that died unclosed leaves one, and after a handover the selector book has no
    session, so on 2026-11-12 that row (10-17) named #154 while the fly bought on #791."""
    m = market or markets.SOL
    fly, _ = setting(m.fly_status_key); sel, _ = setting(m.selector_status_key)
    sid = fly.get("gate") or sel.get("snapshot")
    s = snapshot(int(sid)) if sid is not None else None
    if not s:
        return None
    r = q1("""SELECT config, started_at FROM runs WHERE kind = 'selector' AND brain_snapshot_id = %s AND coalesce(config->>'chain', 'sol') = %s
              ORDER BY started_at DESC LIMIT 1""", (int(sid), m.chain))
    return {**s, "run": jv(r["config"]) if r else {}, "since": r["started_at"] if r else None}


def outdated_line(meta: dict, chain: str | None = None) -> str:
    """Which definitions changed since this model was trained (its backtest is not comparable to a current model's)."""
    d = (meta or {}).get("data") or {}
    cur = data_version(chain or (meta or {}).get("chain") or (d.get("chain") if isinstance(d, dict) else None) or "sol")
    diff = [f"{k} {d.get(k)} → {v}" for k, v in cur.items() if d.get(k) != v and (k != "cols" or "cols" in d)]
    return ("Trained on earlier definitions (" + "; ".join(diff) + "), so its backtest is not comparable to a current model's and it is loaded only when pinned."
            if diff else "Trained before the definitions were recorded, so its backtest is not comparable and it is loaded only when pinned.")


def backtest_line(meta: dict, chain: str | None = None) -> str:
    if not is_current(meta, chain=chain):
        return outdated_line(meta, chain=chain)
    wf, rb = meta.get("walk_forward") or {}, meta.get("random_baseline") or {}
    if not wf:
        return "No backtest recorded."
    if wf.get("days"):
        s = (f"Backtest on {wf.get('days')} held-out days: {pct(wf.get('mean'))} average per trade over {wf.get('n')} trades, "
             f"profitable on {wf.get('days_positive')} of those {wf.get('days')} days")
    elif wf.get("weeks"):                  # the strategy-stack selectors judge their evaluation half by week (train/strategies.py)
        s = (f"Backtest on {wf.get('weeks')} held-out weeks: {pct(wf.get('mean'))} average per trade over {wf.get('n')} trades, "
             f"profitable in {wf.get('weeks_pos')} of those {wf.get('weeks')} weeks")
    else:
        s = f"Backtest: {pct(wf.get('mean'))} average per trade over {wf.get('n')} held-out trades"
    s += (f"; random picks made {pct(rb['mean'])} per trade under the same costs." if rb.get("mean") is not None else ".")
    if meta.get("deploy_reason"):
        s += (" Put to work: " if meta.get("deployable") else " Not put to work: ") + meta["deploy_reason"] + "."
    return s


def labels(mints) -> dict[str, str]:
    """Readable token names: symbol from corpus_meta or the watch list, else the short mint."""
    mints = [m for m in set(mints) if m]
    if not mints:
        return {}
    rows = q("""SELECT m.mint, COALESCE(NULLIF(cm.symbol, ''), NULLIF(t.symbol, '')) AS sym FROM unnest(%s::text[]) AS m(mint)
                LEFT JOIN corpus_meta cm ON cm.mint = m.mint LEFT JOIN tokens t ON t.mint = m.mint""", (mints,))
    return {r["mint"]: (f"{r['sym']} · {r['mint'][:4]}…" if r["sym"] else f"{r['mint'][:6]}…") for r in rows}


# ---------------------------------------------------------------- system state
@ttl_cache(5)
def external_workers() -> frozenset[str]:
    """Workers running as CLI processes (`fly-trader kalshi-stream` and friends), read without touching their rows."""
    from ..ops import procs
    return frozenset(
        r["name"]
        for r in q("SELECT name, pid, cmd, create_time FROM processes WHERE stopped_at IS NULL AND cmd[1] <> 'thread'")
        if procs._is_ours(r["pid"], r["name"], expected_cmd=r.get("cmd"), expected_create_time=r.get("create_time"))
    )


ENGINE_LOCKS = {
    "runner": ("agent.runner", "RUNNER_LOCK_KEY"),
    "kalshi_runner": ("kalshi.engine", "KALSHI_LOCK_KEY"),
    "hl_engine": ("hl.engine", "HL_ENGINE_LOCK_KEY"),
}


def sup_alive(sup, name: str) -> bool:
    """Whether ``sup`` reports worker ``name`` alive locally (tolerates minimal test stubs implementing only ``status()``)."""
    if hasattr(sup, "alive"):
        return bool(sup.alive(name))
    return bool((sup.status().get(name) or {}).get("alive", False))


def runs_elsewhere(name: str) -> str | None:
    """Why ``name`` counts as running outside THIS console, read fresh (the guards of resets and withdrawals use it): a CLI
    process of it, another live console's thread, or — for an engine — its one-per-database advisory lock held while this
    console does not run it (a console still winding down, a second `fly-trader ui`)."""
    import importlib
    import os
    from ..ops import procs
    me = os.getpid()
    for r in q("SELECT pid, cmd, create_time FROM processes WHERE name = %s AND stopped_at IS NULL", (name,)):
        pid = int(r["pid"])
        if pid == me:
            continue
        if (r["cmd"] or [None])[0] == "thread":
            if procs.pid_matches(pid, r.get("create_time")):
                return f"another console (pid {pid}) runs it"
        elif procs._is_ours(pid, name, expected_cmd=r.get("cmd"), expected_create_time=r.get("create_time")):
            return f"it runs outside the console (pid {pid})"
    lock = ENGINE_LOCKS.get(name)
    if lock and not sup_alive(runtime.sup(), name):
        key = int(getattr(importlib.import_module(f"fly_trader.{lock[0]}"), lock[1]))
        held = q1("SELECT 1 AS held FROM pg_locks WHERE locktype = 'advisory' AND granted AND objsubid = 1 AND classid = %s::oid AND objid = %s::oid "
                  "AND database = (SELECT oid FROM pg_database WHERE datname = current_database())",     # pg_locks spans every database
                  (key >> 32, key & 0xFFFFFFFF))
        if held:
            return "its database lock is held (another console is still running or winding it down)"
    return None


def running(ws: dict, name: str) -> bool:
    """A worker runs when this console's thread does or a CLI process of it does (a feed is a feed either way)."""
    return bool(ws.get(name, {}).get("alive")) or name in external_workers()


def system_state(market: markets.MarketSpec | None = None) -> dict:
    """What one memecoin market (default Solana) is doing: its books' status keys, its feed, its circuit, its seat."""
    m = market or markets.SOL; rh = m.chain != "sol"
    ws = runtime.sup().status(); now = datetime.now(timezone.utc)
    sel, sel_at = setting(m.selector_status_key); tr, tr_at = setting("training_status"); ps, _ = setting(m.stream_status_key)
    fly, fly_at = setting(m.fly_status_key); ho, _ = setting(m.handover_key); rp, _ = setting(m.replay_key)
    if not rp and m.replay_key != "fly_replay":
        rp, _ = setting("fly_replay")
    circuit = q1("SELECT kill_switch, kill_reason, tripped, fail_count, entries_paused FROM circuit_state WHERE id = %s", (m.circuit_id,)) or {}
    ft = ps.get("flushed_through")
    feed_age = (now - datetime.fromisoformat(ft)).total_seconds() - 60 if ft else None     # since the newest complete minute closed
    feed_worker = f"{m.chain}_stream" if rh else "pumpstream"
    feed_ok = running(ws, feed_worker) and feed_age is not None and feed_age < STALE_FEED_S
    runner = ws["runner"]["alive"]
    stage = str(tr.get("stage") or "")
    training = ws["train"]["alive"] or (tr_at is not None and (now - tr_at).total_seconds() < 180 and not stage.endswith(("saved", "done")))
    if not runner:
        err = (ws["runner"].get("error") or "").splitlines()
        trading, why = "stopped", ("The trading engine is stopped: " + err[0].split(": ", 1)[-1]) if err else "The trading engine is stopped."
    elif str(sel.get("stage", "")).startswith("waiting for a model") and fly.get("stage") != "trading":
        trading, why = "waiting", "No model has qualified to trade yet: a model trades only if its backtest made money after costs and beat random picks. It starts as soon as one does."
    elif circuit.get("kill_switch"):
        trading, why = "blocked", "Kill switch tripped" + (f" ({circuit['kill_reason']})" if circuit.get("kill_reason") else "") + ": no new entries."
    elif circuit.get("entries_paused"):
        trading, why = "paused", "New entries are paused by the operator; open positions still exit on time."
    elif sel.get("stage") == "warming up" and fly.get("stage") != "trading":
        trading, why = "starting", "Warming up on the last 24 hours of market minutes."
    elif str(sel.get("stage", "")).startswith("stream stale") or not feed_ok:
        trading, why = "holding", "The market feed is stale: no entries or exits until it recovers."
    elif not sel and not fly:
        trading, why = "starting", "Warming up on the last 24 hours of market minutes."
    else:
        trading, why = "trading", "Trading every minute."
    if rh:
        from .. import evm
        signing = not evm.spec_for(m.chain).live_prerequisites_missing()
    else:
        from ..chain.cluster_guard import signing_allowed
        signing = signing_allowed()
    seat = bool(ho) or config.LIVE_WITHOUT_HANDOVER           # the fly holds the seat, or live money trades whoever holds it
    selector_live = bool(config.LIVE_WITHOUT_HANDOVER and not ho and sel.get("stage") == "trading" and sel.get("live_trading"))
    selector_warming = bool(config.LIVE_WITHOUT_HANDOVER and not ho and sel.get("stage") == "warming up" and sel.get("live_trading"))
    live_money = bool(seat and runner and signing and (
        (bool(ho) and fly.get("stage") == "trading") or selector_live or (not sel and fly.get("stage") == "trading")
    ))     # actively placing live entries
    # A funded live wallet stays visible on Overview & Trades even while neither book is placing new live entries,
    # signing is temporarily disabled, or the trading engine is stopped/crashed, so real wallet balances and open live
    # positions (and their status / Sell Now state) are never hidden behind a paper book.
    live_open = int((q1("SELECT count(*) AS n FROM positions WHERE book = %s AND status = 'open'", (m.live_book,)) or {}).get("n") or 0)
    live_wallet = bool(live_money or live_open > 0 or (
        seat and q1("SELECT 1 FROM wealth_marks WHERE book = %s LIMIT 1", (m.live_book,))
    ))
    reconcile, _ = setting("sol_reconcile") if m.chain == "sol" else ({}, None)
    # the book whose money the pages show: the wallet's while live money trades or the wallet is funded, else the paper
    # book that holds the seat -- the fly's after its handover (the selector book stops then).
    money_book = m.live_book if live_wallet else (m.fly_book if ho else m.selector_book)
    return {"market": m, "workers": ws, "runner": runner, "trading": trading, "trading_why": why, "live_money": live_money, "selector_live": selector_live,
            "selector_warming": selector_warming, "live_wallet": live_wallet, "live_open": live_open, "money_book": money_book, "signing": signing, "reconcile": reconcile or None,
            "fly": fly, "fly_at": fly_at, "handover": ho or None, "replay": rp or None,
            "model": loaded_model(m) if runner else None, "latest": latest_snapshot("selector", chain=m.chain), "deployable": latest_snapshot("selector", deployable=True, chain=m.chain),
            "training": training, "train_status": tr, "train_at": tr_at,
            "train_external": training and not ws["train"]["alive"], "selector": sel, "selector_at": sel_at, "feed": ps, "feed_ok": feed_ok, "feed_age": feed_age,
            "circuit": circuit}


def kalshi_state() -> dict:
    """What the Kalshi side is doing: feed, engine, the visual fly, training, history, rails (circuit 2) and books."""
    from ..db.queries import read_connection
    from ..kalshi import fly as KF, selector as kselector
    ws = runtime.sup().status(); now = datetime.now(timezone.utc)
    fly, fly_at = setting("kalshi_fly_status"); st_, _ = setting("kalshi_stream_status"); tr, tr_at = setting("kalshi_training_pipeline")
    rp, _ = setting("kalshi_fly_replay"); hs, hs_at = setting("kalshi_history_status"); ts_, _ = setting("training_status")
    circuit = q1("SELECT kill_switch, kill_reason, tripped, fail_count, entries_paused FROM circuit_state WHERE id = 2") or {}
    ft = st_.get("flushed_through")
    feed_age = (now - datetime.fromisoformat(ft)).total_seconds() - 60 if ft else None
    feed_ok = running(ws, "kalshi_stream") and feed_age is not None and feed_age < STALE_FEED_S
    runner = ws["kalshi_runner"]["alive"]
    stage = str(fly.get("stage") or "")
    if not runner:
        err = (ws["kalshi_runner"].get("error") or "").splitlines()
        trading, why = "stopped", ("The Kalshi engine is stopped: " + err[0].split(": ", 1)[-1]) if err else "The Kalshi engine is stopped."
    elif stage in ("", "not trading"):
        trading, why = "waiting", fly.get("detail") or "The visual fly has not qualified yet: it trades once its replay passed and a deployable bootstrap exists."
    elif circuit.get("kill_switch"):
        trading, why = "blocked", "Kalshi kill switch tripped" + (f" ({circuit['kill_reason']})" if circuit.get("kill_reason") else "") + ": no new entries."
    elif circuit.get("entries_paused"):
        trading, why = "paused", "New Kalshi entries are paused by the operator; open positions still run to settlement."
    elif not feed_ok:
        trading, why = "holding", "The Kalshi feed is stale: no entries until it recovers (the fly keeps learning)."
    elif stage.startswith("catching"):
        trading, why = "starting", "Catching up on the minutes the feed wrote while the engine was away."
    else:
        trading, why = "trading", "Trading both arms every minute: IOC entries and resting bids."
    live = bool(config.KALSHI_LIVE_ENABLED) and not config.kalshi_live_prerequisites_missing() and runner and stage == "trading"
    books = {b: q1("SELECT wealth, exposure, n_open, drawdown, ts FROM wealth_marks WHERE book = %s ORDER BY ts DESC LIMIT 1", (b,)) for b in KALSHI_BOOKS}
    with read_connection() as conn:
        sel = kselector.latest_current(conn); boot = KF.latest_current(conn); dep = KF.latest_deployable(conn)
    training = ws["kalshi_train"]["alive"] and str(tr.get("stage") or "").startswith(("training", "bootstrapping"))
    return {"workers": ws, "runner": runner, "trading": trading, "trading_why": why, "live_money": live, "fly": fly, "fly_at": fly_at, "replay": rp or None,
            "feed": st_, "feed_ok": feed_ok, "feed_age": feed_age, "train": tr, "train_at": tr_at, "training": training, "train_progress": ts_ if training else {},
            "history": hs, "history_at": hs_at, "circuit": circuit, "books": books, "selector": sel, "bootstrap": boot, "deployable": dep,
            "prerequisites_missing": config.kalshi_live_prerequisites_missing()}


# ---------------------------------------------------------------- the status widgets (one row of colour widgets per market)
def widget(key: str, label: str, value: str, color: str, icon: str, sub: str | None = None, help: str | None = None) -> dict:
    """One colour static widget: what (label), its state (value), a detail line (sub); colour green/orange/red/blue/violet/gray."""
    return {"key": key, "label": label, "value": value, "sub": sub, "color": color, "icon": icon, "help": help}


TRADING_STATE = {"trading": ("Trading", "green"), "holding": ("Holding", "orange"), "paused": ("Entries paused", "orange"),
                 "blocked": ("Kill switch", "red"), "starting": ("Starting", "blue"), "stopped": ("Not trading", "gray"),
                 "waiting": ("Waiting", "gray")}
TRADING_SUB = {"holding": "the market feed is stale", "waiting": "for a qualified model", "blocked": "no new entries", "paused": "exits still run"}


def _feed_help(age) -> str:
    return f"newest complete minute closed {age:.0f} s ago" if age is not None else "no minute written yet"


def _feed_sub(age) -> str:
    return f"newest minute {age:.0f} s ago" if age is not None else "no minute yet"


def memecoin_widgets() -> list[dict]:
    s = system_state(); out = []
    if s["live_money"]:
        via = (f"real SOL · fly #{s['fly']['bootstrap']}" if s["handover"] and s["fly"].get("bootstrap")
               else f"real SOL · selector #{s['model']['id']}" if s.get("selector_live") and s.get("model")
               else "real SOL from the bot wallet")
        out.append(widget("money", "Money", "Live", "red", "payments", via, "Trades spend real SOL from the bot wallet."))
    elif s.get("live_wallet"):
        n_open = int(s.get("live_open") or 0)
        if not s["runner"]:
            sub = f"{n_open} open · start Trading engine" if n_open > 0 else "wallet funded · engine stopped"
            out.append(widget("money", "Money", "Live · engine down", "red", "payments", sub,
                              "The trading engine is stopped: open live positions are NOT monitored or exited automatically until it is started again."))
        elif not s.get("signing", True):
            miss = config.live_prerequisites_missing()
            sub = f"{n_open} open · signing disabled" if n_open > 0 else "wallet funded · signing disabled"
            out.append(widget("money", "Money", "Live · read-only", "orange", "payments", sub,
                              f"Live signing is disabled ({', '.join(miss) if miss else 'LIVE_ENABLED=0'}); the funded wallet and any open live positions remain visible here."))
        elif s.get("selector_warming"):
            out.append(widget("money", "Money", "Live · warming up", "orange", "payments",
                              f"selector #{s['model']['id']} warming up" if s.get("model") else "warming up on 24h history",
                              "The selector is loading the last 24 hours of market minutes; live exits already run on time and live entries begin once warm-up finishes."))
        elif n_open > 0:
            out.append(widget("money", "Money", "Live · exits only", "orange", "payments", f"{n_open} open · no new live entries",
                              "Open live positions are actively monitored and exit on time, but no new live entries are being placed right now."))
        else:
            out.append(widget("money", "Money", "Live · paused", "orange", "payments", "wallet funded · no new live entries",
                              "The bot wallet is funded, but no new live entries are being placed right now."))
    else:
        out.append(widget("money", "Money", "Paper", "blue", "receipt", "no real SOL", "Trades are simulated at market prices with real fees; no wallet funds are used."))
    text, color = TRADING_STATE[s["trading"]]
    out.append(widget("engine", "Trading engine", text, color, "candlestick", TRADING_SUB.get(s["trading"], "every minute" if s["trading"] == "trading" else None), s["trading_why"]))
    m, latest, dep = s["model"], s["latest"], s["deployable"]
    from ..agent.selector_session import pinned_snapshot
    sub = None; color = "violet" if m else "gray"
    if m and dep and dep["id"] > m["id"] and pinned_snapshot(s["market"].chain) is None:          # a pinned model stays at work
        sub = f"switching to #{dep['id']}"
    elif latest and not is_deployable(latest["meta"]) and (not m or latest["id"] > m["id"]):
        sub = f"#{latest['id']} not put to work"; color = "orange" if not m else color
    elif m:
        sub = "at work"
    out.append(widget("selector", "Selector", f"#{m['id']}" if m else "None at work", color, "psychology", sub,
                      backtest_line(m["meta"]) if m else ("No model has been trained on the current data yet." if not latest
                                                          else "No model has earned a place yet: " + (latest["meta"].get("deploy_reason") or "none qualified") if not dep
                                                          else "The trading engine is stopped, so no model is in use.")))
    fly = s["fly"]
    if fly.get("stage") and fly.get("stage") != "not trading":
        frozen = bool(fly.get("learning_frozen"))
        out.append(widget("fly", "Plastic fly", f"#{fly['bootstrap']}" if fly.get("bootstrap") else "Running", "orange" if frozen else "violet", "neurology",
                          "learning frozen" if frozen else f"learning · drift {float(fly.get('drift') or 0):.1%}",
                          f"Plastic fly on {fly.get('device') or '?'}: buy line {pct(fly.get('line'))}, {fly.get('pending', 0)} labels pending."
                          + (" Taught once by the selector, then learning on its own." if fly.get("bootstrap") else "")))
    else:
        out.append(widget("fly", "Plastic fly", "Not trading", "gray", "neurology", f"bootstrap #{fly['bootstrap']}" if fly.get("bootstrap") else None,
                          fly.get("detail") or "The trading engine is stopped."))
    if s["handover"]:
        out.append(widget("seat", "Seat", "Fly holds it", "green", "swap", f"re-checked every {config.SEAT_REVIEW_HOURS:g} h",
                          "The fly made more than the selector over the race window. The selector keeps racing on paper and takes the seat back if it makes more."))
    elif s.get("selector_live") or s.get("selector_warming"):
        out.append(widget("seat", "Seat", "Selector holds it", "violet", "swap", "default · fly must earn it",
                          f"The selector trades the live seat by default. A passing fly races on paper for {config.HANDOVER_MIN_RACE_DAYS:g} day{'s' if config.HANDOVER_MIN_RACE_DAYS != 1 else ''} and takes the seat when it outperforms the selector over the last {config.HANDOVER_DAYS} days."))
    tr = s["train_status"]
    out.append(widget("training", "Training", "Running" if s["training"] else "Idle", "blue" if s["training"] else "gray", "model_training",
                      str(tr.get("stage") or "") if s["training"] else "not training", None))
    out.append(widget("feed", "Market feed", "Live" if s["feed_ok"] else "Stale", "green" if s["feed_ok"] else "red", "sensors", _feed_sub(s["feed_age"]), _feed_help(s["feed_age"])))
    rec = s.get("reconcile")
    if isinstance(rec, dict) and rec.get("ok") is False:
        parts = []
        sol_gap = float(rec.get("sol_gap") or 0.0)
        if abs(sol_gap) > 0.001:
            parts.append(f"SOL {sol_gap:+.4f}")
        if rec.get("missing_mints"):
            parts.append(f"{len(rec['missing_mints'])} missing")
        if rec.get("dead_bag_held"):
            parts.append(f"{len(rec['dead_bag_held'])} dead-bag")
        if rec.get("stray_mints"):
            parts.append(f"{len(rec['stray_mints'])} stray")
        if parts:
            out.append(widget("reconcile", "Wallet check", "Drift detected", "red", "warning",
                              " · ".join(parts),
                              "On-chain wallet balances disagree with the live database ledger; inspect events and sol_reconcile."))
    return out


def _evm_widgets(market: markets.MarketSpec) -> list[dict]:
    """One EVM chain row (Robinhood Chain or Elysium): money, trading, fly, seat and indexer."""
    from .. import evm
    es = evm.spec_for(market.chain)
    tag = market.chain.upper()
    s = system_state(market); fly = s["fly"]; ix = s["feed"]; out = []
    if s["live_money"]:
        via = (f"real {market.unit} · fly #{fly['bootstrap']}" if s["handover"] and fly.get("bootstrap")
               else f"real {market.unit} · selector #{s['model']['id']}" if s.get("selector_live") and s.get("model")
               else f"real {market.unit} from the {tag} bot wallet")
        out.append(widget("money", "Money", "Live", "red", "payments", via,
                          f"Trades spend real {market.unit} from the {market.name} bot wallet."))
    elif s.get("live_wallet"):
        n_open = int(s.get("live_open") or 0)
        if not s["runner"]:
            sub = f"{n_open} open · start Trading engine" if n_open > 0 else "wallet funded · engine stopped"
            out.append(widget("money", "Money", "Live · engine down", "red", "payments", sub,
                              f"The trading engine is stopped: open {market.name} live positions are NOT monitored or exited automatically until it is started again."))
        elif not s.get("signing", True):
            miss = es.live_prerequisites_missing()
            sub = f"{n_open} open · signing disabled" if n_open > 0 else "wallet funded · signing disabled"
            out.append(widget("money", "Money", "Live · read-only", "orange", "payments", sub,
                              f"Live signing is disabled ({', '.join(miss) if miss else f'{tag}_LIVE_ENABLED=0'}); the funded wallet and any open live positions remain visible here."))
        elif s.get("selector_warming"):
            out.append(widget("money", "Money", "Live · warming up", "orange", "payments",
                              f"selector #{s['model']['id']} warming up" if s.get("model") else "warming up on 24h history",
                              f"The {market.name} selector is loading the last 24 hours of market minutes; live exits already run on time and live entries begin once warm-up finishes."))
        elif n_open > 0:
            out.append(widget("money", "Money", "Live · exits only", "orange", "payments", f"{n_open} open · no new live {market.unit} entries",
                              f"Open {market.name} live positions are actively monitored and exit on time, but no new live entries are being placed right now."))
        else:
            out.append(widget("money", "Money", "Live · paused", "orange", "payments", f"wallet funded · no new live {market.unit} entries",
                              f"The {market.name} bot wallet is funded, but no new live entries are being placed right now."))
    else:
        miss = es.live_prerequisites_missing()
        out.append(widget("money", "Money", "Paper", "blue", "receipt", f"no real {market.unit}",
                          f"{market.program_label} trades are simulated at market prices with the hook fee and impact"
                          + (f"; live gated: {', '.join(miss)}." if miss else ".")))
    text, color = TRADING_STATE[s["trading"]]
    out.append(widget("engine", "Trading engine", text, color, "candlestick", TRADING_SUB.get(s["trading"], "every minute" if s["trading"] == "trading" else None), s["trading_why"]))
    if fly.get("stage") and fly.get("stage") != "not trading":
        out.append(widget("fly", f"{tag} fly", f"#{fly['bootstrap']}" if fly.get("bootstrap") else "Trading", "violet", "neurology",
                          f"independent {market.name} fly", f"Independent FlyNet trained on {market.name} rows."))
    else:
        out.append(widget("fly", f"{tag} fly", "Not trading", "gray", "neurology", None, fly.get("detail") or s["trading_why"]))
    if s["handover"]:
        out.append(widget("seat", "Seat", "Fly holds it", "green", "swap", f"re-checked every {config.SEAT_REVIEW_HOURS:g} h"))
    elif s.get("selector_live") or s.get("selector_warming"):
        out.append(widget("seat", "Seat", "Selector holds it", "violet", "swap", "default · fly must earn it"))
    if ix.get("mode") == "backfill":
        out.append(widget("feed", f"{tag} indexer", "Backfilling", "blue", "history", f"{int(ix.get('behind_blocks') or 0):,} blocks behind"))
    else:
        out.append(widget("feed", f"{tag} feed", "Live" if s["feed_ok"] else "Stale", "green" if s["feed_ok"] else "red", "sensors", _feed_sub(s["feed_age"]), _feed_help(s["feed_age"])))
    return out


def rh_widgets() -> list[dict]:
    """The Robinhood Chain row: money, trading, the RH fly, its seat and the indexer."""
    return _evm_widgets(markets.RH)


def ely_widgets() -> list[dict]:
    """The Elysium row: money, trading, the Elysium fly, its seat and the indexer."""
    return _evm_widgets(markets.ELY)


def kalshi_widgets() -> list[dict]:
    k = kalshi_state(); fly = k["fly"]; out = []
    if k["live_money"]:
        out.append(widget("money", "Money", "Live", "red", "payments", f"subaccount {config.KALSHI_SUBACCOUNT}",
                          f"Both arms mirror onto Kalshi subaccount {config.KALSHI_SUBACCOUNT} (cap ${config.KALSHI_CAPITAL_USD:g})."))
    else:
        out.append(widget("money", "Money", "Paper", "blue", "receipt", "simulated at the quoted book", "Prediction-market trades are simulated at the quoted book with real fees; "
                          + ("live mirroring is off (KALSHI_LIVE_ENABLED=0)." if not config.KALSHI_LIVE_ENABLED else "live gated: " + ", ".join(k["prerequisites_missing"]))))
    text, color = TRADING_STATE[k["trading"]]
    sub = {"waiting": "for the visual fly", "holding": "the Kalshi feed is stale", "starting": "catching up"}.get(k["trading"], TRADING_SUB.get(k["trading"]))
    out.append(widget("engine", "Kalshi engine", text, color, "candlestick", sub or ("both arms, every minute" if k["trading"] == "trading" else None), k["trading_why"]))
    if fly.get("stage") and fly.get("stage") != "not trading":
        frozen = bool(fly.get("learning_frozen"))
        out.append(widget("fly", "Visual fly", f"#{fly['bootstrap']}" if fly.get("bootstrap") else "Running", "orange" if frozen else "violet", "visibility",
                          "learning frozen" if frozen else f"learning · drift {float(fly.get('drift') or 0):.1%}",
                          f"The Kalshi fly on {fly.get('device') or '?'}: {fly.get('pending', 0)} settlements pending; edge lines "
                          + ", ".join(f"{a} {float(v):.3f}" for a, v in (fly.get("lines") or {}).items())))
    else:
        out.append(widget("fly", "Visual fly", "Not trading", "gray", "visibility", None, fly.get("detail") or k["trading_why"]))
    tr = k["train"]
    out.append(widget("training", "Kalshi training", "Running" if k["training"] else "Idle", "blue" if k["training"] else "gray", "model_training",
                      str(tr.get("stage") or "") if k["training"] else "not training"))
    hs = k["history"]
    if running(k["workers"], "kalshi_history"):
        out.append(widget("history", "Kalshi history", str(hs.get("stage") or "running").capitalize(), "blue", "history",
                          f"{hs.get('done', '?')} of {hs.get('total', '?')} markets filled"))
    out.append(widget("feed", "Kalshi feed", "Live" if k["feed_ok"] else "Stale", "green" if k["feed_ok"] else "red", "sensors", _feed_sub(k["feed_age"]), _feed_help(k["feed_age"])))
    return out


def rh_spot_widgets() -> list[dict]:
    """Robinhood Chain Spot (1h mean reversion) status strip row."""
    from ..rh import mr_1h
    from ..db.connection import transaction
    with transaction() as conn:
        enabled, _src = mr_1h.enabled_state(conn)
        dep = mr_1h.latest_current(conn, require_deployable=True)
        latest = dep or mr_1h.latest_current(conn, require_deployable=False)
        paper_open = int((conn.execute("SELECT count(*) AS n FROM positions WHERE book = 'paper_rh_mr' AND status = 'open'").fetchone() or {}).get("n") or 0)
        live_open = int((conn.execute("SELECT count(*) AS n FROM positions WHERE book = 'live_rh_spot' AND status = 'open'").fetchone() or {}).get("n") or 0)
    circuit = q1("SELECT kill_switch, entries_paused FROM circuit_state WHERE id = 6") or {}
    out = []
    miss = config.rh_spot_live_prerequisites_missing()
    if config.RH_SPOT_ENABLED and dep is not None and enabled and not miss:
        out.append(widget("mode", "Mode", "Live", "red", "payments", f"live_rh_spot · {live_open} open",
                          "Dedicated RH Spot ETH wallet trades live 1h mean reversion."))
    elif live_open > 0:
        why_exits = (
            "RH_SPOT_ENABLED=0" if not config.RH_SPOT_ENABLED
            else "no deployable rh_mr_1h model" if dep is None
            else ", ".join(miss) if miss
            else "RH 1h MR toggle is off on Safety (Circuit 6)"
        )
        out.append(widget("mode", "Mode", "Live · exits only", "orange", "payments", f"live_rh_spot · {live_open} open",
                          f"Open live RH Spot positions remain visible and exit on schedule; new live entries paused ({why_exits})."))
    elif dep is None:
        out.append(widget("mode", "Mode", "Training wheels", "orange", "shield", "paper only",
                          "No deployable rh_mr_1h model yet; RH 1h MR runs paper-only until validation passes."))
    else:
        out.append(widget("mode", "Mode", "Paper", "blue", "receipt", f"paper_rh_mr · {paper_open} open",
                          "Live gated: " + (", ".join(miss) if miss else "RH 1h MR toggle is off on Safety (Circuit 6).")))
    if circuit.get("kill_switch"):
        out.append(widget("state", "Rails", "Kill switch", "red", "block", "Circuit 6", "RH Spot kill switch is active."))
    elif circuit.get("entries_paused"):
        out.append(widget("state", "Rails", "Paused", "orange", "pause", "Circuit 6", "RH Spot new entries paused."))
    else:
        out.append(widget("state", "Rails", "Ready" if dep else "Paper trial", "green" if dep else "blue", "check", "Circuit 6"))
    note = (latest or {}).get("note") or {}
    out.append(widget("model", "Model", f"#{latest['id']}" if latest else "None", "violet" if dep else "gray", "model_training",
                      str(note.get("strategy") or ("awaiting train" if not latest else "non-deployable"))))
    return out


def hl_spot_widgets() -> list[dict]:
    """Hyperliquid Spot status strip row (paper forward tracking / training wheels / collecting + stale-aware WS)."""
    from ..db.connection import transaction
    from ..hl_spot import mr_1h
    st, upd = setting("hl_spot_stream_status")
    now = datetime.now(timezone.utc)
    upd_iso = st.get("updated_at")
    age: float | None = None
    if upd_iso:
        try:
            dt_upd = datetime.fromisoformat(str(upd_iso))
            if dt_upd.tzinfo is None:
                dt_upd = dt_upd.replace(tzinfo=timezone.utc)
            age = max(0.0, (now - dt_upd).total_seconds())
        except ValueError:
            age = None
    elif upd is not None:
        dt_upd = upd if upd.tzinfo is not None else upd.replace(tzinfo=timezone.utc)
        age = max(0.0, (now - dt_upd).total_seconds())
    connected = bool(st.get("connected"))
    ws = runtime.sup().status()
    alive = running(ws, "hl_spot_stream")
    is_up = bool(alive and connected and age is not None and age < 120.0)
    with transaction() as conn:
        hl_dep = mr_1h.latest_current(conn, require_deployable=True)
        hl_latest = hl_dep or mr_1h.latest_current(conn, require_deployable=False)
        has_pos = conn.execute("SELECT to_regclass('hl_spot_positions') AS t").fetchone()
        if has_pos and has_pos.get("t"):
            paper_open = int((conn.execute(
                "SELECT count(*) AS n FROM hl_spot_positions WHERE book = 'paper_hl_spot' AND status = 'open'"
            ).fetchone() or {}).get("n") or 0)
        else:
            paper_open = 0
    if hl_latest is not None and hl_dep is None:
        mode_w = widget("mode", "Mode", "Training wheels", "orange", "shield", f"paper_hl_spot · {paper_open} open",
                        "No deployable HL Spot model yet; runs paper-only forward tracking (live executor not yet wired).")
    elif hl_latest is not None and hl_dep is not None:
        mode_w = widget("mode", "Mode", "Paper", "violet", "receipt", f"paper_hl_spot · {paper_open} open",
                        "Deployable HL Spot model running on paper_hl_spot (live executor not yet wired).")
    else:
        mode_w = widget("mode", "Mode", "Collecting", "blue", "database", "awaiting first model",
                        "HL Spot streams native candles, trades, and L2 books; model training & paper forward tracking follow.")
    out = [
        mode_w,
        widget("feed", "HL Spot WS", "Live" if is_up else ("Stopped" if not alive else "Stale"),
               "green" if is_up else ("gray" if not alive else "red"),
               "sensors", _feed_sub(age), _feed_help(age)),
    ]
    if hl_latest is not None:
        note = hl_latest.get("note") or {}
        strat = str(note.get("strategy") or "—")
        tf = note.get("timeframe")
        sub = f"{tf} · {strat}" if tf else strat
        out.append(widget("model", "Model", f"#{hl_latest['id']}", "violet" if hl_dep else "gray", "model_training", sub))
    u_n = st.get("n_pairs")
    if u_n is not None:
        out.append(widget("universe", "Pairs", str(u_n), "violet", "layers", "USDC spot pairs"))
    return out


def status_rows() -> list[dict]:
    """Every market's widgets; a market whose state cannot be read says why instead of taking the others down."""
    rows = []
    for key, label, fn, on in (("sol", "Solana", memecoin_widgets, True), ("rh", "Robinhood Chain", rh_widgets, config.RH_ENABLED),
                               ("ely", "Elysium", ely_widgets, config.ELY_ENABLED),
                               ("spot_rh", "RH Spot", rh_spot_widgets, rh_spot_visible()),
                               ("spot_hl", "HL Spot", hl_spot_widgets, bool(config.HL_SPOT_ENABLED))):
        if not on:
            continue
        try:
            rows.append({"key": key, "label": label, "widgets": fn(), "error": None})
        except Exception as e:
            rows.append({"key": key, "label": label, "widgets": [], "error": scrub(f"{label} status unavailable: {type(e).__name__}: {e}")[:300]})
    return rows
