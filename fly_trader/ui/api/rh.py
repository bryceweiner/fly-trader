"""EVM memecoin chain panels (Robinhood Chain ``rh.*`` and Elysium ``ely.*``): the indexer, quote assets' marks,
per-chain verdict & handover seat rules, native wallet marks & base lots, and live intents/transactions/legs.
Rails (circuits 3 & 4) and limits live on the Safety page.

Every topic answers ``{"enabled": False, "message": ...}`` while the chain's ``<CHAIN>_ENABLED`` flag is off."""
from __future__ import annotations

from datetime import datetime, timezone

from ... import config, evm, markets
from ...agent import handover
from ...db.connection import transaction
from ...db.queries import q, q1
from ...logging_setup import scrub
from ...ops.book_stats import latest_mark, open_summary
from ..hub import TopicError, topic
from ..state import labels, setting, system_state

RH = markets.RH
ELY = markets.ELY
OFF = f"{RH.name} is off (RH_ENABLED=0)."
ELY_OFF = f"{ELY.name} is off (ELY_ENABLED=0)."
VIEWS = ("Intents", "Transactions", "Legs")
MARK_STALE_S = 600            # a quote asset's native-unit mark older than this blocks entries quoted in it


def _off(mk: markets.MarketSpec) -> dict | None:
    es = evm.spec_for(mk.chain)
    return None if es.enabled() else {"enabled": False, "message": f"{mk.name} is off ({mk.chain.upper()}_ENABLED=0)."}


def _explorer(mk: markets.MarketSpec, kind: str, value: str = "") -> str:
    from ...ops.wallets import explorer as ex
    return ex(mk.chain, kind, value)


def explorer(kind: str, value: str = "") -> str:
    """The RH block explorer's page of an address or a transaction (ops/wallets.py; testnet or mainnet by RH_TESTNET)."""
    return _explorer(RH, kind, value)


def _race_rules(mk: markets.MarketSpec) -> dict:
    """Canonical handover seat-race thresholds sourced from ``agent/handover.py`` and ``config``."""
    days = int(config.HANDOVER_DAYS)
    min_race_days = max(0.0, float(config.HANDOVER_MIN_RACE_DAYS))
    min_trades = int(config.HANDOVER_MIN_TRADES)
    tie_band = float(handover.SEAT_TIE)
    tie_band_pp = tie_band * 100.0
    beat_selector = bool(config.HANDOVER_BEAT_SELECTOR)
    review_hours = float(config.SEAT_REVIEW_HOURS)
    metric = f"return per {mk.unit} staked"
    window_label = "the whole race" if days <= 0 else f"the last {days} days"
    tag = mk.chain.upper()
    cmp_text = (
        f"beats the {tag} selector by more than {tie_band_pp:.2f} pp"
        if beat_selector
        else f"matches or beats the {tag} selector (tie band ±{tie_band_pp:.2f} pp)"
    )
    wait_text = f" after {min_race_days:g} day{'s' if min_race_days != 1 else ''} of racing" if min_race_days > 0 else ""
    summary = (
        f"The {mk.name} fly takes the seat when its {metric} over {window_label} {cmp_text}, "
        f"with at least {min_trades} closed trades{wait_text} (re-checked every {review_hours:g} h)."
    )
    return {
        "window_days": days,
        "min_race_days": min_race_days,
        "min_trades": min_trades,
        "tie_band": tie_band,
        "tie_band_pp": tie_band_pp,
        "beat_selector": beat_selector,
        "review_hours": review_hours,
        "metric": metric,
        "summary": summary,
    }


def _indexer(mk: markets.MarketSpec, params: dict) -> dict:
    """The indexer's own status row (fast); table counts and hourly activity live in ``<chain>.index_activity``."""
    if off := _off(mk):
        return off
    s, at = setting(mk.stream_status_key)
    if not s:
        return {"enabled": True, "status": None}
    mt = s.get("minutes_through")
    return {
        "enabled": True,
        "updated_at": at,
        "status": {
            "mode": str(s.get("mode") or "—"),
            "behind_blocks": int(s.get("behind_blocks") or 0),
            "head": s.get("head"),
            "index_through": s.get("index_through"),
            "minutes_through": datetime.fromtimestamp(int(mt), timezone.utc).strftime("%b %d %H:%M") if mt else None,
            "error": scrub(str(s["error"]))[:300] if s.get("error") else None,
        },
    }


def _index_activity(mk: markets.MarketSpec, params: dict) -> dict:
    """Launches, graduations, swaps and minutes indexed, and the last 24 hours per hour."""
    if off := _off(mk):
        return off
    es = evm.spec_for(mk.chain)
    t_tok, t_swp, t_min = es.t("tokens"), es.t("swaps"), es.t("minutes")
    counts = {
        r["t"]: int(r["n"])
        for r in q(
            f"SELECT 'launches' AS t, count(*) AS n FROM {t_tok} "
            f"UNION ALL SELECT 'graduated', count(*) FROM {t_tok} WHERE status = 'graduated' "
            f"UNION ALL SELECT 'swaps', count(*) FROM {t_swp} "
            f"UNION ALL SELECT 'minutes', count(*) FROM {t_min}"
        )
    }
    hours = q(
        f"""SELECT h.h AS hour, COALESCE(s.n, 0) AS swaps, COALESCE(m.n, 0) AS minutes, COALESCE(l.n, 0) AS launches
            FROM generate_series(date_trunc('hour', now()) - interval '23 hours', date_trunc('hour', now()), interval '1 hour') AS h(h)
            LEFT JOIN (SELECT date_trunc('hour', ts) AS h, count(*) AS n FROM {t_swp} WHERE ts > date_trunc('hour', now()) - interval '23 hours' GROUP BY 1) s ON s.h = h.h
            LEFT JOIN (SELECT date_trunc('hour', ts) AS h, count(*) AS n FROM {t_min} WHERE ts > date_trunc('hour', now()) - interval '23 hours' GROUP BY 1) m ON m.h = h.h
            LEFT JOIN (SELECT date_trunc('hour', launch_ts) AS h, count(*) AS n FROM {t_tok} WHERE launch_ts > date_trunc('hour', now()) - interval '23 hours' GROUP BY 1) l
              ON l.h = h.h ORDER BY 1"""
    )
    return {"enabled": True, "counts": counts, "hours": hours}


def _assets(mk: markets.MarketSpec, params: dict) -> dict:
    if off := _off(mk):
        return off
    es = evm.spec_for(mk.chain)
    price_col = f"price_{es.u}"
    rows = q(
        f"""SELECT a.symbol, a.class, a.decimals, a.asset, p.ts, p.{price_col} AS price_native, p.stale
            FROM {es.t('assets')} a
            LEFT JOIN LATERAL (
                SELECT ts, {price_col}, stale FROM {es.t('base_prices')} b WHERE b.asset = a.asset ORDER BY ts DESC LIMIT 1
            ) p ON true
            WHERE a.approved ORDER BY a.class, a.symbol"""
    )
    now = datetime.now(timezone.utc)
    native_key = f"{es.u}_per_unit"
    out = []
    for r in rows:
        is_native = r["class"] == es.native_class
        px = 1.0 if is_native else r["price_native"]
        entries = (
            "open"
            if is_native or (r["ts"] and not r["stale"] and (now - r["ts"]).total_seconds() < MARK_STALE_S)
            else "blocked: mark stale"
        )
        out.append({
            "asset": r["symbol"] or r["asset"][:10],
            "address": r["asset"],
            "class": r["class"],
            "native_per_unit": px,
            native_key: px,
            "native": is_native,
            "marked_at": r["ts"],
            "entries": entries,
        })
    return {"enabled": True, "unit": mk.unit, "rows": out}


def _verdict(mk: markets.MarketSpec, params: dict) -> dict:
    """Per-chain fly replay verdict, seat state, and canonical handover race rules."""
    if off := _off(mk):
        return off
    v_chain, v_chain_at = setting(mk.replay_key)
    ho, _ = setting(mk.handover_key)
    s = system_state(mk)
    merged: dict[str, dict] = {}
    replay_at = v_chain_at
    if mk.chain == "rh":
        v_sol, v_sol_at = setting("fly_replay")
        for c, r in ((v_sol or {}).get("chains") or {}).items():
            merged[c] = r
        if v_chain:
            merged["rh"] = (v_chain.get("chains") or {}).get("rh") or v_chain
        elif v_sol and not merged and v_sol.get("chain") == "sol":
            merged["sol"] = v_sol
        replay_at = v_chain_at or v_sol_at
    elif v_chain:
        merged[mk.chain] = (v_chain.get("chains") or {}).get(mk.chain) or v_chain
    chains = []
    for c, r in merged.items():
        ev = r.get("evaluation") or {}
        chains.append({
            "chain": c,
            "name": markets.MARKETS[c].name if c in markets.MARKETS else str(c),
            "passed": bool(r.get("passed")),
            "evaluated": bool(ev),
            "n": int(ev.get("n") or 0),
            "mean": ev.get("mean"),
            "reason": r.get("reason"),
        })
    return {
        "enabled": True,
        "unit": mk.unit,
        "chains": chains,
        "replay_at": replay_at,
        "handover": {"at": ho.get("at")} if ho else None,
        "live_money": bool(s["live_money"]),
        "race_rules": _race_rules(mk),
    }


def _wallet(mk: markets.MarketSpec, params: dict) -> dict:
    if off := _off(mk):
        return off
    es = evm.spec_for(mk.chain)
    wm = q1(f"SELECT ts, native_wei, consistent FROM {es.t('wallet_marks')} ORDER BY ts DESC LIMIT 1") or {}
    with transaction() as conn:
        w = latest_mark(conn, mk.live_book) or {}
        o = open_summary(conn, mk.live_book)
    spark = q(
        "SELECT ts, wealth FROM (SELECT ts, wealth FROM wealth_marks WHERE book = %s ORDER BY ts DESC LIMIT 180) w ORDER BY ts",
        (mk.live_book,),
    )
    basis_col = f"basis_{es.u}"
    raw_lots = q(
        f"""SELECT l.asset, a.symbol, l.qty_raw::text AS qty_raw, l.{basis_col} AS basis_native,
                   l.source, l.position_id, l.opened_at
            FROM {es.t('base_lots')} l
            LEFT JOIN {es.t('assets')} a ON a.asset = l.asset
            WHERE l.status = 'open' ORDER BY l.id"""
    )
    lots = [{**r, basis_col: r["basis_native"]} for r in raw_lots]
    addr = es.bot_address() or None
    native_bal = int(wm["native_wei"]) / 1e18 if wm.get("native_wei") is not None else None
    return {
        "enabled": True,
        "unit": mk.unit,
        "book": mk.live_book,
        "address": addr,
        "address_url": _explorer(mk, "address", addr) if addr else None,
        "reconciled": bool(wm),
        "marked_at": wm.get("ts"),
        "native_balance": native_bal,
        f"native_{es.u}": native_bal,
        "wealth": w.get("wealth"),
        "n_open": o["n"],
        "consistent": bool(wm.get("consistent", True)),
        "lots": lots,
        "spark": [float(r["wealth"]) for r in spark if r["wealth"] is not None],
    }


def _activity(mk: markets.MarketSpec, params: dict) -> dict:
    """The chain's live book's last 100 intents, transactions or legs (``view``)."""
    if off := _off(mk):
        return off
    view = params.get("view") or "Intents"
    if view not in VIEWS:
        raise TopicError(f"view must be one of {', '.join(VIEWS)}")
    es = evm.spec_for(mk.chain)
    if view == "Intents":
        rows = q(f"SELECT id, created_at, kind, token, route, state, attempts, error FROM {es.t('intents')} ORDER BY id DESC LIMIT 100")
        names = labels([r["token"] for r in rows if r["token"]])
        for r in rows:
            r["mint"] = r["token"]
            r["token"] = names.get(r["token"], (r["token"] or "")[:10])
            if r.get("error"):
                r["error"] = scrub(str(r["error"]))[:300]
    elif view == "Transactions":
        fee_key = f"fee_{es.u}"
        rows = q(
            f"SELECT id, created_at, kind, nonce, status, gas_used, fee_wei::float / 1e18 AS fee_native, router, hash "
            f"FROM {es.t('txs')} ORDER BY id DESC LIMIT 100"
        )
        for r in rows:
            r[fee_key] = r["fee_native"]
    else:
        in_col, out_col = f"{es.u}_in", f"{es.u}_out"
        rows = q(
            f"SELECT id, ts, leg_no, asset_in, asset_out, amount_in_raw::text AS amount_in, amount_out_raw::text AS amount_out, "
            f"{in_col} AS native_in, {out_col} AS native_out, verified_by "
            f"FROM {es.t('legs')} ORDER BY id DESC LIMIT 100"
        )
        for r in rows:
            r[in_col] = r["native_in"]
            r[out_col] = r["native_out"]
    return {"enabled": True, "unit": mk.unit, "view": view, "rows": rows, "tx_url": _explorer(mk, "tx")}


def _register_evm_topics(mk: markets.MarketSpec) -> dict[str, object]:
    """Register the 6 standard EVM chain topics for ``mk`` without duplicating handlers."""
    handlers = {}
    for name, fn, every in (
        ("indexer", _indexer, 10),
        ("index_activity", _index_activity, 10),
        ("assets", _assets, 30),
        ("verdict", _verdict, 30),
        ("wallet", _wallet, 15),
        ("activity", _activity, 15),
    ):
        def _make(m=mk, f=fn):
            def _handler(params: dict) -> dict:
                return f(m, params)
            _handler.__name__ = f"{m.chain}_{f.__name__.lstrip('_')}"
            return _handler
        handlers[name] = topic(f"{mk.chain}.{name}", every=every)(_make())
    return handlers


_rh_handlers = _register_evm_topics(RH)
indexer = _rh_handlers["indexer"]
index_activity = _rh_handlers["index_activity"]
assets = _rh_handlers["assets"]
verdict = _rh_handlers["verdict"]
wallet = _rh_handlers["wallet"]
activity = _rh_handlers["activity"]

_ely_handlers = _register_evm_topics(ELY)
ely_indexer = _ely_handlers["indexer"]
ely_index_activity = _ely_handlers["index_activity"]
ely_assets = _ely_handlers["assets"]
ely_verdict = _ely_handlers["verdict"]
ely_wallet = _ely_handlers["wallet"]
ely_activity = _ely_handlers["activity"]
