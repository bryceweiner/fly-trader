"""Launch, creator, and pre-graduation curve metadata builder for any EVM chain spec (``<prefix>meta``)."""
from __future__ import annotations

import logging
from datetime import timedelta

from ..db.connection import transaction
from ..train.corpus_meta import curve_facts
from . import prices
from .spec import EvmChainSpec

log = logging.getLogger(__name__)
TOKEN = 1e18
COLS = ("mint", "graduated_at", "create_ts", "creator", "quote_asset", "quote_class", "supply", "ttg_min", "dev_sol", "dev_tokens", "dev_share", "mayhem", "rq0",
        "pool_id", "prior_launches", "prior_grads", "prior_known", "prior_rug_share", "prior_moon_share", "bundle_share", "dev_hold_share", "dev_sold_frac",
        "grad_hhi", "curve_known")
V4_COLS = COLS + ("source",)


def _qty(raw, dec: int) -> float:
    return float(raw or 0) / 10 ** dec


def _history(conn, spec: EvmChainSpec, creator: str | None, since, g, mint: str) -> dict:
    if not creator:
        return {"prior_launches": None, "prior_grads": None, "prior_known": None, "prior_rug_share": None, "prior_moon_share": None}
    t_tbl, v4_tbl, m_tbl = spec.t("tokens"), spec.t("v4_tokens"), spec.t("meta")
    n = conn.execute(f"SELECT (SELECT count(*) FROM {t_tbl} WHERE creator = %(c)s AND launch_ts < %(t)s) + "
                     f"(SELECT count(*) FROM {v4_tbl} WHERE creator = %(c)s AND first_ts < %(t)s) AS n", {"c": creator, "t": since}).fetchone()["n"]
    r = conn.execute(f"""SELECT count(*) AS grads,
                                count(*) FILTER (WHERE own_dd60 IS NOT NULL AND graduated_at + interval '60 minutes' <= %(g)s) AS known,
                                avg(CASE WHEN own_dd60 <= -0.9 THEN 1.0 ELSE 0.0 END) FILTER (WHERE own_dd60 IS NOT NULL AND graduated_at + interval '60 minutes' <= %(g)s) AS rug,
                                avg(CASE WHEN own_max60 >= 1.0 THEN 1.0 ELSE 0.0 END) FILTER (WHERE own_dd60 IS NOT NULL AND graduated_at + interval '60 minutes' <= %(g)s) AS moon
                         FROM {m_tbl} WHERE creator = %(c)s AND graduated_at < %(g)s AND mint <> %(m)s""", {"c": creator, "g": g, "m": mint}).fetchone()
    return {"prior_launches": int(n), "prior_grads": int(r["grads"]), "prior_known": int(r["known"]),
            "prior_rug_share": float(r["rug"]) if r["rug"] is not None else None, "prior_moon_share": float(r["moon"]) if r["moon"] is not None else None}


def build(conn, spec: EvmChainSpec, token: str) -> dict | None:
    t_tbl, a_tbl, s_tbl, i_tbl = spec.t("tokens"), spec.t("assets"), spec.t("swaps"), spec.t("insiders")
    is_rh = (spec.chain == "rh")
    t = conn.execute(f"SELECT t.*, a.decimals AS qdec FROM {t_tbl} t JOIN {a_tbl} a ON a.asset = t.quote_asset WHERE t.token = %s AND t.status = 'graduated'",
                     (token,)).fetchone()
    if not t or t["graduated_at"] is None:
        return None
    qdec = int(t["qdec"])
    supply = 1e9 if is_rh else (_qty(t["supply_raw"], 18) or 1e9)
    b_launch, _ = prices.base_native(conn, spec, t["quote_asset"], t["launch_ts"]) if t["launch_ts"] else (None, True)
    b_grad, _ = prices.base_native(conn, spec, t["quote_asset"], t["graduated_at"])
    dev_tokens = _qty(t["dev_tokens_raw"], 18)
    rq0_q = _qty(t["grad_quote_raw"], qdec) if t["grad_quote_raw"] is not None else None
    if rq0_q is None and not is_rh and t["grad_block"] is not None:
        r_sw = conn.execute(f"SELECT resq_q FROM {s_tbl} WHERE token = %s AND block <= %s AND resq_q IS NOT NULL ORDER BY block DESC, log_index DESC LIMIT 1",
                            (token, t["grad_block"])).fetchone()
        rq0_q = float(r_sw["resq_q"]) if r_sw else None
    out = {"mint": token, "graduated_at": t["graduated_at"], "create_ts": t["launch_ts"], "creator": t["creator"], "quote_asset": t["quote_asset"],
           "quote_class": t["quote_class"], "supply": supply, "pool_id": t["pool_id"], "mayhem": False,
           "ttg_min": (t["graduated_at"] - t["launch_ts"]).total_seconds() / 60.0 if t["launch_ts"] else None,
           "dev_sol": _qty(t["dev_quote_in_raw"], qdec) * b_launch if b_launch is not None and t["dev_quote_in_raw"] is not None else None,
           "dev_tokens": dev_tokens, "dev_share": dev_tokens / supply,
           "rq0": rq0_q * b_grad if b_grad is not None and rq0_q is not None else None}
    c, g = t["creator"], t["graduated_at"]
    out.update(_history(conn, spec, c, t["launch_ts"] or g, g, token))
    if is_rh and not t["launch_ts"]:
        out["prior_launches"] = None
    wallets: dict[str, list] = {}
    if is_rh:
        curve_rows = conn.execute("SELECT block, trader, side, tokens_raw AS tok_raw FROM rh_curve_trades WHERE token = %s AND ts <= %s ORDER BY block, log_index",
                                  (token, g)).fetchall()
    else:
        curve_rows = conn.execute(f"SELECT block, trader, side, token_raw AS tok_raw FROM {s_tbl} WHERE token = %s AND ts <= %s AND trader IS NOT NULL ORDER BY block, log_index",
                                  (token, g)).fetchall()
    for x in curve_rows:
        w = wallets.setdefault(x["trader"], [None, 0.0, 0.0]); q = float(x["tok_raw"] or 0) / TOKEN
        if x["side"] > 0:
            w[0] = x["block"] if w[0] is None else w[0]; w[1] += q
        else:
            w[2] += q
    if t["curve_indexed"] or (not is_rh and wallets):
        facts, insiders = curve_facts(t["launch_block"], c, supply, 0.0, wallets)
        out.update(facts); out["curve_known"] = 1.0
        for w, kind in insiders:
            conn.execute(f"INSERT INTO {i_tbl} (mint, wallet, kind) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING", (token, w, kind))
    else:
        out.update(bundle_share=None, dev_hold_share=None, dev_sold_frac=None, grad_hhi=None, curve_known=0.0)
    return out


def outcomes(conn, spec: EvmChainSpec, token: str, graduated_at) -> tuple[float, float] | None:
    rows = conn.execute(f"SELECT close FROM {spec.t('minutes')} WHERE mint = %s AND ts >= %s AND ts < %s ORDER BY ts",
                        (token, graduated_at, graduated_at + timedelta(minutes=60))).fetchall()
    cl = [float(r["close"]) for r in rows if r["close"]]
    if not cl or cl[0] <= 0:
        return None
    return min(cl) / cl[0] - 1.0, max(cl) / cl[0] - 1.0


def build_v4(conn, spec: EvmChainSpec, token: str) -> dict | None:
    v4_tbl, a_tbl = spec.t("v4_tokens"), spec.t("assets")
    t = conn.execute(f"SELECT v.*, a.class AS qclass FROM {v4_tbl} v LEFT JOIN {a_tbl} a ON a.asset = v.quote_asset WHERE v.token = %s AND v.status = 'ok'",
                     (token,)).fetchone()
    if not t or t["first_ts"] is None:
        return None
    g = t["first_ts"]
    return {"mint": token, "graduated_at": g, "create_ts": g, "creator": t["creator"], "quote_asset": t["quote_asset"],
            "quote_class": t["qclass"] or spec.native_class,
            "supply": float(t["supply_raw"]) / TOKEN if t["supply_raw"] is not None else None, "ttg_min": None, "dev_sol": None, "dev_tokens": None,
            "dev_share": None, "mayhem": False, "rq0": None, "pool_id": t["first_pool"], **_history(conn, spec, t["creator"], g, g, token),
            "bundle_share": None, "dev_hold_share": None, "dev_sold_frac": None, "grad_hhi": None, "curve_known": 0.0, "source": "v4"}


def write_v4(conn, spec: EvmChainSpec, token: str) -> bool:
    row = build_v4(conn, spec, token)
    if row is None:
        return False
    conn.execute(f"INSERT INTO {spec.t('meta')} ({', '.join(V4_COLS)}) VALUES ({', '.join(['%s'] * len(V4_COLS))}) ON CONFLICT (mint) DO NOTHING",
                 [row.get(k) for k in V4_COLS])
    return True


def run_once(spec: EvmChainSpec, limit: int = 500, *, build_fn=None) -> dict:
    n_new = n_out = 0
    t_tbl, m_tbl, mn_tbl, p_tbl = spec.t("tokens"), spec.t("meta"), spec.t("minutes"), spec.t("pools")
    is_rh = (spec.chain == "rh")
    curve_guard = " AND (t.curve_indexed OR t.curve IS NULL OR t.launch_block IS NULL OR COALESCE(t.curve_until, t.grad_block) IS NULL)" if is_rh else ""
    with transaction() as conn:
        todo = conn.execute(f"SELECT t.token FROM {t_tbl} t LEFT JOIN {m_tbl} m ON m.mint = t.token "
                            f"WHERE t.status = 'graduated' AND t.graduated_at IS NOT NULL AND m.mint IS NULL{curve_guard} "
                            f"ORDER BY t.graduated_at LIMIT %s", (limit,)).fetchall()
        for r in todo:
            row = build_fn(conn, r["token"]) if build_fn is not None else build(conn, spec, r["token"])
            if row is None:
                continue
            conn.execute(f"INSERT INTO {m_tbl} ({', '.join(COLS)}) VALUES ({', '.join(['%s'] * len(COLS))}) ON CONFLICT (mint) DO NOTHING",
                         [row.get(k) for k in COLS])
            n_new += 1
        if is_rh:
            due = conn.execute(
                f"SELECT m.mint, m.graduated_at FROM {m_tbl} m WHERE m.own_dd60 IS NULL AND m.source = %s "
                f"AND m.graduated_at + interval '61 minutes' <= (SELECT max(ts) FROM {mn_tbl}) LIMIT %s",
                (spec.launchpad_kind, limit),
            ).fetchall()
        else:
            due = conn.execute(
                f"SELECT m.mint, m.graduated_at FROM {m_tbl} m WHERE m.own_dd60 IS NULL AND m.graduated_at IS NOT NULL "
                f"AND m.graduated_at + interval '61 minutes' <= (SELECT max(ts) FROM {mn_tbl}) "
                f"AND (m.source = %s OR (m.source = 'v4' AND NOT EXISTS ("
                f"SELECT 1 FROM {p_tbl} p WHERE p.token = m.mint AND p.indexed AND NOT p.{spec.lp_col} "
                f"AND p.live_from IS NOT NULL AND coalesce(p.ready_through, p.init_block - 1) < p.live_from - 1))) "
                f"LIMIT %s",
                (spec.launchpad_kind, limit),
            ).fetchall()
        for r in due:
            o = outcomes(conn, spec, r["mint"], r["graduated_at"])
            if o is not None:
                conn.execute(f"UPDATE {m_tbl} SET own_dd60 = %s, own_max60 = %s, updated_at = now() WHERE mint = %s", (o[0], o[1], r["mint"]))
                n_out += 1
    return {"meta": n_new, "outcomes": n_out}


def load_features(spec: EvmChainSpec):
    import pandas as pd

    from ..train.corpus_meta import FEATURE_COLS
    with transaction() as conn:
        rows = conn.execute(f"SELECT mint, {', '.join(FEATURE_COLS)} FROM {spec.t('meta')}").fetchall()
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["mint"] + FEATURE_COLS)
    df["mayhem"] = df["mayhem"].map({True: 1.0, False: 0.0})
    df["curve_known"] = df["curve_known"].astype(float)
    return df
