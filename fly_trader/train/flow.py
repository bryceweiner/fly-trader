"""Per-minute wallet flow: one definition for the archive (``train/mature.py``) and the live stream
(``ingest/pumpstream.py``), so the selector's new inputs are computed identically in training and live.

Per (mint, minute), over the minute's dominant-pool legs with a known trader (both paths drop the others): each
trader's bought and sold SOL → ``n_buyers`` (traders who bought), ``wash_sol`` (bought + sold SOL of traders who did
both in the minute: round trips, the wash-trading signature — Szwajcok et al. 2026), ``wash_buy_sol`` (their buy side),
``top_sell_sol`` (the largest single trader's selling), ``insider_sell_sol`` (selling by the token's creator, bundle
and early wallets: ``token_insiders``), ``skill_buy`` (bought SOL by wallet-skill decile 0–9 of the day's table,
index 10 = wallet without a score; None when the day has no table). The archive computes them in SQL
(``mature.aggregate_day``), the stream with ``minute_wallet_cols``; ``tests/test_flow_parity.py`` holds them equal.

``FlowWindow`` turns a mint's minutes into the derived model inputs (``FLOW_COLS`` + ``SKILL_COLS``), fed the same way
by ``mature.build_day`` and the live engine (``agent/minute_engine.py``); ``mkt_vol_1h`` is the market's total SOL volume
over the last hour (all mints), computed from the same minute rows in both paths. ``BreadthWindow`` is the live market
breadth (agent/rising_clean.py), the study's series on ``features_mature`` rows fed minute by minute.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

N_SKILL = 11                     # deciles 0..9 (9 = most skilled) + 10 = no score
UNKNOWN = 10
WINDOW_S = 10800.0               # 3 h retention (d_resq_3h); flow/market windows still use 1 h
FLOW_WINDOW_S = 3600.0
WINDOW_15M_S = 900               # the skill inputs' window (FlowWindow's r15)
WHALE_SOL = 2.0                  # per-minute trader volume >= 2 SOL (RH: scaled by RH_ETH_PER_SOL)
FLOW_COLS = ["top_sell_share_1m", "insider_sell_share_1m", "log_insider_sell_15m", "buyers_ret", "buyers_slope",
             "org_imb_5m", "org_imb_15m", "wash_share_15m", "log_org_vol_15m"]
SKILL_COLS = [f"skill_top{q}_15m" for q in range(1, 10)] + ["skill_known_15m"]
AMM_COLS = ["flow_resq_5m", "flow_resq_15m", "flow_resq_1h", "turnover_15m", "turnover_1h",
            "d_resq_15m", "d_resq_1h", "d_resq_3h", "amm_resid_15m", "amm_resid_1h",
            "amihud_1h", "avg_buy_vs_sell_15m"]
SM_COLS = ["sk_top_buy_15m", "sk_top_sell_15m", "sk_net_15m", "sk_net_1h", "sk_imb_15m",
           "sk_bot_net_15m", "smart_minus_dumb_15m", "sk_exit_share_15m",
           "buy_hhi_15m", "sell_hhi_15m", "whale_net_15m"]
MARKET_COLS = ["mkt_vol_1h"]
BREADTH_MIN_RESQ = 10.0          # a coin counts towards the market's breadth with a pool of at least this many SOL
BREADTH_BUCKET_S = 300           # one 5-minute bucket of minute starts
BREADTH_LAG = 72                 # 6 h of buckets between the two shares ``BreadthWindow.change`` compares
BREADTH_FILL = 12                # a bucket with no coin in it takes the last share at most this many buckets back
RAW_COLS = ["n_buyers", "wash_sol", "wash_buy_sol", "top_sell_sol", "insider_sell_sol", "skill_buy",
            "buy_sq_sol", "sell_sq_sol", "whale_buy_sol", "whale_sell_sol", "skill_sell"]


def minute_wallet_cols(traders: dict, insiders=frozenset(), skill: dict | None = None, whale_sol: float = WHALE_SOL) -> dict:
    """The raw wallet columns of one minute from ``traders``: wallet → [bought SOL, sold SOL]."""
    n_buyers = 0; wash = wash_b = top_sell = ins_sell = 0.0
    buy_sq = sell_sq = whale_b = whale_s = 0.0
    sk = None if skill is None else [0.0] * N_SKILL
    sk_s = None if skill is None else [0.0] * N_SKILL
    for w, (b, s) in traders.items():
        if b > 0:
            n_buyers += 1
            buy_sq += b * b
            if b >= whale_sol:
                whale_b += b
        if s > 0:
            sell_sq += s * s
            if s >= whale_sol:
                whale_s += s
        if b > 0 and s > 0:
            wash += b + s; wash_b += b
        top_sell = max(top_sell, s)
        if w in insiders:
            ins_sell += s
        if sk is not None:
            bkt = skill.get(w, UNKNOWN)
            sk[bkt] += b
            sk_s[bkt] += s
    return {"n_buyers": n_buyers, "wash_sol": wash, "wash_buy_sol": wash_b, "top_sell_sol": top_sell, "insider_sell_sol": ins_sell, "skill_buy": sk,
            "buy_sq_sol": buy_sq, "sell_sq_sol": sell_sq, "whale_buy_sol": whale_b, "whale_sell_sol": whale_s, "skill_sell": sk_s}


def _z(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return v if math.isfinite(v) else 0.0


class FlowWindow:
    """A mint's last 3 hours of minutes (only minutes it traded) → the derived flow, skill, AMM and smart-money inputs."""
    __slots__ = ("q", "unit_scale")

    def __init__(self, unit_scale: float = 1.0):
        self.q: deque = deque()
        self.unit_scale = float(unit_scale) if unit_scale and unit_scale > 0 else 1.0

    def append(self, t_end: float, buy: float, sell: float, n_buyers, wash_sol, wash_buy_sol, top_sell_sol, insider_sell_sol, skill_buy,
               *, price=0.0, resq=0.0, n_buys=0.0, n_sells=0.0, buy_sq_sol=0.0, sell_sq_sol=0.0, whale_buy_sol=0.0, whale_sell_sol=0.0, skill_sell=None) -> None:
        sk = None if skill_buy is None else [_z(v) for v in skill_buy]
        sks = None if skill_sell is None else [_z(v) for v in skill_sell]
        self.q.append((t_end, _z(buy), _z(sell), _z(n_buyers), _z(wash_sol), _z(wash_buy_sol), _z(top_sell_sol), _z(insider_sell_sol), sk,
                       _z(price), _z(resq), _z(n_buys), _z(n_sells), _z(buy_sq_sol), _z(sell_sq_sol), _z(whale_buy_sol), _z(whale_sell_sol), sks))
        # Keep one anchor bar at or before t_end - WINDOW_S so 3h lookbacks (d_resq_3h) retain their exact reference bar
        while len(self.q) > 1 and self.q[1][0] <= t_end - WINDOW_S:
            self.q.popleft()

    def features(self, t_end: float) -> dict:
        rows = [r for r in self.q if r[0] <= t_end]
        cur = rows[-1] if rows and rows[-1][0] == t_end else None

        def win(lo, hi=t_end):
            return [r for r in rows if lo < r[0] <= hi]

        def s(rs, k):
            return sum(r[k] for r in rs)

        def anchor(cutoff):
            ref = rows[0] if rows else None
            for r in rows:
                if r[0] <= cutoff:
                    ref = r
                else:
                    break
            return ref

        r15, r5, r1h = win(t_end - 900), win(t_end - 300), win(t_end - 3600)
        buy15, sell15, wash15 = s(r15, 1), s(r15, 2), s(r15, 4)
        out = {"top_sell_share_1m": cur[6] / cur[2] if cur and cur[2] > 0 else 0.0,
               "insider_sell_share_1m": cur[7] / cur[2] if cur and cur[2] > 0 else 0.0,
               "log_insider_sell_15m": math.log1p(s(r15, 7)),
               "buyers_ret": math.log1p(cur[3] if cur else 0.0) - math.log1p(s(win(t_end - 360, t_end - 60), 3) / 5.0),
               "buyers_slope": math.log1p(s(r5, 3)) - math.log1p(s(win(t_end - 600, t_end - 300), 3)),
               "wash_share_15m": wash15 / (buy15 + sell15) if buy15 + sell15 > 0 else 0.0,
               "log_org_vol_15m": math.log1p(max(buy15 + sell15 - wash15, 0.0))}
        for name, rs in (("org_imb_5m", r5), ("org_imb_15m", r15)):
            ob = s(rs, 1) - s(rs, 5); os_ = s(rs, 2) - (s(rs, 4) - s(rs, 5))
            out[name] = (ob - os_) / (ob + os_) if ob + os_ > 0 else 0.0
        sk = [0.0] * N_SKILL
        for r in r15:
            if r[8] is not None:
                for k in range(N_SKILL):
                    sk[k] += r[8][k]
        total = sum(sk); known = total - sk[UNKNOWN]
        for q in range(1, 10):
            out[f"skill_top{q}_15m"] = sum(sk[q:UNKNOWN]) / total if total > 0 else 0.0
        out["skill_known_15m"] = known / total if total > 0 else 0.0

        # Phase 1: AMM microstructure & order-size ratio (12 features)
        rq_now = cur[10] if cur and cur[10] > 0 else 0.0
        p_now = cur[9] if cur and cur[9] > 0 else 0.0

        def org_net(rs):
            tot = 0.0
            for r in rs:
                ob = max(0.0, r[1] - r[5])
                os_ = max(0.0, r[2] - max(0.0, r[4] - r[5]))
                tot += ob - os_
            return tot

        vol15 = buy15 + sell15
        vol1h = s(r1h, 1) + s(r1h, 2)
        fl5 = org_net(r5) / rq_now if rq_now > 0 else 0.0
        fl15 = org_net(r15) / rq_now if rq_now > 0 else 0.0
        fl1h = org_net(r1h) / rq_now if rq_now > 0 else 0.0
        a15, a1h, a3h = anchor(t_end - 900), anchor(t_end - 3600), anchor(t_end - 10800)
        lr15 = math.log(p_now / a15[9]) if p_now > 0 and a15 and a15[9] > 0 else 0.0
        lr1h = math.log(p_now / a1h[9]) if p_now > 0 and a1h and a1h[9] > 0 else 0.0
        abs_sum_1h = 0.0
        prev_p = a1h[9] if a1h and a1h[9] > 0 else 0.0
        for r in r1h:
            p = r[9]
            if p > 0 and prev_p > 0:
                abs_sum_1h += min(2.0, abs(math.log(p / prev_p)))
            if p > 0:
                prev_p = p
        nb15, ns15 = s(r15, 11), s(r15, 12)
        us = self.unit_scale
        mean_b = buy15 / max(nb15, 1.0); mean_s = sell15 / max(ns15, 1.0)
        out.update(
            flow_resq_5m=fl5, flow_resq_15m=fl15, flow_resq_1h=fl1h,
            turnover_15m=(vol15 / rq_now) if rq_now > 0 else 0.0,
            turnover_1h=(vol1h / rq_now) if rq_now > 0 else 0.0,
            d_resq_15m=math.log(rq_now / a15[10]) if rq_now > 0 and a15 and a15[10] > 0 else 0.0,
            d_resq_1h=math.log(rq_now / a1h[10]) if rq_now > 0 and a1h and a1h[10] > 0 else 0.0,
            d_resq_3h=math.log(rq_now / a3h[10]) if rq_now > 0 and a3h and a3h[10] > 0 else 0.0,
            amm_resid_15m=lr15 - 2.0 * fl15,
            amm_resid_1h=lr1h - 2.0 * fl1h,
            amihud_1h=abs_sum_1h / max(vol1h * us, 1.0),
            avg_buy_vs_sell_15m=math.log((mean_b * us + 0.01) / (mean_s * us + 0.01)),
        )

        # Phase 2: Bidirectional smart-money, per-minute additive HHI & whale flow (11 features)
        tb15 = sk[8] + sk[9]; bb15 = sk[0] + sk[1]
        ts15 = bs15 = 0.0
        for r in r15:
            if r[17] is not None:
                ts15 += r[17][8] + r[17][9]
                bs15 += r[17][0] + r[17][1]
        tb1h = ts1h = 0.0
        for r in r1h:
            if r[8] is not None:
                tb1h += r[8][8] + r[8][9]
            if r[17] is not None:
                ts1h += r[17][8] + r[17][9]
        sk_net15 = (tb15 - ts15) / rq_now if rq_now > 0 else 0.0
        sk_bot15 = (bb15 - bs15) / rq_now if rq_now > 0 else 0.0
        bsq15, ssq15 = s(r15, 13), s(r15, 14)
        wb15, ws15 = s(r15, 15), s(r15, 16)
        out.update(
            sk_top_buy_15m=(tb15 / rq_now) if rq_now > 0 else 0.0,
            sk_top_sell_15m=(ts15 / rq_now) if rq_now > 0 else 0.0,
            sk_net_15m=sk_net15,
            sk_net_1h=((tb1h - ts1h) / rq_now) if rq_now > 0 else 0.0,
            sk_imb_15m=((tb15 - ts15) / (tb15 + ts15)) if (tb15 + ts15) > 1e-6 else 0.0,
            sk_bot_net_15m=sk_bot15,
            smart_minus_dumb_15m=sk_net15 - sk_bot15,
            sk_exit_share_15m=(ts15 / sell15) if sell15 > 1e-6 else 0.0,
            buy_hhi_15m=min(1.0, max(0.0, bsq15 / (buy15 * buy15))) if buy15 > 1e-6 else 0.0,
            sell_hhi_15m=min(1.0, max(0.0, ssq15 / (sell15 * sell15))) if sell15 > 1e-6 else 0.0,
            whale_net_15m=((wb15 - ws15) / rq_now) if rq_now > 0 else 0.0,
        )
        return out


def skill_features(mint: np.ndarray, ts_s: np.ndarray, skill_buy: np.ndarray) -> np.ndarray:
    """``FlowWindow``'s skill inputs (``SKILL_COLS``, in order) for many minute rows at once: row i's window is its mint's
    rows starting in (t_i − 900 s, t_i]; ``skill_buy`` [n, N_SKILL] with zeros where the minute had no table (FlowWindow
    skips those minutes)."""
    n = len(ts_s); out = np.zeros((n, len(SKILL_COLS)), np.float32)
    if not n:
        return out
    _, code = np.unique(np.asarray(mint).astype(str), return_inverse=True)
    key = code.astype(np.int64) * 10**10 + np.asarray(ts_s, dtype=np.int64)
    order = np.argsort(key, kind="stable"); ks = key[order]; sb = np.asarray(skill_buy, dtype=np.float64)[order]
    cs = np.vstack([np.zeros((1, N_SKILL)), np.cumsum(sb, axis=0)]); cn = np.r_[0, np.cumsum(sb.sum(1) > 0)]
    lo = np.searchsorted(ks, ks - WINDOW_15M_S, side="right"); hi = np.arange(1, n + 1)
    w = cs[hi] - cs[lo]; has = (cn[hi] - cn[lo]) > 0                    # a window without a table minute stays exactly 0
    total = w.sum(1); ok = has & (total > 0); res = np.zeros((n, len(SKILL_COLS)))
    for j, q in enumerate(range(1, 10)):
        res[ok, j] = w[ok, q:UNKNOWN].sum(1) / total[ok]
    res[ok, 9] = (total[ok] - w[ok, UNKNOWN]) / total[ok]
    out[order] = np.clip(res, 0.0, 1.0)
    return out


class MarketWindow:
    """The market's total SOL volume per minute (every mint's buy + sell) over the last hour → ``mkt_vol_1h``."""
    __slots__ = ("q",)

    def __init__(self):
        self.q: deque = deque()

    def add(self, t_end: float, vol: float) -> None:
        if self.q and self.q[-1][0] == t_end:
            self.q[-1] = (t_end, self.q[-1][1] + vol)
        else:
            self.q.append((t_end, vol))
        while self.q and self.q[0][0] <= t_end - FLOW_WINDOW_S:
            self.q.popleft()

    def value(self, t_end: float) -> float:
        return math.log1p(sum(v for t, v in self.q if t_end - FLOW_WINDOW_S < t <= t_end))


class BreadthWindow:
    """The share of coins rising, per 5-minute bucket of minute starts: of the traded mint-minutes with a pool of at least
    ``BREADTH_MIN_RESQ``, those up on the hour (``ret_1h`` > 0). ``change`` is the winners study's ``up_chg_6h``
    (data/scratch/winners_20261031/w_market.py): the last closed bucket's share minus the share 6 h before it."""
    __slots__ = ("b",)

    def __init__(self):
        self.b: dict[int, list] = {}             # bucket -> [mint-minutes counted, those up on the hour]

    def add(self, t_start: float, resq: float | None, ret_1h: float) -> None:
        if resq is None or resq < BREADTH_MIN_RESQ:
            return
        k = int(t_start // BREADTH_BUCKET_S); c = self.b.get(k)
        if c is None:
            c = self.b[k] = [0, 0]
            for old in [x for x in self.b if x < k - BREADTH_LAG - BREADTH_FILL - 1]:
                del self.b[old]
        c[0] += 1; c[1] += bool(ret_1h > 0)

    def _share(self, k: int) -> float | None:
        for j in range(k, k - BREADTH_FILL - 1, -1):
            c = self.b.get(j)
            if c is not None:
                return c[1] / c[0]
        return None

    def change(self, t_start: float) -> float | None:
        """For a row of the minute starting ``t_start``: the change in the share over 6 h, from buckets closed by then; None
        when either share is unknown."""
        k = int(t_start // BREADTH_BUCKET_S) - 1
        now, then = self._share(k), self._share(k - BREADTH_LAG)
        return None if now is None or then is None else now - then
