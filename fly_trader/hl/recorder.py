"""Compact daily Parquet WS recorder (``data/hl_ws/v1``) + 180d+ multi-asset historical backfill (``data/hl_history/v1``).

Strictly keeps source provenance separate:
  - ``data/hl_ws/v1/YYYY-MM-DD/``      Real synchronized HL + CEX WS ticks, L2 snapshots, OI & liquidations
  - ``data/hl_history/v1/<asset>.parquet``  Real HL ``fundingHistory`` joined to 1m OHLCV (HL ``candleSnapshot`` for
    the recent ~3.5d window, Binance/Bybit perpetual 1m klines for deeper history, explicitly tagged in ``source``).
"""
from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .. import config
from .venue import select_liquid_universe, sync_venue_state

log = logging.getLogger(__name__)


def ws_dir() -> Path:
    return config.DATA_DIR / "hl_ws" / "v1"


def history_dir() -> Path:
    return config.DATA_DIR / "hl_history" / "v1"


class DailyParquetRecorder:
    """Buffered append writer dumping compact daily Parquet shards per stream (``bars``, ``trades``, ``l2``)."""

    def __init__(self, root: Path | None = None, flush_every: int = 200):
        self.root = root or ws_dir()
        self.flush_every = max(1, int(flush_every))
        self._bufs: dict[tuple[str, str], list[dict]] = {}
        self._seq: dict[tuple[str, str], int] = {}

    def record(self, stream: str, row: dict, ts_s: float | None = None) -> None:
        t = time.time() if ts_s is None else float(ts_s)
        day = datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d")
        key = (day, stream)
        buf = self._bufs.setdefault(key, [])
        buf.append(row)
        if len(buf) >= self.flush_every:
            self._flush_key(key)

    def flush(self) -> int:
        n = 0
        for key in list(self._bufs):
            n += self._flush_key(key)
        return n

    def _flush_key(self, key: tuple[str, str]) -> int:
        rows = self._bufs.pop(key, [])
        if not rows:
            return 0
        day, stream = key
        d = self.root / day
        d.mkdir(parents=True, exist_ok=True)
        idx = self._seq.get(key, int(time.time() * 1000))
        self._seq[key] = idx + 1
        out = d / f"{stream}_{idx}.parquet"
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, out, compression="zstd")
        return len(rows)


def _fetch_hl_funding(cli: httpx.Client, api_url: str, asset: str, start_ms: int, end_ms: int) -> list[dict]:
    out: list[dict] = []
    seen: set[int] = set()
    cur = int(start_ms)
    while cur < end_ms:
        r = cli.post(api_url, json={"type": "fundingHistory", "coin": asset, "startTime": cur, "endTime": int(end_ms)})
        r.raise_for_status()
        arr = r.json() or []
        if not arr:
            break
        progressed = False
        for row in arr:
            t_ms = int(row["time"])
            if t_ms in seen:
                continue
            seen.add(t_ms)
            progressed = True
            t_hr = (t_ms // 3_600_000) * 3_600_000
            fr = float(row.get("fundingRate") or 0.0)
            prem = float(row["premium"]) if row.get("premium") is not None else float("nan")
            out.append({"ts_ms": t_hr, "funding_1h": fr, "premium_bps": prem * 1e4 if math.isfinite(prem) else float("nan")})
        last_ms = max(int(x["time"]) for x in arr)
        if not progressed or len(arr) < 400 or last_ms <= cur:
            break
        cur = last_ms + 1
        time.sleep(0.12)
    out.sort(key=lambda x: x["ts_ms"])
    return out


def _fetch_hl_candles_1m(cli: httpx.Client, api_url: str, asset: str, start_ms: int, end_ms: int) -> list[dict]:
    r = cli.post(api_url, json={"type": "candleSnapshot", "req": {"coin": asset, "interval": "1m", "startTime": int(start_ms), "endTime": int(end_ms)}})
    if r.status_code != 200:
        return []
    arr = r.json() or []
    out = []
    for c in arr:
        t_ms = int(c["t"])
        v = float(c["v"])
        cl = float(c["c"])
        out.append({
            "ts_ms": (t_ms // 60_000) * 60_000,
            "open": float(c["o"]), "high": float(c["h"]), "low": float(c["l"]), "close": cl,
            "vol_usd": v * cl, "buy_vol_usd": float("nan"), "sell_vol_usd": float("nan"),
            "n_trades": float(c.get("n") or 0), "source": "hl_1m",
        })
    return out


def _fetch_binance_klines_1m(cli: httpx.Client, asset: str, start_ms: int, end_ms: int) -> list[dict]:
    """Fetch 1m perpetual futures klines (includes taker buy quote volume for real CVD/imbalance features)."""
    sym = f"{asset.upper()}USDT"
    out: list[dict] = []
    cur = int(start_ms)
    while cur < end_ms:
        r = cli.get("https://fapi.binance.com/fapi/v1/klines", params={
            "symbol": sym, "interval": "1m", "startTime": cur, "endTime": int(end_ms), "limit": 1500,
        })
        if r.status_code in (400, 404, 451):
            break
        r.raise_for_status()
        arr = r.json() or []
        if not arr:
            break
        for k in arr:
            t_ms = (int(k[0]) // 60_000) * 60_000
            tot_q = float(k[7])
            buy_q = float(k[10])
            out.append({
                "ts_ms": t_ms,
                "open": float(k[1]), "high": float(k[2]), "low": float(k[3]), "close": float(k[4]),
                "vol_usd": tot_q, "buy_vol_usd": buy_q, "sell_vol_usd": max(0.0, tot_q - buy_q),
                "n_trades": float(k[8]), "source": "binance_fapi_1m",
            })
        last_ms = int(arr[-1][0])
        if last_ms <= cur or len(arr) < 1000:
            break
        cur = last_ms + 60_000
        time.sleep(0.05)
    return out


def _fetch_bybit_klines_1m(cli: httpx.Client, asset: str, start_ms: int, end_ms: int) -> list[dict]:
    sym = f"{asset.upper()}USDT"
    out: list[dict] = []
    hi = int(end_ms)
    while hi > start_ms:
        r = cli.get("https://api.bybit.com/v5/market/kline", params={
            "category": "linear", "symbol": sym, "interval": "1", "start": int(start_ms), "end": hi, "limit": 1000,
        })
        if r.status_code != 200:
            break
        body = r.json() or {}
        if body.get("retCode") != 0:
            break
        arr = (body.get("result") or {}).get("list") or []
        if not arr:
            break
        for k in arr:
            t_ms = (int(k[0]) // 60_000) * 60_000
            out.append({
                "ts_ms": t_ms,
                "open": float(k[1]), "high": float(k[2]), "low": float(k[3]), "close": float(k[4]),
                "vol_usd": float(k[6]), "buy_vol_usd": float("nan"), "sell_vol_usd": float("nan"),
                "n_trades": float("nan"), "source": "bybit_linear_1m",
            })
        earliest = min(int(x[0]) for x in arr)
        if earliest >= hi or len(arr) < 500:
            break
        hi = earliest - 60_000
        time.sleep(0.05)
    return out


def backfill_universe(
    *,
    days: int = 180,
    max_assets: int | None = None,
    assets: list[str] | None = None,
    out_dir: Path | None = None,
    api_url: str | None = None,
) -> dict:
    """Backfill real Hyperliquid hourly ``fundingHistory`` + 1m perp OHLCV for the top-N liquid HL perps."""
    url = api_url or config.HL_API_URL
    dst = out_dir or history_dir()
    dst.mkdir(parents=True, exist_ok=True)
    if assets:
        use_assets = sorted({a.upper() for a in assets})
    else:
        st = sync_venue_state(api_url=url, max_assets=max_assets or config.HL_MAX_ASSETS, fetch_l2=False)
        use_assets = st.eligible_assets or select_liquid_universe(st.assets, max_assets=max_assets or config.HL_MAX_ASSETS)
    now_dt = datetime.now(timezone.utc)
    end_ms = int(now_dt.timestamp() * 1000)
    start_ms = int((now_dt - timedelta(days=int(days))).timestamp() * 1000)
    summary: dict[str, dict] = {}
    with httpx.Client(timeout=15.0) as cli:
        for asset in use_assets:
            try:
                fund = _fetch_hl_funding(cli, url, asset, start_ms, end_ms)
                bars = _fetch_binance_klines_1m(cli, asset, start_ms, end_ms)
                if not bars:
                    bars = _fetch_bybit_klines_1m(cli, asset, start_ms, end_ms)
                # Overlay HL native 1m candles on the recent window (~3.5d) where available
                hl_bars = _fetch_hl_candles_1m(cli, url, asset, max(start_ms, end_ms - 4 * 86_400_000), end_ms)
                by_t: dict[int, dict] = {b["ts_ms"]: b for b in bars}
                for hb in hl_bars:
                    prev = by_t.get(hb["ts_ms"])
                    if prev is not None:
                        hb["buy_vol_usd"] = prev["buy_vol_usd"]
                        hb["sell_vol_usd"] = prev["sell_vol_usd"]
                    by_t[hb["ts_ms"]] = hb
                if not by_t:
                    summary[asset] = {"bars": 0, "funding_rows": len(fund), "error": "no 1m candles available"}
                    continue
                df_b = pd.DataFrame(sorted(by_t.values(), key=lambda x: x["ts_ms"]))
                df_b["asset"] = asset
                df_b["ts"] = pd.to_datetime(df_b["ts_ms"], unit="ms", utc=True)
                if fund:
                    df_f = pd.DataFrame(fund).drop_duplicates("ts_ms", keep="last").sort_values("ts_ms")
                    df = pd.merge_asof(
                        df_b.sort_values("ts_ms"),
                        df_f[["ts_ms", "funding_1h", "premium_bps"]],
                        on="ts_ms", direction="backward", tolerance=2 * 3_600_000,
                    )
                else:
                    df = df_b.copy()
                    df["funding_1h"] = float("nan")
                    df["premium_bps"] = float("nan")
                path = dst / f"{asset}.parquet"
                df.to_parquet(path, index=False, compression="zstd")
                summary[asset] = {"bars": len(df), "funding_rows": len(fund), "path": str(path)}
                log.info("hl backfill %s: %d 1m bars, %d funding rows", asset, len(df), len(fund))
            except Exception as e:
                summary[asset] = {"bars": 0, "error": f"{type(e).__name__}: {e}"}
                log.warning("hl backfill %s failed: %s", asset, e)
    return {"days": days, "assets": use_assets, "out_dir": str(dst), "results": summary}


def load_history_panel(
    *,
    days: int | None = None,
    assets: list[str] | None = None,
    src_dir: Path | None = None,
    resample_rule: str = "15min",
) -> pd.DataFrame:
    """Load per-asset Parquet histories into one sorted panel resampled cleanly to ``resample_rule``."""
    d = src_dir or history_dir()
    if not d.is_dir():
        return pd.DataFrame()
    files = sorted(d.glob("*.parquet"))
    if assets:
        want = {a.upper() for a in assets}
        files = [f for f in files if f.stem.upper() in want]
    cutoff = (datetime.now(timezone.utc) - timedelta(days=int(days))) if days else None
    parts = []
    for f in files:
        df = pd.read_parquet(f)
        if df.empty:
            continue
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        if cutoff is not None:
            df = df[df["ts"] >= cutoff]
        if df.empty:
            continue
        df = df.sort_values("ts").set_index("ts")
        if resample_rule and resample_rule != "1min":
            agg = {
                "open": "first", "high": "max", "low": "min", "close": "last",
                "vol_usd": "sum", "buy_vol_usd": "sum", "sell_vol_usd": "sum",
                "n_trades": "sum", "funding_1h": "last", "premium_bps": "last",
            }
            rs = df.resample(resample_rule, label="right", closed="right").agg({k: v for k, v in agg.items() if k in df.columns})
            rs = rs.dropna(subset=["close"])
            rs["asset"] = f.stem.upper()
            rs = rs.reset_index()
            parts.append(rs)
        else:
            parts.append(df.reset_index())
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True).sort_values(["ts", "asset"]).reset_index(drop=True)
