"""Compact daily Parquet WS recorder (``data/hl_ws/v1``) + 180d+ multi-asset historical backfill (``data/hl_history/v1``).

Strictly keeps source provenance separate:
  - ``data/hl_ws/v1/YYYY-MM-DD/``      Real synchronized HL + CEX WS ticks, L2 snapshots, OI & liquidations
  - ``data/hl_history/v1/<asset>.parquet``  Real HL ``fundingHistory`` joined to 1m OHLCV (HL ``candleSnapshot`` for
    the recent ~3.5d window, Binance/Bybit perpetual 1m klines for deeper history, explicitly tagged in ``source``).
"""
from __future__ import annotations

import logging
import math
import os
import threading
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

BINANCE_PAGE_SLEEP_S = 0.40  # limit=1500 costs weight 10 -> 150 req/min = 1500/2400 weight/min
BYBIT_PAGE_SLEEP_S = 0.15
MAX_RATE_LIMIT_RETRIES = 4


class RateLimitError(RuntimeError):
    """Raised when an upstream market-data endpoint remains rate-limited after retries."""


def _retry_after_s(resp: httpx.Response, attempt: int) -> float:
    raw = resp.headers.get("Retry-After")
    if raw:
        try:
            return max(2.0, min(90.0, float(raw)))
        except ValueError:
            pass
    return min(60.0, 5.0 * (2 ** attempt))


def _get_with_retry(
    cli: httpx.Client,
    url: str,
    *,
    params: dict,
    venue: str,
    max_retries: int = MAX_RATE_LIMIT_RETRIES,
) -> httpx.Response:
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            r = cli.get(url, params=params)
        except httpx.TransportError as e:
            last_err = e
            if attempt >= max_retries:
                raise
            wait = min(30.0, 2.0 * (2 ** attempt))
            log.warning("hl backfill %s transport error (%s), retry %d/%d in %.1fs", venue, e, attempt + 1, max_retries, wait)
            time.sleep(wait)
            continue
        if r.status_code in (429, 418):
            if attempt >= max_retries:
                raise RateLimitError(f"{venue} HTTP {r.status_code} after {max_retries + 1} attempts for {params.get('symbol')}")
            wait = _retry_after_s(r, attempt)
            log.warning("hl backfill %s HTTP %d for %s, retry %d/%d in %.1fs", venue, r.status_code, params.get("symbol"), attempt + 1, max_retries, wait)
            time.sleep(wait)
            continue
        if r.status_code >= 500:
            if attempt >= max_retries:
                r.raise_for_status()
            wait = min(30.0, 2.0 * (2 ** attempt))
            log.warning("hl backfill %s HTTP %d for %s, retry %d/%d in %.1fs", venue, r.status_code, params.get("symbol"), attempt + 1, max_retries, wait)
            time.sleep(wait)
            continue
        return r
    raise RateLimitError(f"{venue} retry loop exhausted: {last_err}")


def ws_dir() -> Path:
    return config.DATA_DIR / "hl_ws" / "v1"


def history_dir() -> Path:
    return config.DATA_DIR / "hl_history" / "v1"


class DailyParquetRecorder:
    """Buffered append writer dumping compact daily Parquet shards per stream (``bars``, ``trades``, ``l2``)."""

    def __init__(self, root: Path | None = None, flush_every: int = 200):
        self.root = root or ws_dir()
        self.flush_every = max(1, int(flush_every))
        self._lock = threading.Lock()
        self._bufs: dict[tuple[str, str], list[dict]] = {}
        self._seq: dict[tuple[str, str], int] = {}

    def record(self, stream: str, row: dict, ts_s: float | None = None) -> None:
        t = time.time() if ts_s is None else float(ts_s)
        day = datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d")
        key = (day, stream)
        batch: tuple[list[dict], int] | None = None
        with self._lock:
            buf = self._bufs.setdefault(key, [])
            buf.append(row)
            if len(buf) >= self.flush_every:
                rows = self._bufs.pop(key, [])
                idx = self._seq.get(key, int(time.time() * 1000))
                self._seq[key] = idx + 1
                batch = (rows, idx)
        if batch is not None:
            self._write_batch(key, batch[0], batch[1])

    def flush(self) -> int:
        n = 0
        with self._lock:
            keys = list(self._bufs)
        for key in keys:
            n += self._flush_key(key)
        return n

    def _flush_key(self, key: tuple[str, str]) -> int:
        with self._lock:
            rows = self._bufs.pop(key, [])
            if not rows:
                return 0
            idx = self._seq.get(key, int(time.time() * 1000))
            self._seq[key] = idx + 1
        return self._write_batch(key, rows, idx)

    def _write_batch(self, key: tuple[str, str], rows: list[dict], idx: int) -> int:
        if not rows:
            return 0
        day, stream = key
        d = self.root / day
        d.mkdir(parents=True, exist_ok=True)
        out = d / f"{stream}_{idx}.parquet"
        tmp = d / f".{stream}_{idx}_{os.getpid()}_{threading.get_ident()}.parquet.tmp"
        table = pa.Table.from_pylist(rows)
        try:
            pq.write_table(table, tmp, compression="zstd")
            os.replace(tmp, out)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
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
        r = _get_with_retry(
            cli,
            "https://fapi.binance.com/fapi/v1/klines",
            params={"symbol": sym, "interval": "1m", "startTime": cur, "endTime": int(end_ms), "limit": 1500},
            venue="binance",
        )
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
        used_w = r.headers.get("X-MBX-USED-WEIGHT-1M")
        if used_w and used_w.isdigit() and int(used_w) >= 1800:
            log.info("hl backfill binance weight %s/2400; cooling down 15s", used_w)
            time.sleep(15.0)
        else:
            time.sleep(BINANCE_PAGE_SLEEP_S)
    return out


def _fetch_bybit_klines_1m(cli: httpx.Client, asset: str, start_ms: int, end_ms: int) -> list[dict]:
    sym = f"{asset.upper()}USDT"
    out: list[dict] = []
    hi = int(end_ms)
    while hi > start_ms:
        body: dict = {}
        for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
            r = _get_with_retry(
                cli,
                "https://api.bybit.com/v5/market/kline",
                params={"category": "linear", "symbol": sym, "interval": "1", "start": int(start_ms), "end": hi, "limit": 1000},
                venue="bybit",
            )
            if r.status_code != 200:
                return out
            body = r.json() or {}
            if body.get("retCode") == 10006:
                if attempt >= MAX_RATE_LIMIT_RETRIES:
                    raise RateLimitError(f"bybit retCode=10006 after {MAX_RATE_LIMIT_RETRIES + 1} attempts for {sym}")
                wait = _retry_after_s(r, attempt)
                log.warning("hl backfill bybit rate limit (10006) for %s, retry %d/%d in %.1fs", sym, attempt + 1, MAX_RATE_LIMIT_RETRIES, wait)
                time.sleep(wait)
                continue
            break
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
        time.sleep(BYBIT_PAGE_SLEEP_S)
    return out


def backfill_universe(
    *,
    days: int = 180,
    max_assets: int | None = None,
    assets: list[str] | None = None,
    out_dir: Path | None = None,
    api_url: str | None = None,
    skip_existing: bool = False,
    incremental: bool = False,
    hl_coin_map: dict[str, str] | None = None,
) -> dict:
    """Backfill real Hyperliquid hourly ``fundingHistory`` + 1m perp OHLCV for the top-N liquid HL perps."""
    url = api_url or config.HL_API_URL
    dst = out_dir or history_dir()
    dst.mkdir(parents=True, exist_ok=True)
    coin_map: dict[str, str] = {str(k).upper(): str(v).strip() for k, v in (hl_coin_map or {}).items() if str(v).strip()}
    if assets:
        use_assets = sorted({a.upper() for a in assets})
        for raw_a in assets:
            s_a = str(raw_a).strip()
            if s_a and s_a.upper() not in coin_map:
                coin_map[s_a.upper()] = s_a
    else:
        st = sync_venue_state(api_url=url, max_assets=max_assets or config.HL_MAX_ASSETS, fetch_l2=False)
        use_assets = st.eligible_assets or select_liquid_universe(st.assets, max_assets=max_assets or config.HL_MAX_ASSETS)
        for k, v in st.hl_coin_map.items():
            coin_map.setdefault(k.upper(), v)
    now_dt = datetime.now(timezone.utc)
    end_ms = int(now_dt.timestamp() * 1000)
    start_ms = int((now_dt - timedelta(days=int(days))).timestamp() * 1000)
    min_existing_rows = max(1000, int(int(days) * 1440 * 0.5))
    summary: dict[str, dict] = {}
    with httpx.Client(timeout=15.0) as cli:
        for asset in use_assets:
            path = dst / f"{asset}.parquet"
            existing = pd.DataFrame()
            asset_start_ms = start_ms
            if skip_existing and path.is_file():
                try:
                    n_rows = int(pq.read_metadata(path).num_rows)
                    if n_rows >= min_existing_rows:
                        summary[asset] = {"bars": n_rows, "skipped_existing": True, "path": str(path)}
                        log.info("hl backfill %s: skipped existing (%d rows)", asset, n_rows)
                        continue
                except Exception as e:
                    log.warning("hl backfill %s: unreadable existing parquet (%s), refetching", asset, e)
            if incremental and path.is_file():
                try:
                    existing = pd.read_parquet(path)
                    if not existing.empty and "ts_ms" in existing.columns:
                        asset_start_ms = max(start_ms, int(existing["ts_ms"].max()) - 10 * 60_000)
                except Exception as e:
                    log.warning("hl backfill %s: unreadable existing parquet for incremental (%s), refetching", asset, e)
                    existing = pd.DataFrame()
            try:
                hl_coin = coin_map.get(asset, asset)
                fund = _fetch_hl_funding(cli, url, hl_coin, asset_start_ms, end_ms)
                primary_source = "binance_fapi_1m"
                try:
                    bars = _fetch_binance_klines_1m(cli, asset, asset_start_ms, end_ms)
                except RateLimitError as e:
                    log.warning("hl backfill %s: Binance rate-limited (%s), falling back to Bybit", asset, e)
                    bars = []
                if not bars:
                    primary_source = "bybit_linear_1m"
                    bars = _fetch_bybit_klines_1m(cli, asset, asset_start_ms, end_ms)
                # Overlay HL native 1m candles on the recent window (~3.5d) where available
                hl_bars = _fetch_hl_candles_1m(cli, url, hl_coin, max(asset_start_ms, end_ms - 4 * 86_400_000), end_ms)
                # Drop any still-open 1m bar (open_time + 60s > end_ms) so partial candles never persist
                by_t: dict[int, dict] = {b["ts_ms"]: b for b in bars if (b["ts_ms"] + 60_000) <= end_ms}
                if not bars and hl_bars:
                    primary_source = "hl_1m"
                for hb in hl_bars:
                    if (hb["ts_ms"] + 60_000) > end_ms:
                        continue
                    prev = by_t.get(hb["ts_ms"])
                    if prev is not None:
                        hb["buy_vol_usd"] = prev["buy_vol_usd"]
                        hb["sell_vol_usd"] = prev["sell_vol_usd"]
                    by_t[hb["ts_ms"]] = hb
                if not by_t and existing.empty:
                    summary[asset] = {"bars": 0, "funding_rows": len(fund), "error": "no 1m candles available"}
                    continue
                if by_t:
                    df_b = pd.DataFrame(sorted(by_t.values(), key=lambda x: x["ts_ms"]))
                    df_b["asset"] = asset
                    df_b["ts"] = pd.to_datetime(df_b["ts_ms"], unit="ms", utc=True)
                    if fund:
                        df_f = pd.DataFrame(fund).drop_duplicates("ts_ms", keep="last").sort_values("ts_ms")
                        df_new = pd.merge_asof(
                            df_b.sort_values("ts_ms"),
                            df_f[["ts_ms", "funding_1h", "premium_bps"]],
                            on="ts_ms", direction="backward", tolerance=2 * 3_600_000,
                        )
                    else:
                        df_new = df_b.copy()
                        df_new["funding_1h"] = float("nan")
                        df_new["premium_bps"] = float("nan")
                    df = pd.concat([existing, df_new], ignore_index=True) if not existing.empty else df_new
                    df = df.drop_duplicates("ts_ms", keep="last").sort_values("ts_ms").reset_index(drop=True)
                    if days > 0:
                        df = df[df["ts_ms"] >= start_ms].reset_index(drop=True)
                else:
                    df = existing
                df.to_parquet(path, index=False, compression="zstd")
                summary[asset] = {"bars": len(df), "new_bars": len(by_t), "funding_rows": len(fund), "primary_source": primary_source, "path": str(path)}
                log.info("hl backfill %s: %d 1m bars (%d new, %s), %d funding rows", asset, len(df), len(by_t), primary_source, len(fund))
            except Exception as e:
                summary[asset] = {"bars": 0, "error": f"{type(e).__name__}: {e}"}
                log.warning("hl backfill %s failed: %s", asset, e)
    return {"days": days, "assets": use_assets, "out_dir": str(dst), "results": summary}


def _sum_min1(s: pd.Series) -> float:
    return float(s.sum(min_count=1))


def _agg_source(s: pd.Series) -> str | float:
    """Preserve homogeneous venue ``source`` across resampling; tag seam-straddling bars ``'mixed'``."""
    vals = s.dropna().astype(str)
    if vals.empty:
        return float("nan")
    if vals.nunique() == 1:
        return str(vals.iloc[-1])
    return "mixed"


def resample_asset_frame(
    df: pd.DataFrame,
    asset: str,
    resample_rule: str = "15min",
    *,
    as_of: datetime | None = None,
    drop_incomplete: bool = False,
) -> pd.DataFrame:
    """Resample one asset's 1m frame to ``resample_rule`` using open-time ``label='left', closed='left'``.

    Open-time labeling matches Binance/Bybit/Hyperliquid kline ``t`` timestamps identically across all timeframes
    (e.g. ``04:00`` covers ``[04:00, 08:00)`` and is complete iff ``ts + 4h <= as_of``).
    """
    if df.empty:
        return df.copy()
    work = df.copy()
    work["ts"] = pd.to_datetime(work["ts"], utc=True)
    work = work.sort_values("ts").set_index("ts")
    if resample_rule and resample_rule != "1min":
        agg = {
            "open": "first", "high": "max", "low": "min", "close": "last",
            "vol_usd": _sum_min1, "buy_vol_usd": _sum_min1, "sell_vol_usd": _sum_min1,
            "n_trades": _sum_min1, "funding_1h": "mean", "premium_bps": "mean",
            "source": _agg_source,
        }
        rs = work.resample(resample_rule, label="left", closed="left").agg({k: v for k, v in agg.items() if k in work.columns})
        rs = rs.dropna(subset=["close"])
        if drop_incomplete:
            bar_td = pd.Timedelta(resample_rule)
            cutoff = pd.Timestamp(as_of or datetime.now(timezone.utc))
            cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
            rs = rs[(rs.index + bar_td) <= cutoff]
        rs["asset"] = asset.upper()
        return rs.reset_index()
    if drop_incomplete:
        cutoff = pd.Timestamp(as_of or datetime.now(timezone.utc))
        cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
        work = work[(work.index + pd.Timedelta("1min")) <= cutoff]
    work["asset"] = asset.upper()
    return work.reset_index()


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
        parts.append(resample_asset_frame(df, f.stem.upper(), resample_rule=resample_rule))
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True).sort_values(["ts", "asset"]).reset_index(drop=True)


def max_history_dir() -> Path:
    return config.DATA_DIR / "hl_history_max" / "v1"


def _fetch_binance_funding_8h_div8(cli: httpx.Client, asset: str, start_ms: int, end_ms: int) -> list[dict]:
    """Fetch Binance 8h perpetual funding normalized to exact 1h equivalent (``rate / 8``)."""
    sym = f"{asset.upper()}USDT"
    out: list[dict] = []
    seen: set[int] = set()
    cur = int(start_ms)
    while cur < end_ms:
        r = _get_with_retry(
            cli, "https://fapi.binance.com/fapi/v1/fundingRate",
            params={"symbol": sym, "startTime": cur, "endTime": int(end_ms), "limit": 1000},
            venue="binance",
        )
        if r.status_code in (400, 404, 451):
            break
        r.raise_for_status()
        arr = r.json() or []
        if not arr:
            break
        prog = False
        for row in arr:
            t_ms = int(row["fundingTime"])
            if t_ms in seen:
                continue
            seen.add(t_ms)
            prog = True
            out.append({
                "ts_ms": t_ms,
                "funding_1h": float(row.get("fundingRate") or 0.0) / 8.0,
                "premium_bps": float("nan"),
                "fund_source": "binance_8h_div8",
            })
        last_ms = max(int(x["fundingTime"]) for x in arr)
        if not prog or len(arr) < 900 or last_ms <= cur:
            break
        cur = last_ms + 1
        time.sleep(0.20)
    return out


def backfill_max_4h(
    *,
    assets: list[str] | None = None,
    out_dir: Path | None = None,
    api_url: str | None = None,
    hl_coin_map: dict[str, str] | None = None,
) -> dict:
    """Incrementally pull max-depth Binance ``4h`` OHLCV (+ taker buy/sell quote vol) + normalized funding + HL overlay."""
    url = api_url or config.HL_API_URL
    dst = out_dir or max_history_dir()
    dst.mkdir(parents=True, exist_ok=True)
    coin_map: dict[str, str] = {str(k).upper(): str(v).strip() for k, v in (hl_coin_map or {}).items() if str(v).strip()}
    if assets:
        use_assets = sorted({a.upper() for a in assets})
        for raw_a in assets:
            s_a = str(raw_a).strip()
            if s_a and s_a.upper() not in coin_map:
                coin_map[s_a.upper()] = s_a
    else:
        st = sync_venue_state(api_url=url, max_assets=config.HL_MAX_ASSETS, fetch_l2=False)
        use_assets = st.eligible_assets or select_liquid_universe(st.assets, max_assets=config.HL_MAX_ASSETS)
        for k, v in st.hl_coin_map.items():
            coin_map.setdefault(k.upper(), v)
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    genesis_ms = int(datetime(2019, 9, 1, tzinfo=timezone.utc).timestamp() * 1000)
    summary: dict[str, dict] = {}
    with httpx.Client(timeout=20.0) as cli:
        for asset in use_assets:
            path = dst / f"{asset}.parquet"
            existing = pd.read_parquet(path) if path.is_file() else pd.DataFrame()
            start_ms = max(genesis_ms, int(existing["ts_ms"].max()) - 2 * 14_400_000) if (not existing.empty and "ts_ms" in existing.columns) else genesis_ms
            try:
                bars: list[dict] = []
                cur = start_ms
                sym = f"{asset}USDT"
                while cur < now_ms:
                    r = _get_with_retry(
                        cli, "https://fapi.binance.com/fapi/v1/klines",
                        params={"symbol": sym, "interval": "4h", "startTime": cur, "endTime": now_ms, "limit": 1500},
                        venue="binance",
                    )
                    if r.status_code in (400, 404, 451):
                        break
                    r.raise_for_status()
                    arr = r.json() or []
                    if not arr:
                        break
                    for k in arr:
                        t_ms = (int(k[0]) // 14_400_000) * 14_400_000
                        # Skip still-open 4h bar so partial candles never corrupt archive or live seam
                        if (t_ms + 14_400_000) > now_ms:
                            continue
                        tot_q, buy_q = float(k[7]), float(k[10])
                        bars.append({
                            "ts_ms": t_ms,
                            "open": float(k[1]), "high": float(k[2]), "low": float(k[3]), "close": float(k[4]),
                            "vol_usd": tot_q, "buy_vol_usd": buy_q, "sell_vol_usd": max(0.0, tot_q - buy_q),
                            "n_trades": float(k[8]), "source": "binance_fapi_4h",
                        })
                    last_ms = int(arr[-1][0])
                    if last_ms <= cur or len(arr) < 1000:
                        break
                    cur = last_ms + 14_400_000
                    time.sleep(0.25)
                if not bars and existing.empty:
                    summary[asset] = {"rows": 0, "error": "no 4h bars"}
                    continue
                if bars:
                    df_b = pd.DataFrame(sorted({b["ts_ms"]: b for b in bars}.values(), key=lambda x: x["ts_ms"]))
                    s_f = int(df_b["ts_ms"].min())
                    bn_f = _fetch_binance_funding_8h_div8(cli, asset, s_f, now_ms)
                    hl_coin = coin_map.get(asset, asset)
                    hl_f = _fetch_hl_funding(cli, url, hl_coin, max(s_f, int(datetime(2023, 6, 1, tzinfo=timezone.utc).timestamp() * 1000)), now_ms)
                    df_bn = pd.DataFrame(bn_f).sort_values("ts_ms") if bn_f else pd.DataFrame(columns=["ts_ms", "funding_1h", "premium_bps", "fund_source"])
                    df_new = pd.merge_asof(df_b.sort_values("ts_ms"), df_bn[["ts_ms", "funding_1h", "premium_bps", "fund_source"]], on="ts_ms", direction="backward", tolerance=12 * 3_600_000)
                    if hl_f:
                        df_hl = pd.DataFrame(hl_f).drop_duplicates("ts_ms", keep="last").sort_values("ts_ms")
                        ov = pd.merge_asof(df_b[["ts_ms"]].sort_values("ts_ms"), df_hl[["ts_ms", "funding_1h", "premium_bps"]], on="ts_ms", direction="backward", tolerance=2 * 3_600_000)
                        has_hl = ov["funding_1h"].notna()
                        df_new.loc[has_hl, "funding_1h"] = ov.loc[has_hl, "funding_1h"].to_numpy()
                        df_new.loc[has_hl, "premium_bps"] = ov.loc[has_hl, "premium_bps"].to_numpy()
                        df_new.loc[has_hl, "fund_source"] = "hl_1h"
                    df_new["asset"] = asset
                    df_new["ts"] = pd.to_datetime(df_new["ts_ms"], unit="ms", utc=True)
                    df = pd.concat([existing, df_new], ignore_index=True) if not existing.empty else df_new
                    df = df.drop_duplicates("ts_ms", keep="last").sort_values("ts_ms").reset_index(drop=True)
                else:
                    df = existing
                df.to_parquet(path, index=False, compression="zstd")
                summary[asset] = {"rows": len(df), "new_bars": len(bars), "path": str(path)}
            except Exception as e:
                summary[asset] = {"rows": len(existing), "error": f"{type(e).__name__}: {e}"}
                log.warning("hl backfill_max_4h %s failed: %s", asset, e)
    return {"assets": use_assets, "out_dir": str(dst), "results": summary}


def load_max_history_panel(
    *,
    assets: list[str] | None = None,
    lookback_days: int | None = None,
    src_dir: Path | None = None,
    as_of: datetime | None = None,
) -> pd.DataFrame:
    """Load the 4h ``data/hl_history_max/v1/`` archive preserving real ``buy_vol_usd`` / ``sell_vol_usd``."""
    d = src_dir or max_history_dir()
    if not d.is_dir():
        return pd.DataFrame()
    files = sorted(d.glob("*.parquet"))
    if assets:
        want = {a.upper() for a in assets}
        files = [f for f in files if f.stem.upper() in want]
    ref_now = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now(tz="UTC")
    ref_now = ref_now.tz_localize("UTC") if ref_now.tzinfo is None else ref_now.tz_convert("UTC")
    cutoff = (ref_now - pd.Timedelta(days=int(lookback_days))) if lookback_days else None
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
        if "asset" not in df.columns:
            df["asset"] = f.stem.upper()
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True).sort_values(["ts", "asset"]).reset_index(drop=True)


def _clean_partial_flow_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Null out missing/incomplete taker buy/sell flow pairs so CVD/VPIN never see fake zeros."""
    if "buy_vol_usd" in df.columns and "sell_vol_usd" in df.columns:
        bv = pd.to_numeric(df["buy_vol_usd"], errors="coerce")
        sv = pd.to_numeric(df["sell_vol_usd"], errors="coerce")
        tot = bv + sv
        bad = (~tot.notna()) | (tot <= 0.0)
        df = df.copy()
        df.loc[bad, "buy_vol_usd"] = float("nan")
        df.loc[bad, "sell_vol_usd"] = float("nan")
    return df


def load_live_4h_panel(
    conn,
    assets: list[str],
    *,
    lookback_days: int = 120,
    src_dir: Path | None = None,
    as_of: datetime | None = None,
) -> pd.DataFrame:
    """Merge trailing ``data/hl_history_max/v1`` 4h archive with completed live ``hl_bars`` (open-time aligned).

    Drops any incomplete trailing 4h bar (``ts + 4h > as_of``) from BOTH archive and live sources so partial
    candles never enter feature computation or rebalancing.
    """
    cutoff_ts = pd.Timestamp(as_of or datetime.now(timezone.utc))
    cutoff_ts = cutoff_ts.tz_localize("UTC") if cutoff_ts.tzinfo is None else cutoff_ts.tz_convert("UTC")
    bar_td = pd.Timedelta("4h")
    hist = load_max_history_panel(assets=assets, lookback_days=lookback_days, src_dir=src_dir, as_of=cutoff_ts.to_pydatetime())
    if not hist.empty:
        hist = hist[(hist["ts"] + bar_td) <= cutoff_ts].copy()
        if "source" not in hist.columns:
            hist["source"] = "binance_fapi_4h"
    last_completed_4h = cutoff_ts.floor("4h")
    rows = conn.execute(
        "SELECT asset, ts, open, high, low, close, vol_usd, buy_vol_usd, sell_vol_usd, funding_1h, premium_bps "
        "FROM hl_bars WHERE ts >= %s AND ts < %s ORDER BY ts ASC",
        ((cutoff_ts - pd.Timedelta(days=int(lookback_days))).to_pydatetime(), last_completed_4h.to_pydatetime()),
    ).fetchall()
    parts = []
    if not hist.empty:
        keep_cols = [c for c in ("asset", "ts", "open", "high", "low", "close", "vol_usd", "buy_vol_usd", "sell_vol_usd", "funding_1h", "premium_bps", "source") if c in hist.columns]
        parts.append(_clean_partial_flow_cols(hist[keep_cols]))
    if rows:
        live_raw = pd.DataFrame([dict(r) for r in rows])
        live_raw["ts"] = pd.to_datetime(live_raw["ts"], utc=True)
        want = {a.upper() for a in assets}
        live_parts = [
            resample_asset_frame(grp, str(a), resample_rule="4h", as_of=cutoff_ts.to_pydatetime(), drop_incomplete=True)
            for a, grp in live_raw.groupby("asset")
            if str(a).upper() in want
        ]
        if live_parts:
            live_4h = pd.concat(live_parts, ignore_index=True)
            live_4h["source"] = "hl_bars_4h"
            if not hist.empty:
                max_h = hist.groupby("asset")["ts"].max().to_dict()
                live_4h = live_4h[[r.ts > max_h.get(r.asset, pd.Timestamp.min.tz_localize("UTC")) for r in live_4h.itertuples(index=False)]]
            if not live_4h.empty:
                parts.append(_clean_partial_flow_cols(live_4h))
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True).sort_values(["ts", "asset"]).reset_index(drop=True)


def load_live_intraday_panel(
    conn,
    assets: list[str],
    *,
    lookback_days: int = 14,
    src_dir: Path | None = None,
    as_of: datetime | None = None,
) -> pd.DataFrame:
    """Merge trailing ``data/hl_history/v1`` 1m archive with completed live ``hl_bars`` 1m rows."""
    cutoff_ts = pd.Timestamp(as_of or datetime.now(timezone.utc))
    cutoff_ts = cutoff_ts.tz_localize("UTC") if cutoff_ts.tzinfo is None else cutoff_ts.tz_convert("UTC")
    bar_td = pd.Timedelta("1min")
    d = src_dir or history_dir()
    want = {a.upper() for a in assets}
    parts = []
    min_cutoff = cutoff_ts - pd.Timedelta(days=int(lookback_days))
    if d.is_dir():
        for f in sorted(d.glob("*.parquet")):
            a = f.stem.upper()
            if a not in want:
                continue
            df = pd.read_parquet(f)
            if df.empty:
                continue
            df["ts"] = pd.to_datetime(df["ts"], utc=True)
            df = df[(df["ts"] >= min_cutoff) & ((df["ts"] + bar_td) <= cutoff_ts)]
            if df.empty:
                continue
            df["asset"] = a
            if "source" not in df.columns:
                df["source"] = "binance_fapi_1m"
            keep = [c for c in ("asset", "ts", "open", "high", "low", "close", "vol_usd", "buy_vol_usd", "sell_vol_usd", "funding_1h", "premium_bps", "source") if c in df.columns]
            parts.append(_clean_partial_flow_cols(df[keep]))
    hist_max: dict[str, pd.Timestamp] = {}
    if parts:
        hm = pd.concat([p[["asset", "ts"]] for p in parts], ignore_index=True)
        hist_max = hm.groupby("asset")["ts"].max().to_dict()
    rows = conn.execute(
        "SELECT asset, ts, open, high, low, close, vol_usd, buy_vol_usd, sell_vol_usd, funding_1h, premium_bps "
        "FROM hl_bars WHERE ts >= %s ORDER BY ts ASC",
        (min_cutoff.to_pydatetime(),),
    ).fetchall()
    if rows:
        live = pd.DataFrame([dict(r) for r in rows])
        live["ts"] = pd.to_datetime(live["ts"], utc=True)
        live["asset"] = live["asset"].astype(str).str.upper()
        live = live[live["asset"].isin(want) & ((live["ts"] + bar_td) <= cutoff_ts)]
        if hist_max:
            live = live[[r.ts > hist_max.get(r.asset, pd.Timestamp.min.tz_localize("UTC")) for r in live.itertuples(index=False)]]
        if not live.empty:
            live["source"] = "hl_bars_1m"
            parts.append(_clean_partial_flow_cols(live))
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True).drop_duplicates(["asset", "ts"], keep="last").sort_values(["ts", "asset"]).reset_index(drop=True)
