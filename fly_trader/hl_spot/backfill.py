"""Native Hyperliquid Spot historical candle backfill (``candleSnapshot`` only — zero external CEX proxies).

Storage layout:
  - ``data/hl_spot_history/v1/<interval>/<safe_pair>.parquet``  Deduplicated OHLCV tagged ``source="hl_spot"``
  - ``data/hl_spot_ws/v1/YYYY-MM-DD/<stream>_<seq>.parquet``    Daily live WebSocket Parquet shards
"""
from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .. import config
from ..db.connection import transaction
from .venue import SpotPairSpec, sync_spot_universe

log = logging.getLogger(__name__)

INTERVAL_MS: dict[str, int] = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}
HL_MAX_CANDLE_BARS = 5000
MAX_RATE_LIMIT_RETRIES = 4
_SAFE_PAIR_RE = re.compile(r"[^A-Za-z0-9_-]+")
_DAY_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_INVENTORY_CACHE_TTL_S = 15.0
_inventory_cache_lock = threading.Lock()
_inventory_cache_ts: float = 0.0
_inventory_cache_val: dict | None = None


def clear_inventory_cache() -> None:
    """Invalidate the cached ``inventory_summary()`` result."""
    global _inventory_cache_ts, _inventory_cache_val
    with _inventory_cache_lock:
        _inventory_cache_ts = 0.0
        _inventory_cache_val = None


class RateLimitError(RuntimeError):
    """Raised when Hyperliquid ``/info`` remains rate-limited after bounded retries."""


def history_dir() -> Path:
    return config.DATA_DIR / "hl_spot_history" / "v1"


def ws_dir() -> Path:
    return config.DATA_DIR / "hl_spot_ws" / "v1"


def safe_pair_name(pair: str) -> str:
    """Sanitize a pair name (e.g. ``'HYPE/USDC'`` -> ``'HYPE_USDC'``) strictly to ``[A-Za-z0-9_-]``."""
    raw = str(pair or "").strip()
    if ".." in raw or "\x00" in raw:
        raise ValueError(f"invalid spot pair name: {pair!r}")
    cleaned = _SAFE_PAIR_RE.sub("_", raw.replace("/", "_").replace("\\", "_"))
    cleaned = re.sub(r"_+", "_", cleaned).strip("_-")
    if not cleaned:
        raise ValueError(f"invalid spot pair name: {pair!r}")
    return cleaned


def _retry_after_s(resp: httpx.Response, attempt: int) -> float:
    raw = resp.headers.get("Retry-After")
    if raw:
        try:
            return max(1.0, min(90.0, float(raw)))
        except ValueError:
            pass
    return min(60.0, 2.5 * (2 ** attempt))


def _sleep_interruptible(seconds: float, stop_event: threading.Event | None) -> bool:
    """Sleep up to ``seconds``; return True if interrupted by ``stop_event``."""
    if seconds <= 0:
        return bool(stop_event is not None and stop_event.is_set())
    if stop_event is not None:
        return stop_event.wait(seconds)
    time.sleep(seconds)
    return False


def _post_candle_snapshot(
    cli: httpx.Client,
    api_url: str,
    *,
    hl_coin: str,
    interval: str,
    start_ms: int,
    end_ms: int,
    max_retries: int = MAX_RATE_LIMIT_RETRIES,
    stop_event: threading.Event | None = None,
) -> list[dict]:
    """POST ``candleSnapshot`` to Hyperliquid ``/info`` with ``Retry-After`` and bounded exponential backoff."""
    payload = {
        "type": "candleSnapshot",
        "req": {
            "coin": hl_coin,
            "interval": interval,
            "startTime": int(start_ms),
            "endTime": int(end_ms),
        },
    }
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        if stop_event is not None and stop_event.is_set():
            return []
        try:
            resp = cli.post(api_url, json=payload)
        except httpx.TransportError as e:
            last_err = e
            if attempt >= max_retries:
                raise RuntimeError(
                    f"hl_spot candleSnapshot transport error for {hl_coin} {interval} after {max_retries + 1} attempts: {e}"
                ) from e
            wait = min(30.0, 1.5 * (2 ** attempt))
            log.warning("hl_spot candleSnapshot %s %s transport error (%s); retry %d/%d in %.1fs", hl_coin, interval, e, attempt + 1, max_retries, wait)
            if _sleep_interruptible(wait, stop_event):
                return []
            continue

        if resp.status_code in (429, 418):
            if attempt >= max_retries:
                raise RateLimitError(f"hl_spot HTTP {resp.status_code} for {hl_coin} {interval} after {max_retries + 1} attempts")
            wait = _retry_after_s(resp, attempt)
            log.warning("hl_spot candleSnapshot %s %s HTTP %d; retry %d/%d in %.1fs", hl_coin, interval, resp.status_code, attempt + 1, max_retries, wait)
            if _sleep_interruptible(wait, stop_event):
                return []
            continue

        if resp.status_code >= 500:
            if attempt >= max_retries:
                resp.raise_for_status()
            wait = min(30.0, 2.0 * (2 ** attempt))
            log.warning("hl_spot candleSnapshot %s %s HTTP %d; retry %d/%d in %.1fs", hl_coin, interval, resp.status_code, attempt + 1, max_retries, wait)
            if _sleep_interruptible(wait, stop_event):
                return []
            continue

        resp.raise_for_status()
        try:
            data = resp.json()
        except ValueError as e:
            last_err = e
            if attempt >= max_retries:
                raise RuntimeError(f"hl_spot candleSnapshot invalid JSON for {hl_coin} {interval}: {e}") from e
            wait = min(15.0, 1.5 * (2 ** attempt))
            if _sleep_interruptible(wait, stop_event):
                return []
            continue
        if data is None:
            raise ValueError(f"hl_spot candleSnapshot returned JSON null for {hl_coin} {interval}")
        if not isinstance(data, list):
            raise ValueError(f"hl_spot candleSnapshot expected list for {hl_coin} {interval}, got {type(data).__name__}")
        return data
    raise RateLimitError(f"hl_spot candleSnapshot retries exhausted for {hl_coin} {interval}: {last_err}")


def _parse_candles(
    raw_rows: list[dict],
    *,
    pair: str,
    hl_coin: str,
    interval: str,
    end_ms: int,
    drop_incomplete: bool = True,
) -> list[dict]:
    """Validate OHLCV candles from Hyperliquid ``candleSnapshot``."""
    iv_ms = INTERVAL_MS[interval]
    parsed: list[dict] = []
    for c in raw_rows:
        if not isinstance(c, dict):
            continue
        try:
            raw_t = int(c["t"])
            o = float(c["o"])
            h = float(c["h"])
            lo = float(c["l"])
            cl = float(c["c"])
            v = float(c["v"])
            n_trades = int(c.get("n") or 0)
        except (KeyError, TypeError, ValueError):
            continue
        if raw_t <= 0:
            continue
        if not all(math.isfinite(x) for x in (o, h, lo, cl, v)):
            continue
        if o <= 0 or h <= 0 or lo <= 0 or cl <= 0 or v < 0:
            continue
        if h < lo or h < max(o, cl) or lo > min(o, cl):
            continue
        ts_ms = (raw_t // iv_ms) * iv_ms
        if drop_incomplete and (ts_ms + iv_ms) > end_ms:
            continue
        parsed.append({
            "ts_ms": ts_ms,
            "open": o,
            "high": h,
            "low": lo,
            "close": cl,
            "volume": v,
            "vol_usd": v * cl,
            "n_trades": max(0, n_trades),
            "source": "hl_spot",
            "pair": pair,
            "hl_coin": hl_coin,
            "interval": interval,
        })
    return parsed


def _atomic_write_parquet(df: pd.DataFrame, target: Path) -> None:
    """Write ``df`` to a temp file in ``target.parent``, fsync, and atomically replace ``target``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.stem}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        try:
            f_obj = os.fdopen(fd, "wb")
        except Exception:
            os.close(fd)
            raise
        with f_obj as f:
            df.to_parquet(f, index=False, compression="zstd")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _merge_and_write_parquet(target: Path, rows: list[dict]) -> tuple[int, int]:
    """Merge validated candle rows with existing Parquet (if any), deduplicate by ``ts_ms``, and write atomically.

    Returns ``(total_rows, new_rows_added)``.
    """
    existing = pd.DataFrame()
    existing_n = 0
    if target.is_file():
        try:
            existing = pd.read_parquet(target)
            existing_n = len(existing)
        except Exception as e:
            log.warning("hl_spot unreadable existing parquet %s (%s); rebuilding from fresh fetch", target, e)
            existing = pd.DataFrame()
            existing_n = 0

    if not rows:
        return existing_n, 0

    df_new = pd.DataFrame(rows)
    df_new["ts_ms"] = df_new["ts_ms"].astype("int64")
    df_new["ts"] = pd.to_datetime(df_new["ts_ms"], unit="ms", utc=True)
    df_new = df_new.drop_duplicates("ts_ms", keep="last")

    if not existing.empty and "ts_ms" in existing.columns:
        existing = existing.copy()
        existing["ts_ms"] = existing["ts_ms"].astype("int64")
        if "ts" not in existing.columns:
            existing["ts"] = pd.to_datetime(existing["ts_ms"], unit="ms", utc=True)
        merged = pd.concat([existing, df_new], ignore_index=True)
    else:
        merged = df_new

    merged = merged.drop_duplicates("ts_ms", keep="last").sort_values("ts_ms").reset_index(drop=True)
    _atomic_write_parquet(merged, target)
    added = max(0, len(merged) - existing_n)
    return len(merged), added


def _record_run_start(intervals: tuple[str, ...]) -> int | None:
    try:
        with transaction() as conn:
            row = conn.execute(
                "INSERT INTO hl_spot_backfill_runs (status, intervals, n_pairs, n_bars, detail) "
                "VALUES ('running', %s, 0, 0, '{}'::jsonb) RETURNING id",
                (list(intervals),),
            ).fetchone()
            return int(row["id"]) if row else None
    except Exception as e:
        log.warning("hl_spot failed to insert hl_spot_backfill_runs start row: %s", e)
        return None


def _record_run_finish(
    run_id: int | None,
    *,
    status: str,
    n_pairs: int,
    n_bars: int,
    error: str | None,
    detail: dict,
) -> None:
    if run_id is None:
        return
    try:
        with transaction() as conn:
            conn.execute(
                "UPDATE hl_spot_backfill_runs "
                "SET finished_at = now(), status = %s, n_pairs = %s, n_bars = %s, error = %s, detail = %s::jsonb "
                "WHERE id = %s",
                (status, int(n_pairs), int(n_bars), error, json.dumps(detail, default=str), int(run_id)),
            )
    except Exception as e:
        log.warning("hl_spot failed to update hl_spot_backfill_runs id=%s: %s", run_id, e)


def _select_pairs(
    specs: dict[str, SpotPairSpec],
    *,
    pairs: list[str] | tuple[str, ...] | None,
    min_day_vol_usd: float,
    max_pairs: int | None,
) -> list[SpotPairSpec]:
    if pairs:
        want = {str(p).strip().upper() for p in pairs if str(p).strip()}
        want_raw = {str(p).strip() for p in pairs if str(p).strip()}
        selected = [
            s for s in specs.values()
            if s.pair.upper() in want or s.hl_coin in want_raw or s.hl_coin.upper() in want
        ]
    else:
        min_v = float(min_day_vol_usd)
        selected = [
            s for s in specs.values()
            if math.isfinite(s.day_ntl_vlm) and s.day_ntl_vlm >= min_v
        ]
    selected.sort(key=lambda s: (-s.day_ntl_vlm, s.pair))
    if max_pairs is not None and int(max_pairs) >= 0:
        selected = selected[: int(max_pairs)]
    return selected


def backfill_spot(
    *,
    intervals: tuple[str, ...] | list[str] = ("1h", "15m", "1m"),
    pairs: list[str] | tuple[str, ...] | None = None,
    min_day_vol_usd: float = 0.0,
    max_pairs: int | None = None,
    stop_event: threading.Event | None = None,
    api_url: str | None = None,
    sleep_s: float = 0.20,
    persist_run: bool = True,
    incremental: bool = False,
) -> dict:
    """Backfill native Hyperliquid Spot candles into ``data/hl_spot_history/v1/<interval>/<safe_pair>.parquet``."""
    ivs = tuple(str(iv).strip() for iv in intervals if str(iv).strip())
    if not ivs:
        raise ValueError("intervals must be non-empty")
    bad_ivs = [iv for iv in ivs if iv not in INTERVAL_MS]
    if bad_ivs:
        raise ValueError(f"unsupported Hyperliquid spot intervals: {bad_ivs}")

    url = api_url or config.HL_API_URL
    root = history_dir()
    root.mkdir(parents=True, exist_ok=True)
    run_id = _record_run_start(ivs) if persist_run else None

    detail: dict = {
        "intervals": list(ivs),
        "incremental": bool(incremental),
        "by_interval": {iv: {"pairs_ok": 0, "pairs_err": 0, "bars_total": 0, "bars_added": 0} for iv in ivs},
        "errors": [],
    }
    total_bars_added = 0
    pairs_succeeded: set[str] = set()
    selected_specs: list[SpotPairSpec] = []
    stopped = False
    fatal_error: str | None = None

    try:
        specs = sync_spot_universe(api_url=url, fetch_l2_top_n=0, persist=False, stop_event=stop_event)
        if stop_event is not None and stop_event.is_set():
            stopped = True
        else:
            selected_specs = _select_pairs(specs, pairs=pairs, min_day_vol_usd=min_day_vol_usd, max_pairs=max_pairs)
            detail["n_pairs_selected"] = len(selected_specs)

        if not stopped:
            with httpx.Client(timeout=15.0) as cli:
                for iv in ivs:
                    if stop_event is not None and stop_event.is_set():
                        stopped = True
                        break
                    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
                    iv_ms = INTERVAL_MS[iv]
                    window_start = max(0, end_ms - HL_MAX_CANDLE_BARS * iv_ms)
                    iv_dir = root / iv
                    iv_dir.mkdir(parents=True, exist_ok=True)

                    for spec in selected_specs:
                        if stop_event is not None and stop_event.is_set():
                            stopped = True
                            break
                        target = iv_dir / f"{safe_pair_name(spec.pair)}.parquet"
                        start_ms = window_start
                        if incremental and target.is_file():
                            try:
                                tbl = pq.read_table(target, columns=["ts_ms"])
                                vals = [int(v) for v in tbl.column("ts_ms").to_pylist() if v is not None]
                                if vals:
                                    last_ts = max(vals)
                                    start_ms = max(window_start, last_ts - 3 * iv_ms)
                            except Exception as e:
                                log.warning("hl_spot incremental read failed for %s (%s); fetching full window", target, e)
                                start_ms = window_start
                        try:
                            raw = _post_candle_snapshot(
                                cli,
                                url,
                                hl_coin=spec.hl_coin,
                                interval=iv,
                                start_ms=start_ms,
                                end_ms=end_ms,
                                stop_event=stop_event,
                            )
                            if stop_event is not None and stop_event.is_set():
                                stopped = True
                                break
                            parsed = _parse_candles(
                                raw,
                                pair=spec.pair,
                                hl_coin=spec.hl_coin,
                                interval=iv,
                                end_ms=end_ms,
                                drop_incomplete=True,
                            )
                            total_rows, added = _merge_and_write_parquet(target, parsed)
                            st = detail["by_interval"][iv]
                            st["pairs_ok"] += 1
                            st["bars_total"] += total_rows
                            st["bars_added"] += added
                            total_bars_added += added
                            pairs_succeeded.add(spec.pair)
                        except Exception as e:
                            msg = f"{type(e).__name__}: {e}"
                            detail["by_interval"][iv]["pairs_err"] += 1
                            detail["errors"].append({"pair": spec.pair, "hl_coin": spec.hl_coin, "interval": iv, "error": msg})
                            log.warning("hl_spot backfill failed for %s (%s) %s: %s", spec.pair, spec.hl_coin, iv, msg)
                        if sleep_s > 0 and _sleep_interruptible(sleep_s, stop_event):
                            stopped = True
                            break
                    if stopped:
                        break
    except Exception as e:
        fatal_error = f"{type(e).__name__}: {e}"
        log.exception("hl_spot backfill_spot crashed")

    n_errs = len(detail["errors"])
    if fatal_error:
        status = "error"
    elif stopped:
        status = "stopped"
    elif n_errs > 0 and pairs_succeeded:
        status = "partial"
    elif n_errs > 0 and not pairs_succeeded:
        status = "error"
    else:
        status = "ok"

    if total_bars_added > 0:
        clear_inventory_cache()

    err_summary = fatal_error or (f"{n_errs} pair/interval error(s)" if n_errs > 0 else None)
    if persist_run:
        _record_run_finish(
            run_id,
            status=status,
            n_pairs=len(pairs_succeeded),
            n_bars=total_bars_added,
            error=err_summary,
            detail=detail,
        )

    return {
        "run_id": run_id,
        "status": status,
        "n_pairs": len(pairs_succeeded),
        "n_pairs_selected": len(selected_specs),
        "n_bars_added": total_bars_added,
        "error": err_summary,
        "detail": detail,
        "out_dir": str(root),
    }


def _ms_to_iso(ts_ms: int | None) -> str | None:
    if ts_ms is None:
        return None
    return datetime.fromtimestamp(ts_ms / 1000.0, timezone.utc).isoformat()


def _ts_ms_min_max_from_parquet(pf: Path, pf_reader: pq.ParquetFile) -> tuple[int | None, int | None]:
    """Extract min/max ``ts_ms`` via Parquet row-group statistics, falling back to ``pyarrow.compute.min_max``."""
    meta = pf_reader.metadata
    if meta.num_rows <= 0:
        return None, None
    col_idx: int | None = None
    for i in range(meta.num_columns):
        if meta.schema.column(i).name == "ts_ms":
            col_idx = i
            break
    if col_idx is None:
        return None, None

    p_min: int | None = None
    p_max: int | None = None
    stats_complete = True
    for rg_i in range(meta.num_row_groups):
        rg = meta.row_group(rg_i)
        if rg.num_rows <= 0:
            continue
        stats = rg.column(col_idx).statistics
        if stats is None or not stats.has_min_max or stats.min is None or stats.max is None:
            stats_complete = False
            break
        rg_min = int(stats.min)
        rg_max = int(stats.max)
        p_min = rg_min if p_min is None else min(p_min, rg_min)
        p_max = rg_max if p_max is None else max(p_max, rg_max)

    if stats_complete:
        return p_min, p_max

    tbl = pq.read_table(pf, columns=["ts_ms"])
    col = tbl.column("ts_ms")
    if len(col) == 0:
        return None, None
    mm = pc.min_max(col).as_py()
    c_min = int(mm["min"]) if mm["min"] is not None else None
    c_max = int(mm["max"]) if mm["max"] is not None else None
    return c_min, c_max


def inventory_summary(*, use_cache: bool = True) -> dict:
    """Scan ``history_dir()`` and ``ws_dir()`` for a fast storage inventory (never raises on missing dirs).

    Uses Parquet row-group ``ts_ms`` statistics (falling back to ``pyarrow.compute.min_max`` only when stats are
    missing) and caches the result for ``_INVENTORY_CACHE_TTL_S`` seconds when ``use_cache=True``.
    """
    global _inventory_cache_ts, _inventory_cache_val
    if use_cache:
        now = time.monotonic()
        with _inventory_cache_lock:
            if _inventory_cache_val is not None and (now - _inventory_cache_ts) < _INVENTORY_CACHE_TTL_S:
                return copy.deepcopy(_inventory_cache_val)

    h_root = history_dir()
    w_root = ws_dir()
    hist_out: dict[str, dict] = {}
    all_pairs: set[str] = set()
    total_bytes = 0

    if h_root.is_dir():
        for iv_dir in sorted(p for p in h_root.iterdir() if p.is_dir()):
            iv = iv_dir.name
            n_pairs = 0
            n_bars = 0
            iv_bytes = 0
            earliest_ms: int | None = None
            latest_ms: int | None = None
            for pf in sorted(iv_dir.glob("*.parquet")):
                try:
                    iv_bytes += pf.stat().st_size
                    pf_reader = pq.ParquetFile(pf)
                    meta = pf_reader.metadata
                    n_pairs += 1
                    n_bars += int(meta.num_rows)
                    all_pairs.add(pf.stem)
                    c_min, c_max = _ts_ms_min_max_from_parquet(pf, pf_reader)
                    if c_min is not None:
                        earliest_ms = c_min if earliest_ms is None else min(earliest_ms, c_min)
                    if c_max is not None:
                        latest_ms = c_max if latest_ms is None else max(latest_ms, c_max)
                except Exception as e:
                    log.warning("hl_spot inventory unreadable history parquet %s: %s", pf, e)
            total_bytes += iv_bytes
            hist_out[iv] = {
                "n_pairs": n_pairs,
                "n_bars": n_bars,
                "earliest": _ms_to_iso(earliest_ms),
                "latest": _ms_to_iso(latest_ms),
                "mb": round(iv_bytes / (1024 * 1024), 3),
            }

    ws_days: list[str] = []
    ws_files = 0
    ws_bytes = 0
    if w_root.is_dir():
        for day_dir in sorted(p for p in w_root.iterdir() if p.is_dir() and _DAY_DIR_RE.match(p.name)):
            pfs = sorted(day_dir.glob("*.parquet"))
            if not pfs:
                continue
            ws_days.append(day_dir.name)
            ws_files += len(pfs)
            for pf in pfs:
                try:
                    ws_bytes += pf.stat().st_size
                except OSError as e:
                    log.warning("hl_spot inventory stat failed for %s: %s", pf, e)
    total_bytes += ws_bytes

    result = {
        "history": hist_out,
        "ws": {
            "n_days": len(ws_days),
            "earliest_day": ws_days[0] if ws_days else None,
            "latest_day": ws_days[-1] if ws_days else None,
            "n_files": ws_files,
            "mb": round(ws_bytes / (1024 * 1024), 3),
        },
        "total_mb": round(total_bytes / (1024 * 1024), 3),
        "pairs": sorted(all_pairs),
    }
    if use_cache:
        with _inventory_cache_lock:
            _inventory_cache_ts = time.monotonic()
            _inventory_cache_val = copy.deepcopy(result)
    return result
