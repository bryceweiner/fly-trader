"""Hyperliquid Spot universe sync, dynamic ``spotMetaAndAssetCtxs`` parsing, and L2 snapshot persistence.

Critical wire detail verified against live ``https://api.hyperliquid.xyz/info``:
  - ``meta["universe"]`` contains ~363 spot pairs where ``u["name"]`` is the exact wire coin
    (e.g. ``"PURR/USDC"`` or ``"@107"`` for ``HYPE/USDC``).
  - ``ctxs`` can contain *more* entries than ``meta["universe"]`` and shifts positionally (e.g. live index 71:
    ``universe[71]["name"] == "@72"`` while ``ctxs[71]["coin"] == "@71"``). Always join ``ctxs`` by ``coin`` name
    when present, and fall back to positional matching ONLY when ``coin`` is absent from a ctx dict.
"""
from __future__ import annotations

import logging
import math
import threading
import time
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timezone

import httpx

from .. import config
from ..db.connection import transaction
from ..hl.venue import (
    _f,
    _post_json,
    format_price,
    format_price_wire,
    format_size,
    format_size_wire,
    lob_metrics,
)

log = logging.getLogger(__name__)

_DEFAULT_L2_PACE_S = 0.08
_DEFAULT_L2_SAR_USD = 2_500.0
_PRUNE_INTERVAL_S = 3600.0
_prune_lock = threading.Lock()
_last_prune_mono = 0.0


def round_spot_size(qty: float, sz_decimals: int, *, reduce_only: bool = False) -> float:
    """Quantize a Hyperliquid Spot base quantity cleanly to ``sz_decimals`` via exact Decimal (ROUND_DOWN on open)."""
    return format_size(qty, int(sz_decimals), reduce_only=reduce_only)


def round_spot_price(px: float, sz_decimals: int, *, rounding: str = "nearest") -> float:
    """Quantize a Hyperliquid Spot price under the 5-sig-fig and ``8 - sz_decimals`` rule."""
    return format_price(px, int(sz_decimals), is_spot=True, rounding=rounding)


@dataclass
class SpotPairSpec:
    pair: str
    hl_coin: str
    spot_idx: int
    base_token: str
    quote_token: str
    sz_decimals: int
    wei_decimals: int
    mark_px: float
    mid_px: float
    prev_day_px: float
    day_ntl_vlm: float
    day_base_vlm: float
    circulating_supply: float
    spread_bps: float = float("nan")
    l2_depth_usd: float = float("nan")
    eligible: bool = False
    skip_reason: str | None = None

    def round_size(self, qty: float, *, reduce_only: bool = False) -> float:
        """Quantize base quantity to ``self.sz_decimals`` (ROUND_DOWN for risk-increasing opens)."""
        return round_spot_size(qty, self.sz_decimals, reduce_only=reduce_only)

    def format_size_wire(self, qty: float, *, reduce_only: bool = False) -> str:
        """Format quantized base quantity as a normalized Hyperliquid wire string."""
        return format_size_wire(qty, self.sz_decimals, reduce_only=reduce_only)

    def round_price(self, px: float, *, rounding: str = "nearest") -> float:
        """Quantize spot price under Hyperliquid's 5-sig-fig and ``8 - sz_decimals`` rule."""
        return round_spot_price(px, self.sz_decimals, rounding=rounding)

    def format_price_wire(self, px: float, *, rounding: str = "nearest") -> str:
        """Format quantized spot price as a normalized Hyperliquid wire string."""
        return format_price_wire(px, self.sz_decimals, is_spot=True, rounding=rounding)


def ws_url_for_api(api_url: str | None = None) -> str:
    """Derive Hyperliquid WebSocket URL from an HTTP ``/info`` URL (mainnet or testnet)."""
    raw = (api_url or config.HL_API_URL or "").strip()
    if not raw:
        return config.HL_WS_URL
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme in ("http", "https") and parsed.netloc:
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        return f"{ws_scheme}://{parsed.netloc}/ws"
    if parsed.scheme in ("ws", "wss") and parsed.netloc:
        return raw
    return config.HL_WS_URL


def _finite_or_none(val: float) -> float | None:
    return float(val) if math.isfinite(val) else None


def parse_spot_meta_and_ctxs(
    meta_ctxs,
    *,
    min_day_vol_usd: float | None = None,
    max_stream_pairs: int | None = None,
) -> dict[str, SpotPairSpec]:
    """Parse ``spotMetaAndAssetCtxs`` response into USDC-quoted ``SpotPairSpec`` objects keyed by canonical pair.

    Returns ALL active USDC-quoted pairs (for historical backfill); marks only the top ``max_stream_pairs`` pairs
    meeting ``day_ntl_vlm >= min_day_vol_usd`` with a finite positive ``mark_px`` as ``eligible=True`` for live WS.
    """
    if (
        not isinstance(meta_ctxs, (list, tuple))
        or len(meta_ctxs) != 2
        or not isinstance(meta_ctxs[0], dict)
        or not isinstance(meta_ctxs[1], list)
    ):
        raise ValueError("spotMetaAndAssetCtxs must be a 2-element [meta_dict, ctxs_list]")
    meta, ctxs = meta_ctxs
    raw_tokens = meta.get("tokens")
    raw_universe = meta.get("universe")
    if not isinstance(raw_tokens, list) or not isinstance(raw_universe, list):
        raise ValueError("spotMetaAndAssetCtxs meta must contain list fields 'tokens' and 'universe'")

    min_vol = float(config.HL_SPOT_MIN_DAY_VOL_USD if min_day_vol_usd is None else min_day_vol_usd)
    max_pairs = max(0, int(config.HL_SPOT_MAX_STREAM_PAIRS if max_stream_pairs is None else max_stream_pairs))

    tokens_by_idx: dict[int, dict] = {}
    for tok in raw_tokens:
        if isinstance(tok, dict) and "index" in tok:
            try:
                tok_idx = int(tok["index"])
            except (TypeError, ValueError, OverflowError):
                log.warning("hl_spot skipping token with invalid index: %r", tok.get("index"))
                continue
            tokens_by_idx[tok_idx] = tok

    ctx_by_coin: dict[str, dict] = {}
    for c in ctxs:
        if isinstance(c, dict):
            cn = c.get("coin")
            if isinstance(cn, str) and cn.strip():
                ctx_by_coin[cn.strip()] = c

    # Deduplicate same canonical BASE/USDC collisions by (isCanonical, day_ntl_vlm, -spot_idx).
    winners: dict[str, tuple[tuple[bool, float, int], SpotPairSpec]] = {}
    for pos, u in enumerate(raw_universe):
        if not isinstance(u, dict):
            continue
        tok_pair = u.get("tokens")
        if not isinstance(tok_pair, (list, tuple)) or len(tok_pair) < 2:
            continue
        hl_coin = str(u.get("name") or "").strip()
        if not hl_coin or "index" not in u:
            continue
        try:
            base_idx = int(tok_pair[0])
            quote_idx = int(tok_pair[1])
            spot_idx = int(u["index"])
        except (TypeError, ValueError, OverflowError):
            log.warning("hl_spot skipping %s: invalid token/spot index (%r, %r)", hl_coin, tok_pair, u.get("index"))
            continue
        base_tok = tokens_by_idx.get(base_idx)
        quote_tok = tokens_by_idx.get(quote_idx)
        if not base_tok or not quote_tok:
            log.debug("hl_spot skipping %s (spot_idx=%d): missing token metadata %s/%s", hl_coin, spot_idx, base_idx, quote_idx)
            continue
        base_name = str(base_tok.get("name") or "").strip().upper()
        quote_name = str(quote_tok.get("name") or "").strip().upper()
        if not base_name or quote_name != "USDC":
            continue

        c = ctx_by_coin.get(hl_coin)
        if c is None:
            # Positional fallback ONLY when ctx entries lack a 'coin' key; never mismatch shifted live arrays.
            if pos < len(ctxs) and isinstance(ctxs[pos], dict) and not ctxs[pos].get("coin"):
                c = ctxs[pos]
            else:
                c = {}

        mark_px = _f(c.get("markPx"))
        raw_mid = _f(c.get("midPx"))
        mid_px = raw_mid if (math.isfinite(raw_mid) and raw_mid > 0.0) else mark_px
        prev_day_px = _f(c.get("prevDayPx"))
        day_ntl_vlm = _f(c.get("dayNtlVlm"), 0.0)
        day_base_vlm = _f(c.get("dayBaseVlm"), 0.0)
        circ_supply = _f(c.get("circulatingSupply"), 0.0)
        if not math.isfinite(day_ntl_vlm) or day_ntl_vlm < 0:
            day_ntl_vlm = 0.0
        if not math.isfinite(day_base_vlm) or day_base_vlm < 0:
            day_base_vlm = 0.0
        if not math.isfinite(circ_supply) or circ_supply < 0:
            circ_supply = 0.0

        pair = f"{base_name}/USDC"
        try:
            sz_decimals = int(base_tok.get("szDecimals") or 0)
            wei_decimals = int(base_tok.get("weiDecimals") or 0)
        except (TypeError, ValueError, OverflowError):
            log.warning(
                "hl_spot skipping %s (%s): invalid szDecimals=%r / weiDecimals=%r",
                pair, hl_coin, base_tok.get("szDecimals"), base_tok.get("weiDecimals"),
            )
            continue

        spec = SpotPairSpec(
            pair=pair,
            hl_coin=hl_coin,
            spot_idx=spot_idx,
            base_token=base_name,
            quote_token="USDC",
            sz_decimals=sz_decimals,
            wei_decimals=wei_decimals,
            mark_px=mark_px,
            mid_px=mid_px,
            prev_day_px=prev_day_px,
            day_ntl_vlm=day_ntl_vlm,
            day_base_vlm=day_base_vlm,
            circulating_supply=circ_supply,
        )
        rank_key = (bool(u.get("isCanonical")), day_ntl_vlm, -spot_idx)
        prev = winners.get(pair)
        if prev is None or rank_key > prev[0]:
            if prev is not None:
                log.debug(
                    "hl_spot pair collision for %s: preferring %s (rank=%s) over %s (rank=%s)",
                    pair, spec.hl_coin, rank_key, prev[1].hl_coin, prev[0],
                )
            winners[pair] = (rank_key, spec)

    specs: dict[str, SpotPairSpec] = {p: item[1] for p, item in sorted(winners.items())}
    candidates: list[SpotPairSpec] = []
    for spec in specs.values():
        reasons: list[str] = []
        if not (math.isfinite(spec.mark_px) and spec.mark_px > 0):
            reasons.append("invalid mark_px")
        if not (math.isfinite(spec.day_ntl_vlm) and spec.day_ntl_vlm >= min_vol):
            reasons.append(f"day_ntl_vlm ${spec.day_ntl_vlm:,.0f} < ${min_vol:,.0f}")
        if reasons:
            spec.eligible = False
            spec.skip_reason = "; ".join(reasons)
        else:
            spec.eligible = False
            spec.skip_reason = None
            candidates.append(spec)

    candidates.sort(key=lambda s: (-s.day_ntl_vlm, s.pair))
    for rank, spec in enumerate(candidates):
        if rank < max_pairs:
            spec.eligible = True
            spec.skip_reason = None
        else:
            spec.eligible = False
            spec.skip_reason = f"outside top {max_pairs} by 24h volume"

    return specs


def persist_spot_universe(conn, specs: dict[str, SpotPairSpec], *, ts: datetime | None = None) -> int:
    """Persist ``SpotPairSpec`` rows into ``hl_spot_universe_snapshots``."""
    snap_ts = ts or datetime.now(timezone.utc)
    rows = 0
    for spec in specs.values():
        conn.execute(
            """INSERT INTO hl_spot_universe_snapshots (
                ts, pair, hl_coin, spot_idx, base_token, quote_token,
                sz_decimals, wei_decimals, mark_px, mid_px, prev_day_px,
                day_ntl_vlm, day_base_vlm, circulating_supply,
                spread_bps, l2_depth_usd, eligible, skip_reason
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (
                snap_ts,
                spec.pair,
                spec.hl_coin,
                spec.spot_idx,
                spec.base_token,
                spec.quote_token,
                spec.sz_decimals,
                spec.wei_decimals,
                _finite_or_none(spec.mark_px),
                _finite_or_none(spec.mid_px),
                _finite_or_none(spec.prev_day_px),
                _finite_or_none(spec.day_ntl_vlm),
                _finite_or_none(spec.day_base_vlm),
                _finite_or_none(spec.circulating_supply),
                _finite_or_none(spec.spread_bps),
                _finite_or_none(spec.l2_depth_usd),
                bool(spec.eligible),
                spec.skip_reason,
            ),
        )
        rows += 1
    _maybe_prune_universe_snapshots(conn)
    return rows


def _maybe_prune_universe_snapshots(conn) -> None:
    """Prune ``hl_spot_universe_snapshots`` older than 30 days at most once per ``_PRUNE_INTERVAL_S``."""
    global _last_prune_mono
    now_mono = time.monotonic()
    with _prune_lock:
        if _last_prune_mono != 0.0 and (now_mono - _last_prune_mono) < _PRUNE_INTERVAL_S:
            return
        prev_mono = _last_prune_mono
        _last_prune_mono = now_mono
    try:
        cur = conn.execute("DELETE FROM hl_spot_universe_snapshots WHERE ts < now() - interval '30 days'")
        deleted = int(cur.rowcount or 0)
        if deleted > 0:
            log.info("hl_spot pruned %d rows from hl_spot_universe_snapshots older than 30 days", deleted)
    except Exception:
        with _prune_lock:
            if _last_prune_mono == now_mono:
                _last_prune_mono = prev_mono
        raise


def sync_spot_universe(
    *,
    api_url: str | None = None,
    fetch_l2_top_n: int = 0,
    min_day_vol_usd: float | None = None,
    max_stream_pairs: int | None = None,
    persist: bool = True,
    timeout: float = 12.0,
    stop_event: threading.Event | None = None,
) -> dict[str, SpotPairSpec]:
    """Fetch ``spotMetaAndAssetCtxs`` (+ optional L2 snapshots for top eligible pairs) and optionally persist."""
    if stop_event is not None and stop_event.is_set():
        return {}
    url = api_url or config.HL_API_URL
    l2_n = max(0, int(fetch_l2_top_n or 0))
    with httpx.Client(timeout=timeout) as cli:
        try:
            raw = _post_json(
                cli,
                url,
                {"type": "spotMetaAndAssetCtxs"},
                expected_type=list,
                retries=3,
                backoff_s=0.75,
                label="spotMetaAndAssetCtxs",
                stop_event=stop_event,
            )
        except Exception:
            if stop_event is not None and stop_event.is_set():
                return {}
            raise
        specs = parse_spot_meta_and_ctxs(
            raw,
            min_day_vol_usd=min_day_vol_usd,
            max_stream_pairs=max_stream_pairs,
        )
        if l2_n > 0:
            eligible_ranked = sorted(
                (s for s in specs.values() if s.eligible),
                key=lambda s: (-s.day_ntl_vlm, s.pair),
            )[:l2_n]
            for idx, spec in enumerate(eligible_ranked):
                if stop_event is not None and stop_event.is_set():
                    break
                if idx > 0:
                    if stop_event is not None:
                        if stop_event.wait(_DEFAULT_L2_PACE_S):
                            break
                    else:
                        time.sleep(_DEFAULT_L2_PACE_S)
                if stop_event is not None and stop_event.is_set():
                    break
                try:
                    book = _post_json(
                        cli,
                        url,
                        {"type": "l2Book", "coin": spec.hl_coin},
                        expected_type=dict,
                        retries=2,
                        backoff_s=0.35,
                        label=f"spotL2Book:{spec.pair}",
                        stop_event=stop_event,
                    )
                    lvls = book.get("levels") or [[], []]
                    raw_bids = lvls[0] if len(lvls) > 0 and isinstance(lvls[0], list) else []
                    raw_asks = lvls[1] if len(lvls) > 1 and isinstance(lvls[1], list) else []
                    bids = [(_f(x.get("px"), 0.0), _f(x.get("sz"), 0.0)) for x in raw_bids if isinstance(x, dict)]
                    asks = [(_f(x.get("px"), 0.0), _f(x.get("sz"), 0.0)) for x in raw_asks if isinstance(x, dict)]
                    m = lob_metrics(bids, asks, sar_notional_usd=_DEFAULT_L2_SAR_USD)
                    spec.spread_bps = m["spread_bps"]
                    spec.l2_depth_usd = m["depth_usd"]
                    if math.isfinite(m["mid"]) and m["mid"] > 0:
                        spec.mid_px = m["mid"]
                except Exception as e:
                    if stop_event is not None and stop_event.is_set():
                        break
                    log.warning("hl_spot l2Book failed for %s (%s): %s", spec.pair, spec.hl_coin, e)

    if stop_event is not None and stop_event.is_set():
        return specs
    if persist:
        with transaction() as conn:
            persist_spot_universe(conn, specs)
    return specs
