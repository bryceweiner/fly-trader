"""The stream relay's client: PumpAPI's events, filtered and trimmed by stream_relay/relay.py on a server near PumpAPI,
over one compressed connection that resumes where it left off (nothing lost within the relay's ring).

With ``SOL_FEED=relay`` it is the minutes' clock (ingest/pumpstream.Aggregator.flush_bound: the relay's watermark as of
the events it has sent, ``grace_s`` back, as PumpAPI's own stream) and this machine's own PumpAPI connection is its
backup; each transaction is taken once (``Aggregator.ingest_from``). ``check`` connects without switching anything and
reports what arrives (``fly-trader relay-check``)."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import ssl
import time
import urllib.parse
from collections import Counter

import certifi
import orjson
import websockets

from .. import config

log = logging.getLogger(__name__)
GRACE_S = 2.0                # the events carry PumpAPI's stamps (its receive times): the grace of its own stream (pumpstream.FLUSH_GRACE_S)
STALE_S = 5.0                # the relay heartbeats every second: silence this long means it is down
MAX_MSG_BYTES = 8_000_000


def _validate_relay_url(url: str) -> None:
    p = urllib.parse.urlparse(url)
    if p.scheme == "wss":
        return
    if p.scheme == "ws" and (p.hostname or "").lower() in ("localhost", "127.0.0.1", "::1"):
        return
    raise ValueError(f"refusing insecure stream relay URL {url!r}: wss:// required except loopback")


def _nonneg_int(v) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


class RelayFeed:
    source = "relay"
    grace_s = GRACE_S

    def __init__(self, emit):
        self.emit = emit
        self.next_seq: int | None = None                    # the next event wanted: a reconnect resumes there
        self.wm = 0.0; self.last_msg = 0.0; self.connected = False; self.upstream_up = False
        self.pending: Counter = Counter()                   # nothing arrives later than its batch: no minute waits on the relay
        self.stats = Counter()

    def up(self, now: float | None = None) -> bool:
        if not (self.connected and self.upstream_up) or self.last_msg <= 0.0:
            return False
        now_m = time.monotonic() if (now is None or now >= 1_000_000_000.0) else now
        return now_m - self.last_msg < STALE_S

    def on_message(self, m: dict) -> None:
        if not isinstance(m, dict):
            self.stats["bad_msgs"] += 1
            log.warning("stream relay: ignoring non-dict message (%s)", type(m).__name__)
            return
        self.last_msg = time.monotonic()
        if "gap" in m:                                      # the relay's ring no longer holds what this client missed
            g = m["gap"]
            if not isinstance(g, (list, tuple)) or len(g) != 2:
                self.stats["bad_msgs"] += 1
                return
            a, b = _nonneg_int(g[0]), _nonneg_int(g[1])
            if a is None or b is None or b < a:
                self.stats["bad_msgs"] += 1
                return
            if self.next_seq is not None and b < self.next_seq:
                self.stats["stale_batches"] += 1
                return
            self.stats["gaps"] += 1; self.stats["lost"] += max(0, b - a); self.next_seq = b
            log.warning("stream relay: %d events lost while disconnected (beyond its buffer)", b - a)
            return
        if "hello" in m:
            h = m["hello"]
            nxt = _nonneg_int(h.get("next")) if isinstance(h, dict) else None
            if nxt is None:
                self.stats["bad_msgs"] += 1
                return
            self.next_seq = nxt
            return
        frm = _nonneg_int(m.get("from"))
        evs = m.get("events") if m.get("events") is not None else []
        if frm is None or not isinstance(evs, list):
            self.stats["bad_msgs"] += 1
            return
        if self.next_seq is not None:
            if frm < self.next_seq:
                skip = self.next_seq - frm
                if skip >= len(evs):
                    self.stats["stale_batches"] += 1
                    return
                log.warning("stream relay: overlapping batch from %d, expected %d (skipping %d)", frm, self.next_seq, skip)
                evs = evs[skip:]
                frm = self.next_seq
            elif frm > self.next_seq:
                self.stats["gaps"] += 1
                self.stats["lost"] += frm - self.next_seq
                log.warning("stream relay: batch from %s, expected %s", frm, self.next_seq)
        for i, ev in enumerate(evs):
            seq_after = frm + i + 1
            if not isinstance(ev, dict):
                self.stats["bad_events"] += 1
                self.next_seq = max(self.next_seq or 0, seq_after)
                log.warning("stream relay: skipping non-dict event at seq %d (%s)", frm + i, type(ev).__name__)
                continue
            try:
                self.emit([ev], self.source)
                self.stats["events"] += 1
            except Exception as e:
                self.stats["emit_errors"] += 1
                log.warning("stream relay: skipping poison event at seq %d (%s: %s)", frm + i, type(e).__name__, str(e)[:200])
            self.next_seq = max(self.next_seq or 0, seq_after)
        self.next_seq = max(self.next_seq or 0, frm + len(evs))
        try:
            wm = float(m.get("wm") or 0.0)
        except (TypeError, ValueError):
            wm = 0.0
        if math.isfinite(wm):
            self.wm = max(self.wm, wm)
        self.upstream_up = bool(m.get("up"))

    async def run(self, stop) -> None:
        if not (config.STREAM_RELAY_URL and config.STREAM_RELAY_TOKEN):
            log.error("SOL_FEED=relay needs STREAM_RELAY_URL and STREAM_RELAY_TOKEN (stream_relay/README.md): PumpAPI's stream alone meanwhile")
            return
        try:
            _validate_relay_url(config.STREAM_RELAY_URL)
        except ValueError as e:
            log.error("stream relay refused: %s", e)
            return
        tls = ssl.create_default_context(cafile=config.STREAM_RELAY_CA_FILE or certifi.where()) if config.STREAM_RELAY_URL.startswith("wss://") else None
        backoff = 0.5
        while not (stop is not None and stop.is_set()):
            try:
                async with websockets.connect(config.STREAM_RELAY_URL, ssl=tls, additional_headers={"Authorization": f"Bearer {config.STREAM_RELAY_TOKEN}"},
                                              compression="deflate", max_size=MAX_MSG_BYTES, ping_interval=10, ping_timeout=10, open_timeout=10) as ws:
                    await ws.send(json.dumps({"resume": self.next_seq}))
                    self.connected = True; backoff = 0.5
                    log.info("stream relay connected (resuming at %s)", self.next_seq)
                    while not (stop is not None and stop.is_set()):
                        self.on_message(orjson.loads(await asyncio.wait_for(ws.recv(), timeout=STALE_S * 2)))
            except Exception as e:
                self.stats["reconnects"] += 1
                log.warning("stream relay: %s; reconnecting in %.1fs", str(e)[:200], backoff)
            finally:
                self.connected = False
            if stop is not None and stop.is_set():
                break
            await asyncio.sleep(backoff); backoff = min(10.0, backoff * 2)

    def status(self) -> dict:
        return {**{k: int(v) for k, v in self.stats.items()}, "up": self.up(), "connected": self.connected, "upstream_up": self.upstream_up,
                "next_seq": self.next_seq, "watermark": self.wm,
                "msg_age_s": round(time.monotonic() - self.last_msg, 2) if self.last_msg > 0.0 else None,
                "lag_s": round(time.time() - self.wm, 2) if self.wm else None}


def check(seconds: float = 30.0) -> dict:
    """Connect to the relay for ``seconds`` without touching the live stream and report what arrived."""
    if not (config.STREAM_RELAY_URL and config.STREAM_RELAY_TOKEN):
        return {"error": "STREAM_RELAY_URL and STREAM_RELAY_TOKEN are not set in .env (stream_relay/README.md)"}
    kinds: Counter = Counter(); lags: list[float] = []
    feed = RelayFeed(lambda evs, src: kinds.update((e.get("pool"), e.get("action")) for e in evs))

    async def go():
        stop = asyncio.Event(); task = asyncio.create_task(feed.run(stop)); t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            await asyncio.sleep(1.0)
            if feed.wm:
                lags.append(time.time() - feed.wm)
        stop.set()
        await asyncio.sleep(1.5); task.cancel()

    asyncio.run(go())
    lags.sort()
    out = {"seconds": seconds, "events_per_s": round(sum(kinds.values()) / seconds, 1), "by_kind": {f"{p}/{a}": n for (p, a), n in kinds.most_common()},
           "lag_s_p50": round(lags[len(lags) // 2], 2) if lags else None, "lag_s_max": round(lags[-1], 2) if lags else None, **feed.status()}
    return out
