"""JSON-lines logging with a secret scrubber, safe for several workers in ONE process.

Pattern from VOC dexlp/logging_setup.py. setup(name) is idempotent: the root logger gets one stderr
handler; each worker name gets a file handler (logs/<name>.log) and an in-memory ring buffer (for
the console) that only accept records emitted from the thread named <name> (or the main thread, for
the CLI). The scrubber removes API keys and any 87-88-char base58 string (a 64-byte secret key)."""
from __future__ import annotations

import collections
import json
import logging
import logging.handlers
import os
import re
import sys
import threading
import urllib.parse
from pathlib import Path

from . import config

_B58_SECRET = re.compile(r"\b[1-9A-HJ-NP-Za-km-z]{87,88}\b")
_JSON_KEY64 = re.compile(r"\[\s*\d{1,3}(?:\s*,\s*\d{1,3}){63}\s*\]")
_URL_PASS = re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://[^:/\s]+:)[^@\s]+(@)")
_QS_SECRET = re.compile(r"([?&](?:api[-_]?key|token|auth|secret|password|passwd|pwd|key|sig)=)[^&\s\"']+", re.IGNORECASE)
_API_KEY_HDR = re.compile(r"(['\"]?x-api-key['\"]?\s*[:=]\s*['\"]?)[^'\",\s}]+", re.IGNORECASE)
_BEARER = re.compile(r"(bearer\s+)[A-Za-z0-9._\-+/=]+", re.IGNORECASE)
_KV_SECRET = re.compile(
    r"(\b(?:password|passwd|pwd|secret|token|private[-_]?key|privkey|api[-_]?key)['\"]?\s*[:=]\s*['\"]?)[^\s,'\";&}]+",
    re.IGNORECASE,
)
_CTX_HEX64 = re.compile(
    r"(\b(?:private[-_]?key|privkey|secret|seed)['\"]?\s*[:=]\s*['\"]?)(?:0x)?[0-9a-fA-F]{64}\b",
    re.IGNORECASE,
)
RING: dict[str, collections.deque] = {}
_configured: set[str] = set()
_lock = threading.Lock()
_secret_cache_lock = threading.Lock()
_secret_cache_fp: tuple[tuple[str, str | None], ...] | None = None
_secret_cache_vals: tuple[str, ...] = ()


def _secret_literals() -> tuple[str, ...]:
    global _secret_cache_fp, _secret_cache_vals
    fp = tuple((name, os.environ.get(name)) for name in config.SECRET_ENV_NAMES)
    with _secret_cache_lock:
        if fp == _secret_cache_fp:
            return _secret_cache_vals
    found: set[str] = set()
    for name, raw in fp:
        val = raw.strip() if raw is not None and raw.strip() != "" else None
        if not val:
            continue
        parts = [p.strip() for p in val.split(",")] if name.endswith("_URLS") else [val]
        for part in parts:
            if len(part) >= 8:
                found.add(part)
                found.add(urllib.parse.quote(part, safe=""))
                if part.startswith(("0x", "0X")) and len(part) == 66:
                    found.add(part[2:])
                if name == "DATABASE_URL" or "://" in part:
                    try:
                        parsed = urllib.parse.urlsplit(part)
                        if parsed.password and len(parsed.password) >= 4:
                            found.add(parsed.password)
                            found.add(urllib.parse.unquote(parsed.password))
                    except Exception:
                        pass
    vals = tuple(sorted(found, key=len, reverse=True))
    with _secret_cache_lock:
        _secret_cache_fp = fp
        _secret_cache_vals = vals
    return vals


def scrub(text: str) -> str:
    text = str(text)
    text = _URL_PASS.sub(r"\1<redacted>\2", text)
    text = _QS_SECRET.sub(r"\1<redacted>", text)
    text = _API_KEY_HDR.sub(r"\1<redacted>", text)
    text = _BEARER.sub(r"\1<redacted>", text)
    text = _CTX_HEX64.sub(r"\1<redacted>", text)
    text = _KV_SECRET.sub(r"\1<redacted>", text)
    text = _JSON_KEY64.sub("<secret>", text)
    text = _B58_SECRET.sub("<secret>", text)
    for part in _secret_literals():
        if part in text:
            text = text.replace(part, "<redacted>")
    return text


class _ScrubFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "_fly_scrubbed", False):
            return True
        try:
            msg = record.getMessage()
        except Exception:
            msg = str(record.msg)
        record.msg = scrub(msg)
        record.args = ()
        record._fly_scrubbed = True
        return True


class _ThreadFilter(logging.Filter):
    """Keep records from the worker thread and its helper threads (``<name>-*``); accept MainThread only when the worker itself
    runs in the main thread (CLI use), never the console's web server or its request threads."""

    def __init__(self, name: str):
        super().__init__()
        self.name = name
        import threading as _t
        self.main_ok = _t.current_thread() is _t.main_thread()

    def filter(self, record: logging.LogRecord) -> bool:
        tn = record.threadName or ""
        return tn == self.name or tn.startswith(self.name + "-") or (self.main_ok and tn == "MainThread")


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"), "level": record.levelname,
                   "logger": record.name, "thread": record.threadName, "msg": record.getMessage()}
        if record.exc_info:
            payload["exc"] = scrub(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


class _RingHandler(logging.Handler):
    def __init__(self, name: str):
        super().__init__()
        RING.setdefault(name, collections.deque(maxlen=500))
        self.buf = RING[name]

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.buf.append(self.format(record))
        except Exception:
            pass


def setup(name: str, level: int = logging.INFO, to_file: bool = True) -> logging.Logger:
    with _lock:
        root = logging.getLogger()
        root.setLevel(level)
        fmt = _JsonFormatter()
        if "_root" not in _configured:
            sh = logging.StreamHandler(sys.stderr)
            sh.setFormatter(fmt)
            sh.addFilter(_ScrubFilter())
            root.addHandler(sh)
            logging.getLogger("httpx").setLevel(logging.WARNING)
            logging.getLogger("websockets").setLevel(logging.WARNING)
            logging.getLogger("watchdog").setLevel(logging.WARNING)
            _configured.add("_root")
        if name not in _configured:
            tf = _ThreadFilter(name)
            if to_file:
                config.LOG_DIR.mkdir(parents=True, exist_ok=True)
                log_path = Path(config.LOG_DIR) / f"{name}.log"
                if os.name == "posix" and not log_path.exists():
                    fd = os.open(log_path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
                    os.close(fd)
                fh = logging.handlers.RotatingFileHandler(log_path, maxBytes=50_000_000, backupCount=5)
                if os.name == "posix" and not log_path.is_symlink():
                    try:
                        os.chmod(log_path, 0o600)
                    except OSError:
                        pass
                fh.setFormatter(fmt)
                fh.addFilter(_ScrubFilter())
                fh.addFilter(tf)
                root.addHandler(fh)
            rh = _RingHandler(name)
            rh.setFormatter(fmt)
            rh.addFilter(_ScrubFilter())
            rh.addFilter(tf)
            root.addHandler(rh)
            _configured.add(name)
    return logging.getLogger(name)


def tail(name: str, n: int = 60) -> str:
    return "\n".join(list(RING.get(name, []))[-n:])
