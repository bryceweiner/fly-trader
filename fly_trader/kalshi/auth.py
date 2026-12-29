"""Shared Kalshi RSA-PSS request & WebSocket authentication helper.

Centralises path canonicalisation (always stripping query strings via ``urllib.parse.urlsplit``),
private-key loading (``.expanduser()``, ``O_NOFOLLOW`` symlink rejection across leaf and intermediate
directories, strict POSIX ``0600``/``0400`` permission enforcement via ``os.fstat(fd)``, and caching per
``(resolved_path, mtime_ns, size)``), and RSA-PSS-SHA256 signing for both REST and WebSocket transports.
"""
from __future__ import annotations

import base64
import errno
import os
import stat
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from ..train import model_io

_OS_ROOT_ALIASES = frozenset({"/tmp", "/var", "/etc"})
_CACHE_LOCK = threading.Lock()
_KEY_CACHE: dict[tuple[str, int, int], tuple[rsa.RSAPrivateKey, str]] = {}


def clear_key_cache() -> None:
    """Clear the cached RSA private keys (useful in tests and after key rotation)."""
    with _CACHE_LOCK:
        _KEY_CACHE.clear()


def canonical_sign_path(url_or_path: str) -> str:
    """Extract the canonical URL path for Kalshi RSA-PSS signing, always stripping query strings & fragments."""
    if not isinstance(url_or_path, str):
        raise ValueError(f"url_or_path must be str, got {type(url_or_path).__name__}")
    raw = url_or_path.strip()
    if not raw or any(ch in raw for ch in ("\r", "\n", "\x00")):
        raise ValueError("invalid url_or_path for Kalshi signing")
    path = urlsplit(raw).path
    if not path:
        raise ValueError(f"cannot extract signing path from {url_or_path!r}")
    if not path.startswith("/"):
        path = "/" + path
    return path


def _open_pem_fd(pem_path: str | Path, *, allow_root: str | Path | None = None) -> tuple[int, Path]:
    """Open ``pem_path`` strictly via ``O_NOFOLLOW`` ``dir_fd`` traversal without following symlinks."""
    if not pem_path or (isinstance(pem_path, str) and not pem_path.strip()):
        raise ValueError("KALSHI_PRIVATE_KEY_PATH is empty")
    raw_str = str(pem_path)
    if "\x00" in raw_str:
        raise ValueError("invalid private key path")
    p = Path(pem_path).expanduser()
    if allow_root is not None:
        try:
            return model_io._open_contained_fd(p, Path(allow_root).expanduser())
        except model_io.UnsafeModel as e:
            raise ValueError(str(e)) from e

    p_abs = p if p.is_absolute() else (Path.cwd() / p)
    if ".." in p_abs.parts:
        raise ValueError(f"private key path {pem_path} must not contain '..' traversal")
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    parts = p_abs.parts
    if not parts:
        raise ValueError(f"invalid private key path {pem_path}")

    root_anchor = Path(parts[0])
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    dfd = os.open(root_anchor, dir_flags)
    cur = root_anchor
    try:
        for idx, part in enumerate(parts[1:-1], start=1):
            cur = cur / part
            try:
                next_dfd = os.open(part, os.O_RDONLY | nofollow, dir_fd=dfd)
            except OSError as e:
                if e.errno == errno.ELOOP:
                    if os.name == "posix" and idx == 1 and str(cur) in _OS_ROOT_ALIASES:
                        alias_target = cur.resolve(strict=True)
                        next_dfd = os.open(alias_target, dir_flags)
                        cur = alias_target
                    else:
                        raise ValueError(f"refusing to traverse symlink {cur} for Kalshi private key") from e
                elif e.errno == errno.ENOENT:
                    raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(cur)) from e
                else:
                    raise
            os.close(dfd)
            dfd = next_dfd
            st_d = os.fstat(dfd)
            if not stat.S_ISDIR(st_d.st_mode):
                raise ValueError(f"{cur}: intermediate private key path component is not a directory")

        leaf = parts[-1]
        cur = cur / leaf
        try:
            fd = os.open(leaf, os.O_RDONLY | nofollow, dir_fd=dfd)
        except OSError as e:
            if e.errno == errno.ELOOP:
                raise ValueError(f"refusing to load symlink Kalshi private key {p}") from e
            if e.errno == errno.ENOENT:
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(cur)) from e
            raise
    finally:
        os.close(dfd)
    return fd, cur


def _load_key_pair(pem_path: str | Path, *, allow_root: str | Path | None = None) -> tuple[rsa.RSAPrivateKey, str]:
    fd, resolved = _open_pem_fd(pem_path, allow_root=allow_root)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Kalshi private key {pem_path} is not a regular file")
        if os.name == "posix" and (st.st_mode & 0o077) != 0:
            raise PermissionError(
                f"Kalshi private key {resolved} has insecure mode {oct(stat.S_IMODE(st.st_mode))}; "
                "require 0600 or 0400 (no group/world permissions)"
            )
        cache_key = (str(resolved), int(st.st_mtime_ns), int(st.st_size))
        with _CACHE_LOCK:
            cached = _KEY_CACHE.get(cache_key)
        if cached is not None:
            return cached
        chunks: list[bytes] = []
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            chunks.append(buf)
        raw = b"".join(chunks)
    finally:
        os.close(fd)

    if not raw.strip():
        raise ValueError(f"Kalshi private key {resolved} is empty")
    key = serialization.load_pem_private_key(raw, password=None)
    if not isinstance(key, rsa.RSAPrivateKey):
        raise ValueError(f"Kalshi private key {resolved} must be an RSA private key")
    pem_text = raw.decode("utf-8")
    with _CACHE_LOCK:
        # Evict stale versions of the same resolved path before storing the new entry.
        for k in [k for k in _KEY_CACHE if k[0] == cache_key[0] and k != cache_key]:
            _KEY_CACHE.pop(k, None)
        _KEY_CACHE[cache_key] = (key, pem_text)
    return key, pem_text


def load_private_key(pem_path: str | Path, *, allow_root: str | Path | None = None) -> rsa.RSAPrivateKey:
    """Securely load and cache the Kalshi RSA private key from ``pem_path``."""
    key, _ = _load_key_pair(pem_path, allow_root=allow_root)
    return key


def load_private_key_pem(pem_path: str | Path, *, allow_root: str | Path | None = None) -> str:
    """Securely validate, load, and cache the Kalshi RSA private key PEM text from ``pem_path``."""
    _, pem_text = _load_key_pair(pem_path, allow_root=allow_root)
    return pem_text


def sign_headers(
    key_id: str,
    pem_path: str | Path,
    method: str,
    url_or_path: str,
    ts_ms: int | None = None,
    *,
    allow_root: str | Path | None = None,
) -> dict[str, str]:
    """Build Kalshi RSA-PSS authentication headers using the canonical query-stripped signing path."""
    if not key_id or not str(key_id).strip():
        raise ValueError("KALSHI_API_KEY_ID is empty")
    meth = str(method or "").strip().upper()
    if not meth:
        raise ValueError("HTTP method is required for Kalshi signing")
    path = canonical_sign_path(url_or_path)
    key = load_private_key(pem_path, allow_root=allow_root)
    ts = int(time.time() * 1000) if ts_ms is None else int(ts_ms)
    ts_str = str(ts)
    message = f"{ts_str}{meth}{path}".encode("utf-8")
    sig = key.sign(
        message,
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=padding.PSS.DIGEST_LENGTH,
        ),
        hashes.SHA256(),
    )
    return {
        "KALSHI-ACCESS-KEY": str(key_id).strip(),
        "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode("ascii"),
        "KALSHI-ACCESS-TIMESTAMP": ts_str,
    }
