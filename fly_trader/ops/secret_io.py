"""Atomic, symlink-safe, mode-0600 file writes and `.env` key/value validation.

Shared by `ops/env_config.py`, `evm/smoke.py`, `rh/smoke.py`, and `kalshi/client.py` so secret
files never pass through a world-readable window, never follow symlinks, survive crashes via
`fsync()` + `os.replace()`, and serialize cross-process updates via `fcntl.flock()`.
"""
from __future__ import annotations

import contextlib
import errno
import os
import re
import tempfile
from pathlib import Path
from typing import Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")


def validate_env_kv(key: str, value: str) -> None:
    """Reject invalid `.env` variable names or values carrying CR/LF/NUL injection characters."""
    if not isinstance(key, str) or not _ENV_KEY_RE.fullmatch(key):
        raise ValueError(f"invalid env key: {key!r}")
    if not isinstance(value, str) or any(ch in value for ch in ("\r", "\n", "\x00")):
        raise ValueError(f"invalid env value for {key!r}: control character forbidden")


def _fsync_dir(directory: Path) -> None:
    if os.name != "posix":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        dfd = os.open(directory, flags)
    except OSError:
        return
    try:
        os.fsync(dfd)
    except OSError:
        pass
    finally:
        os.close(dfd)


@contextlib.contextmanager
def file_lock(lock_path: Path) -> Iterator[None]:
    """Cross-process advisory exclusive lock on a sibling `.lock` file."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(lock_path, flags, 0o600)
    try:
        if os.name == "posix":
            try:
                os.fchmod(fd, 0o600)
            except OSError:
                pass
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        if fcntl is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


def ensure_mode_0600(path: Path) -> None:
    """Restrict an existing POSIX file to owner read/write (0o600)."""
    if os.name != "posix" or not path.exists() or path.is_symlink():
        return
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def atomic_write_secret(path: Path | str, content: str | bytes, *, mode: int = 0o600,
                        fsync_dir: bool = True) -> None:
    """Write ``content`` to ``path`` atomically with mode ``0o600`` and zero world-readable window."""
    target = Path(path)
    if target.is_symlink():
        raise OSError(f"refusing to overwrite symlink: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    data = content.encode("utf-8") if isinstance(content, str) else content
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.tmp.", dir=str(target.parent))
    tmp = Path(tmp_name)
    try:
        if os.name == "posix":
            os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as f:
            fd = -1
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.replace(tmp, target)
        except OSError as e:
            if e.errno != errno.EBUSY:
                raise
            # Single-file Docker bind mounts (e.g. ./.env:/app/.env) reject rename(2) with EBUSY.
            # Fall back to an O_NOFOLLOW in-place overwrite (caller holds file_lock) with mode 0o600 + fsync.
            if target.is_symlink():
                raise OSError(f"refusing to overwrite symlink: {target}") from e
            open_flags = os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
            tfd = os.open(target, open_flags, mode)
            try:
                if os.name == "posix":
                    os.fchmod(tfd, mode)
                os.lseek(tfd, 0, os.SEEK_SET)
                view = memoryview(data)
                written = 0
                while written < len(view):
                    n = os.write(tfd, view[written:])
                    if n <= 0:
                        raise OSError("short write during EBUSY fallback")
                    written += n
                os.ftruncate(tfd, len(data))
                os.fsync(tfd)
            finally:
                os.close(tfd)
            tmp.unlink(missing_ok=True)
        if os.name == "posix":
            os.chmod(target, mode)
        if fsync_dir:
            _fsync_dir(target.parent)
    except Exception:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
