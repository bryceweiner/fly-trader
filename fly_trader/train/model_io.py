"""Model files that cannot run code when they load.

A pickle (``joblib.load``, ``torch.load(weights_only=False)``) executes whatever its author put in it, and model
releases install without a human step (ops/release.py). So every model the engine loads goes through here:

* fly checkpoints and plastic banks: ``torch.load(weights_only=True)`` -- tensors, numbers, strings, lists and dicts
  only; anything else refuses to load. ``torch_save`` re-reads what it wrote the same way, so a checkpoint that would
  not load safely is caught where it is made, not on the server.
* selectors: skops (``.skops``), whose loader builds only the types listed in ``TRUSTED_SELECTOR_TYPES`` (plus the
  scikit-learn / numpy types skops itself trusts). Older ``.joblib`` selectors are refused; ``fly-trader models
  convert`` rewrites this machine's own ones once.
"""
from __future__ import annotations

import errno
import hashlib
import hmac
import io
import os
import stat
import tempfile
from pathlib import Path

TRUSTED_SELECTOR_TYPES = [
    "fly_trader.train.scaling.RobustScaler",
    "fly_trader.train.selector.SelectorModel",
    "fly_trader.kalshi.selector.KalshiSelectorModel",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]
# what a release's models/ may hold (connectome .npz loads with allow_pickle=False, wallet skill is parquet, geometry
# is raw floats + JSON); TABLE and current.txt are plain text
SAFE_SUFFIXES = {".pt", ".skops", ".npz", ".json", ".bin", ".parquet", ".txt", ".sha256", ""}


class UnsafeModel(RuntimeError):
    pass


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


def _fsync_file(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _extract_rel_parts(p: Path, allow_root: Path) -> tuple[Path, tuple[str, ...]]:
    """Lexically verify ``p`` is contained within ``allow_root`` WITHOUT resolving any component below ``allow_root``.

    Handles OS root-level aliases (e.g. macOS ``/tmp -> /private/tmp``) above ``allow_root`` while leaving every
    component below ``allow_root`` completely unresolved so the ``O_NOFOLLOW`` ``dir_fd`` walk can reject intermediate
    and leaf symlinks atomically.
    """
    raw_str = str(p)
    if not raw_str or "\x00" in raw_str:
        raise UnsafeModel(f"{p!r}: invalid model path")
    raw_root = Path(allow_root)
    root_res = raw_root.resolve(strict=False)
    raw_root_abs = Path(os.path.abspath(str(raw_root)))
    p_in = p if p.is_absolute() else (Path.cwd() / p)

    rel: Path | None = None
    if p_in.is_relative_to(root_res):
        rel = p_in.relative_to(root_res)
    elif p_in.is_relative_to(raw_root_abs):
        rel = p_in.relative_to(raw_root_abs)
    elif (
        os.name == "posix"
        and len(p_in.parts) >= 2
        and p_in.parts[0] == "/"
        and p_in.parts[1] in ("tmp", "var", "etc")
        and Path("/", p_in.parts[1]).is_symlink()
    ):
        p_alias = Path(Path("/", p_in.parts[1]).resolve(strict=False), *p_in.parts[2:])
        if p_alias.is_relative_to(root_res):
            rel = p_alias.relative_to(root_res)

    if rel is None:
        raise UnsafeModel(f"{p}: escapes allowed root {root_res}")
    if ".." in rel.parts:
        raise UnsafeModel(f"{p}: parent traversal escapes allowed root {root_res}")
    parts = tuple(part for part in rel.parts if part not in ("", "."))
    if not parts:
        raise UnsafeModel(f"{p}: model path is a directory, not a regular file")
    return root_res, parts


def _open_contained_fd(p: Path, allow_root: Path | None) -> tuple[int, Path]:
    """Open ``p`` strictly via a step-by-step ``O_NOFOLLOW`` ``dir_fd`` walk from ``allow_root`` (zero TOCTOU).

    Rejects ANY symlink component — intermediate directory OR leaf — and enforces regular-file ``S_ISREG`` on the
    opened descriptor.
    """
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if allow_root is None:
        if p.is_symlink():
            raise UnsafeModel(f"{p.name}: refusing to load symlink")
        try:
            fd = os.open(p, os.O_RDONLY | nofollow)
        except OSError as e:
            if e.errno == errno.ELOOP:
                raise UnsafeModel(f"{p.name}: refusing to load symlink") from e
            if e.errno == errno.ENOENT:
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(p)) from e
            raise UnsafeModel(f"{p.name}: cannot safely open model file: {e}") from e
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise UnsafeModel(f"{p.name}: model path is not a regular file")
        except Exception:
            os.close(fd)
            raise
        return fd, p.resolve(strict=False)

    root_res, parts = _extract_rel_parts(p, Path(allow_root))
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        dfd = os.open(root_res, dir_flags)
    except FileNotFoundError:
        raise
    except OSError as e:
        raise UnsafeModel(f"{root_res}: cannot open allowed root directory: {e}") from e

    cur = root_res
    try:
        for part in parts[:-1]:
            cur = cur / part
            try:
                next_dfd = os.open(part, os.O_RDONLY | nofollow, dir_fd=dfd)
            except OSError as e:
                if e.errno == errno.ELOOP:
                    raise UnsafeModel(f"{cur}: symlink inside allowed root {root_res} is forbidden") from e
                if e.errno == errno.ENOENT:
                    raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(cur)) from e
                raise UnsafeModel(f"{cur}: cannot safely traverse directory under {root_res}: {e}") from e
            os.close(dfd)
            dfd = next_dfd
            st_d = os.fstat(dfd)
            if not stat.S_ISDIR(st_d.st_mode):
                raise UnsafeModel(f"{cur}: intermediate path component is not a directory")

        leaf = parts[-1]
        cur = cur / leaf
        try:
            fd = os.open(leaf, os.O_RDONLY | nofollow, dir_fd=dfd)
        except OSError as e:
            if e.errno == errno.ELOOP:
                raise UnsafeModel(f"{p.name}: refusing to load symlink") from e
            if e.errno == errno.ENOENT:
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(cur)) from e
            raise UnsafeModel(f"{p.name}: cannot safely open model file: {e}") from e
    finally:
        os.close(dfd)

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise UnsafeModel(f"{p.name}: model path is not a regular file")
    except Exception:
        os.close(fd)
        raise
    return fd, cur


def _verify_containment(p: Path, allow_root: Path | None) -> Path:
    fd, target = _open_contained_fd(Path(p), allow_root)
    os.close(fd)
    return target


def _read_verified_bytes_and_sha(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    allow_root: Path | str | None = None,
) -> tuple[Path, bytes, str]:
    p = Path(path)
    fd, target = _open_contained_fd(p, Path(allow_root) if allow_root is not None else None)
    try:
        chunks: list[bytes] = []
        while True:
            buf = os.read(fd, 1 << 20)
            if not buf:
                break
            chunks.append(buf)
        data = b"".join(chunks)
    finally:
        os.close(fd)
    actual = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None:
        exp = expected_sha256.strip().lower() if isinstance(expected_sha256, str) else ""
        if len(exp) != 64 or any(ch not in "0123456789abcdef" for ch in exp):
            raise UnsafeModel(f"{p.name}: invalid expected_sha256")
        if not hmac.compare_digest(actual, exp):
            raise UnsafeModel(f"{p.name}: sha256 mismatch (expected {exp[:12]}..., got {actual[:12]}...)")
    return target, data, actual


def load_verified_bytes(
    path: str | Path,
    *,
    allow_root: Path | str,
    expected_sha256: str | None = None,
) -> tuple[bytes, str]:
    """Open ``path`` exclusively via step-by-step ``O_NOFOLLOW`` ``dir_fd`` traversal under ``allow_root``, read raw
    bytes directly from the open fd (zero TOCTOU), verify ``expected_sha256`` if provided, and return ``(raw_bytes, sha256)``."""
    if allow_root is None:
        raise UnsafeModel("load_verified_bytes requires an explicit allow_root")
    _, data, actual = _read_verified_bytes_and_sha(path, expected_sha256=expected_sha256, allow_root=allow_root)
    return data, actual


def load_npz_bytes(raw: bytes, *, name: str = "<npz>") -> dict:
    """Safely load every array in a ``.npz`` archive strictly from ``raw`` with ``allow_pickle=False``."""
    import numpy as np
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            if not hasattr(z, "files"):
                raise UnsafeModel(f"{name}: expected .npz archive, got non-archive numpy payload")
            out = {}
            for k in z.files:
                arr = z[k]
                if arr.dtype == object or arr.dtype.hasobject:
                    raise UnsafeModel(f"{name}: .npz member {k!r} contains disallowed object/pickle dtype")
                out[k] = arr
            return out
    except UnsafeModel:
        raise
    except Exception as e:
        raise UnsafeModel(f"{name}: .npz archive failed safe allow_pickle=False load: {e}") from e


def _read_verified_bytes(path: str | Path, *, expected_sha256: str | None = None, allow_root: Path | None = None) -> tuple[Path, bytes]:
    target, data, _ = _read_verified_bytes_and_sha(path, expected_sha256=expected_sha256, allow_root=allow_root)
    return target, data


def torch_load(path: str | Path, *, map_location: str = "cpu", expected_sha256: str | None = None, allow_root: Path | None = None):
    import torch
    _, data = _read_verified_bytes(path, expected_sha256=expected_sha256, allow_root=allow_root)
    return torch.load(io.BytesIO(data), map_location=map_location, weights_only=True)


def torch_save(obj, path: str | Path) -> None:
    import torch
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=p.suffix or ".pt")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        torch.save(obj, tmp)
        try:
            torch_load(tmp, map_location="cpu")
        except Exception as e:
            raise UnsafeModel(f"{p.name} would not load with weights_only=True (a non-tensor, non-primitive value?): {e}") from e
        _fsync_file(tmp)
        os.replace(tmp, p)
        _fsync_dir(p.parent)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def save_selector(m, path: str | Path) -> None:
    import skops.io as sio
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=p.suffix or ".skops")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        sio.dump(m, tmp)
        untrusted = set(sio.get_untrusted_types(file=tmp)) - set(TRUSTED_SELECTOR_TYPES)
        if untrusted:
            raise UnsafeModel(f"selector holds types outside TRUSTED_SELECTOR_TYPES: {sorted(untrusted)}")
        _fsync_file(tmp)
        os.replace(tmp, p)
        _fsync_dir(p.parent)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def load_selector(path: str | Path, *, expected_sha256: str | None = None, allow_root: Path | None = None):
    import skops.io as sio
    p = Path(path)
    if p.suffix != ".skops":
        raise UnsafeModel(f"{p.name}: only .skops selectors load (a pickle can run code); run `fly-trader models convert`")
    _, data = _read_verified_bytes(p, expected_sha256=expected_sha256, allow_root=allow_root)
    untrusted = set(sio.get_untrusted_types(data=data)) - set(TRUSTED_SELECTOR_TYPES)
    if untrusted:
        raise UnsafeModel(f"{p.name}: selector holds untrusted types {sorted(untrusted)}")
    return sio.load(io.BytesIO(data), trusted=TRUSTED_SELECTOR_TYPES)


def check_file(path: str | Path, *, expected_sha256: str | None = None, allow_root: Path | None = None) -> None:
    """Raise UnsafeModel unless ``path`` is a model file that loads without running code (ops/release.apply_release)."""
    p = Path(path)
    if p.suffix not in SAFE_SUFFIXES:
        raise UnsafeModel(f"{p.name}: {p.suffix} files are not accepted in a release (pickle formats can run code)")
    if p.suffix == ".pt":
        try:
            torch_load(p, map_location="cpu", expected_sha256=expected_sha256, allow_root=allow_root)
        except UnsafeModel:
            raise
        except Exception as e:
            raise UnsafeModel(f"{p.name} does not load with weights_only=True: {e}") from e
    elif p.suffix == ".skops":
        import skops.io as sio
        _, data = _read_verified_bytes(p, expected_sha256=expected_sha256, allow_root=allow_root)
        untrusted = set(sio.get_untrusted_types(data=data)) - set(TRUSTED_SELECTOR_TYPES)
        if untrusted:
            raise UnsafeModel(f"{p.name} holds untrusted types {sorted(untrusted)}")
    elif p.suffix == ".npz":
        _, data = _read_verified_bytes(p, expected_sha256=expected_sha256, allow_root=allow_root)
        load_npz_bytes(data, name=p.name)
    elif expected_sha256 is not None or allow_root is not None:
        _read_verified_bytes(p, expected_sha256=expected_sha256, allow_root=allow_root)


def convert_legacy(expected_sha256: str | dict | None = None, *, allow_root: Path | None = None) -> list[dict]:
    """Rewrite this machine's own ``.joblib`` selector snapshots as ``.skops`` (path and sha256 updated in place, ids
    kept so pins still hold). Hard-gated: requires explicit ``expected_sha256`` (single hex digest or mapping of
    snapshot id / path -> hex digest) and containment within ``allow_root`` (defaults to ``config.BRAIN_DIR``)."""
    import joblib
    from .. import config
    from ..db.connection import transaction
    if expected_sha256 is None:
        raise UnsafeModel("convert_legacy requires explicit expected_sha256 before unpickling any legacy .joblib file")
    root = Path(allow_root) if allow_root is not None else config.BRAIN_DIR
    done = []
    with transaction() as conn:
        rows = conn.execute("SELECT id, path FROM brain_snapshots WHERE kind = 'selector' AND path LIKE '%%.joblib'").fetchall()
        if isinstance(expected_sha256, str) and len([r for r in rows if Path(r["path"]).exists()]) > 1:
            raise UnsafeModel("convert_legacy requires a dict mapping snapshot id/path -> sha256 when multiple legacy files exist")
        for r in rows:
            src = Path(r["path"])
            if not src.exists():
                continue
            if isinstance(expected_sha256, dict):
                want = expected_sha256.get(int(r["id"])) or expected_sha256.get(str(r["id"])) or expected_sha256.get(str(src))
            else:
                want = expected_sha256
            if not want:
                raise UnsafeModel(f"convert_legacy missing expected_sha256 for snapshot #{r['id']} ({src})")
            _, raw = _read_verified_bytes(src, expected_sha256=want, allow_root=root)
            dst = src.with_suffix(".skops")
            save_selector(joblib.load(io.BytesIO(raw)), dst)
            sha = hashlib.sha256(dst.read_bytes()).hexdigest()
            conn.execute("UPDATE brain_snapshots SET path = %s, sha256 = %s WHERE id = %s", (str(dst), sha, r["id"]))
            done.append({"id": int(r["id"]), "path": str(dst), "sha256": sha})
    return done
