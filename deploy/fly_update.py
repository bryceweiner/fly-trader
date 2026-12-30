#!/usr/bin/env python3
"""Fetch and verify a signed release from Hugging Face. The self-updater (fly_trader/ops/autoupdate.py) loads this file from
the installed tree and calls ``fetch`` before it installs anything; tools/publish_release.py runs ``verify`` before it
uploads. Standard library only.

``fetch`` takes one immutable commit of the HF model repo:
 1. fetch ``release.json`` + ``release.json.sig`` and verify the signature with ``ssh-keygen -Y verify``
 2. download exactly the listed paths (strict path check) into a fresh directory, verify size + sha256 of each

    fly_update.py verify <dir> <allowed_signers> [principal ...]
"""
from __future__ import annotations

import hashlib
import inspect
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

PATH_RE = re.compile(r"^(?!.*\.\.)(?!/)[A-Za-z0-9_.\-/]+\Z")
PRINCIPAL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]*\Z")
NAMESPACE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\Z")
INFRA = ("Dockerfile", "docker-compose.yml", "docker-compose.cuda.yml", "docker-compose.rocm.yml", ".dockerignore", "docker/", "deploy/")
# what models/ and seed/ may hold: nothing a loader could execute (fly_trader/train/model_io.SAFE_SUFFIXES)
MODEL_SUFFIXES = {".pt", ".skops", ".npz", ".json", ".bin", ".parquet", ".txt", ".sha256", ""}
SEED_SUFFIXES = {".json", ".sql"}
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_SIG_BYTES = 64 * 1024
MAX_SIGNERS_BYTES = 64 * 1024
MAX_API_BYTES = 1024 * 1024
MAX_CHAIN_WALK = 1000
KEY_ROTATION_PRINCIPAL = "bryce-recovery"
MIN_RELEASE_REL = "release/min_release.json"


class TransientFetchError(OSError):
    """Temporary network/HTTP error while fetching release artifacts (retry later; do not mark bad)."""


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _max_opt_int(a: int | None, b: int | None) -> int | None:
    if a is None:
        return int(b) if b is not None else None
    if b is None:
        return int(a)
    return max(int(a), int(b))


def load_min_release(root: Path | str | None = None, *, path: Path | str | None = None) -> tuple[int, int | None]:
    """Load anti-downgrade floor ``(min_seq, min_created_at)`` from ``release/min_release.json``.

    Returns ``(0, None)`` ONLY when the file is absent (e.g. synthetic unit-test temp dirs).
    Refuses symlinks, non-files, malformed JSON, or invalid/non-int values with ``SystemExit``.
    """
    if path is not None:
        p = Path(path)
    elif root is not None:
        p = Path(root) / MIN_RELEASE_REL
    else:
        return 0, None
    if not p.exists() and not p.is_symlink():
        return 0, None
    if p.is_symlink() or not p.is_file():
        raise SystemExit(f"malformed or unsafe {p}: must be a regular file")
    try:
        raw = p.read_bytes()
    except OSError as e:
        raise SystemExit(f"cannot read {p}: {e}") from e
    if len(raw) > MAX_SIG_BYTES:
        raise SystemExit(f"malformed {p}: oversized")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise SystemExit(f"malformed {p}: invalid JSON") from e
    if not isinstance(data, dict):
        raise SystemExit(f"malformed {p}: root must be a JSON object")
    min_seq = data.get("min_seq")
    if not _is_int(min_seq) or min_seq < 0:
        raise SystemExit(f"malformed {p}: min_seq must be a non-negative integer")
    min_created_at = data.get("min_created_at")
    if min_created_at is not None and (not _is_int(min_created_at) or min_created_at < 0):
        raise SystemExit(f"malformed {p}: min_created_at must be null or a non-negative integer")
    return int(min_seq), (int(min_created_at) if min_created_at is not None else None)


def http(url: str, dest: Path | None = None, timeout: int = 120, max_bytes: int | None = MAX_API_BYTES) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "fly-updater/1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if dest is None:
            if max_bytes is None:
                return r.read()
            data = r.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise SystemExit(f"response from {url} exceeds {max_bytes} bytes")
            return data
        total = 0
        try:
            with open(dest, "wb") as f:
                while True:
                    chunk_sz = (1 << 20) if max_bytes is None else min(1 << 20, max_bytes - total + 1)
                    chunk = r.read(chunk_sz)
                    if not chunk:
                        break
                    total += len(chunk)
                    if max_bytes is not None and total > max_bytes:
                        raise SystemExit(f"download from {url} exceeds {max_bytes} bytes")
                    f.write(chunk)
        except BaseException:
            if dest.exists():
                dest.unlink()
            raise
    return b""


def _http_bounded(url: str, dest: Path | None = None, timeout: int = 120, max_bytes: int | None = MAX_API_BYTES) -> bytes:
    """Call ``http`` passing ``max_bytes`` when supported, and enforce the byte cap even if a test replaced ``http``."""
    sig = inspect.signature(http)
    params = sig.parameters
    if "max_bytes" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return http(url, dest=dest, timeout=timeout, max_bytes=max_bytes)
    data = http(url, dest, timeout)
    if dest is None and max_bytes is not None and len(data) > max_bytes:
        raise SystemExit(f"response from {url} exceeds {max_bytes} bytes")
    if dest is not None and max_bytes is not None and dest.exists() and dest.stat().st_size > max_bytes:
        dest.unlink()
        raise SystemExit(f"download from {url} exceeds {max_bytes} bytes")
    return data


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def classify(path: str) -> str:
    if path.startswith("models/"):
        return "model"
    if path.startswith("seed/"):
        return "seed"
    if path in INFRA or any(path.startswith(p) for p in INFRA if p.endswith("/")):
        return "infra"
    return "code"


def verify_signature(c: dict, manifest: bytes, sig: bytes) -> str:
    """The principal whose key signed ``manifest`` (any of ``principals``), else SystemExit."""
    if not isinstance(sig, (bytes, bytearray)) or not sig or len(sig) > MAX_SIG_BYTES:
        raise SystemExit("release signature is empty or oversized")
    ns = c.get("namespace", "")
    if not isinstance(ns, str) or not NAMESPACE_RE.match(ns):
        raise SystemExit(f"invalid release signature namespace: {ns!r}")
    principals = c.get("principals") or [c["principal"]]
    err = ""
    with tempfile.TemporaryDirectory() as d:
        sp = Path(d) / "release.json.sig"; sp.write_bytes(sig)
        for who in principals:
            if not isinstance(who, str) or not PRINCIPAL_RE.match(who):
                raise SystemExit(f"invalid release principal: {who!r}")
            r = subprocess.run(
                ["ssh-keygen", "-Y", "verify", "-f", c["allowed_signers"], "-I", who, "-n", ns, "-s", str(sp)],
                input=manifest, capture_output=True, timeout=30,
            )
            if r.returncode == 0:
                return who
            err = r.stderr.decode(errors="replace").strip()
    raise SystemExit(f"release signature does NOT verify: {err[:300]}")


def check_manifest(m: dict) -> None:
    if (not isinstance(m, dict) or not _is_int(m.get("schema")) or m["schema"] != 1
            or not _is_int(m.get("seq")) or m["seq"] <= 0 or not isinstance(m.get("files"), list)):
        raise SystemExit("malformed release manifest")
    prev = m.get("prev_sha256")
    if prev is not None and (not isinstance(prev, str) or not re.fullmatch(r"[0-9a-f]{64}", prev)):
        raise SystemExit("malformed release manifest: bad prev_sha256")
    if "created_at" in m and m["created_at"] is not None:
        if not _is_int(m["created_at"]) or m["created_at"] < 0:
            raise SystemExit("malformed release manifest: bad created_at")
    seen_paths: set[str] = set()
    for f in m["files"]:
        if not isinstance(f, dict):
            raise SystemExit("malformed release manifest entry")
        p = f.get("path", "")
        if (not isinstance(p, str) or not PATH_RE.match(p) or "//" in p or p.endswith("/")
                or any(seg in (".", "..") or seg.startswith(".git") for seg in p.split("/"))):
            raise SystemExit(f"refusing path {p!r}")
        if p in seen_paths:
            raise SystemExit(f"duplicate path in release manifest: {p!r}")
        seen_paths.add(p)
        if f.get("class") != classify(p):
            raise SystemExit(f"{p}: class {f.get('class')} does not match {classify(p)}")
        if f["class"] == "model" and Path(p).suffix not in MODEL_SUFFIXES or f["class"] == "seed" and Path(p).suffix not in SEED_SUFFIXES:
            raise SystemExit(f"{p}: file type not allowed in {f['class']}/ (a model or seed must not be able to run code)")
        if (not isinstance(f.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", f["sha256"])
                or not _is_int(f.get("size")) or f["size"] < 0):
            raise SystemExit(f"{p}: bad hash or size")


def check_created_at_monotonic(m: dict, min_created_at: int | None) -> int | None:
    """Enforce ``created_at`` monotonicity when a baseline timestamp is recorded."""
    cur = m.get("created_at")
    if cur is not None:
        if not _is_int(cur) or cur < 0:
            raise SystemExit("malformed release manifest: bad created_at")
    if min_created_at is not None:
        if cur is None:
            raise SystemExit("release manifest missing created_at (cannot verify monotonicity)")
        if int(cur) < int(min_created_at):
            raise SystemExit(f"release created_at {cur} is older than installed {min_created_at} (rollback refused)")
    return int(cur) if cur is not None else min_created_at


def _manifest_file_sha(m: dict, rel_path: str) -> str | None:
    for f in m.get("files") or ():
        if isinstance(f, dict) and f.get("path") == rel_path and isinstance(f.get("sha256"), str):
            return f["sha256"]
    return None


def check_signers_rotation(
    m: dict,
    who: str,
    allowed_signers: str | Path | None,
    release_dir: Path | None = None,
) -> str | None:
    """Modifying or omitting ``release/allowed_signers`` fails closed; rotation requires ``bryce-recovery``."""
    if not allowed_signers:
        return None
    sp = Path(allowed_signers)
    if not sp.is_file():
        return None
    installed_sha = sha256_file(sp)
    new_sha = _manifest_file_sha(m, "release/allowed_signers")
    if new_sha is None:
        raise SystemExit("release manifest omits release/allowed_signers (refusing to delete or bypass trusted signers)")
    if release_dir is not None:
        cand = release_dir / "release" / "allowed_signers"
        if not cand.is_file() or cand.is_symlink() or sha256_file(cand) != new_sha:
            raise SystemExit("release/allowed_signers missing or sha256 mismatch in release directory")
    if new_sha != installed_sha and who != KEY_ROTATION_PRINCIPAL:
        raise SystemExit("release modifies release/allowed_signers and must be signed by bryce-recovery")
    return new_sha


def _fetch_rotated_signers(
    seq: int,
    expected_sha: str,
    head_manifest: dict,
    *,
    fetch_signers_fn=None,
    base_url: str | None = None,
) -> bytes:
    """Fetch and hash-verify rotated ``allowed_signers`` for intermediate link ``seq``; fail closed if unavailable."""
    rotated_bytes: bytes | None = None
    if fetch_signers_fn is not None:
        try:
            rotated_bytes = fetch_signers_fn(seq, expected_sha)
        except (FileNotFoundError, KeyError):
            rotated_bytes = None
        except urllib.error.HTTPError as e:
            if e.code == 404:
                rotated_bytes = None
            else:
                raise TransientFetchError(f"HTTP {e.code} fetching rotated allowed_signers for seq {seq}") from e
        except TransientFetchError:
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            raise TransientFetchError(f"network error fetching rotated allowed_signers for seq {seq}: {e}") from e
    elif base_url:
        # 1. Prefer archived releases/allowed_signers-<seq> (required for multi-step rotations).
        try:
            rotated_bytes = _http_bounded(f"{base_url}releases/allowed_signers-{seq}", max_bytes=MAX_SIGNERS_BYTES)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                rotated_bytes = None
            else:
                raise TransientFetchError(f"HTTP {e.code} fetching archived allowed_signers-{seq}") from e
        except TransientFetchError:
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            raise TransientFetchError(f"network error fetching archived allowed_signers-{seq}: {e}") from e

        # 2. Fallback to head release/allowed_signers only if its manifest hash matches this rotation.
        if rotated_bytes is None and _manifest_file_sha(head_manifest, "release/allowed_signers") == expected_sha:
            try:
                rotated_bytes = _http_bounded(base_url + "release/allowed_signers", max_bytes=MAX_SIGNERS_BYTES)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    rotated_bytes = None
                else:
                    raise TransientFetchError(f"HTTP {e.code} fetching rotated allowed_signers") from e
            except TransientFetchError:
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                raise TransientFetchError(f"network error fetching rotated allowed_signers: {e}") from e

    if rotated_bytes is None:
        raise SystemExit(
            f"intermediate release {seq} rotated release/allowed_signers but verified signers could not be loaded (fail closed)"
        )
    if not isinstance(rotated_bytes, (bytes, bytearray)) or not rotated_bytes or len(rotated_bytes) > MAX_SIGNERS_BYTES:
        raise SystemExit(f"intermediate release {seq} rotated allowed_signers invalid or oversized")
    rotated_b = bytes(rotated_bytes)
    if hashlib.sha256(rotated_b).hexdigest() != expected_sha:
        raise SystemExit(f"intermediate release {seq} rotated allowed_signers sha256 mismatch")
    return rotated_b


def _default_fetch_release(base_url: str, seq: int) -> tuple[bytes, bytes]:
    """Fetch archived ``releases/release-<seq>.json`` + ``.sig``; 404 -> FileNotFoundError, network/5xx -> TransientFetchError."""
    rel_json = f"{base_url}releases/release-{seq}.json"
    rel_sig = f"{base_url}releases/release-{seq}.json.sig"
    try:
        raw = _http_bounded(rel_json, max_bytes=MAX_MANIFEST_BYTES)
        sig = _http_bounded(rel_sig, max_bytes=MAX_SIG_BYTES)
        return raw, sig
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise FileNotFoundError(f"archived release {seq} not found (HTTP 404)") from e
        raise TransientFetchError(f"HTTP {e.code} fetching archived release {seq}") from e
    except FileNotFoundError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise TransientFetchError(f"network error fetching archived release {seq}: {e}") from e


def verify_chain(
    c: dict,
    head_manifest: dict,
    head_raw: bytes,
    head_sig: bytes | None,
    *,
    installed_seq: int = 0,
    installed_manifest_sha256: str | None = None,
    installed_created_at: int | None = None,
    min_seq: int = 0,
    min_created_at: int | None = None,
    fetch_release_fn=None,
    fetch_signers_fn=None,
    base_url: str | None = None,
    head_who: str | None = None,
) -> tuple[str, list[dict]]:
    """Verify release chaining, monotonicity, anti-downgrade floor, and key-rotation rules from ``installed_seq`` to
    ``head_manifest``.

    When ``head_manifest["seq"] > installed_seq + 1`` and ``head_manifest["prev_sha256"] != installed_manifest_sha256``,
    walks intermediate signed releases ``installed_seq + 1 .. head_manifest["seq"] - 1``.
    Refuses broken/missing chains or floor violations with ``SystemExit``; propagates transient fetch errors as
    ``TransientFetchError`` / network exceptions so callers retry without marking the head revision permanently bad.
    """
    head_seq = int(head_manifest["seq"])
    if not _is_int(min_seq) or int(min_seq) < 0:
        raise SystemExit("malformed min_seq floor")
    if min_created_at is not None and (not _is_int(min_created_at) or int(min_created_at) < 0):
        raise SystemExit("malformed min_created_at floor")
    floor_seq = int(min_seq)
    effective_min_seq = max(int(installed_seq or 0), floor_seq)
    if floor_seq > 0 and head_seq < floor_seq:
        raise SystemExit(f"release seq {head_seq} is below minimum floor {floor_seq} (rollback refused)")

    active_c = dict(c)
    active_signers_path = Path(c["allowed_signers"]) if c.get("allowed_signers") else None
    active_signers_sha = sha256_file(active_signers_path) if (active_signers_path and active_signers_path.is_file()) else None
    prev_created = int(installed_created_at) if installed_created_at is not None else None
    head_min_created = _max_opt_int(prev_created, min_created_at)

    if installed_seq <= 0 or not installed_manifest_sha256:
        if effective_min_seq > 0 and head_seq < effective_min_seq:
            raise SystemExit(f"release seq {head_seq} is below minimum floor {effective_min_seq} (rollback refused)")
        if head_who is None:
            if head_sig is None:
                raise SystemExit("release signature missing")
            head_who = verify_signature(active_c, head_raw, head_sig)
        check_created_at_monotonic(head_manifest, head_min_created)
        check_signers_rotation(head_manifest, head_who, active_signers_path)
        return head_who, [head_manifest]

    if head_manifest.get("prev_sha256") == installed_manifest_sha256:
        if head_who is None:
            if head_sig is None:
                raise SystemExit("release signature missing")
            head_who = verify_signature(active_c, head_raw, head_sig)
        check_created_at_monotonic(head_manifest, head_min_created)
        check_signers_rotation(head_manifest, head_who, active_signers_path)
        return head_who, [head_manifest]

    if head_seq <= installed_seq + 1:
        raise SystemExit("release does not chain from the installed one (prev_sha256 mismatch)")

    if head_seq - installed_seq > MAX_CHAIN_WALK:
        raise SystemExit(f"release chain gap too large ({head_seq - installed_seq} > {MAX_CHAIN_WALK})")

    if fetch_release_fn is None and not base_url:
        raise SystemExit("release does not chain from the installed one (prev_sha256 mismatch)")

    prev_seq = int(installed_seq)
    expected_prev_sha = installed_manifest_sha256
    verified_links: list[dict] = []
    signers_rotated = False

    with tempfile.TemporaryDirectory() as tmp_dir:
        for k in range(installed_seq + 1, head_seq):
            try:
                if fetch_release_fn is not None:
                    link_raw, link_sig = fetch_release_fn(k)
                else:
                    link_raw, link_sig = _default_fetch_release(base_url, k)  # type: ignore[arg-type]
            except (FileNotFoundError, KeyError):
                raise SystemExit(
                    f"release does not chain from the installed one (prev_sha256 mismatch: missing intermediate release {k})"
                ) from None
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    raise SystemExit(
                        f"release does not chain from the installed one (prev_sha256 mismatch: missing intermediate release {k})"
                    ) from None
                raise TransientFetchError(f"HTTP {e.code} fetching intermediate release {k}") from e
            except TransientFetchError:
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                raise TransientFetchError(f"transient error fetching intermediate release {k}: {e}") from e

            if not isinstance(link_raw, (bytes, bytearray)) or len(link_raw) > MAX_MANIFEST_BYTES:
                raise SystemExit(f"intermediate release {k} manifest invalid or oversized")
            if not isinstance(link_sig, (bytes, bytearray)) or len(link_sig) > MAX_SIG_BYTES:
                raise SystemExit(f"intermediate release {k} signature invalid or oversized")

            link_raw_b = bytes(link_raw)
            link_sig_b = bytes(link_sig)
            link_who = verify_signature(active_c, link_raw_b, link_sig_b)
            try:
                link_m = json.loads(link_raw_b)
            except ValueError as e:
                raise SystemExit(f"intermediate release {k} manifest is not valid JSON") from e
            check_manifest(link_m)
            if int(link_m["seq"]) != prev_seq + 1:
                raise SystemExit(f"intermediate release seq mismatch: expected {prev_seq + 1}, got {link_m['seq']}")
            if link_m.get("prev_sha256") != expected_prev_sha:
                raise SystemExit(f"release chain broken at seq {k} (prev_sha256 mismatch)")
            prev_created = check_created_at_monotonic(link_m, prev_created)
            new_signers_sha = check_signers_rotation(link_m, link_who, active_signers_path)

            if active_signers_sha is not None and new_signers_sha != active_signers_sha:
                # Legitimate bryce-recovery rotation in intermediate link k: MUST load verified rotated signers or fail closed.
                assert new_signers_sha is not None
                rotated_b = _fetch_rotated_signers(
                    k,
                    new_signers_sha,
                    head_manifest,
                    fetch_signers_fn=fetch_signers_fn,
                    base_url=base_url,
                )
                rot_path = Path(tmp_dir) / f"allowed_signers.{k}"
                rot_path.write_bytes(rotated_b)
                active_c["allowed_signers"] = str(rot_path)
                active_signers_path = rot_path
                active_signers_sha = new_signers_sha
                signers_rotated = True

            prev_seq = int(link_m["seq"])
            expected_prev_sha = hashlib.sha256(link_raw_b).hexdigest()
            verified_links.append(link_m)

        if head_who is None or signers_rotated:
            if head_sig is None:
                raise SystemExit("release signature missing")
            head_who = verify_signature(active_c, head_raw, head_sig)
        if head_seq != prev_seq + 1:
            raise SystemExit(f"release seq mismatch: expected {prev_seq + 1}, got {head_seq}")
        if head_manifest.get("prev_sha256") != expected_prev_sha:
            raise SystemExit("release does not chain from the installed one (prev_sha256 mismatch)")
        check_created_at_monotonic(head_manifest, _max_opt_int(prev_created, min_created_at))
        check_signers_rotation(head_manifest, head_who, active_signers_path)
        verified_links.append(head_manifest)
        return head_who, verified_links


def verify_dir(d: Path, m: dict) -> None:
    """Exactly the listed files, each with its size and hash (no extra files may ride along into a build)."""
    listed = {f["path"] for f in m["files"]}
    for p in d.rglob("*"):
        if p.is_symlink():
            raise SystemExit(f"symlink in release: {p}")
        rel = p.relative_to(d).as_posix()
        if p.is_file() and rel not in listed and rel not in ("release.json", "release.json.sig"):
            raise SystemExit(f"unlisted file in release: {rel}")
    for f in m["files"]:
        p = d / f["path"]
        if not p.is_file() or p.stat().st_size != f["size"] or sha256_file(p) != f["sha256"]:
            raise SystemExit(f"{f['path']}: missing or hash/size mismatch")


def fetch(
    c: dict,
    sha: str,
    installed_seq: int = 0,
    installed_manifest_sha256: str | None = None,
    installed_created_at: int | None = None,
    allow_same_manifest: bool | None = None,
    min_seq: int = 0,
    min_created_at: int | None = None,
    fetch_release_fn=None,
    fetch_signers_fn=None,
) -> tuple[dict, Path, bytes, str]:
    if c.get("min_release_file") and min_seq == 0 and min_created_at is None:
        min_seq, min_created_at = load_min_release(path=c["min_release_file"])
    if not _is_int(min_seq) or int(min_seq) < 0:
        raise SystemExit("malformed min_seq floor")
    if min_created_at is not None and (not _is_int(min_created_at) or int(min_created_at) < 0):
        raise SystemExit("malformed min_created_at floor")
    floor_seq = int(min_seq)

    base = f"https://huggingface.co/{c['repo']}/resolve/{sha}/"
    raw = _http_bounded(base + "release.json", max_bytes=MAX_MANIFEST_BYTES)
    sig = _http_bounded(base + "release.json.sig", max_bytes=MAX_SIG_BYTES)
    who: str | None = None
    sig_err: SystemExit | None = None
    try:
        who = verify_signature(c, raw, sig)
    except SystemExit as e:
        sig_err = e
    try:
        m = json.loads(raw)
    except ValueError:
        if sig_err is not None:
            raise sig_err from None
        raise SystemExit("release manifest is not valid JSON") from None
    if sig_err is not None:
        # Only permit deferred head signature check when an intermediate bryce-recovery link could have rotated allowed_signers.
        can_walk = (
            isinstance(m, dict)
            and _is_int(m.get("seq"))
            and installed_seq > 0
            and bool(installed_manifest_sha256)
            and int(m["seq"]) > installed_seq + 1
        )
        if not can_walk:
            raise sig_err
    check_manifest(m)
    msha = hashlib.sha256(raw).hexdigest()
    # Refuse floor violations, rollbacks, or same-seq replacements BEFORE touching or removing any staged directory.
    if floor_seq > 0 and m["seq"] < floor_seq:
        raise SystemExit(f"release seq {m['seq']} is below minimum floor {floor_seq} (rollback refused)")
    same_allowed = True if allow_same_manifest is None else bool(allow_same_manifest)
    exact_match = (
        same_allowed
        and bool(installed_seq)
        and m["seq"] == installed_seq
        and installed_manifest_sha256 is not None
        and msha == installed_manifest_sha256
    )
    if installed_seq and m["seq"] <= installed_seq and not exact_match:
        raise SystemExit(f"release seq {m['seq']} is not newer than installed {installed_seq} (rollback refused)")
    if not exact_match:
        who, _chain = verify_chain(
            c,
            m,
            raw,
            sig,
            installed_seq=installed_seq,
            installed_manifest_sha256=installed_manifest_sha256,
            installed_created_at=installed_created_at,
            min_seq=floor_seq,
            min_created_at=min_created_at,
            fetch_release_fn=fetch_release_fn,
            fetch_signers_fn=fetch_signers_fn,
            base_url=base,
            head_who=who,
        )
    else:
        assert who is not None
        check_created_at_monotonic(m, min_created_at)
        check_signers_rotation(m, who, c.get("allowed_signers"))
    dest = Path(c["root"]) / "releases" / f"{m['seq']}-{msha[:12]}"
    if dest.exists():
        try:                                     # already downloaded (a held or retried release): re-verify, reuse
            if (dest / "release.json").read_bytes() == raw:
                verify_dir(dest, m)
                return m, dest, raw, who
        except (SystemExit, OSError):
            pass
    part = dest.with_name(dest.name + ".part")
    if part.exists():
        shutil.rmtree(part)
    part.mkdir(parents=True)
    for f in m["files"]:
        out = part / f["path"]; out.parent.mkdir(parents=True, exist_ok=True)
        _http_bounded(base + f["path"], out, timeout=1800, max_bytes=f["size"])
    (part / "release.json").write_bytes(raw); (part / "release.json.sig").write_bytes(sig)
    verify_dir(part, m)
    if dest.exists():
        shutil.rmtree(dest)
    part.rename(dest)
    return m, dest, raw, who


def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd != "verify":
        raise SystemExit(__doc__)
    d = Path(argv[2]); c = {"allowed_signers": argv[3], "principals": argv[4:] or ["bryce", "bryce-recovery"], "namespace": "fly-trader-release"}
    raw = (d / "release.json").read_bytes()
    verify_signature(c, raw, (d / "release.json.sig").read_bytes())
    m = json.loads(raw); check_manifest(m); verify_dir(d, m)
    print(f"release {m['seq']}: signature and {len(m['files'])} files verify")


if __name__ == "__main__":
    main(sys.argv)
