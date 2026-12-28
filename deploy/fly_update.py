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
import urllib.request
from pathlib import Path

PATH_RE = re.compile(r"^(?!.*\.\.)(?!/)[A-Za-z0-9_.\-/]+\Z")
INFRA = ("Dockerfile", "docker-compose.yml", "docker-compose.cuda.yml", "docker-compose.rocm.yml", ".dockerignore", "docker/", "deploy/")
# what models/ and seed/ may hold: nothing a loader could execute (fly_trader/train/model_io.SAFE_SUFFIXES)
MODEL_SUFFIXES = {".pt", ".skops", ".npz", ".json", ".bin", ".parquet", ".txt", ".sha256", ""}
SEED_SUFFIXES = {".json", ".sql"}
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_SIG_BYTES = 64 * 1024
MAX_API_BYTES = 1024 * 1024


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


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
    principals = c.get("principals") or [c["principal"]]
    err = ""
    with tempfile.TemporaryDirectory() as d:
        sp = Path(d) / "release.json.sig"; sp.write_bytes(sig)
        for who in principals:
            r = subprocess.run(["ssh-keygen", "-Y", "verify", "-f", c["allowed_signers"], "-I", who, "-n", c["namespace"], "-s", str(sp)],
                               input=manifest, capture_output=True)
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
    for f in m["files"]:
        if not isinstance(f, dict):
            raise SystemExit("malformed release manifest entry")
        p = f.get("path", "")
        if (not isinstance(p, str) or not PATH_RE.match(p) or "//" in p or p.endswith("/")
                or any(seg in (".", "..") or seg.startswith(".git") for seg in p.split("/"))):
            raise SystemExit(f"refusing path {p!r}")
        if f.get("class") != classify(p):
            raise SystemExit(f"{p}: class {f.get('class')} does not match {classify(p)}")
        if f["class"] == "model" and Path(p).suffix not in MODEL_SUFFIXES or f["class"] == "seed" and Path(p).suffix not in SEED_SUFFIXES:
            raise SystemExit(f"{p}: file type not allowed in {f['class']}/ (a model or seed must not be able to run code)")
        if (not isinstance(f.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", f["sha256"])
                or not _is_int(f.get("size")) or f["size"] < 0):
            raise SystemExit(f"{p}: bad hash or size")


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


def fetch(c: dict, sha: str, installed_seq: int = 0, installed_manifest_sha256: str | None = None) -> tuple[dict, Path, bytes, str]:
    base = f"https://huggingface.co/{c['repo']}/resolve/{sha}/"
    raw = _http_bounded(base + "release.json", max_bytes=MAX_MANIFEST_BYTES)
    sig = _http_bounded(base + "release.json.sig", max_bytes=MAX_SIG_BYTES)
    who = verify_signature(c, raw, sig)
    m = json.loads(raw)
    check_manifest(m)
    msha = hashlib.sha256(raw).hexdigest()
    # Refuse rollbacks or same-seq replacements BEFORE touching or removing any staged directory.
    if installed_seq and m["seq"] <= installed_seq:
        exact_match = (m["seq"] == installed_seq and installed_manifest_sha256 is not None and msha == installed_manifest_sha256)
        if not exact_match:
            raise SystemExit(f"release seq {m['seq']} is not newer than installed {installed_seq} (rollback refused)")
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
    d = Path(argv[2]); c = {"allowed_signers": argv[3], "principals": argv[4:] or ["bryce"], "namespace": "fly-trader-release"}
    raw = (d / "release.json").read_bytes()
    verify_signature(c, raw, (d / "release.json.sig").read_bytes())
    m = json.loads(raw); check_manifest(m); verify_dir(d, m)
    print(f"release {m['seq']}: signature and {len(m['files'])} files verify")


if __name__ == "__main__":
    main(sys.argv)
