"""Wave 1 / Track 1A audit remediation regression tests.

Covers:
- CRIT-01: fail-closed intermediate signers rotation (real ssh-keygen PoC-01 revocation,
  multi-step archived allowed_signers-<seq>, transient 5xx propagation, and omission rejection
  in deploy/fly_update.py, fly_trader/ops/autoupdate.py, and tools/publish_release.py).
- HIGH-34 & CLEAN-05e: tools/make_seed.py preserves .git / worktree files and rolls back models
  if seed swap fails; ops/reset.py reset_paper_books default chains=("sol", "rh", "ely").
- HIGH-35 & MED-26a: __main__._current_argv / _cmd_train_worker argv recording,
  procs._worker_subcmd / _matches_worker_argv canonical matching, and restart_console.sh
  distinct modes + systemd worker skip.
- HIGH-36, HIGH-37 & MED-26e: docker/entrypoint.sh in INFRA_REBUILD_FILES, autoupdate.py
  self-reexec on self-update, boot proc=None bypasses restart safety block, update() sets
  deferred_until on transient error, launcher sync_repo_ff / sync_and_build & window action.
- HIGH-38, MED-26b/c/d/f, LOW-04a/b: env_file leading # comment + raw preservation,
  safety_check/doctor live-only hl_order_intents + withdrawal_pending + ata_closes +
  unconditional hl_spot_stream mapping, release.ready_for_restart delegation,
  secret_io write-before-truncate EBUSY fallback, publish_release real allowed_signers verify,
  install.sh ENVIRON + EXIT trap, wizard validation + safety check, docker_ctl wait_healthy
  delta restarts.
"""
from __future__ import annotations

import errno
import hashlib
import inspect
import io
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "deploy") not in sys.path:
    sys.path.insert(0, str(ROOT / "deploy"))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
if str(ROOT / "launcher") not in sys.path:
    sys.path.insert(0, str(ROOT / "launcher"))

import fly_update as fu  # noqa: E402
import make_seed  # noqa: E402
import publish_release as pr  # noqa: E402
from fly_launcher import docker_ctl, env_file, updates  # noqa: E402
from fly_trader import __main__ as cli_main, config  # noqa: E402
from fly_trader.ops import autoupdate as au  # noqa: E402
from fly_trader.ops import doctor, procs, release, reset, safety_check, secret_io  # noqa: E402


# ---------------------------------------------------------------- helpers
def _gen_key(path: Path) -> tuple[Path, str]:
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(path)], check=True)
    return path, path.with_suffix(".pub").read_text(encoding="utf-8").strip()


def _write_signers(path: Path, entries: list[tuple[str, str]]) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(f'{principal} namespaces="fly-trader-release" {pub}\n' for principal, pub in entries)
    path.write_text(text, encoding="utf-8")
    return text.encode("utf-8")


def _sign_release(
    tmp_path: Path,
    name: str,
    key: Path,
    files: dict[str, bytes],
    *,
    seq: int,
    prev_sha256: str | None = None,
    created_at: int = 1_700_000_000,
) -> tuple[dict, bytes, bytes, Path]:
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    entries = []
    for rel, data in sorted(files.items()):
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        entries.append({
            "path": rel,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
            "class": fu.classify(rel),
        })
    man = {
        "schema": 1,
        "seq": seq,
        "prev_sha256": prev_sha256,
        "created_at": created_at,
        "git_commit": f"commit{seq:04d}",
        "files": entries,
    }
    raw = (json.dumps(man, indent=1, sort_keys=True) + "\n").encode("utf-8")
    mf = d / "release.json"
    mf.write_bytes(raw)
    subprocess.run(
        ["ssh-keygen", "-Y", "sign", "-f", str(key), "-n", "fly-trader-release", str(mf)],
        check=True,
        capture_output=True,
    )
    sig = (d / "release.json.sig").read_bytes()
    return man, raw, sig, d


def _http_map(url_map: dict[str, bytes], *, fail_5xx: set[str] | None = None):
    fail_5xx = fail_5xx or set()

    def _fake_http(url: str, dest: Path | None = None, timeout: int = 120, max_bytes: int | None = None) -> bytes:
        marker = "/resolve/"
        idx = url.index(marker) + len(marker)
        _, rel = url[idx:].split("/", 1)
        if rel in fail_5xx:
            raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, io.BytesIO(b"busy"))
        if rel not in url_map:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b"not found"))
        data = url_map[rel]
        if max_bytes is not None and len(data) > max_bytes:
            raise SystemExit(f"response exceeds {max_bytes} bytes")
        if dest is not None:
            dest.write_bytes(data)
            return b""
        return data

    return _fake_http


def _setup_app(tmp_path: Path, monkeypatch, signers_bytes: bytes, *, seq: int, raw_manifest: bytes, lagging: bool = False) -> tuple[Path, str]:
    app = tmp_path / "app"
    (app / "deploy").mkdir(parents=True, exist_ok=True)
    (app / "release").mkdir(parents=True, exist_ok=True)
    (app / "data").mkdir(parents=True, exist_ok=True)
    (app / "deploy" / "fly_update.py").write_text((ROOT / "deploy" / "fly_update.py").read_text(encoding="utf-8"), encoding="utf-8")
    (app / "release" / "allowed_signers").write_bytes(signers_bytes)
    msha = hashlib.sha256(raw_manifest).hexdigest()
    parsed = json.loads(raw_manifest)
    monkeypatch.setattr(au, "APP", app)
    monkeypatch.setattr(au, "PREV", tmp_path / "app.prev")
    monkeypatch.setattr(au, "STAGE", app / "data" / "updates")
    monkeypatch.setattr(au, "RELEASE_FILE", app / "data" / "hf_release.json")
    monkeypatch.setattr(au, "REV_FILE", app / "data" / "hf_revision")
    monkeypatch.setattr(au, "BAD_FILE", app / "data" / "hf_bad_revisions")
    monkeypatch.setattr(au, "PENDING_FILE", app / "data" / "hf_pending.json")
    monkeypatch.setattr(au, "STATUS_FILE", app / "data" / "autoupdate_status.json")
    monkeypatch.setattr(au, "IMAGE_INFRA_FILE", tmp_path / "no-img-digest")
    monkeypatch.setattr(au, "CODE_DELAY_S", 0.0)
    monkeypatch.setattr(au, "_FU", None)
    au.RELEASE_FILE.write_text(json.dumps({"seq": seq, "manifest_sha256": msha, "created_at": parsed.get("created_at", 1_700_000_000)}) + "\n")
    au.record("a" * 40)
    if not lagging:
        (app / "release.json").write_bytes(raw_manifest)
    return app, msha


# ---------------------------------------------------------------- 1. CRIT-01: Supply chain fail-closed rotation & omission
def test_crit01_poc_revoked_key_rejected_and_missing_archived_signers_fails_closed(tmp_path, monkeypatch):
    """Real ssh-keygen PoC-01:
    1. seq 11 (signed by bryce-recovery) rotates allowed_signers v1 -> v2 (revoking bryce1).
    2. seq 12 signed by REVOKED bryce1 MUST be rejected whether seq 12 reverts allowed_signers to v1
       (missing archived allowed_signers-11 -> fail closed) or keeps v2 (re-verified against v2 -> refused).
    3. Multi-step rotation seq 10 (v1) -> seq 11 (v2 archived) -> seq 12 (v3 archived) -> seq 13 (signed by bryce3)
       succeeds when archived releases/allowed_signers-{11,12} exist, fails closed on 404/hash mismatch,
       and raises TransientFetchError on HTTP 503.
    """
    b1_k, b1_pub = _gen_key(tmp_path / "bryce1")
    b2_k, b2_pub = _gen_key(tmp_path / "bryce2")
    b3_k, b3_pub = _gen_key(tmp_path / "bryce3")
    rec_k, rec_pub = _gen_key(tmp_path / "recovery")

    s_v1 = _write_signers(tmp_path / "s_v1", [("bryce", b1_pub), ("bryce-recovery", rec_pub)])
    s_v2 = _write_signers(tmp_path / "s_v2", [("bryce", b2_pub), ("bryce-recovery", rec_pub)])
    s_v3 = _write_signers(tmp_path / "s_v3", [("bryce", b3_pub), ("bryce-recovery", rec_pub)])

    _, raw10, _, _ = _sign_release(
        tmp_path, "r10", b1_k, {"release/allowed_signers": s_v1, "fly_trader/x.py": b"v10"},
        seq=10, prev_sha256=None, created_at=1_700_000_000,
    )
    _, sha10 = _setup_app(tmp_path, monkeypatch, s_v1, seq=10, raw_manifest=raw10)

    # Link 11: bryce-recovery revokes bryce1 and installs bryce2
    _, raw11, sig11, _ = _sign_release(
        tmp_path, "r11", rec_k, {"release/allowed_signers": s_v2, "fly_trader/x.py": b"v11"},
        seq=11, prev_sha256=sha10, created_at=1_700_000_100,
    )
    sha11 = hashlib.sha256(raw11).hexdigest()

    # PoC-01A: Attacker with revoked bryce1 signs seq 12 pointing to v1 (so head's allowed_signers != v2)
    # and omits releases/allowed_signers-11 -> MUST fail closed instead of keeping v1!
    _, raw12_rev, sig12_rev, _ = _sign_release(
        tmp_path, "r12_rev", b1_k, {"release/allowed_signers": s_v1, "fly_trader/x.py": b"evil"},
        seq=12, prev_sha256=sha11, created_at=1_700_000_200,
    )
    inst_fu = au._verifier()
    monkeypatch.setattr(au, "_FU", inst_fu)
    monkeypatch.setattr(inst_fu, "http", _http_map({
        "release.json": raw12_rev,
        "release.json.sig": sig12_rev,
        "releases/release-11.json": raw11,
        "releases/release-11.json.sig": sig11,
        "release/allowed_signers": s_v1,
        "fly_trader/x.py": b"evil",
    }))
    with pytest.raises(au.Refused, match="fail closed|could not be loaded"):
        au.fetch_verified("1" * 40)

    # PoC-01B: Attacker with revoked bryce1 signs seq 12 keeping v2 -> head signature MUST be re-checked against v2 and fail!
    _, raw12_evil_v2, sig12_evil_v2, _ = _sign_release(
        tmp_path, "r12_evil_v2", b1_k, {"release/allowed_signers": s_v2, "fly_trader/x.py": b"evil2"},
        seq=12, prev_sha256=sha11, created_at=1_700_000_200,
    )
    monkeypatch.setattr(inst_fu, "http", _http_map({
        "release.json": raw12_evil_v2,
        "release.json.sig": sig12_evil_v2,
        "releases/release-11.json": raw11,
        "releases/release-11.json.sig": sig11,
        "releases/allowed_signers-11": s_v2,
        "release/allowed_signers": s_v2,
        "fly_trader/x.py": b"evil2",
    }))
    with pytest.raises(au.Refused, match="does NOT verify"):
        au.fetch_verified("2" * 40)

    # PoC-01C: Tampered releases/allowed_signers-11 hash mismatch -> fail closed!
    monkeypatch.setattr(inst_fu, "http", _http_map({
        "release.json": raw12_evil_v2,
        "release.json.sig": sig12_evil_v2,
        "releases/release-11.json": raw11,
        "releases/release-11.json.sig": sig11,
        "releases/allowed_signers-11": s_v1,  # wrong bytes!
        "release/allowed_signers": s_v2,
        "fly_trader/x.py": b"evil2",
    }))
    with pytest.raises(au.Refused, match="sha256 mismatch"):
        au.fetch_verified("3" * 40)

    # PoC-01D: Multi-step legitimate rotation (10:v1 -> 11:v2 -> 12:v3 -> 13 signed by bryce3)
    _, raw12_rot3, sig12_rot3, _ = _sign_release(
        tmp_path, "r12_rot3", rec_k, {"release/allowed_signers": s_v3, "fly_trader/x.py": b"v12"},
        seq=12, prev_sha256=sha11, created_at=1_700_000_200,
    )
    sha12_rot3 = hashlib.sha256(raw12_rot3).hexdigest()
    _, raw13_ok, sig13_ok, _ = _sign_release(
        tmp_path, "r13_ok", b3_k, {"release/allowed_signers": s_v3, "fly_trader/x.py": b"v13"},
        seq=13, prev_sha256=sha12_rot3, created_at=1_700_000_300,
    )
    multi_blobs = {
        "release.json": raw13_ok,
        "release.json.sig": sig13_ok,
        "releases/release-11.json": raw11,
        "releases/release-11.json.sig": sig11,
        "releases/allowed_signers-11": s_v2,
        "releases/release-12.json": raw12_rot3,
        "releases/release-12.json.sig": sig12_rot3,
        "releases/allowed_signers-12": s_v3,
        "release/allowed_signers": s_v3,
        "fly_trader/x.py": b"v13",
    }
    monkeypatch.setattr(inst_fu, "http", _http_map(multi_blobs))
    m13, _, _, who13 = au.fetch_verified("4" * 40)
    assert m13["seq"] == 13 and who13 == "bryce"

    # Transient HTTP 503 fetching releases/allowed_signers-11 propagates TransientFetchError (NOT Refused)
    monkeypatch.setattr(inst_fu, "http", _http_map(multi_blobs, fail_5xx={"releases/allowed_signers-11"}))
    with pytest.raises(inst_fu.TransientFetchError):
        au.fetch_verified("5" * 40)


def test_crit01_omitting_allowed_signers_from_manifest_rejected_everywhere(tmp_path, monkeypatch):
    """Omitting release/allowed_signers from m['files'] MUST fail closed in both fly_update and autoupdate
    (even when signed by bryce-recovery!)."""
    b_k, b_pub = _gen_key(tmp_path / "bryce")
    rec_k, rec_pub = _gen_key(tmp_path / "rec")
    s_v1 = _write_signers(tmp_path / "s_v1", [("bryce", b_pub), ("bryce-recovery", rec_pub)])

    _, raw10, _, _ = _sign_release(
        tmp_path, "o10", b_k, {"release/allowed_signers": s_v1, "fly_trader/x.py": b"v10"},
        seq=10, prev_sha256=None, created_at=1_700_000_000,
    )
    app, sha10 = _setup_app(tmp_path, monkeypatch, s_v1, seq=10, raw_manifest=raw10)

    # Manifest omits release/allowed_signers completely (signed by bryce AND by bryce-recovery)
    m_omit_b, raw_omit_b, sig_omit_b, d_omit_b = _sign_release(
        tmp_path, "o11_b", b_k, {"fly_trader/x.py": b"v11"},
        seq=11, prev_sha256=sha10, created_at=1_700_000_100,
    )
    m_omit_r, raw_omit_r, sig_omit_r, d_omit_r = _sign_release(
        tmp_path, "o11_r", rec_k, {"fly_trader/x.py": b"v11"},
        seq=11, prev_sha256=sha10, created_at=1_700_000_100,
    )

    keys = app / "release" / "allowed_signers"
    with pytest.raises(SystemExit, match="omits release/allowed_signers"):
        fu.check_signers_rotation(m_omit_b, "bryce", keys)
    with pytest.raises(SystemExit, match="omits release/allowed_signers"):
        fu.check_signers_rotation(m_omit_r, "bryce-recovery", keys)
    with pytest.raises(au.Refused, match="omits release/allowed_signers"):
        au._check_signers_rotation_local(m_omit_b, "bryce", keys, release_dir=d_omit_b)
    with pytest.raises(au.Refused, match="omits release/allowed_signers"):
        au._check_signers_rotation_local(m_omit_r, "bryce-recovery", keys, release_dir=d_omit_r)

    inst_fu = au._verifier()
    monkeypatch.setattr(au, "_FU", inst_fu)
    monkeypatch.setattr(inst_fu, "http", _http_map({
        "release.json": raw_omit_r, "release.json.sig": sig_omit_r, "fly_trader/x.py": b"v11",
    }))
    with pytest.raises(au.Refused, match="omits release/allowed_signers"):
        au.fetch_verified("6" * 40)


def test_crit01_and_med26f_publish_release_archives_signers_and_verifies_real_allowed_signers(tmp_path):
    """publish_release archives releases/allowed_signers-{seq} on initial release & rotations, preserves
    them across fetch_existing_archive, and verifies staged dir directly against wt/release/allowed_signers."""
    b1_k, b1_pub = _gen_key(tmp_path / "b1")
    b2_k, b2_pub = _gen_key(tmp_path / "b2")
    rec_k, rec_pub = _gen_key(tmp_path / "rec")
    s1 = _write_signers(tmp_path / "s1", [("bryce", b1_pub), ("bryce-recovery", rec_pub)])
    s2 = _write_signers(tmp_path / "s2", [("bryce", b2_pub), ("bryce-recovery", rec_pub)])
    s1_sha = hashlib.sha256(s1).hexdigest()

    # 1. archive_release writes releases/allowed_signers-1 on initial release (prev_signers_sha=None)
    m1, raw1, sig1, d1 = _sign_release(tmp_path, "p1", b1_k, {"release/allowed_signers": s1, "fly_trader/x.py": b"v1"}, seq=1)
    pr.archive_release(d1, m1, raw1, sig1, existing_chain=[], signers_bytes=s1, prev_signers_sha=None)
    assert (d1 / "releases" / "allowed_signers-1").read_bytes() == s1

    # 2. Unchanged release 2 does not write duplicate allowed_signers-2, while fetch_existing_archive keeps allowed_signers-1
    remote = {
        "release.json": raw1,
        "release.json.sig": sig1,
        "releases/release-1.json": raw1,
        "releases/release-1.json.sig": sig1,
        "releases/allowed_signers-1": s1,
        "release_chain.jsonl": (d1 / "release_chain.jsonl").read_bytes(),
    }
    m2, raw2, sig2, d2 = _sign_release(
        tmp_path, "p2", b1_k, {"release/allowed_signers": s1, "fly_trader/x.py": b"v2"},
        seq=2, prev_sha256=hashlib.sha256(raw1).hexdigest(),
    )
    ch = pr.fetch_existing_archive("r/t", d2, prev_seq=1, list_files_fn=lambda: list(remote), fetch_bytes_fn=lambda p, allow_404=False: remote.get(p))
    pr.archive_release(d2, m2, raw2, sig2, existing_chain=ch, signers_bytes=s1, prev_signers_sha=s1_sha)
    assert (d2 / "releases" / "allowed_signers-1").read_bytes() == s1
    assert not (d2 / "releases" / "allowed_signers-2").exists()

    # 3. Rotation in release 3 writes releases/allowed_signers-3
    m3, raw3, sig3, d3 = _sign_release(
        tmp_path, "p3", rec_k, {"release/allowed_signers": s2, "fly_trader/x.py": b"v3"},
        seq=3, prev_sha256=hashlib.sha256(raw2).hexdigest(),
    )
    pr.archive_release(d3, m3, raw3, sig3, existing_chain=ch, signers_bytes=s2, prev_signers_sha=s1_sha)
    assert (d3 / "releases" / "allowed_signers-3").read_bytes() == s2

    # 4. MED-26f: verify_staged_release rejects commented-out key or wrong principal in wt/release/allowed_signers
    wt = tmp_path / "wt"
    (wt / "deploy").mkdir(parents=True)
    (wt / "release").mkdir(parents=True)
    (wt / "deploy" / "fly_update.py").write_text((ROOT / "deploy" / "fly_update.py").read_text(encoding="utf-8"), encoding="utf-8")

    # Commented-out key (old substring check would have matched!) MUST FAIL
    (wt / "release" / "allowed_signers").write_text(f'# bryce namespaces="fly-trader-release" {b1_pub}\n', encoding="utf-8")
    m_v, raw_v, sig_v, st_v = _sign_release(tmp_path, "st_v", b1_k, {"fly_trader/x.py": b"ok"}, seq=1)
    with pytest.raises(SystemExit, match="failed verification"):
        pr.verify_staged_release(wt, st_v, "bryce")

    # Wrong principal MUST FAIL
    (wt / "release" / "allowed_signers").write_text(f'other-user namespaces="fly-trader-release" {b1_pub}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="failed verification"):
        pr.verify_staged_release(wt, st_v, "bryce")

    # Valid principal + namespace in real wt/release/allowed_signers PASSES
    (wt / "release" / "allowed_signers").write_bytes(s1)
    out = pr.verify_staged_release(wt, st_v, "bryce")
    assert "verify" in out


# ---------------------------------------------------------------- 2. HIGH-34 & CLEAN-05e: make_seed & reset_paper_books
def test_high34_make_seed_swaps_only_models_and_seed_and_rolls_back_on_error(tmp_path, monkeypatch):
    out = tmp_path / "worktree"
    (out / ".git").mkdir(parents=True)
    (out / ".git" / "HEAD").write_text("ref: refs/heads/distribution\n")
    (out / "README.md").write_text("keep me\n")
    (out / "models").mkdir()
    (out / "models" / "old.txt").write_text("old-model")
    (out / "seed").mkdir()
    (out / "seed" / "seed.sql").write_text("old-seed")

    # A) Happy path: replaces models/ and seed/ while preserving .git and README.md
    tmp_root = out / ".make_seed.tmp.ok"
    (tmp_root / "models").mkdir(parents=True)
    (tmp_root / "models" / "new.txt").write_text("new-model")
    (tmp_root / "seed").mkdir(parents=True)
    (tmp_root / "seed" / "seed.sql").write_text("new-seed")
    make_seed._atomic_swap_subdirs(tmp_root, out, ("models", "seed"))
    shutil.rmtree(tmp_root, ignore_errors=True)
    assert (out / ".git" / "HEAD").read_text() == "ref: refs/heads/distribution\n"
    assert (out / "README.md").read_text() == "keep me\n"
    assert (out / "models" / "new.txt").read_text() == "new-model"
    assert not (out / "models" / "old.txt").exists()
    assert (out / "seed" / "seed.sql").read_text() == "new-seed"
    assert not list(out.glob(".*.old.*"))

    # B) Rollback: if seed swap raises, models/ is rolled back to prior state and .git stays untouched
    tmp_root2 = out / ".make_seed.tmp.fail"
    (tmp_root2 / "models").mkdir(parents=True)
    (tmp_root2 / "models" / "v3.txt").write_text("v3-model")
    (tmp_root2 / "seed").mkdir(parents=True)
    (tmp_root2 / "seed" / "seed.sql").write_text("v3-seed")

    real_rename = Path.rename

    def _boom_on_seed(self: Path, target):
        if self == tmp_root2 / "seed":
            raise OSError("simulated seed swap failure")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", _boom_on_seed)
    with pytest.raises(OSError, match="seed swap failure"):
        make_seed._atomic_swap_subdirs(tmp_root2, out, ("models", "seed"))
    monkeypatch.undo()
    shutil.rmtree(tmp_root2, ignore_errors=True)

    assert (out / ".git" / "HEAD").read_text() == "ref: refs/heads/distribution\n"
    assert (out / "models" / "new.txt").read_text() == "new-model"
    assert not (out / "models" / "v3.txt").exists()
    assert (out / "seed" / "seed.sql").read_text() == "new-seed"
    assert not list(out.glob(".*.old.*"))

    # No dead vault key in make_seed.AUTOSTART
    assert "vault" not in make_seed.AUTOSTART


def test_clean05e_reset_paper_books_default_matches_cli():
    sig = inspect.signature(reset.reset_paper_books)
    assert sig.parameters["chains"].default == ("sol", "rh", "ely")
    args = cli_main.build_parser().parse_args(["reset-paper"])
    assert tuple(c.strip() for c in args.chain.split(",") if c.strip()) == sig.parameters["chains"].default


# ---------------------------------------------------------------- 3. HIGH-35 & MED-26a: procs, __main__, restart_console.sh
def test_high35_procs_canonical_argv_matching_and_current_argv(monkeypatch):
    # Canonical helper recognizes -m fly_trader, fly-trader at argv[0], and [python, .../fly-trader, subcmd]
    assert procs._worker_subcmd(["/venv/bin/python", "-m", "fly_trader", "train-worker"]) == "train-worker"
    assert procs._worker_subcmd(["/venv/bin/python", "/venv/bin/fly-trader", "train-worker"]) == "train-worker"
    assert procs._worker_subcmd(["/venv/bin/fly-trader", "train-worker"]) == "train-worker"
    assert procs._worker_subcmd(["/usr/bin/sleep", "10"]) is None

    # Matching across canonical invocation styles (systemd shebang vs python -m)
    exp_mod = ["/venv/bin/python", "-m", "fly_trader", "train-worker"]
    act_bin = ["/venv/bin/python", "/venv/bin/fly-trader", "train-worker"]
    assert procs._matches_worker_argv(act_bin, "train", exp_mod) is True
    assert procs._matches_worker_argv(exp_mod, "train", act_bin) is True
    # Wrong worker subcommand or unrelated process is still refused
    assert procs._matches_worker_argv(["/venv/bin/python", "-m", "fly_trader", "discover"], "train", exp_mod) is False
    assert procs._matches_worker_argv(["/usr/bin/cat", "/etc/hosts"], "train", exp_mod) is False
    # Non-canonical custom command still uses exact equality
    assert procs._matches_worker_argv(["/custom/wrap", "--ok"], "train", ["/custom/wrap", "--ok"]) is True
    assert procs._matches_worker_argv(["/custom/wrap", "--other"], "train", ["/custom/wrap", "--ok"]) is False

    # _current_argv falls back to [sys.executable, *sys.argv] when /proc/self/cmdline unavailable
    monkeypatch.setattr(cli_main.sys, "argv", ["/venv/bin/fly-trader", "train-worker"])
    orig_is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda self: False if str(self) == "/proc/self/cmdline" else orig_is_file(self))
    assert cli_main._current_argv() == [sys.executable, "/venv/bin/fly-trader", "train-worker"]


def test_med26a_restart_console_sh_skips_systemd_and_distinguishes_modes(tmp_path):
    script = ROOT / "tools" / "restart_console.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    src = script.read_text(encoding="utf-8")
    assert '--restart-all' in src
    assert 'a.get("started_by") == "systemd"' in src

    # Extract embedded Python migration snippet and execute it against a mocked procs + transaction!
    marker = '  "${PY[@]}" - "$RESTART_MODE"'
    start = src.index("<<'PY'", src.index(marker)) + len("<<'PY'\n")
    end = src.index("\nPY\n", start)
    py_block = src[start:end]

    def _run_block(mode: str, feeds: list[str], alive_map: dict[str, dict | None]) -> tuple[list[str], dict]:
        stopped_calls: list[str] = []
        saved_autostart: dict = {"val": {}}

        class _FakeConn:
            def execute(self, sql, params=None):
                s = sql.lower()
                if "select value from ui_settings" in s:
                    return SimpleNamespace(fetchone=lambda: {"value": dict(saved_autostart["val"])})
                if "insert into ui_settings" in s:
                    saved_autostart["val"] = json.loads(params[0])
                return SimpleNamespace(fetchone=lambda: None)

        from contextlib import contextmanager

        @contextmanager
        def _fake_tx():
            yield _FakeConn()

        fake_procs = SimpleNamespace(
            WORKERS=procs.WORKERS,
            alive=lambda w: alive_map.get(w),
            stop=lambda w: stopped_calls.append(w) or True,
        )
        ns = {}
        saved_argv = sys.argv
        saved_mod = sys.modules.get("fly_trader.ops.procs")
        saved_conn_mod = sys.modules.get("fly_trader.db.connection")
        import fly_trader.ops as ops_pkg
        orig_procs_attr = getattr(ops_pkg, "procs", None)
        try:
            sys.argv = ["-", mode, *feeds]
            sys.modules["fly_trader.ops.procs"] = fake_procs
            ops_pkg.procs = fake_procs
            sys.modules["fly_trader.db.connection"] = SimpleNamespace(transaction=_fake_tx)
            exec(compile(py_block, "restart_console_snippet", "exec"), ns)
        finally:
            sys.argv = saved_argv
            if saved_mod is not None:
                sys.modules["fly_trader.ops.procs"] = saved_mod
            if orig_procs_attr is not None:
                ops_pkg.procs = orig_procs_attr
            if saved_conn_mod is not None:
                sys.modules["fly_trader.db.connection"] = saved_conn_mod
        return stopped_calls, saved_autostart["val"]

    alive = {
        "train": {"pid": 1001, "started_by": "systemd"},
        "hl_engine": {"pid": 1002, "started_by": "cli"},
        "pumpstream": {"pid": 1003, "started_by": "cli"},
        "discover": {"pid": 1004, "started_by": "cli"},
    }
    # 1. Default mode: checks ONLY feeds (hl_engine), leaves pumpstream/discover/systemd train untouched
    st_def, auto_def = _run_block("default", ["hl_engine"], alive)
    assert st_def == ["hl_engine"]
    assert auto_def == {"hl_engine": True} and "train" not in auto_def

    # 2. --restart-feeds: stops feed workers (hl_engine, pumpstream), leaves discover & systemd train untouched
    st_f, auto_f = _run_block("feeds", ["hl_engine"], alive)
    assert set(st_f) == {"hl_engine", "pumpstream"}
    assert "discover" not in st_f and "train" not in st_f and "train" not in auto_f

    # 3. --restart-all: stops all non-systemd CLI workers, NEVER kills systemd train or adds it to autostart
    st_a, auto_a = _run_block("all", ["hl_engine"], alive)
    assert set(st_a) == {"hl_engine", "pumpstream", "discover"}
    assert "train" not in st_a and "train" not in auto_a


# ---------------------------------------------------------------- 4. HIGH-36, HIGH-37 & MED-26e: autoupdate & launcher sync
def test_high36_entrypoint_requires_rebuild_and_autoupdate_reexecs_on_self_change(tmp_path, monkeypatch):
    assert "docker/entrypoint.sh" in au.INFRA_REBUILD_FILES
    assert "docker/entrypoint.sh" not in au.INFRA_RESTART_FILES

    # Self-reexec when fly_trader/ops/autoupdate.py changes across install_tree()
    b_k, b_pub = _gen_key(tmp_path / "b")
    s1 = _write_signers(tmp_path / "s1", [("bryce", b_pub)])
    _, raw10, _, _ = _sign_release(tmp_path, "re10", b_k, {"release/allowed_signers": s1, "fly_trader/ops/autoupdate.py": b"# v1\n"}, seq=10)
    app, sha10 = _setup_app(tmp_path, monkeypatch, s1, seq=10, raw_manifest=raw10)
    (app / "fly_trader" / "ops").mkdir(parents=True)
    (app / "fly_trader" / "ops" / "autoupdate.py").write_bytes(b"# v1\n")

    _, raw11, _, d11 = _sign_release(
        tmp_path, "re11", b_k, {"release/allowed_signers": s1, "fly_trader/ops/autoupdate.py": b"# v2 updated\n"},
        seq=11, prev_sha256=sha10, created_at=1_700_000_200,
    )
    events: list = []
    monkeypatch.setattr(au, "_restart_safety_block", lambda: None)
    monkeypatch.setattr(au, "stop_console", lambda p: events.append(("stop", p)))
    monkeypatch.setattr(au, "backup", lambda: events.append(("backup",)))
    monkeypatch.setattr(au, "reinstall", lambda: events.append(("reinstall",)))
    monkeypatch.setattr(au, "bootstrap", lambda: events.append(("bootstrap",)))
    monkeypatch.setattr(au, "start_console", lambda: events.append(("start",)) or "new-console")
    monkeypatch.setattr(au, "healthy", lambda: True)
    monkeypatch.setattr(au, "keep_only", lambda d, **kw: None)
    monkeypatch.setattr(au.os, "execv", lambda exe, argv: events.append(("execv", exe, argv)))

    au._apply_verified("f" * 40, 11, d11, raw11, "bryce", "old-console")
    assert ("stop", "old-console") in events
    assert ("stop", "new-console") in events
    assert ("execv", sys.executable, [sys.executable, "-m", "fly_trader.ops.autoupdate"]) in events
    # Verify execv happens AFTER stopping new-console
    assert events.index(("stop", "new-console")) < events.index(("execv", sys.executable, [sys.executable, "-m", "fly_trader.ops.autoupdate"]))


def test_high37_and_med26e_boot_skips_safety_block_when_proc_none_and_transient_sets_deferred_until(tmp_path, monkeypatch):
    b_k, b_pub = _gen_key(tmp_path / "b")
    s1 = _write_signers(tmp_path / "s1", [("bryce", b_pub)])
    _, raw10, _, d10 = _sign_release(tmp_path, "bt10", b_k, {"release/allowed_signers": s1, "fly_trader/x.py": b"v10"}, seq=10)
    _setup_app(tmp_path, monkeypatch, s1, seq=10, raw_manifest=raw10, lagging=True)

    # 1. When proc is None (boot restore), _apply_verified MUST NOT call _restart_safety_block()
    monkeypatch.setattr(au, "_restart_safety_block", lambda: (_ for _ in ()).throw(AssertionError("must not block boot when proc is None")))
    monkeypatch.setattr(au, "stop_console", lambda p: None)
    monkeypatch.setattr(au, "backup", lambda: None)
    monkeypatch.setattr(au, "install_tree", lambda d: None)
    monkeypatch.setattr(au, "reinstall", lambda: None)
    monkeypatch.setattr(au, "bootstrap", lambda: None)
    monkeypatch.setattr(au, "start_console", lambda: "boot-restored")
    monkeypatch.setattr(au, "healthy", lambda: True)
    monkeypatch.setattr(au, "keep_only", lambda d, **kw: None)
    assert au._apply_verified("a" * 40, 10, d10, raw10, "bryce", None, record_rev=False) == "boot-restored"

    # 2. MED-26e: transient fetch error when CODE_DELAY_S > 0 sets pend["deferred_until"]
    sha = "b" * 40
    monkeypatch.setattr(au, "CODE_DELAY_S", 3600.0)
    monkeypatch.setattr(au, "INTERVAL_S", 3600.0)
    au.save_pending({"sha": sha, "seq": 11, "manifest_sha256": "0" * 64, "due_at": 1000.0})
    monkeypatch.setattr(au, "fetch_verified", lambda s: (_ for _ in ()).throw(ConnectionError("offline")))
    now = 2000.0
    assert au.update(sha, "live-proc", now=now) == "live-proc"
    pend = au.load_pending()
    assert pend["deferred_until"] == pytest.approx(now + 300.0)
    assert sha not in au.bad()


def test_high36_launcher_sync_repo_ff_and_sync_and_build(tmp_path, monkeypatch):
    # Real local bare remote + clone to prove git fetch + git pull --ff-only works and detects dirty/non-FF
    remote_dir = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-b", "distribution", str(remote_dir)], check=True, capture_output=True)
    seed_repo = tmp_path / "seed_repo"
    subprocess.run(["git", "clone", str(remote_dir), str(seed_repo)], check=True, capture_output=True)
    subprocess.run(["git", "checkout", "-B", "distribution"], cwd=seed_repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=seed_repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=seed_repo, check=True)
    (seed_repo / "Dockerfile").write_text("FROM python:3.12\n")
    (seed_repo / "docker-compose.yml").write_text("services:\n  fly: {}\n")
    subprocess.run(["git", "add", "."], cwd=seed_repo, check=True)
    subprocess.run(["git", "commit", "--no-gpg-sign", "-m", "v1"], cwd=seed_repo, check=True, capture_output=True)
    subprocess.run(["git", "push", "origin", "distribution"], cwd=seed_repo, check=True, capture_output=True)

    host_repo = tmp_path / "host"
    subprocess.run(["git", "clone", "-b", "distribution", str(remote_dir), str(host_repo)], check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=host_repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=host_repo, check=True)

    # Advance remote to v2
    (seed_repo / "Dockerfile").write_text("FROM python:3.13\n")
    subprocess.run(["git", "add", "Dockerfile"], cwd=seed_repo, check=True)
    subprocess.run(["git", "commit", "--no-gpg-sign", "-m", "v2"], cwd=seed_repo, check=True, capture_output=True)
    subprocess.run(["git", "push", "origin", "distribution"], cwd=seed_repo, check=True, capture_output=True)

    # Dirty working tree refused before fetch/pull AND sync_and_build aborts before calling build_and_start
    (host_repo / "Dockerfile").write_text("LOCAL DIRTY EDIT\n")
    ok_dirty, msg_dirty = docker_ctl.sync_repo_ff(host_repo)
    assert ok_dirty is False and "dirty" in msg_dirty.lower()
    built: list[Path] = []
    monkeypatch.setattr(docker_ctl, "build_and_start", lambda repo, run=None: built.append(repo) or (True, "built"))
    ok_sb_dirty, _ = docker_ctl.sync_and_build(host_repo)
    assert ok_sb_dirty is False and built == []

    # Revert dirty edit -> clean FF pull + build succeeds and updates Dockerfile to v2!
    subprocess.run(["git", "checkout", "--", "Dockerfile"], cwd=host_repo, check=True)
    ok_sb, _ = docker_ctl.sync_and_build(host_repo)
    assert ok_sb is True and built == [host_repo]
    assert (host_repo / "Dockerfile").read_text() == "FROM python:3.13\n"

    # Diverged commit -> non-FF refused cleanly
    (host_repo / "Dockerfile").write_text("FROM local-diverge\n")
    subprocess.run(["git", "add", "Dockerfile"], cwd=host_repo, check=True)
    subprocess.run(["git", "commit", "--no-gpg-sign", "-m", "local"], cwd=host_repo, check=True, capture_output=True)
    (seed_repo / "Dockerfile").write_text("FROM upstream-diverge\n")
    subprocess.run(["git", "add", "Dockerfile"], cwd=seed_repo, check=True)
    subprocess.run(["git", "commit", "--no-gpg-sign", "-m", "v3"], cwd=seed_repo, check=True, capture_output=True)
    subprocess.run(["git", "push", "origin", "distribution"], cwd=seed_repo, check=True, capture_output=True)
    ok_div, msg_div = docker_ctl.sync_repo_ff(host_repo)
    assert ok_div is False and "ff-only" in msg_div.lower()

    # Verify window.py compiles cleanly and wires _on_update_action to docker_ctl.sync_and_build
    import ast
    win_src = (ROOT / "launcher" / "fly_launcher" / "window.py").read_text(encoding="utf-8")
    ast.parse(win_src)
    assert "docker_ctl.sync_and_build" in win_src
    on_upd = win_src[win_src.index("def _on_update_action"):]
    assert "docker_ctl.sync_and_build" in on_upd and "docker_ctl.build_and_start" not in on_upd


def test_high36_window_update_action_qt(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from fly_launcher import window

    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    (tmp_path / "docker-compose.yml").write_text("services:\n  fly: {}\n")
    _app = QApplication.instance() or QApplication([])
    win = window.ConfigWindow(tmp_path)
    called: list = []
    monkeypatch.setattr(win, "_run_stack_action", lambda label, fn, guard=True: called.append((label, fn, guard)))
    win._last_update = updates.UpdateInfo(
        state="restart_required", message="Dockerfile changed", banner_text="RESTART REQUIRED",
        severity="warn", action="rebuild", restart_required=True, installed_seq=30,
    )
    win._on_update_action()
    assert called == [("Rebuild & Restart", docker_ctl.sync_and_build, True)]


# ---------------------------------------------------------------- 5. HIGH-38, MED-26b/c/d, LOW-04a/b
def test_high38_env_file_strips_leading_hash_comment_and_preserves_untouched_raw_lines():
    raw_env = (
        "# top comment\n"
        "SIGNER_RPC_URL=   # optional independent RPC\n"
        'QUOTED_HASH="# keep me"\n'
        "CAPITAL_SOL=0.5\n"
        "HELIUS_API_KEY=old_key\n"
    )
    doc = env_file.EnvDocument.parse(raw_env)
    assert doc.get("SIGNER_RPC_URL") == ""
    assert doc.get("QUOTED_HASH") == "# keep me"

    # Untouched lines (where updates[k] == doc.values[k]) are emitted byte-for-byte unchanged
    rendered = doc.render({
        "SIGNER_RPC_URL": "",
        "QUOTED_HASH": "# keep me",
        "CAPITAL_SOL": "0.5",
        "HELIUS_API_KEY": "new_key",
    })
    assert "SIGNER_RPC_URL=   # optional independent RPC" in rendered
    assert 'QUOTED_HASH="# keep me"' in rendered
    assert "HELIUS_API_KEY=new_key" in rendered


def test_med26b_safety_check_and_doctor_hl_live_only_withdrawals_ata_and_hl_spot_stream(monkeypatch):
    class _Cur:
        def __init__(self, rows):
            self._rows = rows
            self.description = [SimpleNamespace(name=k) for k in (rows[0].keys() if rows else ())]

        def fetchall(self):
            return self._rows

        def fetchone(self):
            return self._rows[0] if self._rows else None

    seen_sql: list[str] = []

    class _Conn:
        def __init__(self, tables: set[str], hl_rows: list[dict] | None = None, counts: dict[str, int] | None = None):
            self.tables = tables
            self.hl_rows = hl_rows or []
            self.counts = counts or {}

        def execute(self, sql: str, params=None):
            seen_sql.append(sql)
            s = sql.lower()
            if "to_regclass" in s:
                tbl = params[0].split(".")[-1]
                return _Cur([{"r": tbl if tbl in self.tables else None}])
            if "information_schema.tables" in s:
                return _Cur([{"ok": 1}] if params and params[0] in self.tables else [])
            if "from hl_order_intents" in s:
                assert "book like 'live%'" in s, f"hl_order_intents must filter book LIKE 'live%': {sql}"
                n = sum(1 for r in self.hl_rows if str(r.get("book", "")).startswith("live"))
                return _Cur([{"n": n}])
            if "from wallet_events" in s:
                assert "withdrawal_pending" in s
                return _Cur([{"n": self.counts.get("wallet_events", 0)}])
            if "from ata_closes" in s:
                assert "'pending'" in s and "'submitted'" in s
                return _Cur([{"n": self.counts.get("ata_closes", 0)}])
            for tbl in ("positions", "hl_positions", "hl_spot_positions"):
                if f"from {tbl}" in s:
                    return _Cur([])
            return _Cur([{"n": 0}])

    now = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)

    # 1. Shadow HL order intent does NOT block safety_check or doctor.live_money_status
    shadow_conn = _Conn({"hl_order_intents"}, hl_rows=[{"book": "shadow_hl_v2", "state": "pending"}])
    assert safety_check.positions_near_exit(workers=["hl_engine"], now=now, conn=shadow_conn)["safe"] is True
    assert doctor.live_money_status(conn=shadow_conn)["flat"] is True

    # 2. Live HL order intent DOES block both
    live_hl_conn = _Conn({"hl_order_intents"}, hl_rows=[{"book": "live_hl_v2", "state": "pending"}])
    assert safety_check.positions_near_exit(workers=["hl_engine"], now=now, conn=live_hl_conn)["safe"] is False
    assert doctor.live_money_status(conn=live_hl_conn)["flat"] is False

    # 3. wallet_events (withdrawal_pending) and ata_closes (pending/submitted) block both
    sol_inflight_conn = _Conn({"wallet_events", "ata_closes"}, counts={"wallet_events": 1, "ata_closes": 2})
    sc_res = safety_check.positions_near_exit(workers=["runner"], now=now, conn=sol_inflight_conn)
    assert sc_res["safe"] is False
    assert {x["kind"] for x in sc_res["in_flight"]} == {"sol_pending_withdrawals", "sol_pending_ata_closes"}
    lm_res = doctor.live_money_status(conn=sol_inflight_conn)
    assert lm_res["flat"] is False
    assert {x["kind"] for x in lm_res["in_flight"]} == {"sol_pending_withdrawals", "sol_pending_ata_closes"}

    # 4. hl_spot_stream unconditionally maps to {"hl_spot"} even when static config.HL_SPOT_MR_ENABLED=False
    monkeypatch.setattr(config, "HL_SPOT_MR_ENABLED", False)
    assert safety_check.is_trading_worker("hl_spot_stream") is True
    assert safety_check.scoped_chains(["hl_spot_stream"]) == {"hl_spot"}


def test_med26c_ready_for_restart_delegates_to_safety_check(monkeypatch):
    monkeypatch.setattr(
        safety_check, "positions_near_exit",
        lambda workers=None, within_min=60, conn=None: {"safe": True, "unknown_state": False, "unsafe_live": [], "in_flight": []},
    )
    assert release.ready_for_restart() == (True, "ready")

    monkeypatch.setattr(
        safety_check, "positions_near_exit",
        lambda workers=None, within_min=60, conn=None: {
            "safe": False, "unknown_state": False, "window_min": 60,
            "unsafe_live": [{"id": 1, "book": "live_rh"}],
            "in_flight": [{"kind": "sol_pending_withdrawals", "count": 1}],
        },
    )
    ok, msg = release.ready_for_restart()
    assert ok is False and msg.startswith("busy:") and "live position" in msg and "sol_pending_withdrawals=1" in msg

    monkeypatch.setattr(
        safety_check, "positions_near_exit",
        lambda workers=None, within_min=60, conn=None: {"safe": False, "unknown_state": True, "error": "db down"},
    )
    ok_u, msg_u = release.ready_for_restart()
    assert ok_u is False and "unknown state" in msg_u


def test_med26d_secret_io_ebusy_writes_before_truncate_never_zeroes_on_error(tmp_path, monkeypatch):
    target = tmp_path / ".env"
    target.write_bytes(b"BOT_PRIVATE_KEY=super_important_key_12345\nEXTRA=1\n")

    def _ebusy_replace(src, dst):
        raise OSError(errno.EBUSY, "Device or resource busy")

    monkeypatch.setattr(secret_io.os, "replace", _ebusy_replace)

    # A) Mid-write error MUST NOT truncate target to 0 bytes!
    ops_order: list[str] = []
    real_write = os.write
    real_ftruncate = os.ftruncate

    def _boom_write(fd, data):
        ops_order.append("write")
        raise OSError(errno.ENOSPC, "No space left on device")

    def _spy_trunc(fd, length):
        ops_order.append(f"ftruncate:{length}")
        return real_ftruncate(fd, length)

    monkeypatch.setattr(secret_io.os, "write", _boom_write)
    monkeypatch.setattr(secret_io.os, "ftruncate", _spy_trunc)
    with pytest.raises(OSError, match="No space"):
        secret_io.atomic_write_secret(target, "NEW=1\n")
    assert ops_order == ["write"]
    assert target.read_bytes() == b"BOT_PRIVATE_KEY=super_important_key_12345\nEXTRA=1\n"

    # B) Happy EBUSY overwrite writes full content first, THEN truncates to len(data)
    ops_order.clear()

    def _spy_write(fd, data):
        ops_order.append("write")
        return real_write(fd, data)

    monkeypatch.setattr(secret_io.os, "write", _spy_write)
    secret_io.atomic_write_secret(target, "SHORT=1\n")
    assert ops_order == ["write", f"ftruncate:{len(b'SHORT=1\n')}"]
    assert target.read_bytes() == b"SHORT=1\n"


def test_low04a_install_sh_uses_environ_preserving_backslashes_and_traps_exit(tmp_path):
    script = ROOT / "install.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    src = script.read_text(encoding="utf-8")
    assert "trap _cleanup_tmps EXIT" in src
    assert "awk -v" not in src

    # Extract helper definitions up through env_remove_empty and execute under real bash!
    head = src[: src.index("# --------------------------------------------------------------------------------------------- where")]
    env_file_p = tmp_path / ".env"
    env_file_p.write_text("KEEP=1\nEMPTY_KEY=\n", encoding="utf-8")
    test_sh = (
        head
        + '\nenv_set TEST_BS \'a\\nb\\tc\\\\d\'\n'
        + 'env_remove_empty EMPTY_KEY\n'
        + 'GOT=$(env_get TEST_BS)\n'
        + 'printf "%s" "$GOT" > got.txt\n'
    )
    r = subprocess.run(["bash", "-c", test_sh], cwd=str(tmp_path), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "got.txt").read_text(encoding="utf-8") == r"a\nb\tc\\d"
    final_env = env_file_p.read_text(encoding="utf-8")
    assert "EMPTY_KEY=" not in final_env
    assert r"TEST_BS=a\nb\tc\\d" in final_env


def test_low04b_wait_healthy_delta_restarts_and_wizard_ast(tmp_path, monkeypatch):
    # 1. docker_ctl.wait_healthy compares delta restarts (st.restarts - base_restarts) >= 3
    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    (tmp_path / "docker-compose.yml").write_text("services:\n  fly: {}\n")
    monkeypatch.setattr(docker_ctl.time, "sleep", lambda _s: None)

    # Existing lifetime restarts=5, increments by only 1 -> healthy (must NOT fail on cumulative >= 3!)
    seq_ok = iter([
        docker_ctl.ContainerStatus(True, True, "running", "starting", restarts=5),
        docker_ctl.ContainerStatus(True, True, "running", "starting", restarts=6),
        docker_ctl.ContainerStatus(True, True, "running", "healthy", restarts=6),
    ])
    monkeypatch.setattr(docker_ctl, "container_status", lambda *a, **kw: next(seq_ok))
    ok, _ = docker_ctl.wait_healthy(tmp_path, timeout_s=60.0, poll_s=0.0)
    assert ok is True

    # Delta reaches 3 (base=5 -> 8) -> fails cleanly
    seq_fail = iter([
        docker_ctl.ContainerStatus(True, True, "running", "starting", restarts=5),
        docker_ctl.ContainerStatus(True, True, "running", "starting", restarts=7),
        docker_ctl.ContainerStatus(True, True, "running", "starting", restarts=8),
    ])
    monkeypatch.setattr(docker_ctl, "container_status", lambda *a, **kw: next(seq_fail))
    ok2, msg2 = docker_ctl.wait_healthy(tmp_path, timeout_s=60.0, poll_s=0.0)
    assert ok2 is False and "3 times" in msg2

    # 2. Static verification of wizard.py AST + required calls (even when PySide6 is not installed in core venv)
    import ast
    wiz_src = (ROOT / "launcher" / "fly_launcher" / "wizard.py").read_text(encoding="utf-8")
    ast.parse(wiz_src)
    assert "env_file.validate_settings(vals)" in wiz_src
    assert "docker_ctl.check_restart_safety" in wiz_src
    assert "RestartSafetyDialog" in wiz_src


def test_low04b_wizard_validation_and_safety_qt(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QMessageBox
    from fly_launcher import wizard

    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    (tmp_path / "docker-compose.yml").write_text("services:\n  fly: {}\n")
    _app = QApplication.instance() or QApplication([])
    (tmp_path / ".env").write_text(
        "HELIUS_API_KEY=demo_h_123456\nJUPITER_API_KEY=demo_j_123456\nSIGNER_RPC_URL=https://rpc.example.com\n",
        encoding="utf-8",
    )
    wiz = wizard.SetupWizard(tmp_path)
    wiz.page_keys.initializePage()
    warns: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, msg: warns.append(msg))

    # Plaintext remote http:// SIGNER_RPC_URL rejected by validate_settings()
    wiz.page_keys.signer_rpc.setText("http://remote-insecure.example")
    assert wiz.page_keys.validatePage() is False
    assert any("https://" in w for w in warns)

    # Clearing optional SIGNER_RPC_URL clears it cleanly and passes validation
    warns.clear()
    wiz.page_keys.signer_rpc.setText("")
    assert wiz.page_keys.validatePage() is True
    assert wiz.values["SIGNER_RPC_URL"] == ""

    # Wizard _LaunchPage._check_setup_safety runs check_restart_safety when container is running
    safety_calls: list[int] = []
    monkeypatch.setattr(docker_ctl, "container_status", lambda *a, **kw: docker_ctl.ContainerStatus(True, True, "running", "healthy"))
    monkeypatch.setattr(
        docker_ctl, "check_restart_safety",
        lambda repo, window_min=60: safety_calls.append(window_min) or {"safe": False, "unknown_state": False, "unsafe_live": [{"id": 1}]},
    )
    res_running = wiz.page_launch._check_setup_safety()
    assert safety_calls == [60] and res_running["safe"] is False

    # Stopped container skips check_restart_safety and returns safe
    safety_calls.clear()
    monkeypatch.setattr(docker_ctl, "container_status", lambda *a, **kw: docker_ctl.ContainerStatus(False, False, "stopped", "none"))
    res_stopped = wiz.page_launch._check_setup_safety()
    assert safety_calls == [] and res_stopped["safe"] is True
