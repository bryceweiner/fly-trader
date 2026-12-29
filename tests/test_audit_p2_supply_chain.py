"""Audit remediation tests for [CRYPTO-04]: release supply-chain, chain-walking, key-rotation guard,
safe live restarts, atomic cutover, symlink-safe model staging, docker-compose, and bootstrap.sh."""
from __future__ import annotations

import hashlib
import inspect
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "deploy") not in sys.path:
    sys.path.insert(0, str(ROOT / "deploy"))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import fly_update as fu  # noqa: E402
import publish_release as pr  # noqa: E402
from fly_trader.ops import autoupdate as au  # noqa: E402
from fly_trader.ops import release as ops_release  # noqa: E402
from fly_trader.ops import safety_check  # noqa: E402
from fly_trader.ops.supervisor import Supervisor  # noqa: E402


# ---------------------------------------------------------------- helpers
def _gen_key(path: Path) -> tuple[Path, str]:
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(path)], check=True)
    return path, path.with_suffix(".pub").read_text(encoding="utf-8").strip()


def _write_allowed_signers(path: Path, entries: list[tuple[str, str]]) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(f'{principal} namespaces="fly-trader-release" {pub}\n' for principal, pub in entries)
    path.write_text(content, encoding="utf-8")
    return content.encode("utf-8")


def _build_signed_release(
    tmp_path: Path,
    name: str,
    key: Path,
    files: dict[str, bytes],
    *,
    seq: int,
    prev_sha256: str | None = None,
    created_at: int | None = 1_700_000_000,
    git_commit: str = "deadbeef01",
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
    man: dict = {
        "schema": 1,
        "seq": seq,
        "prev_sha256": prev_sha256,
        "git_commit": git_commit,
        "files": entries,
    }
    if created_at is not None:
        man["created_at"] = created_at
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


def _setup_installed_app(
    tmp_path: Path,
    monkeypatch,
    signers_entries: list[tuple[str, str]],
    *,
    seq: int = 10,
    manifest_raw: bytes | None = None,
    created_at: int | None = 1_700_000_000,
    lagging: bool = False,
) -> tuple[Path, str]:
    app = tmp_path / "app"
    (app / "deploy").mkdir(parents=True, exist_ok=True)
    (app / "release").mkdir(parents=True, exist_ok=True)
    (app / "data").mkdir(parents=True, exist_ok=True)
    (app / "deploy" / "fly_update.py").write_text((ROOT / "deploy" / "fly_update.py").read_text(encoding="utf-8"), encoding="utf-8")
    _write_allowed_signers(app / "release" / "allowed_signers", signers_entries)

    if manifest_raw is None:
        man = {"schema": 1, "seq": seq, "prev_sha256": None, "files": []}
        if created_at is not None:
            man["created_at"] = created_at
        manifest_raw = json.dumps(man, sort_keys=True).encode("utf-8")
    msha = hashlib.sha256(manifest_raw).hexdigest()
    rec: dict = {"seq": seq, "manifest_sha256": msha}
    if created_at is not None:
        rec["created_at"] = created_at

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

    au.RELEASE_FILE.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    au.record("a" * 40)
    if not lagging:
        (app / "release.json").write_bytes(manifest_raw)
    return app, msha


def _http_from_map(url_map: dict[str, bytes]):
    """Build a fake fly_update.http that resolves paths relative to /resolve/<sha>/ or raises HTTP 404."""
    def _fake_http(url: str, dest: Path | None = None, timeout: int = 120, max_bytes: int | None = None) -> bytes:
        marker = "/resolve/"
        idx = url.index(marker) + len(marker)
        _, rel = url[idx:].split("/", 1)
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


# ---------------------------------------------------------------- 1. publish_release archiving
def test_publish_release_archives_signed_manifests_and_preserves_chain(tmp_path):
    bryce_k, bryce_pub = _gen_key(tmp_path / "bryce")
    signers_bytes = _write_allowed_signers(tmp_path / "as", [("bryce", bryce_pub)])
    m10, raw10, sig10, _ = _build_signed_release(
        tmp_path, "r10", bryce_k, {"release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v10"},
        seq=10, prev_sha256=None, created_at=1_700_000_000, git_commit="commit0010",
    )
    sha10 = hashlib.sha256(raw10).hexdigest()
    m11, raw11, sig11, _ = _build_signed_release(
        tmp_path, "r11", bryce_k, {"release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v11"},
        seq=11, prev_sha256=sha10, created_at=1_700_000_100, git_commit="commit0011",
    )
    sha11 = hashlib.sha256(raw11).hexdigest()

    # Step 1: stage release 10 into staged dir
    st10 = tmp_path / "staged10"
    st10.mkdir()
    entry10 = pr.archive_release(st10, m10, raw10, sig10, existing_chain=[])
    assert (st10 / "releases" / "release-10.json").read_bytes() == raw10
    assert (st10 / "releases" / "release-10.json.sig").read_bytes() == sig10
    assert entry10 == {
        "seq": 10,
        "sha256": sha10,
        "prev_sha256": None,
        "created_at": 1_700_000_000,
        "git_commit": "commit0010",
    }

    # Step 2: simulate remote HF containing release 10 archive + release_chain.jsonl; publish release 11
    remote = {
        "release.json": raw10,
        "release.json.sig": sig10,
        "releases/release-10.json": raw10,
        "releases/release-10.json.sig": sig10,
        "release_chain.jsonl": (st10 / "release_chain.jsonl").read_bytes(),
        "fly_trader/x.py": b"v10",
    }
    st11 = tmp_path / "staged11"
    st11.mkdir()
    existing_chain = pr.fetch_existing_archive(
        "test/repo",
        st11,
        prev_seq=10,
        list_files_fn=lambda: list(remote.keys()),
        fetch_bytes_fn=lambda rel, allow_404=False: remote.get(rel),
    )
    entry11 = pr.archive_release(st11, m11, raw11, sig11, existing_chain=existing_chain)
    assert entry11["sha256"] == sha11 and entry11["prev_sha256"] == sha10
    # Both seq 10 and seq 11 archived artifacts are present in st11 (surviving delete_patterns=["*"])
    assert (st11 / "releases" / "release-10.json").read_bytes() == raw10
    assert (st11 / "releases" / "release-10.json.sig").read_bytes() == sig10
    assert (st11 / "releases" / "release-11.json").read_bytes() == raw11
    assert (st11 / "releases" / "release-11.json.sig").read_bytes() == sig11
    chain_rows = pr.parse_release_chain((st11 / "release_chain.jsonl").read_bytes())
    assert [r["seq"] for r in chain_rows] == [10, 11]
    assert chain_rows[1]["prev_sha256"] == chain_rows[0]["sha256"]

    # Step 3: backfill migration when remote predates releases/ folder
    legacy_remote = {"release.json": raw10, "release.json.sig": sig10}
    st_mig = tmp_path / "staged_mig"
    st_mig.mkdir()
    mig_chain = pr.fetch_existing_archive(
        "test/repo",
        st_mig,
        prev_seq=10,
        list_files_fn=lambda: list(legacy_remote.keys()),
        fetch_bytes_fn=lambda rel, allow_404=False: legacy_remote.get(rel),
    )
    assert (st_mig / "releases" / "release-10.json").read_bytes() == raw10
    assert (st_mig / "releases" / "release-10.json.sig").read_bytes() == sig10
    assert len(mig_chain) == 1 and mig_chain[0]["seq"] == 10

    # Step 4: resolve_wallet_skill_table rejects traversal names
    wt = tmp_path / "wt"
    (wt / "models" / "wallet_skill").mkdir(parents=True)
    with pytest.raises(SystemExit, match="invalid"):
        pr.resolve_wallet_skill_table(wt, "../etc/passwd", None, fu)


# ---------------------------------------------------------------- 2. Missed-release chain walking
def test_missed_release_chain_walk_seq10_to_seq12_succeeds_and_broken_chain_refuses(tmp_path, monkeypatch):
    bryce_k, bryce_pub = _gen_key(tmp_path / "bryce")
    rec_k, rec_pub = _gen_key(tmp_path / "recovery")
    evil_k, _ = _gen_key(tmp_path / "evil")
    entries = [("bryce", bryce_pub), ("bryce-recovery", rec_pub)]
    signers_bytes = _write_allowed_signers(tmp_path / "as_init", entries)

    m10, raw10, _, _ = _build_signed_release(
        tmp_path, "rel10", bryce_k, {"release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v10"},
        seq=10, prev_sha256=None, created_at=1_700_000_000,
    )
    app, sha10 = _setup_installed_app(tmp_path, monkeypatch, entries, seq=10, manifest_raw=raw10, created_at=1_700_000_000)

    m11, raw11, sig11, _ = _build_signed_release(
        tmp_path, "rel11", bryce_k, {"release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v11"},
        seq=11, prev_sha256=sha10, created_at=1_700_000_100,
    )
    sha11 = hashlib.sha256(raw11).hexdigest()
    m12, raw12, sig12, _ = _build_signed_release(
        tmp_path, "rel12", bryce_k, {"release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v12"},
        seq=12, prev_sha256=sha11, created_at=1_700_000_200,
    )

    installed_fu = au._verifier()
    blobs = {
        "release.json": raw12,
        "release.json.sig": sig12,
        "releases/release-11.json": raw11,
        "releases/release-11.json.sig": sig11,
        "release/allowed_signers": signers_bytes,
        "fly_trader/x.py": b"v12",
    }
    monkeypatch.setattr(installed_fu, "http", _http_from_map(blobs))
    monkeypatch.setattr(au, "_FU", installed_fu)

    # A) Node at seq=10 walks signed seq=11 -> seq=12 over HTTP and upgrades cleanly!
    got_m, got_d, got_raw, got_who = au.fetch_verified("b" * 40)
    assert got_m["seq"] == 12 and got_who == "bryce" and got_raw == raw12
    assert (got_d / "fly_trader" / "x.py").read_bytes() == b"v12"

    # B) Works via injectable fetch_release_fn even when releases/ is omitted from HTTP map
    blobs_no_archive = {k: v for k, v in blobs.items() if not k.startswith("releases/")}
    monkeypatch.setattr(installed_fu, "http", _http_from_map(blobs_no_archive))
    got_m2, _, _, got_who2 = au.fetch_verified("b" * 40, fetch_release_fn=lambda k: (raw11, sig11) if k == 11 else (_ for _ in ()).throw(FileNotFoundError(k)))
    assert got_m2["seq"] == 12 and got_who2 == "bryce"

    # C) Missing intermediate release 11 (HTTP 404) refuses with prev_sha256 mismatch
    with pytest.raises(au.Refused, match="prev_sha256 mismatch"):
        au.fetch_verified("b" * 40)

    # D) Broken chain (seq=11 points to wrong prev_sha256) refuses with prev_sha256 mismatch
    _, bad11_raw, bad11_sig, _ = _build_signed_release(
        tmp_path, "rel11_badprev", bryce_k, {"release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v11"},
        seq=11, prev_sha256="f" * 64, created_at=1_700_000_100,
    )
    _, r12_from_bad, s12_from_bad, _ = _build_signed_release(
        tmp_path, "rel12_badprev", bryce_k, {"release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v12"},
        seq=12, prev_sha256=hashlib.sha256(bad11_raw).hexdigest(), created_at=1_700_000_200,
    )
    monkeypatch.setattr(installed_fu, "http", _http_from_map({
        "release.json": r12_from_bad,
        "release.json.sig": s12_from_bad,
        "releases/release-11.json": bad11_raw,
        "releases/release-11.json.sig": bad11_sig,
        "release/allowed_signers": signers_bytes,
        "fly_trader/x.py": b"v12",
    }))
    with pytest.raises(au.Refused, match="prev_sha256 mismatch"):
        au.fetch_verified("c" * 40)

    # E) Forged intermediate release 11 signed by evil key refuses signature verification
    _, evil11_raw, evil11_sig, _ = _build_signed_release(
        tmp_path, "rel11_evil", evil_k, {"release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v11"},
        seq=11, prev_sha256=sha10, created_at=1_700_000_100,
    )
    monkeypatch.setattr(installed_fu, "http", _http_from_map({
        **blobs,
        "releases/release-11.json": evil11_raw,
        "releases/release-11.json.sig": evil11_sig,
    }))
    with pytest.raises(au.Refused, match="does NOT verify"):
        au.fetch_verified("d" * 40)


def test_transient_intermediate_fetch_error_does_not_mark_head_bad(tmp_path, monkeypatch):
    bryce_k, bryce_pub = _gen_key(tmp_path / "bryce")
    entries = [("bryce", bryce_pub)]
    signers_bytes = _write_allowed_signers(tmp_path / "as_init", entries)

    _, raw10, _, _ = _build_signed_release(
        tmp_path, "t10", bryce_k, {"release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v10"},
        seq=10, prev_sha256=None, created_at=1_700_000_000,
    )
    _, sha10 = _setup_installed_app(tmp_path, monkeypatch, entries, seq=10, manifest_raw=raw10, created_at=1_700_000_000)
    _, raw11, sig11, _ = _build_signed_release(
        tmp_path, "t11", bryce_k, {"release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v11"},
        seq=11, prev_sha256=sha10, created_at=1_700_000_100,
    )
    sha11 = hashlib.sha256(raw11).hexdigest()
    _, raw12, sig12, _ = _build_signed_release(
        tmp_path, "t12", bryce_k, {"release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v12"},
        seq=12, prev_sha256=sha11, created_at=1_700_000_200,
    )

    installed_fu = au._verifier()
    fail_transient = {"on": True}
    blobs = {
        "release.json": raw12,
        "release.json.sig": sig12,
        "releases/release-11.json": raw11,
        "releases/release-11.json.sig": sig11,
        "release/allowed_signers": signers_bytes,
        "fly_trader/x.py": b"v12",
    }
    base_http = _http_from_map(blobs)

    def _flaky_http(url: str, dest: Path | None = None, timeout: int = 120, max_bytes: int | None = None) -> bytes:
        if fail_transient["on"] and "releases/release-11.json" in url:
            raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, io.BytesIO(b"busy"))
        return base_http(url, dest=dest, timeout=timeout, max_bytes=max_bytes)

    monkeypatch.setattr(installed_fu, "http", _flaky_http)
    monkeypatch.setattr(au, "_FU", installed_fu)

    head_sha = "e" * 40
    sentinel_proc = SimpleNamespace(poll=lambda: None)
    out = au.update(head_sha, sentinel_proc)
    assert out is sentinel_proc
    assert head_sha not in au.bad()  # CRITICAL: transient 503 MUST NOT permanently mark head bad!

    # Once network recovers, same head_sha verifies and applies cleanly
    fail_transient["on"] = False
    applied = []
    monkeypatch.setattr(au, "_apply_verified", lambda sha, seq, d, raw, who, proc, record_rev=True: applied.append((sha, seq, who)) or "new-proc")
    out2 = au.update(head_sha, sentinel_proc)
    assert out2 == "new-proc" and applied == [(head_sha, 12, "bryce")]


# ---------------------------------------------------------------- 3. created_at monotonicity & persistence
def test_created_at_monotonicity_enforced_and_persisted(tmp_path, monkeypatch):
    bryce_k, bryce_pub = _gen_key(tmp_path / "bryce")
    entries = [("bryce", bryce_pub)]
    signers_bytes = _write_allowed_signers(tmp_path / "as_init", entries)

    _, raw10, _, _ = _build_signed_release(
        tmp_path, "c10", bryce_k, {"release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v10"},
        seq=10, prev_sha256=None, created_at=1_700_001_000,
    )
    _, sha10 = _setup_installed_app(tmp_path, monkeypatch, entries, seq=10, manifest_raw=raw10, created_at=1_700_001_000)
    installed_fu = au._verifier()
    monkeypatch.setattr(au, "_FU", installed_fu)

    # Backdated direct release -> refused
    _, raw11_old, sig11_old, _ = _build_signed_release(
        tmp_path, "c11_old", bryce_k, {"release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v11"},
        seq=11, prev_sha256=sha10, created_at=1_700_000_999,
    )
    monkeypatch.setattr(installed_fu, "http", _http_from_map({
        "release.json": raw11_old, "release.json.sig": sig11_old,
        "release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v11",
    }))
    with pytest.raises(au.Refused, match="created_at"):
        au.fetch_verified("1" * 40)

    # Missing created_at when installed recorded created_at -> refused
    _, raw11_none, sig11_none, _ = _build_signed_release(
        tmp_path, "c11_none", bryce_k, {"release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v11"},
        seq=11, prev_sha256=sha10, created_at=None,
    )
    monkeypatch.setattr(installed_fu, "http", _http_from_map({
        "release.json": raw11_none, "release.json.sig": sig11_none,
        "release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v11",
    }))
    with pytest.raises(au.Refused, match="created_at"):
        au.fetch_verified("2" * 40)

    # Backdated across intermediate link (10@1000 -> 11@1200 -> 12@1150) -> refused
    _, raw11_ok, sig11_ok, _ = _build_signed_release(
        tmp_path, "c11_ok", bryce_k, {"release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v11"},
        seq=11, prev_sha256=sha10, created_at=1_700_001_200,
    )
    sha11 = hashlib.sha256(raw11_ok).hexdigest()
    _, raw12_back, sig12_back, _ = _build_signed_release(
        tmp_path, "c12_back", bryce_k, {"release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v12"},
        seq=12, prev_sha256=sha11, created_at=1_700_001_150,
    )
    monkeypatch.setattr(installed_fu, "http", _http_from_map({
        "release.json": raw12_back, "release.json.sig": sig12_back,
        "releases/release-11.json": raw11_ok, "releases/release-11.json.sig": sig11_ok,
        "release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v12",
    }))
    with pytest.raises(au.Refused, match="created_at"):
        au.fetch_verified("3" * 40)

    # Forward monotonic created_at -> accepted and persisted by _apply_verified
    monkeypatch.setattr(installed_fu, "http", _http_from_map({
        "release.json": raw11_ok, "release.json.sig": sig11_ok,
        "release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v11",
    }))
    m, d, raw, who = au.fetch_verified("4" * 40)
    assert m["seq"] == 11 and m["created_at"] == 1_700_001_200

    monkeypatch.setattr(safety_check, "positions_near_exit", lambda *a, **k: {"safe": True, "all_safe": True, "unknown_state": False, "unsafe_live": [], "in_flight": []})
    monkeypatch.setattr(au, "stop_console", lambda p: None)
    monkeypatch.setattr(au, "backup", lambda: None)
    monkeypatch.setattr(au, "install_tree", lambda src: None)
    monkeypatch.setattr(au, "reinstall", lambda: None)
    monkeypatch.setattr(au, "bootstrap", lambda: None)
    monkeypatch.setattr(au, "start_console", lambda: "started-proc")
    monkeypatch.setattr(au, "healthy", lambda: True)
    monkeypatch.setattr(au, "keep_only", lambda src, **kw: None)
    assert au._apply_verified("4" * 40, 11, d, raw, who, None) == "started-proc"
    persisted = json.loads(au.RELEASE_FILE.read_text(encoding="utf-8"))
    assert persisted["seq"] == 11 and persisted["created_at"] == 1_700_001_200


# ---------------------------------------------------------------- 4. 1-signer normal + bryce-recovery rotation guard
def test_one_signer_normal_release_and_recovery_guard_on_allowed_signers(tmp_path, monkeypatch):
    bryce_k, bryce_pub = _gen_key(tmp_path / "bryce")
    bryce2_k, bryce2_pub = _gen_key(tmp_path / "bryce2")
    rec_k, rec_pub = _gen_key(tmp_path / "recovery")
    entries_v1 = [("bryce", bryce_pub), ("bryce-recovery", rec_pub)]
    entries_v2 = [("bryce", bryce2_pub), ("bryce-recovery", rec_pub)]
    signers_v1 = _write_allowed_signers(tmp_path / "as_v1", entries_v1)
    signers_v2 = _write_allowed_signers(tmp_path / "as_v2", entries_v2)

    _, raw10, _, _ = _build_signed_release(
        tmp_path, "k10", bryce_k, {"release/allowed_signers": signers_v1, "fly_trader/x.py": b"v10"},
        seq=10, prev_sha256=None, created_at=1_700_000_000,
    )
    _, sha10 = _setup_installed_app(tmp_path, monkeypatch, entries_v1, seq=10, manifest_raw=raw10, created_at=1_700_000_000)
    installed_fu = au._verifier()
    monkeypatch.setattr(au, "_FU", installed_fu)

    # 1. Normal 1-signer release signed by bryce (allowed_signers unchanged) -> ACCEPTED
    _, raw11_norm, sig11_norm, _ = _build_signed_release(
        tmp_path, "k11_norm", bryce_k, {"release/allowed_signers": signers_v1, "fly_trader/x.py": b"v11"},
        seq=11, prev_sha256=sha10, created_at=1_700_000_100,
    )
    monkeypatch.setattr(installed_fu, "http", _http_from_map({
        "release.json": raw11_norm, "release.json.sig": sig11_norm,
        "release/allowed_signers": signers_v1, "fly_trader/x.py": b"v11",
    }))
    m_ok, _, _, who_ok = au.fetch_verified("a1" * 20)
    assert m_ok["seq"] == 11 and who_ok == "bryce"

    # 2. Normal 1-signer release signed by bryce-recovery -> ACCEPTED
    _, raw11_rec_norm, sig11_rec_norm, _ = _build_signed_release(
        tmp_path, "k11_rec_norm", rec_k, {"release/allowed_signers": signers_v1, "fly_trader/x.py": b"v11r"},
        seq=11, prev_sha256=sha10, created_at=1_700_000_100,
    )
    monkeypatch.setattr(installed_fu, "http", _http_from_map({
        "release.json": raw11_rec_norm, "release.json.sig": sig11_rec_norm,
        "release/allowed_signers": signers_v1, "fly_trader/x.py": b"v11r",
    }))
    m_rec, _, _, who_rec = au.fetch_verified("a2" * 20)
    assert m_rec["seq"] == 11 and who_rec == "bryce-recovery"

    # 3. Release modifying release/allowed_signers signed ONLY by hot key bryce -> REFUSED!
    _, raw11_hijack, sig11_hijack, _ = _build_signed_release(
        tmp_path, "k11_hijack", bryce_k, {"release/allowed_signers": signers_v2, "fly_trader/x.py": b"v11"},
        seq=11, prev_sha256=sha10, created_at=1_700_000_100,
    )
    monkeypatch.setattr(installed_fu, "http", _http_from_map({
        "release.json": raw11_hijack, "release.json.sig": sig11_hijack,
        "release/allowed_signers": signers_v2, "fly_trader/x.py": b"v11",
    }))
    with pytest.raises(au.Refused, match="bryce-recovery"):
        au.fetch_verified("a3" * 20)

    # 4. Release modifying release/allowed_signers signed by bryce-recovery -> ACCEPTED (still 1 signature!)
    _, raw11_rot, sig11_rot, _ = _build_signed_release(
        tmp_path, "k11_rot", rec_k, {"release/allowed_signers": signers_v2, "fly_trader/x.py": b"v11"},
        seq=11, prev_sha256=sha10, created_at=1_700_000_100,
    )
    monkeypatch.setattr(installed_fu, "http", _http_from_map({
        "release.json": raw11_rot, "release.json.sig": sig11_rot,
        "release/allowed_signers": signers_v2, "fly_trader/x.py": b"v11",
    }))
    m_rot, _, _, who_rot = au.fetch_verified("a4" * 20)
    assert m_rot["seq"] == 11 and who_rot == "bryce-recovery"

    # 5. Stepwise key rotation across missed release: seq 10 -> seq 11 (bryce-recovery rotates bryce -> bryce2) -> seq 12 (signed by bryce2)
    sha11_rot = hashlib.sha256(raw11_rot).hexdigest()
    _, raw12_rot, sig12_rot, _ = _build_signed_release(
        tmp_path, "k12_rot", bryce2_k, {"release/allowed_signers": signers_v2, "fly_trader/x.py": b"v12"},
        seq=12, prev_sha256=sha11_rot, created_at=1_700_000_200,
    )
    monkeypatch.setattr(installed_fu, "http", _http_from_map({
        "release.json": raw12_rot, "release.json.sig": sig12_rot,
        "releases/release-11.json": raw11_rot, "releases/release-11.json.sig": sig11_rot,
        "release/allowed_signers": signers_v2, "fly_trader/x.py": b"v12",
    }))
    m12_ok, _, _, who12_ok = au.fetch_verified("a5" * 20)
    assert m12_ok["seq"] == 12 and who12_ok == "bryce"


# ---------------------------------------------------------------- 5. Safe live restarts (_apply_verified gate)
def test_apply_verified_defers_when_positions_near_exit_and_retries_when_safe(tmp_path, monkeypatch):
    bryce_k, bryce_pub = _gen_key(tmp_path / "bryce")
    entries = [("bryce", bryce_pub)]
    _setup_installed_app(tmp_path, monkeypatch, entries, seq=10, created_at=1_700_000_000)
    _, raw11, _, d11 = _build_signed_release(
        tmp_path, "s11", bryce_k, {"fly_trader/x.py": b"v11"},
        seq=11, prev_sha256=None, created_at=1_700_000_500,
    )

    events: list[str] = []
    monkeypatch.setattr(au, "stop_console", lambda p: events.append("stop"))
    monkeypatch.setattr(au, "backup", lambda: events.append("backup"))
    monkeypatch.setattr(au, "install_tree", lambda src: events.append("install"))
    monkeypatch.setattr(au, "reinstall", lambda: events.append("reinstall"))
    monkeypatch.setattr(au, "bootstrap", lambda: events.append("bootstrap"))
    monkeypatch.setattr(au, "start_console", lambda: events.append("start") or "new-console")
    monkeypatch.setattr(au, "healthy", lambda: True)
    monkeypatch.setattr(au, "keep_only", lambda src, **kw: events.append("keep_only"))

    sha = "9" * 40
    au.save_pending({"sha": sha, "seq": 11, "manifest_sha256": hashlib.sha256(raw11).hexdigest(), "due_at": 100.0})
    existing_proc = SimpleNamespace(poll=lambda: None)

    # Case 1: Live open position within 60 min of exit -> MUST defer
    monkeypatch.setattr(
        safety_check,
        "positions_near_exit",
        lambda *a, **k: {
            "safe": False,
            "all_safe": False,
            "unknown_state": False,
            "window_min": 60,
            "unsafe_live": [{"table": "positions", "id": 7, "minutes_to_exit": 14.5}],
            "in_flight": [],
        },
    )
    res = au._apply_verified(sha, 11, d11, raw11, "bryce", existing_proc)
    assert res is existing_proc
    assert events == []
    assert sha not in au.bad()
    assert au.load_pending().get("sha") == sha  # pending release retained, not dropped!
    assert au.load_pending().get("deferred_until", 0) > time.time()

    # Case 2: DB unknown state (fail-closed) -> MUST defer
    monkeypatch.setattr(
        safety_check,
        "positions_near_exit",
        lambda *a, **k: {"safe": False, "unknown_state": True, "error": "OperationalError: db unreachable", "unsafe_live": [], "in_flight": []},
    )
    res2 = au._apply_verified(sha, 11, d11, raw11, "bryce", existing_proc)
    assert res2 is existing_proc and events == [] and sha not in au.bad()

    # Case 3: Once positions close (safe=True) -> applies cleanly!
    monkeypatch.setattr(
        safety_check,
        "positions_near_exit",
        lambda *a, **k: {"safe": True, "all_safe": True, "unknown_state": False, "unsafe_live": [], "in_flight": [], "paper_within_window": []},
    )
    res3 = au._apply_verified(sha, 11, d11, raw11, "bryce", existing_proc)
    assert res3 == "new-console"
    assert events == ["stop", "backup", "install", "reinstall", "bootstrap", "start", "keep_only"]
    assert au.load_pending() == {}
    assert au.installed() == sha


# ---------------------------------------------------------------- 6. stop_console grace timeout >= 150s
def test_stop_console_default_grace_timeout_exceeds_supervisor_stop_all():
    stop_console_default = inspect.signature(au.stop_console).parameters["grace_s"].default
    sup_stop_all_default = inspect.signature(Supervisor.stop_all).parameters["grace_s"].default
    assert stop_console_default >= 150.0
    assert stop_console_default > sup_stop_all_default

    waits: list[float] = []

    class _FakeProc:
        def poll(self):
            return None

        def terminate(self):
            waits.append(-1.0)

        def wait(self, timeout):
            waits.append(timeout)

    au.stop_console(_FakeProc())
    assert waits == [-1.0, stop_console_default]


# ---------------------------------------------------------------- 7. healthy() JSON API + time.monotonic()
def test_healthy_probes_json_api_meta_and_uses_monotonic_clock(monkeypatch):
    probed_urls: list[str] = []
    mono = {"t": 1000.0}
    wall = {"t": 1_700_000_000.0}

    def _fake_monotonic():
        return mono["t"]

    def _fake_sleep(dt):
        mono["t"] += dt
        # Simulate severe NTP wall-clock jump backward during sleep
        wall["t"] -= 36000.0

    monkeypatch.setattr(au.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(au.time, "time", lambda: (_ for _ in ()).throw(AssertionError("healthy() must not call time.time()")))
    monkeypatch.setattr(au.time, "sleep", _fake_sleep)

    class _FakeResp:
        def __init__(self, status: int, body: bytes):
            self.status = status
            self._body = body

        def read(self, n: int = -1) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    # Case A: Static HTML SPA 200 MUST NOT count as healthy; must terminate after monotonic timeout
    def _html_urlopen(req, timeout=5):
        probed_urls.append(req.full_url if hasattr(req, "full_url") else str(req))
        return _FakeResp(200, b"<!doctype html><html><body>SPA</body></html>")

    monkeypatch.setattr(au.urllib.request, "urlopen", _html_urlopen)
    assert au.healthy(timeout_s=10.0, poll_s=5.0) is False
    assert all(u.endswith("/api/meta") for u in probed_urls)
    assert mono["t"] >= 1010.0

    # Case B: JSON error payload {"ok": false} MUST NOT count as healthy
    mono["t"] = 2000.0
    monkeypatch.setattr(au.urllib.request, "urlopen", lambda req, timeout=5: _FakeResp(200, b'{"ok": false, "error": "db down"}'))
    assert au.healthy(timeout_s=6.0, poll_s=3.0) is False

    # Case C: Valid /api/meta JSON confirms console + DB readiness
    mono["t"] = 3000.0
    probed_urls.clear()
    payload = json.dumps({"pid": 1234, "version": "1.0.0", "versions": {}, "update": {"state": "up_to_date"}}).encode()

    def _ok_urlopen(req, timeout=5):
        probed_urls.append(req.full_url if hasattr(req, "full_url") else str(req))
        return _FakeResp(200, payload)

    monkeypatch.setattr(au.urllib.request, "urlopen", _ok_urlopen)
    assert au.healthy(timeout_s=10.0, poll_s=1.0) is True
    assert len(probed_urls) == 1 and probed_urls[0].endswith("/api/meta")


# ---------------------------------------------------------------- 8. install_tree() atomic staging + rollback
def test_install_tree_stages_first_and_preserves_app_on_mid_copy_or_mid_swap_failure(tmp_path, monkeypatch):
    app = tmp_path / "app"
    app.mkdir()
    (app / "fly_trader").mkdir()
    (app / "fly_trader" / "mod.py").write_text("v1_code", encoding="utf-8")
    (app / "README.md").write_text("v1_readme", encoding="utf-8")
    (app / "obsolete.txt").write_text("old_only", encoding="utf-8")
    (app / "data").mkdir()
    (app / "data" / "state.pt").write_text("keep_state", encoding="utf-8")
    (app / ".env").write_text("SECRET=keep", encoding="utf-8")

    rel = tmp_path / "release_new"
    rel.mkdir()
    (rel / "fly_trader").mkdir()
    (rel / "fly_trader" / "mod.py").write_text("v2_code", encoding="utf-8")
    (rel / "README.md").write_text("v2_readme", encoding="utf-8")
    (rel / "new_file.txt").write_text("v2_new", encoding="utf-8")

    monkeypatch.setattr(au, "APP", app)
    monkeypatch.setattr(au, "PREV", tmp_path / "app.prev")

    # A) Mid-copy failure: APP must NEVER have been deleted or modified!
    real_copy2 = shutil.copy2
    calls = {"n": 0}

    def _failing_copy2(src, dst, *a, **kw):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise OSError("simulated disk full mid-copy")
        return real_copy2(src, dst, *a, **kw)

    monkeypatch.setattr(au.shutil, "copy2", _failing_copy2)
    with pytest.raises(OSError, match="disk full"):
        au.install_tree(rel)
    assert (app / "fly_trader" / "mod.py").read_text(encoding="utf-8") == "v1_code"
    assert (app / "README.md").read_text(encoding="utf-8") == "v1_readme"
    assert (app / "obsolete.txt").read_text(encoding="utf-8") == "old_only"
    assert (app / "data" / "state.pt").read_text(encoding="utf-8") == "keep_state"
    assert (app / ".env").read_text(encoding="utf-8") == "SECRET=keep"
    assert not list(tmp_path.glob(".app.new.*"))

    # B) Mid-swap failure: immediate rollback restores every moved entry back to APP!
    monkeypatch.setattr(au.shutil, "copy2", real_copy2)
    real_rename = os.rename
    ren_calls = {"n": 0}

    def _failing_rename(src, dst):
        ren_calls["n"] += 1
        # Fail after moving old entries out and moving 1 new entry in
        if ren_calls["n"] == 4:
            raise OSError("simulated mid-swap rename error")
        return real_rename(src, dst)

    monkeypatch.setattr(au.os, "rename", _failing_rename)
    with pytest.raises(OSError, match="mid-swap"):
        au.install_tree(rel)
    assert (app / "fly_trader" / "mod.py").read_text(encoding="utf-8") == "v1_code"
    assert (app / "README.md").read_text(encoding="utf-8") == "v1_readme"
    assert (app / "obsolete.txt").read_text(encoding="utf-8") == "old_only"
    assert not (app / "new_file.txt").exists()
    assert not list(tmp_path.glob(".app.new.*")) and not list(tmp_path.glob(".app.old.*"))

    # C) Happy path: replaces code cleanly, removes obsolete file, preserves KEEP_OUT
    monkeypatch.setattr(au.os, "rename", real_rename)
    au.install_tree(rel)
    assert (app / "fly_trader" / "mod.py").read_text(encoding="utf-8") == "v2_code"
    assert (app / "README.md").read_text(encoding="utf-8") == "v2_readme"
    assert (app / "new_file.txt").read_text(encoding="utf-8") == "v2_new"
    assert not (app / "obsolete.txt").exists()
    assert (app / "data" / "state.pt").read_text(encoding="utf-8") == "keep_state"
    assert (app / ".env").read_text(encoding="utf-8") == "SECRET=keep"
    assert not list(tmp_path.glob(".app.new.*")) and not list(tmp_path.glob(".app.old.*"))

    # D) Symlink inside release tree is refused without touching APP
    bad_rel = tmp_path / "release_symlink"
    bad_rel.mkdir()
    os.symlink(tmp_path / "app" / ".env", bad_rel / "leak.txt")
    with pytest.raises(au.Refused, match="symlink"):
        au.install_tree(bad_rel)
    assert (app / "fly_trader" / "mod.py").read_text(encoding="utf-8") == "v2_code"
    assert not (app / "leak.txt").exists()


# ---------------------------------------------------------------- 9. boot() uses cached release on head in bad() or CODE_DELAY_S > 0
def test_boot_uses_cached_release_when_head_in_bad_or_code_delay_active(tmp_path, monkeypatch):
    bryce_k, bryce_pub = _gen_key(tmp_path / "bryce")
    entries = [("bryce", bryce_pub)]
    signers_bytes = _write_allowed_signers(tmp_path / "as_init", entries)

    _, raw10, sig10, d10 = _build_signed_release(
        tmp_path, "cached10", bryce_k, {"release/allowed_signers": signers_bytes, "fly_trader/x.py": b"v10"},
        seq=10, prev_sha256=None, created_at=1_700_000_000,
    )
    app, sha10 = _setup_installed_app(
        tmp_path, monkeypatch, entries, seq=10, manifest_raw=raw10, created_at=1_700_000_000, lagging=True,
    )
    # Place verified cached release in STAGE/releases/<seq>-<msha[:12]>
    cache_dir = au.STAGE / "releases" / f"10-{sha10[:12]}"
    shutil.copytree(d10, cache_dir)

    calls: list[str] = []
    monkeypatch.setattr(au, "bootstrap", lambda: calls.append("bootstrap"))
    monkeypatch.setattr(au, "start_console", lambda: calls.append("start_image") or "image-console")

    # Case A: head is in bad() -> MUST call _install_cached_release() instead of booting stale image!
    au.mark_bad("b" * 40)
    monkeypatch.setattr(au, "head_sha", lambda repo=au.REPO: "b" * 40)
    monkeypatch.setattr(au, "_install_cached_release", lambda: calls.append("cached") or "cached-console")
    assert au.boot() == "cached-console"
    assert calls == ["cached"]

    # Case B: CODE_DELAY_S > 0 and head is a new (not-yet-due) release -> MUST boot cached release!
    calls.clear()
    monkeypatch.setattr(au, "CODE_DELAY_S", 86400.0)
    monkeypatch.setattr(au, "head_sha", lambda repo=au.REPO: "c" * 40)
    monkeypatch.setattr(au, "update", lambda sha, proc: (_ for _ in ()).throw(AssertionError("should not block on held head at boot")))
    assert au.boot() == "cached-console"
    assert calls == ["cached"]

    # Case C: End-to-end real _install_cached_release() verifies signature & files and preserves newer pending release
    monkeypatch.undo()
    app2, sha10_2 = _setup_installed_app(
        tmp_path / "e2e", monkeypatch, entries, seq=10, manifest_raw=raw10, created_at=1_700_000_000, lagging=True,
    )
    cache_dir2 = au.STAGE / "releases" / f"10-{sha10_2[:12]}"
    shutil.copytree(d10, cache_dir2)
    au.save_pending({"sha": "c" * 40, "seq": 11, "manifest_sha256": "1" * 64, "due_at": time.time() + 3600})
    monkeypatch.setattr(au, "CODE_DELAY_S", 3600.0)
    monkeypatch.setattr(au, "head_sha", lambda repo=au.REPO: "c" * 40)
    monkeypatch.setattr(safety_check, "positions_near_exit", lambda *a, **k: {"safe": True, "all_safe": True, "unknown_state": False, "unsafe_live": [], "in_flight": []})
    monkeypatch.setattr(au, "reinstall", lambda: None)
    monkeypatch.setattr(au, "bootstrap", lambda: None)
    monkeypatch.setattr(au, "start_console", lambda: "booted-cached-10")
    monkeypatch.setattr(au, "healthy", lambda: True)
    assert au.boot() == "booted-cached-10"
    assert (app2 / "fly_trader" / "x.py").read_bytes() == b"v10"
    assert (app2 / "release.json").read_bytes() == raw10
    # Newer pending seq 11 must remain intact after restoring cached seq 10!
    assert au.load_pending().get("seq") == 11


# ---------------------------------------------------------------- 10. ops/release.py symlink refusal + atomic staging
def test_ops_release_refuses_symlinks_and_stages_connectome_and_wallet_skill_atomically(tmp_path, monkeypatch):
    outside = tmp_path / "outside.txt"
    outside.write_text("sensitive", encoding="utf-8")

    # A) Source symlink in connectome/ refused (live and dangling)
    src_conn = tmp_path / "models" / "connectome"
    dst_conn = tmp_path / "brain" / "connectome"
    src_conn.mkdir(parents=True)
    os.symlink(outside, src_conn / "evil.npz")
    with pytest.raises(ops_release.ReleaseError, match="symlink"):
        ops_release.stage_directory_files(src_conn, dst_conn, label="connectome")
    (src_conn / "evil.npz").unlink()

    os.symlink(tmp_path / "nonexistent", src_conn / "dangling.npz")
    with pytest.raises(ops_release.ReleaseError, match="symlink"):
        ops_release.stage_directory_files(src_conn, dst_conn, label="connectome")
    (src_conn / "dangling.npz").unlink()

    # B) Destination file symlink in connectome/ refused (never overwrites target)
    (src_conn / "graph.npz").write_bytes(b"npz-payload")
    dst_conn.mkdir(parents=True, exist_ok=True)
    os.symlink(outside, dst_conn / "graph.npz")
    with pytest.raises(ops_release.ReleaseError, match="symlink"):
        ops_release.stage_directory_files(src_conn, dst_conn, label="connectome")
    assert outside.read_text(encoding="utf-8") == "sensitive"
    (dst_conn / "graph.npz").unlink()

    # C) Destination directory symlink refused
    dst_conn_link = tmp_path / "brain" / "connectome_link"
    os.symlink(tmp_path, dst_conn_link)
    with pytest.raises(ops_release.ReleaseError, match="symlink"):
        ops_release.stage_directory_files(src_conn, dst_conn_link, label="connectome")

    # D) wallet_skill source & destination symlink refusal
    src_ws = tmp_path / "models" / "wallet_skill"
    dst_ws = tmp_path / "corpus" / "wallet_skill"
    src_ws.mkdir(parents=True)
    os.symlink(outside, src_ws / "config.json")
    with pytest.raises(ops_release.ReleaseError, match="symlink"):
        ops_release.stage_directory_files(src_ws, dst_ws, label="wallet_skill", skip_names={"TABLE"})
    (src_ws / "config.json").unlink()

    (src_ws / "config.json").write_text('{"k": 1}\n', encoding="utf-8")
    (src_ws / "TABLE").write_text("2026-12-13.parquet\n", encoding="utf-8")
    dst_ws.mkdir(parents=True, exist_ok=True)
    os.symlink(outside, dst_ws / "config.json")
    with pytest.raises(ops_release.ReleaseError, match="symlink"):
        ops_release.stage_directory_files(src_ws, dst_ws, label="wallet_skill", skip_names={"TABLE"})
    assert outside.read_text(encoding="utf-8") == "sensitive"
    (dst_ws / "config.json").unlink()

    # E) Atomic staging via os.replace (verifies temp file + os.replace and no leftover .part files)
    replace_calls: list[tuple[str, str]] = []
    real_replace = os.replace

    def _spy_replace(src, dst):
        assert ".part" in Path(src).name
        replace_calls.append((str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(ops_release.os, "replace", _spy_replace)
    written_c = ops_release.stage_directory_files(src_conn, dst_conn, label="connectome", skip_unchanged=True)
    written_w = ops_release.stage_directory_files(src_ws, dst_ws, label="wallet_skill", skip_names={"TABLE"})
    assert written_c == [dst_conn / "graph.npz"]
    assert written_w == [dst_ws / "config.json"]
    assert not (dst_ws / "TABLE").exists()
    assert len(replace_calls) == 2
    assert not list(dst_conn.glob("*.part")) and not list(dst_ws.glob("*.part"))

    # F) End-to-end apply_release() refuses symlinks anywhere under models/
    rdir = tmp_path / "full_rel"
    (rdir / "models" / "connectome").mkdir(parents=True)
    (rdir / "seed").mkdir(parents=True)
    (rdir / "seed" / "release_seed.json").write_text(json.dumps({"seq": 1, "snapshots": []}), encoding="utf-8")
    os.symlink(outside, rdir / "models" / "connectome" / "sneaky.npz")
    saved = sys.modules.pop("fly_trader.train.selector", None)
    try:
        with pytest.raises(ops_release.ReleaseError, match="symlink"):
            ops_release.apply_release(rdir)
    finally:
        if saved is not None:
            sys.modules["fly_trader.train.selector"] = saved


# ---------------------------------------------------------------- 11. docker-compose.yml & docker/bootstrap.sh
def test_docker_compose_preserves_ootb_defaults_and_supports_password_override():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert 'user: "0:0"' in compose
    assert "./.env:/app/.env" in compose
    assert "POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:-fly}" in compose
    assert "DATABASE_URL: postgresql://fly:${POSTGRES_PASSWORD:-fly}@db:5432/fly_trader" in compose


def _extract_bootstrap_wallet_skill_block() -> str:
    lines = (ROOT / "docker" / "bootstrap.sh").read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith('T=""') or l.startswith("T=$("))
    end = next(i for i, l in enumerate(lines) if "models/geometry/*" in l)
    return "set -e\n" + "\n".join(lines[start:end]) + "\n"


def test_bootstrap_sh_validates_table_strictly_and_parses_sha256sum_column1(tmp_path):
    block = _extract_bootstrap_wallet_skill_block()

    def _run_block(work: Path, table_text: str, sha_text: str, mock_payload: bytes = b"parquet-bytes") -> subprocess.CompletedProcess:
        (work / "models" / "wallet_skill").mkdir(parents=True, exist_ok=True)
        (work / "data" / "corpus" / "wallet_skill").mkdir(parents=True, exist_ok=True)
        (work / "models" / "wallet_skill" / "TABLE").write_text(table_text, encoding="utf-8")
        (work / "models" / "wallet_skill" / "TABLE.sha256").write_text(sha_text, encoding="utf-8")
        bin_dir = work / "bin"
        bin_dir.mkdir(exist_ok=True)
        payload_file = work / "payload.bin"
        payload_file.write_bytes(mock_payload)
        curl_log = work / "curl_called"
        curl_stub = bin_dir / "curl"
        curl_stub.write_text(
            "#!/bin/sh\n"
            f'echo "$@" >> "{curl_log}"\n'
            'out=""\n'
            'while [ $# -gt 0 ]; do\n'
            '  if [ "$1" = "-o" ]; then out="$2"; shift 2; continue; fi\n'
            '  shift\n'
            'done\n'
            f'cp "{payload_file}" "$out"\n',
            encoding="utf-8",
        )
        curl_stub.chmod(stat.S_IRWXU)
        env = {**os.environ, "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}"}
        return subprocess.run(["sh", "-c", block], cwd=str(work), env=env, capture_output=True, text=True)

    valid_payload = b"real-wallet-skill-parquet-data\n"
    valid_hash = hashlib.sha256(valid_payload).hexdigest()

    # 1. Path traversal & shell metachars in TABLE MUST fail closed without calling curl
    for bad_table in ("../etc/passwd\n", "a/b.parquet\n", "foo;id\n", "$(whoami)\n", "2026-12-13.parquet\n../evil\n", "-rf\n", ".hidden\n"):
        w = tmp_path / f"bad_{abs(hash(bad_table))}"
        r = _run_block(w, bad_table, valid_hash + "\n", valid_payload)
        assert r.returncode != 0, f"expected refusal for {bad_table!r}"
        assert not (w / "curl_called").exists(), f"curl must not run for invalid TABLE {bad_table!r}"

    # 2. Valid TABLE (production date-parquet format) with sha256sum `<hash>  <filename>` format succeeds!
    w_ok = tmp_path / "ok_sha256sum_fmt"
    r_ok = _run_block(w_ok, "2026-12-13.parquet\n", f"{valid_hash}  2026-12-13.parquet\n", valid_payload)
    assert r_ok.returncode == 0, r_ok.stderr
    assert (w_ok / "data" / "corpus" / "wallet_skill" / "2026-12-13.parquet").read_bytes() == valid_payload
    assert not (w_ok / "data" / "corpus" / "wallet_skill" / "2026-12-13.parquet.part").exists()

    # 3. Valid TABLE (`^[a-z0-9_]+$` plain identifier) with uppercase sha256sum format also succeeds!
    w_plain = tmp_path / "ok_plain"
    r_plain = _run_block(w_plain, "wallet_skill_v1\n", f"{valid_hash.upper()}  *wallet_skill_v1\n", valid_payload)
    assert r_plain.returncode == 0, r_plain.stderr
    assert (w_plain / "data" / "corpus" / "wallet_skill" / "wallet_skill_v1").read_bytes() == valid_payload

    # 4. Hash mismatch removes .part and leaves destination absent
    w_mismatch = tmp_path / "mismatch"
    r_mis = _run_block(w_mismatch, "2026-12-13.parquet\n", f"{'0' * 64}  2026-12-13.parquet\n", valid_payload)
    assert r_mis.returncode == 0
    assert not (w_mismatch / "data" / "corpus" / "wallet_skill" / "2026-12-13.parquet").exists()
    assert not (w_mismatch / "data" / "corpus" / "wallet_skill" / "2026-12-13.parquet.part").exists()
