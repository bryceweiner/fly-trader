"""Comprehensive offline regression tests for Wave 1 Track P1-D:
- HIGH-28: Fresh-install anti-downgrade floor (`release/min_release.json`, `fly_update.py`, `autoupdate.py`, `publish_release.py`)
- HIGH-29: Container recreate after `bryce-recovery` key rotation (`data/hf_trusted_signers` + `signers_sha256`)
- MED-27: `autoupdate.boot()` cached-release recovery when newer HF head fails healthcheck + transient `reinstall()` handling
- MED-28: `ops/release.py:apply_pins()` preserves Elysium pin / writes explicit unpinned marker instead of falling back to SOL pin
- MED-32: `ops/procs.py:stop()` trading-worker 120s grace + no-SIGKILL + `worker_cli` safety guard + `restart_console.sh`
- MED-33: `ops/reset.py` preserves `rh_mr` runs/beats and deletes chain-scoped `fly_rollbacks` before `brain_snapshots`
- MED-34: `docker/entrypoint.sh` case-insensitive `AUTO_UPDATE` parity with `autoupdate._auto_update_enabled()`
- MED-36: `ops/safety_check.py` joins live `kalshi_markets` and checks in-flight `kalshi_orders`
- LOW-10: `install.sh` safe `.env` writes (atomic mv + `dd conv=notrunc`/truncate), `export ` prefix, `curl -K -` stdin, empty `*_BOT_ADDRESS`
- LOW-11: `publish_release.py` rotation verification against previous `allowed_signers`, `docker/bootstrap.sh` validated staging,
          `ops/doctor.py` `HYPERLIQUID_*` aliases & guarded chain IDs, `tools/strategy_study/guard.py` Linux `/proc` & hyphen match
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
import urllib.error
import uuid
from datetime import datetime, timedelta, timezone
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
from fly_trader import config  # noqa: E402
from fly_trader.agent import selector_session  # noqa: E402
from fly_trader.db.connection import transaction  # noqa: E402
from fly_trader.ops import autoupdate as au  # noqa: E402
from fly_trader.ops import doctor, procs, release, reset, safety_check  # noqa: E402


# ---------------------------------------------------------------- helpers
def _gen_key(path: Path) -> tuple[Path, str]:
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(path)], check=True)
    return path, path.with_suffix(".pub").read_text(encoding="utf-8").strip()


def _write_signers(path: Path, entries: list[tuple[str, str]]) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(f'{principal} namespaces="fly-trader-release" {pub}\n' for principal, pub in entries)
    path.write_text(content, encoding="utf-8")
    return content.encode("utf-8")


def _build_signed_release(
    tmp: Path,
    name: str,
    key: Path,
    files: dict[str, bytes],
    *,
    seq: int,
    prev_sha256: str | None = None,
    created_at: int | None = 1_798_577_176,
    git_commit: str | None = None,
) -> tuple[dict, bytes, bytes, Path]:
    d = tmp / name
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
        "git_commit": git_commit or f"commit{seq:04d}",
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


def _http_map(url_map: dict[str, bytes]):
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


def _point_au(monkeypatch, app: Path, tmp: Path) -> None:
    monkeypatch.setattr(au, "APP", app)
    monkeypatch.setattr(au, "PREV", tmp / "app.prev")
    monkeypatch.setattr(au, "STAGE", app / "data" / "updates")
    monkeypatch.setattr(au, "RELEASE_FILE", app / "data" / "hf_release.json")
    monkeypatch.setattr(au, "TRUSTED_SIGNERS_FILE", None)
    monkeypatch.setattr(au, "REV_FILE", app / "data" / "hf_revision")
    monkeypatch.setattr(au, "BAD_FILE", app / "data" / "hf_bad_revisions")
    monkeypatch.setattr(au, "PENDING_FILE", app / "data" / "hf_pending.json")
    monkeypatch.setattr(au, "STATUS_FILE", app / "data" / "autoupdate_status.json")
    monkeypatch.setattr(au, "IMAGE_INFRA_FILE", tmp / "no-img-digest")
    monkeypatch.setattr(au, "CODE_DELAY_S", 0.0)
    monkeypatch.setattr(au, "_FU", None)


# ---------------------------------------------------------------- 1. HIGH-28: fresh-install floor
def test_fresh_install_refuses_downgrade_below_floor(tmp_path, monkeypatch):
    # Tracked release/min_release.json exists, classifies as "code", and holds baseline >= 35.
    tracked = ROOT / "release" / "min_release.json"
    assert tracked.is_file()
    assert fu.classify("release/min_release.json") == "code"
    t_seq, t_ts = fu.load_min_release(ROOT)
    assert t_seq == 35 and t_ts == 1798577176

    bryce_k, bryce_pub = _gen_key(tmp_path / "bryce")
    rec_k, rec_pub = _gen_key(tmp_path / "rec")
    signers = _write_signers(tmp_path / "as", [("bryce", bryce_pub), ("bryce-recovery", rec_pub)])

    app = tmp_path / "app"
    (app / "deploy").mkdir(parents=True)
    (app / "release").mkdir(parents=True)
    (app / "data").mkdir(parents=True)
    (app / "deploy" / "fly_update.py").write_text((ROOT / "deploy" / "fly_update.py").read_text(encoding="utf-8"), encoding="utf-8")
    (app / "release" / "allowed_signers").write_bytes(signers)
    (app / "release" / "min_release.json").write_text('{"min_seq": 35, "min_created_at": 1798577176}\n', encoding="utf-8")
    _point_au(monkeypatch, app, tmp_path)

    inst_fu = au._verifier()
    monkeypatch.setattr(au, "_FU", inst_fu)

    # A) Ancient seq=1 (with no created_at) -> REFUSED on fresh install!
    _, raw1, sig1, _ = _build_signed_release(
        tmp_path, "r1", bryce_k, {"release/allowed_signers": signers, "fly_trader/x.py": b"v1"},
        seq=1, prev_sha256=None, created_at=None,
    )
    monkeypatch.setattr(inst_fu, "http", _http_map({
        "release.json": raw1, "release.json.sig": sig1,
        "release/allowed_signers": signers, "fly_trader/x.py": b"v1",
    }))
    with pytest.raises(au.Refused, match="minimum floor 35"):
        au.fetch_verified("1" * 40)

    # B) seq=34 with fresh timestamp -> still REFUSED (< 35)!
    _, raw34, sig34, _ = _build_signed_release(
        tmp_path, "r34", bryce_k, {"release/allowed_signers": signers, "fly_trader/x.py": b"v34"},
        seq=34, prev_sha256=None, created_at=1798577176,
    )
    monkeypatch.setattr(inst_fu, "http", _http_map({
        "release.json": raw34, "release.json.sig": sig34,
        "release/allowed_signers": signers, "fly_trader/x.py": b"v34",
    }))
    with pytest.raises(au.Refused, match="minimum floor 35"):
        au.fetch_verified("2" * 40)

    # C) seq=35 with backdated created_at -> REFUSED!
    _, raw35_old, sig35_old, _ = _build_signed_release(
        tmp_path, "r35_old", bryce_k, {"release/allowed_signers": signers, "fly_trader/x.py": b"v35_old"},
        seq=35, prev_sha256=None, created_at=1700000000,
    )
    monkeypatch.setattr(inst_fu, "http", _http_map({
        "release.json": raw35_old, "release.json.sig": sig35_old,
        "release/allowed_signers": signers, "fly_trader/x.py": b"v35_old",
    }))
    with pytest.raises(au.Refused, match="created_at"):
        au.fetch_verified("3" * 40)

    # D) seq=35 with matching created_at on fresh install (recorded_seq == 0) -> ACCEPTED!
    _, raw35, sig35, _ = _build_signed_release(
        tmp_path, "r35", bryce_k, {"release/allowed_signers": signers, "fly_trader/x.py": b"v35"},
        seq=35, prev_sha256=None, created_at=1798577176,
    )
    monkeypatch.setattr(inst_fu, "http", _http_map({
        "release.json": raw35, "release.json.sig": sig35,
        "release/allowed_signers": signers, "fly_trader/x.py": b"v35",
    }))
    m35, _, _, who35 = au.fetch_verified("4" * 40)
    assert m35["seq"] == 35 and who35 == "bryce"

    # E) Malformed / non-int / bool / symlink min_release.json -> fails closed!
    for bad_content in ("not json", "[]", '{"min_seq": "35"}', '{"min_seq": true}', '{"min_seq": -1}', '{"min_seq": 35, "min_created_at": "bad"}'):
        (app / "release" / "min_release.json").write_text(bad_content, encoding="utf-8")
        with pytest.raises(SystemExit, match="malformed"):
            fu.load_min_release(app)
        with pytest.raises(au.Refused, match="malformed"):
            au.min_release_floor(app)

    outside = tmp_path / "outside.json"
    outside.write_text('{"min_seq": 0}\n', encoding="utf-8")
    (app / "release" / "min_release.json").unlink()
    os.symlink(outside, app / "release" / "min_release.json")
    with pytest.raises(SystemExit, match="malformed|unsafe"):
        fu.load_min_release(app)
    with pytest.raises(au.Refused, match="malformed|unsafe"):
        au.min_release_floor(app)

    # F) publish_release helpers validate and atomically update min_release.json
    wt = tmp_path / "wt"
    (wt / "deploy").mkdir(parents=True)
    (wt / "release").mkdir(parents=True)
    (wt / "deploy" / "fly_update.py").write_text((ROOT / "deploy" / "fly_update.py").read_text(encoding="utf-8"), encoding="utf-8")
    pr.update_min_release_file(wt, 36, 1800000000)
    assert fu.load_min_release(wt) == (36, 1800000000)
    assert pr.check_min_release_file(wt, next_seq=36, created_at=1800000000) == (36, 1800000000)
    with pytest.raises(SystemExit, match="exceeds"):
        pr.check_min_release_file(wt, next_seq=35, created_at=1800000000)
    with pytest.raises(SystemExit, match="exceeds"):
        pr.check_min_release_file(wt, next_seq=36, created_at=1799999999)


# ---------------------------------------------------------------- 2. HIGH-29: key rotation survives container recreate
def test_recreate_after_key_rotation_preserves_signers(tmp_path, monkeypatch):
    b1_k, b1_pub = _gen_key(tmp_path / "bryce1")
    b2_k, b2_pub = _gen_key(tmp_path / "bryce2")
    rec_k, rec_pub = _gen_key(tmp_path / "rec")

    s_v1 = _write_signers(tmp_path / "as_v1", [("bryce", b1_pub), ("bryce-recovery", rec_pub)])
    s_v2 = _write_signers(tmp_path / "as_v2", [("bryce", b2_pub), ("bryce-recovery", rec_pub)])
    s_v2_sha = hashlib.sha256(s_v2).hexdigest()

    _, raw10, _, _ = _build_signed_release(
        tmp_path, "r10", b1_k, {"release/allowed_signers": s_v1, "fly_trader/x.py": b"v10"},
        seq=10, prev_sha256=None, created_at=1_700_000_000,
    )
    sha10 = hashlib.sha256(raw10).hexdigest()
    _, raw11, sig11, d11 = _build_signed_release(
        tmp_path, "r11", rec_k, {"release/allowed_signers": s_v2, "fly_trader/x.py": b"v11"},
        seq=11, prev_sha256=sha10, created_at=1_700_000_100,
    )
    sha11 = hashlib.sha256(raw11).hexdigest()
    _, raw12, sig12, d12 = _build_signed_release(
        tmp_path, "r12", b2_k, {"release/allowed_signers": s_v2, "fly_trader/x.py": b"v12"},
        seq=12, prev_sha256=sha11, created_at=1_700_000_200,
    )
    sha12 = hashlib.sha256(raw12).hexdigest()
    _, raw13, sig13, _ = _build_signed_release(
        tmp_path, "r13", b2_k, {"release/allowed_signers": s_v2, "fly_trader/x.py": b"v13"},
        seq=13, prev_sha256=sha12, created_at=1_700_000_300,
    )
    sha13 = hashlib.sha256(raw13).hexdigest()
    _, raw14, sig14, _ = _build_signed_release(
        tmp_path, "r14", b2_k, {"release/allowed_signers": s_v2, "fly_trader/x.py": b"v14"},
        seq=14, prev_sha256=sha13, created_at=1_700_000_400,
    )

    app = tmp_path / "app"
    (app / "deploy").mkdir(parents=True)
    (app / "release").mkdir(parents=True)
    (app / "data").mkdir(parents=True)
    (app / "fly_trader").mkdir(parents=True)
    (app / "deploy" / "fly_update.py").write_text((ROOT / "deploy" / "fly_update.py").read_text(encoding="utf-8"), encoding="utf-8")
    (app / "release" / "allowed_signers").write_bytes(s_v1)
    (app / "release.json").write_bytes(raw10)
    (app / "fly_trader" / "x.py").write_bytes(b"v10")
    _point_au(monkeypatch, app, tmp_path)
    au.RELEASE_FILE.write_text(json.dumps({"seq": 10, "manifest_sha256": sha10, "created_at": 1_700_000_000}))
    au.record("a" * 40)

    monkeypatch.setattr(safety_check, "positions_near_exit", lambda *a, **k: {"safe": True, "all_safe": True, "unknown_state": False, "unsafe_live": [], "in_flight": []})
    monkeypatch.setattr(au, "stop_console", lambda p: None)
    monkeypatch.setattr(au, "reinstall", lambda: None)
    monkeypatch.setattr(au, "bootstrap", lambda: None)
    monkeypatch.setattr(au, "start_console", lambda: SimpleNamespace(code=(app / "fly_trader" / "x.py").read_text(), poll=lambda: None))
    monkeypatch.setattr(au, "healthy", lambda: True)

    inst_fu = au._verifier()
    monkeypatch.setattr(au, "_FU", inst_fu)

    # Step 1: Apply key-rotation release 11 (signed by bryce-recovery)
    monkeypatch.setattr(inst_fu, "http", _http_map({
        "release.json": raw11, "release.json.sig": sig11,
        "release/allowed_signers": s_v2, "fly_trader/x.py": b"v11",
    }))
    p11 = au.update("b" * 40, None)
    assert p11 is not None and p11.code == "v11"
    assert (app / "data" / "hf_trusted_signers").read_bytes() == s_v2
    assert au.installed_release().get("signers_sha256") == s_v2_sha

    # Step 2: Apply normal release 12 (signed by bryce2)
    monkeypatch.setattr(inst_fu, "http", _http_map({
        "release.json": raw12, "release.json.sig": sig12,
        "release/allowed_signers": s_v2, "fly_trader/x.py": b"v12",
    }))
    p12 = au.update("c" * 40, p11)
    assert p12 is not None and p12.code == "v12"
    assert (app / "data" / "hf_trusted_signers").read_bytes() == s_v2
    assert au.installed_release().get("signers_sha256") == s_v2_sha

    # Step 3: Simulate container recreate from OLD image (s_v1 in /app, no /app/release.json, data/ intact!)
    (app / "release" / "allowed_signers").write_bytes(s_v1)
    (app / "release.json").unlink()
    (app / "fly_trader" / "x.py").write_bytes(b"stale_image")
    assert au.tree_lags() is True
    assert au.signers() == app / "data" / "hf_trusted_signers"

    # 3a) Offline cached reinstall of seq=12 succeeds!
    p_cached = au._install_cached_release()
    assert p_cached is not None and p_cached.code == "v12"
    assert au.tree_lags() is False

    # 3b) Future seq=13 and seq=14 verify seamlessly against persisted s_v2!
    monkeypatch.setattr(inst_fu, "http", _http_map({
        "release.json": raw13, "release.json.sig": sig13,
        "release/allowed_signers": s_v2, "fly_trader/x.py": b"v13",
    }))
    m13, _, _, who13 = au.fetch_verified("d" * 40)
    assert m13["seq"] == 13 and who13 == "bryce"

    monkeypatch.setattr(inst_fu, "http", _http_map({
        "release.json": raw14, "release.json.sig": sig14,
        "releases/release-13.json": raw13, "releases/release-13.json.sig": sig13,
        "release/allowed_signers": s_v2, "fly_trader/x.py": b"v14",
    }))
    m14, _, _, who14 = au.fetch_verified("e" * 40)
    assert m14["seq"] == 14 and who14 == "bryce"

    # 3c) Tampering with data/hf_trusted_signers is rejected (hash mismatch falls back to image signers)
    (app / "data" / "hf_trusted_signers").write_text('evil namespaces="fly-trader-release" ssh-ed25519 AAAA\n', encoding="utf-8")
    assert au.signers() == app / "release" / "allowed_signers"


# ---------------------------------------------------------------- 3. MED-27 & LOW-11: boot cached fallback + transient reinstall
def test_boot_restores_cached_release_when_head_unhealthy_and_transient_reinstall(tmp_path, monkeypatch):
    bryce_k, bryce_pub = _gen_key(tmp_path / "bryce")
    s_v1 = _write_signers(tmp_path / "as_v1", [("bryce", bryce_pub)])

    _, raw10, _, d10 = _build_signed_release(
        tmp_path, "r10", bryce_k, {"release/allowed_signers": s_v1, "fly_trader/x.py": b"release_10"},
        seq=10, prev_sha256=None, created_at=1_700_000_000,
    )
    sha10 = hashlib.sha256(raw10).hexdigest()
    _, raw11, sig11, d11 = _build_signed_release(
        tmp_path, "r11", bryce_k, {"release/allowed_signers": s_v1, "fly_trader/x.py": b"broken_11"},
        seq=11, prev_sha256=sha10, created_at=1_700_000_100,
    )

    app = tmp_path / "app"
    (app / "deploy").mkdir(parents=True)
    (app / "release").mkdir(parents=True)
    (app / "fly_trader").mkdir(parents=True)
    (app / "data" / "updates" / "releases").mkdir(parents=True)
    (app / "deploy" / "fly_update.py").write_text((ROOT / "deploy" / "fly_update.py").read_text(encoding="utf-8"), encoding="utf-8")
    (app / "release" / "allowed_signers").write_bytes(s_v1)
    (app / "fly_trader" / "x.py").write_text("stale_image_code", encoding="utf-8")
    _point_au(monkeypatch, app, tmp_path)
    au.RELEASE_FILE.write_text(json.dumps({"seq": 10, "manifest_sha256": sha10, "created_at": 1_700_000_000}))
    au.record("a" * 40)
    shutil.copytree(d10, au.STAGE / "releases" / f"10-{sha10[:12]}")

    inst_fu = au._verifier()
    monkeypatch.setattr(inst_fu, "http", _http_map({
        "release.json": raw11, "release.json.sig": sig11,
        "release/allowed_signers": s_v1, "fly_trader/x.py": b"broken_11",
    }))
    monkeypatch.setattr(au, "_FU", inst_fu)
    monkeypatch.setattr(au, "head_sha", lambda repo=au.REPO: "b" * 40)
    monkeypatch.setattr(au, "reinstall", lambda: None)
    monkeypatch.setattr(au, "bootstrap", lambda: None)
    monkeypatch.setattr(au, "stop_console", lambda p: None)
    monkeypatch.setattr(au, "start_console", lambda: SimpleNamespace(code=(app / "fly_trader" / "x.py").read_text(), poll=lambda: None))
    # broken_11 fails healthcheck, while cached release_10 passes!
    monkeypatch.setattr(au, "healthy", lambda: (app / "fly_trader" / "x.py").read_text() == "release_10")

    proc = au.boot()
    assert proc.code == "release_10"
    assert au.tree_lags() is False
    assert "b" * 40 in au.bad()

    # LOW-11: transient PyPI reinstall error does NOT mark_bad and uses offline rollback reinstall
    offline_calls: list[bool] = []

    def _flaky_reinstall(*, offline: bool = False):
        offline_calls.append(offline)
        if not offline:
            raise au.TransientInstallError("uv sync HTTP 503 Service Unavailable")
        raise RuntimeError("offline cache partial")  # rollback must survive even if offline reinstall fails!

    monkeypatch.setattr(au, "reinstall", _flaky_reinstall)
    monkeypatch.setattr(safety_check, "positions_near_exit", lambda *a, **k: {"safe": True, "all_safe": True, "unknown_state": False, "unsafe_live": [], "in_flight": []})
    sha_try = "f" * 40
    au.save_pending({"sha": sha_try, "seq": 11, "manifest_sha256": hashlib.sha256(raw11).hexdigest(), "due_at": 100.0})
    p_after = au._apply_verified(sha_try, 11, d11, raw11, "bryce", proc)
    assert p_after is not None and p_after.code == "release_10"
    assert sha_try not in au.bad()  # NOT permanently marked bad!
    assert offline_calls == [False, True]
    assert au.load_pending().get("sha") == sha_try and au.load_pending().get("deferred_until", 0) > time.time()


# ---------------------------------------------------------------- 4. MED-28: apply_pins preserves Elysium
def test_apply_pins_does_not_force_ely_onto_sol_pin():
    class _FakeCur:
        def __init__(self, row=None, rows=None):
            self._row = row
            self._rows = rows or []

        def fetchone(self):
            return self._row

        def fetchall(self):
            return list(self._rows)

    class _MockUiConn:
        def __init__(self):
            self.ui: dict[str, dict] = {}

        def execute(self, sql: str, params=()):
            s = " ".join(sql.split())
            if s.startswith("INSERT INTO ui_settings"):
                self.ui[params[0]] = {"value": json.loads(params[1]) if isinstance(params[1], str) else params[1]}
                return _FakeCur()
            if s.startswith("DELETE FROM ui_settings WHERE key = %s"):
                self.ui.pop(params[0], None)
                return _FakeCur()
            if "FROM ui_settings WHERE key = ANY(%s)" in s:
                return _FakeCur(rows=[{"key": k, "value": self.ui[k]["value"]} for k in params[0] if k in self.ui])
            if "FROM ui_settings WHERE key = %s" in s:
                return _FakeCur(row=self.ui.get(params[0]))
            raise AssertionError(f"Unhandled SQL: {s}")

    # Case A: Existing local Elysium pin #103 is PRESERVED when seed names only sol + rh
    conn = _MockUiConn()
    conn.ui["pinned_selector_snapshot_ely"] = {"value": {"id": 103, "why": "local ely"}}
    seed = {"seq": 45, "pinned_selector_sha256": "sol_sha", "pinned_selector_by_chain": {"sol": "sol_sha", "rh": "rh_sha"}}
    release.apply_pins(conn, seed, {"sol_sha": 101, "rh_sha": 102})
    assert selector_session.chain_pin(conn, "sol") == 101
    assert selector_session.chain_pin(conn, "rh") == 102
    assert selector_session.chain_pin(conn, "ely") == 103

    # Case B: Fresh install with NO Elysium pin gets explicit {"id": None} marker -> chain_pin("ely") is None (NOT SOL #101!)
    conn2 = _MockUiConn()
    release.apply_pins(conn2, seed, {"sol_sha": 101, "rh_sha": 102})
    assert selector_session.chain_pin(conn2, "sol") == 101
    assert selector_session.chain_pin(conn2, "rh") == 102
    assert "pinned_selector_snapshot_ely" in conn2.ui
    assert conn2.ui["pinned_selector_snapshot_ely"]["value"]["id"] is None
    assert selector_session.chain_pin(conn2, "ely") is None


# ---------------------------------------------------------------- 5. MED-32: procs.stop & worker_cli
def test_procs_stop_no_sigkill_trading_worker_and_safety_guard(monkeypatch):
    assert {"runner", "hl_engine", "pumpstream", "rh_stream", "ely_stream", "hl_spot_stream", "kalshi_stream"} <= set(procs.TRADING_WORKERS)

    sigs: list[tuple[int, int]] = []
    events: list[tuple[str, str]] = []
    monkeypatch.setattr(procs, "_signal_proc", lambda pid, pgid, sig: sigs.append((pid, sig)) or True)
    monkeypatch.setattr(procs, "record_event", lambda lvl, src, msg, detail=None: events.append((lvl, msg)))
    monkeypatch.setattr(procs.time, "sleep", lambda _s: None)
    # Process stays stubbornly alive after SIGTERM
    monkeypatch.setattr(procs, "_is_ours", lambda *a, **kw: True)

    with transaction() as conn:
        rid_tr = conn.execute(
            "INSERT INTO processes (name, pid, pgid, cmd, started_by, create_time) "
            "VALUES ('runner', 99801, 99801, %s, 'test', 12345.0) RETURNING id",
            (["python", "-m", "fly_trader", "run"],),
        ).fetchone()["id"]
        rid_nt = conn.execute(
            "INSERT INTO processes (name, pid, pgid, cmd, started_by, create_time) "
            "VALUES ('discover', 99802, 99802, %s, 'test', 12345.0) RETURNING id",
            (["python", "-m", "fly_trader", "discover"],),
        ).fetchone()["id"]
    try:
        # 1) Trading worker: refuses SIGKILL, leaves DB row open (stopped_at IS NULL), returns False!
        monkeypatch.setattr(procs, "alive", lambda name: {"id": rid_tr, "pid": 99801, "pgid": 99801, "cmd": ["python"], "create_time": 12345.0} if name == "runner" else None)
        assert procs.stop("runner", grace_s=0.01) is False
        assert sigs == [(99801, signal.SIGTERM)]
        assert all(s != signal.SIGKILL for _, s in sigs)
        with transaction() as conn:
            row = conn.execute("SELECT stopped_at FROM processes WHERE id = %s", (rid_tr,)).fetchone()
            assert row["stopped_at"] is None

        # 2) Non-trading worker: escalates to SIGKILL after grace and marks stopped (-9)
        sigs.clear()
        monkeypatch.setattr(procs, "alive", lambda name: {"id": rid_nt, "pid": 99802, "pgid": 99802, "cmd": ["python"], "create_time": 12345.0} if name == "discover" else None)
        assert procs.stop("discover", grace_s=0.01) is True
        assert sigs == [(99802, signal.SIGTERM), (99802, signal.SIGKILL)]
        with transaction() as conn:
            row = conn.execute("SELECT stopped_at, exit_code FROM processes WHERE id = %s", (rid_nt,)).fetchone()
            assert row["stopped_at"] is not None and row["exit_code"] == -9
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM processes WHERE id = ANY(%s)", ([rid_tr, rid_nt],))

    # 3) worker_cli("stop", "runner") enforces safety_check unless force_unsafe=True
    stop_calls: list[str] = []
    monkeypatch.setattr(procs, "stop", lambda name, **kw: stop_calls.append(name) or True)
    monkeypatch.setattr(procs, "alive", lambda name: None)
    monkeypatch.setattr(
        safety_check,
        "positions_near_exit",
        lambda workers=None: {"safe": False, "unknown_state": False, "window_min": 60, "unsafe_live": [{"id": 1}], "in_flight": []},
    )
    with pytest.raises(SystemExit) as exc_info:
        procs.worker_cli("stop", "runner")
    assert exc_info.value.code == 1 and stop_calls == []

    procs.worker_cli("stop", "runner", force_unsafe=True)
    assert stop_calls == ["runner"]

    # 4) restart_console.sh passes WAIT_S and allow_sigkill=not is_trading and validates cleanly
    rc_script = ROOT / "tools" / "restart_console.sh"
    assert subprocess.run(["bash", "-n", str(rc_script)]).returncode == 0
    rc_src = rc_script.read_text(encoding="utf-8")
    assert 'WAIT_S="$WAIT_S"' in rc_src and "TRADING_WORKERS" in rc_src and "allow_sigkill=not is_trading" in rc_src


# ---------------------------------------------------------------- 6. MED-33: reset preserves rh_mr & clears chain rollbacks
def test_reset_preserves_rh_mr_and_clears_chain_rollbacks(db_conn, tmp_path, monkeypatch):
    assert "rh_mr" in reset.RACE_RUN_KINDS
    monkeypatch.setattr(config, "PG_ARCHIVE_DIR", tmp_path / "arch")
    monkeypatch.setattr(config, "BRAIN_DIR", tmp_path / "brain")

    run_mr = str(uuid.uuid4())
    run_pre = str(uuid.uuid4())
    snaps: dict[str, int] = {}
    rbs: dict[str, int] = {}
    with transaction() as conn:
        conn.execute("INSERT INTO runs (run_id, kind) VALUES (%s, 'rh_mr'), (%s, 'pretrain')", (run_mr, run_pre))
        b_mr = conn.execute("INSERT INTO beats (run_id, beat_no) VALUES (%s, 1) RETURNING id", (run_mr,)).fetchone()["id"]
        b_legacy_mr = conn.execute("INSERT INTO beats (run_id, beat_no) VALUES (NULL, 2) RETURNING id").fetchone()["id"]
        b_pre = conn.execute("INSERT INTO beats (run_id, beat_no) VALUES (%s, 3) RETURNING id", (run_pre,)).fetchone()["id"]
        conn.execute("INSERT INTO decisions (run_id, beat_id, kind, mint) VALUES (%s, %s, 'rh_mr_enter', 'P1D_MR')", (run_mr, b_mr))
        conn.execute("INSERT INTO decisions (run_id, beat_id, kind, mint) VALUES (%s, %s, 'pretrain_enter', 'P1D_PRE')", (run_pre, b_pre))
        conn.execute("INSERT INTO wealth_marks (beat_id, book, wealth) VALUES (%s, 'paper_rh_mr', 1.0), (%s, 'paper_rh_mr', 1.01)", (b_mr, b_legacy_mr))

        snaps["sol"] = conn.execute(
            "INSERT INTO brain_snapshots (path, kind, note) VALUES ('p1d_sol.pt', 'fly_plastic', %s) RETURNING id",
            (json.dumps({"chain": "sol"}),),
        ).fetchone()["id"]
        snaps["rh"] = conn.execute(
            "INSERT INTO brain_snapshots (path, kind, note) VALUES ('p1d_rh.pt', 'fly_plastic', %s) RETURNING id",
            (json.dumps({"chain": "rh"}),),
        ).fetchone()["id"]
        snaps["ely"] = conn.execute(
            "INSERT INTO brain_snapshots (path, kind, note) VALUES ('p1d_ely.pt', 'fly_plastic', %s) RETURNING id",
            (json.dumps({"chain": "ely"}),),
        ).fetchone()["id"]

        rbs["sol_chk"] = conn.execute(
            "INSERT INTO fly_rollbacks (reason, checks) VALUES ('p1d_sol', %s) RETURNING id",
            (json.dumps({"chain": "sol"}),),
        ).fetchone()["id"]
        rbs["rh_chk"] = conn.execute(
            "INSERT INTO fly_rollbacks (reason, checks) VALUES ('p1d_rh_chk', %s) RETURNING id",
            (json.dumps({"chain": "rh"}),),
        ).fetchone()["id"]
        # RH rollback identified ONLY through its fly_plastic from_snapshot note!
        rbs["rh_snap"] = conn.execute(
            "INSERT INTO fly_rollbacks (reason, checks, from_snapshot) VALUES ('p1d_rh_snap', '{}'::jsonb, %s) RETURNING id",
            (snaps["rh"],),
        ).fetchone()["id"]
        rbs["ely_snap"] = conn.execute(
            "INSERT INTO fly_rollbacks (reason, checks, to_snapshot) VALUES ('p1d_ely_snap', '{}'::jsonb, %s) RETURNING id",
            (snaps["ely"],),
        ).fetchone()["id"]

    try:
        reset.reset_training_state(reason="p1d-test")
        with transaction() as conn:
            assert conn.execute("SELECT 1 FROM runs WHERE run_id = %s", (run_mr,)).fetchone() is not None
            assert conn.execute("SELECT 1 FROM beats WHERE id = %s", (b_mr,)).fetchone() is not None
            assert conn.execute("SELECT 1 FROM beats WHERE id = %s", (b_legacy_mr,)).fetchone() is not None
            assert conn.execute("SELECT 1 FROM decisions WHERE mint = 'P1D_MR'").fetchone() is not None
            assert conn.execute("SELECT 1 FROM runs WHERE run_id = %s", (run_pre,)).fetchone() is None
            assert conn.execute("SELECT 1 FROM beats WHERE id = %s", (b_pre,)).fetchone() is None

        # Chain-scoped reset_fly(chain="rh") deletes BOTH RH rollbacks (including snapshot-resolved!) while keeping SOL & ELY
        reset.reset_fly(reason="p1d-rh", chain="rh")
        with transaction() as conn:
            left_ids = {
                r["id"]
                for r in conn.execute("SELECT id FROM fly_rollbacks WHERE id = ANY(%s)", (list(rbs.values()),)).fetchall()
            }
            assert rbs["rh_chk"] not in left_ids
            assert rbs["rh_snap"] not in left_ids
            assert rbs["sol_chk"] in left_ids
            assert rbs["ely_snap"] in left_ids
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM fly_rollbacks WHERE id = ANY(%s)", (list(rbs.values()),))
            conn.execute("DELETE FROM brain_snapshots WHERE id = ANY(%s)", (list(snaps.values()),))
            conn.execute("DELETE FROM decisions WHERE mint IN ('P1D_MR', 'P1D_PRE')")
            conn.execute("DELETE FROM wealth_marks WHERE beat_id = ANY(%s)", ([b_mr, b_legacy_mr, b_pre],))
            conn.execute("DELETE FROM beats WHERE id = ANY(%s)", ([b_mr, b_legacy_mr, b_pre],))
            conn.execute("DELETE FROM runs WHERE run_id = ANY(%s)", ([run_mr, run_pre],))


# ---------------------------------------------------------------- 7. MED-34: entrypoint.sh AUTO_UPDATE parity
def test_entrypoint_auto_update_truthy_parity(monkeypatch):
    ep = ROOT / "docker" / "entrypoint.sh"
    assert subprocess.run(["sh", "-n", str(ep)]).returncode == 0
    src = ep.read_text(encoding="utf-8")
    # Extract the exact _au + case parsing expression from docker/entrypoint.sh
    snippet = "\n".join(
        line for line in src.splitlines()
        if line.startswith("_au=")
    )
    assert snippet.startswith("_au=")
    probe_sh = snippet + '\ncase "$_au" in 0|false|no|off) echo 0 ;; *) echo 1 ;; esac\n'

    for val in ("", "1", "true", "TRUE", "True", "yes", "YES", "on", "ON", "0", "false", "FALSE", "False", "no", "NO", "off", "OFF", " off ", " true "):
        monkeypatch.setenv("AUTO_UPDATE", val)
        py_enabled = au._auto_update_enabled()
        sh_out = subprocess.run(
            ["sh", "-c", probe_sh],
            env={**os.environ, "AUTO_UPDATE": val},
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        assert (sh_out == "1") is py_enabled, f"mismatch for AUTO_UPDATE={val!r}: sh={sh_out!r} py={py_enabled!r}"


# ---------------------------------------------------------------- 8. MED-36: safety_check Kalshi markets & orders
def test_safety_check_kalshi_markets_and_orders():
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)

    class _Cur:
        def __init__(self, rows):
            self._rows = rows
            self.description = [(k,) for k in (rows[0].keys() if rows else ())]

        def fetchall(self):
            return list(self._rows)

        def fetchone(self):
            return self._rows[0] if self._rows else None

    class _KalshiConn:
        def __init__(self, tables, k_positions, k_orders_count=0):
            self.tables = tables
            self.k_positions = k_positions
            self.k_orders_count = k_orders_count
            self.seen_sql: list[str] = []

        def execute(self, sql: str, params=()):
            self.seen_sql.append(sql)
            low = sql.lower()
            if "information_schema.tables" in low:
                return _Cur([{"ok": 1}] if params[0] in self.tables else [])
            if "from kalshi_positions" in low:
                assert "kalshi_markets" in low
                assert "expected_expiration_time" in low
                assert "kalshi_corpus" not in low
                return _Cur(self.k_positions)
            if "from kalshi_orders" in low:
                assert "submitting" in low and "timeout" in low and "submitted" in low and "resting" in low
                return _Cur([{"n": self.k_orders_count}])
            return _Cur([])

    assert safety_check.scoped_chains(["kalshi_stream"]) == {"kalshi"}

    # A) Open live Kalshi position closing in 25m -> UNSAFE
    c1 = _KalshiConn(
        {"kalshi_positions", "kalshi_markets", "kalshi_orders"},
        k_positions=[{"id": 7, "book": "live_kalshi_taker", "ticker": "KX-1", "close_time": now + timedelta(minutes=25)}],
        k_orders_count=0,
    )
    r1 = safety_check.positions_near_exit(["kalshi_runner"], within_min=60, now=now, conn=c1)
    assert r1["safe"] is False and len(r1["unsafe_live"]) == 1 and r1["unsafe_live"][0]["reason"] == "exit_within_window"

    # B) Far-away live position (180m) + 0 orders -> SAFE
    c2 = _KalshiConn(
        {"kalshi_positions", "kalshi_markets", "kalshi_orders"},
        k_positions=[{"id": 8, "book": "live_kalshi_maker", "ticker": "KX-2", "close_time": now + timedelta(minutes=180)}],
        k_orders_count=0,
    )
    r2 = safety_check.positions_near_exit(["kalshi_runner"], within_min=60, now=now, conn=c2)
    assert r2["safe"] is True and r2["safe_live_open"] == 1 and r2["in_flight"] == []

    # C) Resting/submitting live Kalshi order blocks restart even with 0 open positions!
    c3 = _KalshiConn(
        {"kalshi_positions", "kalshi_markets", "kalshi_orders"},
        k_positions=[],
        k_orders_count=2,
    )
    r3 = safety_check.positions_near_exit(["kalshi_runner"], within_min=60, now=now, conn=c3)
    assert r3["safe"] is False
    assert r3["in_flight"] == [{"kind": "kalshi_live_orders", "chain": "kalshi", "table": "kalshi_orders", "count": 2}]


# ---------------------------------------------------------------- 9. LOW-10: install.sh hardening
def test_install_sh_env_helpers_and_curl_stdin(tmp_path):
    script = ROOT / "install.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    src = script.read_text(encoding="utf-8")
    assert 'cat "$tmp" >.env' not in src
    assert "env_remove_empty RH_BOT_ADDRESS" in src
    assert "env_remove_empty ELY_BOT_ADDRESS" in src

    head = src[: src.index("# --------------------------------------------------------------------------------------------- where")]
    env_p = tmp_path / ".env"

    # A) export prefix support + atomic mv (not bind-mounted)
    env_p.write_text("export HELIUS_API_KEY=old_val\nexport EMPTY_EXPORT=\nRH_BOT_ADDRESS=\nKEEP=1\n", encoding="utf-8")
    sh_a = (
        head
        + '\nG1=$(env_get HELIUS_API_KEY)\n'
        + 'env_set HELIUS_API_KEY new_val\n'
        + 'env_remove_empty EMPTY_EXPORT\n'
        + 'env_remove_empty RH_BOT_ADDRESS\n'
        + 'G2=$(env_get HELIUS_API_KEY)\n'
        + 'printf "%s|%s" "$G1" "$G2" > out_a.txt\n'
    )
    ra = subprocess.run(["bash", "-c", sh_a], cwd=str(tmp_path), capture_output=True, text=True)
    assert ra.returncode == 0, ra.stderr
    assert (tmp_path / "out_a.txt").read_text(encoding="utf-8") == "old_val|new_val"
    txt_a = env_p.read_text(encoding="utf-8")
    assert "export HELIUS_API_KEY=new_val\n" in txt_a
    assert "EMPTY_EXPORT=" not in txt_a
    assert "RH_BOT_ADDRESS=" not in txt_a

    # B) In-place dd conv=notrunc + exact-size truncate preserves inode AND cleanly shrinks file!
    env_p.write_text("LONG_KEY=" + ("x" * 200) + "\nKEEP=2\n", encoding="utf-8")
    ino_before = env_p.stat().st_ino
    sh_b = head + "\n_ENV_INPLACE=1 env_set LONG_KEY short\n"
    rb = subprocess.run(["bash", "-c", sh_b], cwd=str(tmp_path), capture_output=True, text=True)
    assert rb.returncode == 0, rb.stderr
    assert env_p.stat().st_ino == ino_before
    assert env_p.read_text(encoding="utf-8") == "LONG_KEY=short\nKEEP=2\n"

    # C) helius_status, jupiter_status, envio_status pass secrets ONLY via curl -K - stdin (never argv!)
    curl_start = src.index("_curl_escape()")
    curl_end = src.index("ask_key()")
    curl_funcs = src[curl_start:curl_end]

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    argv_log = tmp_path / "curl_argv.log"
    stdin_log = tmp_path / "curl_stdin.log"
    fake_curl = fake_bin / "curl"
    fake_curl.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$*" >> "{argv_log}"\n'
        f'cat >> "{stdin_log}"\n'
        'printf "200"\n',
        encoding="utf-8",
    )
    fake_curl.chmod(stat.S_IRWXU)
    rc = subprocess.run(
        [
            "bash",
            "-c",
            curl_funcs
            + '\nh=$(helius_status "SECRET_HELIUS_999")\n'
            + 'j=$(jupiter_status "SECRET_JUP_888")\n'
            + 'e=$(envio_status "SECRET_ENVIO_777")\n'
            + 'printf "%s|%s|%s" "$h" "$j" "$e"\n',
        ],
        env={**os.environ, "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"},
        capture_output=True,
        text=True,
    )
    assert rc.returncode == 0 and rc.stdout == "200|200|200", rc.stderr
    argv_txt = argv_log.read_text(encoding="utf-8")
    stdin_txt = stdin_log.read_text(encoding="utf-8")
    for secret in ("SECRET_HELIUS_999", "SECRET_JUP_888", "SECRET_ENVIO_777"):
        assert secret not in argv_txt, f"secret leaked into curl argv: {argv_txt}"
        assert secret in stdin_txt


# ---------------------------------------------------------------- 10. LOW-11: doctor, publish_release, bootstrap.sh, guard.py
def test_doctor_aliases_publish_rotation_bootstrap_and_guard_linux(tmp_path):
    # A) doctor.check_env_items accepts HYPERLIQUID_* aliases without false warning
    env_p = tmp_path / ".env"
    env_p.write_text(
        "HELIUS_API_KEY=h_123456\n"
        "JUPITER_API_KEY=j_123456\n"
        "HL_ENABLED=1\n"
        "HL_LIVE_ENABLED=1\n"
        "HYPERLIQUID_WALLET_ADDRESS=0x" + "11" * 20 + "\n"
        "HYPERLIQUID_PRIVATE_KEY=0x" + "22" * 32 + "\n",
        encoding="utf-8",
    )
    os.chmod(env_p, 0o600)
    _, items = doctor.check_env_items(env_p)
    assert [i for i in items if i["name"] == "env:HL_LIVE"] == []

    # B) doctor.probe_providers handles malformed RH_CHAIN_ID / ELY_CHAIN_ID without ValueError crash
    probed = {i["name"]: i for i in doctor.probe_providers({"RH_ENABLED": "1", "RH_CHAIN_ID": "not_an_int", "ELY_ENABLED": "1", "ELY_CHAIN_ID": "bad_id"})}
    assert probed["probe:rh_chain_id"]["status"] == "error"
    assert probed["probe:ely_chain_id"]["status"] == "error"

    # C) publish_release.verify_staged_release verifies rotations against PREVIOUS allowed_signers
    b1_k, b1_pub = _gen_key(tmp_path / "pb1")
    b2_k, b2_pub = _gen_key(tmp_path / "pb2")
    rec1_k, rec1_pub = _gen_key(tmp_path / "prec1")
    rec2_k, rec2_pub = _gen_key(tmp_path / "prec2")
    s_prev = _write_signers(tmp_path / "ps_prev", [("bryce", b1_pub), ("bryce-recovery", rec1_pub)])
    s_next = _write_signers(tmp_path / "ps_next", [("bryce", b2_pub), ("bryce-recovery", rec2_pub)])

    wt = tmp_path / "pwt"
    (wt / "deploy").mkdir(parents=True)
    (wt / "release").mkdir(parents=True)
    (wt / "deploy" / "fly_update.py").write_text((ROOT / "deploy" / "fly_update.py").read_text(encoding="utf-8"), encoding="utf-8")
    (wt / "release" / "allowed_signers").write_bytes(s_next)

    # Signed with NEW rec2 key (passes against s_next, FAILS against s_prev -> MUST fail!)
    _, _, _, st_wrong = _build_signed_release(
        tmp_path, "st_wrong", rec2_k, {"release/allowed_signers": s_next, "fly_trader/x.py": b"v2"}, seq=2,
    )
    with pytest.raises(SystemExit, match="previous published release/allowed_signers"):
        pr.verify_staged_release(wt, st_wrong, "bryce-recovery", prev_allowed_signers=s_prev)

    # Signed with hot key bryce (principal != bryce-recovery -> MUST fail!)
    _, _, _, st_hot = _build_signed_release(
        tmp_path, "st_hot", b1_k, {"release/allowed_signers": s_next, "fly_trader/x.py": b"v2"}, seq=2,
    )
    with pytest.raises(SystemExit, match="bryce-recovery"):
        pr.verify_staged_release(wt, st_hot, "bryce", prev_allowed_signers=s_prev)

    # Signed with PREVIOUS bryce-recovery key rec1 -> PASSES against s_prev even when rec rotates rec1 -> rec2!
    _, _, _, st_good = _build_signed_release(
        tmp_path, "st_good", rec1_k, {"release/allowed_signers": s_next, "fly_trader/x.py": b"v2"}, seq=2,
    )
    out = pr.verify_staged_release(wt, st_good, "bryce-recovery", prev_allowed_signers=s_prev)
    assert "verify" in out

    # D) docker/bootstrap.sh does not copy unvalidated models/ into data/brain/ before apply-release when release_seed.json exists
    bs = (ROOT / "docker" / "bootstrap.sh").read_text(encoding="utf-8")
    assert subprocess.run(["sh", "-n", str(ROOT / "docker" / "bootstrap.sh")]).returncode == 0
    apply_idx = bs.index("fly-trader apply-release /app --bootstrap")
    assert "data/brain/$sub" not in bs[:apply_idx]

    # E) tools/strategy_study/guard.py matches fly-trader & fly_trader and supports Linux /proc
    spec = importlib.util.spec_from_file_location("study_guard_p1d", ROOT / "tools" / "strategy_study" / "guard.py")
    assert spec is not None and spec.loader is not None
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)

    ps_sample = (
        "100 /usr/bin/python -m something\n"
        "201 /app/.venv/bin/fly-trader ui --port 9999\n"
        "202 /app/.venv/bin/fly-trader ui --port 8501\n"
        "203 /app/.venv/bin/fly_trader ui --port 8501\n"
    )
    assert guard._match_console_pid(ps_sample, port=8501, self_pid=999) == 202
    assert guard._match_console_pid("303 /app/.venv/bin/fly_trader ui\n", port=8501, self_pid=999) == 303
    assert guard._match_console_pid("303 /app/.venv/bin/fly-trader ui\n", port=8501, self_pid=303) is None

    proc_dir = tmp_path / "proc"
    (proc_dir / "202").mkdir(parents=True)
    meminfo = proc_dir / "meminfo"
    meminfo.write_text(
        "MemTotal:       16777216 kB\n"
        "MemAvailable:    8388608 kB\n"
        "SwapTotal:       4194304 kB\n"
        "SwapFree:        2097152 kB\n",
        encoding="utf-8",
    )
    (proc_dir / "202" / "status").write_text(
        "Name:\tfly-trader\n"
        "VmRSS:\t 2097152 kB\n"
        "VmSwap:\t 1048576 kB\n",
        encoding="utf-8",
    )
    assert guard.free_pct(meminfo_path=meminfo) == 50
    assert guard.swap_gb(meminfo_path=meminfo) == pytest.approx(2.0)
    fp_gb, sw_gb = guard.top_mem(202, proc_root=proc_dir)
    assert fp_gb == pytest.approx(3.0) and sw_gb == pytest.approx(1.0)
