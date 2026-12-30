"""Signed releases: what the verifier (deploy/fly_update.py) accepts and refuses."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "deploy"))
import fly_update as fu  # noqa: E402


@pytest.fixture()
def signer(tmp_path):
    key = tmp_path / "k"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
    signers = tmp_path / "allowed_signers"
    signers.write_text('bryce namespaces="fly-trader-release" ' + (tmp_path / "k.pub").read_text())
    return key, {"allowed_signers": str(signers), "principals": ["bryce", "bryce-recovery"], "namespace": "fly-trader-release"}


def make_release(d: Path, key: Path, files: dict, seq=1, prev=None) -> bytes:
    d.mkdir(parents=True, exist_ok=True)
    entries = []
    for rel, data in files.items():
        p = d / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data)
        entries.append({"path": rel, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data), "class": fu.classify(rel)})
    raw = json.dumps({"schema": 1, "seq": seq, "prev_sha256": prev, "files": entries}, sort_keys=True).encode()
    (d / "release.json").write_bytes(raw)
    subprocess.run(["ssh-keygen", "-Y", "sign", "-f", str(key), "-n", "fly-trader-release", str(d / "release.json")], check=True, capture_output=True)
    return raw


FILES = {"fly_trader/x.py": b"print(1)\n", "models/policies/f.pt": b"\x00" * 64, "Dockerfile": b"FROM x\n", "seed/release_seed.json": b"{}"}


def test_good_release_verifies(signer, tmp_path):
    key, c = signer
    raw = make_release(tmp_path / "r", key, FILES)
    fu.verify_signature(c, raw, (tmp_path / "r" / "release.json.sig").read_bytes())
    m = json.loads(raw); fu.check_manifest(m); fu.verify_dir(tmp_path / "r", m)


def test_tampered_extra_and_foreign_key_refused(signer, tmp_path):
    key, c = signer
    raw = make_release(tmp_path / "r", key, FILES)
    m = json.loads(raw)
    (tmp_path / "r" / "fly_trader" / "x.py").write_bytes(b"import os; os.system('evil')\n")
    with pytest.raises(SystemExit):
        fu.verify_dir(tmp_path / "r", m)
    (tmp_path / "r" / "fly_trader" / "x.py").write_bytes(FILES["fly_trader/x.py"])
    (tmp_path / "r" / "sitecustomize.py").write_text("evil")
    with pytest.raises(SystemExit):
        fu.verify_dir(tmp_path / "r", m)
    with pytest.raises(SystemExit):                            # manifest edited after signing
        fu.verify_signature(c, raw.replace(b'"seq": 1', b'"seq": 9'), (tmp_path / "r" / "release.json.sig").read_bytes())
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(tmp_path / "other")], check=True)
    raw2 = make_release(tmp_path / "r2", tmp_path / "other", FILES)
    with pytest.raises(SystemExit):
        fu.verify_signature(c, raw2, (tmp_path / "r2" / "release.json.sig").read_bytes())


def test_bad_paths_and_classes(signer):
    for p in ("../etc/passwd", "/abs", "a/../b", ".git/config"):
        with pytest.raises(SystemExit):
            fu.check_manifest({"schema": 1, "seq": 1, "files": [{"path": p, "sha256": "0" * 64, "size": 1, "class": "code"}]})
    with pytest.raises(SystemExit):                            # infra disguised as code
        fu.check_manifest({"schema": 1, "seq": 1, "files": [{"path": "docker/entrypoint.sh", "sha256": "0" * 64, "size": 1, "class": "code"}]})


def test_recovery_principal_verifies_and_namespace_is_enforced(signer, tmp_path):
    key, c = signer
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(tmp_path / "rec")], check=True)
    with open(c["allowed_signers"], "a") as f:
        f.write('bryce-recovery namespaces="fly-trader-release" ' + (tmp_path / "rec.pub").read_text())
    raw = make_release(tmp_path / "r", tmp_path / "rec", FILES)
    assert fu.verify_signature(c, raw, (tmp_path / "r" / "release.json.sig").read_bytes()) == "bryce-recovery"
    (tmp_path / "m").write_bytes(raw)                                # same key, another namespace: refused
    subprocess.run(["ssh-keygen", "-Y", "sign", "-f", str(key), "-n", "file", str(tmp_path / "m")], check=True, capture_output=True)
    with pytest.raises(SystemExit):
        fu.verify_signature({**c, "namespace": "file"}, raw, (tmp_path / "m.sig").read_bytes())


def test_models_and_seed_cannot_carry_code():
    for p in ("models/selectors/s.joblib", "models/policies/p.pkl", "models/x.py", "seed/evil.py"):
        cls = fu.classify(p)
        with pytest.raises(SystemExit, match="not allowed"):
            fu.check_manifest({"schema": 1, "seq": 1, "files": [{"path": p, "sha256": "0" * 64, "size": 1, "class": cls}]})
    fu.check_manifest({"schema": 1, "seq": 1, "files": [{"path": "models/selectors/s.skops", "sha256": "0" * 64, "size": 1, "class": "model"},
                                                       {"path": "models/wallet_skill/TABLE", "sha256": "0" * 64, "size": 1, "class": "model"}]})
def test_apply_release_selector_in_seat_and_strict_validation(tmp_path, db_conn, monkeypatch):
    """apply_release strictly validates every shipped selector, accepts selector-in-seat releases without a fly
    (clearing stale handovers and replay verdicts so the selector holds the seat), refuses non-deployable selectors,
    and still refuses any shipped fly lacking a matching passed replay verdict."""
    from fly_trader import config
    from fly_trader.agent import handover
    from fly_trader.db.connection import transaction
    from fly_trader.ops import release
    from fly_trader.train import fly_selector, selector
    import skops.io as sio
    import torch

    monkeypatch.setattr(config, "BRAIN_DIR", tmp_path / "brain")
    sol_ver = selector.data_version("sol")
    rh_ver = selector.data_version("rh")
    sol_src = tmp_path / "src_sol.skops"; sio.dump({"chain": "sol"}, sol_src)
    rh_src = tmp_path / "src_rh.skops"; sio.dump({"chain": "rh"}, rh_src)
    sol_bytes = sol_src.read_bytes()
    rh_bytes = rh_src.read_bytes()
    sol_sha = hashlib.sha256(sol_bytes).hexdigest()
    rh_sha = hashlib.sha256(rh_bytes).hexdigest()
    fly_sha = ""
    sol_note = {"chain": "sol", "data": sol_ver, "deployable": True, "chains": {"sol": {"deployable": True, "n": 90, "mean": 0.04, "random_mean": -0.03}}}
    rh_note = {"chain": "rh", "data": rh_ver, "deployable": True, "chains": {"rh": {"deployable": True, "n": 42, "mean": 0.25, "random_mean": -0.03}}}

    def _build_rel(name: str, seed_payload: dict, extra_files: dict[str, bytes] | None = None) -> Path:
        rdir = tmp_path / name
        (rdir / "models" / "selectors").mkdir(parents=True)
        (rdir / "models" / "policies").mkdir(parents=True)
        (rdir / "models" / "connectome").mkdir(parents=True)
        (rdir / "models" / "wallet_skill").mkdir(parents=True)
        (rdir / "seed").mkdir(parents=True)
        (rdir / "models" / "selectors" / "sol.skops").write_bytes(sol_bytes)
        (rdir / "models" / "selectors" / "rh.skops").write_bytes(rh_bytes)
        for rel_p, data in (extra_files or {}).items():
            p = rdir / rel_p; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data)
        (rdir / "seed" / "release_seed.json").write_text(json.dumps(seed_payload))
        return rdir

    def _run_apply(rdir: Path):
        saved = sys.modules.pop("fly_trader.train.selector", None)
        try:
            return release.apply_release(rdir)
        finally:
            if saved is not None:
                sys.modules["fly_trader.train.selector"] = saved

    base_seed = {
        "seq": 99,
        "git_commit": "abc123",
        "snapshots": [
            {"kind": "selector", "file": "sol.skops", "sha256": sol_sha, "note": sol_note, "source_id": 1792},
            {"kind": "selector", "file": "rh.skops", "sha256": rh_sha, "note": rh_note, "source_id": 1730},
        ],
        "verdict": None,
        "verdicts_by_chain": {},
        "pinned_selector_sha256": sol_sha,
        "pinned_selector_by_chain": {"sol": sol_sha, "rh": rh_sha},
    }

    with transaction() as conn:
        handover.record(conn, {"bootstrap": 555, "at": "2026-11-01T00:00:00+00:00"}, "sol")
        conn.execute("INSERT INTO ui_settings (key, value) VALUES ('fly_replay', '{\"passed\": true}'::jsonb) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value")
    try:
        # 1. Selector-in-seat release (no fly_selector) succeeds and clears stale handover + stale replay verdict
        out = _run_apply(_build_rel("rel_ok", base_seed))
        assert out["seq"] == 99 and set(out["snapshots"]) == {sol_sha, rh_sha}
        with transaction() as conn:
            assert handover.state(conn, "sol") is None
            assert conn.execute("SELECT 1 FROM ui_settings WHERE key = 'fly_replay'").fetchone() is None
            rel_row = conn.execute("SELECT value FROM ui_settings WHERE key = 'release'").fetchone()["value"]
            assert rel_row["selectors"]["sol"] == out["snapshots"][sol_sha]
            assert rel_row["selectors"]["rh"] == out["snapshots"][rh_sha]
            assert rel_row["flies"] == {} and rel_row["fly"] is None

        # 2. Non-deployable selector is strictly refused
        bad_sel = {**base_seed, "snapshots": [{**base_seed["snapshots"][0], "note": {**sol_note, "deployable": False}}]}
        with pytest.raises(release.ReleaseError, match="selector is not deployable"):
            _run_apply(_build_rel("rel_bad_sel", bad_sel))

        # 3. Shipped fly without matching passed replay verdict is strictly refused
        fly_src = tmp_path / "src_fly.pt"; torch.save({"w": torch.zeros(2)}, fly_src)
        fly_bytes = fly_src.read_bytes()
        fly_sha = hashlib.sha256(fly_bytes).hexdigest()
        fly_note = {"chain": "sol", "data": fly_selector.fly_version("sol"), "gates_ok": True,
                    "calibration": {"trades": 30, "total": 0.3, "mean": 0.01}, "teacher_snapshot": 1792}
        bad_fly = {**base_seed, "snapshots": [*base_seed["snapshots"], {"kind": "fly_selector", "file": "f.pt", "sha256": fly_sha, "note": fly_note, "source_id": 1800}]}
        with pytest.raises(release.ReleaseError, match="fly without a replay verdict"):
            _run_apply(_build_rel("rel_bad_fly", bad_fly, {"models/policies/f.pt": fly_bytes}))

        # 4. Shipped selector + deployable fly + matching passed verdict installs cleanly and remaps teacher_snapshot
        good_verdict = {"passed": True, "data": fly_selector.verdict_version("sol"), "reason": "ok"}
        good_both = {**bad_fly, "verdict": good_verdict, "verdicts_by_chain": {"sol": good_verdict}}
        out2 = _run_apply(_build_rel("rel_both", good_both, {"models/policies/f.pt": fly_bytes}))
        assert set(out2["snapshots"]) == {sol_sha, rh_sha, fly_sha}
        with transaction() as conn:
            fnote = json.loads(conn.execute("SELECT note FROM brain_snapshots WHERE id = %s", (out2["snapshots"][fly_sha],)).fetchone()["note"])
            assert fnote["teacher_snapshot"] == out2["snapshots"][sol_sha]
            rel_row2 = conn.execute("SELECT value FROM ui_settings WHERE key = 'release'").fetchone()["value"]
            assert rel_row2["flies"]["sol"] == out2["snapshots"][fly_sha] and rel_row2["fly"] == out2["snapshots"][fly_sha]
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM brain_snapshots WHERE sha256 = ANY(%s)", ([sol_sha, rh_sha, fly_sha],))
            conn.execute("DELETE FROM ui_settings WHERE key IN ('release', 'release_applied_at', 'fly_replay', 'handover', 'pinned_selector_snapshot', 'pinned_selector_snapshot_sol', 'pinned_selector_snapshot_rh', 'pinned_selector_snapshot_ely')")
