"""The self-updater: a new head that is neither the installed revision nor a failed one is an update; revisions and
failures are remembered on the data volume; nothing else about the install is a backup's business."""
import hashlib
import json
from pathlib import Path

from fly_trader.ops import autoupdate as au


def test_wants_update_only_for_a_new_head_that_has_not_failed():
    assert au.wants_update("b" * 40, "a" * 40, set())
    assert not au.wants_update("a" * 40, "a" * 40, set())                  # already installed
    assert not au.wants_update("b" * 40, "a" * 40, {"b" * 40})            # tried and rolled back
    assert not au.wants_update(None, "a" * 40, set())                      # Hugging Face unreachable: nothing to do
    assert au.wants_update("b" * 40, None, set())                          # nothing recorded yet


def test_revisions_and_failures_live_on_the_data_volume(tmp_path, monkeypatch):
    monkeypatch.setattr(au, "APP", tmp_path); monkeypatch.setattr(au, "REV_FILE", tmp_path / "data" / "hf_revision"); monkeypatch.setattr(au, "BAD_FILE", tmp_path / "data" / "hf_bad_revisions")
    assert au.installed() is None and au.bad() == set()
    au.record("c" * 40); assert au.installed() == "c" * 40
    au.mark_bad("d" * 40); au.mark_bad("e" * 40); assert au.bad() == {"d" * 40, "e" * 40}


def test_backup_and_restore_leave_the_installs_state_alone(tmp_path, monkeypatch):
    app = tmp_path / "app"; app.mkdir(); prev = tmp_path / "app.prev"
    monkeypatch.setattr(au, "APP", app); monkeypatch.setattr(au, "PREV", prev)
    (app / "fly_trader").mkdir(); (app / "fly_trader" / "x.py").write_text("v1"); (app / "seed").mkdir(); (app / "seed" / "seed.sql").write_text("v1")
    for keep in au.KEEP_OUT:
        (app / keep).mkdir() if not keep.startswith(".env") else (app / keep).write_text("SECRET=1")
    (app / "data" / "state.pt").write_text("learned")
    au.backup()
    assert (prev / "fly_trader" / "x.py").read_text() == "v1" and not (prev / "data").exists() and not (prev / ".env").exists()
    (app / "fly_trader" / "x.py").write_text("v2 broken"); (app / "fly_trader" / "new.py").write_text("v2"); (app / "data" / "state.pt").write_text("learned more")
    au.restore()
    assert (app / "fly_trader" / "x.py").read_text() == "v1" and not (app / "fly_trader" / "new.py").exists()   # code back, additions gone
    assert (app / "data" / "state.pt").read_text() == "learned more" and (app / ".env").read_text() == "SECRET=1"   # state untouched


class FakeFU:
    def __init__(self, seq, raw=b"{}"):
        self.seq, self.raw = seq, raw

    def fetch(self, c, sha):
        assert c["principals"] == ["bryce", "bryce-recovery"] and c["namespace"] == "fly-trader-release"
        signers_sha = hashlib.sha256(Path(c["allowed_signers"]).read_bytes()).hexdigest()
        return {"seq": self.seq, "files": [{"path": "release/allowed_signers", "sha256": signers_sha}]}, Path(c["root"]), self.raw, "bryce"


def _recorded(app, monkeypatch, manifest=b"{}", seq=3):
    """An install whose data volume records release ``seq`` (manifest bytes ``manifest``) at revision a*40."""
    monkeypatch.setattr(au, "APP", app); monkeypatch.setattr(au, "RELEASE_FILE", app / "data" / "hf_release.json")
    monkeypatch.setattr(au, "REV_FILE", app / "data" / "hf_revision"); monkeypatch.setattr(au, "BAD_FILE", app / "data" / "hf_bad_revisions")
    monkeypatch.setattr(au, "STAGE", app / "data" / "updates")
    (app / "data").mkdir(parents=True, exist_ok=True)
    au.RELEASE_FILE.write_text(json.dumps({"seq": seq, "manifest_sha256": hashlib.sha256(manifest).hexdigest()}))
    au.record("a" * 40)


def test_a_recreated_container_lags_the_recorded_release(tmp_path, monkeypatch):
    monkeypatch.setattr(au, "APP", tmp_path); monkeypatch.setattr(au, "RELEASE_FILE", tmp_path / "data" / "hf_release.json")
    assert not au.tree_lags()                                              # nothing recorded: a fresh install updates as before
    _recorded(tmp_path, monkeypatch)
    assert au.tree_lags() and au.current() is None                         # the image's checkout has no release.json
    (tmp_path / "release.json").write_bytes(b'{"seq": 2}')
    assert au.tree_lags()                                                  # an older release's tree
    (tmp_path / "release.json").write_bytes(b"{}")
    assert not au.tree_lags() and au.current() == "a" * 40                 # the recorded release itself


def test_only_the_recorded_release_comes_again_and_only_onto_a_lagging_tree(tmp_path, monkeypatch):
    import pytest
    _recorded(tmp_path, monkeypatch)
    (tmp_path / "release").mkdir(); (tmp_path / "release" / "allowed_signers").write_text('bryce namespaces="fly-trader-release" ssh-ed25519 AAAA\n')
    monkeypatch.setattr(au, "_FU", FakeFU(3))
    assert au.fetch_verified("a" * 40)[0]["seq"] == 3                     # the image's tree: release 3 again
    monkeypatch.setattr(au, "_FU", FakeFU(3, b'{"other": 1}'))
    with pytest.raises(au.Refused, match="not newer"):                     # another manifest under the same number
        au.fetch_verified("b" * 40)
    monkeypatch.setattr(au, "_FU", FakeFU(2))
    with pytest.raises(au.Refused, match="not newer"):                     # an older release stays refused
        au.fetch_verified("c" * 40)
    (tmp_path / "release.json").write_bytes(b"{}")
    monkeypatch.setattr(au, "_FU", FakeFU(3))
    with pytest.raises(au.Refused, match="not newer"):                     # the tree is release 3: nothing to put back
        au.fetch_verified("a" * 40)


def test_boot_installs_the_recorded_release_before_the_console_starts(tmp_path, monkeypatch):
    _recorded(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(au, "head_sha", lambda repo=au.REPO: "a" * 40)
    monkeypatch.setattr(au, "bootstrap", lambda: calls.append("bootstrap"))
    monkeypatch.setattr(au, "start_console", lambda: calls.append("start") or "console on the image")
    monkeypatch.setattr(au, "update", lambda sha, proc: calls.append(("update", sha, proc)) or "console on the release")
    assert au.boot() == "console on the release" and calls == [("update", "a" * 40, None)]
    calls.clear()
    monkeypatch.setattr(au, "update", lambda sha, proc: calls.append(("update", sha, proc)))     # the fetch failed: the image's tree starts
    assert au.boot() == "console on the image" and calls == [("update", "a" * 40, None), "bootstrap", "start"]
    calls.clear(); (tmp_path / "release.json").write_bytes(b"{}")
    assert au.boot() == "console on the image" and calls == ["bootstrap", "start"]                # the tree is current


def test_the_installed_release_keeps_its_verified_copy_alone(tmp_path):
    r = tmp_path / "releases"
    for n in ("2", "3", "4.part"):
        (r / n).mkdir(parents=True); (r / n / "f").write_text(n)
    au.keep_only(r / "3")
    assert [p.name for p in r.iterdir()] == ["3"] and (r / "3" / "f").read_text() == "3"


def test_updates_need_release_keys_and_a_newer_signed_release(tmp_path, monkeypatch):
    import pytest
    monkeypatch.setattr(au, "APP", tmp_path); monkeypatch.setattr(au, "RELEASE_FILE", tmp_path / "data" / "hf_release.json")
    monkeypatch.setattr(au, "STAGE", tmp_path / "data" / "updates")
    (tmp_path / "release").mkdir(); (tmp_path / "release" / "allowed_signers").write_text("# no keys yet\n")
    with pytest.raises(au.Refused, match="no release keys"):
        au.fetch_verified("a" * 40)
    (tmp_path / "release" / "allowed_signers").write_text('bryce namespaces="fly-trader-release" ssh-ed25519 AAAA\n')
    monkeypatch.setattr(au, "_FU", FakeFU(3))
    assert au.fetch_verified("a" * 40)[0]["seq"] == 3
    (tmp_path / "data").mkdir(exist_ok=True); au.RELEASE_FILE.write_text('{"seq": 3}')
    with pytest.raises(au.Refused, match="not newer"):
        au.fetch_verified("b" * 40)


def test_a_refused_release_is_never_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(au, "BAD_FILE", tmp_path / "bad")
    monkeypatch.setattr(au, "fetch_verified", lambda sha: (_ for _ in ()).throw(au.Refused("signature does NOT verify")))
    assert au.update("c" * 40, None) is None and "c" * 40 in au.bad()


def test_the_real_verifier_refuses_an_unsigned_release(tmp_path, monkeypatch):
    """The installed deploy/fly_update.py checks the signature: a manifest signed by another key is refused."""
    import subprocess
    import pytest
    from pathlib import Path as P
    app = tmp_path / "app"; (app / "deploy").mkdir(parents=True); (app / "release").mkdir()
    (app / "deploy" / "fly_update.py").write_text((P(__file__).parents[1] / "deploy" / "fly_update.py").read_text())
    for k in ("good", "evil"):
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(tmp_path / k)], check=True)
    (app / "release" / "allowed_signers").write_text('bryce namespaces="fly-trader-release" ' + (tmp_path / "good.pub").read_text())
    manifest = tmp_path / "release.json"; manifest.write_text('{"schema": 1, "seq": 9, "files": []}')
    subprocess.run(["ssh-keygen", "-Y", "sign", "-f", str(tmp_path / "evil"), "-n", "fly-trader-release", str(manifest)], check=True, capture_output=True)
    monkeypatch.setattr(au, "APP", app); monkeypatch.setattr(au, "STAGE", tmp_path / "stage"); monkeypatch.setattr(au, "_FU", None)
    fu = au._verifier()
    blobs = {"release.json": manifest.read_bytes(), "release.json.sig": (tmp_path / "release.json.sig").read_bytes()}
    monkeypatch.setattr(fu, "http", lambda url, dest=None, timeout=0: blobs[url.rsplit("/", 1)[1]])
    monkeypatch.setattr(au, "_FU", fu)
    with pytest.raises(au.Refused, match="does NOT verify"):
        au.fetch_verified("d" * 40)


ROOT = Path(__file__).parents[1]


def test_an_install_gives_the_start_script_its_executable_bit_back(tmp_path):
    """A release's files arrive without their mode; bootstrap.sh (run from the new tree after every install and boot)
    makes entrypoint.sh executable again before anything can stop it, so a restarted container can exec it."""
    import os
    import subprocess

    import pytest
    lines = (ROOT / "docker" / "bootstrap.sh").read_text().splitlines()
    head = lines[:next(i for i, l in enumerate(lines) if l.startswith("until pg_isready"))]
    assert "cd /app" in head
    script = "\n".join(f"cd {tmp_path}" if l == "cd /app" else l for l in head) + "\n"
    (tmp_path / "docker").mkdir()
    for name in ("entrypoint.sh", "bootstrap.sh"):
        (tmp_path / "docker" / name).write_text("#!/bin/sh\necho started\n"); (tmp_path / "docker" / name).chmod(0o644)
    with pytest.raises(PermissionError):                                  # what Docker hit: exec of a downloaded script
        subprocess.run([str(tmp_path / "docker" / "entrypoint.sh")])
    subprocess.run(["sh", "-c", script], check=True)
    assert os.access(tmp_path / "docker" / "entrypoint.sh", os.X_OK)
    assert subprocess.run([str(tmp_path / "docker" / "entrypoint.sh")], capture_output=True, text=True).stdout == "started\n"


def test_the_image_runs_the_start_script_through_sh():
    """A newly built image does not need the executable bit at all."""
    entry = [l for l in (ROOT / "Dockerfile").read_text().splitlines() if l.startswith("ENTRYPOINT")]
    assert entry == ['ENTRYPOINT ["/bin/sh", "/app/docker/entrypoint.sh"]']


def test_infra_digest_detects_rebuild_vs_recreate_changes(tmp_path):
    app = tmp_path / "app"
    (app / "docker").mkdir(parents=True)
    for rel in au.INFRA_DIGEST_FILES:
        p = app / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"orig {rel}\n")
    img_file = tmp_path / "image_infra_digest"
    au.write_image_infra_manifest(app, img_file)
    assert au.compare_infra(app, img_file)["changed"] is False

    # Entrypoint change requires image rebuild (entrypoint.sh lives in image layer, not a volume)
    (app / "docker" / "entrypoint.sh").write_text("changed entrypoint\n")
    cmp_ep = au.compare_infra(app, img_file)
    assert cmp_ep["changed"] is True and cmp_ep["action"] == "rebuild" and cmp_ep["changed_files"] == ["docker/entrypoint.sh"]

    # Dockerfile -> rebuild
    (app / "Dockerfile").write_text("FROM python:3.14\n")
    cmp_df = au.compare_infra(app, img_file)
    assert cmp_df["changed"] is True and cmp_df["action"] == "rebuild" and "Dockerfile" in cmp_df["changed_files"]


def test_update_status_precedence_and_restart_required(tmp_path, monkeypatch):
    app = tmp_path / "app"
    (app / "data").mkdir(parents=True)
    (app / "docker").mkdir(parents=True)
    (app / "release").mkdir(parents=True)
    (app / "release" / "allowed_signers").write_text('bryce namespaces="fly-trader-release" ssh-ed25519 AAAA\n')
    for rel in au.INFRA_DIGEST_FILES:
        p = app / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"v1 {rel}\n")
    img_file = tmp_path / "img_digest"
    au.write_image_infra_manifest(app, img_file)
    raw = json.dumps({"seq": 30}).encode()
    (app / "release.json").write_bytes(raw)
    (app / "data" / "hf_release.json").write_text(json.dumps({"seq": 30, "manifest_sha256": hashlib.sha256(raw).hexdigest()}))
    monkeypatch.setattr(au, "APP", app)
    monkeypatch.setattr(au, "RELEASE_FILE", app / "data" / "hf_release.json")
    monkeypatch.setattr(au, "REV_FILE", app / "data" / "hf_revision")
    monkeypatch.setattr(au, "BAD_FILE", app / "data" / "hf_bad_revisions")
    monkeypatch.setattr(au, "STATUS_FILE", app / "data" / "autoupdate_status.json")
    monkeypatch.setattr(au, "IMAGE_INFRA_FILE", img_file)

    assert au.update_status(check_remote=False, auto_update=True)["state"] == "up_to_date"
    assert au.update_status(check_remote=False, auto_update=False)["state"] == "disabled"

    # Remote newer release when AUTO_UPDATE=0 vs 1
    monkeypatch.setattr(au, "fetch_upstream_release", lambda repo, timeout_s=8.0: {"seq": 31, "git_commit": "abc1234"})
    st_off = au.update_status(check_remote=True, auto_update=False)
    assert st_off["state"] == "update_available" and st_off["action"] == "rebuild"
    st_on = au.update_status(check_remote=True, auto_update=True)
    assert st_on["state"] == "update_available" and st_on["action"] == "restart"

    # Infra change takes highest precedence -> restart_required
    (app / "Dockerfile").write_text("changed\n")
    st_rr = au.update_status(check_remote=True, auto_update=True)
    assert st_rr["state"] == "restart_required" and st_rr["restart_required"] is True and st_rr["action"] == "rebuild"

    # write_status writes valid JSON atomically
    au.write_status("restart_required", "Rebuild needed", action="rebuild")
    disk = json.loads((app / "data" / "autoupdate_status.json").read_text())
    assert disk["state"] == "restart_required" and disk["infra_changed"] is True


def test_meta_topic_exposes_update_state(console):
    r = console.topic("meta")
    assert r.status_code == 200
    upd = r.json()["update"]
    assert "state" in upd and "restart_required" in upd and "message" in upd

