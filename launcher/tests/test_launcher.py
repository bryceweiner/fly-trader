"""Comprehensive tests for fly_launcher (pure logic + offscreen Qt smoke tests, synthetic fixtures only)."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import plistlib
import subprocess
from pathlib import Path

import httpx
import pytest

from fly_launcher import autostart, docker_ctl, env_file, probes, updates


def test_env_write_inplace_preserves_inode_comments_unknown_keys_and_mode(tmp_path):
    p = tmp_path / ".env"
    original = (
        "# header comment\r\n"
        "export HELIUS_API_KEY=old_helius_123456\r\n"
        "UNKNOWN_CUSTOM_VAR=keep_me\r\n"
        "# mid comment\r\n"
        "CAPITAL_SOL=0.5\r\n"
    )
    p.write_bytes(original.encode("utf-8"))
    if os.name == "posix":
        os.chmod(p, 0o644)
    ino_before = p.stat().st_ino

    doc = env_file.EnvDocument.load(p)
    rendered = doc.render({"HELIUS_API_KEY": "new_helius_987654", "NEW_KEY": "abc"})
    res = env_file.write_inplace(p, rendered)

    assert res["preserved_inode"] is True
    assert p.stat().st_ino == ino_before
    raw = p.read_bytes()
    assert b"\r" not in raw
    text = raw.decode("utf-8")
    assert "# header comment" in text
    assert "# mid comment" in text
    assert "export HELIUS_API_KEY=new_helius_987654" in text
    assert "UNKNOWN_CUSTOM_VAR=keep_me" in text
    assert "NEW_KEY=abc" in text
    if os.name == "posix":
        assert (p.stat().st_mode & 0o777) == 0o600


def test_masked_diff_and_scrub_never_leak_secrets():
    old = {"HELIUS_API_KEY": "secret_old_111111", "CAPITAL_SOL": "0.5"}
    new = {"HELIUS_API_KEY": "secret_new_222222", "CAPITAL_SOL": "1.0"}
    diffs = dict((k, (ov, nv)) for k, ov, nv in env_file.masked_diff(old, new))
    assert "secret_old_111111" not in str(diffs)
    assert "secret_new_222222" not in str(diffs)
    assert diffs["CAPITAL_SOL"] == ("0.5", "1.0")
    assert "changed" in diffs["HELIUS_API_KEY"][1]

    scrubbed = env_file.scrub_text(
        f"url=https://u:pw123@h/?api-key=secret_new_222222 key=0x{'aa'*32} b58={'5'*88}",
        new,
    )
    assert "secret_new_222222" not in scrubbed
    assert "pw123" not in scrubbed
    assert "aa" * 32 not in scrubbed
    assert "5" * 88 not in scrubbed


def test_validators_and_presets():
    assert env_file.validate_solana_pubkey("1" * 32) is None
    assert env_file.validate_solana_pubkey("not-valid-0OIl") is not None
    assert env_file.validate_evm_address("0x" + "1a" * 20) is None
    assert env_file.validate_evm_address("0x1234") is not None
    assert env_file.validate_evm_private_key("0x" + "2b" * 32) is None
    assert env_file.validate_evm_private_key("bad") is not None
    assert env_file.validate_http_url("https://rpc.example.com") is None
    assert env_file.validate_http_url("ftp://rpc.example.com") is not None
    assert env_file.validate_hosts_list("192.168.1.5, box.local") is None
    assert env_file.validate_hosts_list("http://192.168.1.5") is not None

    errs = env_file.validate_settings({
        "HELIUS_API_KEY": "h_123456",
        "JUPITER_API_KEY": "j_123456",
        "CAPITAL_SOL": "0.5",
        "GAS_RESERVE_SOL": "0.6",
        "MIN_POSITION_SOL": "0.1",
        "MAX_POSITION_SOL": "0.05",
        "RH_BOT_PRIVATE_KEY": "0x" + "3c" * 32,
    })
    assert any("GAS_RESERVE_SOL" in e for e in errs)
    assert any("MIN_POSITION_SOL" in e for e in errs)
    assert any("RH_BOT_ADDRESS" in e for e in errs)

    paper = env_file.apply_preset("paper_only", {"LIVE_ENABLED": "1", "RH_LIVE_ENABLED": "1"})
    assert paper["LIVE_ENABLED"] == "0" and paper["RH_LIVE_ENABLED"] == "0" and paper["ELY_LIVE_ENABLED"] == "0"


def test_probes_mock_transport_and_chain_id_check():
    def handler(req: httpx.Request) -> httpx.Response:
        u = str(req.url)
        if "helius" in u:
            return httpx.Response(200, json={"result": "ok"})
        if "jup.ag" in u:
            return httpx.Response(403)
        if "hypersync" in u:
            return httpx.Response(200, json={"height": 42})
        if "alchemy" in u:
            return httpx.Response(200, json={"result": hex(4663)})
        if "montra" in u:
            return httpx.Response(200, json={"result": hex(99999)})  # mismatch!
        return httpx.Response(200, json={"result": "ok"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as cli:
        assert probes.probe_helius("h_tok_123456", cli).ok is True
        jup = probes.probe_jupiter("j_tok_123456", cli)
        assert jup.ok is False and jup.status == "error"
        assert probes.probe_envio("e_tok_123456", client=cli).ok is True
        assert probes.probe_alchemy_rh("a_tok_123456", client=cli).ok is True
        ely = probes.probe_elysium_rpc(client=cli)
        assert ely.ok is False and "mismatch" in ely.message


def test_updates_precedence_and_banners(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    raw = json.dumps({"seq": 30}).encode()
    (tmp_path / "release.json").write_bytes(raw)
    (data / "hf_release.json").write_text(json.dumps({"seq": 30, "manifest_sha256": hashlib.sha256(raw).hexdigest()}))
    (data / "autoupdate_status.json").write_text(json.dumps({"state": "up_to_date", "installed_seq": 30, "auto_update": True}))
    u_ok = updates.check_update_status(tmp_path, check_remote=False, check_api=False)
    assert u_ok.state == "up_to_date" and not u_ok.restart_required

    (data / "autoupdate_status.json").write_text(json.dumps({
        "state": "restart_required", "infra_changed": True, "action": "rebuild",
        "changed_files": ["Dockerfile"], "installed_seq": 30, "auto_update": True,
    }))
    u_rr = updates.check_update_status(tmp_path, check_remote=False, check_api=False)
    assert u_rr.state == "restart_required" and u_rr.restart_required is True and "RESTART REQUIRED" in u_rr.banner_text
    assert u_rr.action == "rebuild"

    (data / "autoupdate_status.json").write_text(json.dumps({"state": "update_failed", "installed_seq": 30, "auto_update": True, "message": "rolled back"}))
    u_fail = updates.check_update_status(tmp_path, check_remote=False, check_api=False)
    assert u_fail.state == "update_failed" and u_fail.severity == "error"

    # Stopped container with AUTO_UPDATE=0 in .env reports disabled even if saved status was stale up_to_date
    (tmp_path / ".env").write_text("AUTO_UPDATE=0\n")
    (data / "autoupdate_status.json").write_text(json.dumps({"state": "up_to_date", "installed_seq": 30, "auto_update": True}))
    u_off = updates.check_update_status(tmp_path, check_remote=False, check_api=False)
    assert u_off.state == "disabled" and u_off.auto_update is False


def test_docker_ctl_safety_and_wallet_overwrite_guards(tmp_path):
    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    (tmp_path / "docker-compose.yml").write_text("services:\n  fly: {}\n")
    (tmp_path / ".env").write_text("BOT_PRIVATE_KEY=\nHELIUS_API_KEY=secret_val_123456\n")

    ok, msg = docker_ctl.run_wallet_cli(tmp_path, "sol", "new", run=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not exec")))
    assert ok is False and "empty BOT_PRIVATE_KEY" in msg

    (tmp_path / ".env").write_text("BOT_PRIVATE_KEY=existing_synthetic_key\n")
    ok2, msg2 = docker_ctl.run_wallet_cli(tmp_path, "sol", "new", run=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not exec")))
    assert ok2 is False and "already exists" in msg2

    # Running container + malformed check-restart-safety output => fail closed (unknown_state=True, safe=False)
    def fake_run(cmd, **kw):
        if "ps" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="cid123\n", stderr="")
        if "inspect" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="running healthy 0\n", stderr="")
        if "check-restart-safety" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stdout="not-json", stderr="boom")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    safety = docker_ctl.check_restart_safety(tmp_path, run=fake_run)
    assert safety["safe"] is False and safety["unknown_state"] is True

    # Diagnostics redact secret values
    diag = docker_ctl.build_redacted_diagnostics(tmp_path, run=fake_run)
    assert "existing_synthetic_key" not in diag


def test_autostart_plist_and_windows_run_format():
    plist = plistlib.loads(autostart.build_macos_plist(["/usr/bin/python3", "-m", "fly_launcher", "--tray-only"]))
    assert plist["Label"] == autostart.APP_LABEL
    assert plist["RunAtLoad"] is True
    assert autostart.format_windows_run_command([r"C:\Program Files\fly\launcher.exe", "--tray-only"]) == r'"C:\Program Files\fly\launcher.exe" --tray-only'


def test_qt_offscreen_smoke(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    PySide6 = pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from fly_launcher import qr, tray, widgets, window, wizard

    app = QApplication.instance() or QApplication([])
    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    (tmp_path / "docker-compose.yml").write_text("services:\n  fly: {}\n")
    (tmp_path / ".env").write_text("HELIUS_API_KEY=demo_h_123456\nJUPITER_API_KEY=demo_j_123456\n")

    q = qr.QrWidget("1" * 32, 128)
    assert len(q._matrix) > 0
    s = widgets.SecretLineEdit(confirm_reveal=False)
    s.setText("abc")
    assert s.text() == "abc"
    diff_dlg = widgets.DiffConfirmDialog([("CAPITAL_SOL", "0.5", "1.0")], "recreate needed")
    assert diff_dlg is not None
    rs_dlg = widgets.RestartSafetyDialog("Restart", {"unknown_state": True, "error": "test"})
    assert rs_dlg.ok_btn.isEnabled() is False
    rs_dlg.confirm_cb.setChecked(True)
    assert rs_dlg.ok_btn.isEnabled() is True

    win = window.ConfigWindow(tmp_path)
    upd = updates.UpdateInfo(
        state="restart_required", message="Dockerfile changed.", banner_text="RESTART REQUIRED: Dockerfile changed.",
        severity="warn", action="rebuild", restart_required=True, installed_seq=30,
    )
    st = docker_ctl.ContainerStatus(True, True, "running", "healthy")
    win.apply_status(st, upd)
    assert "RESTART REQUIRED" in win.update_lbl.text()
    assert win.update_action_btn.text() == "Rebuild & Restart"

    ctl = tray.TrayController(tmp_path, win)
    ctl._on_poll((st, upd))
    assert "Restart Required" in ctl.act_status.text()

    wiz = wizard.SetupWizard(tmp_path)
    assert wiz.pageIds()

    # PrerequisitesDialog blocks Continue while any required item is missing, then unlocks on re-check
    opened: list[str] = []
    missing_items = [
        docker_ctl.PrerequisiteItem(
            id="docker", name="Docker Desktop", ok=False, required=True,
            summary="Missing Docker.", download_url="https://www.docker.com/products/docker-desktop/",
            download_label="Download Docker Desktop", install_cmd="winget install -e --id Docker.DockerDesktop",
        ),
        docker_ctl.PrerequisiteItem(id="git", name="Git", ok=True, required=True, summary="Git OK."),
    ]
    fixed_items = [
        docker_ctl.PrerequisiteItem(id="docker", name="Docker Desktop", ok=True, required=True, summary="Docker OK."),
        docker_ctl.PrerequisiteItem(id="git", name="Git", ok=True, required=True, summary="Git OK."),
    ]
    pdlg = widgets.PrerequisitesDialog(missing_items, recheck_fn=lambda: fixed_items, open_url_fn=opened.append)
    assert pdlg.continue_btn.isEnabled() is False
    pdlg.set_items(fixed_items)
    assert pdlg.continue_btn.isEnabled() is True
    # Verify clicking download button invokes open_url_fn
    pdlg2 = widgets.PrerequisitesDialog(missing_items, open_url_fn=opened.append)
    from PySide6.QtWidgets import QPushButton
    dl_btns = [b for b in pdlg2.findChildren(QPushButton) if b.text() == "Download Docker Desktop"]
    assert len(dl_btns) == 1
    dl_btns[0].click()
    assert opened == ["https://www.docker.com/products/docker-desktop/"]
    assert app is not None


def test_check_prerequisites_cross_platform(tmp_path):
    # Windows missing WSL 2, Docker, Git
    win_items = {
        i.id: i for i in docker_ctl.check_prerequisites(
            repo_dir=tmp_path,
            run=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr=""),
            which=lambda name: None,
            platform_name="win32",
            os_name="nt",
        )
    }
    assert win_items["wsl2"].ok is False and "microsoft.com" in (win_items["wsl2"].download_url or "")
    assert win_items["docker"].ok is False and "docker.com" in (win_items["docker"].download_url or "")
    assert win_items["git"].ok is False and "git-scm.com" in (win_items["git"].download_url or "")
    assert win_items["repo"].ok is False and "github.com" in (win_items["repo"].download_url or "")
    assert len(docker_ctl.missing_required(list(win_items.values()))) >= 5

    # macOS with Docker missing shows OrbStack alternative
    mac_items = {
        i.id: i for i in docker_ctl.check_prerequisites(
            repo_dir=None,
            run=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr=""),
            which=lambda name: "/usr/bin/git" if name == "git" else None,
            platform_name="darwin",
            os_name="posix",
        )
    }
    assert mac_items["git"].ok is True
    assert mac_items["docker"].ok is False and mac_items["docker"].alt_url == "https://orbstack.dev"

    # Linux all green when git + docker + compose v2 + daemon + repo present
    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    (tmp_path / "docker-compose.yml").write_text("services:\n  fly: {}\n")
    lin_items = {
        i.id: i for i in docker_ctl.check_prerequisites(
            repo_dir=tmp_path,
            run=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="27.0.0\n", stderr=""),
            which=lambda name: f"/usr/bin/{name}",
            platform_name="linux",
            os_name="posix",
        )
    }
    assert docker_ctl.missing_required(list(lin_items.values())) == []


def test_ensure_cli_path_augments_minimal_gui_path(monkeypatch):
    import sys
    monkeypatch.setenv("PATH", os.pathsep.join(["/usr/bin", "/bin"]))
    new_path = docker_ctl.ensure_cli_path()
    parts = new_path.split(os.pathsep)
    assert "/usr/bin" in parts and "/bin" in parts
    if sys.platform == "darwin":
        for cand in ("/opt/homebrew/bin", "/usr/local/bin", "/Applications/Docker.app/Contents/Resources/bin"):
            if Path(cand).is_dir():
                assert cand in parts
    # Idempotent: no duplicates on repeat calls
    assert len(docker_ctl.ensure_cli_path().split(os.pathsep)) == len(parts)


def test_windows_wsl_version_parsing():
    # Ubuntu-24.04 on WSL 1 must NOT pass just because "2" appears in the distro name.
    def run_wsl1(cmd, **kw):
        if "-l" in cmd:
            out = "\ufeff  NAME            STATE           VERSION\r\n* Ubuntu-24.04    Stopped         1\r\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=out.encode("utf-16le").decode("latin1"), stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="Default Version: 2\n", stderr="")

    ok1, msg1 = docker_ctl._check_windows_wsl(which=lambda _: r"C:\Windows\System32\wsl.exe", run=run_wsl1)
    assert ok1 is False and "WSL 2" in msg1

    def run_wsl2(cmd, **kw):
        if "-l" in cmd:
            out = "\ufeff  NAME            STATE           VERSION\r\n* Ubuntu-24.04    Running         2\r\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=out.encode("utf-16le").decode("latin1"), stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="Default Version: 2\n", stderr="")

    ok2, _ = docker_ctl._check_windows_wsl(which=lambda _: r"C:\Windows\System32\wsl.exe", run=run_wsl2)
    assert ok2 is True


def test_ensure_cli_path_windows_candidates(monkeypatch, tmp_path):
    prog = tmp_path / "Program Files"
    local = tmp_path / "LocalAppData"
    docker_bin = prog / "Docker" / "Docker" / "resources" / "bin"
    git_bin = local / "Programs" / "Git" / "cmd"
    docker_bin.mkdir(parents=True)
    git_bin.mkdir(parents=True)
    monkeypatch.setenv("ProgramFiles", str(prog))
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    parts = docker_ctl.ensure_cli_path(platform_name="win32", os_name="nt").split(os.pathsep)
    assert str(docker_bin) in parts and str(git_bin) in parts


def test_entry_point_has_no_relative_import_crash():
    import importlib.util
    launcher_dir = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("launcher_entry_test", launcher_dir / "launcher_entry.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(mod.main)

    # Simulate executing __main__.py directly (what caused PyInstaller ImportError previously)
    main_spec = importlib.util.spec_from_file_location("pkg_main_direct", launcher_dir / "fly_launcher" / "__main__.py")
    assert main_spec and main_spec.loader
    main_mod = importlib.util.module_from_spec(main_spec)
    main_spec.loader.exec_module(main_mod)
    assert callable(main_mod.main)


def test_clone_repository_guards_and_command(tmp_path):
    # Non-empty non-repo folder refused
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "file.txt").write_text("hi")
    ok, msg = docker_ctl.clone_repository(busy, run=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not clone")))
    assert ok is False and "not empty" in msg

    # Existing valid repo accepted without calling git
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "Dockerfile").write_text("FROM scratch\n")
    (existing / "docker-compose.yml").write_text("services:\n  fly: {}\n")
    ok2, msg2 = docker_ctl.clone_repository(existing, run=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not clone")))
    assert ok2 is True and "already exists" in msg2

    # Fresh target invokes git clone -b distribution
    target = tmp_path / "fresh"
    seen: list[list[str]] = []

    def fake_clone(cmd, **kw):
        seen.append(cmd)
        target.mkdir(parents=True, exist_ok=True)
        (target / "Dockerfile").write_text("FROM scratch\n")
        (target / "docker-compose.yml").write_text("services:\n  fly: {}\n")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    ok3, msg3 = docker_ctl.clone_repository(target, run=fake_clone)
    assert ok3 is True and "distribution" in msg3
    assert seen == [["git", "clone", "-b", "distribution", "--", docker_ctl.DEFAULT_REPO_URL, str(target)]]


def test_repo_setup_dialog_messages(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from fly_launcher import widgets

    _app = QApplication.instance() or QApplication([])
    dlg = widgets.RepoSetupDialog(initial_dir=tmp_path / "missing")
    # Invalid empty path keeps dialog open with clear inline message
    dlg._use_existing()
    assert "Dockerfile" in dlg.status_lbl.text() and dlg.selected_repo is None

    # master-like git repo (no Dockerfile) specifically mentions distribution branch
    master_dir = tmp_path / "master_like"
    (master_dir / ".git").mkdir(parents=True)
    dlg.path_edit.setText(str(master_dir))
    dlg._use_existing()
    assert "distribution" in dlg.status_lbl.text() and dlg.selected_repo is None

    # Valid distribution checkout accepted
    valid_dir = tmp_path / "dist_like"
    valid_dir.mkdir()
    (valid_dir / "Dockerfile").write_text("FROM scratch\n")
    (valid_dir / "docker-compose.yml").write_text("services:\n  fly: {}\n")
    dlg.path_edit.setText(str(valid_dir))
    dlg._use_existing()
    assert dlg.selected_repo == valid_dir


def test_parse_git_progress_and_button_state(tmp_path, monkeypatch):
    assert docker_ctl.parse_git_progress("Counting objects: 50% (10/20)") == (1, "Counting objects: 50% (10/20)")
    p_recv, det_recv = docker_ctl.parse_git_progress("Receiving objects: 50% (500/1000), 12.0 MiB | 4.0 MiB/s")
    assert p_recv == 45 and "Receiving objects: 50%" in (det_recv or "")
    assert docker_ctl.parse_git_progress("Resolving deltas: 50% (50/100)")[0] == 90
    assert docker_ctl.parse_git_progress("Updating files: 100% (400/400)")[0] == 100
    assert docker_ctl.parse_git_progress("fatal: repository not found") == (None, None)

    target = tmp_path / "prog"
    events: list[tuple[int, str]] = []

    def fake_run(cmd, **kw):
        assert "--progress" in cmd
        target.mkdir(parents=True, exist_ok=True)
        (target / "Dockerfile").write_text("FROM scratch\n")
        (target / "docker-compose.yml").write_text("services:\n  fly: {}\n")
        err = "Receiving objects: 25% (1/4)\rReceiving objects: 100% (4/4)\rResolving deltas: 0% (0/2)\rResolving deltas: 100% (2/2)\n"
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=err)

    ok, _ = docker_ctl.clone_repository(target, run=fake_run, progress_cb=lambda p, d: events.append((p, d)))
    assert ok is True
    pcts = [p for p, _ in events]
    assert pcts == sorted(pcts) and pcts[-1] == 100 and any(0 < p < 100 for p in pcts)

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from fly_launcher import widgets

    _app = QApplication.instance() or QApplication([])
    dlg = widgets.RepoSetupDialog(initial_dir=tmp_path / "dst")
    dlg.clone_btn.setEnabled(False)
    dlg._on_clone_progress(42, "Receiving objects: 46%")
    assert dlg.clone_btn.isEnabled() is False
    assert dlg.clone_btn.text() == "Downloading 42%"
    assert "Receiving objects: 46%" in dlg.status_lbl.text()
    dlg._on_cloned(tmp_path / "dst", (False, "network error"))
    assert dlg.clone_btn.isEnabled() is True
    assert dlg.clone_btn.text() == widgets._CLONE_BTN_LABEL
    assert "network error" in dlg.status_lbl.text()


def test_key_help_catalog_and_buttons(monkeypatch):
    from fly_launcher import key_help

    required_keys = (
        "HELIUS_API_KEY", "JUPITER_API_KEY", "SIGNER_RPC_URL", "SIGNER_RPC_FALLBACK_URLS",
        "SOLANA_RPC_FALLBACK_URLS", "ENVIO_API_TOKEN", "ENVIO_HYPERSYNC_RPM",
        "ALCHEMY_API_KEY", "QUICKNODE_RH_API_URL", "ELY_RPC_URL_TX", "HL_PRIVATE_KEY",
    )
    for k in required_keys:
        entry = key_help.KEY_HELP[k]
        assert entry.url.startswith("https://")
        assert len(entry.steps) >= 2

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QPushButton
    from fly_launcher import widgets

    _app = QApplication.instance() or QApplication([])
    field = widgets.SecretLineEdit("hint", help_key="HELIUS_API_KEY")
    assert field.help_btn is not None and field.help_btn.text() == "Help"
    opened: list[str] = []
    hdlg = widgets.KeyHelpDialog(key_help.KEY_HELP["HELIUS_API_KEY"], open_url_fn=opened.append)
    btns = [b for b in hdlg.findChildren(QPushButton) if b.text() == "Open Helius Dashboard"]
    assert len(btns) == 1
    btns[0].click()
    assert opened == ["https://dashboard.helius.dev"]


def test_brand_icon_assets_and_tray_icon(monkeypatch):
    assets = Path(__file__).resolve().parents[1] / "fly_launcher" / "assets"
    for name in ("app_icon.png", "app_icon.icns", "app_icon.ico"):
        p = assets / name
        assert p.is_file() and p.stat().st_size > 1000
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from fly_launcher import tray

    _app = QApplication.instance() or QApplication([])
    assert tray._asset_icon_path() is not None
    assert not tray.make_app_icon().isNull()
    assert not tray.make_tray_icon("green").isNull()


def test_welcome_guide_dialog_and_naming(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QPushButton
    from fly_launcher import tray, widgets, window

    _app = QApplication.instance() or QApplication([])
    opened: list[str] = []
    gd = widgets.WelcomeGuideDialog(dashboard_url="http://127.0.0.1:8501", open_url_fn=opened.append)
    assert gd.close_btn.text() == "Close"
    assert "App Console" in gd.windowTitle() and "Dashboard" in gd.windowTitle()
    open_btns = [b for b in gd.findChildren(QPushButton) if b.text() == "Open Dashboard"]
    assert len(open_btns) == 1
    open_btns[0].click()
    assert opened == ["http://127.0.0.1:8501"]

    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    (tmp_path / "docker-compose.yml").write_text("services:\n  fly: {}\n")
    (tmp_path / ".env").write_text("HELIUS_API_KEY=demo_h_123456\nJUPITER_API_KEY=demo_j_123456\n")
    win = window.ConfigWindow(tmp_path)
    assert win.windowTitle() == "fly-trader App Console"
    ctl = tray.TrayController(tmp_path, win)
    labels = [a.text() for a in ctl.menu.actions() if a.text()]
    assert "Open Dashboard" in labels and "Open App Console…" in labels


def test_env_hardening_injection_symlink_scrub_and_https(tmp_path):
    # Invalid keys and control chars rejected in render() and validate_settings()
    doc = env_file.EnvDocument.parse("CAPITAL_SOL=0.5\n")
    with pytest.raises(ValueError):
        doc.render({"BAD-KEY": "1"})
    with pytest.raises(ValueError):
        doc.render({"CAPITAL_SOL": "0.5\nEVIL=1"})
    with pytest.raises(ValueError):
        doc.render({"CAPITAL_SOL": "0.5\rEVIL=1"})
    with pytest.raises(ValueError):
        doc.render({"CAPITAL_SOL": "0.5\x00"})
    with pytest.raises(ValueError):
        doc.render({"CAPITAL_SOL\n": "0.5"})

    # Values with spaces or '#' are quoted and round-trip cleanly
    rendered = doc.render({"NOTE_VAL": "hello # world", "QUOTE_VAL": 'a"b\\c'})
    assert 'NOTE_VAL="hello # world"' in rendered
    parsed = env_file.EnvDocument.parse(rendered)
    assert parsed.get("NOTE_VAL") == "hello # world"
    assert parsed.get("QUOTE_VAL") == 'a"b\\c'

    # Symlink refused by write_inplace()
    if os.name == "posix":
        real = tmp_path / "real.env"
        real.write_text("A=1\n")
        sym = tmp_path / ".env"
        sym.symlink_to(real)
        with pytest.raises(OSError):
            env_file.write_inplace(sym, "A=2\n")

    # Scrub 84-char base58 and 64-int JSON key array
    arr64 = "[" + ", ".join(str(i % 256) for i in range(64)) + "]"
    scrubbed = env_file.scrub_text(f"k={'5'*84} arr={arr64}")
    assert "5" * 84 not in scrubbed
    assert arr64 not in scrubbed

    # Plaintext http:// rejected for remote RPCs, allowed for localhost
    errs = env_file.validate_settings({
        "HELIUS_API_KEY": "h_123456",
        "JUPITER_API_KEY": "j_123456",
        "SIGNER_RPC_URL": "http://rpc.remote.example",
        "RH_RPC_URL": "http://127.0.0.1:8545",
        "BAD KEY": "1",
    })
    assert any("SIGNER_RPC_URL" in e and "https://" in e for e in errs)
    assert not any("RH_RPC_URL" in e for e in errs)
    assert any("Invalid environment variable name" in e for e in errs)


def test_compose_file_allowlist_and_unknown_container_safety(tmp_path):
    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    (tmp_path / "docker-compose.yml").write_text("services:\n  fly: {}\n")
    for bad in ("-f/etc/passwd", "../evil.yml", "/tmp/evil.yml", "docker-compose.override.yml"):
        (tmp_path / ".env").write_text(f"COMPOSE_FILE={bad}\n")
        with pytest.raises(ValueError):
            docker_ctl.compose_files(tmp_path)

    (tmp_path / ".env").write_text("COMPOSE_FILE=docker-compose.yml:docker/compose.volumes.yml\n")
    assert docker_ctl.compose_files(tmp_path) == ["docker-compose.yml", "docker/compose.volumes.yml"]

    # When container_status fails (status == unknown / error set), check_restart_safety MUST fail closed
    def failing_ps(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="docker daemon down")

    safety = docker_ctl.check_restart_safety(tmp_path, run=failing_ps)
    assert safety["safe"] is False and safety["unknown_state"] is True


def test_updates_hf_repo_validation_redirect_guard_and_remote_failure(tmp_path, monkeypatch):
    assert updates.is_valid_hf_repo("bryceweiner/fly-trader") is True
    assert updates.is_valid_hf_repo("../evil") is False
    assert updates.is_valid_hf_repo("a/b/c") is False
    assert updates.is_valid_hf_repo("owner/repo..name") is False

    # Bad redirect target blocked
    def bad_redirect(req: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "http://evil.example/release.json"})

    orig_client = httpx.Client

    def make_client(**kw):
        kw["transport"] = httpx.MockTransport(bad_redirect)
        return orig_client(**kw)

    monkeypatch.setattr(updates.httpx, "Client", make_client)
    assert updates._fetch_upstream_release("bryceweiner/fly-trader") is None

    # Remote fetch failure returns state="unknown" instead of "up_to_date"
    data = tmp_path / "data"
    data.mkdir()
    (data / "autoupdate_status.json").write_text(json.dumps({"state": "up_to_date", "installed_seq": 30, "auto_update": True}))
    u = updates.check_update_status(tmp_path, check_remote=True, check_api=False)
    assert u.state == "unknown" and u.severity == "warn"


def test_audit3_p1d_launcher_scrub_validation_rebuild_guard_and_clone_watchdog(tmp_path, monkeypatch):
    """MED-31, MED-35, LOW-10: path-auth RPC/DB scrubbing, COMPOSE_FILE/HF_REPO/UPDATE_INTERVAL_S validation,
    rebuild_and_restart git sync + tray guard=True, and clone_repository watchdog timeout on silent stall."""
    # 1. MED-35: SECRET_KEYS synced with fly_trader/config.py SECRET_ENV_NAMES (parsed via AST so standalone
    #    launcher CI runs without installing fly_trader) & scrubs path-authenticated RPC/DB URLs
    cfg_path = Path(__file__).resolve().parents[2] / "fly_trader" / "config.py"
    tree = ast.parse(cfg_path.read_text(encoding="utf-8"), filename=str(cfg_path))
    secret_env_names: tuple[str, ...] | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "SECRET_ENV_NAMES":
                    secret_env_names = ast.literal_eval(node.value)
                    break
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "SECRET_ENV_NAMES":
            assert node.value is not None
            secret_env_names = ast.literal_eval(node.value)
        if secret_env_names is not None:
            break
    assert secret_env_names is not None and len(secret_env_names) >= 20
    missing = set(secret_env_names) - set(env_file.SECRET_KEYS)
    assert missing == set(), f"launcher SECRET_KEYS missing: {missing}"

    sol_rpc = "https://my-node.solana-mainnet.quiknode.pro/supersecretpathtoken12345/"
    rh_rpc = "https://rh.quiknode.pro/rhsecretpathtoken99999/"
    ely_rpc = "https://ely.example.com/v2/elysecretpathtoken77777"
    db_url = "postgresql://fly:dbpass999@db:5432/fly_trader"
    hc_url = "https://hc-ping.com/11112222-3333-4444-5555-666677778888"
    env_vals = {
        "HELIUS_API_KEY": "helius_12345678",
        "JUPITER_API_KEY": "jupiter_12345678",
        "SOLANA_RPC_URL": sol_rpc,
        "RH_RPC_URL": rh_rpc,
        "ELY_RPC_URL": ely_rpc,
        "DATABASE_URL": db_url,
        "HEALTHCHECK_URL": hc_url,
    }
    raw_log = f"err {sol_rpc} and {sol_rpc.rstrip('/')} and {rh_rpc} and {ely_rpc} and {db_url} and {hc_url}"
    scrubbed = env_file.scrub_text(raw_log, env_vals)
    for tok in ("supersecretpathtoken12345", "rhsecretpathtoken99999", "elysecretpathtoken77777", "dbpass999", "11112222-3333"):
        assert tok not in scrubbed

    # 2. MED-35: validate_settings validates COMPOSE_FILE, HF_REPO, UPDATE_INTERVAL_S
    bad_errs = env_file.validate_settings({
        "HELIUS_API_KEY": "helius_12345678",
        "JUPITER_API_KEY": "jupiter_12345678",
        "COMPOSE_FILE": "docker-compose.yml,docker-compose.typo.yml",
        "HF_REPO": "../../evil",
        "UPDATE_INTERVAL_S": "0",
    })
    assert any("COMPOSE_FILE" in e for e in bad_errs)
    assert any("HF_REPO" in e for e in bad_errs)
    assert any("UPDATE_INTERVAL_S" in e for e in bad_errs)

    bad_neg = env_file.validate_settings({
        "HELIUS_API_KEY": "helius_12345678",
        "JUPITER_API_KEY": "jupiter_12345678",
        "COMPOSE_FILE": "docker-compose.yml:docker-compose.cuda.yml",
        "HF_REPO": "bryceweiner/fly-trader",
        "UPDATE_INTERVAL_S": "-10",
    })
    assert len(bad_neg) == 1 and "UPDATE_INTERVAL_S" in bad_neg[0]

    ok_errs = env_file.validate_settings({
        "HELIUS_API_KEY": "helius_12345678",
        "JUPITER_API_KEY": "jupiter_12345678",
        "COMPOSE_FILE": "docker-compose.yml:docker-compose.cuda.yml",
        "HF_REPO": "bryceweiner/fly-trader",
        "UPDATE_INTERVAL_S": "3600",
    })
    assert ok_errs == []

    # 3. MED-31: rebuild_and_restart uses sync_and_build when .git exists and falls back only when .git is absent
    called: list[str] = []
    monkeypatch.setattr(docker_ctl, "sync_and_build", lambda d, run=docker_ctl._default_run: called.append("sync") or (True, "synced"))
    monkeypatch.setattr(docker_ctl, "build_and_start", lambda d, run=docker_ctl._default_run: called.append("build") or (True, "built"))
    git_repo = tmp_path / "git_repo"
    (git_repo / ".git").mkdir(parents=True)
    assert docker_ctl.rebuild_and_restart(git_repo) == (True, "synced")
    assert called == ["sync"]
    no_git_repo = tmp_path / "no_git_repo"
    no_git_repo.mkdir()
    assert docker_ctl.rebuild_and_restart(no_git_repo) == (True, "built")
    assert called == ["sync", "build"]

    # Static AST/source verification for window.py & tray.py wiring (works even without PySide6)
    win_src = (Path(__file__).resolve().parents[1] / "fly_launcher" / "window.py").read_text(encoding="utf-8")
    tray_src = (Path(__file__).resolve().parents[1] / "fly_launcher" / "tray.py").read_text(encoding="utf-8")
    assert "docker_ctl.sync_and_build" in win_src
    assert 'self._run_stack_action("Rebuild & Restart", self._rebuild_stack, guard=True)' in win_src
    assert 'self.window._run_stack_action("Rebuild & Restart", self.window._rebuild_stack, guard=True)' in tray_src
    assert "docker_ctl.build_and_start" not in tray_src
    assert "guard=False" not in tray_src

    # 4. LOW-10: clone_repository watchdog kills silent stalling subprocess promptly and uses stdout=DEVNULL
    import sys
    import time as _time

    seen_kwargs: list[dict] = []
    real_popen = subprocess.Popen

    def _stalling_popen(cmd, **kw):
        seen_kwargs.append(dict(kw))
        return real_popen([sys.executable, "-c", "import time; time.sleep(30)"], **kw)

    monkeypatch.setattr(docker_ctl, "_CLONE_TIMEOUT_S", 0.25)
    monkeypatch.setattr(docker_ctl.subprocess, "Popen", _stalling_popen)
    t0 = _time.monotonic()
    ok_c, msg_c = docker_ctl.clone_repository(tmp_path / "stall_clone", progress_cb=lambda p, d: None)
    elapsed = _time.monotonic() - t0
    assert ok_c is False and "timed out" in msg_c
    assert elapsed < 3.0, f"watchdog failed to unblock silent stall promptly (took {elapsed:.2f}s)"
    assert seen_kwargs and seen_kwargs[0].get("stdout") == subprocess.DEVNULL

