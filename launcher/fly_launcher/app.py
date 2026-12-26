"""Application bootstrap, single-instance lock, repo discovery, and first-run routing."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import QDir, QLockFile, QSettings
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QSystemTrayIcon

from . import docker_ctl, env_file, theme
from .tray import TrayController
from .widgets import PrerequisitesDialog
from .window import ConfigWindow
from .wizard import SetupWizard


def _is_repo(path: Path) -> bool:
    return (path / "docker-compose.yml").is_file() and (path / "Dockerfile").is_file()


def discover_repo_dir(settings: QSettings) -> Path | None:
    env_p = os.environ.get("FLY_TRADER_REPO", "").strip()
    if env_p and _is_repo(Path(env_p)):
        return Path(env_p)
    saved = str(settings.value("repo_dir", "") or "").strip()
    if saved and _is_repo(Path(saved)):
        return Path(saved)
    # Source checkout layout: <repo>/launcher/fly_launcher/app.py
    here = Path(__file__).resolve()
    candidates = [Path.cwd()]
    if not getattr(sys, "frozen", False) and len(here.parents) > 2:
        candidates.insert(0, here.parents[2])
    for parent in candidates:
        if _is_repo(parent):
            return parent
    return None


def needs_wizard(repo_dir: Path) -> bool:
    env_path = repo_dir / ".env"
    if not env_path.is_file():
        return True
    doc = env_file.EnvDocument.load(env_path)
    return not doc.get("HELIUS_API_KEY", "").strip() or not doc.get("JUPITER_API_KEY", "").strip()


def run(argv: list[str] | None = None) -> int:
    args = list(argv or [])
    tray_only = "--tray-only" in args
    force_wizard = "--wizard" in args
    docker_ctl.ensure_cli_path()

    app = QApplication([sys.argv[0], *args])
    app.setApplicationName("fly-trader Launcher")
    app.setOrganizationName("fly-trader")
    app.setQuitOnLastWindowClosed(False)
    app.setStyleSheet(theme.QSS)

    lock = QLockFile(str(Path(QDir.tempPath()) / "fly-trader-launcher.lock"))
    if not lock.tryLock(100):
        QMessageBox.information(None, "Already running", "fly-trader Launcher is already running in your system tray.")
        return 0

    settings = QSettings()
    repo_dir = discover_repo_dir(settings)

    # Gate startup immediately on required software (Docker, Compose v2, Docker running, WSL 2 on Windows, Git)
    # with direct clickable download links before wizard or main window opens.
    prereqs = docker_ctl.check_prerequisites(repo_dir=repo_dir)
    if docker_ctl.missing_required(prereqs):
        dlg = PrerequisitesDialog(
            prereqs,
            recheck_fn=lambda: docker_ctl.check_prerequisites(repo_dir=repo_dir),
        )
        dlg.raise_()
        dlg.activateWindow()
        if dlg.exec() != PrerequisitesDialog.DialogCode.Accepted:
            return 1

    if repo_dir is None:
        chosen = QFileDialog.getExistingDirectory(None, "Locate your fly-trader repository folder")
        if not chosen:
            return 1
        repo_dir = Path(chosen)
        if not _is_repo(repo_dir):
            repo_prereqs = docker_ctl.check_prerequisites(repo_dir=repo_dir)
            PrerequisitesDialog(
                repo_prereqs,
                recheck_fn=lambda: docker_ctl.check_prerequisites(repo_dir=repo_dir),
            ).exec()
            if not _is_repo(repo_dir):
                return 1
    settings.setValue("repo_dir", str(repo_dir))

    if force_wizard or needs_wizard(repo_dir):
        wiz = SetupWizard(repo_dir)
        wiz.raise_()
        wiz.activateWindow()
        wiz.exec()
        repo_dir = wiz.repo_dir
        settings.setValue("repo_dir", str(repo_dir))

    win = ConfigWindow(repo_dir)
    tray_ctl = TrayController(repo_dir, win)
    if QSystemTrayIcon.isSystemTrayAvailable():
        tray_ctl.show()
        if not tray_only:
            win.show()
            win.raise_()
            win.activateWindow()
    else:
        win.show()
        win.raise_()
        win.activateWindow()
        tray_ctl.poll(check_remote=True)

    return app.exec()
