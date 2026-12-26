"""System tray controller with dynamic sharp status icon, menu, browser launch, and update alerts."""
from __future__ import annotations

import sys
import time
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Qt, QUrl
from PySide6.QtGui import QAction, QColor, QDesktopServices, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from . import autostart, docker_ctl, theme, updates
from .widgets import WorkerThread
from .window import ConfigWindow


def _asset_icon_path() -> Path | None:
    candidates = [Path(__file__).resolve().parent / "assets" / "app_icon.png"]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.insert(0, Path(meipass) / "fly_launcher" / "assets" / "app_icon.png")
    for p in candidates:
        if p.is_file():
            return p
    return None


def make_app_icon() -> QIcon:
    """Returns the website FlyWire brain icon for application windows and dialogs."""
    p = _asset_icon_path()
    if p is not None:
        pm = QPixmap(str(p))
        if not pm.isNull():
            return QIcon(pm)
    return make_tray_icon("gray")


def make_tray_icon(tone: str = "gray") -> QIcon:
    """Draws the website FlyWire brain icon with a crisp live status square."""
    size = 64
    pm = QPixmap(size, size)
    pm.fill(QColor(theme.BG))
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    asset = _asset_icon_path()
    src = QPixmap(str(asset)) if asset is not None else QPixmap()
    if not src.isNull():
        p.drawPixmap(0, 0, size, size, src)
    else:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        p.setPen(QColor(theme.PINK))
        p.drawRect(2, 2, size - 5, size - 5)
        p.fillRect(14, 14, 24, 6, QColor(theme.TEXT))
        p.fillRect(14, 14, 6, 36, QColor(theme.TEXT))
        p.fillRect(14, 30, 18, 6, QColor(theme.TEXT))
    # Status square bottom-right with dark cutout border
    p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
    p.fillRect(39, 39, 21, 21, QColor(theme.BG))
    dot_color = QColor(theme.STATUS_COLORS.get(tone, theme.GRAY))
    p.fillRect(42, 42, 15, 15, dot_color)
    p.end()
    return QIcon(pm)


class TrayController(QObject):
    """Owns the QSystemTrayIcon, background poller, and ConfigWindow."""

    def __init__(self, repo_dir: Path, window: ConfigWindow, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.repo_dir = Path(repo_dir)
        self.window = window
        self._workers: list[WorkerThread] = []
        self._last_remote_check = 0.0
        self._notified_restart_key: str | None = None
        self._last_update: updates.UpdateInfo | None = None

        self.tray = QSystemTrayIcon(make_tray_icon("gray"), self)
        self.tray.setToolTip("fly-trader — checking status...")
        self.menu = QMenu()

        self.act_status = QAction("Status: checking...", self.menu)
        self.act_status.setEnabled(False)
        self.act_update = QAction("Updates: checking...", self.menu)
        self.act_update.triggered.connect(self._on_update_menu_click)

        self.menu.addAction(self.act_status)
        self.menu.addAction(self.act_update)
        self.menu.addSeparator()

        act_open = QAction("Open Dashboard", self.menu)
        act_open.triggered.connect(self.window.open_dashboard)
        act_cfg = QAction("Configure Settings && Keys…", self.menu)
        act_cfg.triggered.connect(self.show_window)
        self.menu.addAction(act_open)
        self.menu.addAction(act_cfg)
        self.menu.addSeparator()

        act_pause = QAction("Pause Entries", self.menu)
        act_pause.triggered.connect(lambda: self.window._run_simple("Pause entries", lambda: docker_ctl.pause_entries(self.repo_dir)))
        act_resume = QAction("Resume Entries", self.menu)
        act_resume.triggered.connect(lambda: self.window._run_simple("Resume entries", lambda: docker_ctl.resume_entries(self.repo_dir)))
        self.menu.addAction(act_pause)
        self.menu.addAction(act_resume)
        self.menu.addSeparator()

        act_start = QAction("Start Stack", self.menu)
        act_start.triggered.connect(lambda: self.window._run_stack_action("Start stack", docker_ctl.start_stack, guard=False))
        act_restart = QAction("Restart Trader", self.menu)
        act_restart.triggered.connect(lambda: self.window._run_stack_action("Restart trader", docker_ctl.restart_fly, guard=True))
        act_rebuild = QAction("Rebuild && Restart", self.menu)
        act_rebuild.triggered.connect(lambda: self.window._run_stack_action("Rebuild & Restart", docker_ctl.build_and_start, guard=True))
        act_stop = QAction("Stop Stack", self.menu)
        act_stop.triggered.connect(lambda: self.window._run_stack_action("Stop stack", docker_ctl.stop_stack, guard=True))
        self.menu.addAction(act_start)
        self.menu.addAction(act_restart)
        self.menu.addAction(act_rebuild)
        self.menu.addAction(act_stop)
        self.menu.addSeparator()

        act_check_upd = QAction("Check for Updates", self.menu)
        act_check_upd.triggered.connect(lambda: self.poll(check_remote=True))
        act_diag = QAction("Copy Redacted Diagnostics", self.menu)
        act_diag.triggered.connect(self.window.show_diagnostics)
        self.act_login = QAction("Launch at Login", self.menu)
        self.act_login.setCheckable(True)
        self.act_login.setChecked(autostart.is_enabled())
        self.act_login.toggled.connect(self._toggle_login)
        self.menu.addAction(act_check_upd)
        self.menu.addAction(act_diag)
        self.menu.addAction(self.act_login)
        self.menu.addSeparator()

        act_quit_keep = QAction("Quit Tray (Keep Trading)", self.menu)
        act_quit_keep.triggered.connect(self.quit_keep_trading)
        act_stop_quit = QAction("Stop Trader && Quit", self.menu)
        act_stop_quit.triggered.connect(self.stop_and_quit)
        self.menu.addAction(act_quit_keep)
        self.menu.addAction(act_stop_quit)

        self.tray.setContextMenu(self.menu)
        self.tray.activated.connect(self._on_activated)
        self.window.refresh_requested.connect(self.poll)

        self.timer = QTimer(self)
        self.timer.timeout.connect(lambda: self.poll(check_remote=(time.time() - self._last_remote_check > 1800)))
        self.timer.start(30_000)

    def show(self) -> None:
        self.tray.show()
        self.poll(check_remote=True)

    def show_window(self) -> None:
        self.window.show()
        self.window.raise_()
        self.window.activateWindow()

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (QSystemTrayIcon.ActivationReason.DoubleClick, QSystemTrayIcon.ActivationReason.Trigger):
            QDesktopServices.openUrl(QUrl(docker_ctl.dashboard_url(self.repo_dir)))

    def _on_update_menu_click(self) -> None:
        self.show_window()
        if self._last_update and self._last_update.restart_required:
            self.window._on_update_action()

    def _toggle_login(self, checked: bool) -> None:
        ok, msg = autostart.set_enabled(checked)
        if not ok:
            self.act_login.blockSignals(True)
            self.act_login.setChecked(autostart.is_enabled())
            self.act_login.blockSignals(False)
        self.tray.showMessage("fly-trader", msg, QSystemTrayIcon.MessageIcon.Information, 4000)

    def poll(self, check_remote: bool = False) -> None:
        if check_remote:
            self._last_remote_check = time.time()

        def _job() -> tuple[docker_ctl.ContainerStatus, updates.UpdateInfo]:
            st = docker_ctl.container_status(self.repo_dir)
            upd = updates.check_update_status(self.repo_dir, check_remote=check_remote, check_api=st.running)
            return st, upd

        w = WorkerThread(_job, self)
        w.finished_ok.connect(self._on_poll)
        self._workers.append(w)
        w.finished.connect(lambda: self._workers.remove(w) if w in self._workers else None)
        w.start()

    def _on_poll(self, payload: tuple[docker_ctl.ContainerStatus, updates.UpdateInfo]) -> None:
        st, upd = payload
        self._last_update = upd
        self.window.apply_status(st, upd)

        if not st.running:
            tone = "red"
            st_text = "Stopped" if st.exists else "Not built"
        elif upd.restart_required:
            tone = "amber"
            st_text = f"Healthy — Restart Required" if st.health == "healthy" else f"{st.health.title()} — Restart Required"
        elif st.health == "healthy":
            tone = "green"
            st_text = "Healthy"
        elif st.health in ("starting", "none"):
            tone = "amber"
            st_text = "Starting"
        else:
            tone = "red"
            st_text = st.health.title()

        self.tray.setIcon(make_tray_icon(tone))
        self.act_status.setText(f"Trader: {st_text}")
        self.act_update.setText(f"Updates: {upd.banner_text[:72]}")
        self.tray.setToolTip(f"fly-trader: {st_text}\n{upd.banner_text}")

        if upd.restart_required:
            rkey = f"{upd.state}:{upd.action}:{','.join(upd.changed_files)}:{upd.installed_seq}"
            if self._notified_restart_key != rkey:
                self._notified_restart_key = rkey
                self.tray.showMessage("fly-trader — Restart Required", upd.message, QSystemTrayIcon.MessageIcon.Warning, 8000)
        else:
            self._notified_restart_key = None

    def quit_keep_trading(self) -> None:
        self.timer.stop()
        self.window.set_force_quit()
        self.tray.hide()
        QApplication.quit()

    def stop_and_quit(self) -> None:
        def _finish() -> None:
            w_stop = WorkerThread(lambda: docker_ctl.stop_stack(self.repo_dir), self.window)
            w_stop.finished_ok.connect(lambda _res: self.quit_keep_trading())
            w_stop.failed.connect(lambda _err: self.quit_keep_trading())
            self._workers.append(w_stop)
            w_stop.start()

        def _on_safety(safety: dict) -> None:
            if safety.get("safe", False) and not safety.get("unknown_state", False):
                _finish()
                return
            from .widgets import RestartSafetyDialog
            self.show_window()
            dlg = RestartSafetyDialog("Stop Trader & Quit", safety, self.window)
            if dlg.exec() == RestartSafetyDialog.DialogCode.Accepted:
                _finish()

        w_chk = WorkerThread(lambda: docker_ctl.check_restart_safety(self.repo_dir, window_min=60), self.window)
        w_chk.finished_ok.connect(_on_safety)
        w_chk.failed.connect(lambda err: _on_safety({"safe": False, "unknown_state": True, "error": err}))
        self._workers.append(w_chk)
        w_chk.finished.connect(lambda: self._workers.remove(w_chk) if w_chk in self._workers else None)
        w_chk.start()
