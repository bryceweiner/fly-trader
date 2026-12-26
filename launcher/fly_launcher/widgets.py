"""Reusable native Qt widgets and safety confirmation dialogs."""
from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import QThread, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import key_help, theme


class WorkerThread(QThread):
    """Runs a blocking function (HTTP probe or Docker command) off the Qt UI thread."""

    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[[], Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            self.finished_ok.emit(self._fn())
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")


class KeyHelpDialog(QDialog):
    """Shows direct official link and step-by-step instructions for obtaining an API key or RPC URL."""

    def __init__(self, entry: key_help.KeyHelpEntry, open_url_fn: Callable[[str], None] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._open_url_fn = open_url_fn or (lambda u: QDesktopServices.openUrl(QUrl(u)))
        self.setWindowTitle(f"Help — {entry.env_key}")
        self.resize(620, 420)
        lay = QVBoxLayout(self)
        lay.setSpacing(10)

        title = QLabel(entry.title, self)
        title.setWordWrap(True)
        title.setStyleSheet(f"font-size: 15px; font-weight: 800; color: {theme.PINK};")
        lay.addWidget(title)

        link_row = QHBoxLayout()
        open_btn = QPushButton(entry.url_label, self)
        open_btn.setObjectName("primary")
        open_btn.clicked.connect(lambda _=False, u=entry.url: self._open_url_fn(u))
        anchor = QLabel(f'<a style="color:{theme.PINK};" href="{entry.url}">{entry.url}</a>', self)
        anchor.setOpenExternalLinks(True)
        anchor.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        link_row.addWidget(open_btn)
        link_row.addWidget(anchor, 1)
        lay.addLayout(link_row)

        if entry.alt_links:
            alt_row = QHBoxLayout()
            lbl = QLabel("Alternatives:", self)
            lbl.setStyleSheet(f"color: {theme.TEXT_MUTED};")
            alt_row.addWidget(lbl)
            for name, alt_url in entry.alt_links:
                b = QPushButton(name, self)
                b.clicked.connect(lambda _=False, u=alt_url: self._open_url_fn(u))
                alt_row.addWidget(b)
            alt_row.addStretch(1)
            lay.addLayout(alt_row)

        steps_txt = "\n\n".join(f"{i}. {s}" for i, s in enumerate(entry.steps, 1))
        steps_box = QPlainTextEdit(steps_txt, self)
        steps_box.setReadOnly(True)
        lay.addWidget(steps_box, 1)

        if entry.note:
            note_color = theme.RED if entry.note.upper().startswith("SECURITY:") else theme.AMBER
            note = QLabel(entry.note, self)
            note.setWordWrap(True)
            note.setStyleSheet(f"color: {note_color}; border: 1px solid {note_color}; background: {theme.SURFACE_2}; padding: 8px;")
            lay.addWidget(note)

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        close_btn = QPushButton("Close", self)
        close_btn.clicked.connect(self.accept)
        close_row.addWidget(close_btn)
        lay.addLayout(close_row)


def wrap_with_help(widget: QWidget, help_key: str) -> QWidget:
    """Place a 'Help' button beside a plain input widget when a guide exists for ``help_key``."""
    entry = key_help.KEY_HELP.get(help_key)
    if entry is None:
        return widget
    box = QWidget(widget.parentWidget())
    lay = QHBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(6)
    help_btn = QPushButton("Help", box)
    help_btn.setFixedWidth(60)
    help_btn.setToolTip(f"Where to get {help_key}")
    help_btn.clicked.connect(lambda _=False, e=entry, p=box: KeyHelpDialog(e, parent=p).exec())
    lay.addWidget(widget, 1)
    lay.addWidget(help_btn)
    return box


class SecretLineEdit(QWidget):
    """Masked secret field with explicit Reveal button, optional Help button, and 30-second re-mask timer."""

    textChanged = Signal(str)

    def __init__(
        self,
        placeholder: str = "",
        confirm_reveal: bool = False,
        read_only: bool = False,
        help_key: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._confirm_reveal = confirm_reveal
        self._revealed = False
        self._remask_timer = QTimer(self)
        self._remask_timer.setSingleShot(True)
        self._remask_timer.timeout.connect(self._hide)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.edit = QLineEdit(self)
        self.edit.setObjectName("mono")
        self.edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit.setPlaceholderText(placeholder)
        self.edit.setReadOnly(read_only)
        self.edit.textChanged.connect(self.textChanged.emit)
        self.toggle_btn = QPushButton("Show", self)
        self.toggle_btn.setFixedWidth(64)
        self.toggle_btn.clicked.connect(self._toggle)
        lay.addWidget(self.edit, 1)
        lay.addWidget(self.toggle_btn)

        self.help_btn: QPushButton | None = None
        entry = key_help.KEY_HELP.get(help_key) if help_key else None
        if entry is not None:
            self.help_btn = QPushButton("Help", self)
            self.help_btn.setFixedWidth(60)
            self.help_btn.setToolTip(f"Where to get {entry.env_key}")
            self.help_btn.clicked.connect(lambda _=False, e=entry: KeyHelpDialog(e, parent=self).exec())
            lay.addWidget(self.help_btn)

    def text(self) -> str:
        return self.edit.text()

    def setText(self, val: str) -> None:  # noqa: N802
        self.edit.setText(val)

    def _toggle(self) -> None:
        if self._revealed:
            self._hide()
            return
        if self._confirm_reveal:
            res = QMessageBox.warning(
                self,
                "Reveal private key?",
                "This reveals a real wallet private key for 30 seconds.\n\n"
                "Make sure nobody can view or record your screen, and never copy it into OneDrive, iCloud, Dropbox, or Google Drive.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if res != QMessageBox.StandardButton.Yes:
                return
        self._revealed = True
        self.edit.setEchoMode(QLineEdit.EchoMode.Normal)
        self.toggle_btn.setText("Hide")
        self._remask_timer.start(30_000)

    def _hide(self) -> None:
        self._remask_timer.stop()
        self._revealed = False
        self.edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.toggle_btn.setText("Show")


class StatusPill(QLabel):
    """Flat, sharp 0px colored status badge."""

    def __init__(self, text: str = "UNKNOWN", tone: str = "gray", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.set_state(text, tone)

    def set_state(self, text: str, tone: str = "gray") -> None:
        color = theme.STATUS_COLORS.get(tone, theme.GRAY)
        self.setText(text)
        self.setStyleSheet(
            f"background-color: {theme.SURFACE_2}; color: {color}; border: 1px solid {color}; "
            "padding: 3px 8px; font-weight: 700; font-size: 11px; border-radius: 0px;"
        )


class DiffConfirmDialog(QDialog):
    """Shows a masked diff of pending .env changes before inode-safe write."""

    def __init__(self, diffs: list[tuple[str, str, str]], recreate_note: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Confirm .env changes")
        self.resize(680, 380)
        lay = QVBoxLayout(self)

        intro = QLabel(
            f"Review the {len(diffs)} change(s) below. Secret values are masked. "
            "The file is rewritten in place (preserving its Docker bind-mount inode) with LF endings and restricted permissions."
        )
        intro.setWordWrap(True)
        lay.addWidget(intro)

        table = QTableWidget(len(diffs), 3, self)
        table.setHorizontalHeaderLabels(["Variable", "Current", "New"])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        for row, (k, ov, nv) in enumerate(diffs):
            table.setItem(row, 0, QTableWidgetItem(k))
            table.setItem(row, 1, QTableWidgetItem(ov))
            table.setItem(row, 2, QTableWidgetItem(nv))
        table.horizontalHeader().setStretchLastSection(True)
        table.resizeColumnsToContents()
        lay.addWidget(table, 1)

        if recreate_note:
            note = QLabel(recreate_note)
            note.setWordWrap(True)
            note.setStyleSheet(f"color: {theme.AMBER}; padding: 6px; border: 1px solid {theme.AMBER}; background: {theme.SURFACE_2};")
            lay.addWidget(note)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Save)
        save_btn = btns.button(QDialogButtonBox.StandardButton.Save)
        if save_btn:
            save_btn.setText("Write .env")
            save_btn.setObjectName("primary")
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)


class RestartSafetyDialog(QDialog):
    """Blocks casual restarts when live positions are within 60 minutes of exit or state is unknown."""

    def __init__(self, action_label: str, safety: dict, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Confirm {action_label} — open positions warning")
        self.resize(620, 380)
        lay = QVBoxLayout(self)

        banner = QLabel(
            f"Safety check flagged {action_label.lower()} right now. "
            "Restarting while a live position is near exit (<= 60 min), overdue, unknown, or in flight can delay exits or cause slippage."
        )
        banner.setWordWrap(True)
        banner.setStyleSheet(f"background: {theme.SURFACE_2}; border: 1px solid {theme.RED}; color: {theme.RED}; padding: 10px; font-weight: 600;")
        lay.addWidget(banner)

        lines: list[str] = []
        if safety.get("unknown_state"):
            lines.append(f"UNKNOWN STATE: could not verify open positions ({safety.get('error') or 'no response'}).")
        for p in safety.get("unsafe_live") or []:
            mt = p.get("minutes_to_exit")
            mt_s = "UNKNOWN" if mt is None else f"{mt:.1f} min"
            lines.append(f"LIVE [{p.get('chain')}] {p.get('book')} id={p.get('id')} reason={p.get('reason')} exit_in={mt_s}")
        for inf in safety.get("in_flight") or []:
            lines.append(f"IN-FLIGHT {inf.get('kind')} ({inf.get('table')}): {inf.get('count')}")
        for p in safety.get("paper_within_window") or []:
            mt = p.get("minutes_to_exit")
            mt_s = "UNKNOWN" if mt is None else f"{mt:.1f} min"
            lines.append(f"PAPER [{p.get('chain')}] {p.get('book')} id={p.get('id')} exit_in={mt_s}")
        if not lines:
            lines.append("Check returned unsafe without itemized rows; inspect logs before restarting.")

        box = QPlainTextEdit("\n".join(lines), self)
        box.setObjectName("mono")
        box.setReadOnly(True)
        lay.addWidget(box, 1)

        self.confirm_cb = QCheckBox(f"I understand the risk to open positions/orders — proceed with {action_label}.")
        lay.addWidget(self.confirm_cb)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok)
        self.ok_btn = btns.button(QDialogButtonBox.StandardButton.Ok)
        if self.ok_btn:
            self.ok_btn.setText(action_label)
            self.ok_btn.setObjectName("danger")
            self.ok_btn.setEnabled(False)
        self.confirm_cb.toggled.connect(lambda checked: self.ok_btn and self.ok_btn.setEnabled(checked))
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)


class DiagnosticsDialog(QDialog):
    """Displays scrubbed diagnostics text with a one-click Copy button."""

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Redacted Diagnostics")
        self.resize(740, 500)
        lay = QVBoxLayout(self)
        note = QLabel("All secret API keys, private keys, bearer tokens, and URL passwords have been redacted.")
        note.setStyleSheet(f"color: {theme.LIME};")
        lay.addWidget(note)
        view = QPlainTextEdit(text, self)
        view.setObjectName("mono")
        view.setReadOnly(True)
        lay.addWidget(view, 1)
        row = QHBoxLayout()
        copy_btn = QPushButton("Copy to Clipboard")
        copy_btn.setObjectName("primary")
        copy_btn.clicked.connect(lambda: QApplication.clipboard().setText(text))
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        row.addStretch(1)
        row.addWidget(copy_btn)
        row.addWidget(close_btn)
        lay.addLayout(row)


class PrerequisitesDialog(QDialog):
    """Modal prerequisite gate displaying clickable download links and install commands for missing software."""

    def __init__(
        self,
        items: list,
        recheck_fn: Callable[[], list] | None = None,
        open_url_fn: Callable[[str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._recheck_fn = recheck_fn
        self._open_url_fn = open_url_fn or (lambda u: QDesktopServices.openUrl(QUrl(u)))
        self._items = list(items)
        self._workers: list[WorkerThread] = []

        self.setWindowTitle("Required Software — fly-trader Setup")
        self.resize(740, 520)
        self._root = QVBoxLayout(self)
        self._root.setSpacing(10)

        self.banner = QLabel()
        self.banner.setWordWrap(True)
        self._root.addWidget(self.banner)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._container = QWidget()
        self._list_lay = QVBoxLayout(self._container)
        self._list_lay.setSpacing(8)
        self._list_lay.setContentsMargins(0, 0, 0, 0)
        scroll.setWidget(self._container)
        self._root.addWidget(scroll, 1)

        btn_row = QHBoxLayout()
        self.recheck_btn = QPushButton("Re-check Now")
        self.recheck_btn.clicked.connect(self._on_recheck)
        if self._recheck_fn is None:
            self.recheck_btn.setVisible(False)
        self.quit_btn = QPushButton("Quit")
        self.quit_btn.clicked.connect(self.reject)
        self.continue_btn = QPushButton("Continue")
        self.continue_btn.setObjectName("primary")
        self.continue_btn.clicked.connect(self.accept)
        btn_row.addWidget(self.recheck_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.quit_btn)
        btn_row.addWidget(self.continue_btn)
        self._root.addLayout(btn_row)

        self.set_items(self._items)

    def _clear_list(self) -> None:
        while self._list_lay.count():
            child = self._list_lay.takeAt(0)
            w = child.widget()
            if w is not None:
                w.deleteLater()

    def set_items(self, items: list) -> None:
        self._items = list(items)
        self._clear_list()
        missing_req = [i for i in self._items if i.required and not i.ok]
        missing_opt = [i for i in self._items if not i.required and not i.ok]
        ok_items = [i for i in self._items if i.ok]

        if missing_req:
            self.banner.setText(
                f"MISSING {len(missing_req)} REQUIRED ITEM(S): You must install and start the required software below "
                "before fly-trader can run. Click each download link, install it, then click 'Re-check Now'."
            )
            self.banner.setStyleSheet(
                f"background: {theme.SURFACE_2}; border: 1px solid {theme.RED}; color: {theme.RED}; padding: 10px; font-weight: 700;"
            )
            self.continue_btn.setEnabled(False)
        else:
            self.banner.setText("All required software is installed and running. You are ready to continue.")
            self.banner.setStyleSheet(
                f"background: {theme.SURFACE_2}; border: 1px solid {theme.LIME}; color: {theme.LIME}; padding: 10px; font-weight: 700;"
            )
            self.continue_btn.setEnabled(True)

        for item in (*missing_req, *missing_opt, *ok_items):
            self._list_lay.addWidget(self._build_card(item))
        self._list_lay.addStretch(1)

    def _build_card(self, item) -> QFrame:
        card = QFrame(self._container)
        border_col = theme.LIME if item.ok else (theme.RED if item.required else theme.AMBER)
        card.setStyleSheet(f"QFrame {{ background: {theme.SURFACE}; border: 1px solid {border_col}; padding: 8px; }}")
        lay = QVBoxLayout(card)
        lay.setSpacing(6)

        hdr = QHBoxLayout()
        pill_txt = "OK" if item.ok else ("REQUIRED" if item.required else "RECOMMENDED")
        pill_tone = "green" if item.ok else ("red" if item.required else "amber")
        pill = StatusPill(pill_txt, pill_tone, card)
        pill.setFixedWidth(108)
        name_lbl = QLabel(item.name, card)
        name_lbl.setStyleSheet("font-weight: 700; font-size: 13px; border: none;")
        hdr.addWidget(pill)
        hdr.addWidget(name_lbl, 1)
        lay.addLayout(hdr)

        desc = QLabel(item.summary, card)
        desc.setWordWrap(True)
        desc.setStyleSheet(f"color: {theme.TEXT_MUTED}; border: none;")
        lay.addWidget(desc)

        if not item.ok and (item.download_url or item.alt_url):
            links = QHBoxLayout()
            if item.download_url:
                url = item.download_url
                anchor = QLabel(f'<a style="color:{theme.PINK};" href="{url}">{url}</a>', card)
                anchor.setOpenExternalLinks(True)
                anchor.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
                anchor.setStyleSheet("border: none;")
                open_btn = QPushButton(item.download_label, card)
                open_btn.setObjectName("primary")
                open_btn.clicked.connect(lambda _=False, u=url: self._open_url_fn(u))
                links.addWidget(open_btn)
                links.addWidget(anchor, 1)
            if item.alt_url:
                alt = item.alt_url
                alt_btn = QPushButton(item.alt_label or "Alternative", card)
                alt_btn.clicked.connect(lambda _=False, u=alt: self._open_url_fn(u))
                links.addWidget(alt_btn)
            lay.addLayout(links)

        if not item.ok and item.install_cmd:
            cmd_row = QHBoxLayout()
            cmd_edit = QLineEdit(item.install_cmd, card)
            cmd_edit.setObjectName("mono")
            cmd_edit.setReadOnly(True)
            copy_btn = QPushButton("Copy Command", card)
            copy_btn.clicked.connect(lambda _=False, c=item.install_cmd: QApplication.clipboard().setText(c))
            cmd_row.addWidget(cmd_edit, 1)
            cmd_row.addWidget(copy_btn)
            lay.addLayout(cmd_row)

        return card

    def _on_recheck(self) -> None:
        if self._recheck_fn is None:
            return
        self.recheck_btn.setEnabled(False)
        self.recheck_btn.setText("Checking...")
        w = WorkerThread(self._recheck_fn, self)
        w.finished_ok.connect(self._on_rechecked)
        w.failed.connect(lambda err: (
            self.recheck_btn.setEnabled(True),
            self.recheck_btn.setText("Re-check Now"),
            QMessageBox.warning(self, "Re-check failed", err),
        ))
        self._workers.append(w)
        w.finished.connect(lambda: self._workers.remove(w) if w in self._workers else None)
        w.start()

    def _on_rechecked(self, items: list) -> None:
        self.recheck_btn.setEnabled(True)
        self.recheck_btn.setText("Re-check Now")
        self.set_items(items)


_REPO_CLOUD_HINTS = ("onedrive", "icloud", "dropbox", "google drive", "googledrive", "mobile documents")
_CLONE_BTN_LABEL = "Clone fly-trader Here (Recommended)"


class _CloneWorker(QThread):
    """Runs git clone off the UI thread while emitting real progress percentages."""

    progress = Signal(int, str)
    done = Signal(bool, str)

    def __init__(self, clone_fn, dest, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._clone_fn = clone_fn
        self._dest = dest

    def run(self) -> None:
        try:
            ok, msg = self._clone_fn(self._dest, progress_cb=lambda pct, detail: self.progress.emit(int(pct), str(detail)))
            self.done.emit(bool(ok), str(msg))
        except TypeError:
            # Backwards compatibility for custom 1-arg clone callbacks (tests/callers)
            try:
                ok, msg = self._clone_fn(self._dest)
                self.done.emit(bool(ok), str(msg))
            except Exception as e:
                self.done.emit(False, f"{type(e).__name__}: {e}")
        except Exception as e:
            self.done.emit(False, f"{type(e).__name__}: {e}")


class RepoSetupDialog(QDialog):
    """Clear first-run dialog to locate an existing distribution checkout or clone one directly."""

    def __init__(self, initial_dir=None, clone_fn=None, parent: QWidget | None = None) -> None:
        from pathlib import Path
        from . import docker_ctl

        super().__init__(parent)
        self._clone_fn = clone_fn or docker_ctl.clone_repository
        self._workers: list[WorkerThread] = []
        self.selected_repo: Path | None = None
        default_dir = Path(initial_dir) if initial_dir is not None else (Path.home() / "fly-trader")

        self.setWindowTitle("Set up fly-trader Folder")
        self.resize(660, 320)
        lay = QVBoxLayout(self)
        lay.setSpacing(12)

        heading = QLabel("Where should fly-trader live?")
        heading.setStyleSheet(f"font-size: 16px; font-weight: 800; color: {theme.PINK};")
        lay.addWidget(heading)

        desc = QLabel(
            "This launcher manages your local fly-trader installation — the folder containing "
            "<b>Dockerfile</b> and <b>docker-compose.yml</b> (the <b>distribution</b> branch).<br><br>"
            "• New user? Click <b>Clone fly-trader Here</b> to download it automatically.<br>"
            "• Already cloned it? Pick your existing folder and click <b>Use Selected Folder</b>."
        )
        desc.setTextFormat(Qt.TextFormat.RichText)
        desc.setWordWrap(True)
        desc.setStyleSheet(f"color: {theme.TEXT_MUTED};")
        lay.addWidget(desc)

        row = QHBoxLayout()
        self.path_edit = QLineEdit(str(default_dir), self)
        self.path_edit.setObjectName("mono")
        browse_btn = QPushButton("Browse…", self)
        browse_btn.clicked.connect(self._browse)
        row.addWidget(QLabel("Folder:"))
        row.addWidget(self.path_edit, 1)
        row.addWidget(browse_btn)
        lay.addLayout(row)

        tip = QLabel(
            "Avoid cloud-synced folders (OneDrive, iCloud, Dropbox, Google Drive) — .env inside this folder stores your bot wallet private key(s)."
        )
        tip.setWordWrap(True)
        tip.setStyleSheet(f"color: {theme.AMBER}; font-size: 12px;")
        lay.addWidget(tip)

        self.status_lbl = QLabel("", self)
        self.status_lbl.setWordWrap(True)
        lay.addWidget(self.status_lbl)

        lay.addStretch(1)

        btns = QHBoxLayout()
        self.quit_btn = QPushButton("Quit", self)
        self.quit_btn.clicked.connect(self.reject)
        self.use_btn = QPushButton("Use Selected Folder", self)
        self.use_btn.clicked.connect(self._use_existing)
        self.clone_btn = QPushButton(_CLONE_BTN_LABEL, self)
        self.clone_btn.setObjectName("primary")
        self.clone_btn.clicked.connect(self._start_clone)
        btns.addWidget(self.quit_btn)
        btns.addStretch(1)
        btns.addWidget(self.use_btn)
        btns.addWidget(self.clone_btn)
        lay.addLayout(btns)

    def _browse(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select your fly-trader folder", self.path_edit.text().strip())
        if chosen:
            self.path_edit.setText(chosen)
            self.status_lbl.setText("")

    def _set_status(self, text: str, color: str) -> None:
        self.status_lbl.setText(text)
        self.status_lbl.setStyleSheet(f"color: {color}; font-weight: 600;")

    def _confirm_cloud_path(self, dest_str: str) -> bool:
        low = dest_str.lower()
        if any(h in low for h in _REPO_CLOUD_HINTS):
            ans = QMessageBox.warning(
                self,
                "Cloud-synced folder warning",
                "This path looks like a cloud-synced folder (OneDrive / iCloud / Dropbox / Google Drive). "
                "Your bot wallet private key(s) will live in .env inside this folder.\n\nUse it anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            return ans == QMessageBox.StandardButton.Yes
        return True

    def _use_existing(self) -> None:
        from pathlib import Path
        from . import docker_ctl

        raw = self.path_edit.text().strip()
        if not raw:
            self._set_status("Enter or browse to a folder first.", theme.RED)
            return
        dest = Path(raw).expanduser()
        if docker_ctl.is_valid_repo(dest):
            if not self._confirm_cloud_path(str(dest)):
                return
            self.selected_repo = dest
            self.accept()
            return
        if (dest / ".git").exists():
            self._set_status(
                f"{dest} is a git repo, but lacks Dockerfile / docker-compose.yml. "
                "The launcher needs the 'distribution' branch (not 'master'). Click 'Clone fly-trader Here' into ~/fly-trader instead.",
                theme.RED,
            )
        else:
            self._set_status(
                f"{dest} does not contain Dockerfile and docker-compose.yml. "
                "Pick your existing 'distribution' checkout, or click 'Clone fly-trader Here'.",
                theme.RED,
            )

    def _start_clone(self) -> None:
        from pathlib import Path

        raw = self.path_edit.text().strip()
        if not raw:
            self._set_status("Enter a destination folder first (for example, ~/fly-trader).", theme.RED)
            return
        dest = Path(raw).expanduser()
        if not self._confirm_cloud_path(str(dest)):
            return
        self.clone_btn.setEnabled(False)
        self.clone_btn.setText("Downloading 0%")
        self.use_btn.setEnabled(False)
        self.quit_btn.setEnabled(False)
        self._set_status(f"Starting download into {dest}...", theme.TEXT_MUTED)

        w = _CloneWorker(self._clone_fn, dest, self)
        w.progress.connect(self._on_clone_progress)
        w.done.connect(lambda ok, msg: self._on_cloned(dest, (ok, msg)))
        self._workers.append(w)
        w.finished.connect(lambda: self._workers.remove(w) if w in self._workers else None)
        w.start()

    def _on_clone_progress(self, pct: int, detail: str) -> None:
        clamped = max(0, min(100, int(pct)))
        self.clone_btn.setText(f"Downloading {clamped}%")
        self._set_status(detail, theme.TEXT_MUTED)

    def _on_cloned(self, dest, res: tuple[bool, str]) -> None:
        ok, msg = res
        if ok:
            self.clone_btn.setText("Downloading 100%")
            self.selected_repo = dest
            self._set_status(msg, theme.LIME)
            self.accept()
        else:
            self.clone_btn.setEnabled(True)
            self.clone_btn.setText(_CLONE_BTN_LABEL)
            self.use_btn.setEnabled(True)
            self.quit_btn.setEnabled(True)
            self._set_status(f"Clone failed: {msg}", theme.RED)


class WelcomeGuideDialog(QDialog):
    """One-time guide shown after first-run API key setup explaining App Console vs Dashboard."""

    def __init__(self, dashboard_url: str = "http://127.0.0.1:8501", open_url_fn: Callable[[str], None] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._dashboard_url = dashboard_url
        self._open_url_fn = open_url_fn or (lambda u: QDesktopServices.openUrl(QUrl(u)))
        self.setWindowTitle("Welcome — App Console vs Dashboard")
        self.resize(650, 440)
        lay = QVBoxLayout(self)
        lay.setSpacing(12)

        heading = QLabel("You're set up — two windows to know", self)
        heading.setStyleSheet(f"font-size: 16px; font-weight: 800; color: {theme.PINK};")
        lay.addWidget(heading)

        intro = QLabel("fly-trader separates container controls from live trading charts so each stays simple and safe:", self)
        intro.setWordWrap(True)
        intro.setStyleSheet(f"color: {theme.TEXT_MUTED};")
        lay.addWidget(intro)

        # Card 1: App Console
        c1 = QFrame(self)
        c1.setStyleSheet(f"QFrame {{ background: {theme.SURFACE}; border: 1px solid {theme.VIOLET}; padding: 10px; }}")
        c1l = QVBoxLayout(c1)
        c1t = QLabel("1. APP CONSOLE (this desktop window)", c1)
        c1t.setStyleSheet(f"color: {theme.VIOLET}; font-weight: 800; border: none;")
        c1b = QLabel(
            "Accessible anytime from the FlyWire brain icon in your menu bar / system tray → <b>Open App Console…</b>.<br>"
            "Use it to <b>Start, Stop, Restart, Recreate, or Rebuild</b> the trader, edit your API keys &amp; <code>.env</code> "
            "settings, manage wallets and allowlists, run Doctor / Prerequisites checks, view container logs, and see "
            "restart-required update alerts.<br><br>"
            "<i>Closing the App Console only hides it to the tray — your trader keeps running in the background.</i>",
            c1,
        )
        c1b.setTextFormat(Qt.TextFormat.RichText)
        c1b.setWordWrap(True)
        c1b.setStyleSheet("border: none;")
        c1l.addWidget(c1t)
        c1l.addWidget(c1b)
        lay.addWidget(c1)

        # Card 2: Dashboard
        c2 = QFrame(self)
        c2.setStyleSheet(f"QFrame {{ background: {theme.SURFACE}; border: 1px solid {theme.LIME}; padding: 10px; }}")
        c2l = QVBoxLayout(c2)
        c2t = QLabel("2. DASHBOARD (your web browser)", c2)
        c2t.setStyleSheet(f"color: {theme.LIME}; font-weight: 800; border: none;")
        c2b = QLabel(
            f"Shows live trading activity, open positions, PnL, the 3D fly brain, Safety &amp; wallet controls, and worker status at "
            f"<a style='color:{theme.PINK};' href='{dashboard_url}'>{dashboard_url}</a>.<br><br>"
            "To open it anytime: click <b>Open Dashboard</b> in the top-right of the App Console, or click the FlyWire brain "
            "icon in your menu bar / system tray → <b>Open Dashboard</b>.",
            c2,
        )
        c2b.setTextFormat(Qt.TextFormat.RichText)
        c2b.setOpenExternalLinks(True)
        c2b.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        c2b.setWordWrap(True)
        c2b.setStyleSheet("border: none;")
        c2l.addWidget(c2t)
        c2l.addWidget(c2b)
        lay.addWidget(c2)

        lay.addStretch(1)

        btns = QHBoxLayout()
        self.open_dash_btn = QPushButton("Open Dashboard", self)
        self.open_dash_btn.setObjectName("accent")
        self.open_dash_btn.clicked.connect(lambda: self._open_url_fn(self._dashboard_url))
        self.close_btn = QPushButton("Close", self)
        self.close_btn.setObjectName("primary")
        self.close_btn.clicked.connect(self.accept)
        btns.addWidget(self.open_dash_btn)
        btns.addStretch(1)
        btns.addWidget(self.close_btn)
        lay.addLayout(btns)

