"""Main native configurator window (no embedded browser; opens dashboard in system browser)."""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QCloseEvent, QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import docker_ctl, env_file, probes, theme, updates
from .qr import QrWidget
from .widgets import DiagnosticsDialog, DiffConfirmDialog, PrerequisitesDialog, RestartSafetyDialog, SecretLineEdit, StatusPill, WelcomeGuideDialog, WorkerThread, wrap_with_help

_CLOUD_HINTS = ("onedrive", "icloud", "dropbox", "google drive", "googledrive", "mobile documents")


class ConfigWindow(QMainWindow):
    """Tabbed native .env configurator and container controller with restart-required status bar."""

    refresh_requested = Signal(bool)  # check_remote

    def __init__(self, repo_dir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.repo_dir = Path(repo_dir)
        self._force_quit = False
        self._workers: list[WorkerThread] = []
        self._last_update: updates.UpdateInfo | None = None
        self._last_status: docker_ctl.ContainerStatus | None = None
        self._fields: dict[str, QWidget] = {}

        self.setWindowTitle("fly-trader App Console")
        self.resize(880, 680)

        root = QWidget(self)
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(12, 12, 12, 8)
        outer.setSpacing(10)

        # Header
        hdr = QHBoxLayout()
        title = QLabel("FLY-TRADER")
        title.setStyleSheet(f"font-size: 16px; font-weight: 800; color: {theme.PINK}; letter-spacing: 2px;")
        self.repo_label = QLabel(str(self.repo_dir))
        self.repo_label.setObjectName("mono")
        self.repo_label.setStyleSheet(f"color: {theme.TEXT_MUTED};")
        self.status_pill = StatusPill("CHECKING", "gray")
        open_dash = QPushButton("Open Dashboard")
        open_dash.setObjectName("primary")
        open_dash.clicked.connect(self.open_dashboard)
        hdr.addWidget(title)
        hdr.addWidget(self.repo_label, 1)
        hdr.addWidget(self.status_pill)
        hdr.addWidget(open_dash)
        outer.addLayout(hdr)

        # Tabs
        self.tabs = QTabWidget(self)
        self.tabs.addTab(self._build_status_tab(), "Status & Controls")
        self.tabs.addTab(self._build_keys_tab(), "API Keys & RPCs")
        self.tabs.addTab(self._build_markets_tab(), "Markets & Mode")
        self.tabs.addTab(self._build_risk_tab(), "Capital & Risk")
        self.tabs.addTab(self._build_wallets_tab(), "Wallets & Allowlists")
        self.tabs.addTab(self._build_network_tab(), "Console & Network")
        self.tabs.addTab(self._build_logs_tab(), "Logs")
        outer.addWidget(self.tabs, 1)

        # Bottom actions
        actions = QHBoxLayout()
        validate_btn = QPushButton("Validate")
        validate_btn.clicked.connect(self._validate_ui)
        reload_btn = QPushButton("Reload .env")
        reload_btn.clicked.connect(self.load_env)
        diag_btn = QPushButton("Redacted Diagnostics")
        diag_btn.clicked.connect(self.show_diagnostics)
        save_btn = QPushButton("Preview Diff && Save")
        save_btn.setObjectName("primary")
        save_btn.clicked.connect(self.save_env)
        actions.addWidget(validate_btn)
        actions.addWidget(reload_btn)
        actions.addWidget(diag_btn)
        actions.addStretch(1)
        actions.addWidget(save_btn)
        outer.addLayout(actions)

        # Persistent status bar with auto-update / restart-required message
        sb = QStatusBar(self)
        self.setStatusBar(sb)
        self.update_lbl = QLabel("Checking update status...")
        self.update_lbl.setWordWrap(True)
        self.update_action_btn = QPushButton("Check Updates")
        self.update_action_btn.clicked.connect(self._on_update_action)
        sb.addWidget(self.update_lbl, 1)
        sb.addPermanentWidget(self.update_action_btn)

        self.load_env()

    def set_force_quit(self) -> None:
        self._force_quit = True

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self._force_quit:
            event.accept()
        else:
            event.ignore()
            self.hide()

    def open_dashboard(self) -> None:
        QDesktopServices.openUrl(QUrl(docker_ctl.dashboard_url(self.repo_dir)))

    def _track(self, fn, on_ok, on_err=None) -> WorkerThread:
        w = WorkerThread(fn, self)
        w.finished_ok.connect(on_ok)
        if on_err:
            w.failed.connect(on_err)
        else:
            w.failed.connect(lambda err: QMessageBox.warning(self, "Operation error", err))
        self._workers.append(w)
        w.finished.connect(lambda: self._workers.remove(w) if w in self._workers else None)
        w.start()
        return w

    def _reg_text(self, key: str, placeholder: str = "", secret: bool = False, confirm_reveal: bool = False, help_key: str | None = None) -> QWidget:
        hk = help_key if help_key is not None else key
        w: QWidget = SecretLineEdit(placeholder, confirm_reveal=confirm_reveal, help_key=hk if secret else None) if secret else QLineEdit()
        if not secret and isinstance(w, QLineEdit):
            w.setPlaceholderText(placeholder)
        self._fields[key] = w
        return w if secret else (wrap_with_help(w, help_key) if help_key else w)

    def _reg_check(self, key: str, label: str) -> QCheckBox:
        cb = QCheckBox(label)
        self._fields[key] = cb
        return cb

    def _build_status_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)

        ctrl = QGroupBox("Stack Controls")
        row = QHBoxLayout(ctrl)
        for label, obj_name, slot in (
            ("Start", "accent", lambda: self._run_stack_action("Start stack", docker_ctl.start_stack, guard=True)),
            ("Stop", "danger", lambda: self._run_stack_action("Stop stack", docker_ctl.stop_stack, guard=True)),
            ("Restart", "", lambda: self._run_stack_action("Restart trader", docker_ctl.restart_fly, guard=True)),
            ("Recreate (Apply .env)", "", lambda: self._run_stack_action("Recreate trader", docker_ctl.recreate_fly, guard=True)),
            ("Rebuild & Restart", "primary", lambda: self._run_stack_action("Rebuild & Restart", self._rebuild_stack, guard=True)),
        ):
            b = QPushButton(label)
            if obj_name:
                b.setObjectName(obj_name)
            b.clicked.connect(slot)
            row.addWidget(b)
        lay.addWidget(ctrl)

        trade_grp = QGroupBox("Trading & Health")
        trow = QHBoxLayout(trade_grp)
        pause_b = QPushButton("Pause Entries")
        pause_b.clicked.connect(lambda: self._run_simple("Pause entries", lambda: docker_ctl.pause_entries(self.repo_dir)))
        resume_b = QPushButton("Resume Entries")
        resume_b.clicked.connect(lambda: self._run_simple("Resume entries", lambda: docker_ctl.resume_entries(self.repo_dir)))
        doc_b = QPushButton("Run Doctor")
        doc_b.clicked.connect(self._run_doctor)
        req_b = QPushButton("Check Prerequisites")
        req_b.clicked.connect(self._show_prerequisites)
        guide_b = QPushButton("Quick Guide")
        guide_b.clicked.connect(lambda: WelcomeGuideDialog(dashboard_url=docker_ctl.dashboard_url(self.repo_dir), parent=self).exec())
        upd_b = QPushButton("Check for Updates")
        upd_b.clicked.connect(lambda: self.refresh_requested.emit(True))
        trow.addWidget(pause_b)
        trow.addWidget(resume_b)
        trow.addWidget(doc_b)
        trow.addWidget(req_b)
        trow.addWidget(guide_b)
        trow.addWidget(upd_b)
        trow.addStretch(1)
        lay.addWidget(trade_grp)

        self.status_summary = QPlainTextEdit()
        self.status_summary.setObjectName("mono")
        self.status_summary.setReadOnly(True)
        lay.addWidget(self.status_summary, 1)
        return w

    def _build_keys_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        form = QFormLayout()
        form.addRow("HELIUS_API_KEY *:", self._reg_text("HELIUS_API_KEY", "https://dashboard.helius.dev", secret=True))
        form.addRow("JUPITER_API_KEY *:", self._reg_text("JUPITER_API_KEY", "https://portal.jup.ag", secret=True))
        form.addRow("SIGNER_RPC_URL:", self._reg_text("SIGNER_RPC_URL", "Optional independent Solana RPC", secret=True))
        form.addRow("SIGNER_RPC_FALLBACK_URLS:", self._reg_text("SIGNER_RPC_FALLBACK_URLS", "Comma-separated backup URLs", secret=True))
        form.addRow("SOLANA_RPC_FALLBACK_URLS:", self._reg_text("SOLANA_RPC_FALLBACK_URLS", "Comma-separated read backup URLs", secret=True))
        form.addRow("ENVIO_API_TOKEN:", self._reg_text("ENVIO_API_TOKEN", "https://envio.dev/app/api-tokens (RH / ELY)", secret=True))
        form.addRow("ENVIO_HYPERSYNC_RPM:", self._reg_text("ENVIO_HYPERSYNC_RPM", "40", help_key="ENVIO_HYPERSYNC_RPM"))
        form.addRow("ALCHEMY_API_KEY (RH):", self._reg_text("ALCHEMY_API_KEY", "Optional Robinhood Chain tx RPC", secret=True))
        form.addRow("QUICKNODE_RH_API_URL:", self._reg_text("QUICKNODE_RH_API_URL", "Optional QuickNode RH endpoint", secret=True))
        form.addRow("ELY_RPC_URL_TX:", self._reg_text("ELY_RPC_URL_TX", "Optional dedicated Elysium tx RPC", secret=True))
        lay.addLayout(form)

        row = QHBoxLayout()
        test_btn = QPushButton("Test Keys Live")
        test_btn.setObjectName("accent")
        test_btn.clicked.connect(self._test_keys)
        row.addWidget(test_btn)
        row.addStretch(1)
        lay.addLayout(row)

        self.probe_out = QPlainTextEdit()
        self.probe_out.setObjectName("mono")
        self.probe_out.setReadOnly(True)
        lay.addWidget(self.probe_out, 1)
        return w

    def _build_markets_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)

        pgrp = QGroupBox("Quick Presets")
        prow = QHBoxLayout(pgrp)
        self.preset_combo = QComboBox()
        self.preset_combo.addItem("Live Solana (0.5 SOL) — empty wallet trades paper", "live_solana_05")
        self.preset_combo.addItem("Paper only — live signing off everywhere", "paper_only")
        self.preset_combo.addItem("Custom", "custom")
        apply_p = QPushButton("Apply Preset to Form")
        apply_p.clicked.connect(self._apply_preset)
        prow.addWidget(self.preset_combo, 1)
        prow.addWidget(apply_p)
        lay.addWidget(pgrp)

        grp = QGroupBox("Chains & Live Flags")
        form = QFormLayout(grp)
        form.addRow(self._reg_check("LIVE_ENABLED", "Solana LIVE_ENABLED (safe while wallet empty; 0 = paper only)"))
        form.addRow(self._reg_check("LIVE_WITHOUT_HANDOVER", "Solana LIVE_WITHOUT_HANDOVER (trade live without waiting for fly handover)"))
        form.addRow(self._reg_check("RH_ENABLED", "Enable Robinhood Chain (RH_ENABLED — needs ENVIO_API_TOKEN & ~30 GB disk)"))
        form.addRow(self._reg_check("RH_LIVE_ENABLED", "Robinhood Chain RH_LIVE_ENABLED (safe while wallet empty)"))
        form.addRow(self._reg_check("RH_TESTNET", "Robinhood Chain Testnet (chain 46630)"))
        form.addRow(self._reg_check("ELY_ENABLED", "Enable Elysium L2 (ELY_ENABLED — needs ENVIO_API_TOKEN)"))
        form.addRow(self._reg_check("ELY_LIVE_ENABLED", "Elysium ELY_LIVE_ENABLED (safe while wallet empty)"))
        form.addRow(self._reg_check("HL_ENABLED", "Enable Hyperliquid Perpetuals (HL_ENABLED)"))
        form.addRow(self._reg_check("HL_LIVE_ENABLED", "Hyperliquid HL_LIVE_ENABLED (use delegated API/agent key only)"))
        form.addRow(self._reg_check("AUTO_UPDATE", "Enable hourly signed self-updates inside Docker (AUTO_UPDATE)"))
        form.addRow("DEVICE:", self._reg_text("DEVICE", "auto | cpu | cuda | rocm"))
        lay.addWidget(grp)
        lay.addStretch(1)
        return w

    def _build_risk_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        form = QFormLayout()
        for k, hint in (
            ("CAPITAL_SOL", "0.5"),
            ("MAX_POSITION_SOL", "0.05"),
            ("MAX_POSITION_FRACTION", "0.10"),
            ("SOL_MAX_POSITION_FRACTION", "0.05"),
            ("MIN_POSITION_SOL", "0.02"),
            ("GAS_RESERVE_SOL", "0.05"),
            ("MAX_POOL_SHARE", "0.02"),
            ("KELLY_FRACTION", "0.25"),
            ("KILL_SWITCH_DRAWDOWN", "0.20"),
            ("SIGNER_MAX_BUY_SOL", "1"),
            ("SIGNER_DAILY_BUY_SOL", "10"),
            ("SIGNER_SWAPS_PER_MIN", "6"),
            ("SIGNER_MAX_PRIORITY_SOL", "0.005"),
            ("SIGNER_MIN_VALUE_RATIO", "0.6"),
        ):
            form.addRow(f"{k}:", self._reg_text(k, hint))
        form.addRow(self._reg_check("KILL_SWITCH_LIQUIDATE", "Liquidate open live positions when kill switch trips (KILL_SWITCH_LIQUIDATE)"))
        lay.addLayout(form)
        lay.addStretch(1)
        return w

    def _build_wallets_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        warn = QLabel(
            "Back up .env to an offline USB drive or password manager. NEVER store .env in OneDrive, iCloud Drive, Dropbox, or Google Drive."
        )
        warn.setWordWrap(True)
        warn.setStyleSheet(f"color: {theme.RED}; border: 1px solid {theme.RED}; background: {theme.SURFACE_2}; padding: 8px; font-weight: 600;")
        lay.addWidget(warn)

        row = QHBoxLayout()
        self.wallet_chain = QComboBox()
        self.wallet_chain.addItem("Solana (BOT_PRIVATE_KEY)", "sol")
        self.wallet_chain.addItem("Robinhood Chain (RH_BOT_PRIVATE_KEY)", "rh")
        self.wallet_chain.addItem("Elysium (ELY_BOT_PRIVATE_KEY)", "ely")
        self.wallet_chain.currentIndexChanged.connect(self._update_wallet_display)
        gen_btn = QPushButton("Create Missing Wallet")
        gen_btn.setObjectName("accent")
        gen_btn.clicked.connect(self._create_wallet)
        export_btn = QPushButton("Export .env Backup…")
        export_btn.clicked.connect(self._export_backup)
        row.addWidget(self.wallet_chain, 1)
        row.addWidget(gen_btn)
        row.addWidget(export_btn)
        lay.addLayout(row)

        info_row = QHBoxLayout()
        self.wallet_qr = QrWidget("", 150)
        info_form = QFormLayout()
        self.sol_addr_view = QLineEdit()
        self.sol_addr_view.setObjectName("mono")
        self.sol_addr_view.setReadOnly(True)
        self.sol_addr_view.setPlaceholderText("Start container to display Solana address")
        copy_addr = QPushButton("Copy Address")
        copy_addr.clicked.connect(lambda: QApplication.clipboard().setText(self.sol_addr_view.text()))
        addr_box = QHBoxLayout()
        addr_box.addWidget(self.sol_addr_view, 1)
        addr_box.addWidget(copy_addr)
        info_form.addRow("Deposit Address:", addr_box)
        info_form.addRow("BOT_PRIVATE_KEY:", self._reg_text("BOT_PRIVATE_KEY", "Created via container CLI", secret=True, confirm_reveal=True))
        info_form.addRow("RH_BOT_ADDRESS:", self._reg_text("RH_BOT_ADDRESS", "0x..."))
        info_form.addRow("RH_BOT_PRIVATE_KEY:", self._reg_text("RH_BOT_PRIVATE_KEY", "Created via container CLI", secret=True, confirm_reveal=True))
        info_form.addRow("ELY_BOT_ADDRESS:", self._reg_text("ELY_BOT_ADDRESS", "0x..."))
        info_form.addRow("ELY_BOT_PRIVATE_KEY:", self._reg_text("ELY_BOT_PRIVATE_KEY", "Created via container CLI", secret=True, confirm_reveal=True))
        info_form.addRow("HL_WALLET_ADDRESS:", self._reg_text("HL_WALLET_ADDRESS", "0x... main address (optional)"))
        info_form.addRow("HL_PRIVATE_KEY:", self._reg_text("HL_PRIVATE_KEY", "Delegated API/agent key ONLY", secret=True, confirm_reveal=True))
        info_row.addWidget(self.wallet_qr)
        info_row.addLayout(info_form, 1)
        lay.addLayout(info_row)

        allow_grp = QGroupBox("Withdrawal Allowlists (your own wallets only)")
        af = QFormLayout(allow_grp)
        af.addRow("FUNDING_ADDRESSES (SOL):", self._reg_text("FUNDING_ADDRESSES", "Comma-separated Solana pubkeys"))
        af.addRow("RH_FUNDING_ADDRESSES (ETH):", self._reg_text("RH_FUNDING_ADDRESSES", "Comma-separated 0x... addresses"))
        af.addRow("ELY_FUNDING_ADDRESSES (HYPE):", self._reg_text("ELY_FUNDING_ADDRESSES", "Comma-separated 0x... addresses"))
        lay.addWidget(allow_grp)
        lay.addStretch(1)
        return w

    def _build_network_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        warn = QLabel(
            "SECURITY WARNING: The dashboard has NO LOGIN. Keep CONSOLE_PUBLISH=127.0.0.1 unless you are on a trusted "
            "home network or VPN (e.g., Tailscale). Never expose port 8501 to the internet."
        )
        warn.setWordWrap(True)
        warn.setStyleSheet(f"color: {theme.AMBER}; border: 1px solid {theme.AMBER}; background: {theme.SURFACE_2}; padding: 8px;")
        lay.addWidget(warn)
        form = QFormLayout()
        form.addRow("CONSOLE_PUBLISH:", self._reg_text("CONSOLE_PUBLISH", "127.0.0.1"))
        form.addRow("CONSOLE_ALLOWED_HOSTS:", self._reg_text("CONSOLE_ALLOWED_HOSTS", "Comma-separated hostnames/IPs"))
        form.addRow("COMPOSE_FILE:", self._reg_text("COMPOSE_FILE", "docker-compose.yml"))
        form.addRow("HF_REPO:", self._reg_text("HF_REPO", updates.DEFAULT_HF_REPO))
        form.addRow("UPDATE_INTERVAL_S:", self._reg_text("UPDATE_INTERVAL_S", "3600"))
        lay.addLayout(form)
        lay.addStretch(1)
        return w

    def _build_logs_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        refresh_b = QPushButton("Refresh Logs")
        refresh_b.clicked.connect(self.refresh_logs)
        copy_b = QPushButton("Copy Scrubbed Logs")
        copy_b.clicked.connect(lambda: QApplication.clipboard().setText(self.logs_view.toPlainText()))
        row.addWidget(refresh_b)
        row.addWidget(copy_b)
        row.addStretch(1)
        lay.addLayout(row)
        self.logs_view = QPlainTextEdit()
        self.logs_view.setObjectName("mono")
        self.logs_view.setReadOnly(True)
        lay.addWidget(self.logs_view, 1)
        return w

    def load_env(self) -> None:
        self.doc = env_file.EnvDocument.load(self.repo_dir / ".env", self.repo_dir / ".env.example")
        for key, widget in self._fields.items():
            val = self.doc.get(key, "")
            if isinstance(widget, QCheckBox):
                default_on = key in ("LIVE_ENABLED", "LIVE_WITHOUT_HANDOVER", "RH_LIVE_ENABLED", "ELY_LIVE_ENABLED", "KILL_SWITCH_LIQUIDATE", "AUTO_UPDATE")
                raw = val.strip().lower() if val.strip() else ("1" if default_on else "0")
                widget.setChecked(raw in ("1", "true", "yes", "on"))
            elif isinstance(widget, SecretLineEdit):
                widget.setText(val)
            elif isinstance(widget, QLineEdit):
                widget.setText(val)
        self._update_wallet_display()

    def collect_values(self) -> dict[str, str]:
        vals = dict(self.doc.values)
        for key, widget in self._fields.items():
            if isinstance(widget, QCheckBox):
                vals[key] = "1" if widget.isChecked() else "0"
            elif isinstance(widget, SecretLineEdit):
                v = widget.text().strip()
                if v:
                    vals[key] = v
                elif key in vals and not key.endswith("PRIVATE_KEY"):
                    vals[key] = ""
            elif isinstance(widget, QLineEdit):
                v = widget.text().strip()
                if v or key in self.doc.raw_present_keys:
                    vals[key] = v
        return vals

    def _apply_preset(self) -> None:
        pid = self.preset_combo.currentData()
        if pid == "custom":
            return
        updated = env_file.apply_preset(pid, self.collect_values())
        for key, widget in self._fields.items():
            if key not in env_file.PRESETS[pid]:
                continue
            val = updated[key]
            if isinstance(widget, QCheckBox):
                widget.setChecked(val == "1")
            elif isinstance(widget, QLineEdit):
                widget.setText(val)

    def _validate_ui(self) -> bool:
        errs = env_file.validate_settings(self.collect_values())
        if errs:
            QMessageBox.warning(self, "Validation issues", "\n".join(f"- {e}" for e in errs))
            return False
        QMessageBox.information(self, "Validation passed", "All .env values passed validation.")
        return True

    def save_env(self) -> None:
        new_vals = self.collect_values()
        errs = env_file.validate_settings(new_vals)
        if errs:
            QMessageBox.warning(self, "Cannot save .env", "\n".join(f"- {e}" for e in errs))
            return
        diffs = env_file.masked_diff(self.doc.values, new_vals)
        if not diffs:
            QMessageBox.information(self, "No changes", "There are no .env changes to write.")
            return
        running = bool(self._last_status and self._last_status.running)
        note = "The trader container is running: applying .env changes requires Recreate (docker compose up -d --force-recreate fly)." if running else ""
        dlg = DiffConfirmDialog(diffs, note, self)
        if dlg.exec() != DiffConfirmDialog.DialogCode.Accepted:
            return
        content = self.doc.render(new_vals)
        res = env_file.write_inplace(self.repo_dir / ".env", content)
        self.load_env()
        msg = f"Saved .env in place (inode preserved: {res['preserved_inode']}; {res['acl_message']})."
        if not res["acl_ok"]:
            QMessageBox.warning(self, "Permissions warning", msg)
        elif running:
            ans = QMessageBox.question(
                self,
                "Recreate container to apply changes?",
                f"{msg}\n\nRecreate the trader container now so it loads the new .env values?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if ans == QMessageBox.StandardButton.Yes:
                self._run_stack_action("Recreate trader", docker_ctl.recreate_fly, guard=True)
        else:
            QMessageBox.information(self, "Saved", msg)

    def _test_keys(self) -> None:
        vals = self.collect_values()
        self.probe_out.setPlainText("Testing API keys and RPCs...")
        self._track(
            lambda: probes.probe_all(vals),
            lambda res: self.probe_out.setPlainText("\n".join(f"[{r.status.upper():5}] {r.name}: {r.message}" for r in res)),
        )

    def _run_simple(self, label: str, fn) -> None:
        self.status_summary.appendPlainText(f"> {label}...")
        self._track(fn, lambda res: self.status_summary.appendPlainText(f"{label}: {'OK' if res[0] else 'FAILED'}\n{res[1]}"))

    def _run_stack_action(self, label: str, fn, guard: bool = True) -> None:
        def _proceed() -> None:
            self.status_summary.appendPlainText(f"> {label}...")
            self._track(
                lambda: fn(self.repo_dir),
                lambda res: (
                    self.status_summary.appendPlainText(f"{label}: {'OK' if res[0] else 'FAILED'}\n{res[1]}"),
                    self.refresh_requested.emit(False),
                ),
            )

        if not guard:
            _proceed()
            return

        def _on_safety(safety: dict) -> None:
            if safety.get("safe", False) and not safety.get("unknown_state", False):
                _proceed()
                return
            dlg = RestartSafetyDialog(label, safety, self)
            if dlg.exec() == RestartSafetyDialog.DialogCode.Accepted:
                _proceed()

        self._track(lambda: docker_ctl.check_restart_safety(self.repo_dir, window_min=60), _on_safety)

    def _show_prerequisites(self) -> None:
        self._track(
            lambda: docker_ctl.check_prerequisites(self.repo_dir),
            lambda items: PrerequisitesDialog(
                items,
                recheck_fn=lambda: docker_ctl.check_prerequisites(self.repo_dir),
                parent=self,
            ).exec(),
        )

    def _run_doctor(self) -> None:
        self.status_summary.setPlainText("Running fly-trader doctor inside container...")
        self._track(
            lambda: docker_ctl.run_doctor(self.repo_dir, offline=False),
            lambda rep: self.status_summary.setPlainText(
                "\n".join(f"[{c['status'].upper():5}] {c['name']}: {c['message']}" for c in rep["checks"])
                if rep else "Doctor unavailable (is the trader container running?)."
            ),
        )

    def _update_wallet_display(self) -> None:
        chain = self.wallet_chain.currentData()
        if chain == "sol":
            addr = ""
            if self._last_status and self._last_status.running:
                self._track(
                    lambda: docker_ctl.run_wallet_cli(self.repo_dir, "sol", "show"),
                    lambda res: self._set_sol_addr_from_output(res[1]) if res[0] else None,
                )
            self.sol_addr_view.setText(addr)
            self.wallet_qr.set_data(addr)
        elif chain == "rh":
            addr = self.doc.get("RH_BOT_ADDRESS", "")
            self.sol_addr_view.setText(addr)
            self.wallet_qr.set_data(addr)
        else:
            addr = self.doc.get("ELY_BOT_ADDRESS", "")
            self.sol_addr_view.setText(addr)
            self.wallet_qr.set_data(addr)

    def _set_sol_addr_from_output(self, out: str) -> None:
        if self.wallet_chain.currentData() != "sol":
            return
        for tok in out.replace("=", " ").split():
            if len(tok) >= 32 and env_file.validate_solana_pubkey(tok) is None:
                self.sol_addr_view.setText(tok)
                self.wallet_qr.set_data(tok)
                break

    def _create_wallet(self) -> None:
        chain = self.wallet_chain.currentData()
        def _done(res: tuple[bool, str]) -> None:
            ok, msg = res
            if ok:
                self.load_env()
                QMessageBox.information(
                    self, "Wallet created",
                    f"{msg}\n\nBack up .env immediately to an offline USB drive or password manager, "
                    "then click 'Recreate (Apply .env)' so the running trader loads the new key.",
                )
            else:
                QMessageBox.warning(self, "Could not create wallet", msg)
        self._track(lambda: docker_ctl.run_wallet_cli(self.repo_dir, chain, "new"), _done)

    def _export_backup(self) -> None:
        src = self.repo_dir / ".env"
        if not src.is_file():
            QMessageBox.warning(self, "No .env", ".env does not exist yet.")
            return
        dst_str, _ = QFileDialog.getSaveFileName(self, "Export .env backup (use USB drive, NOT cloud folder)", "fly-trader-env-backup")
        if not dst_str:
            return
        lower = dst_str.lower()
        if any(h in lower for h in _CLOUD_HINTS):
            ans = QMessageBox.warning(
                self, "Cloud-synced folder warning",
                "That path looks like a cloud-synced folder (OneDrive / iCloud / Dropbox / Google Drive). "
                "Storing private keys in the cloud risks losing all funds.\n\nSave there anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        dst = Path(dst_str)
        data = src.read_bytes()
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        try:
            fd = os.open(dst, flags, 0o600)
        except FileExistsError:
            QMessageBox.warning(self, "Backup refused", f"{dst} already exists. Choose a new filename so no existing file or symlink is overwritten.")
            return
        except OSError as e:
            QMessageBox.warning(self, "Backup failed", f"Could not create {dst}: {e}")
            return
        ok, msg = False, ""
        try:
            inode = os.fstat(fd).st_ino
            os.close(fd)
            ok, msg = env_file.harden_permissions(dst)
            if not ok and os.name == "nt":
                try:
                    dst.unlink(missing_ok=True)
                except OSError:
                    pass
                QMessageBox.warning(self, "Backup refused", f"Refusing to write secret backup without restricted ACL: {msg}")
                return
            wfd = os.open(dst, os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
            if os.fstat(wfd).st_ino != inode:
                os.close(wfd)
                QMessageBox.warning(self, "Backup refused", f"Destination {dst} changed unexpectedly before writing.")
                return
            with os.fdopen(wfd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        except OSError as e:
            try:
                dst.unlink(missing_ok=True)
            except OSError:
                pass
            QMessageBox.warning(self, "Backup failed", f"Could not write backup to {dst}: {e}")
            return
        QMessageBox.information(self, "Backup exported", f"Copied .env to {dst}\nPermissions: {msg}" + ("" if ok else " (WARNING)"))

    def refresh_logs(self) -> None:
        self._track(lambda: docker_ctl.tail_logs(self.repo_dir, lines=200), lambda res: self.logs_view.setPlainText(res[1]))

    def show_diagnostics(self) -> None:
        upd = self._last_update.raw if self._last_update else None
        self._track(
            lambda: docker_ctl.build_redacted_diagnostics(self.repo_dir, update_info=upd),
            lambda txt: DiagnosticsDialog(txt, self).exec(),
        )

    def apply_status(self, st: docker_ctl.ContainerStatus, upd: updates.UpdateInfo) -> None:
        self._last_status = st
        self._last_update = upd
        if not st.running:
            self.status_pill.set_state("STOPPED" if st.exists else "NOT BUILT", "red")
        elif st.health == "healthy":
            self.status_pill.set_state("HEALTHY", "green")
        elif st.health in ("starting", "none"):
            self.status_pill.set_state("STARTING", "amber")
        else:
            self.status_pill.set_state(st.health.upper(), "red")

        color = {"ok": theme.LIME, "info": theme.TEXT_MUTED, "warn": theme.AMBER, "error": theme.RED}.get(upd.severity, theme.TEXT_MUTED)
        self.update_lbl.setText(upd.banner_text)
        self.update_lbl.setStyleSheet(f"color: {color}; font-weight: {'700' if upd.restart_required else '500'};")
        if upd.restart_required:
            self.update_action_btn.setText("Rebuild & Restart" if upd.action == "rebuild" else "Restart / Recreate")
            self.update_action_btn.setObjectName("danger")
        elif upd.action == "rebuild":
            self.update_action_btn.setText("Rebuild & Restart")
            self.update_action_btn.setObjectName("primary")
        else:
            self.update_action_btn.setText("Check Updates")
            self.update_action_btn.setObjectName("")
        self.update_action_btn.style().unpolish(self.update_action_btn)
        self.update_action_btn.style().polish(self.update_action_btn)

    def _rebuild_stack(self, repo_dir: Path) -> tuple[bool, str]:
        if (Path(repo_dir) / ".git").exists():
            return docker_ctl.sync_and_build(repo_dir)
        return docker_ctl.build_and_start(repo_dir)

    def _on_update_action(self) -> None:
        upd = self._last_update
        if upd and upd.restart_required:
            if upd.action == "rebuild":
                self._run_stack_action("Rebuild & Restart", docker_ctl.sync_and_build, guard=True)
            else:
                self._run_stack_action("Restart / Recreate", docker_ctl.recreate_fly, guard=True)
        elif upd and upd.action == "rebuild":
            self._run_stack_action("Rebuild & Restart", docker_ctl.sync_and_build, guard=True)
        else:
            self.refresh_requested.emit(True)
