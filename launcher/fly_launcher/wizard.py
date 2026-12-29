"""Five-step native first-run setup wizard (no embedded browser)."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWizard,
    QWizardPage,
)

from . import docker_ctl, env_file, probes, theme
from .qr import QrWidget
from .widgets import PrerequisitesDialog, RestartSafetyDialog, SecretLineEdit, WorkerThread


class SetupWizard(QWizard):
    """Guides a new user through checks -> mode -> keys -> wallets -> build & start."""

    completed_setup = None  # optional callback hook

    def __init__(self, repo_dir: Path, parent=None) -> None:
        super().__init__(parent)
        self.repo_dir = Path(repo_dir)
        self._workers: list[WorkerThread] = []
        self.setWindowTitle("fly-trader Setup Wizard")
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)
        self.resize(780, 600)
        self.setOption(QWizard.WizardOption.NoBackButtonOnLastPage, False)

        self.doc = env_file.EnvDocument.load(self.repo_dir / ".env", self.repo_dir / ".env.example")
        self.values = dict(self.doc.values)

        self.page_sys = _SystemPage(self)
        self.page_mode = _ModePage(self)
        self.page_keys = _KeysPage(self)
        self.page_wallets = _WalletsPage(self)
        self.page_launch = _LaunchPage(self)
        for p in (self.page_sys, self.page_mode, self.page_keys, self.page_wallets, self.page_launch):
            self.addPage(p)

    def track(self, w: WorkerThread) -> WorkerThread:
        self._workers.append(w)
        w.finished.connect(lambda: self._workers.remove(w) if w in self._workers else None)
        w.start()
        return w

    def save_env_values(self) -> tuple[bool, str]:
        self.doc = env_file.EnvDocument.load(self.repo_dir / ".env", self.repo_dir / ".env.example")
        content = self.doc.render(self.values)
        res = env_file.write_inplace(self.repo_dir / ".env", content)
        if not res["acl_ok"]:
            return False, f"Saved .env, but could not restrict permissions: {res['acl_message']}"
        return True, f".env saved in place (inode preserved: {res['preserved_inode']}; {res['acl_message']})."


class _SystemPage(QWizardPage):
    def __init__(self, wiz: SetupWizard) -> None:
        super().__init__(wiz)
        self.wiz = wiz
        self.setTitle("1. System Checks")
        self.setSubTitle("Verify Docker, Compose v2, disk space, and the fly-trader folder.")
        lay = QVBoxLayout(self)

        row = QHBoxLayout()
        self.repo_edit = QLineEdit(str(wiz.repo_dir))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        recheck = QPushButton("Re-check")
        recheck.clicked.connect(self.refresh)
        install_btn = QPushButton("Missing Requirements…")
        install_btn.setObjectName("danger")
        install_btn.clicked.connect(self._show_prereqs)
        row.addWidget(QLabel("Folder:"))
        row.addWidget(self.repo_edit, 1)
        row.addWidget(browse)
        row.addWidget(recheck)
        row.addWidget(install_btn)
        lay.addLayout(row)
        self._last_prereqs: list[docker_ctl.PrerequisiteItem] = []

        self.output = QPlainTextEdit()
        self.output.setObjectName("mono")
        self.output.setReadOnly(True)
        lay.addWidget(self.output, 1)

        sleep_note = QLabel(
            "Tip: set your computer's power setting to Never sleep while plugged in so the trader does not pause open positions."
        )
        sleep_note.setWordWrap(True)
        sleep_note.setStyleSheet(f"color: {theme.TEXT_MUTED};")
        lay.addWidget(sleep_note)
        self._ready = False

    def initializePage(self) -> None:  # noqa: N802
        self.refresh()

    def _browse(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select fly-trader repository folder", self.repo_edit.text())
        if chosen:
            self.repo_edit.setText(chosen)
            self.wiz.repo_dir = Path(chosen)
            self.wiz.doc = env_file.EnvDocument.load(self.wiz.repo_dir / ".env", self.wiz.repo_dir / ".env.example")
            self.wiz.values = dict(self.wiz.doc.values)
            self.refresh()

    def refresh(self) -> None:
        self.wiz.repo_dir = Path(self.repo_edit.text().strip())
        self.output.setPlainText("Checking environment...")
        self.wiz.track(WorkerThread(lambda: docker_ctl.detect_environment(self.wiz.repo_dir), self)).finished_ok.connect(self._on_checked)

    def _show_prereqs(self) -> None:
        items = self._last_prereqs or docker_ctl.check_prerequisites(self.wiz.repo_dir)
        dlg = PrerequisitesDialog(
            items,
            recheck_fn=lambda: docker_ctl.check_prerequisites(self.wiz.repo_dir),
            parent=self,
        )
        dlg.exec()
        self.refresh()

    def _on_checked(self, chk: docker_ctl.SystemCheck) -> None:
        self._last_prereqs = list(chk.prerequisites)
        lines = [
            f"Folder valid : {'OK' if chk.repo_valid else 'MISSING Dockerfile / docker-compose.yml'}",
            f"Git          : {'OK' if chk.git_installed else 'MISSING — https://git-scm.com/downloads'}",
            f"Docker CLI   : {'OK' if chk.docker_installed else 'MISSING — https://www.docker.com/products/docker-desktop/'}",
            f"Compose v2   : {'OK' if chk.compose_v2 else 'MISSING — https://docs.docker.com/compose/install/'}",
            f"Docker daemon: {'OK' if chk.docker_running else 'NOT RUNNING'}",
            f"RAM          : {chk.ram_gb:.1f} GB" if chk.ram_gb is not None else "RAM          : unknown",
            f"Free disk    : {chk.disk_free_gb:.1f} GB" if chk.disk_free_gb is not None else "Free disk    : unknown",
            f"NVIDIA GPU   : {'detected' if chk.nvidia_gpu else 'none detected (CPU mode works fine)'}",
        ]
        missing = docker_ctl.missing_required(self._last_prereqs)
        if missing:
            lines.append("")
            lines.append("MISSING REQUIRED SOFTWARE (click 'Missing Requirements…' for clickable download buttons):")
            for m in missing:
                lines.append(f"  - {m.name}: {m.download_url or ''}")
        elif chk.messages:
            lines.append("")
            lines.extend(f"- {m}" for m in chk.messages)
        self.output.setPlainText("\n".join(lines))
        self._ready = chk.ready
        self.completeChanged.emit()

    def isComplete(self) -> bool:  # noqa: N802
        return self._ready


class _ModePage(QWizardPage):
    def __init__(self, wiz: SetupWizard) -> None:
        super().__init__(wiz)
        self.wiz = wiz
        self.setTitle("2. Trading Mode & Markets")
        self.setSubTitle("Choose a safe default preset and optional extra chains.")
        lay = QVBoxLayout(self)

        grp = QGroupBox("Trading mode preset")
        gl = QVBoxLayout(grp)
        self.rb_live = QRadioButton("Live Solana (0.5 SOL cap) — safe default: empty wallet trades PAPER until funded")
        self.rb_paper = QRadioButton("Paper only — disables live signing on all chains even if wallets hold funds")
        self.rb_custom = QRadioButton("Custom — keep existing capital & risk settings from .env")
        self.rb_live.setChecked(True)
        gl.addWidget(self.rb_live)
        gl.addWidget(self.rb_paper)
        gl.addWidget(self.rb_custom)
        lay.addWidget(grp)

        mgrp = QGroupBox("Optional extra chains (Solana is always enabled)")
        ml = QVBoxLayout(mgrp)
        self.cb_rh = QCheckBox("Enable Robinhood Chain (Pons, ETH — needs free Envio token & ~30 GB disk)")
        self.cb_ely = QCheckBox("Enable Elysium L2 (Montra, HYPE — needs free Envio token; shares Envio RPM)")
        self.cb_rh.setChecked(wiz.values.get("RH_ENABLED", "0") == "1")
        self.cb_ely.setChecked(wiz.values.get("ELY_ENABLED", "0") == "1")
        ml.addWidget(self.cb_rh)
        ml.addWidget(self.cb_ely)
        lay.addWidget(mgrp)

        note = QLabel(
            "Warning: live trading signs real transactions from wallets you fund and can lose everything in those wallets quickly. "
            "With Live Solana selected, the bot stays on paper while the wallet is empty."
        )
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {theme.AMBER}; padding: 8px; border: 1px solid {theme.AMBER}; background: {theme.SURFACE_2};")
        lay.addWidget(note)
        lay.addStretch(1)

    def validatePage(self) -> bool:  # noqa: N802
        if self.rb_live.isChecked():
            self.wiz.values = env_file.apply_preset("live_solana_05", self.wiz.values)
        elif self.rb_paper.isChecked():
            self.wiz.values = env_file.apply_preset("paper_only", self.wiz.values)
        self.wiz.values["RH_ENABLED"] = "1" if self.cb_rh.isChecked() else "0"
        self.wiz.values["ELY_ENABLED"] = "1" if self.cb_ely.isChecked() else "0"
        return True


class _KeysPage(QWizardPage):
    def __init__(self, wiz: SetupWizard) -> None:
        super().__init__(wiz)
        self.wiz = wiz
        self.setTitle("3. API Keys & Live Validation")
        self.setSubTitle("Keys are written only to your local .env file and never logged.")
        lay = QVBoxLayout(self)

        form = QFormLayout()
        self.helius = SecretLineEdit("From https://dashboard.helius.dev", help_key="HELIUS_API_KEY")
        self.jupiter = SecretLineEdit("From https://portal.jup.ag", help_key="JUPITER_API_KEY")
        self.signer_rpc = SecretLineEdit("Optional independent Solana RPC URL", help_key="SIGNER_RPC_URL")
        self.envio = SecretLineEdit("From https://envio.dev/app/api-tokens (RH / ELY)", help_key="ENVIO_API_TOKEN")
        form.addRow("Helius API Key *:", self.helius)
        form.addRow("Jupiter API Key *:", self.jupiter)
        form.addRow("Signer RPC URL:", self.signer_rpc)
        form.addRow("Envio API Token:", self.envio)
        lay.addLayout(form)

        row = QHBoxLayout()
        self.test_btn = QPushButton("Test Keys Live")
        self.test_btn.setObjectName("accent")
        self.test_btn.clicked.connect(self._test_keys)
        row.addWidget(self.test_btn)
        row.addStretch(1)
        lay.addLayout(row)

        self.result_box = QPlainTextEdit()
        self.result_box.setObjectName("mono")
        self.result_box.setReadOnly(True)
        lay.addWidget(self.result_box, 1)

    def initializePage(self) -> None:  # noqa: N802
        self.helius.setText(self.wiz.values.get("HELIUS_API_KEY", ""))
        self.jupiter.setText(self.wiz.values.get("JUPITER_API_KEY", ""))
        self.signer_rpc.setText(self.wiz.values.get("SIGNER_RPC_URL", ""))
        self.envio.setText(self.wiz.values.get("ENVIO_API_TOKEN", ""))

    def _collect(self) -> dict[str, str]:
        vals = dict(self.wiz.values)
        vals["HELIUS_API_KEY"] = self.helius.text().strip()
        vals["JUPITER_API_KEY"] = self.jupiter.text().strip()
        for key, widget in (("SIGNER_RPC_URL", self.signer_rpc), ("ENVIO_API_TOKEN", self.envio)):
            v = widget.text().strip()
            if v:
                vals[key] = v
            elif key in vals:
                vals[key] = ""
        return vals

    def _test_keys(self) -> None:
        vals = self._collect()
        self.test_btn.setEnabled(False)
        self.result_box.setPlainText("Testing configured API keys and RPCs...")
        w = WorkerThread(lambda: probes.probe_all(vals), self)
        w.finished_ok.connect(self._on_probe_done)
        w.failed.connect(lambda err: (self.result_box.setPlainText(f"Probe failed: {err}"), self.test_btn.setEnabled(True)))
        self.wiz.track(w)

    def _on_probe_done(self, results: list[probes.ProbeResult]) -> None:
        self.test_btn.setEnabled(True)
        lines = [f"[{r.status.upper():5}] {r.name}: {r.message}" for r in results]
        self.result_box.setPlainText("\n".join(lines))

    def validatePage(self) -> bool:  # noqa: N802
        vals = self._collect()
        if not vals.get("HELIUS_API_KEY") or not vals.get("JUPITER_API_KEY"):
            QMessageBox.warning(self, "Missing keys", "Both Helius and Jupiter API keys are required.")
            return False
        if (vals.get("RH_ENABLED") == "1" or vals.get("ELY_ENABLED") == "1") and not vals.get("ENVIO_API_TOKEN"):
            QMessageBox.warning(self, "Missing Envio token", "Robinhood Chain and Elysium require ENVIO_API_TOKEN for fast indexing.")
            return False
        errs = env_file.validate_settings(vals)
        if errs:
            QMessageBox.warning(self, "Invalid settings", "\n".join(f"- {e}" for e in errs))
            return False
        self.wiz.values = vals
        ok, msg = self.wiz.save_env_values()
        if not ok:
            QMessageBox.warning(self, "Permissions warning", msg)
        return True


class _WalletsPage(QWizardPage):
    def __init__(self, wiz: SetupWizard) -> None:
        super().__init__(wiz)
        self.wiz = wiz
        self.setTitle("4. Withdrawal Allowlists & Backup Notice")
        self.setSubTitle("Optional: pin your own withdrawal wallet addresses now. Bot wallets are created after build.")
        lay = QVBoxLayout(self)

        warn = QLabel(
            "CRITICAL BACKUP RULE: .env holds the ONLY copy of your bot wallet private key(s). "
            "After setup finishes, back up .env to an offline USB drive or encrypted password manager. "
            "NEVER store .env in OneDrive, iCloud Drive, Dropbox, or Google Drive."
        )
        warn.setWordWrap(True)
        warn.setStyleSheet(f"color: {theme.RED}; padding: 10px; border: 1px solid {theme.RED}; background: {theme.SURFACE_2}; font-weight: 600;")
        lay.addWidget(warn)

        form = QFormLayout()
        self.sol_allow = QLineEdit()
        self.sol_allow.setPlaceholderText("Comma-separated Solana public keys (optional)")
        self.rh_allow = QLineEdit()
        self.rh_allow.setPlaceholderText("Comma-separated 0x... EVM addresses (optional)")
        self.ely_allow = QLineEdit()
        self.ely_allow.setPlaceholderText("Comma-separated 0x... EVM addresses (optional)")
        form.addRow("Solana Allowlist:", self.sol_allow)
        form.addRow("RH Allowlist:", self.rh_allow)
        form.addRow("Elysium Allowlist:", self.ely_allow)
        lay.addLayout(form)

        row = QHBoxLayout()
        self.qr = QrWidget("", 120)
        self.addr_lbl = QLabel("Solana bot wallet will be created in Step 5 (if missing).")
        self.addr_lbl.setWordWrap(True)
        self.addr_lbl.setObjectName("mono")
        row.addWidget(self.qr)
        row.addWidget(self.addr_lbl, 1)
        lay.addLayout(row)

    def initializePage(self) -> None:  # noqa: N802
        self.sol_allow.setText(self.wiz.values.get("FUNDING_ADDRESSES", ""))
        self.rh_allow.setText(self.wiz.values.get("RH_FUNDING_ADDRESSES", ""))
        self.ely_allow.setText(self.wiz.values.get("ELY_FUNDING_ADDRESSES", ""))

    def validatePage(self) -> bool:  # noqa: N802
        for txt, ch, k in (
            (self.sol_allow.text().strip(), "sol", "FUNDING_ADDRESSES"),
            (self.rh_allow.text().strip(), "rh", "RH_FUNDING_ADDRESSES"),
            (self.ely_allow.text().strip(), "ely", "ELY_FUNDING_ADDRESSES"),
        ):
            err = env_file.validate_address_list(txt, ch)
            if err:
                QMessageBox.warning(self, f"Invalid {k}", err)
                return False
            if txt or k in self.wiz.values:
                self.wiz.values[k] = txt
        self.wiz.save_env_values()
        return True


class _LaunchPage(QWizardPage):
    def __init__(self, wiz: SetupWizard) -> None:
        super().__init__(wiz)
        self.wiz = wiz
        self.setTitle("5. Build, Start & Create Bot Wallet")
        self.setSubTitle("Builds Docker containers, creates missing wallet(s), recreates the trader, and opens the Dashboard.")
        lay = QVBoxLayout(self)

        btn_row = QHBoxLayout()
        self.start_btn = QPushButton("Build & Start Trader")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self._run_setup)
        self.open_btn = QPushButton("Open Dashboard in Browser")
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(docker_ctl.dashboard_url(self.wiz.repo_dir))))
        btn_row.addWidget(self.start_btn)
        btn_row.addWidget(self.open_btn)
        btn_row.addStretch(1)
        lay.addLayout(btn_row)

        self.log = QPlainTextEdit()
        self.log.setObjectName("mono")
        self.log.setReadOnly(True)
        lay.addWidget(self.log, 1)

        addr_row = QHBoxLayout()
        self.qr = QrWidget("", 120)
        self.wallet_out = QLabel("Click 'Build & Start Trader' to begin. The first build takes several minutes.")
        self.wallet_out.setWordWrap(True)
        self.wallet_out.setObjectName("mono")
        copy_btn = QPushButton("Copy Address")
        copy_btn.clicked.connect(lambda: QApplication.clipboard().setText(self._sol_addr) if self._sol_addr else None)
        addr_row.addWidget(self.qr)
        addr_row.addWidget(self.wallet_out, 1)
        addr_row.addWidget(copy_btn)
        lay.addLayout(addr_row)
        self._sol_addr = ""

    def _check_setup_safety(self) -> dict:
        st = docker_ctl.container_status(self.wiz.repo_dir)
        if st.status == "unknown" or st.error is not None:
            return {
                "safe": False, "all_safe": False, "not_running": False, "unknown_state": True,
                "window_min": 60, "unsafe_live": [], "paper_within_window": [], "in_flight": [],
                "error": st.error or "could not determine container status",
            }
        if not st.running:
            return {
                "safe": True, "all_safe": True, "not_running": True, "unknown_state": False,
                "window_min": 60, "unsafe_live": [], "paper_within_window": [], "in_flight": [],
                "error": None,
            }
        return docker_ctl.check_restart_safety(self.wiz.repo_dir, window_min=60)

    def _run_setup(self) -> None:
        self.start_btn.setEnabled(False)
        self.log.setPlainText("Checking container status and restart safety...\n")

        def _on_safety(safety: dict) -> None:
            if not (safety.get("safe", False) and not safety.get("unknown_state", False)):
                dlg = RestartSafetyDialog("Build & Start Trader", safety, self)
                if dlg.exec() != RestartSafetyDialog.DialogCode.Accepted:
                    self.log.appendPlainText("Cancelled: restart safety check blocked Build & Start.")
                    self.start_btn.setEnabled(True)
                    return
            self._start_setup_job()

        def _on_safety_err(err: str) -> None:
            _on_safety({
                "safe": False, "all_safe": False, "unknown_state": True, "window_min": 60,
                "unsafe_live": [], "paper_within_window": [], "in_flight": [], "error": err,
            })

        w = WorkerThread(self._check_setup_safety, self)
        w.finished_ok.connect(_on_safety)
        w.failed.connect(_on_safety_err)
        self.wiz.track(w)

    def _start_setup_job(self) -> None:
        self.log.appendPlainText("Saving .env and starting docker compose up -d --build ...\n")
        ok, msg = self.wiz.save_env_values()
        self.log.appendPlainText(msg)

        def _job() -> tuple[bool, str, str]:
            logs: list[str] = []
            ok_b, out_b = docker_ctl.build_and_start(self.wiz.repo_dir)
            logs.append(out_b)
            if not ok_b:
                return False, "\n".join(logs), ""
            ok_h, out_h = docker_ctl.wait_healthy(self.wiz.repo_dir)
            logs.append(f"health check: {out_h}")
            if not ok_h:
                return False, "\n".join(logs), ""
            recreate = False
            sol_addr = ""
            doc = env_file.EnvDocument.load(self.wiz.repo_dir / ".env")
            if not doc.get("BOT_PRIVATE_KEY", "").strip():
                ok_w, out_w = docker_ctl.run_wallet_cli(self.wiz.repo_dir, "sol", "new")
                logs.append(f"wallet new: {out_w}")
                if ok_w:
                    sol_addr = out_w.strip().splitlines()[-1].strip()
                    recreate = True
            for ch, en_k, priv_k in (("rh", "RH_ENABLED", "RH_BOT_PRIVATE_KEY"), ("ely", "ELY_ENABLED", "ELY_BOT_PRIVATE_KEY")):
                if doc.get(en_k, "0") == "1" and not doc.get(priv_k, "").strip():
                    ok_w, out_w = docker_ctl.run_wallet_cli(self.wiz.repo_dir, ch, "new")
                    logs.append(f"{ch}-wallet new: {out_w}")
                    if ok_w:
                        recreate = True
            if recreate:
                ok_r, out_r = docker_ctl.recreate_fly(self.wiz.repo_dir)
                logs.append(f"recreate fly: {out_r}")
                if not ok_r:
                    return False, "\n".join(logs), sol_addr
                ok_h2, out_h2 = docker_ctl.wait_healthy(self.wiz.repo_dir)
                logs.append(f"health check (after recreate): {out_h2}")
                if not ok_h2:
                    return False, "\n".join(logs), sol_addr
            return True, "\n".join(logs), sol_addr

        w = WorkerThread(_job, self)
        w.finished_ok.connect(self._on_done)
        w.failed.connect(lambda err: (self.log.appendPlainText(f"FAILED: {err}"), self.start_btn.setEnabled(True)))
        self.wiz.track(w)

    def _on_done(self, payload: tuple[bool, str, str]) -> None:
        ok, text, sol_addr = payload
        self.log.appendPlainText(text)
        self.start_btn.setEnabled(True)
        if ok:
            self.open_btn.setEnabled(True)
            if sol_addr:
                self._sol_addr = sol_addr
                self.qr.set_data(sol_addr)
                self.wallet_out.setText(f"Solana bot wallet created:\n{sol_addr}\n\nEmpty wallet = PAPER mode. Back up .env now!")
            else:
                self.wallet_out.setText("Stack is running. Open the dashboard in your browser.")
            QDesktopServices.openUrl(QUrl(docker_ctl.dashboard_url(self.wiz.repo_dir)))
