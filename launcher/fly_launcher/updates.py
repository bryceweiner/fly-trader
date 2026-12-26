"""Authoritative update & restart-required state aggregator for the desktop tray launcher."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import httpx

DEFAULT_HF_REPO = "bryceweiner/fly-trader"


@dataclass
class UpdateInfo:
    state: str                 # up_to_date | restart_required | update_available | updating | update_failed | disabled | unknown
    message: str
    banner_text: str
    severity: str              # "ok" | "info" | "warn" | "error"
    action: str | None = None  # "rebuild" | "recreate" | "restart" | None
    restart_required: bool = False
    installed_seq: int = 0
    upstream_seq: int | None = None
    changed_files: list[str] = field(default_factory=list)
    auto_update: bool = True
    checked_at: str | None = None
    raw: dict = field(default_factory=dict)


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, ValueError, OSError):
        return {}


def _fetch_meta_update(port: int = 8501, timeout_s: float = 3.0) -> dict | None:
    try:
        with httpx.Client(timeout=timeout_s) as cli:
            r = cli.get(f"http://127.0.0.1:{port}/api/topic/meta", headers={"Host": f"127.0.0.1:{port}"})
        if r.status_code == 200:
            upd = r.json().get("update")
            return upd if isinstance(upd, dict) else None
    except Exception:
        pass
    return None


def _fetch_upstream_release(repo: str, timeout_s: float = 8.0) -> dict | None:
    url = f"https://huggingface.co/{repo}/resolve/main/release.json"
    try:
        with httpx.Client(timeout=timeout_s, headers={"User-Agent": "fly-trader-launcher/0.1"}) as cli:
            r = cli.get(url)
        if r.status_code == 200:
            d = r.json()
            if isinstance(d, dict) and isinstance(d.get("seq"), int):
                return {"seq": int(d["seq"]), "git_commit": str(d.get("git_commit") or d.get("commit") or "") or None}
    except Exception:
        pass
    return None


def _local_tree_lags(repo_dir: Path, rec: dict) -> bool:
    want = rec.get("manifest_sha256")
    rel_file = repo_dir / "release.json"
    if not want or not rel_file.is_file():
        return False
    try:
        return hashlib.sha256(rel_file.read_bytes()).hexdigest() != want
    except OSError:
        return False


def check_update_status(
    repo_dir: Path,
    *,
    check_remote: bool = False,
    check_api: bool = True,
    port: int = 8501,
    hf_repo: str | None = None,
    auto_update_env: bool | None = None,
) -> UpdateInfo:
    """Combine ``data/autoupdate_status.json``, ``data/hf_release.json``, ``/api/topic/meta``, and optional HF check."""
    data_dir = repo_dir / "data"
    saved = _read_json(data_dir / "autoupdate_status.json")
    rec = _read_json(data_dir / "hf_release.json")
    api_upd = _fetch_meta_update(port=port) if check_api else None

    env_vals = {}
    if (repo_dir / ".env").is_file():
        from .env_file import EnvDocument
        env_vals = EnvDocument.load(repo_dir / ".env").values
    env_au = env_vals.get("AUTO_UPDATE")
    env_au_bool = None if env_au is None or not env_au.strip() else (env_au.strip().lower() not in ("0", "false", "no", "off"))

    repo = hf_repo or (api_upd or {}).get("repo") or saved.get("repo") or env_vals.get("HF_REPO") or DEFAULT_HF_REPO
    upstream = _fetch_upstream_release(repo) if check_remote else None

    # Prefer live container /api/topic/meta['update'] when available (it sees /etc/fly-image-infra-digest inside Docker!)
    base = api_upd if api_upd is not None else saved
    installed_seq = int(base.get("installed_seq") or rec.get("seq") or 0)
    upstream_seq = upstream["seq"] if upstream else base.get("upstream_seq")
    if isinstance(upstream_seq, bool) or not isinstance(upstream_seq, int):
        upstream_seq = None
    au_on = auto_update_env if auto_update_env is not None else (env_au_bool if api_upd is None and env_au_bool is not None else bool(base.get("auto_update", True)))
    infra_changed = bool(base.get("infra_changed"))
    changed_files = list(base.get("changed_files") or [])
    tree_lags = bool(base.get("tree_lags")) or _local_tree_lags(repo_dir, rec)
    base_state = str(base.get("state") or "")
    checked_at = datetime.now(timezone.utc).isoformat(timespec="seconds") if check_remote else (base.get("checked_at") or base.get("updated_at"))

    if infra_changed:
        action = str(base.get("action") or "rebuild")
        label = "Rebuild & Restart" if action == "rebuild" else "Restart / Recreate"
        files = ", ".join(changed_files) if changed_files else "container files"
        msg = base.get("message") or f"An update changed {files}. {label} to finish applying it."
        return UpdateInfo(
            state="restart_required", message=msg, banner_text=f"RESTART REQUIRED: {msg}",
            severity="warn", action=action, restart_required=True,
            installed_seq=installed_seq, upstream_seq=upstream_seq, changed_files=changed_files,
            auto_update=au_on, checked_at=checked_at, raw=base,
        )

    if tree_lags:
        msg = base.get("message") or f"Container code lags recorded release {installed_seq}. Restart / Recreate to apply it."
        return UpdateInfo(
            state="restart_required", message=msg, banner_text=f"RESTART REQUIRED: {msg}",
            severity="warn", action="recreate", restart_required=True,
            installed_seq=installed_seq, upstream_seq=upstream_seq, changed_files=changed_files,
            auto_update=au_on, checked_at=checked_at, raw=base,
        )

    if base_state == "updating":
        msg = base.get("message") or "Installing a signed update inside Docker..."
        return UpdateInfo(
            state="updating", message=msg, banner_text=f"UPDATING: {msg}",
            severity="info", action=None, restart_required=False,
            installed_seq=installed_seq, upstream_seq=upstream_seq,
            auto_update=au_on, checked_at=checked_at, raw=base,
        )

    if upstream_seq is not None and upstream_seq > installed_seq:
        if not au_on:
            msg = f"Release {upstream_seq} is available (installed: {installed_seq}). Auto-update is off — Rebuild & Restart to update."
            return UpdateInfo(
                state="update_available", message=msg, banner_text=f"UPDATE AVAILABLE: {msg}",
                severity="warn", action="rebuild", restart_required=False,
                installed_seq=installed_seq, upstream_seq=upstream_seq,
                auto_update=au_on, checked_at=checked_at, raw=base,
            )
        msg = f"Release {upstream_seq} is available (installed: {installed_seq}). Auto-update installs hourly, or restart to apply sooner."
        return UpdateInfo(
            state="update_available", message=msg, banner_text=f"UPDATE AVAILABLE: {msg}",
            severity="info", action="restart", restart_required=False,
            installed_seq=installed_seq, upstream_seq=upstream_seq,
            auto_update=au_on, checked_at=checked_at, raw=base,
        )

    if base_state == "update_failed":
        msg = base.get("message") or "The last automatic update failed and was rolled back."
        return UpdateInfo(
            state="update_failed", message=msg, banner_text=f"UPDATE FAILED: {msg}",
            severity="error", action="rebuild", restart_required=False,
            installed_seq=installed_seq, upstream_seq=upstream_seq,
            auto_update=au_on, checked_at=checked_at, raw=base,
        )

    if not au_on or base_state == "disabled":
        msg = base.get("message") or "Automatic updates are disabled (AUTO_UPDATE=0)."
        return UpdateInfo(
            state="disabled", message=msg, banner_text=msg,
            severity="info", action=None, restart_required=False,
            installed_seq=installed_seq, upstream_seq=upstream_seq,
            auto_update=False, checked_at=checked_at, raw=base,
        )

    if base_state == "up_to_date" or installed_seq > 0:
        msg = base.get("message") or (f"Up to date (release {installed_seq})." if installed_seq else "Up to date.")
        return UpdateInfo(
            state="up_to_date", message=msg, banner_text=msg,
            severity="ok", action=None, restart_required=False,
            installed_seq=installed_seq, upstream_seq=upstream_seq,
            auto_update=au_on, checked_at=checked_at, raw=base,
        )

    return UpdateInfo(
        state="unknown", message="Update status unavailable (start the trader to sync status).",
        banner_text="Update status unavailable.", severity="info", action=None, restart_required=False,
        installed_seq=installed_seq, upstream_seq=upstream_seq, auto_update=au_on, checked_at=checked_at, raw=base,
    )
