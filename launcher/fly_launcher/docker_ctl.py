"""Docker / Docker Compose controller and redacted diagnostics builder."""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .env_file import ALLOWED_COMPOSE_FILES, EnvDocument, scrub_text

Runner = Callable[..., subprocess.CompletedProcess]
DEFAULT_REPO_URL = "https://github.com/bryceweiner/fly-trader.git"
DEFAULT_REPO_BRANCH = "distribution"
_CLONE_TIMEOUT_S = 600.0


@dataclass(frozen=True)
class PrerequisiteItem:
    id: str
    name: str
    ok: bool
    required: bool
    summary: str
    download_url: str | None = None
    download_label: str = "Open Download Page"
    alt_url: str | None = None
    alt_label: str = ""
    install_cmd: str | None = None


@dataclass
class SystemCheck:
    repo_valid: bool
    docker_installed: bool
    compose_v2: bool
    docker_running: bool
    git_installed: bool = True
    wsl: bool = False
    wsl_windows_drive: bool = False
    nvidia_gpu: bool = False
    ram_gb: float | None = None
    disk_free_gb: float | None = None
    prerequisites: list[PrerequisiteItem] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return all(p.ok for p in self.prerequisites if p.required) if self.prerequisites else (
            self.repo_valid and self.docker_installed and self.compose_v2 and self.docker_running and not self.wsl_windows_drive
        )


@dataclass
class ContainerStatus:
    exists: bool
    running: bool
    status: str       # "running" | "exited" | "stopped" | "unknown"
    health: str       # "healthy" | "starting" | "unhealthy" | "none" | "unknown"
    restarts: int = 0
    error: str | None = None


def ensure_cli_path(platform_name: str | None = None, os_name: str | None = None) -> str:
    """Ensure GUI-launched apps (Finder / LaunchAgent / Explorer) see Docker, Homebrew, OrbStack, and Git bins."""
    cur = os.environ.get("PATH", "")
    parts = [p for p in cur.split(os.pathsep) if p]
    plat = platform_name if platform_name is not None else sys.platform
    osn = os_name if os_name is not None else os.name
    if plat == "darwin":
        extra = [
            "/opt/homebrew/bin",
            "/usr/local/bin",
            "/Applications/Docker.app/Contents/Resources/bin",
            str(Path.home() / ".orbstack" / "bin"),
            "/usr/bin",
            "/bin",
            "/usr/sbin",
            "/sbin",
        ]
    elif osn == "posix":
        extra = ["/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"]
    else:
        prog = os.environ.get("ProgramFiles", r"C:\Program Files")
        local_app = os.environ.get("LOCALAPPDATA", "")
        extra = [
            os.path.join(prog, "Docker", "Docker", "resources", "bin"),
            os.path.join(prog, "Git", "cmd"),
        ]
        if local_app:
            extra.extend([
                os.path.join(local_app, "Docker", "Docker", "resources", "bin"),
                os.path.join(local_app, "Programs", "Git", "cmd"),
            ])
    changed = False
    for d in extra:
        if d not in parts and Path(d).is_dir():
            parts.append(d)
            changed = True
    new_path = os.pathsep.join(parts)
    if changed:
        os.environ["PATH"] = new_path
    return new_path


def _default_run(cmd: list[str], cwd: Path | None = None, timeout: int = 600) -> subprocess.CompletedProcess:
    ensure_cli_path()
    kwargs: dict = {"capture_output": True, "text": True, "errors": "replace", "timeout": timeout}
    if cwd is not None:
        kwargs["cwd"] = str(cwd)
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.run(cmd, **kwargs)


def _detect_ram_gb() -> float | None:
    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / (1024 * 1024), 1)
        if sys.platform == "darwin":
            r = _default_run(["sysctl", "-n", "hw.memsize"], timeout=5)
            if r.returncode == 0 and r.stdout.strip().isdigit():
                return round(int(r.stdout.strip()) / (1024 ** 3), 1)
        if os.name == "nt":
            r = _default_run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"], timeout=10)
            if r.returncode == 0 and r.stdout.strip().isdigit():
                return round(int(r.stdout.strip()) / (1024 ** 3), 1)
    except Exception:
        pass
    return None


def _is_wsl() -> bool:
    try:
        p = Path("/proc/sys/kernel/osrelease")
        return p.is_file() and "microsoft" in p.read_text(encoding="utf-8").lower()
    except OSError:
        return False


def _check_windows_wsl(which=shutil.which, run: Runner = _default_run) -> tuple[bool, str]:
    """Return ``(ok, detail)`` for Windows WSL 2 readiness."""
    if not which("wsl"):
        return False, "WSL 2 is not installed. Run 'wsl --install' in PowerShell (Admin), restart Windows, then install Ubuntu."
    try:
        r = run(["wsl", "--status"], timeout=10)
        if r.returncode != 0:
            return False, "WSL 2 is installed but not configured yet. Run 'wsl --install' in PowerShell (Admin) and restart Windows."
        lv = run(["wsl", "-l", "-v"], timeout=10)
        out = ((lv.stdout or "") + (lv.stderr or "")).replace("\x00", "").lstrip("\ufeff")
        if lv.returncode == 0 and not _has_wsl2_distro(out):
            return False, "No WSL 2 Linux distro found. Run 'wsl --update && wsl --install -d Ubuntu' in PowerShell (Admin)."
        return True, "WSL 2 is ready."
    except Exception:
        return False, "Could not verify WSL 2 status. Run 'wsl --status' in PowerShell."


def _has_wsl2_distro(wsl_lv_output: str) -> bool:
    """Return True if ``wsl -l -v`` lists at least one distro whose VERSION column is ``2``."""
    lines = [ln.strip() for ln in wsl_lv_output.replace("\x00", "").lstrip("\ufeff").splitlines() if ln.strip()]
    # Skip header line (e.g. "NAME STATE VERSION" in any locale).
    for line in lines[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[-1] == "2":
            return True
    return False


def check_prerequisites(
    repo_dir: Path | None = None,
    run: Runner = _default_run,
    which=shutil.which,
    platform_name: str | None = None,
    os_name: str | None = None,
) -> list[PrerequisiteItem]:
    """Check every required software dependency and return direct download links for anything missing."""
    if which is shutil.which:
        ensure_cli_path()
    plat = platform_name if platform_name is not None else sys.platform
    osn = os_name if os_name is not None else os.name
    in_wsl = _is_wsl() if osn == "posix" else False
    items: list[PrerequisiteItem] = []

    if osn == "nt":
        wsl_ok, wsl_msg = _check_windows_wsl(which=which, run=run)
        items.append(PrerequisiteItem(
            id="wsl2",
            name="Windows WSL 2 + Ubuntu",
            ok=wsl_ok,
            required=True,
            summary=wsl_msg,
            download_url="https://learn.microsoft.com/en-us/windows/wsl/install",
            download_label="Open WSL 2 Install Guide",
            install_cmd="wsl --install",
        ))
        docker_url = "https://www.docker.com/products/docker-desktop/"
        docker_label = "Download Docker Desktop"
        docker_alt_url, docker_alt_label = None, ""
        docker_cmd = "winget install -e --id Docker.DockerDesktop"
        daemon_url = "https://docs.docker.com/desktop/setup/install/windows-install/"
        git_url = "https://git-scm.com/download/win"
        git_cmd = "winget install -e --id Git.Git"
    elif plat == "darwin":
        docker_url = "https://www.docker.com/products/docker-desktop/"
        docker_label = "Download Docker Desktop"
        docker_alt_url, docker_alt_label = "https://orbstack.dev", "OrbStack (macOS alt.)"
        docker_cmd = None
        daemon_url = "https://docs.docker.com/desktop/setup/install/mac-install/"
        git_url = "https://git-scm.com/download/mac"
        git_cmd = "xcode-select --install"
    else:
        docker_url = "https://www.docker.com/products/docker-desktop/" if in_wsl else "https://docs.docker.com/engine/install/"
        docker_label = "Download Docker Desktop" if in_wsl else "Install Docker Engine"
        docker_alt_url, docker_alt_label = None, ""
        docker_cmd = None
        daemon_url = "https://docs.docker.com/desktop/setup/install/windows-install/" if in_wsl else "https://docs.docker.com/engine/install/linux-postinstall/"
        git_url = "https://git-scm.com/download/linux"
        git_cmd = "sudo apt-get update && sudo apt-get install -y git"

    docker_installed = bool(which("docker"))
    items.append(PrerequisiteItem(
        id="docker",
        name="Docker Desktop" if (osn == "nt" or plat == "darwin" or in_wsl) else "Docker Engine",
        ok=docker_installed,
        required=True,
        summary="Docker CLI is installed." if docker_installed else (
            "Docker is required to run PostgreSQL and the trading engine cleanly."
            + (" Enable Settings > Resources > WSL integration > Ubuntu after installing." if in_wsl else "")
        ),
        download_url=docker_url,
        download_label=docker_label,
        alt_url=docker_alt_url,
        alt_label=docker_alt_label,
        install_cmd=docker_cmd,
    ))

    compose_v2 = False
    docker_running = False
    if docker_installed:
        try:
            compose_v2 = run(["docker", "compose", "version"], timeout=10).returncode == 0
        except Exception:
            compose_v2 = False
        try:
            docker_running = run(["docker", "info", "--format", "{{.ServerVersion}}"], timeout=15).returncode == 0
        except Exception:
            docker_running = False

    items.append(PrerequisiteItem(
        id="compose_v2",
        name="Docker Compose v2",
        ok=compose_v2,
        required=True,
        summary="Docker Compose v2 is available." if compose_v2 else (
            "Install Docker first to enable Compose v2." if not docker_installed else "Docker Compose v2 plugin is missing or outdated."
        ),
        download_url="https://docs.docker.com/compose/install/",
        download_label="Open Compose v2 Download",
    ))

    items.append(PrerequisiteItem(
        id="docker_daemon",
        name="Docker Running",
        ok=docker_running,
        required=True,
        summary="Docker daemon is running and reachable." if docker_running else (
            "Install Docker first, then start it." if not docker_installed else (
                "Start Docker Desktop (or the docker service) so fly-trader can launch."
                + (" In Docker Desktop, also enable WSL integration for Ubuntu." if in_wsl else "")
            )
        ),
        download_url=daemon_url,
        download_label="Docker Startup Help",
        alt_url=docker_alt_url,
        alt_label=docker_alt_label,
    ))

    git_installed = bool(which("git"))
    items.append(PrerequisiteItem(
        id="git",
        name="Git",
        ok=git_installed,
        required=True,
        summary="Git is installed." if git_installed else "Git is required to download and update the fly-trader repository.",
        download_url=git_url,
        download_label="Download Git",
        install_cmd=git_cmd,
    ))

    if repo_dir is not None:
        if in_wsl and str(repo_dir).startswith("/mnt/"):
            items.append(PrerequisiteItem(
                id="wsl_path",
                name="WSL Linux Filesystem",
                ok=False,
                required=True,
                summary=f"Folder {repo_dir} is on a Windows /mnt/ drive. Move/clone it into ~/fly-trader for reliable Docker speed.",
                download_url="https://learn.microsoft.com/en-us/windows/wsl/filesystems",
                download_label="WSL Filesystem Guide",
                install_cmd="cd ~ && git clone -b distribution https://github.com/bryceweiner/fly-trader.git",
            ))
        repo_ok = (repo_dir / "docker-compose.yml").is_file() and (repo_dir / "Dockerfile").is_file()
        items.append(PrerequisiteItem(
            id="repo",
            name="fly-trader Repository",
            ok=repo_ok,
            required=True,
            summary=f"Found repository at {repo_dir}." if repo_ok else f"Missing Dockerfile or docker-compose.yml in {repo_dir}.",
            download_url="https://github.com/bryceweiner/fly-trader/tree/distribution",
            download_label="Open Repository on GitHub",
            install_cmd="git clone -b distribution https://github.com/bryceweiner/fly-trader.git",
        ))

    ram_gb = _detect_ram_gb()
    if ram_gb is not None:
        items.append(PrerequisiteItem(
            id="ram",
            name="Memory (RAM)",
            ok=ram_gb >= 12.0,
            required=False,
            summary=f"{ram_gb:.1f} GB RAM detected." + ("" if ram_gb >= 12.0 else " 16 GB+ is recommended (especially with extra chains)."),
            download_url="https://docs.docker.com/desktop/features/wsl/#advanced-settings" if (osn == "nt" or in_wsl) else None,
            download_label="WSL Memory Guide",
        ))
    try:
        target = repo_dir if (repo_dir is not None and repo_dir.exists()) else Path.home()
        disk_free = round(shutil.disk_usage(target).free / (1024 ** 3), 1)
        items.append(PrerequisiteItem(
            id="disk",
            name="Free Disk Space",
            ok=disk_free >= 5.0,
            required=False,
            summary=f"{disk_free:.1f} GB free." + ("" if disk_free >= 5.0 else " Recommend >= 5 GB (>= 40 GB with Robinhood Chain)."),
        ))
    except OSError:
        pass
    return items


def missing_required(items: list[PrerequisiteItem]) -> list[PrerequisiteItem]:
    return [i for i in items if i.required and not i.ok]


def detect_environment(repo_dir: Path, run: Runner = _default_run) -> SystemCheck:
    items = check_prerequisites(repo_dir=repo_dir, run=run)
    by_id = {i.id: i for i in items}
    wsl = _is_wsl()
    wsl_win = wsl and str(repo_dir).startswith("/mnt/")
    msgs = [i.summary for i in items if not i.ok]
    nvidia = bool(shutil.which("nvidia-smi")) or Path("/usr/lib/wsl/lib/nvidia-smi").exists()
    ram_gb = _detect_ram_gb()
    disk_free = None
    try:
        usage = shutil.disk_usage(repo_dir if repo_dir.exists() else Path.home())
        disk_free = round(usage.free / (1024 ** 3), 1)
    except OSError:
        pass
    if os.name == "nt" and not wsl and by_id["repo"].ok:
        msgs.append("Windows tip: if running outside WSL 2, consider adding docker/compose.volumes.yml to COMPOSE_FILE.")
    return SystemCheck(
        repo_valid=by_id["repo"].ok,
        docker_installed=by_id["docker"].ok,
        compose_v2=by_id["compose_v2"].ok,
        docker_running=by_id["docker_daemon"].ok,
        git_installed=by_id["git"].ok,
        wsl=wsl,
        wsl_windows_drive=wsl_win,
        nvidia_gpu=nvidia,
        ram_gb=ram_gb,
        disk_free_gb=disk_free,
        prerequisites=items,
        messages=msgs,
    )


def compose_files(repo_dir: Path) -> list[str]:
    env_path = repo_dir / ".env"
    if not env_path.is_file():
        return ["docker-compose.yml"]
    doc = EnvDocument.load(env_path)
    cf = doc.get("COMPOSE_FILE", "").strip()
    if not cf:
        return ["docker-compose.yml"]
    sep = ";" if (";" in cf and os.name == "nt") else ":"
    raw_files = [p.strip() for p in cf.split(sep) if p.strip()]
    if not raw_files:
        return ["docker-compose.yml"]
    root = repo_dir.resolve()
    validated: list[str] = []
    for entry in raw_files:
        norm = entry.replace("\\", "/")
        if norm.startswith("-") or norm.startswith("/") or ".." in norm.split("/") or ":" in norm:
            raise ValueError(f"Unsafe COMPOSE_FILE entry: {entry!r}")
        if norm not in ALLOWED_COMPOSE_FILES:
            raise ValueError(f"Disallowed COMPOSE_FILE entry {entry!r}; allowed: {sorted(ALLOWED_COMPOSE_FILES)}")
        resolved = (root / norm).resolve()
        if resolved != root and root not in resolved.parents:
            raise ValueError(f"COMPOSE_FILE entry escapes repository directory: {entry!r}")
        validated.append(norm)
    return validated


def compose_cmd(repo_dir: Path, *args: str) -> list[str]:
    cmd = ["docker", "compose"]
    for f in compose_files(repo_dir):
        cmd.extend(["-f", f])
    cmd.extend(args)
    return cmd


def dashboard_url(repo_dir: Path, port: int = 8501) -> str:
    return f"http://127.0.0.1:{port}"


def container_status(repo_dir: Path, run: Runner = _default_run) -> ContainerStatus:
    try:
        r = run(compose_cmd(repo_dir, "ps", "-q", "fly"), cwd=repo_dir, timeout=15)
    except Exception as e:
        return ContainerStatus(False, False, "unknown", "unknown", error=type(e).__name__)
    if r.returncode != 0:
        return ContainerStatus(False, False, "unknown", "unknown", error=(r.stderr or r.stdout).strip()[:200])
    cid = r.stdout.strip().splitlines()[0].strip() if r.stdout.strip() else ""
    if not cid:
        return ContainerStatus(False, False, "stopped", "none")
    try:
        ins = run(
            ["docker", "inspect", "-f", "{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}} {{.RestartCount}}", cid],
            timeout=15,
        )
    except Exception as e:
        return ContainerStatus(True, False, "unknown", "unknown", error=type(e).__name__)
    if ins.returncode != 0:
        return ContainerStatus(False, False, "stopped", "none", error=(ins.stderr or ins.stdout).strip()[:200])
    parts = ins.stdout.strip().split()
    st = parts[0] if parts else "unknown"
    health = parts[1] if len(parts) > 1 else "none"
    restarts = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
    return ContainerStatus(True, st == "running", st, health, restarts=restarts)


def _exec_compose(repo_dir: Path, args: tuple[str, ...], run: Runner = _default_run, timeout: int = 600) -> tuple[bool, str]:
    env_vals = EnvDocument.load(repo_dir / ".env").values if (repo_dir / ".env").is_file() else {}
    try:
        r = run(compose_cmd(repo_dir, *args), cwd=repo_dir, timeout=timeout)
        out = ((r.stdout or "") + ("\n" + r.stderr if r.stderr else "")).strip()
        return r.returncode == 0, scrub_text(out, env_vals)
    except Exception as e:
        return False, scrub_text(f"{type(e).__name__}: {e}", env_vals)


def sync_repo_ff(
    repo_dir: Path,
    branch: str = DEFAULT_REPO_BRANCH,
    remote: str = "origin",
    run: Runner = _default_run,
) -> tuple[bool, str]:
    """Fast-forward a clean host git checkout to ``<remote>/<branch>`` before rebuilding Docker images."""
    env_vals = EnvDocument.load(repo_dir / ".env").values if (repo_dir / ".env").is_file() else {}
    if branch.startswith("-") or remote.startswith("-"):
        return False, "Invalid git remote or branch name."
    if not (repo_dir / ".git").exists():
        return False, f"{repo_dir} is not a git repository; cannot sync {branch} before rebuild."
    try:
        st = run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo_dir, timeout=30)
        if st.returncode != 0:
            out = ((st.stdout or "") + ("\n" + st.stderr if st.stderr else "")).strip()
            return False, scrub_text(f"git status failed: {out}", env_vals)
        if (st.stdout or "").strip():
            return False, (
                f"Refusing to pull into dirty working tree at {repo_dir}. "
                "Commit, stash, or revert tracked local changes, then retry Rebuild & Restart."
            )
        ft = run(["git", "fetch", remote, branch], cwd=repo_dir, timeout=120)
        if ft.returncode != 0:
            out = ((ft.stdout or "") + ("\n" + ft.stderr if ft.stderr else "")).strip()
            return False, scrub_text(f"git fetch {remote} {branch} failed: {out}", env_vals)
        pl = run(["git", "pull", "--ff-only", remote, branch], cwd=repo_dir, timeout=120)
        out = ((pl.stdout or "") + ("\n" + pl.stderr if pl.stderr else "")).strip()
        if pl.returncode != 0:
            return False, scrub_text(
                f"git pull --ff-only {remote} {branch} failed (branch may have diverged): {out}",
                env_vals,
            )
        return True, scrub_text(out or f"Repository fast-forwarded to {remote}/{branch}.", env_vals)
    except Exception as e:
        return False, scrub_text(f"{type(e).__name__}: {e}", env_vals)


def sync_and_build(repo_dir: Path, run: Runner = _default_run) -> tuple[bool, str]:
    """Fast-forward the host repository on ``distribution``, then run ``docker compose up -d --build``."""
    ok_sync, out_sync = sync_repo_ff(repo_dir, run=run)
    if not ok_sync:
        return False, out_sync
    ok_build, out_build = build_and_start(repo_dir, run=run)
    combined = "\n".join(part for part in (out_sync, out_build) if part)
    return ok_build, combined


def rebuild_and_restart(repo_dir: Path, run: Runner = _default_run) -> tuple[bool, str]:
    """Fast-forward a git checkout via ``sync_and_build``; fall back to ``build_and_start`` only if no ``.git`` dir exists."""
    if (Path(repo_dir) / ".git").exists():
        return sync_and_build(repo_dir, run=run)
    return build_and_start(repo_dir, run=run)


def build_and_start(repo_dir: Path, run: Runner = _default_run) -> tuple[bool, str]:
    return _exec_compose(repo_dir, ("up", "-d", "--build"), run=run, timeout=1800)


def start_stack(repo_dir: Path, run: Runner = _default_run) -> tuple[bool, str]:
    return _exec_compose(repo_dir, ("up", "-d"), run=run, timeout=300)


def recreate_fly(repo_dir: Path, run: Runner = _default_run) -> tuple[bool, str]:
    return _exec_compose(repo_dir, ("up", "-d", "--force-recreate", "fly"), run=run, timeout=300)


def restart_fly(repo_dir: Path, run: Runner = _default_run) -> tuple[bool, str]:
    return _exec_compose(repo_dir, ("restart", "fly"), run=run, timeout=180)


def stop_stack(repo_dir: Path, run: Runner = _default_run) -> tuple[bool, str]:
    return _exec_compose(repo_dir, ("stop",), run=run, timeout=180)


def is_valid_repo(path: Path) -> bool:
    return (path / "docker-compose.yml").is_file() and (path / "Dockerfile").is_file()


_GIT_PROGRESS_RE = re.compile(
    r"(Counting objects|Compressing objects|Receiving objects|Resolving deltas|Updating files):\s*(\d+)%(?:\s*\([^)]*\))?(?:,\s*[^,\r\n]+)*",
    re.IGNORECASE,
)
_GIT_STAGE_RANGE = {
    "counting objects": (0, 2),
    "compressing objects": (2, 5),
    "receiving objects": (5, 85),
    "resolving deltas": (85, 95),
    "updating files": (95, 100),
}


def parse_git_progress(line: str) -> tuple[int | None, str | None]:
    """Map one ``git clone --progress`` line to ``(overall_pct_0_100, clean_detail)``."""
    m = _GIT_PROGRESS_RE.search(line)
    if not m:
        return None, None
    stage = m.group(1).lower()
    raw_pct = max(0, min(100, int(m.group(2))))
    lo, hi = _GIT_STAGE_RANGE.get(stage, (0, 100))
    overall = round(lo + (hi - lo) * (raw_pct / 100.0))
    detail = m.group(0).strip()
    return overall, detail


def clone_repository(
    dest_dir: Path,
    branch: str = DEFAULT_REPO_BRANCH,
    repo_url: str = DEFAULT_REPO_URL,
    run: Runner = _default_run,
    progress_cb: Callable[[int, str], None] | None = None,
) -> tuple[bool, str]:
    """Clone the ``distribution`` branch into ``dest_dir`` (never overwrites non-empty folders)."""
    dest = Path(dest_dir).expanduser()
    if is_valid_repo(dest):
        if progress_cb is not None:
            progress_cb(100, f"Repository already exists at {dest}.")
        return True, f"Repository already exists at {dest}."
    if dest.exists():
        if not dest.is_dir():
            return False, f"{dest} exists and is not a folder."
        try:
            if any(dest.iterdir()):
                return False, f"{dest} already exists and is not empty. Choose an empty folder or a new path."
        except OSError as e:
            return False, f"Cannot inspect {dest}: {e}"
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return False, f"Cannot create parent folder {dest.parent}: {e}"

    if branch.startswith("-") or repo_url.startswith("-"):
        return False, "Invalid git clone branch or repository URL."
    cmd = ["git", "clone", "--progress", "-b", branch, "--", repo_url, str(dest)] if progress_cb is not None else [
        "git", "clone", "-b", branch, "--", repo_url, str(dest),
    ]
    last_pct = 0
    if progress_cb is not None and run is _default_run:
        ensure_cli_path()
        kwargs: dict = {"stdout": subprocess.DEVNULL, "stderr": subprocess.PIPE, "bufsize": 0}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(cmd, **kwargs)
        except Exception as e:
            return False, f"{type(e).__name__}: {e}"
        buf = bytearray()
        tail_lines: list[str] = []
        timed_out = threading.Event()

        def _watchdog_kill() -> None:
            timed_out.set()
            try:
                proc.kill()
            except OSError:
                pass

        timer = threading.Timer(_CLONE_TIMEOUT_S, _watchdog_kill)
        timer.daemon = True
        timer.start()
        try:
            assert proc.stderr is not None
            while True:
                if timed_out.is_set():
                    break
                chunk = proc.stderr.read(512)
                if not chunk:
                    if proc.poll() is not None or timed_out.is_set():
                        break
                    continue
                buf.extend(chunk)
                parts = re.split(rb"[\r\n]+", bytes(buf))
                buf = bytearray(parts.pop())
                for raw in parts:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    pct, detail = parse_git_progress(line)
                    if pct is not None:
                        last_pct = max(last_pct, pct)
                        progress_cb(last_pct, detail or line)
                    else:
                        tail_lines.append(line)
                        if len(tail_lines) > 20:
                            tail_lines.pop(0)
            if timed_out.is_set():
                try:
                    proc.wait(timeout=10)
                except Exception:
                    pass
                return False, "git clone timed out after 10 minutes."
            if buf:
                line = buf.decode("utf-8", errors="replace").strip()
                if line:
                    pct, detail = parse_git_progress(line)
                    if pct is not None:
                        last_pct = max(last_pct, pct)
                        progress_cb(last_pct, detail or line)
                    else:
                        tail_lines.append(line)
            rc = proc.wait(timeout=30)
        except Exception as e:
            try:
                proc.kill()
                proc.wait(timeout=10)
            except Exception:
                pass
            if timed_out.is_set():
                return False, "git clone timed out after 10 minutes."
            return False, scrub_text(f"{type(e).__name__}: {e}")
        finally:
            timer.cancel()
        if timed_out.is_set():
            return False, "git clone timed out after 10 minutes."
        if rc != 0:
            err_msg = "\n".join(tail_lines).strip() or f"git clone exited with status {rc}."
            return False, scrub_text(err_msg)
    else:
        try:
            r = run(cmd, timeout=600)
            out = ((r.stdout or "") + ("\n" + r.stderr if r.stderr else "")).strip()
            if progress_cb is not None and r.stderr:
                for line in re.split(r"[\r\n]+", r.stderr):
                    pct, detail = parse_git_progress(line.strip())
                    if pct is not None:
                        last_pct = max(last_pct, pct)
                        progress_cb(last_pct, detail or line.strip())
            if r.returncode != 0:
                return False, scrub_text(out or f"git clone exited with status {r.returncode}.")
        except Exception as e:
            return False, scrub_text(f"{type(e).__name__}: {e}")

    if not is_valid_repo(dest):
        return False, f"Cloned {dest}, but Dockerfile or docker-compose.yml was not found (branch: {branch})."
    if progress_cb is not None:
        progress_cb(100, f"Cloned {branch} branch to {dest}.")
    return True, f"Cloned {branch} branch to {dest}."


def wait_healthy(repo_dir: Path, timeout_s: float = 600.0, poll_s: float = 5.0, run: Runner = _default_run) -> tuple[bool, str]:
    """Wait until the ``fly`` container reports Docker health ``healthy`` (or exits/fails)."""
    deadline = time.monotonic() + timeout_s
    last = ""
    base_restarts: int | None = None
    while time.monotonic() < deadline:
        st = container_status(repo_dir, run=run)
        if st.health == "healthy":
            return True, "Container is healthy."
        if st.status in ("exited", "dead"):
            return False, f"Container stopped unexpectedly ({st.status})."
        if st.exists:
            if base_restarts is None or st.restarts < base_restarts:
                base_restarts = st.restarts
            delta_restarts = st.restarts - base_restarts
            if delta_restarts >= 3:
                return False, f"Container restarted {delta_restarts} times without becoming healthy."
        last = f"status={st.status} health={st.health}"
        time.sleep(poll_s)
    return False, f"Timed out waiting for healthy container ({last})."


def tail_logs(repo_dir: Path, lines: int = 200, run: Runner = _default_run) -> tuple[bool, str]:
    return _exec_compose(repo_dir, ("logs", "--no-color", "--tail", str(lines), "fly"), run=run, timeout=30)


def pause_entries(repo_dir: Path, run: Runner = _default_run) -> tuple[bool, str]:
    return _exec_compose(repo_dir, ("exec", "-T", "fly", "fly-trader", "pause-entries"), run=run, timeout=30)


def resume_entries(repo_dir: Path, run: Runner = _default_run) -> tuple[bool, str]:
    return _exec_compose(repo_dir, ("exec", "-T", "fly", "fly-trader", "resume-entries"), run=run, timeout=30)


def run_wallet_cli(repo_dir: Path, chain: str, action: str, run: Runner = _default_run) -> tuple[bool, str]:
    subcmd = {"sol": "wallet", "rh": "rh-wallet", "ely": "ely-wallet"}[chain]
    key_var = {"sol": "BOT_PRIVATE_KEY", "rh": "RH_BOT_PRIVATE_KEY", "ely": "ELY_BOT_PRIVATE_KEY"}[chain]
    if action == "new":
        doc = EnvDocument.load(repo_dir / ".env")
        if doc.get(key_var, "").strip():
            return False, f"{key_var} already exists in .env; refusing to overwrite an existing wallet."
        if key_var in doc.raw_present_keys and not doc.get(key_var, "").strip():
            return False, f".env has an empty {key_var}= line; remove that blank line first."
    return _exec_compose(repo_dir, ("exec", "-T", "fly", "fly-trader", subcmd, action), run=run, timeout=45)


def check_restart_safety(repo_dir: Path, window_min: int = 60, run: Runner = _default_run) -> dict:
    """Ask the running container for open-position restart safety.

    If the container is stopped, returns ``safe=True, not_running=True``.
    If the container is running and the check fails or returns invalid JSON, returns
    ``safe=False, unknown_state=True`` so callers require explicit user confirmation.
    """
    st = container_status(repo_dir, run=run)
    if st.status == "unknown" or st.error is not None:
        return {
            "safe": False, "all_safe": False, "not_running": False, "unknown_state": True,
            "window_min": window_min, "unsafe_live": [], "paper_within_window": [], "in_flight": [],
            "error": st.error or "could not determine container status",
        }
    if not st.running:
        return {
            "safe": True, "all_safe": True, "not_running": True, "unknown_state": False,
            "window_min": window_min, "unsafe_live": [], "paper_within_window": [], "in_flight": [], "error": None,
        }
    try:
        r = run(
            compose_cmd(repo_dir, "exec", "-T", "fly", "fly-trader", "check-restart-safety", "--json", "--window-min", str(window_min)),
            cwd=repo_dir, timeout=30,
        )
        raw = (r.stdout or "").strip()
        parsed = json.loads(raw) if raw else None
        if isinstance(parsed, dict) and "safe" in parsed:
            return parsed
        return {
            "safe": False, "all_safe": False, "unknown_state": True, "window_min": window_min,
            "unsafe_live": [], "paper_within_window": [], "in_flight": [],
            "error": (r.stderr or raw or f"exit {r.returncode}")[:200],
        }
    except Exception as e:
        return {
            "safe": False, "all_safe": False, "unknown_state": True, "window_min": window_min,
            "unsafe_live": [], "paper_within_window": [], "in_flight": [],
            "error": f"{type(e).__name__}: could not verify open positions",
        }


def run_doctor(repo_dir: Path, offline: bool = False, run: Runner = _default_run) -> dict | None:
    args = ["exec", "-T", "fly", "fly-trader", "doctor", "--json"]
    if offline:
        args.append("--offline")
    try:
        r = run(compose_cmd(repo_dir, *args), cwd=repo_dir, timeout=90)
        parsed = json.loads((r.stdout or "").strip())
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def build_redacted_diagnostics(repo_dir: Path, update_info: dict | None = None, run: Runner = _default_run) -> str:
    """Build a shareable diagnostic dump with all secrets, keys, and tokens scrubbed."""
    env_vals = EnvDocument.load(repo_dir / ".env").values if (repo_dir / ".env").is_file() else {}
    sys_check = detect_environment(repo_dir, run=run)
    st = container_status(repo_dir, run=run)
    doc_json = run_doctor(repo_dir, offline=True, run=run) if st.running else None
    _, logs = tail_logs(repo_dir, lines=60, run=run) if st.exists else (False, "(container not created)")
    try:
        cfiles = compose_files(repo_dir)
    except ValueError as e:
        cfiles = [f"<invalid: {e}>"]
    payload = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "repo_dir": str(repo_dir),
        "compose_files": cfiles,
        "system": {
            "docker_installed": sys_check.docker_installed,
            "compose_v2": sys_check.compose_v2,
            "docker_running": sys_check.docker_running,
            "wsl": sys_check.wsl,
            "nvidia_gpu": sys_check.nvidia_gpu,
            "ram_gb": sys_check.ram_gb,
            "disk_free_gb": sys_check.disk_free_gb,
            "messages": sys_check.messages,
        },
        "container": {
            "exists": st.exists, "running": st.running, "status": st.status, "health": st.health, "restarts": st.restarts,
        },
        "update": update_info,
        "doctor": doc_json,
        "recent_logs": logs,
    }
    return scrub_text(json.dumps(payload, indent=2, default=str), env_vals)
