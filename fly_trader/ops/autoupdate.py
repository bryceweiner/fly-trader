"""Keep a fire-and-forget install current, with SIGNED releases only. Every ``UPDATE_INTERVAL_S`` (an hour) ask Hugging
Face for the head commit of the repo this install came from; when it has moved:

1. fetch its ``release.json`` + ``release.json.sig`` and verify the signature against ``release/allowed_signers``
   of the INSTALLED tree (the release keys this install trusts; only a signed release can change them), with
   ``deploy/fly_update.py`` (namespace, principals, strict paths, exactly the listed files, each file's size and sha256)
2. refuse a release whose ``seq`` is not larger than the installed one (no rollback to an old signed release)
3. stop the console, keep the current tree beside ``/app``, copy the verified files over it, reinstall exactly
   ``uv.lock`` (``uv sync --frozen``), rerun the bootstrap steps and start the console again; if it is not answering
   within ``HEALTH_WAIT_S`` the previous tree is put back and that revision is never tried again

A recreated container starts from its image's checkout, not from the release the updater installed into the old one: at
boot, a tree that is not the release the data volume records gets that release installed again (from the verified copy
kept on the data volume) before the console starts.

An unsigned or wrongly signed commit is logged once and never installed. With no release keys in
``release/allowed_signers`` the updater installs nothing. ``docker/entrypoint.sh`` runs this as pid 1 when
AUTO_UPDATE=1; the console is its child and is restarted if it dies.
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("autoupdate")
logging.basicConfig(level=logging.INFO, format="%(asctime)s autoupdate %(levelname)s %(message)s", stream=sys.stdout)
for _noisy in ("httpx", "huggingface_hub", "urllib3"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

APP = Path(os.environ.get("APP_DIR", "/app"))
PREV = APP.with_name(APP.name + ".prev")
REPO = os.environ.get("HF_REPO", "bryceweiner/fly-trader")
INTERVAL_S = float(os.environ.get("UPDATE_INTERVAL_S", "3600"))
# Optional delay before applying newly verified code releases (e.g. 86400 for 24 h). Defaults to 0 so
# self-hosted installs preserve immediate apply unless the operator opts into a hold window.
CODE_DELAY_S = max(0.0, float(os.environ.get("UPDATE_CODE_DELAY_S", "0")))
PORT = os.environ.get("PORT", "8501")
HEALTH_WAIT_S = float(os.environ.get("UPDATE_HEALTH_WAIT_S", "300"))
TORCH_INDEX = os.environ.get("TORCH_INDEX", "cpu")
REV_FILE = APP / "data" / "hf_revision"                      # the revision this install runs; on the data volume, survives recreates
BAD_FILE = APP / "data" / "hf_bad_revisions"
RELEASE_FILE = APP / "data" / "hf_release.json"              # {"seq", "manifest_sha256", "signers_sha256"} of the installed signed release
TRUSTED_SIGNERS_FILE: Path | None = None                     # None -> APP / "data" / "hf_trusted_signers"
PENDING_FILE: Path | None = None                             # None -> APP / "data" / "hf_pending.json"
STATUS_FILE: Path | None = None                              # None -> APP / "data" / "autoupdate_status.json"
IMAGE_INFRA_FILE = Path(os.environ.get("IMAGE_INFRA_DIGEST_FILE", "/etc/fly-image-infra-digest"))
STAGE = APP / "data" / "updates"                             # verified downloads, before they replace the tree
KEEP_OUT = ("data", "logs", ".venv", ".cache", ".env")        # never part of a backup or a restore: the install's own state
PRINCIPALS = ["bryce", "bryce-recovery"]
NAMESPACE = "fly-trader-release"
INFRA_REBUILD_FILES = (
    "Dockerfile",
    ".dockerignore",
    "docker-compose.yml",
    "docker-compose.cuda.yml",
    "docker-compose.rocm.yml",
    "docker/compose.volumes.yml",
    "docker/entrypoint.sh",
)
INFRA_RESTART_FILES: tuple[str, ...] = ()
INFRA_DIGEST_FILES = INFRA_REBUILD_FILES + INFRA_RESTART_FILES
UPDATING_STALE_S = 900.0


KEY_ROTATION_PRINCIPAL = "bryce-recovery"
_TRANSIENT_INSTALL_RE = re.compile(
    r"(?:timed?\s*out|timeout|temporary\s+failure|name\s+resolution|could\s+not\s+resolve|"
    r"connection\s+(?:reset|refused|aborted|closed)|failed\s+to\s+(?:download|fetch)|"
    r"http\s*(?:429|502|503|504)|\b(?:429|502|503|504)\b|network\s+is\s+unreachable|"
    r"broken\s+pipe|unexpected\s+eof|tls|ssl|dns)",
    re.IGNORECASE,
)


class Refused(RuntimeError):
    pass


class TransientInstallError(RuntimeError):
    """Temporary network/PyPI error during ``reinstall()`` (retry later; do not permanently mark bad)."""


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def head_sha(repo: str = REPO) -> str | None:
    """The repo's head commit on Hugging Face, or None when it cannot be asked (offline, rate-limited)."""
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(repo).sha
    except Exception as e:
        log.warning("could not ask Hugging Face for %s: %s", repo, e)
        return None


def installed() -> str | None:
    try:
        return REV_FILE.read_text().strip() or None
    except FileNotFoundError:
        return None


def record(sha: str) -> None:
    _atomic_write_text(REV_FILE, sha + "\n")


def bad() -> set[str]:
    try:
        return {s for s in BAD_FILE.read_text().split() if s}
    except FileNotFoundError:
        return set()


def mark_bad(sha: str) -> None:
    BAD_FILE.parent.mkdir(parents=True, exist_ok=True)
    with BAD_FILE.open("a") as f:
        f.write(sha + "\n")


def installed_release() -> dict:
    try:
        return json.loads(RELEASE_FILE.read_text())
    except (FileNotFoundError, ValueError):
        return {"seq": 0}


def tree_release() -> str | None:
    """sha256 of the signed manifest this tree was installed from (install_tree copies ``release.json`` into it); None for
    a tree no update installed, such as the image's own checkout."""
    try:
        return hashlib.sha256((APP / "release.json").read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def tree_lags() -> bool:
    """The data volume records a signed release this tree is not. A recreated container (``up --force-recreate``, or
    ``down`` then ``up``) starts from its image, the checkout it was built from, while the release the updater installed
    lived in the old container; the revision on the data volume would call that tree current forever."""
    want = installed_release().get("manifest_sha256")
    return bool(want) and tree_release() != want


def current() -> str | None:
    """The revision this tree runs, for deciding on an update: none when it lags the recorded release."""
    return None if tree_lags() else installed()


def wants_update(head: str | None, current: str | None, skip: set[str]) -> bool:
    """A new head that is not the installed one and has not already failed."""
    return bool(head) and head != current and head not in skip


def _trusted_signers_path(app_dir: Path | None = None) -> Path:
    if app_dir is not None:
        return Path(app_dir) / "data" / "hf_trusted_signers"
    return TRUSTED_SIGNERS_FILE if TRUSTED_SIGNERS_FILE is not None else (APP / "data" / "hf_trusted_signers")


def _has_active_signers(p: Path) -> bool:
    try:
        if p.is_symlink() or not p.is_file():
            return False
        return any(l.strip() and not l.lstrip().startswith("#") for l in p.read_text(encoding="utf-8").splitlines())
    except (FileNotFoundError, OSError, UnicodeDecodeError):
        return False


def _read_release_record(app_dir: Path | None = None) -> dict:
    if app_dir is None:
        return installed_release()
    try:
        data = json.loads((Path(app_dir) / "data" / "hf_release.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"seq": 0}
    except (FileNotFoundError, ValueError, OSError):
        return {"seq": 0}


def signers(app_dir: Path | None = None) -> Path | None:
    """The trusted release keys, preferring verified rotated keys persisted in ``data/hf_trusted_signers`` when
    ``hf_release.json`` records ``seq > 0`` and a matching ``signers_sha256``, else ``release/allowed_signers``."""
    base = Path(app_dir) if app_dir is not None else APP
    rec = _read_release_record(app_dir)
    if int(rec.get("seq") or 0) > 0:
        want_sha = rec.get("signers_sha256")
        if isinstance(want_sha, str) and re.fullmatch(r"[0-9a-f]{64}", want_sha):
            trusted = _trusted_signers_path(app_dir)
            if not trusted.is_symlink() and trusted.is_file() and _file_sha256(trusted) == want_sha and _has_active_signers(trusted):
                return trusted
            if trusted.exists() or trusted.is_symlink():
                log.warning("persisted %s failed sha256 or format check; falling back to %s", trusted, base / "release" / "allowed_signers")
    p = base / "release" / "allowed_signers"
    return p if _has_active_signers(p) else None


def min_release_floor(app_dir: Path | None = None) -> tuple[int, int | None]:
    """Load anti-downgrade floor ``(min_seq, min_created_at)`` from ``release/min_release.json``.

    Returns ``(0, None)`` ONLY when the file is absent (e.g. synthetic unit-test temp dirs).
    Refuses malformed/non-int/symlink floor files with ``Refused``.
    """
    base = Path(app_dir) if app_dir is not None else APP
    p = base / "release" / "min_release.json"
    if not p.exists() and not p.is_symlink():
        return 0, None
    if p.is_symlink() or not p.is_file():
        raise Refused(f"malformed or unsafe {p}: must be a regular file")
    try:
        raw = p.read_bytes()
    except OSError as e:
        raise Refused(f"cannot read {p}: {e}") from e
    if len(raw) > 64 * 1024:
        raise Refused(f"malformed {p}: oversized")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise Refused(f"malformed {p}: invalid JSON") from e
    if not isinstance(data, dict):
        raise Refused(f"malformed {p}: root must be a JSON object")
    min_seq = data.get("min_seq")
    if not isinstance(min_seq, int) or isinstance(min_seq, bool) or min_seq < 0:
        raise Refused(f"malformed {p}: min_seq must be a non-negative integer")
    min_created_at = data.get("min_created_at")
    if min_created_at is not None and (not isinstance(min_created_at, int) or isinstance(min_created_at, bool) or min_created_at < 0):
        raise Refused(f"malformed {p}: min_created_at must be null or a non-negative integer")
    return int(min_seq), (int(min_created_at) if min_created_at is not None else None)


def _max_opt_int(a: int | None, b: int | None) -> int | None:
    if a is None:
        return int(b) if b is not None else None
    if b is None:
        return int(a)
    return max(int(a), int(b))


_FU = None                                                   # tests put a stand-in here


def _verifier():
    """deploy/fly_update.py of the INSTALLED tree: the release checks."""
    if _FU is not None:
        return _FU
    spec = importlib.util.spec_from_file_location("fly_update_installed", APP / "deploy" / "fly_update.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pending_path() -> Path:
    return PENDING_FILE if PENDING_FILE is not None else (APP / "data" / "hf_pending.json")


def load_pending() -> dict:
    try:
        data = json.loads(_pending_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, ValueError, OSError):
        return {}


def save_pending(pend: dict) -> None:
    p = _pending_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(pend, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(p)


def clear_pending() -> None:
    p = _pending_path()
    if p.exists():
        p.unlink()


def _installed_created_at(rec: dict, lags: bool) -> int | None:
    ca = rec.get("created_at")
    if isinstance(ca, int) and not isinstance(ca, bool) and ca >= 0:
        return ca
    if not lags:
        try:
            tree_man = json.loads((APP / "release.json").read_bytes())
            tca = tree_man.get("created_at") if isinstance(tree_man, dict) else None
            if isinstance(tca, int) and not isinstance(tca, bool) and tca >= 0:
                return tca
        except (FileNotFoundError, ValueError, OSError):
            pass
    return None


def _check_signers_rotation_local(m: dict, who: str, keys: Path, release_dir: Path | None = None) -> None:
    installed_sha = _file_sha256(keys)
    if installed_sha is None:
        return
    new_sha = next(
        (f.get("sha256") for f in (m.get("files") or ()) if isinstance(f, dict) and f.get("path") == "release/allowed_signers" and isinstance(f.get("sha256"), str)),
        None,
    )
    if new_sha is None:
        raise Refused("release manifest omits release/allowed_signers (refusing to delete or bypass trusted signers)")
    if release_dir is not None:
        cand = release_dir / "release" / "allowed_signers"
        if cand.is_symlink() or (cand.exists() and _file_sha256(cand) != new_sha):
            raise Refused("release/allowed_signers missing or sha256 mismatch in release directory")
    if new_sha != installed_sha and who != KEY_ROTATION_PRINCIPAL:
        raise Refused("release modifies release/allowed_signers and must be signed by bryce-recovery")


def _load_chain_verifier(fu):
    if hasattr(fu, "verify_chain"):
        return fu
    for cand in (APP / "deploy" / "fly_update.py", Path(__file__).resolve().parents[2] / "deploy" / "fly_update.py"):
        if cand.is_file():
            spec = importlib.util.spec_from_file_location("fly_update_chain", cand)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                if hasattr(mod, "verify_chain"):
                    return mod
    return None


def fetch_verified(sha: str, fetch_release_fn=None, fetch_signers_fn=None) -> tuple[dict, Path, bytes, str]:
    """Download and verify the release at ``sha``; returns (manifest, directory, manifest bytes, signer)."""
    keys = signers()
    if keys is None:
        raise Refused("no release keys in release/allowed_signers: this install accepts no update")
    floor_seq, floor_created_at = min_release_floor()
    fu = _verifier()
    c = {"repo": REPO, "allowed_signers": str(keys), "principals": PRINCIPALS, "namespace": NAMESPACE, "root": str(STAGE)}
    rec = installed_release()
    have = int(rec.get("seq") or 0)
    want_prev = rec.get("manifest_sha256")
    lags = tree_lags()
    want_created_at = _installed_created_at(rec, lags)
    effective_min_seq = max(have, floor_seq)
    effective_min_created_at = _max_opt_int(want_created_at, floor_created_at)
    sig = inspect.signature(fu.fetch)
    params = sig.parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs = {}
    fu_handles_chain = False
    if "installed_seq" in params or has_varkw:
        kwargs["installed_seq"] = have
    if "installed_manifest_sha256" in params or has_varkw:
        if "allow_same_manifest" in params or has_varkw:
            kwargs["installed_manifest_sha256"] = want_prev
            kwargs["allow_same_manifest"] = lags
            fu_handles_chain = True
        else:
            kwargs["installed_manifest_sha256"] = want_prev if lags else None
    if "installed_created_at" in params or has_varkw:
        kwargs["installed_created_at"] = want_created_at
    if "min_seq" in params or has_varkw:
        kwargs["min_seq"] = floor_seq
    if "min_created_at" in params or has_varkw:
        kwargs["min_created_at"] = floor_created_at
    if fetch_release_fn is not None and ("fetch_release_fn" in params or has_varkw):
        kwargs["fetch_release_fn"] = fetch_release_fn
    if fetch_signers_fn is not None and ("fetch_signers_fn" in params or has_varkw):
        kwargs["fetch_signers_fn"] = fetch_signers_fn
    try:
        m, d, raw, who = fu.fetch(c, sha, **kwargs)            # signature, manifest, paths, sizes, sha256
    except SystemExit as e:                                   # fly_update reports refusals as SystemExit
        raise Refused(str(e)) from None
    msha = hashlib.sha256(raw).hexdigest()
    got_seq = int(m["seq"])
    if floor_seq > 0 and got_seq < floor_seq:
        raise Refused(f"release {got_seq} is below minimum floor {floor_seq} (rollback refused)")
    # the one release that may come again is the recorded one, byte for byte, onto a tree that lags it: not a rollback
    again = got_seq == have and want_prev is not None and msha == want_prev and lags
    if have > 0 and got_seq <= have and not again:
        raise Refused(f"release {got_seq} is not newer than the installed {have}")
    if have == 0 and effective_min_seq > 0 and got_seq < effective_min_seq:
        raise Refused(f"release {got_seq} is below minimum floor {effective_min_seq} (rollback refused)")
    req_created_at = floor_created_at if again else effective_min_created_at
    if req_created_at is not None:
        cur_created = m.get("created_at")
        if not isinstance(cur_created, int) or isinstance(cur_created, bool) or cur_created < 0:
            raise Refused("release manifest missing or invalid created_at (cannot verify monotonicity)")
        if cur_created < req_created_at:
            raise Refused(f"release created_at {cur_created} is older than required {req_created_at} (rollback refused)")
    if not fu_handles_chain:
        _check_signers_rotation_local(m, who, keys, release_dir=d)
        if not again and have > 0 and want_prev:
            if m.get("prev_sha256") != want_prev:
                if got_seq > have + 1 and fetch_release_fn is not None:
                    cv = _load_chain_verifier(fu)
                    if cv is None:
                        raise Refused("release does not chain from the installed one (prev_sha256 mismatch)")
                    try:
                        vc_sig = inspect.signature(cv.verify_chain)
                        vc_kw: dict = {
                            "installed_seq": have,
                            "installed_manifest_sha256": want_prev,
                            "installed_created_at": want_created_at,
                            "fetch_release_fn": fetch_release_fn,
                            "fetch_signers_fn": fetch_signers_fn,
                            "head_who": who,
                        }
                        if "min_seq" in vc_sig.parameters:
                            vc_kw["min_seq"] = floor_seq
                        if "min_created_at" in vc_sig.parameters:
                            vc_kw["min_created_at"] = floor_created_at
                        who, _ = cv.verify_chain(c, m, raw, None, **vc_kw)
                    except SystemExit as e:
                        raise Refused(str(e)) from None
                else:
                    raise Refused("release does not chain from the installed one (prev_sha256 mismatch)")
    elif again or have == 0 or m.get("prev_sha256") == want_prev:
        _check_signers_rotation_local(m, who, keys, release_dir=d)
    return m, d, raw, who


def sh(*cmd: str, cwd: Path = APP) -> None:
    subprocess.run(list(cmd), cwd=str(cwd), check=True)


def reinstall(*, offline: bool = False) -> None:
    cmd = ["uv", "sync", "--frozen"]
    if offline:
        cmd.append("--offline")
    cmd.extend(["--no-dev", "--extra", TORCH_INDEX, "-q"])
    try:
        r = subprocess.run(cmd, cwd=str(APP), capture_output=True, text=True)
    except (TimeoutError, ConnectionError, subprocess.TimeoutExpired) as e:
        raise TransientInstallError(f"uv sync transient error: {e}") from e
    if r.returncode != 0:
        err_text = ((r.stderr or "") + "\n" + (r.stdout or "")).strip()
        if _TRANSIENT_INSTALL_RE.search(err_text):
            raise TransientInstallError(f"uv sync transient network error (exit {r.returncode}): {err_text[:300]}")
        raise subprocess.CalledProcessError(r.returncode, cmd, output=r.stdout, stderr=r.stderr)


def _reinstall_rollback() -> None:
    sig = inspect.signature(reinstall)
    if "offline" in sig.parameters:
        reinstall(offline=True)
    else:
        reinstall()


def bootstrap() -> None:
    sh("sh", str(APP / "docker" / "bootstrap.sh"))


def start_console() -> subprocess.Popen:
    log.info("console at http://localhost:%s", PORT)
    return subprocess.Popen(["fly-trader", "ui", "--port", PORT], cwd=str(APP))


def stop_console(p: subprocess.Popen | None, grace_s: float = 150.0) -> None:
    if p is None or p.poll() is not None:
        return
    p.terminate()
    try:
        p.wait(grace_s)
    except subprocess.TimeoutExpired:
        log.warning("console did not stop in %.0fs; killing it", grace_s); p.kill(); p.wait(30)


def healthy(timeout_s: float = HEALTH_WAIT_S, poll_s: float = 5.0) -> bool:
    """Confirm the console API and DB are answering valid JSON at ``/api/meta`` within ``timeout_s`` monotonic seconds."""
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    url = f"http://127.0.0.1:{PORT}/api/meta"
    last_err: str | None = None
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "fly-updater-health/1"})
            with urllib.request.urlopen(req, timeout=5) as r:
                if r.status == 200:
                    raw = r.read(1 << 20)
                    data = json.loads(raw.decode("utf-8"))
                    if (
                        isinstance(data, dict)
                        and data.get("ok") is not False
                        and any(k in data for k in ("pid", "version", "versions", "update", "ok", "status"))
                    ):
                        return True
                    last_err = "unexpected /api/meta JSON payload"
                else:
                    last_err = f"HTTP {r.status}"
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(max(0.0, float(poll_s)), remaining))
    if last_err:
        log.warning("health probe %s did not succeed: %s", url, last_err)
    return False


def _code_files() -> list[Path]:
    return [p for p in APP.iterdir() if p.name not in KEEP_OUT]


def _copy_entry_nosymlink(src: Path, dst: Path) -> None:
    if src.is_symlink():
        raise Refused(f"refusing symlink in release tree: {src}")
    if src.is_dir():
        for root, dirs, files in os.walk(src, followlinks=False):
            rpath = Path(root)
            for name in dirs:
                p = rpath / name
                if p.is_symlink():
                    raise Refused(f"refusing symlink in release tree: {p}")
            for name in files:
                p = rpath / name
                if p.is_symlink():
                    raise Refused(f"refusing symlink in release tree: {p}")
        shutil.copytree(src, dst, symlinks=False)
    else:
        shutil.copy2(src, dst)


def _swap_tree_from(src_dir: Path, tag: str) -> None:
    """Stage ``src_dir`` into a sibling directory on the same filesystem, verify completeness, then swap into ``APP``
    using fast same-filesystem renames with immediate rollback on error. Existing ``APP`` files are NEVER deleted
    before the new tree is completely staged and verified."""
    safe_tag = re.sub(r"[^A-Za-z0-9._-]", "_", tag)[:64] or "stage"
    stage_dir = APP.with_name(f".{APP.name}.new.{safe_tag}")
    old_dir = APP.with_name(f".{APP.name}.old.{safe_tag}")
    shutil.rmtree(stage_dir, ignore_errors=True)
    shutil.rmtree(old_dir, ignore_errors=True)

    # Phase 1: stage complete copy beside APP without touching APP at all.
    try:
        stage_dir.mkdir(parents=True, exist_ok=False)
        expected_names: list[str] = []
        for p in sorted(src_dir.iterdir(), key=lambda x: x.name):
            if p.name in KEEP_OUT:
                continue
            _copy_entry_nosymlink(p, stage_dir / p.name)
            expected_names.append(p.name)
        for name in expected_names:
            if not (stage_dir / name).exists():
                raise RuntimeError(f"staged release missing expected entry: {name}")
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    # Phase 2: fast same-FS cutover preserving KEEP_OUT in place (safe for Docker bind-mounts) with rollback on error.
    old_names = sorted(p.name for p in _code_files())
    new_names = sorted(p.name for p in stage_dir.iterdir())
    moved_out: list[str] = []
    moved_in: list[str] = []
    try:
        old_dir.mkdir(parents=True, exist_ok=False)
        for name in old_names:
            os.rename(APP / name, old_dir / name)
            moved_out.append(name)
        for name in new_names:
            os.rename(stage_dir / name, APP / name)
            moved_in.append(name)
    except BaseException:
        for name in reversed(moved_in):
            try:
                os.rename(APP / name, stage_dir / name)
            except OSError as rb_err:
                log.error("rollback failed moving %s back to stage: %s", name, rb_err)
        for name in reversed(moved_out):
            try:
                os.rename(old_dir / name, APP / name)
            except OSError as rb_err:
                log.error("rollback failed restoring %s to APP: %s", name, rb_err)
        shutil.rmtree(stage_dir, ignore_errors=True)
        shutil.rmtree(old_dir, ignore_errors=True)
        raise

    shutil.rmtree(stage_dir, ignore_errors=True)
    shutil.rmtree(old_dir, ignore_errors=True)


def backup() -> None:
    """A copy of the install's code, models and seed (not its state) beside it."""
    tmp_prev = PREV.with_name(f".{PREV.name}.tmp.{os.getpid()}")
    old_prev = PREV.with_name(f".{PREV.name}.old.{os.getpid()}")
    shutil.rmtree(tmp_prev, ignore_errors=True)
    shutil.rmtree(old_prev, ignore_errors=True)
    try:
        tmp_prev.mkdir(parents=True, exist_ok=False)
        for p in _code_files():
            (shutil.copytree if p.is_dir() else shutil.copy2)(p, tmp_prev / p.name)
        if PREV.exists():
            os.rename(PREV, old_prev)
        os.rename(tmp_prev, PREV)
    except BaseException:
        if old_prev.exists() and not PREV.exists():
            try:
                os.rename(old_prev, PREV)
            except OSError:
                pass
        shutil.rmtree(tmp_prev, ignore_errors=True)
        shutil.rmtree(old_prev, ignore_errors=True)
        raise
    shutil.rmtree(old_prev, ignore_errors=True)


def restore() -> None:
    _swap_tree_from(PREV, tag=f"restore-{os.getpid()}")


def keep_only(d: Path, *, also_keep: set[Path] | None = None) -> None:
    """The installed release's verified copy stays on the data volume, older ones go: a recreated container reinstalls
    from it (fly_update.fetch re-verifies a matching copy and reuses it, so only the small signed manifest is fetched)."""
    keep = {d} | (also_keep or set())
    for p in d.parent.iterdir():
        if p not in keep:
            shutil.rmtree(p, ignore_errors=True)


def install_tree(d: Path) -> None:
    """Replace the code, models and seed with exactly the verified release (the install's state is kept)."""
    _swap_tree_from(d, tag=f"{d.name}-{os.getpid()}")


def status_path() -> Path:
    return STATUS_FILE if STATUS_FILE is not None else (APP / "data" / "autoupdate_status.json")


def _file_sha256(p: Path) -> str | None:
    try:
        if not p.is_file():
            return None
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def infra_manifest(root: Path | None = None) -> dict:
    """Digest of Docker build/compose/entrypoint files that an in-container self-update cannot rebuild or reload."""
    base = Path(root) if root is not None else APP
    files = {rel: _file_sha256(base / rel) for rel in sorted(INFRA_DIGEST_FILES)}
    payload = "".join(f"{rel}:{h or '-'}\n" for rel, h in files.items()).encode("utf-8")
    return {"schema": 1, "digest": hashlib.sha256(payload).hexdigest(), "files": files}


def write_image_infra_manifest(root: Path | None = None, out_path: Path | None = None) -> Path:
    """Write the image's build-time infra manifest (called by Dockerfile)."""
    dst = Path(out_path) if out_path is not None else IMAGE_INFRA_FILE
    dst.parent.mkdir(parents=True, exist_ok=True)
    data = infra_manifest(root)
    dst.write_text(json.dumps(data, sort_keys=True) + "\n", encoding="utf-8")
    return dst


def read_image_infra_manifest(path: Path | None = None) -> dict | None:
    p = Path(path) if path is not None else IMAGE_INFRA_FILE
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("files"), dict):
            return data
    except (FileNotFoundError, ValueError, OSError):
        pass
    return None


def compare_infra(root: Path | None = None, image_manifest_path: Path | None = None) -> dict:
    """Compare the running tree's infra files against the digest stamped into the container image at build time."""
    built = read_image_infra_manifest(image_manifest_path)
    if built is None:
        return {"known": False, "changed": False, "changed_files": [], "rebuild_files": [], "restart_files": [], "action": None}
    current_man = infra_manifest(root)
    built_files = built.get("files") or {}
    cur_files = current_man["files"]
    changed = sorted(rel for rel in INFRA_DIGEST_FILES if built_files.get(rel) != cur_files.get(rel))
    rebuild_files = [rel for rel in changed if rel in INFRA_REBUILD_FILES]
    restart_files = [rel for rel in changed if rel in INFRA_RESTART_FILES]
    action = "rebuild" if rebuild_files else ("recreate" if restart_files else None)
    return {
        "known": True,
        "changed": bool(changed),
        "image_digest": built.get("digest"),
        "tree_digest": current_man["digest"],
        "changed_files": changed,
        "rebuild_files": rebuild_files,
        "restart_files": restart_files,
        "action": action,
    }


def _tree_release_info(app_dir: Path | None = None) -> dict:
    base = Path(app_dir) if app_dir is not None else APP
    rel_file = base / "release.json"
    try:
        raw = rel_file.read_bytes()
        parsed = json.loads(raw.decode("utf-8"))
        seq = int(parsed["seq"]) if isinstance(parsed.get("seq"), int) else None
        commit = str(parsed.get("git_commit") or parsed.get("commit") or "") or None
        return {"seq": seq, "commit": commit, "manifest_sha256": hashlib.sha256(raw).hexdigest()}
    except (FileNotFoundError, ValueError, OSError):
        return {"seq": None, "commit": None, "manifest_sha256": None}


def _read_status_file(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, ValueError, OSError):
        return {}


def _auto_update_enabled() -> bool:
    v = os.environ.get("AUTO_UPDATE", "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def _signers_present(app_dir: Path | None = None) -> bool:
    return signers(app_dir) is not None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_status(state: str, message: str = "", **extra) -> None:
    """Atomically write ``data/autoupdate_status.json`` so the console API, doctor, and tray launcher agree on state."""
    target = status_path()
    if STATUS_FILE is None and APP == Path("/app") and not APP.exists():
        return
    try:
        rec = installed_release()
        tree = _tree_release_info(APP)
        infra = compare_infra(APP, IMAGE_INFRA_FILE)
        payload = {
            "schema": 1,
            "state": state,
            "message": message,
            "updated_at": _now_iso(),
            "installed_seq": int(rec.get("seq") or tree.get("seq") or 0),
            "installed_sha": installed(),
            "tree_seq": tree.get("seq"),
            "tree_commit": tree.get("commit"),
            "tree_lags": tree_lags(),
            "infra_changed": infra["changed"],
            "changed_files": infra["changed_files"],
            "action": extra.pop("action", infra["action"]),
            "auto_update": _auto_update_enabled(),
            "signers_present": _signers_present(APP),
            "bad_revisions": sorted(bad()),
            "repo": REPO,
        }
        payload.update(extra)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".autoupdate_status.", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp_name, 0o644)
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
    except OSError as e:
        log.warning("could not write autoupdate status file %s: %s", target, e)


def fetch_upstream_release(repo: str = REPO, timeout_s: float = 8.0) -> dict | None:
    """Fetch ``release.json`` from Hugging Face main branch (read-only metadata check; never installs anything)."""
    url = f"https://huggingface.co/{repo}/resolve/main/release.json"
    req = urllib.request.Request(url, headers={"User-Agent": "fly-updater-status/1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            if r.status != 200:
                return None
            parsed = json.loads(r.read().decode("utf-8"))
        if not isinstance(parsed, dict) or not isinstance(parsed.get("seq"), int):
            return None
        return {
            "seq": int(parsed["seq"]),
            "git_commit": str(parsed.get("git_commit") or parsed.get("commit") or "") or None,
            "created_at": str(parsed.get("created_at") or "") or None,
        }
    except Exception:
        return None


def _infra_message(infra: dict) -> str:
    files = ", ".join(infra["changed_files"])
    if infra["action"] == "rebuild":
        return f"Update changed Docker build/compose files ({files}). Rebuild & Restart to apply."
    return f"Update changed container startup script ({files}). Restart / Recreate to apply."


def _is_recent_iso(ts: str | None, max_age_s: float = UPDATING_STALE_S) -> bool:
    if not ts:
        return False
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - dt).total_seconds() <= max_age_s
    except ValueError:
        return False


def update_status(
    check_remote: bool = False,
    app_dir: Path | None = None,
    image_infra_file: Path | None = None,
    auto_update: bool | None = None,
    repo: str | None = None,
    timeout_s: float = 8.0,
) -> dict:
    """Authoritative update status combining persisted updater state, release metadata, image infra digest, and optional HF check."""
    base = Path(app_dir) if app_dir is not None else APP
    if app_dir is None:
        rel_path, rev_path, bad_path, st_path = RELEASE_FILE, REV_FILE, BAD_FILE, status_path()
        img_path = image_infra_file if image_infra_file is not None else IMAGE_INFRA_FILE
    else:
        rel_path = base / "data" / "hf_release.json"
        rev_path = base / "data" / "hf_revision"
        bad_path = base / "data" / "hf_bad_revisions"
        st_path = base / "data" / "autoupdate_status.json"
        img_path = image_infra_file

    try:
        rec = json.loads(rel_path.read_text(encoding="utf-8"))
        if not isinstance(rec, dict):
            rec = {"seq": 0}
    except (FileNotFoundError, ValueError, OSError):
        rec = {"seq": 0}
    try:
        inst_sha = rev_path.read_text(encoding="utf-8").strip() or None
    except (FileNotFoundError, OSError):
        inst_sha = None
    try:
        bad_revs = sorted({s for s in bad_path.read_text(encoding="utf-8").split() if s})
    except (FileNotFoundError, OSError):
        bad_revs = []

    saved = _read_status_file(st_path)
    tree = _tree_release_info(base)
    want_manifest = rec.get("manifest_sha256")
    lags = bool(want_manifest) and tree.get("manifest_sha256") != want_manifest
    installed_seq = int(rec.get("seq") or tree.get("seq") or 0)
    au_enabled = _auto_update_enabled() if auto_update is None else bool(auto_update)
    has_signers = _signers_present(base)
    use_repo = repo or saved.get("repo") or REPO
    infra = compare_infra(base, img_path) if img_path is not None else {
        "known": False, "changed": bool(saved.get("infra_changed")), "changed_files": list(saved.get("changed_files") or []),
        "rebuild_files": [], "restart_files": [], "action": saved.get("action") if saved.get("infra_changed") else None,
    }
    remote = fetch_upstream_release(use_repo, timeout_s=timeout_s) if check_remote else None
    upstream_seq = remote["seq"] if remote else saved.get("upstream_seq")
    if isinstance(upstream_seq, bool) or not isinstance(upstream_seq, int):
        upstream_seq = None
    upstream_commit = (remote.get("git_commit") if remote else saved.get("upstream_commit")) or None
    upstream_sha = saved.get("upstream_sha") or None

    saved_state = saved.get("state")
    action = None
    if infra["changed"]:
        state = "restart_required"
        action = infra["action"] or "rebuild"
        msg = _infra_message({"changed_files": infra["changed_files"] or ["docker files"], "action": action})
    elif lags:
        state = "restart_required"
        action = "recreate"
        msg = f"Container code lags recorded release {installed_seq}. Restart / Recreate the trader to apply it."
    elif saved_state == "updating" and _is_recent_iso(saved.get("updated_at")):
        state = "updating"
        msg = saved.get("message") or "Installing a signed update..."
    elif upstream_seq is not None and upstream_seq > installed_seq:
        state = "update_available"
        if not au_enabled:
            action = "rebuild"
            msg = f"Release {upstream_seq} is available (installed: {installed_seq}). Auto-update is off — rebuild/update to install."
        elif not has_signers:
            action = "rebuild"
            msg = f"Release {upstream_seq} is available (installed: {installed_seq}), but release/allowed_signers has no keys."
        else:
            action = "restart"
            msg = f"Release {upstream_seq} is available (installed: {installed_seq}). Auto-update installs hourly; restart to apply sooner."
    elif saved_state == "update_failed" and int(saved.get("failed_for_seq") or 0) >= installed_seq:
        state = "update_failed"
        action = "rebuild"
        msg = saved.get("message") or "The last automatic update failed and was rolled back."
    elif not au_enabled:
        state = "disabled"
        msg = "Automatic updates are disabled (AUTO_UPDATE=0)."
    elif not has_signers:
        state = "disabled"
        msg = "Automatic updates are off: release/allowed_signers has no trusted keys."
    else:
        state = "up_to_date"
        msg = f"Up to date (release {installed_seq})." if installed_seq else "Up to date."

    return {
        "state": state,
        "message": msg,
        "action": action,
        "restart_required": state == "restart_required",
        "installed_seq": installed_seq,
        "installed_sha": inst_sha,
        "tree_seq": tree.get("seq"),
        "tree_commit": tree.get("commit"),
        "upstream_seq": upstream_seq,
        "upstream_commit": upstream_commit,
        "upstream_sha": upstream_sha,
        "tree_lags": lags,
        "infra_changed": bool(infra["changed"]),
        "changed_files": list(infra["changed_files"]),
        "auto_update": au_enabled,
        "signers_present": has_signers,
        "bad_revisions": bad_revs,
        "checked_at": _now_iso() if check_remote else saved.get("checked_at") or saved.get("updated_at"),
        "updated_at": saved.get("updated_at"),
        "last_error": saved.get("last_error"),
        "repo": use_repo,
    }


def _write_settled_status(upstream_sha: str | None = None, upstream_seq: int | None = None) -> None:
    infra = compare_infra(APP, IMAGE_INFRA_FILE)
    rec = installed_release()
    inst_seq = int(rec.get("seq") or 0)
    extra = {"checked_at": _now_iso(), "upstream_sha": upstream_sha, "upstream_seq": upstream_seq}
    if infra["changed"]:
        write_status("restart_required", _infra_message(infra), action=infra["action"], **extra)
    elif tree_lags():
        write_status("restart_required", f"Container code lags recorded release {inst_seq}. Restart / Recreate the trader to apply it.", action="recreate", **extra)
    elif not _auto_update_enabled():
        write_status("disabled", "Automatic updates are disabled (AUTO_UPDATE=0).", **extra)
    elif signers() is None:
        write_status("disabled", "Automatic updates are off: release/allowed_signers has no trusted keys.", **extra)
    else:
        write_status("up_to_date", f"Up to date (release {inst_seq})." if inst_seq else "Up to date.", **extra)


def _restart_safety_block() -> str | None:
    """Return a deferral reason if restarting the console right now would interrupt an exit or in-flight order."""
    try:
        from . import safety_check
        chk = safety_check.positions_near_exit()
    except Exception as e:
        return f"position safety check failed ({type(e).__name__}: {e})"
    if isinstance(chk, dict):
        if chk.get("unknown_state"):
            return f"position state unknown ({chk.get('error') or 'database check failed'})"
        unsafe_live = chk.get("unsafe_live") or []
        in_flight = chk.get("in_flight") or []
        if unsafe_live or in_flight or (not chk.get("safe", True)):
            reasons = []
            if unsafe_live:
                reasons.append(f"{len(unsafe_live)} open live position(s) within {chk.get('window_min', 60)} min of exit")
            if in_flight:
                reasons.append(f"{len(in_flight)} in-flight order/tx scope(s)")
            return "; ".join(reasons) or "open position near exit or in-flight order active"
        return None
    if chk:
        return f"{len(chk)} open position(s) within 60 min of exit"
    return None


def _reexec_self() -> None:
    """Replace the current updater process (PID 1) with the newly installed ``fly_trader.ops.autoupdate``."""
    os.execv(sys.executable, [sys.executable, "-m", "fly_trader.ops.autoupdate"])


def _persist_verified_signers(d: Path, raw: bytes) -> str | None:
    """Atomically persist verified ``release/allowed_signers`` to ``data/hf_trusted_signers`` and return its sha256."""
    src = d / "release" / "allowed_signers"
    if src.is_symlink() or not src.is_file():
        return None
    try:
        data = src.read_bytes()
    except OSError:
        return None
    if not data or len(data) > 64 * 1024:
        return None
    try:
        lines = [l for l in data.decode("utf-8").splitlines() if l.strip() and not l.lstrip().startswith("#")]
    except UnicodeDecodeError:
        return None
    if not lines:
        return None
    got_sha = hashlib.sha256(data).hexdigest()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            want_sha = next(
                (f.get("sha256") for f in (parsed.get("files") or ())
                 if isinstance(f, dict) and f.get("path") == "release/allowed_signers" and isinstance(f.get("sha256"), str)),
                None,
            )
            if want_sha is not None and got_sha != want_sha:
                log.warning("refusing to persist release/allowed_signers: sha256 mismatch against manifest")
                return None
    except (ValueError, TypeError):
        pass
    _atomic_write_bytes(_trusted_signers_path(), data)
    return got_sha


def _apply_verified(sha: str | None, seq: int, d: Path, raw: bytes, who: str, proc: subprocess.Popen | None,
                    record_rev: bool = True) -> subprocess.Popen | None:
    label = sha[:12] if sha else f"cached-{seq}"
    if proc is not None:
        block = _restart_safety_block()
        if block is not None:
            log.info("deferring update to release %s (%s): %s; will retry on next poll", seq, label, block)
            pend = load_pending()
            if pend and pend.get("sha") == sha:
                pend["deferred_until"] = time.time() + min(INTERVAL_S, 300.0)
                save_pending(pend)
            write_status("update_available", f"Release {seq} verified; deferred ({block}).", upstream_sha=sha, upstream_seq=seq)
            return proc
    log.info("release %s (%s), signed by %s: updating", seq, label, who)
    write_status("updating", f"Installing signed release {seq} ({label})...", upstream_sha=sha, upstream_seq=seq)
    self_file = APP / "fly_trader" / "ops" / "autoupdate.py"
    pre_self_sha = _file_sha256(self_file)
    stop_console(proc); backup()
    transient_err = False
    try:
        install_tree(d)
        try:
            reinstall()
        except (TransientInstallError, TimeoutError, ConnectionError, subprocess.TimeoutExpired) as te:
            transient_err = True
            raise te
        bootstrap()
        p = start_console()
        if healthy():
            if record_rev and sha:
                record(sha)
            msha = hashlib.sha256(raw).hexdigest()
            rel_meta: dict = {"seq": seq, "manifest_sha256": msha}
            try:
                parsed = json.loads(raw)
                ca = parsed.get("created_at") if isinstance(parsed, dict) else None
                if isinstance(ca, int) and not isinstance(ca, bool) and ca >= 0:
                    rel_meta["created_at"] = ca
            except (ValueError, TypeError):
                pass
            # Persist verified signers atomically BEFORE updating hf_release.json so a crash cannot mismatch hash.
            signers_sha = _persist_verified_signers(d, raw)
            if signers_sha is not None:
                rel_meta["signers_sha256"] = signers_sha
            _atomic_write_text(RELEASE_FILE, json.dumps(rel_meta, sort_keys=True) + "\n")
            pend = load_pending()
            also_keep: set[Path] = set()
            if not pend or pend.get("manifest_sha256") == msha or int(pend.get("seq") or 0) <= seq:
                clear_pending()
            else:
                p_seq = pend.get("seq")
                p_msha = pend.get("manifest_sha256")
                if isinstance(p_seq, int) and isinstance(p_msha, str) and len(p_msha) >= 12:
                    also_keep.add(d.parent / f"{p_seq}-{p_msha[:12]}")
            keep_only(d, also_keep=also_keep)
            log.info("updated to release %s", seq)
            _write_settled_status(upstream_sha=sha, upstream_seq=seq)
            post_self_sha = _file_sha256(self_file)
            if pre_self_sha is not None and post_self_sha is not None and post_self_sha != pre_self_sha:
                log.info(
                    "fly_trader/ops/autoupdate.py changed (%s -> %s); stopping console and re-execing updater",
                    pre_self_sha[:12],
                    post_self_sha[:12],
                )
                stop_console(p)
                _reexec_self()
            return p
        log.error("the new console did not answer within %.0fs", HEALTH_WAIT_S); stop_console(p)
        last_err = f"new console did not answer within {HEALTH_WAIT_S:.0f}s"
    except Exception as e:
        log.exception("update to %s failed", label)
        last_err = f"{type(e).__name__}"
    if transient_err:
        pend = load_pending()
        if pend and pend.get("sha") == sha:
            pend["deferred_until"] = time.time() + min(INTERVAL_S, 300.0)
            save_pending(pend)
        log.warning("transient reinstall error for %s; restoring previous install and will retry later", label)
    else:
        if sha:
            mark_bad(sha)
        clear_pending()
        log.error("restoring the previous install; %s will not be tried again", label)
    restore()
    if proc is None and tree_lags():
        # Boot-time update of a lagging recreated container failed: let boot() fall through to _install_cached_release()
        # instead of stranding the container on the stale image checkout.
        write_status(
            "update_failed",
            f"Update to release {seq} failed ({last_err}); falling back to verified cached release.",
            failed_for_seq=int(installed_release().get("seq") or 0),
            upstream_sha=sha,
            upstream_seq=seq,
            last_error=last_err[:300],
        )
        return None
    try:
        _reinstall_rollback()
    except Exception as rb_err:
        log.warning("rollback reinstall failed (continuing with existing environment): %s", rb_err)
    bootstrap()
    p = start_console()
    msg_suffix = "will retry later." if transient_err else "rolled back to previous install."
    write_status("update_failed", f"Update to release {seq} failed ({last_err}); {msg_suffix}", failed_for_seq=int(installed_release().get("seq") or 0), upstream_sha=sha, upstream_seq=seq, last_error=last_err[:300])
    return p


def update(sha: str, proc: subprocess.Popen | None, now: float | None = None, fetch_release_fn=None) -> subprocess.Popen | None:
    """Verify, optionally hold for ``CODE_DELAY_S``, stop, replace, reinstall, bootstrap, start; on failure restore."""
    now = time.time() if now is None else now
    pend = load_pending()
    if CODE_DELAY_S > 0 and pend.get("sha") == sha and now < float(pend.get("due_at") or 0):
        return proc
    try:
        m, d, raw, who = fetch_verified(sha, fetch_release_fn=fetch_release_fn) if fetch_release_fn is not None else fetch_verified(sha)
    except Refused as e:
        log.error("Hugging Face %s @ %s refused: %s", REPO, sha[:12], e)
        if pend.get("sha") == sha:
            clear_pending()
        mark_bad(sha)
        write_status("update_failed", f"Update {sha[:12]} refused: {e}", failed_for_seq=int(installed_release().get("seq") or 0), upstream_sha=sha, last_error=str(e)[:300])
        return proc
    except Exception as e:
        log.exception("could not fetch %s; will retry", sha[:12])
        if pend.get("sha") == sha:
            pend["deferred_until"] = now + min(INTERVAL_S, 300.0)
            save_pending(pend)
        write_status("update_failed", f"Could not fetch update {sha[:12]}: {type(e).__name__}. Will retry.", failed_for_seq=int(installed_release().get("seq") or 0), upstream_sha=sha, last_error=f"{type(e).__name__}"[:300])
        return proc
    seq = int(m["seq"])
    msha = hashlib.sha256(raw).hexdigest()
    rec = installed_release()
    reinstalling_same = seq == int(rec.get("seq") or 0) and msha == rec.get("manifest_sha256") and tree_lags()
    if CODE_DELAY_S > 0 and not reinstalling_same:
        if pend.get("manifest_sha256") != msha:
            due_at = now + CODE_DELAY_S
            save_pending({"sha": sha, "seq": seq, "manifest_sha256": msha, "first_seen": now, "due_at": due_at})
            log.info("release %s verified; holding for %.0fs until %s", seq, CODE_DELAY_S,
                     datetime.fromtimestamp(due_at, timezone.utc).isoformat(timespec="seconds"))
            write_status("update_available", f"Release {seq} verified; held for {CODE_DELAY_S:.0f}s before applying.",
                         upstream_sha=sha, upstream_seq=seq, due_at=due_at)
            return proc
        if now < float(pend.get("due_at") or 0):
            return proc
    return _apply_verified(sha, seq, d, raw, who, proc, record_rev=True)


def _install_cached_release() -> subprocess.Popen | None:
    """Offline boot fallback: verify and install the recorded release retained in ``STAGE/releases``."""
    rec = installed_release()
    want_seq = int(rec.get("seq") or 0)
    want_msha = rec.get("manifest_sha256")
    if not want_seq or not isinstance(want_msha, str) or not re.fullmatch(r"[0-9a-f]{64}", want_msha):
        return None
    try:
        floor_seq, floor_created_at = min_release_floor()
    except Refused as e:
        log.warning("offline boot fallback skipped: %s", e)
        return None
    if floor_seq > 0 and want_seq < floor_seq:
        log.warning("offline boot fallback skipped: recorded release %s is below minimum floor %s", want_seq, floor_seq)
        return None
    keys = signers()
    if keys is None:
        log.warning("offline boot fallback skipped: no release keys in release/allowed_signers")
        return None
    releases_root = STAGE / "releases"
    if not releases_root.is_dir():
        return None
    candidates: list[Path] = []
    for name in (f"{want_seq}-{want_msha[:12]}", str(want_seq)):
        p = releases_root / name
        if p.exists():
            candidates.append(p)
    for p in sorted(releases_root.iterdir()):
        if p not in candidates:
            candidates.append(p)
    fu = _verifier()
    c = {"repo": REPO, "allowed_signers": str(keys), "principals": PRINCIPALS, "namespace": NAMESPACE, "root": str(STAGE)}
    for d in candidates:
        if d.is_symlink() or not d.is_dir():
            continue
        mf, sf = d / "release.json", d / "release.json.sig"
        if not mf.is_file() or not sf.is_file() or mf.is_symlink() or sf.is_symlink():
            continue
        try:
            raw, sig = mf.read_bytes(), sf.read_bytes()
            if hashlib.sha256(raw).hexdigest() != want_msha:
                continue
            who = fu.verify_signature(c, raw, sig)
            m = json.loads(raw)
            if int(m["seq"]) != want_seq:
                continue
            fu.check_manifest(m)
            if floor_created_at is not None:
                if hasattr(fu, "check_created_at_monotonic"):
                    fu.check_created_at_monotonic(m, floor_created_at)
                else:
                    cur_ca = m.get("created_at")
                    if not isinstance(cur_ca, int) or isinstance(cur_ca, bool) or cur_ca < floor_created_at:
                        raise Refused(f"cached release created_at {cur_ca} is older than floor {floor_created_at}")
            if hasattr(fu, "check_signers_rotation"):
                fu.check_signers_rotation(m, who, keys, release_dir=d)
            else:
                _check_signers_rotation_local(m, who, keys, release_dir=d)
            fu.verify_dir(d, m)
        except (SystemExit, Refused, OSError, ValueError, KeyError) as e:
            log.warning("cached release %s failed verification: %s", d.name, e)
            continue
        log.info("offline boot: reinstalling verified cached release %s from %s", want_seq, d)
        return _apply_verified(installed(), want_seq, d, raw, who, None, record_rev=False)
    log.warning("offline boot: no verified cached copy of release %s found in %s", want_seq, releases_root)
    return None


def boot() -> subprocess.Popen:
    """Bootstrap and start the console. A tree that lags the recorded release gets that release (or a newer signed one)
    installed first, so the console starts once, on the release, not on the image's checkout."""
    if tree_lags():
        log.warning("this tree is not release %s, which the data volume records (a recreated container): installing it again",
                    installed_release().get("seq"))
        head = head_sha()
        bad_set = bad()
        pend = load_pending()
        now = time.time()
        pend_due = bool(pend.get("sha") == head and now >= float(pend.get("due_at") or 0))
        hold_head = CODE_DELAY_S > 0 and head is not None and head != installed() and not pend_due
        if wants_update(head, None, bad_set) and not hold_head:
            p = update(head, None)
            if p is not None:
                return p
        if tree_lags():
            p = _install_cached_release()
            if p is not None:
                return p
    bootstrap()
    p = start_console()
    _write_settled_status()
    return p


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if "--record-disabled" in args:
        infra = compare_infra(APP, IMAGE_INFRA_FILE)
        if infra["changed"]:
            write_status("restart_required", _infra_message(infra), action=infra["action"], checked_at=_now_iso())
        else:
            write_status("disabled", "Automatic updates are disabled (AUTO_UPDATE=0).", checked_at=_now_iso())
        return
    if "--status" in args:
        print(json.dumps(update_status(check_remote="--check-remote" in args), indent=2))
        return
    proc = boot()
    if signers() is None:
        log.warning("release/allowed_signers holds no release key: automatic updates are off until it does")
    stopping = {"now": False}

    def _term(signum, frame):
        stopping["now"] = True
    signal.signal(signal.SIGTERM, _term); signal.signal(signal.SIGINT, _term)
    last = 0.0                                                # a new install checks at once: it installs the newest signed release
    while not stopping["now"]:
        time.sleep(5)
        if proc is None or proc.poll() is not None:
            log.error("console exited; restarting it"); proc = start_console(); continue
        pend = load_pending()
        now = time.time()
        if CODE_DELAY_S > 0 and pend.get("sha") and now >= max(float(pend.get("due_at") or 0), float(pend.get("deferred_until") or 0)):
            proc = update(pend["sha"], proc, now=now)
            continue
        if now - last < INTERVAL_S:
            continue
        last = now; head = head_sha()
        if wants_update(head, current(), bad()):
            proc = update(head, proc, now=now)
        else:
            _write_settled_status(upstream_sha=head)
    stop_console(proc)


if __name__ == "__main__":
    main()
