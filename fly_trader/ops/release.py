"""Installing a release's models into a running install.

A release directory holds ``models/`` (policies, selectors, connectome, wallet_skill) and ``seed/release_seed.json``
(written by tools/make_seed.py): the brain_snapshots rows WITHOUT ids, the replay verdict, the pinned selector (by
sha256) and the skill table's name. The self-updater has already verified the signature and every file's hash.

``apply-release`` copies the files into DATA_DIR, reuses a brain_snapshots row with the same (kind, sha256) or inserts a
new one (never the source's id: this install's own hourly ``fly_plastic`` rows share the sequence), upserts the verdict
and the pin, and stamps ``ui_settings['release_applied_at']``; the running engine sees the stamp within 15 s and the
fly and selector switch at once (FlyBook.maybe_reload, SelectorBook.maybe_reload). Refuses a fly that is not
deployable on this code's definitions, so a models-only release can never outrun its code.
"""
from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import re
import stat
import tempfile
import time
from pathlib import Path

from .. import config, markets
from ..db.apilog import record_event
from ..db.connection import transaction

log = logging.getLogger(__name__)
_SAFE_FILE_RE = re.compile(r"^[A-Za-z0-9._-]+\Z")


class ReleaseError(RuntimeError):
    pass


def _safe_release_filename(name: object) -> str:
    if (not isinstance(name, str) or not name or name in (".", "..") or ".." in name
            or "/" in name or "\\" in name or "\x00" in name
            or Path(name).name != name or not _SAFE_FILE_RE.match(name)):
        raise ReleaseError(f"unsafe release snapshot filename: {name!r}")
    return name


def _open_nofollow_ro(p: Path, label: str = "file") -> int:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(p), flags)
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise ReleaseError(f"{label} must not be a symlink: {p}") from e
        raise ReleaseError(f"cannot open {label} {p}: {e}") from e
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ReleaseError(f"{label} must be a regular file: {p}")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _reject_symlinks_under(base: Path, target: Path, label: str) -> None:
    """Reject if ``base`` itself or any component from ``base`` down to ``target`` is a symlink."""
    if base.is_symlink():
        raise ReleaseError(f"{label} root must not be a symlink: {base}")
    try:
        rel = target.relative_to(base)
    except ValueError as e:
        raise ReleaseError(f"{label} escapes base directory: {target}") from e
    cur = base
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ReleaseError(f"{label} must not contain symlink component: {cur}")


def _sha256(p: Path, label: str = "file") -> str:
    h = hashlib.sha256()
    fd = _open_nofollow_ro(p, label=label)
    with os.fdopen(fd, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_copy_nofollow(src: Path, dst: Path, *, src_base: Path, dst_base: Path, label: str) -> None:
    """Copy regular file ``src`` -> ``dst`` refusing any symlink component and committing atomically via ``os.replace``."""
    _safe_release_filename(src.name)
    _safe_release_filename(dst.name)
    _reject_symlinks_under(src_base, src, f"{label} source")
    _reject_symlinks_under(dst_base, dst, f"{label} destination")
    if not src.resolve().is_relative_to(src_base.resolve()):
        raise ReleaseError(f"{label} source escapes {src_base}: {src.name!r}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlinks_under(dst_base, dst, f"{label} destination")
    if not dst.parent.resolve().is_relative_to(dst_base.resolve()):
        raise ReleaseError(f"{label} destination escapes {dst_base}: {dst.name!r}")

    src_fd = _open_nofollow_ro(src, label=f"{label} source")
    tmp_name: str | None = None
    try:
        src_st = os.fstat(src_fd)
        mode = (stat.S_IMODE(src_st.st_mode) & 0o666) or 0o644
        tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".part", dir=str(dst.parent))
        try:
            with os.fdopen(src_fd, "rb") as sf:
                src_fd = -1
                with os.fdopen(tmp_fd, "wb") as tf:
                    tmp_fd = -1
                    while True:
                        chunk = sf.read(1 << 20)
                        if not chunk:
                            break
                        tf.write(chunk)
                    tf.flush()
                    os.fsync(tf.fileno())
        finally:
            if tmp_fd >= 0:
                os.close(tmp_fd)
        os.chmod(tmp_name, mode)
        if dst.is_symlink():
            raise ReleaseError(f"{label} destination must not be a symlink: {dst}")
        os.replace(tmp_name, dst)
        tmp_name = None
    finally:
        if src_fd >= 0:
            os.close(src_fd)
        if tmp_name is not None and os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def stage_directory_files(
    src_dir: Path,
    dst_dir: Path,
    *,
    src_root: Path | None = None,
    dst_root: Path | None = None,
    label: str,
    skip_names: set[str] | None = None,
    skip_existing_suffixes: set[str] | None = None,
    skip_unchanged: bool = False,
) -> list[Path]:
    """Safely stage every file from ``src_dir`` into ``dst_dir`` with symlink rejection and atomic ``os.replace``."""
    s_root = src_root if src_root is not None else src_dir
    d_root = dst_root if dst_root is not None else dst_dir
    _reject_symlinks_under(s_root, src_dir, f"{label} source")
    _reject_symlinks_under(d_root, dst_dir, f"{label} destination")
    dst_dir.mkdir(parents=True, exist_ok=True)
    _reject_symlinks_under(d_root, dst_dir, f"{label} destination")
    if not src_dir.exists():
        return []
    if not src_dir.is_dir():
        raise ReleaseError(f"{label} source is not a directory: {src_dir}")
    written: list[Path] = []
    for f in sorted(src_dir.iterdir(), key=lambda p: p.name):
        if f.is_symlink():
            raise ReleaseError(f"{label} source must not be a symlink: {f.name!r}")
        if not f.is_file():
            continue
        fname = _safe_release_filename(f.name)
        if skip_names and fname in skip_names:
            continue
        dst = dst_dir / fname
        if dst.is_symlink():
            raise ReleaseError(f"{label} destination must not be a symlink: {fname!r}")
        if skip_existing_suffixes and f.suffix in skip_existing_suffixes and dst.exists():
            continue
        if skip_unchanged and dst.exists() and _sha256(dst, label=f"{label} destination") == _sha256(f, label=f"{label} source"):
            continue
        _atomic_copy_nofollow(f, dst, src_base=s_root, dst_base=d_root, label=label)
        written.append(dst)
    return written


def _set(conn, key: str, value) -> None:
    conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                 (key, json.dumps(value, default=str)))


def apply_pins(conn, seed: dict, ids: dict) -> None:
    """A release's selector pins (``ids``: snapshot sha256 -> this install's id): the shared pin (``pinned_selector_sha256``:
    what an install on older code trades), and each chain's own (``pinned_selector_by_chain``; each chain its own
    selector, 2026-11-28). When ``pinned_selector_by_chain`` is present, chains absent from it keep any existing
    per-chain pin (or receive an explicit unpinned marker ``{"id": None}`` so ``selector_session.chain_pin`` returns
    None and follows that chain's own ``latest_current`` instead of falling back to the Solana-only shared pin).
    Legacy single-selector seeds without ``pinned_selector_by_chain`` clear per-chain pins so all chains follow the shared pin."""
    from ..agent.selector_session import pin_key
    why = {"why": f"release {seed.get('seq')}", "pinned_at": time.strftime("%Y-%m-%d")}
    pin = seed.get("pinned_selector_sha256")
    if pin:
        _set(conn, pin_key(None), {"id": ids[pin], **why})
    by_chain = seed.get("pinned_selector_by_chain") or {}
    if by_chain:
        for c in markets.MARKETS:
            if by_chain.get(c):
                _set(conn, pin_key(c), {"id": ids[by_chain[c]], **why})
            else:
                k = pin_key(c)
                existing = conn.execute("SELECT 1 FROM ui_settings WHERE key = %s", (k,)).fetchone()
                if existing is None:
                    _set(conn, k, {"id": None, **why})
    else:
        for c in markets.MARKETS:
            conn.execute("DELETE FROM ui_settings WHERE key = %s", (pin_key(c),))


def remap_teacher(note: dict, new_ids: dict[int, int]) -> dict | None:
    """The fly names its teacher by the snapshot id it had where it was trained (``teacher_snapshot``); an install gives
    the shipped selector a fresh id. The note naming the teacher's id here, or None when nothing changes. Without it a
    fresh install's fly found no teacher, and its gate (agent/fly_session) had nothing to apply (2026-10-10 boot test)."""
    t = note.get("teacher_snapshot")
    if t is None or int(t) not in new_ids or new_ids[int(t)] == int(t):
        return None
    return {**note, "teacher_snapshot": new_ids[int(t)]}


def apply_release(release_dir: Path, bootstrap: bool = False) -> dict:
    """Install the release at ``release_dir``. ``bootstrap``: first boot (also writes autostart if absent)."""
    import sys
    if "fly_trader.train.selector" in sys.modules:       # FLY_VERSION folds in the skill config at import: place files first
        raise ReleaseError("apply-release must run in its own process (fly-trader apply-release), not inside the console")
    rel = Path(release_dir)
    seed = json.loads((rel / "seed" / "release_seed.json").read_text())
    if (rel / "release.json").exists():                    # the signed manifest carries the sequence number and commit
        man = json.loads((rel / "release.json").read_text())
        seed.setdefault("seq", man.get("seq")); seed.setdefault("git_commit", man.get("git_commit"))
    models = rel / "models"
    brain = config.BRAIN_DIR
    _reject_symlinks_under(rel, models, "release models")
    if brain.is_symlink():
        raise ReleaseError(f"brain directory must not be a symlink: {brain}")
    # 0. nothing in models/ may be a symlink or run code when loaded: a model release installs without a human step
    from ..train import model_io
    for f in sorted(models.rglob("*")):
        if f.is_symlink():
            raise ReleaseError(f"release model entry must not be a symlink: {f}")
        if f.is_file():
            try:
                model_io.check_file(f)
            except model_io.UnsafeModel as e:
                raise ReleaseError(str(e)) from e
    # 1. files (copy only what is missing or different; the hashes were verified by the updater, re-checked here)
    placed: dict[str, Path] = {}
    for snap in seed["snapshots"]:
        sub = "policies" if snap["kind"] == "fly_selector" else "selectors"
        fname = _safe_release_filename(snap.get("file"))
        _reject_symlinks_under(models, models / sub, f"snapshot {sub} source")
        _reject_symlinks_under(brain, brain / sub, f"snapshot {sub} destination")
        models_sub = (models / sub).resolve()
        brain_sub = (brain / sub).resolve()
        src_raw = models / sub / fname
        if src_raw.is_symlink():
            raise ReleaseError(f"snapshot source must not be a symlink: {fname!r}")
        src = src_raw.resolve()
        if not src.is_relative_to(models_sub):
            raise ReleaseError(f"snapshot source escapes {sub}/: {fname!r}")
        if _sha256(src_raw, label="snapshot source") != snap["sha256"]:
            raise ReleaseError(f"{src.name}: sha256 does not match the release seed")
        dst_raw = brain / sub / fname
        if dst_raw.is_symlink():
            raise ReleaseError(f"snapshot destination must not be a symlink: {fname!r}")
        dst = dst_raw.resolve()
        if not dst.is_relative_to(brain_sub):
            raise ReleaseError(f"snapshot destination escapes {sub}/: {fname!r}")
        dst_raw.parent.mkdir(parents=True, exist_ok=True)
        if not dst_raw.exists() or _sha256(dst_raw, label="snapshot destination") != snap["sha256"]:
            _atomic_copy_nofollow(src_raw, dst_raw, src_base=models / sub, dst_base=brain / sub, label="snapshot")
        placed[snap["sha256"]] = dst
    cdir = brain / "connectome"
    stage_directory_files(
        models / "connectome",
        cdir,
        src_root=models,
        dst_root=brain,
        label="connectome",
        skip_unchanged=True,
    )
    from ..train.mature import SKILL_DIR
    skill_root = config.DATA_DIR if SKILL_DIR.is_relative_to(config.DATA_DIR) else SKILL_DIR
    stage_directory_files(
        models / "wallet_skill",
        SKILL_DIR,
        src_root=models,
        dst_root=skill_root,
        label="wallet_skill",
        skip_names={"TABLE"},
        skip_existing_suffixes={".parquet"},
    )
    # 2. rows (imported only now: the definitions version reads the skill config just placed)
    from ..agent import handover
    from ..train import fly_selector, selector
    sel_snaps = [s for s in seed["snapshots"] if s["kind"] == "selector"]
    if not sel_snaps:
        raise ReleaseError("the release contains no selector snapshot")
    sel_sha_by_chain: dict[str, str] = {}
    for s in sel_snaps:
        meta = json.loads(s["note"]) if isinstance(s["note"], str) else (s["note"] or {})
        c = meta.get("chain") or (meta.get("data") or {}).get("chain") or "sol"
        if not selector.is_deployable(meta, chain=c):
            raise ReleaseError(f"the release's {c} selector is not deployable on this code")
        ok_ch, why_ch = selector.chain_verdict(meta, c)
        if not ok_ch:
            raise ReleaseError(f"the release's {c} selector failed chain holdout verdict: {why_ch}")
        sel_sha_by_chain[c] = s["sha256"]
    fly_snaps = [s for s in seed["snapshots"] if s["kind"] == "fly_selector"]
    fly_sha_by_chain: dict[str, str] = {}
    for s in fly_snaps:
        meta = json.loads(s["note"]) if isinstance(s["note"], str) else (s["note"] or {})
        c = meta.get("chain") or (meta.get("data") or {}).get("chain") or "sol"
        ok, why = fly_selector.deployable(meta, chain=c)
        if not ok:
            raise ReleaseError(f"the release's {c} fly is not deployable on this code: {why}")
        fly_sha_by_chain[c] = s["sha256"]
    verdicts_by_chain: dict[str, dict] = {}
    if seed.get("verdicts_by_chain"):
        verdicts_by_chain.update(seed["verdicts_by_chain"])
    elif seed.get("verdict"):
        verdicts_by_chain["sol"] = seed["verdict"]
    for c in fly_sha_by_chain:
        if c not in verdicts_by_chain:
            raise ReleaseError(f"the release ships a {c} fly without a replay verdict")
    for c, v in verdicts_by_chain.items():
        if not v.get("passed") or not selector.defs_match(v.get("data"), fly_selector.verdict_version(c)):
            raise ReleaseError(f"the release's {c} replay verdict did not pass on this code's definitions")
    ids: dict[str, int] = {}
    cleared_handovers: list[str] = []
    with transaction() as conn:
        for snap in seed["snapshots"]:
            r = conn.execute("SELECT id FROM brain_snapshots WHERE kind = %s AND sha256 = %s ORDER BY id DESC LIMIT 1",
                             (snap["kind"], snap["sha256"])).fetchone()
            if r is None:
                note = snap["note"] if isinstance(snap["note"], str) else json.dumps(snap["note"], default=str)
                r = conn.execute("INSERT INTO brain_snapshots (path, sha256, kind, note, promoted_by) VALUES (%s,%s,%s,%s,'release') RETURNING id",
                                 (str(placed[snap["sha256"]]), snap["sha256"], snap["kind"], note)).fetchone()
            ids[snap["sha256"]] = int(r["id"])
        new_ids = {int(s["source_id"]): ids[s["sha256"]] for s in seed["snapshots"] if s.get("source_id") is not None}
        for snap in seed["snapshots"]:
            if snap["kind"] != "fly_selector":
                continue
            r = conn.execute("SELECT note FROM brain_snapshots WHERE id = %s", (ids[snap["sha256"]],)).fetchone()
            note = r["note"] if isinstance(r["note"], dict) else json.loads(r["note"] or "{}")
            fixed = remap_teacher(note, new_ids)
            if fixed is not None:
                conn.execute("UPDATE brain_snapshots SET note = %s WHERE id = %s", (json.dumps(fixed, default=str), ids[snap["sha256"]]))
        for c, v in verdicts_by_chain.items():
            _set(conn, markets.for_chain(c).replay_key, v)
        # For chains shipping selector-in-seat without a passing fly, drop stale replay verdicts and clear any stale
        # handover from a retired fly so the newly shipped selector holds the live seat cleanly.
        for c in sel_sha_by_chain:
            if c not in verdicts_by_chain:
                conn.execute("DELETE FROM ui_settings WHERE key = %s", (markets.for_chain(c).replay_key,))
            if c not in fly_sha_by_chain and handover.state(conn, c) is not None:
                handover.clear(conn, c)
                cleared_handovers.append(c)
        apply_pins(conn, seed, ids)
        if bootstrap and seed.get("autostart"):
            conn.execute("INSERT INTO ui_settings (key, value) VALUES ('autostart', %s) ON CONFLICT (key) DO NOTHING", (json.dumps(seed["autostart"]),))
        for a in seed.get("rh_assets") or []:          # Robinhood Chain reference rows (tools/make_seed.py); an existing row is kept
            conn.execute("INSERT INTO rh_assets (asset, symbol, class, decimals, approved, graduation_threshold_raw, ref_pool, ref_kind, ref_quote, "
                         "ref_fee_bps, trading_hours, note, ref_path) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (asset) DO NOTHING",
                         (str(a["asset"]).lower(), a.get("symbol"), a["class"], int(a["decimals"]), bool(a.get("approved", True)),
                          a.get("graduation_threshold_raw"), a.get("ref_pool"), a.get("ref_kind"), a.get("ref_quote"), a.get("ref_fee_bps"),
                          None if a.get("trading_hours") is None else json.dumps(a["trading_hours"]), a.get("note"),
                          None if a.get("ref_path") is None else json.dumps(a["ref_path"])))
        sel_ids = {c: ids[sha] for c, sha in sel_sha_by_chain.items() if sha in ids}
        flies_ids = {c: ids[sha] for c, sha in fly_sha_by_chain.items() if sha in ids}
        _set(conn, "release", {"seq": seed.get("seq"), "git_commit": seed.get("git_commit"), "applied_at": int(time.time()),
                               "selector": sel_ids.get("sol") or next(iter(sel_ids.values()), None), "selectors": sel_ids,
                               "fly": flies_ids.get("sol") or next(iter(flies_ids.values()), None), "flies": flies_ids})
        _set(conn, "release_applied_at", int(time.time()))
    record_event("info", "release", f"release {seed.get('seq')} applied", {"ids": ids, "cleared_handovers": cleared_handovers})
    return {"seq": seed.get("seq"), "snapshots": ids}


def ready_for_restart(within_min: int = 60, conn=None) -> tuple[bool, str]:
    """Safe to recreate the container: delegates to ``safety_check.positions_near_exit(workers=None)``."""
    from . import safety_check
    chk = safety_check.positions_near_exit(workers=None, within_min=within_min, conn=conn)
    if chk.get("unknown_state"):
        return False, f"busy: unknown state ({chk.get('error') or 'database check failed'})"
    if chk.get("safe"):
        return True, "ready"
    reasons: list[str] = []
    unsafe_live = chk.get("unsafe_live") or []
    in_flight = chk.get("in_flight") or []
    if unsafe_live:
        reasons.append(f"{len(unsafe_live)} live position(s) within {chk.get('window_min', within_min)}m of exit")
    if in_flight:
        summary = ", ".join(f"{x.get('kind')}={x.get('count')}" for x in in_flight)
        reasons.append(f"in-flight ({summary})")
    return False, "busy: " + ("; ".join(reasons) if reasons else "unsafe to restart")


def health() -> tuple[bool, str]:
    """For the container HEALTHCHECK and the updater: the database answers and the console's workers heartbeat."""
    try:
        with transaction() as conn:
            r = conn.execute("SELECT max(ts) AS t FROM events WHERE ts > now() - interval '15 minutes'").fetchone()
            w = conn.execute("SELECT count(*) AS n FROM processes WHERE stopped_at IS NULL AND cmd[1] = 'thread'").fetchone()["n"]
    except Exception as e:
        return False, f"database: {type(e).__name__}"
    if not w:
        return False, "no worker threads running"
    return True, f"{w} worker threads; last event {r['t']}"
