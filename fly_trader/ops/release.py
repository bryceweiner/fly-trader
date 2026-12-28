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

import hashlib
import json
import logging
import re
import shutil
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


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _set(conn, key: str, value) -> None:
    conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                 (key, json.dumps(value, default=str)))


def apply_pins(conn, seed: dict, ids: dict) -> None:
    """A release's selector pins (``ids``: snapshot sha256 -> this install's id): the shared pin (``pinned_selector_sha256``:
    what an install on older code trades on both chains), and each chain's own (``pinned_selector_by_chain``; each chain
    its own selector, 2026-11-28). A chain the release does not name loses any pin of its own and follows the shared one."""
    from ..agent.selector_session import pin_key
    why = {"why": f"release {seed.get('seq')}", "pinned_at": time.strftime("%Y-%m-%d")}
    pin = seed.get("pinned_selector_sha256")
    if pin:
        _set(conn, pin_key(None), {"id": ids[pin], **why})
    by_chain = seed.get("pinned_selector_by_chain") or {}
    for c in markets.MARKETS:
        if by_chain.get(c):
            _set(conn, pin_key(c), {"id": ids[by_chain[c]], **why})
        else:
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
    # 0. nothing in models/ may run code when loaded: a model release installs without a human step
    from ..train import model_io
    for f in sorted(models.rglob("*")):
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
        models_sub = (models / sub).resolve()
        brain_sub = (brain / sub).resolve()
        src_raw = models / sub / fname
        if src_raw.is_symlink():
            raise ReleaseError(f"snapshot source must not be a symlink: {fname!r}")
        src = src_raw.resolve()
        if not src.is_relative_to(models_sub):
            raise ReleaseError(f"snapshot source escapes {sub}/: {fname!r}")
        if _sha256(src) != snap["sha256"]:
            raise ReleaseError(f"{src.name}: sha256 does not match the release seed")
        dst_raw = brain / sub / fname
        if dst_raw.is_symlink():
            raise ReleaseError(f"snapshot destination must not be a symlink: {fname!r}")
        dst = dst_raw.resolve()
        if not dst.is_relative_to(brain_sub):
            raise ReleaseError(f"snapshot destination escapes {sub}/: {fname!r}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or _sha256(dst) != snap["sha256"]:
            shutil.copy2(src, dst.with_suffix(dst.suffix + ".part")); dst.with_suffix(dst.suffix + ".part").replace(dst)
        placed[snap["sha256"]] = dst
    cdir = brain / "connectome"; cdir.mkdir(parents=True, exist_ok=True)
    for f in (models / "connectome").glob("*"):
        if not (cdir / f.name).exists() or _sha256(cdir / f.name) != _sha256(f):
            shutil.copy2(f, cdir / f.name)
    from ..train.mature import SKILL_DIR
    SKILL_DIR.mkdir(parents=True, exist_ok=True)
    for f in (models / "wallet_skill").glob("*"):
        if f.name == "TABLE" or (f.suffix == ".parquet" and (SKILL_DIR / f.name).exists()):
            continue
        shutil.copy2(f, SKILL_DIR / f.name)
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


def ready_for_restart() -> tuple[bool, str]:
    """Safe to recreate the container: no order in flight."""
    with transaction() as conn:
        o = conn.execute("SELECT count(*) AS n FROM orders WHERE book = 'live' AND status IN ('ordered', 'executed') "
                         "AND ts > now() - interval '10 minutes'").fetchone()["n"]
    return (not o, "ready" if not o else f"busy: {o} order(s)")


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
