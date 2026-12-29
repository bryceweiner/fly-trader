"""Package what a fresh install needs to trade: every enabled chain's verified deployed selector (holding the live seat
by default), any per-chain plastic fly that has passed its replay and bootstrap checks (running in paper beside the
selector to earn its seat via handover), the connectome, the wallet-skill table, and the database rows that admit them
-- written for the container's layout (``/app/data``).

Run on the machine that trained them (a master checkout with its database):

    .venv/bin/python tools/make_seed.py --out dist

Outputs, under ``--out``:
  models/selectors/<selector>.skops, models/policies/<fly>.pt (when a chain has a passing fly + replay),
  models/connectome/{current.txt, <npz>, scale.json}, models/wallet_skill/{config.json, TABLE, TABLE.sha256, ...}
  seed/seed.sql  -- brain_snapshots rows (ids kept, so the pins still point at their selectors), ui_settings: per-chain
                    selector pins, autostart for the trading workers, any passed per-chain replay verdicts, and the small
                    Robinhood Chain reference table rh_assets when this database has it.
                    Idempotent: every statement is ON CONFLICT DO NOTHING, so a running install is never overwritten.

The distribution branch copies these into its tracked ``models/`` and ``seed/`` -- that is the whole "refresh" step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # runnable as a script from any directory

from fly_trader import config, markets  # noqa: E402
from fly_trader.agent.selector_session import deployed
from fly_trader.db.connection import transaction
from fly_trader.train import fly_replay, fly_selector, selector

CONTAINER_DATA = "/app/data"
AUTOSTART = {"pumpstream": True, "runner": True, "train": False, "replay": False, "discover": False, "rh_stream": True}
# Robinhood Chain reference rows shipped with the seed (small, and slow to rediscover: each quote asset's decimals, class
# and price path to WETH). Bulk RH data (rh_swaps, rh_minutes, ...) never ships in the seed.
RH_ASSET_COLS = ("asset", "symbol", "class", "decimals", "approved", "graduation_threshold_raw", "ref_pool", "ref_kind", "ref_quote",
                 "ref_fee_bps", "trading_hours", "note", "ref_path")


def _lit(v) -> str:
    """A SQL literal: strings quoted, JSON for dicts, NULL for None. Rejects NUL bytes."""
    if v is None:
        return "NULL"
    if isinstance(v, dict):
        v = json.dumps(v, default=str)
    s = str(v)
    if "\x00" in s:
        raise ValueError("NUL byte is forbidden in SQL literal")
    return "'" + s.replace("'", "''") + "'"


def _sha(pth: Path) -> str:
    h = hashlib.sha256()
    with open(pth, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_swap_dir(tmp: Path, out: Path) -> None:
    backup: Path | None = None
    if out.exists() or out.is_symlink():
        backup = out.parent / f".{out.name}.old.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        out.rename(backup)
    try:
        tmp.rename(out)
    except BaseException:
        if backup is not None and backup.exists() and not out.exists():
            backup.rename(out)
        raise
    if backup is not None and backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


def _atomic_swap_subdirs(tmp_root: Path, out: Path, names: tuple[str, ...] = ("models", "seed")) -> None:
    """Atomically replace ONLY ``out/<name>`` subdirectories (preserving ``.git`` and all other files in ``out``).
    Rolls back every earlier swapped subdirectory if a subsequent swap fails."""
    tag = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
    swapped: list[tuple[Path, Path, Path | None]] = []
    try:
        for name in names:
            src = tmp_root / name
            dst = out / name
            backup: Path | None = None
            if dst.exists() or dst.is_symlink():
                backup = out / f".{name}.old.{tag}"
                dst.rename(backup)
            try:
                src.rename(dst)
            except BaseException:
                if backup is not None and backup.exists() and not dst.exists():
                    backup.rename(dst)
                raise
            swapped.append((src, dst, backup))
    except BaseException:
        for src, dst, backup in reversed(swapped):
            try:
                if dst.exists():
                    dst.rename(src)
            except OSError:
                pass
            if backup is not None and backup.exists() and not dst.exists():
                try:
                    backup.rename(dst)
                except OSError:
                    pass
        raise
    for _src, _dst, backup in swapped:
        if backup is not None and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)


def main(out: Path) -> None:
    with transaction() as conn:
        by_chain: dict[str, int] = {}
        flies_by_chain: dict[str, dict] = {}
        verdicts_by_chain: dict[str, dict] = {}
        seat_notes: list[str] = []
        for m in markets.enabled():
            c = m.chain
            r = deployed(conn, c)
            if r is not None:
                snap_row = conn.execute("SELECT id, note FROM brain_snapshots WHERE id = %s", (int(r["id"]),)).fetchone()
                meta = (json.loads(snap_row["note"]) if isinstance(snap_row["note"], str) else (snap_row["note"] or {})) if snap_row else {}
                ok_ch, why_ch = selector.chain_verdict(meta, c)
                if not selector.is_deployable(meta, chain=c) or not ok_ch:
                    raise SystemExit(f"deployed {c} selector #{r['id']} is not deployable on current definitions ({why_ch}): "
                                     f"train or unpin a current deployable selector first")
                by_chain[c] = int(r["id"])
            fl = fly_selector.latest_deployable(conn, chain=c)
            vr = conn.execute("SELECT value FROM ui_settings WHERE key = %s", (m.replay_key,)).fetchone()
            vv = (vr["value"] if isinstance(vr["value"], dict) else json.loads(vr["value"])) if vr else None
            verdict_ok = bool(vv and vv.get("passed") and selector.defs_match(vv.get("data"), fly_selector.verdict_version(c)))
            if fl is not None and verdict_ok:
                flies_by_chain[c] = fl
                verdicts_by_chain[c] = vv
            elif c in by_chain:
                why_no_fly = ("no deployable fly bootstrap" if fl is None else "no passed replay verdict on current definitions")
                seat_notes.append(f"  {c}: selector #{by_chain[c]} holds the live seat by default ({why_no_fly})")
        sel_id = by_chain.get("sol")
        if sel_id is None:
            raise SystemExit("no deployed Solana selector: pin one (fly-trader pin-selector --chain sol) or train one that qualifies")
        for c, fl in flies_by_chain.items():
            taught_by = (fl.get("meta") or {}).get("teacher_snapshot")
            if taught_by is not None and int(taught_by) not in by_chain.values():   # its gate would have no teacher on an install
                raise SystemExit(f"{c} fly #{fl['id']} was taught by selector #{taught_by}, not a selector being shipped ({sorted(set(by_chain.values()))}): pin its "
                                 "teacher, or bootstrap a fly from a shipped selector")
        ship_ids = sorted({*(int(fl["id"]) for fl in flies_by_chain.values()), *by_chain.values()})
        rows = {r["id"]: dict(r) for r in conn.execute("SELECT * FROM brain_snapshots WHERE id = ANY(%s)", (ship_ids,)).fetchall()}
        has_rh = conn.execute("SELECT to_regclass('rh_assets') IS NOT NULL AS ok").fetchone()["ok"]
        rh_assets = [{c: (str(r[c]) if c == "graduation_threshold_raw" and r[c] is not None else r[c]) for c in RH_ASSET_COLS}
                     for r in conn.execute(f"SELECT {', '.join(RH_ASSET_COLS)} FROM rh_assets ORDER BY asset").fetchall()] if has_rh else []
    v = verdicts_by_chain.get("sol")

    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix=".make_seed.tmp.", dir=str(out)))
    try:
        models = tmp_root / "models"
        (models / "policies").mkdir(parents=True, exist_ok=True)
        (models / "selectors").mkdir(exist_ok=True)
        (models / "connectome").mkdir(exist_ok=True)
        stmts = [
            "-- generated by tools/make_seed.py: the rows a fresh install needs to trade. Safe to re-run: nothing here overwrites.",
            "SET standard_conforming_strings = on;",
        ]
        for sid, r in sorted(rows.items()):
            src = Path(r["path"]); sub = "policies" if r["kind"] == "fly_selector" else "selectors"
            expected_sha = r.get("sha256")
            if not expected_sha:
                raise SystemExit(f"snapshot #{sid} ({src.name}) is missing sha256 in brain_snapshots")
            actual_sha = _sha(src)
            if actual_sha != expected_sha:
                raise SystemExit(f"snapshot #{sid} ({src.name}) sha256 mismatch: expected {expected_sha}, got {actual_sha}")
            shutil.copy2(src, models / sub / src.name)
            r["path"] = f"{CONTAINER_DATA}/brain/{sub}/{src.name}"
            cols = ("id", "ts", "run_id", "beat_id", "path", "sha256", "kind", "promoted_at", "promoted_by", "note")
            stmts.append(f"INSERT INTO brain_snapshots ({', '.join(cols)}) VALUES ({', '.join(_lit(r[c]) for c in cols)}) ON CONFLICT (id) DO NOTHING;")
        stmts.append("SELECT setval('brain_snapshots_id_seq', GREATEST((SELECT max(id) FROM brain_snapshots), 1));")
        settings = {"autostart": AUTOSTART, **{markets.for_chain(c).replay_key: vv for c, vv in verdicts_by_chain.items()}}
        if by_chain:                       # each chain trades its own independent selector
            settings.update({f"pinned_selector_snapshot_{c}": {"id": sid, "why": "seed"} for c, sid in by_chain.items()})
        for k, val in settings.items():
            stmts.append(f"INSERT INTO ui_settings (key, value) VALUES ({_lit(k)}, {_lit(val)}::jsonb) ON CONFLICT (key) DO NOTHING;")
        for a in rh_assets:
            vals = ", ".join("NULL" if a[c] is None else (_lit(json.dumps(a[c])) + "::jsonb" if c in ("trading_hours", "ref_path") else
                                                        str(a[c]).lower() if isinstance(a[c], bool) else _lit(a[c])) for c in RH_ASSET_COLS)
            stmts.append(f"INSERT INTO rh_assets ({', '.join(RH_ASSET_COLS)}) VALUES ({vals}) ON CONFLICT (asset) DO NOTHING;")
        (tmp_root / "seed").mkdir(exist_ok=True)
        (tmp_root / "seed" / "seed.sql").write_text("\n".join(stmts) + "\n")
        # the same rows WITHOUT ids, for installs that are already running (ops/release.apply_release assigns fresh ids)
        snaps = []
        for sid, r in sorted(rows.items()):
            sub = "policies" if r["kind"] == "fly_selector" else "selectors"
            f = models / sub / Path(r["path"]).name
            snaps.append({"kind": r["kind"], "file": f.name, "sha256": _sha(f), "note": r["note"], "source_id": sid})
        sha_of = {x["source_id"]: x["sha256"] for x in snaps}
        pin_sha = sha_of[int(sel_id)]
        (tmp_root / "seed" / "release_seed.json").write_text(json.dumps(
            {"snapshots": snaps, "verdict": v, "verdicts_by_chain": verdicts_by_chain,
             "pinned_selector_sha256": pin_sha, "pinned_selector_by_chain": {c: sha_of[sid] for c, sid in by_chain.items()},
             "autostart": AUTOSTART, "rh_assets": rh_assets}, indent=1, default=str) + "\n")

        cdir = config.BRAIN_DIR / "connectome"; current = (cdir / "current.txt").read_text().strip()
        for name in ("current.txt", "scale.json", current):
            shutil.copy2(cdir / name, models / "connectome" / name)
        sidecar = cdir / f"{current}.sha256"
        if sidecar.exists() and not sidecar.is_symlink():
            shutil.copy2(sidecar, models / "connectome" / sidecar.name)
        # The fly's inputs include wallet skill: config.json names the fitted (h, L) that FLY_VERSION carries, and the day's
        # table maps wallets to skill deciles. The newest table ships in the signed release (~300 MB: too big for GitHub, so
        # a git checkout has only its name and sha256, and docker/bootstrap.sh downloads and checks it); the engine falls
        # back to it while it goes stale.
        from fly_trader.train.mature import SKILL_DIR
        tables = sorted(SKILL_DIR.glob("????-??-??.parquet"))
        if not (SKILL_DIR / "config.json").exists() or not tables:
            raise SystemExit("no wallet-skill config or tables: the fly's inputs need them (fly-trader fit-wallet-skill)")
        sk = models / "wallet_skill"; sk.mkdir(exist_ok=True)
        for name in ("config.json", "fit.json"):
            if (SKILL_DIR / name).exists():
                shutil.copy2(SKILL_DIR / name, sk / name)
        shutil.copy2(tables[-1], sk / tables[-1].name); (sk / "TABLE").write_text(tables[-1].name + "\n")
        # the table is not in git: a self-hosted install downloads it and uses it only if it has this sha256
        (sk / "TABLE.sha256").write_text(_sha(sk / tables[-1].name) + "\n")
        # The console's 3D brain view needs each neuron's position (brain/geometry.py), built from the FlyWire annotations
        # TSV that a distribution does not ship; the built files depend only on the connectome, so they ship instead and
        # docker/entrypoint.sh copies them into the console's static directory.
        from fly_trader.brain.geometry import build_geometry
        build_geometry(models / "geometry")
        from fly_trader.train import model_io
        for f in sorted(models.rglob("*")):             # the server's apply-release refuses anything that could run code
            if f.is_file():
                model_io.check_file(f)
        _atomic_swap_subdirs(tmp_root, out, ("models", "seed"))
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    fly_summary = ({c: f"#{fl['id']} ({Path(rows[int(fl['id'])]['path']).name})" for c, fl in flies_by_chain.items()}
                   if flies_by_chain else "none (selector in seat by default)")
    print(f"seed written to {out}/: selectors {by_chain}, flies {fly_summary}, connectome {current}, skill table {tables[-1].name}")
    for c, fl in flies_by_chain.items():
        print(f"  {c} fly #{fl['id']} taught by: {fl['meta'].get('teacher')}")
        print(f"  {c} replay verdict: {verdicts_by_chain[c].get('reason')}")
    for note in seat_notes:
        print(note)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path("dist"), help="output directory (default: dist/)")
    main(ap.parse_args().out)
