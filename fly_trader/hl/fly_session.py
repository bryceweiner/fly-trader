"""Live segregated Hyperliquid Fly session (``shadow_hl_fly``) with persistent ``DAN_PAM``/``DAN_PPL1`` plasticity.

Stores all state strictly segregated from memecoin (``paper_fly``) and Kalshi (``kalshi_fly``):
  - plastic state: ``data/brain/plastic_hl/state.pt``
  - 3D activity:   ``data/brain/activity_hl/<stamp>.npz``
  - Postgres rows: ``hl_fly_scored``, ``hl_fly_updates``, ``brain_snapshots`` (``hl_fly_plastic``)
  - UI settings:   ``hl_fly_status``, ``hl_fly_command``, ``hl_v2_checklists_shadow_hl_fly``
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from ..brain import activity, plastic
from ..brain.connectome import current_connectome_path
from ..db.apilog import record_event
from ..db.connection import transaction
from ..ops.reset import hl_activity_dir, hl_fly_state_dir
from .fly import (
    CHANNELS,
    HL_FLY_PLASTIC_KIND,
    HLFlyModel,
    R_LABEL_SCALE,
    SCALE,
    latest_bootstrap,
    load_bootstrap,
)
from .fly_replay import HL_FLY_REPLAY_KEY

log = logging.getLogger(__name__)

HL_FLY_STATUS_KEY = "hl_fly_status"
HL_FLY_COMMAND_KEY = "hl_fly_command"
COMMAND_MAX_AGE_S = 600.0
SNAP_INTERVAL_S = 3600.0


def send_command(cmd: str) -> None:
    if cmd not in ("pause", "resume", "rollback"):
        raise ValueError(f"unsupported HL fly command: {cmd!r}")
    with transaction() as conn:
        conn.execute(
            "INSERT INTO ui_settings (key, value) VALUES (%s, %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
            (HL_FLY_COMMAND_KEY, json.dumps({"cmd": cmd, "at": datetime.now(timezone.utc).isoformat()})),
        )


def _load_json_setting(conn, key: str) -> dict:
    row = conn.execute("SELECT value FROM ui_settings WHERE key = %s", (key,)).fetchone()
    if not row or row["value"] is None:
        return {}
    v = row["value"]
    return v if isinstance(v, dict) else (json.loads(v) if isinstance(v, str) else {})


def _save_json_setting(conn, key: str, payload: dict) -> None:
    conn.execute(
        "INSERT INTO ui_settings (key, value) VALUES (%s, %s) "
        "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
        (key, json.dumps(payload, default=str)),
    )


class HLFlySession:
    """Manages ``HLFlyModel``, ``PlasticBank`` (PAM/PPL1), ``PendingTags`` restart persistence, and operator commands."""

    def __init__(self, *, require_deployable: bool = False):
        self.require_deployable = bool(require_deployable)
        self.state_path: Path = hl_fly_state_dir() / "state.pt"
        self.act_dir: Path = hl_activity_dir()
        self.boot_id: int | None = None
        self.fly: HLFlyModel | None = None
        self.bank: plastic.PlasticBank | None = None
        self.pending: plastic.PendingTags | None = None
        self.cfg: tuple[float, float] = (0.0, math.inf)
        self.learning_frozen: bool = False
        self.pam_total: float = 0.0
        self.ppl1_total: float = 0.0
        self.n_updates: int = 0
        self.last_snap_s: float = 0.0
        self.connectome_file: str = ""
        self.last_snapshot: dict = {}
        self.last_checklists: dict = {}
        try:
            self.connectome_file = current_connectome_path().name
        except Exception as e:
            log.debug("hl_fly connectome path unavailable: %s", e)

    @property
    def loaded(self) -> bool:
        return self.fly is not None and self.bank is not None

    def reload(self) -> bool:
        """Load newest matching ``hl_fly_selector`` bootstrap (returns True if changed)."""
        found = latest_bootstrap(require_deployable=self.require_deployable)
        if found is None:
            return False
        bid, path, meta = found
        if bid == self.boot_id and self.fly is not None:
            return False
        fly = load_bootstrap(path, expected_sha256=(meta or {}).get("sha256"))
        verdict = {}
        with transaction() as conn:
            verdict = _load_json_setting(conn, HL_FLY_REPLAY_KEY)
        alpha = float(verdict.get("alpha") or 0.0) if verdict.get("chosen_config") is not None else 0.0
        hl_raw = verdict.get("half_life_days")
        hl_d = float(hl_raw) if (hl_raw is not None and float(hl_raw) > 0) else math.inf
        self.cfg = (alpha, hl_d)
        nu = float((fly.plastic_init or {}).get("nu") or 1.0)
        beta_pot = float((fly.plastic_init or {}).get("beta_pot") or 0.85)
        net = fly.net
        bank = plastic.PlasticBank(
            net, [self.cfg], SCALE, nu=nu, beta_pot=beta_pot,
            learn=net.learn.cpu().numpy(), read=net.read.cpu().numpy(),
        )
        self.boot_id = int(bid)
        self.fly = fly
        self.bank = bank
        self.pending = plastic.PendingTags(net.n_kc, net.k_active)
        self.learning_frozen = False
        self.pam_total = 0.0
        self.ppl1_total = 0.0
        self.n_updates = 0
        self._restore_state()
        log.info(
            "hl_fly loaded bootstrap #%d (%s, %d assets, alpha=%g, hl=%s, theta=%s, bitter_max=%s, deployable=%s)",
            self.boot_id, fly.timeframe, len(fly.assets), self.cfg[0], self.cfg[1],
            fly.theta_exec, fly.bitter_max, fly.deployable,
        )
        return True

    def _restore_state(self) -> None:
        if self.bank is None or not self.state_path.exists():
            return
        try:
            s = torch.load(self.state_path, map_location="cpu", weights_only=True)
        except Exception as e:
            log.warning("hl_fly state unreadable (%s); starting fresh from bootstrap #%s", e, self.boot_id)
            return
        if int(s.get("bootstrap_id") or -1) != int(self.boot_id or -2):
            return
        if s.get("cfg") != [self.cfg[0], None if math.isinf(self.cfg[1]) else self.cfg[1]]:
            return
        try:
            self.bank.load_state(s["bank"])
            self.learning_frozen = bool(s.get("learning_frozen", False))
            self.pam_total = float(s.get("pam_total", 0.0))
            self.ppl1_total = float(s.get("ppl1_total", 0.0))
            self.n_updates = int(s.get("n_updates", 0))
            self.last_snap_s = float(s.get("last_snap_s", 0.0))
        except Exception as e:
            log.warning("hl_fly state restore failed (%s); keeping bootstrap weights", e)

    def write_state(self) -> None:
        if self.bank is None or self.boot_id is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        payload = {
            "bootstrap_id": self.boot_id,
            "cfg": [self.cfg[0], None if math.isinf(self.cfg[1]) else self.cfg[1]],
            "bank": self.bank.state(),
            "learning_frozen": self.learning_frozen,
            "pam_total": self.pam_total,
            "ppl1_total": self.ppl1_total,
            "n_updates": self.n_updates,
            "last_snap_s": self.last_snap_s,
            "saved_at": time.time(),
        }
        torch.save(payload, tmp)
        os.replace(tmp, self.state_path)

    def process_commands(self, now: datetime) -> None:
        if self.bank is None:
            return
        with transaction() as conn:
            row = conn.execute("SELECT value FROM ui_settings WHERE key = %s", (HL_FLY_COMMAND_KEY,)).fetchone()
            if not row or not row["value"]:
                return
            conn.execute("DELETE FROM ui_settings WHERE key = %s", (HL_FLY_COMMAND_KEY,))
        data = row["value"] if isinstance(row["value"], dict) else json.loads(row["value"])
        cmd = str(data.get("cmd") or "").lower()
        at_raw = data.get("at")
        if at_raw:
            try:
                age_s = (now - datetime.fromisoformat(str(at_raw).replace("Z", "+00:00"))).total_seconds()
                if age_s > COMMAND_MAX_AGE_S:
                    log.info("hl_fly dropped stale command %r (age=%.0fs)", cmd, age_s)
                    return
            except ValueError:
                pass
        if cmd == "pause":
            self.learning_frozen = True
            self.write_state()
            record_event("warning", "hl_fly", "HL Fly dopamine learning paused by operator")
        elif cmd == "resume":
            self.learning_frozen = False
            self.write_state()
            record_event("info", "hl_fly", "HL Fly dopamine learning resumed by operator")
        elif cmd == "rollback":
            self.bank.D.zero_()
            self.write_state()
            record_event("warning", "hl_fly", f"HL Fly KC->MBON weights rolled back to bootstrap #{self.boot_id}")

    def evaluate_bar(self, panel, now: datetime, *, cost_floor_bps: float = 6.0) -> tuple[dict[str, dict], dict]:
        assert self.fly is not None and self.bank is not None
        self.process_commands(now)
        decs, meta = self.fly.predict_live_decisions(panel, as_of=now, D=self.bank.D[0], cost_floor_bps=cost_floor_bps)
        # Strip large tensors before publishing UI JSON while retaining clean serializable checklists
        ui_items = {}
        for a, d in decs.items():
            ui_items[a] = {
                k: v for k, v in d.items()
                if k not in ("x_sweet", "x_bitter", "x_ctx", "y_dn", "u0", "k")
            }
        self.last_checklists = ui_items
        drift = float(self.bank.drift()[0])
        self.last_snapshot = {
            "timeframe": self.fly.timeframe,
            "bar_ts": meta["bar_ts"],
            "bar_key": meta["bar_key"],
            "n_go": meta["n_go"],
            "n_assets": meta["n_assets"],
            "bootstrap_id": self.boot_id,
            "theta_exec": dict(self.fly.theta_exec),
            "bitter_max": dict(self.fly.bitter_max),
            "sweet_min": float(self.fly.sweet_min),
            "alpha": float(self.cfg[0]),
            "half_life_days": None if math.isinf(self.cfg[1]) else float(self.cfg[1]),
            "learning_frozen": self.learning_frozen,
            "drift": round(drift, 5),
            "pam_total": round(self.pam_total, 4),
            "ppl1_total": round(self.ppl1_total, 4),
            "n_updates": self.n_updates,
            "use_aoc": bool(self.fly.use_aoc),
            "use_maker": bool(self.fly.use_maker),
        }
        # Persist activity snapshot for the 3D brain view
        h_mean = meta.get("h_mean")
        if h_mean is not None:
            try:
                activity.write(
                    self.act_dir, now.timestamp(), activity.quantise(h_mean),
                    n_rows=meta["n_assets"] * 2, n_cand=meta["n_go"], connectome=self.connectome_file,
                )
                activity.prune(self.act_dir, now.timestamp() - activity.KEEP_S)
            except Exception as e:
                log.debug("hl_fly activity write skipped: %s", e)
        # Persist scored checklist rows in hl_fly_scored
        bar_ts_dt = datetime.fromisoformat(meta["bar_ts"])
        with transaction() as conn:
            for a, d in decs.items():
                if "x_sweet" not in d:
                    continue
                is_go = d["side"] != 0
                conn.execute(
                    """INSERT INTO hl_fly_scored (
                        ts, asset, side, channel, bootstrap_id, x_sweet, x_bitter, x_ctx,
                        sweet_score, bitter_score, net_score, line, bitter_max, decision, blocked_by, state
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (ts, asset, side, channel) DO UPDATE SET
                        sweet_score = EXCLUDED.sweet_score, bitter_score = EXCLUDED.bitter_score,
                        net_score = EXCLUDED.net_score, decision = EXCLUDED.decision,
                        blocked_by = EXCLUDED.blocked_by""",
                    (
                        bar_ts_dt, a, int(d.get("cand_side") or d["side"]), str(d["channel"]), self.boot_id,
                        json.dumps(np.asarray(d["x_sweet"], dtype=float).tolist()),
                        json.dumps(np.asarray(d["x_bitter"], dtype=float).tolist()),
                        json.dumps(np.asarray(d["x_ctx"], dtype=float).tolist()),
                        float(d["sweet_score"]), float(d["bitter_score"]), float(d["net_score"]),
                        float(d["threshold"]), float(d["bitter_max"]), str(d["decision"]),
                        json.dumps(d.get("blocked_by") or []),
                        "pending" if is_go else "logged",
                    ),
                )
            _save_json_setting(conn, HL_FLY_STATUS_KEY, {**self.last_snapshot, "updated_at": now.isoformat()})
        self.maybe_snapshot_plastic(now)
        return decs, {**meta, "ui_items": ui_items}

    def record_trade_outcome(
        self,
        *,
        asset: str,
        side: int,
        channel: str,
        scored_ts: str | None,
        x_sweet: list[float] | None,
        x_bitter: list[float] | None,
        x_ctx: list[float] | None,
        r_net: float,
        sl_frac: float,
        now: datetime,
        teacher_prior: float = 0.0,
        exit_reason: str = "",
    ) -> dict | None:
        """Fire ``DAN_PAM`` (reward, ``delta > 0``) or ``DAN_PPL1`` (punishment, ``delta < 0``) on trade exit."""
        if self.fly is None or self.bank is None or self.learning_frozen or self.cfg[0] <= 0.0:
            return None
        if not (x_sweet and x_bitter and x_ctx and math.isfinite(r_net) and sl_frac > 0):
            return None
        r_norm = float(np.clip((r_net / max(sl_frac, 0.004)) / R_LABEL_SCALE, -1.0, 1.0))
        ch_idx = CHANNELS.index(channel) if channel in CHANNELS else 0
        dev = self.bank.dev
        with torch.no_grad():
            _y_unused, u0, k, _ = self.fly.net.forward_parts_all_h(
                torch.as_tensor([x_sweet], dtype=torch.float32, device=dev),
                torch.as_tensor([x_bitter], dtype=torch.float32, device=dev),
                torch.as_tensor([x_ctx], dtype=torch.float32, device=dev),
            )
        yd = torch.tensor([float(teacher_prior) * SCALE], dtype=torch.float32, device=dev)
        w_one = torch.ones((1, 1), dtype=torch.float32, device=dev)
        tags = plastic.Tags(
            keys=[(asset, side, channel)],
            ts=np.array([now.timestamp()], dtype=np.float64),
            y_dn=yd, u0=u0, k=k, w=w_one, s=np.array([ch_idx], dtype=np.int64),
        )
        upd = self.bank.update(tags, torch.tensor([r_norm], dtype=torch.float32, device=dev), now.timestamp())
        md = float(upd["mean_delta"][0]) if upd.get("mean_delta") else 0.0
        mad = float(upd["mean_abs_delta"][0]) if upd.get("mean_abs_delta") else 0.0
        pam_p = max(0.0, md)
        ppl1_n = max(0.0, -md)
        self.pam_total += pam_p
        self.ppl1_total += ppl1_n
        self.n_updates += 1
        drift_v = float(upd["drift"][0]) if upd.get("drift") else float(self.bank.drift()[0])
        step_v = float(upd["step"][0]) if upd.get("step") else 0.0
        cap_v = bool(upd["capped"][0]) if upd.get("capped") else False
        self.write_state()
        hour_dt = now.replace(minute=0, second=0, microsecond=0)
        with transaction() as conn:
            conn.execute(
                """INSERT INTO hl_fly_updates (hour, channel, n, mean_delta, mean_abs_delta, pam_delta_pos, ppl1_delta_neg, step, capped, drift, detail)
                   VALUES (%s,%s,1,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (hour, channel) DO UPDATE SET
                       n = hl_fly_updates.n + 1,
                       mean_delta = (hl_fly_updates.mean_delta * hl_fly_updates.n + EXCLUDED.mean_delta) / (hl_fly_updates.n + 1),
                       mean_abs_delta = (hl_fly_updates.mean_abs_delta * hl_fly_updates.n + EXCLUDED.mean_abs_delta) / (hl_fly_updates.n + 1),
                       pam_delta_pos = hl_fly_updates.pam_delta_pos + EXCLUDED.pam_delta_pos,
                       ppl1_delta_neg = hl_fly_updates.ppl1_delta_neg + EXCLUDED.ppl1_delta_neg,
                       step = EXCLUDED.step, capped = EXCLUDED.capped, drift = EXCLUDED.drift""",
                (hour_dt, channel, md, mad, pam_p, ppl1_n, step_v, cap_v, drift_v, json.dumps({"asset": asset, "exit_reason": exit_reason, "r_net": round(r_net, 5)})),
            )
            if scored_ts:
                try:
                    conn.execute(
                        "UPDATE hl_fly_scored SET outcome_r = %s, exit_bar_ts = %s, state = 'resolved', resolved_at = now() "
                        "WHERE ts = %s AND asset = %s AND side = %s AND channel = %s",
                        (r_norm, now, datetime.fromisoformat(scored_ts), asset, int(side), channel),
                    )
                except Exception as e:
                    log.debug("hl_fly_scored update skipped: %s", e)
        return {"delta": md, "pam_pos": pam_p, "ppl1_neg": ppl1_n, "r_norm": r_norm, "drift": drift_v}

    def maybe_snapshot_plastic(self, now: datetime) -> None:
        if self.bank is None or self.boot_id is None:
            return
        if (now.timestamp() - self.last_snap_s) < SNAP_INTERVAL_S:
            return
        self.last_snap_s = now.timestamp()
        snap_dir = self.state_path.parent
        snap_dir.mkdir(parents=True, exist_ok=True)
        stamp = now.strftime("%Y%m%dT%H%M")
        p = snap_dir / f"snap_{stamp}.pt"
        payload = {"bootstrap_id": self.boot_id, "bank": self.bank.state(), "saved_at": now.timestamp()}
        torch.save(payload, p)
        with transaction() as conn:
            conn.execute(
                "INSERT INTO brain_snapshots (kind, path, note) VALUES (%s, %s, %s)",
                (HL_FLY_PLASTIC_KIND, str(p), json.dumps({"bootstrap_id": self.boot_id, "drift": float(self.bank.drift()[0])})),
            )
        self.write_state()
