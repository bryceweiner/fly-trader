"""Model & training (memecoins): which model trades and how it tested
against random picks, the automatic retraining pipeline (the selector every 7 days until the fly holds its seat; the fly
bootstrapped once), the plastic fly, and every saved model.

The fly modules (train/fly_selector, agent/fly_session) import torch, so they are imported where used, not when the
console starts."""
from __future__ import annotations

import json

from ... import config, markets
from ...db.queries import q
from ...train import pipeline
from ...train.fly_governance import DRIFT_MAX
from ...train.selector import SELECTOR_VERSIONS, chain_ok, is_current, is_deployable, universe_version
from .. import runtime
from ..hub import ActionError, action, topic
from ..state import backtest_line, external_workers, jv, latest_snapshot, loaded_model, market_param, parse_note, pct, runs_elsewhere, setting, until

FLY_COMMANDS = ("pause", "resume", "rollback")


# ---------------------------------------------------------------- reads shared by topics and action guards
def _pipeline() -> dict:
    """train/pipeline.state() through the topic thread's reused connection."""
    return setting(pipeline.KEY)[0]


def _fly_status(market: markets.MarketSpec | None = None) -> dict:
    return setting((market or markets.SOL).fly_status_key)[0]


def _fly_running(fly: dict) -> bool:
    return bool(fly.get("stage")) and fly.get("stage") != "not trading"


def _training(alive: bool, ps: dict) -> bool:
    return alive and str(ps.get("stage", "")).startswith("training")


def _model_at_work(market: markets.MarketSpec | None = None) -> dict | None:
    return loaded_model(market) if runtime.sup().alive("runner") else None


def _chain_versions(chain: str) -> dict:
    """Current expected selector, universe, and FlyNet definition versions for ``chain``."""
    from ...train.fly_selector import FLY_VERSIONS
    sd = SELECTOR_VERSIONS.get(chain) or SELECTOR_VERSIONS["sol"]
    fd = FLY_VERSIONS.get(chain) or FLY_VERSIONS["sol"]
    return {
        "chain": chain,
        "selector": sd["selector"],
        "features": sd["features"],
        "costs": sd["costs"],
        "universe": universe_version(chain),
        "fly": fd["fly"],
        "plastic": fd["plastic"],
        "train_days": markets.for_chain(chain).train_days(),
        "min_hold_min": markets.for_chain(chain).min_hold_min(),
        "pf_min": markets.for_chain(chain).pf_min(),
    }


# ---------------------------------------------------------------- Model at work
def _half(x: dict | None, k: str):
    return None if not x or x.get(k) is None else float(x[k])


def _pct100(x: dict | None, k: str):
    v = _half(x, k)
    return None if v is None else v * 100


def _best(b: dict | None) -> str:
    """The most profitable setting a component tried, whether or not it cleared the bars — why a dropped one was dropped."""
    if not b:
        return "—"
    win = f"{b['win'] * 100:.0f}% winners" if b.get("win") is not None else "—"
    pf = f"PF {b['pf']:.2f}" if b.get("pf") is not None else "PF ∞"
    return f"{win} · {pf} · {b.get('n', 0)} trades · total {b.get('total', 0):+.1f}"


def _sizing(meta: dict) -> dict:
    """How big each buy is: the model's certainty bands from its backtest, and the backtest replayed with that sizing."""
    tbl = meta.get("sizing") or []; bk = meta.get("bankroll") or {}
    if not tbl:
        return {"caption": f"Fixed {config.MAX_POSITION_SOL:g} SOL per buy: this model was trained before sizing and has no certainty bands.", "bands": [], "bankroll": None}
    sol_cap = markets.SOL.max_position_fraction(); rh_cap = markets.RH.max_position_fraction()
    rh = config.RH_ENABLED and (config.RH_KELLY_FRACTION != config.KELLY_FRACTION or rh_cap != sol_cap)     # Robinhood Chain sizes at its own fraction/cap (agent/sizing.py)
    caption = (f"Each buy's size comes from how certain the model is. Its backtest trades are split into bands by how far the score cleared the buy line; "
               f"each band gets {config.KELLY_FRACTION:g} × its growth-optimal share of the bankroll"
               + (f" on Solana and {config.RH_KELLY_FRACTION:g} × on Robinhood Chain" if config.RH_ENABLED and config.RH_KELLY_FRACTION != config.KELLY_FRACTION else "")
               + f" (wealth minus the gas reserve, {config.GAS_RESERVE_SOL:g} SOL), "
               f"at most {sol_cap:.0%} of the bankroll"
               + (f" ({rh_cap:.0%} on Robinhood Chain)" if config.RH_ENABLED and rh_cap != sol_cap else "")
               + f" and {config.MAX_POOL_SHARE:.0%} of the pool. Buys under {config.MIN_POSITION_SOL:g} SOL are skipped.")
    bands = [{"band": f"+{float(b.get('lo') or 0):.3f} and up", "n": b.get("n"), "mean": (b.get("mean") or 0) * 100, "win": (b.get("win") or 0) * 100,
              "bet": min(config.KELLY_FRACTION * float(b.get("kelly") or 0), sol_cap) * 100,
              **({"bet_rh": min(config.RH_KELLY_FRACTION * float(b.get("kelly") or 0), rh_cap) * 100} if rh else {})} for b in tbl]
    s, f = bk.get("sized") or {}, bk.get("fixed") or {}
    bankroll = (f"The backtest's trades replayed from {s.get('start_sol', 0):g} SOL: with this sizing → {s.get('final_sol', 0):.2f} SOL (worst drawdown {s.get('max_drawdown', 0):.0%}); "
                f"at a fixed {config.MAX_POSITION_SOL:g} SOL → {f.get('final_sol', 0):.2f} SOL (worst drawdown {f.get('max_drawdown', 0):.0%}).") if s and f else None
    return {"caption": caption, "bands": bands, "bankroll": bankroll}


def _stack(meta: dict) -> dict | None:
    """The selector's strategy stack: every component tried (kept or dropped, and why) and the strategies it trades."""
    comps = meta.get("components") or []
    if not comps:
        return None
    rows = [{"component": c.get("name"), "kept": c.get("passed"), "why": c.get("reason"), "win_sel": _pct100(c.get("selection"), "win"),
             "win_eval": _pct100(c.get("evaluation"), "win"), "pf_eval": _half(c.get("evaluation"), "pf"), "total_eval": _half(c.get("evaluation"), "total"),
             "n_eval": _half(c.get("evaluation"), "n"), "trials": c.get("trials"), "best": _best(c.get("best_seen")),
             "params": json.dumps(c.get("params") or {}, default=str)} for c in comps]
    strat = meta.get("strategies") or {}
    srows = [{"strategy": k, "hold_min": v.get("hold_min"), "line": (v.get("line") or 0) * 100, "trigger": json.dumps(v.get("thr") or {}, default=str),
              "n_eval": _half(v.get("evaluation"), "n"), "win_eval": _pct100(v.get("evaluation"), "win"), "pf_eval": _half(v.get("evaluation"), "pf")}
             for k, v in (strat.items() if isinstance(strat, dict) else ())]
    return {"fallback": bool(meta.get("fallback")), "components": rows, "strategies": srows}


def _halves(meta: dict) -> list[dict]:
    """The backtest's parts side by side (the chart above the model's numbers): the selection half that chose the settings,
    the evaluation half that judged them, and the holdout no fit ever saw, overall and per chain."""
    rb = meta.get("random_baseline") or {}
    parts = [("Selection", meta.get("selection"), None), ("Evaluation", meta.get("walk_forward"), rb.get("mean")), ("Holdout", meta.get("holdout"), None)]
    parts += [(f"Holdout · {markets.MARKETS[k].name if k in markets.MARKETS else k}", v, None) for k, v in sorted((meta.get("chains") or {}).items())]
    out = []
    for name, h, rnd in parts:
        if not isinstance(h, dict) or h.get("mean") is None:
            continue
        r = h.get("random_mean") if h.get("random_mean") is not None else rnd
        out.append({"name": name, "n": h.get("n"), "mean": h["mean"], "random_mean": r, "win": h.get("win"), "pf": h.get("pf"), "weeks": h.get("weeks"),
                    "weeks_pos": h.get("weeks_pos"), "days": h.get("days") if isinstance(h.get("days"), list) else None})
    return out


@topic("model.loaded", every=10)
def loaded(params: dict) -> dict:
    """The model at work on the chain asked about (``chain``: each chain trades its own selector) and the newest model
    on the current definitions for that chain, with whether it may go to work on that chain (train/selector.chain_ok)."""
    mk = market_param(params)
    m, latest = _model_at_work(mk), latest_snapshot("selector", chain=mk.chain)
    out: dict = {"model": None, "latest": None, "chain": mk.chain, "chain_name": mk.name, "versions": _chain_versions(mk.chain)}
    if m:
        meta = m["meta"]; data = meta.get("data") or {}
        d: dict = {"id": m["id"], "current": is_current(meta, chain=mk.chain), "version": data.get("selector")}
        if d["current"]:
            wf = meta.get("walk_forward") or {}; rb = meta.get("random_baseline") or {}; run = m.get("run") or {}; mi = meta.get("model") or {}
            d.update(ts=m["ts"], since=m["since"], first_day=meta.get("first_day"), trained_through=meta.get("trained_through"),
                     threshold=float(run.get("threshold") or meta.get("threshold") or 0), horizon_min=run.get("horizon_min") or meta.get("horizon_min"),
                     min_age_h=mi.get("min_age_h"), wf={k: wf.get(k) for k in ("n", "days", "mean", "win", "pf", "days_positive", "weeks", "weeks_pos")},
                     random_mean=rb.get("mean"), backtest_line=backtest_line(meta, chain=mk.chain), sizing=_sizing(meta), stack=_stack(meta), halves=_halves(meta))
        out["model"] = d
    if latest:
        ok, why = chain_ok(latest["meta"], mk.chain)
        dep = is_deployable(latest["meta"], chain=mk.chain)
        out["latest"] = {"id": latest["id"], "ts": latest["ts"], "deployable": dep and ok,
                         "version": (latest["meta"].get("data") or {}).get("selector"),
                         "deploy_reason": latest["meta"].get("deploy_reason") if not dep or ok else f"not on {mk.name}: {why}"}
    return out


# ---------------------------------------------------------------- Automatic retraining
def _train_alive() -> tuple[bool, bool]:
    """(alive_anywhere, external_systemd_or_cli)."""
    in_sup = runtime.sup().alive("train")
    ext = "train" in external_workers()
    return (in_sup or ext), (ext and not in_sup)


@topic("model.retraining", every=3)
def retraining(params: dict) -> dict:
    mk = market_param(params)
    alive, _external = _train_alive(); ps = _pipeline(); tr, _ = setting("training_status"); ho, _ = setting(mk.handover_key)
    stage = ps.get("stage"); running = _training(alive, ps); sel = latest_snapshot("selector", chain=mk.chain); nxt = ps.get("next_run_at")
    r_wait = (ps.get("replay_waiting") or {}) if isinstance(ps.get("replay_waiting"), dict) else {}
    r_retry = (ps.get("replay_retry_after") or {}) if isinstance(ps.get("replay_retry_after"), dict) else {}
    r_err = (ps.get("replay_last_error") or {}) if isinstance(ps.get("replay_last_error"), dict) else {}
    chain_r_wait = r_wait.get(mk.chain)
    chain_r_retry = r_retry.get(mk.chain)
    chain_r_err = r_err.get(mk.chain)
    waiting_msg = None
    if stage == "waiting for flat live books" and (chain_r_wait or ps.get("waiting")):
        waiting_msg = f"{chain_r_wait or ps['waiting']}. Checking again {until(chain_r_retry or ps.get('retry_after'))}."
    elif stage == "waiting for external job" and (chain_r_wait or ps.get("waiting")):
        waiting_msg = f"{chain_r_wait or ps['waiting']}. Checking again {until(chain_r_retry or ps.get('retry_after'))}."
    elif stage == "waiting for data" and chain_r_wait:
        waiting_msg = f"Auto fly-replay waiting for data: {chain_r_wait}. Checking again {until(chain_r_retry)}."
    elif stage == "waiting for data" and ps.get("waiting"):
        waiting_msg = f"Waiting for the training data: {ps['waiting']}. Checking again {until(ps.get('retry_after'))}."
    elif chain_r_wait:
        waiting_msg = f"Auto fly-replay waiting: {chain_r_wait}. Checking again {until(chain_r_retry)}."
    failed_msg = None
    if stage == "failed" and ps.get("last_error"):
        failed_msg = f"The last run failed: {ps['last_error']}. Retrying {until(ps.get('retry_after'))}."
    elif chain_r_err:
        failed_msg = f"Auto fly-replay failed: {chain_r_err}. Retrying {until(chain_r_retry)}."
    progress = None
    if running and tr.get("step") is not None and tr.get("total"):
        progress = {"value": min(1.0, float(tr["step"]) / max(float(tr["total"]), 1.0)),
                    "text": f"{tr.get('stage', '')}" + (f" · about {float(tr['eta_s']) / 60:.0f} min left" if tr.get("eta_s") else "")}
    return {"handover": bool(ho), "interval_days": pipeline.INTERVAL_DAYS, "alive": alive, "running": running, "stage": stage,
            "child_pid": ps.get("child_pid"), "active_chain": ps.get("active_chain"),
            "status": str(stage or "idle").capitalize() if alive else "Off", "last_run_at": ps.get("last_run_at"),
            "next_run": until(nxt) if nxt else ("as soon as the data is ready" if alive else "—"),
            "latest": {"id": sel["id"], "deployable": is_deployable(sel["meta"], chain=mk.chain), "backtest_line": backtest_line(sel["meta"], chain=mk.chain)} if sel else None,
            "progress": progress,
            "waiting": waiting_msg,
            "failed": failed_msg}


def _start_trainer() -> bool:
    """Start the train worker unless it runs (in-console or external fly-trader-train.service); True when this call started it."""
    alive, _external = _train_alive()
    if alive:
        return False
    s = runtime.sup()
    try:
        s.start("train", started_by="console")
    except runtime.ObserverMode:
        raise
    except RuntimeError as e:
        raise ActionError(str(e)) from e
    return True


@action("model.retrain")
def retrain(body: dict) -> dict:
    """Retrain now: the whole pipeline runs at once (the 7-day schedule restarts from this run); starts the Trainer when it is off."""
    alive, external = _train_alive()
    if _training(alive, _pipeline()):
        raise ActionError("A training run is already in progress.")
    pipeline.request_run()
    started = _start_trainer()
    if external:
        return {"message": "Retraining requested: fly-trader-train.service picks it up shortly."}
    return {"message": "Retraining requested" + (": the Trainer was off and has been started." if started else ": the Trainer runs it now.")}


@action("model.train_stop")
def train_stop(body: dict) -> dict:
    alive, external = _train_alive()
    if not _training(alive, _pipeline()):
        raise ActionError("No training run is in progress.")
    if external:
        raise ActionError("Trainer runs in its own systemd service (fly-trader-train.service); stop it with systemctl stop fly-trader-train.service.")
    runtime.sup().request_stop("train")
    return {"message": "Stopping the current run; the schedule resumes when the Trainer is started again."}


# ---------------------------------------------------------------- Latest selector backtest, day by day
@topic("model.results", every=15)
def results(params: dict) -> dict:
    mk = market_param(params)
    wfd = q("SELECT detail FROM events WHERE source = 'selector' AND message LIKE 'walk-forward%%' AND COALESCE(detail->>'chain', 'sol') = %s ORDER BY id", (mk.chain,))
    if not wfd:
        return {"hidden": False, "rows": []}
    snap = latest_snapshot("selector", chain=mk.chain)
    if not snap:
        return {"hidden": True, "rows": []}
    rows = [{"day": d.get("day"), "half": d.get("half"), "ic": d.get("ic"), "n": d.get("n"),
             "model": (d["mean"] * 100) if d.get("mean") is not None else None, "random": (d["random_mean"] * 100) if d.get("random_mean") is not None else None,
             "winners": (d["win"] * 100) if d.get("win") is not None else None, "pf": d.get("pf")} for d in (jv(r["detail"]) for r in wfd)]
    return {"hidden": False, "rows": rows}


# ---------------------------------------------------------------- The plastic fly
def _fly_bootstrap(chain: str = "sol") -> dict | None:
    """The newest bootstrap on the current fly definitions for ``chain``, with its network diagnostics and whether it may race in paper."""
    from ...train import fly_selector
    for r in q("SELECT id, ts, note FROM brain_snapshots WHERE kind = 'fly_selector' ORDER BY id DESC LIMIT 20"):
        m = parse_note(r["note"])
        if fly_selector.is_current(m, chain=chain):
            d = m.get("diagnostics") or {}
            ok_paper, why_paper = fly_selector.paper_admissible(m, chain=chain)
            ok_dep, why_dep = fly_selector.deployable(m, chain=chain)
            status_line = (f"May race in paper: {why_dep}." if ok_dep
                           else f"May race in paper: {why_paper} (7d calibration: {why_dep})." if ok_paper
                           else f"May not race: {why_paper}.")
            return {"id": r["id"], "ts": r["ts"], "ok": ok_paper, "version": (m.get("data") or {}).get("fly"),
                    "text": (f"the mushroom body carries {pct(d.get('mbon_share'), 0, False)} of the score, {pct(d.get('mbon_saturated'), 0, False)} of MBONs saturated, "
                             f"{pct(d.get('kc_active'), 0, False)} of Kenyon cells active, slope {d.get('slope') or 0:.2f} against its teacher. "
                             + status_line)}
    return None


def _per_strategy(f: dict) -> list[dict]:
    """The fly's checks per strategy, when it trades several (fly_status.checks keyed by strategy instead of one ic/shadow),
    with each strategy's buy line and its frozen shadow's."""
    out, lines, frozen = [], f.get("lines") or {}, f.get("frozen_lines") or {}
    for k, v in (f.get("checks") or {}).items():
        if isinstance(v, dict) and ("ic" in v or "shadow" in v):
            sh = v.get("shadow") or {}
            out.append({"strategy": k, "ic": v.get("ic"), "drift": v.get("drift"), "mean_plastic": sh.get("mean_plastic"), "mean_frozen": sh.get("mean_frozen"),
                        "n_plastic": sh.get("n_plastic"), "n_frozen": sh.get("n_frozen"), "triggers": ", ".join(v.get("triggers") or []) or None,
                        "line": lines.get(k), "frozen_line": frozen.get(k)})
    return out


def _rollback_chain(row: dict) -> str:
    """Resolve which chain a ``fly_rollbacks`` row belongs to (``checks->>'chain'``, else snapshot notes, else 'sol')."""
    checks = jv(row.get("checks"))
    if checks.get("chain"):
        return str(checks["chain"])
    for key in ("from_note", "to_note"):
        note = row.get(key)
        if note:
            ch = parse_note(note).get("chain")
            if ch:
                return str(ch)
    return "sol"


@topic("model.fly", every=15)
def fly(params: dict) -> dict:
    mk = market_param(params)
    f = _fly_status() if mk.chain == "sol" else _fly_status(mk)
    rp, _ = setting(mk.replay_key); running = _fly_running(f)
    out: dict = {"running": running, "frozen": bool(f.get("learning_frozen")), "runner_alive": runtime.sup().alive("runner"), "replay": None, "live": None,
                 "detail": None, "updates": [], "rollbacks": [], "bootstrap": _fly_bootstrap(mk.chain), "chain": mk.chain, "chain_name": mk.name,
                 "versions": _chain_versions(mk.chain)}
    if rp:
        ev, rnd, fr = rp.get("evaluation") or {}, rp.get("random") or {}, rp.get("frozen") or {}
        out["replay"] = {"passed": bool(rp.get("passed")), "reason": rp.get("reason"), "n": ev.get("n"), "mean": ev.get("mean"), "random_mean": rnd.get("mean"),
                         "frozen_mean": fr.get("mean"), "days_positive": ev.get("days_positive"), "days": ev.get("days"), "alpha": f"{rp.get('alpha') or 0:g}",
                         "half_life": f"{rp['half_life_days']:g} days" if rp.get("half_life_days") else "none",
                         "caption": (f"Bootstrapped for {rp.get('S')} and never retrained: every scored minute taught its mushroom body with the realized return two hours later. "
                                     f"Configuration chosen on {' → '.join(rp.get('selection_days') or ['—'])}, judged on {' → '.join(rp.get('evaluation_days') or ['—'])}.")}
    if running:
        ch = f.get("checks") or {}; sh = ch.get("shadow") or {}
        out["live"] = {"line": f.get("line"), "frozen_line": f.get("frozen_line"), "drift": f.get("drift"), "pending": f.get("pending"), "ic": ch.get("ic"),
                       "shadow_plastic": sh.get("mean_plastic"), "shadow_frozen": sh.get("mean_frozen"), "device": f.get("device"), "drift_max": DRIFT_MAX,
                       "per_strategy": _per_strategy(f) if "ic" not in ch and "shadow" not in ch else []}
        out["updates"] = list(reversed(q(
            "SELECT hour, n, mean_abs_delta, drift, ic FROM fly_updates "
            "WHERE COALESCE(detail->>'chain', 'sol') = %s ORDER BY hour DESC LIMIT 72",
            (mk.chain,),
        )))
        rb_rows = q(
            """SELECT r.ts, r.reason, r.checks, r.from_snapshot, r.to_snapshot,
                      sf.note AS from_note, st.note AS to_note
               FROM fly_rollbacks r
               LEFT JOIN brain_snapshots sf ON sf.id = r.from_snapshot
               LEFT JOIN brain_snapshots st ON st.id = r.to_snapshot
               ORDER BY r.id DESC LIMIT 200"""
        )
        out["rollbacks"] = [
            {"ts": r["ts"], "reason": r["reason"], "from_snapshot": r["from_snapshot"], "to_snapshot": r["to_snapshot"]}
            for r in rb_rows
            if _rollback_chain(r) == mk.chain
        ][:20]
    else:
        out["detail"] = f"Not trading: {f.get('detail') or 'the trading engine is stopped'}."
    return out


@action("model.fly_command")
def fly_command(body: dict) -> dict:
    """Pause / resume the fly's learning, or roll it back: queued for the running fly, applied at its next minute."""
    cmd = body.get("cmd")
    if cmd not in FLY_COMMANDS:
        raise ActionError(f"cmd must be one of {', '.join(FLY_COMMANDS)}", 400)
    mk = market_param(body)
    f = _fly_status() if mk.chain == "sol" else _fly_status(mk)
    if not _fly_running(f) or not (runtime.sup().alive("runner") or runs_elsewhere("runner")):
        raise ActionError("The fly is not running: start the trading engine first.")    # its status outlives a stopped engine
    from ...agent import fly_session
    if mk.chain == "sol":
        fly_session.send_command(cmd)
    else:
        fly_session.send_command(cmd, chain=mk.chain)
    return {"message": "Sent: applied at the next minute"}


@action("model.fly_rebootstrap")
def fly_rebootstrap(body: dict) -> dict:
    """The chain's selector retrains and teaches a new fly. Unlike the Streamlit button, this also starts the Trainer when it is off
    (as Retrain now does), so the request is not left waiting for someone to start it."""
    mk = market_param(body)
    pipeline.request_run(fly=True, reason="console", chain=mk.chain)
    started = _start_trainer()
    return {"message": f"Re-bootstrap requested for {mk.name}" + (": the Trainer was off and has been started." if started else "."),
            "chain": mk.chain}


@action("model.fly_reset")
def fly_reset(body: dict) -> dict:
    """Archive and clear the requested chain's fly paper book and everything it learned (ops/reset.reset_fly); never under a running engine —
    wherever it runs — and never while an engine starts (the same guard as the Safety page's resets)."""
    from ...ops import reset
    from .safety import engine_stopped, no_reset
    mk = market_param(body)
    engine_stopped("runner", "trading engine")
    with no_reset():
        engine_stopped("runner", "trading engine")
        r = reset.reset_fly(reason="console button", chain=mk.chain)
    return {"message": f"Archived to {r['archived_to']}", "archived_to": r["archived_to"], "rows": r.get("rows"), "chain": mk.chain}


# ---------------------------------------------------------------- Saved models, trainer log
@topic("model.history", every=30)
def history(params: dict) -> dict:
    from ...train import fly_selector
    snaps = q("SELECT id, ts, kind, note FROM brain_snapshots WHERE kind IN ('selector', 'fly_selector') ORDER BY id DESC LIMIT 30")
    runner_up = bool(runtime.sup().alive("runner") or runs_elsewhere("runner"))
    in_use: set[int] = set()
    for mk in markets.enabled():
        sel_m = _model_at_work(mk)
        if sel_m and sel_m.get("id") is not None:
            in_use.add(int(sel_m["id"]))
        if runner_up:
            fs = _fly_status() if mk.chain == "sol" else _fly_status(mk)
            if _fly_running(fs) and fs.get("bootstrap") is not None:
                try:
                    in_use.add(int(fs["bootstrap"]))
                except (TypeError, ValueError):
                    pass
    rows = []
    for r in snaps:
        m = parse_note(r["note"]); wf = m.get("walk_forward") or m.get("fly") or {}; rb = m.get("random_baseline") or m.get("random") or {}
        data = m.get("data") or {}
        ch = m.get("chain") or data.get("chain") or ("shared" if str(data.get("selector") or "").startswith("multi-") else "sol")
        ver_ch = ch if ch in markets.MARKETS else None
        sel = r["kind"] == "selector"; ok = is_current(m, chain=ver_ch) if sel else fly_selector.is_current(m, chain=ver_ch)
        ver = data.get("selector") if sel else data.get("fly")
        if not sel:
            cal = m.get("calibration") or {}
            wf, rb = {"n": cal.get("trades"), "mean": cal.get("mean")}, {}
        rows.append({"id": r["id"], "model": f"#{r['id']}", "type": "selector" if sel else "fly bootstrap", "chain": ch, "version": ver,
                     "saved": r["ts"], "data": "current" if ok else "outdated",
                     "trades": wf.get("n") if ok else None, "mean": (wf["mean"] * 100) if ok and wf.get("mean") is not None else None,
                     "random": (rb["mean"] * 100) if ok and rb.get("mean") is not None else None, "pf": wf.get("pf") if ok else None,
                     "deployed": (bool(m.get("deployable")) if sel else fly_selector.paper_admissible(m, chain=ver_ch)[0]) if ok else None, "in_use": r["id"] in in_use})
    return {"rows": rows}


@topic("model.trainer_log", every=5)
def trainer_log(params: dict) -> dict:
    return {"text": runtime.sup().log_tail("train", 40) or "(no log yet)"}

