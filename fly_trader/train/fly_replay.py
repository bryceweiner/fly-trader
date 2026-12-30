"""The proof before the fly trades: bootstrapped once, then left to learn from the market for weeks, on the corpus.

1. Decision points for the whole corpus with every strategy hold's labels (``train/decisions.build``); ``S`` = the
   ``start_day``-th day. The fly is bootstrapped for ``S`` (``fly_selector.bootstrap``: the selector's strategy stack,
   fitted on the days before ``S − 8`` only, teaches it once, one head per strategy on its own dopamine channel; each
   strategy calibrates its own line on the week before ``S``). The stack's walk-forward needs enough days in each of its
   two halves, so ``S`` is at least ``DEFAULT_START`` days in. Nothing is retrained after that.
2. Every tradable minute from ``S`` on, in time order, under every configuration of ``CONFIGS`` side by side (α, τ½;
   α = 0 is the frozen fly) — exactly what the live fly does each minute:
   a. tags whose labels are known (scored at ``t`` with ``t + the strategy's hold + 60 s`` ≤ now) are captured: the
      realized net return over that strategy's hold teaches only that strategy's channel (``brain/plastic.py``);
   b. at each UTC day boundary each strategy's line and sizing are recalibrated (``train/fly_calibrate.py``) on the
      frozen fly's scores of the minutes resolved in the last seven days and shared by every configuration, so the
      arms differ only in their weights (per-configuration lines once traded different slices: ``_recalibrate``);
   c. each strategy's candidate rows (the selector's trigger) are scored; only the rows a configuration would have
      traded (at or above its own line) teach it -- the candidate set is overwhelmingly losers and learning from it
      dragged every prediction toward that mean (brain/plastic.row_weights);
   d. every hour the rollback checks (``train/fly_governance.py``) are evaluated per strategy and counted, not acted on.
3. Each strategy's configuration is the one with the most total net profit on its own trades of the first half of the
   replay days (≥ 30 trades; plastic configurations beat frozen strictly to win). When multiple strategies select
   heterogeneous configurations under end-to-end ``D`` propagation, the combined ``D`` bank is evaluated in a coupled
   pass over the replay window so cross-strategy interactions through shared downstream pathways are measured honestly.
   The combined book (per row the strategy the fly's own decision picks, each position on its own hold) is judged on the
   second half against the frozen fly and random picks with the fly's gate. The verdict is stored in
   ``ui_settings['fly_replay']`` (with ``FLY_VERSION``); the live fly needs a passed verdict.
"""
from __future__ import annotations

import inspect
import json
import logging
import math
from dataclasses import dataclass
import threading
import time
from datetime import date, datetime, timezone

import numpy as np
import torch

from .. import config
from ..brain import device as brain_device, plastic
from ..db.apilog import record_event
from ..db.connection import transaction
from . import fly_calibrate, fly_governance as gov, fly_selector, selector
from . import progress as prog
from .decisions import DecisionSet, build, evaluate, random_trades, summarize, taken_idx

log = logging.getLogger(__name__)
KEY = "fly_replay"
DEFAULT_START = selector.WARMUP_DAYS + 2 * 35 + fly_selector.CALIB_DAYS + fly_selector.PURGE_DAYS    # 99: 5 weeks in each of the stack's walk-forward halves
START_DAY = DEFAULT_START
CHUNK = 2048
CONFIGS = [(0.0, math.inf)] + [(a, h) for a in (1e-4, 3e-4, 1e-3, 3e-3) for h in (1.0, 3.0, 7.0, 30.0)]
LABEL_LAG_S = 60.0           # a label is known once the exit minute has closed
HOUR_S, DAY_S = 3600.0, 86400.0
TRADES_DIR = config.BRAIN_DIR / "replay"
# The fly's gate asks whether its edge is real, not whether it traded a lot: selector.deploy_decision's 100-trade floor
# failed the teacher-matched fly (92 trades at +10.1 %, 58 % winners, PF 1.92) and passed the hungry one (1,607 at +2.0 %).
MIN_TRADES = 30              # enough trades for a mean to be judged at all (and for a configuration to be chosen)
EDGE_P = 0.05                # at most this chance, resampling whole days, that the mean per trade is zero or less
EDGE_RESAMPLES = 2000
RH_REPLAY_TRAIN_DAYS = 28    # days of its own a second chain's rows give the teacher before the bootstrap: the teacher fits only on days
#   before S − CALIB_DAYS − PURGE_DAYS (2026-10-06: 21 days from RH's first day left it 12 thin early days, a tenth of
#   September's volume; its RH picks dried up as the market grew and the matched fly line followed)


slot_key = fly_selector.slot_key


@dataclass
class Slots:
    """Per-chain lines (branch rh-memecoins): one line per (strategy, chain) slot, slot = strategy + NS × chain index.
    ``cidx_o``: each ordered row's chain index. Absent (a Solana-only replay), every slot is its strategy."""
    NS: int
    chains: list
    cidx_o: np.ndarray

    @property
    def n(self) -> int:
        return self.NS * len(self.chains)

    def strategy(self, slot: int) -> int:
        return slot % self.NS

    def chain(self, slot: int) -> str:
        return self.chains[slot // self.NS]

    def name(self, names: list[str], slot: int) -> str:
        return slot_key(names[self.strategy(slot)], self.chain(slot))


def _slots_of(slots: "Slots | None", NS: int) -> list[tuple[int, int, np.ndarray | None]]:
    """(slot, strategy, chain index or None) for every slot."""
    if slots is None:
        return [(s_, s_, None) for s_ in range(NS)]
    return [(sl, slots.strategy(sl), sl // NS) for sl in range(slots.n)]


def _day_start(t: float) -> float:
    return math.floor(t / DAY_S) * DAY_S


def _bank_update(bk: plastic.PlasticBank, tags, r: torch.Tensor, now: float, y_pred: torch.Tensor | None = None) -> dict:
    """Pass end-to-end ``y_pred`` to ``PlasticBank.update`` (tolerating 3-arg legacy monkeypatch spies in tests)."""
    sig_params = inspect.signature(bk.update).parameters
    if "y_pred" in sig_params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()):
        return bk.update(tags, r, now, y_pred=y_pred)
    log.debug("bank.update wrapper lacks y_pred parameter; calling 3-arg signature")
    return bk.update(tags, r, now)


def _eval_tags_e2e(fly, bk: plastic.PlasticBank, X_all: np.ndarray, tags: plastic.Tags, teacher_mode: bool) -> torch.Tensor:
    """Compute end-to-end predictions [C, B] for due ``tags`` with each active plastic config's ``D`` propagated
    through ``FlyNet._propagate(x, D=D)`` and read out with ``D=None`` (never double-counted)."""
    B = len(tags)
    y_dn_tag = tags.y_dn.to(bk.dev).float()
    u0_tag = tags.u0.to(bk.dev).float()
    with torch.no_grad():
        fr = bk.frozen(y_dn_tag, u0_tag, s=tags.s)
        y_pred = fr[None].repeat(bk.C, 1)
        active = [c for c in range(bk.C) if bool((bk.alpha[c] > 0.0).any()) and bool((bk.D[c] != 0).any())]
        if not active:
            return y_pred
        row_ids = np.array([int(row) for row, _ in tags.keys], dtype=np.int64)
        X_rows = X_all[row_ids]
        s_t = torch.as_tensor(tags.s, dtype=torch.long, device=bk.dev)
        ar = torch.arange(B, device=bk.dev)
        Y_0 = None
        if teacher_mode:
            Y_0, _, _ = fly.parts_all(X_rows)
        for c in active:
            Y_c, u_c, _k_c = fly.parts_all(X_rows, D=bk.D[c])
            y_c_s = Y_c[ar, s_t]
            y_eff = (y_dn_tag + (y_c_s - Y_0[ar, s_t])) if teacher_mode else y_c_s
            y_pred[c] = bk.frozen(y_eff, u_c, s=tags.s)
    return y_pred


def _draw_random(ds, test_mask: np.ndarray, n_picks: int, hold_s=None, returns=None) -> np.ndarray:
    """Call ``random_trades`` matching hold durations and clipped returns (tolerating 3-arg monkeypatch stubs in tests)."""
    sig_params = inspect.signature(random_trades).parameters
    if hold_s is not None and ("hold_s" in sig_params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())):
        return random_trades(ds, test_mask, n_picks, hold_s=hold_s, returns=returns)
    return random_trades(ds, test_mask, n_picks)


def _labels(ds: DecisionSet, hold_min: int) -> np.ndarray:
    return ds.fwd_h[hold_min] if hold_min in ds.fwd_h else ds.fwd_pess


def _apply_plastic_init(bank: plastic.PlasticBank, pi: dict | None) -> tuple[bool, dict | None]:
    """Apply deterministic bootstrap plasticity statistics to one chain's PlasticBank."""
    if not (pi and pi.get("nu")):
        return False, None
    bank.nu = float(pi["nu"])
    fill_info = None
    if config.FLY_FILL_PATHWAY and pi.get("fill") is not None:
        fill_mask = torch.as_tensor(pi["fill"], dtype=torch.bool, device=bank.dev)
        if tuple(fill_mask.shape) == tuple(bank.fill.shape):
            bank.fill = fill_mask & bank.learn
            if pi.get("nu_fill") is not None and len(pi["nu_fill"]) == bank.nu_fill.shape[0]:
                bank.nu_fill = torch.as_tensor(pi["nu_fill"], dtype=torch.float32, device=bank.dev)
            for s_k, rho in (pi.get("outcome_rate_x") or {}).items():
                s_i = int(s_k)
                if 0 <= s_i < bank.learn.shape[0]:
                    bank.alpha[:, bank.learn[s_i] & ~bank.fill[s_i]] *= float(rho)
                    if hasattr(bank, "_fill_rate_x") and s_i < len(bank._fill_rate_x):
                        bank._fill_rate_x[s_i] = float(rho)
            fill_info = {"source": "bootstrap", "compartments": pi.get("compartments"), "outcome_rate_x": pi.get("outcome_rate_x")}
    return True, fill_info


def verdict_key(chain: str | None = None) -> str:
    """The ui_settings key for ``chain``'s fly_replay verdict ('fly_replay' for Solana, 'fly_replay_<c>' for others)."""
    from .. import markets
    return markets.for_chain(chain).replay_key


def _default_start_day(n_days: int) -> int:
    """Choose the replay start day for a corpus of ``n_days`` days: ``DEFAULT_START`` (99) on long corpora (Solana),
    adapting smoothly on younger chains (e.g. 125-day RH -> 75, leaving 50 replay days while preserving >= 3-week
    walk-forward halves + warmup + calibration + purge)."""
    if n_days > DEFAULT_START + 28:
        return DEFAULT_START
    min_lead = selector.WARMUP_DAYS + 2 * 21 + fly_selector.CALIB_DAYS + fly_selector.PURGE_DAYS
    return min(DEFAULT_START, max(min_lead, int(n_days * 0.6)))


def run(days: int | None = None, start_day: int | None = None, configs: list | None = None, stop: threading.Event | None = None, device=None,
        ds: DecisionSet | None = None, fly=None, boot: dict | None = None, graph=None, save_verdict: bool = True, dump_trades: bool | None = None,
        only_chains: tuple | None = None, chain: str | None = None) -> dict:
    """The replay; ``ds``/``fly``/``boot`` may be given (tests, or a bootstrap already run). ``chain``: restrict build
    and stored verdict to one chain ('sol', 'rh', ...); all production runs pass ``chain`` explicitly so each chain is
    bootstrapped and replayed strictly on its own curve. ``dump_trades`` (default: as ``save_verdict``) writes the chosen
    book's trades to ``TRADES_DIR``; a study passes it without saving a verdict."""
    from .strategies import HOLDS_MIN, TB_HOLDS
    configs = [(float(a), float(h)) for a, h in (configs or CONFIGS)]
    if configs[0][0] != 0.0:
        configs = [(0.0, math.inf)] + configs                                          # configuration 0 is always the frozen fly
    t0 = time.time()
    if ds is None:
        from .. import markets
        from . import strategies
        target_chain = chain or "sol"
        mk = markets.for_chain(target_chain)
        train_win = days if days is not None else mk.train_days()
        load_days = (int(train_win) + strategies.ROLLING_WF_EVAL_DAYS + strategies.HOLDOUT_DAYS) if (train_win and int(train_win) > 0) else None
        prog.update(f"fly replay ({target_chain}): building decision points", 0, 1, force=True)
        ds = build(days=load_days, holds=HOLDS_MIN, tb_holds=TB_HOLDS, chain=target_chain)
        if train_win and int(train_win) > 0:
            ds.train_window_days = int(train_win)
        if (pf_bar := mk.pf_min()) is not None:
            ds.pf_min = pf_bar
    dl = ds.days
    if start_day is None:
        tw = getattr(ds, "train_window_days", None)
        min_replay_start = (int(tw) + 56 + fly_selector.CALIB_DAYS + fly_selector.PURGE_DAYS) if (tw and int(tw) > 0) else 0
        if min_replay_start and len(dl) > min_replay_start + 21:
            start_day = min_replay_start
        else:
            start_day = _default_start_day(len(dl))
        ch_all = ds.chains()
        if (ch_all != "sol").any():          # the other chain's evaluation needs training days of its own before it (RH_REPLAY_TRAIN_DAYS)
            first_other = min(ds.day[ch_all != "sol"])
            start_day = max(start_day, dl.index(first_other) + other_chain_lead() if first_other in dl else start_day)
    if len(dl) <= start_day + 2:
        raise RuntimeError(f"the corpus has {len(dl)} days; the replay needs more than {start_day + 2}")
    S = dl[start_day]
    if fly is None:
        fly, boot = fly_selector.bootstrap(ds, S, stop=stop, graph=graph, device=device)
        if fly is None:
            return {"stopped": True, **(boot or {})}
    boot = boot or {}
    names = fly.strategies; NS = len(names); holds_min = [int(fly.rules[k]["hold_min"]) for k in names]
    lags = [h * 60.0 + LABEL_LAG_S for h in holds_min]
    S_epoch = datetime(S.year, S.month, S.day, tzinfo=timezone.utc).timestamp()
    uni = selector.in_universe(ds.X, ds.cols, chain=getattr(ds, "chain", None), fee_rate=getattr(ds, "fee_rate", None),
                               farm_flag=getattr(ds, "farm_flag", None))
    hist_from = S_epoch - fly_calibrate.WINDOW_DAYS * DAY_S
    rows = np.flatnonzero(uni & (ds.ts >= hist_from))
    order = rows[np.argsort(ds.ts[rows], kind="stable")]
    ts_o = ds.ts[order]; n = len(order)
    live_from = int(np.searchsorted(ts_o, S_epoch, side="left"))                      # rows before it: history only (calibration seed)
    ch_o = ds.chains()[order]
    u_ch = sorted(set(ch_o.tolist()))
    chains = ((["sol"] if "sol" in u_ch else []) + [c for c in u_ch if c != "sol"]) or ["sol"]
    slots = Slots(NS, chains, np.array([chains.index(c) for c in ch_o], dtype=int)) if len(chains) > 1 else None
    learn_np, read_np = fly.net.learn.cpu().numpy(), fly.net.read.cpu().numpy()
    # Isolated per-chain PlasticBank and PendingTags matching live agent/fly_session.py (sol state.pt vs rh state_rh.pt).
    banks = {ch: plastic.PlasticBank(fly.net, configs, fly_selector.SCALE, learn=learn_np, read=read_np) for ch in chains}
    pendings = {ch: plastic.PendingTags(fly.net.n_kc, fly.net.k_active) for ch in chains}
    bank0 = banks[chains[0]]
    comp, _ = plastic.net_compartments(fly.net) if config.FLY_FILL_PATHWAY else (None, [])
    brain_device.empty_cache(bank0.dev); chunk = fly.net.batch_rows(ceiling=CHUNK)   # the bootstrap's workspace goes back; rows per batch from the device's memory
    log.info("fly replay on %s: %d rows per batch, chains %s (isolated plastic banks)", brain_device.describe(bank0.dev), chunk, chains)
    C = bank0.C
    scores = np.full((C, NS, n), np.nan, np.float32)
    NSL = slots.n if slots else NS
    ch0 = chains[0]
    slot_chain = lambda sl: chains[sl // NS] if slots else ch0
    slot_line = lambda sl: fly.line_for(names[sl % NS], slot_chain(sl))
    slot_size = lambda sl: list(fly.sizing_for(names[sl % NS], slot_chain(sl)))
    slot_name = lambda sl: slot_key(names[sl % NS], slot_chain(sl))
    boot_slot_init = [slot_line(sl) for sl in range(NSL)]
    lines = np.array([list(boot_slot_init)] * C, dtype=np.float64); sizings = [[slot_size(sl) for sl in range(NSL)] for _ in range(C)]
    line_log: dict = {}; size_log: dict = {slot_name(sl): [(-math.inf, slot_size(sl))] for sl in range(NSL)}
    allowed = None
    if fly_calibrate.RULE == "match":           # the teacher's own decisions over every row, for the window's trade budget
        if getattr(fly, "teacher", None) is None:
            raise RuntimeError("the match calibration rule needs the bootstrap's teacher (fly.teacher)")
        prog.update("fly replay: the teacher's decisions for the match rule", 0, 1, force=True)
        allowed = fly_selector.teacher_allowed(fly.teacher, ds.X[order], ds.ts[order], names)
    gate = None
    if config.FLY_TEACHER_GATE and allowed is not None:        # the fly buys only what its teacher buys, as the live fly (agent/fly_session._gated)
        gate = np.zeros((len(ds.y), NS), bool); gate[order] = allowed
    tsc = None
    if config.FLY_SCORE == "teacher":                         # it scores as its teacher plus its learned correction (agent/fly_session._score)
        if not hasattr(getattr(fly, "teacher", None), "raw_scores"):
            raise RuntimeError("FLY_SCORE=teacher needs the bootstrap's teacher stack (fly.teacher)")
        prog.update("fly replay: the teacher's scores, the fly's starting point", 0, 1, force=True)
        tsc = fly.teacher.raw_scores(ds.X[order], ds.ts[order], names)
    labels = [torch.tensor(_labels(ds, h), dtype=torch.float32) for h in holds_min]
    starts = np.flatnonzero(np.r_[True, ts_o[1:] != ts_o[:-1]]); ends = np.r_[starts[1:], n]
    day_done = _day_start(ts_o[live_from]) if live_from < n else None
    next_gov = (ts_o[live_from] + HOUR_S) if live_from < n else None
    gov_counts = {(ch, c, s): {"shadow": 0, "ic": 0, "drift": 0, "any": 0, "checks": 0} for ch in chains for c in range(C) for s in range(NS)}
    learn: dict = {}                     # per UTC day, per configuration: what the mushroom body actually did
    nu_set = False; g = 0; n_updates = 0; fill_info = None
    pi = getattr(fly, "plastic_init", None)
    if pi and pi.get("nu"):
        for ch in chains:
            ok_pi, fi = _apply_plastic_init(banks[ch], pi)
            nu_set = nu_set or ok_pi
            if fi is not None:
                fill_info = fi
    fly.net.eval()
    while g < len(starts):
        if stop is not None and stop.is_set():
            return {"stopped": True}
        g1 = g; rows_in = 0
        while g1 < len(starts) and rows_in < chunk:
            rows_in += ends[g1] - starts[g1]; g1 += 1
        a, b = starts[g], ends[g1 - 1]
        Y, u0, k = fly.parts_all(ds.X[order[a:b]]); trig = fly.triggers(ds.X[order[a:b]], ds.cols)
        if not nu_set:
            for ch in chains:
                banks[ch].estimate_nu(Y[:, 0], u0, k)
                if config.FLY_FILL_PATHWAY:
                    fi = {"source": "replay_first_batch", "chosen": banks[ch].choose_fill(u0, k, comp, config.FLY_FILL_RANGE)}
                    if fill_info is None:
                        fill_info = fi
            nu_set = True
        for gi in range(g, g1):
            s0, s1 = starts[gi], ends[gi]; now = float(ts_o[s0]); lo, hi = s0 - a, s1 - a
            if s0 >= live_from:
                for ch in chains:
                    banks[ch].decay_to(now)
                    tags = pendings[ch].pop_due(now, device=banks[ch].dev)
                    if tags is not None:
                        r_vals = np.array([float(labels[s_][row]) for row, s_ in tags.keys], dtype=np.float64)
                        ok_r = np.isfinite(r_vals)
                        if not ok_r.all():
                            log.warning("fly replay (%s): dropping %d/%d due tags with non-finite labels", ch, int((~ok_r).sum()), len(tags))
                            if not ok_r.any():
                                tags = None
                            else:
                                tags = tags.subset(ok_r)
                                r_vals = r_vals[ok_r]
                        if tags is not None:
                            r = torch.tensor(r_vals, dtype=torch.float32)
                            y_pred = _eval_tags_e2e(fly, banks[ch], ds.X, tags, tsc is not None)
                            _learn_add(learn, now, _bank_update(banks[ch], tags, r, now, y_pred=y_pred)); n_updates += len(tags)
                if day_done is not None and _day_start(now) > day_done:
                    day_done = _day_start(now)
                    _recalibrate(ds, order, ts_o, scores, lines, sizings, now, lags, holds_min, line_log, size_log=size_log, names=names, allowed=allowed,
                                 slots=slots, chain=ch0)
                if next_gov is not None and now >= next_gov:
                    next_gov = now + HOUR_S
                    _governance(ds, order, ts_o, scores, lines, line_log, banks, now, lags, holds_min, gov_counts, slots=slots, gate=gate)
            for s_ in range(NS):
                loc = np.flatnonzero(trig[lo:hi, s_])
                if tsc is not None:
                    loc = loc[np.isfinite(tsc[s0 + loc, s_])]           # a candidate the teacher scores (its own trigger fired)
                if not len(loc):
                    continue
                if len(chains) == 1:
                    groups = ((chains[0], loc),)
                else:
                    loc_ch = ch_o[s0 + loc]
                    groups = tuple((ch, loc[loc_ch == ch]) for ch in chains if (loc_ch == ch).any())
                for ch, g_loc in groups:
                    bk = banks[ch]
                    if s0 >= live_from:
                        bk.decay_to(now)
                    li = torch.as_tensor(lo + g_loc, device=Y.device)
                    sv = np.full(len(g_loc), s_)
                    y = (bk.head_for(torch.as_tensor(tsc[s0 + g_loc, s_], dtype=torch.float32, device=bk.dev), u0[li], s=sv)
                         if tsc is not None else Y[li, s_])                   # frozen = the teacher's score exactly; learning adds to it
                    with torch.no_grad():
                        fr = bk.frozen(y, u0[li], s=sv)
                        sc = fr[None].repeat(bk.C, 1)
                        active_cfg = [c for c in range(bk.C) if bool((bk.alpha[c] > 0.0).any()) and bool((bk.D[c] != 0).any())]
                        if active_cfg:
                            X_loc = ds.X[order[s0 + g_loc]]
                            for c in active_cfg:
                                # End-to-end propagation of plastic KC->MBON weights D through FlyNet._propagate; readout uses D=None.
                                Y_p, u_p, _k_p = fly.parts_all(X_loc, D=bk.D[c])
                                y_eff = (y + (Y_p[:, s_] - Y[li, s_])) if tsc is not None else Y_p[:, s_]
                                sc[c] = bk.frozen(y_eff, u_p, s=sv)
                    scores[:, s_, s0 + g_loc] = sc.float().cpu().numpy()
                    if s0 >= live_from:
                        if gate is not None:     # gated: each config learns from the teacher trades it actually took (post-veto)
                            al = torch.as_tensor(allowed[s0 + g_loc, s_], dtype=torch.bool, device=sc.device)[None]
                            vetoed = sc < (sc[0:1] - config.FLY_LEARNED_VETO)
                            w = torch.where(al & ~vetoed, 1.0, 0.0).to(sc.dtype)
                        else:
                            ln = lines[:, s_] if slots is None else lines[:, s_ + NS * slots.cidx_o[s0 + g_loc]]      # each row against its chain's line
                            w = plastic.row_weights(sc, torch.tensor(ln, dtype=sc.dtype, device=sc.device))
                        keep = np.flatnonzero((w > 0).any(0).cpu().numpy())      # a row no configuration would trade teaches none of them
                        if len(keep):
                            kl = g_loc[keep]; ki = torch.as_tensor(lo + kl, device=Y.device); kk = torch.as_tensor(keep, device=y.device)
                            pendings[ch].push([(int(order[s0 + j]), s_) for j in kl], ts_o[s0 + kl], now + lags[s_],
                                              y[kk], u0[ki], k[ki], w[:, torch.as_tensor(keep, device=w.device)], s=s_)
        if g == 0 or (g1 // 50) != (g // 50):
            dr = [round(max(float(banks[ch].drift()[c]) for ch in chains), 4) for c in range(C)]
            prog.update("fly replay: learning from the market", int(b), n, day=str(datetime.fromtimestamp(float(ts_o[b - 1]), timezone.utc).date()),
                        updates=n_updates, pending=sum(len(p) for p in pendings.values()), drift=dr, eta_s=(n - b) * (time.time() - t0) / max(b, 1))
        g = g1

    def _coupled_eval_chain(ch: str, choice_ch: list[int]) -> np.ndarray | None:
        """Coupled end-to-end replay pass for heterogeneous per-strategy configs on ``ch`` (MED-20): evolves one
        combined ``select_per_strategy(choice_ch)`` bank so cross-strategy E2E ``D`` propagation matches live."""
        if NS <= 1 or len(set(choice_ch)) <= 1:
            return None
        bk_c = banks[ch].select_per_strategy(choice_ch)
        bk_c.D.zero_(); bk_c.t_last = None
        pend_c = plastic.PendingTags(fly.net.n_kc, fly.net.k_active)
        sc_c = np.full((NS, n), np.nan, np.float32)
        sc_c[:, :live_from] = scores[0, :, :live_from]
        ch_idx = chains.index(ch) if slots is not None else None
        g_c = int(np.searchsorted(starts, live_from, side="left"))
        while g_c < len(starts):
            if stop is not None and stop.is_set():
                return None
            g1_c = g_c; rows_c = 0
            while g1_c < len(starts) and rows_c < chunk:
                rows_c += ends[g1_c] - starts[g1_c]; g1_c += 1
            a_c, b_c = starts[g_c], ends[g1_c - 1]
            Y_c, u0_c, k_c = fly.parts_all(ds.X[order[a_c:b_c]]); trig_c = fly.triggers(ds.X[order[a_c:b_c]], ds.cols)
            for gi_c in range(g_c, g1_c):
                s0_c, s1_c = starts[gi_c], ends[gi_c]; now_c = float(ts_o[s0_c]); lo_c, hi_c = s0_c - a_c, s1_c - a_c
                bk_c.decay_to(now_c)
                tags_c = pend_c.pop_due(now_c, device=bk_c.dev)
                if tags_c is not None:
                    r_vals = np.array([float(labels[s_][row]) for row, s_ in tags_c.keys], dtype=np.float64)
                    ok_r = np.isfinite(r_vals)
                    if not ok_r.all():
                        if not ok_r.any():
                            tags_c = None
                        else:
                            tags_c = tags_c.subset(ok_r); r_vals = r_vals[ok_r]
                    if tags_c is not None:
                        r_t = torch.tensor(r_vals, dtype=torch.float32)
                        yp_c = _eval_tags_e2e(fly, bk_c, ds.X, tags_c, tsc is not None)
                        _bank_update(bk_c, tags_c, r_t, now_c, y_pred=yp_c)
                for s_ in range(NS):
                    loc_c = np.flatnonzero(trig_c[lo_c:hi_c, s_])
                    if tsc is not None:
                        loc_c = loc_c[np.isfinite(tsc[s0_c + loc_c, s_])]
                    if len(chains) > 1:
                        loc_c = loc_c[ch_o[s0_c + loc_c] == ch]
                    if not len(loc_c):
                        continue
                    bk_c.decay_to(now_c)
                    li_c = torch.as_tensor(lo_c + loc_c, device=Y_c.device)
                    sv_c = np.full(len(loc_c), s_)
                    y_c = (bk_c.head_for(torch.as_tensor(tsc[s0_c + loc_c, s_], dtype=torch.float32, device=bk_c.dev), u0_c[li_c], s=sv_c)
                           if tsc is not None else Y_c[li_c, s_])
                    with torch.no_grad():
                        fr_c = bk_c.frozen(y_c, u0_c[li_c], s=sv_c)
                        if bool((bk_c.alpha[0] > 0.0).any()) and bool((bk_c.D[0] != 0).any()):
                            X_loc_c = ds.X[order[s0_c + loc_c]]
                            Yp_c, up_c, _kp_c = fly.parts_all(X_loc_c, D=bk_c.D[0])
                            ye_c = (y_c + (Yp_c[:, s_] - Y_c[li_c, s_])) if tsc is not None else Yp_c[:, s_]
                            sc_row = bk_c.frozen(ye_c, up_c, s=sv_c)[None]
                        else:
                            sc_row = fr_c[None]
                    sc_c[s_, s0_c + loc_c] = sc_row[0].float().cpu().numpy()
                    if gate is not None:
                        al_c = torch.as_tensor(allowed[s0_c + loc_c, s_], dtype=torch.bool, device=sc_row.device)[None]
                        vetoed_c = sc_row < (fr_c[None] - config.FLY_LEARNED_VETO)
                        w_c = torch.where(al_c & ~vetoed_c, 1.0, 0.0).to(sc_row.dtype)
                    else:
                        sl_c = s_ if ch_idx is None else (s_ + NS * ch_idx)
                        ln_now = float(_line_at(line_log, (0, sl_c), np.array([now_c]), boot_slot_init[sl_c])[0])
                        w_c = plastic.row_weights(sc_row, torch.tensor([ln_now], dtype=sc_row.dtype, device=sc_row.device))
                    keep_c = np.flatnonzero((w_c > 0).any(0).cpu().numpy())
                    if len(keep_c):
                        kl_c = loc_c[keep_c]; ki_c = torch.as_tensor(lo_c + kl_c, device=Y_c.device); kk_c = torch.as_tensor(keep_c, device=y_c.device)
                        pend_c.push([(int(order[s0_c + j]), s_) for j in kl_c], ts_o[s0_c + kl_c], now_c + lags[s_],
                                    y_c[kk_c], u0_c[ki_c], k_c[ki_c], w_c[:, torch.as_tensor(keep_c, device=w_c.device)], s=s_)
            g_c = g1_c
        return sc_c

    do_dump = save_verdict if dump_trades is None else bool(dump_trades)
    return _verdict(ds, order, ts_o, live_from, scores, line_log, configs, banks, gov_counts, boot, S, save_verdict, time.time() - t0, fly, names, holds_min, lines, learn,
                    size_log=size_log, dump_trades=do_dump, slots=slots, only_chains=only_chains, teacher_gate=gate,
                    fill_info=fill_info, coupled_eval_fn=_coupled_eval_chain, stop=stop)


def _learn_add(learn: dict, now: float, st: dict) -> None:
    """Accumulate one update's statistics per UTC day, per configuration. A replay that leaves no record of its own
    learning cannot say why learning helped or hurt — which is how a degrading fly went unexplained for two runs."""
    if not st or not st.get("n"):
        return
    n = int(st["n"]); d = datetime.fromtimestamp(now, timezone.utc).date()
    e = learn.setdefault(d, {"n": 0, "delta": None, "abs": None, "step": None, "capped": None, "drift": None})
    e["n"] += n
    for key, src, scale in (("delta", "mean_delta", n), ("abs", "mean_abs_delta", n), ("step", "step", 1)):
        v = [float(x) * scale for x in st[src]]
        e[key] = v if e[key] is None else [a + b for a, b in zip(e[key], v)]
    cap = [int(bool(x)) for x in st["capped"]]
    e["capped"] = cap if e["capped"] is None else [a + b for a, b in zip(e["capped"], cap)]
    e["drift"] = [float(x) for x in st["drift"]]


def _learning_series(learn: dict) -> list:
    """The per-day series for the verdict: mean delta (how wrong it was), step size, and drift from the bootstrap."""
    out = []
    for d in sorted(learn):
        e = learn[d]; n = max(e["n"], 1)
        out.append({"day": str(d), "n": e["n"],
                    "mean_delta": [round(x / n, 6) for x in (e["delta"] or [])],
                    "mean_abs_delta": [round(x / n, 6) for x in (e["abs"] or [])],
                    "step": [round(x, 8) for x in (e["step"] or [])],
                    "capped": e["capped"] or [], "drift": [round(x, 5) for x in (e["drift"] or [])]})
    return out


def _window(ts_o: np.ndarray, now: float, lag: float, span_s: float) -> tuple[int, int]:
    """Positions of the rows whose labels resolved in (now − span, now]."""
    return int(np.searchsorted(ts_o, now - span_s - lag, side="right")), int(np.searchsorted(ts_o, now - lag, side="right"))


def _line_at(line_log: dict, key, ts: np.ndarray, default: float) -> np.ndarray:
    """The line (configuration, strategy) ``key`` had in force when each row was scored."""
    log_c = line_log.get(key) or []
    if not log_c:
        return np.full(len(ts), default)
    at = np.array([t for t, _ in log_c]); vals = np.array([v for _, v in log_c])
    i = np.searchsorted(at, ts, side="right") - 1
    return np.where(i >= 0, vals[np.clip(i, 0, None)], default)


def _recalibrate(ds, order, ts_o, scores, lines, sizings, now, lags, holds_min, line_log, size_log: dict | None = None, names=None,
                 allowed: np.ndarray | None = None, slots: Slots | None = None, chain: str | None = None) -> None:
    """One line and sizing per strategy, calibrated on the frozen fly's scores and shared by every configuration.

    Until 2026-09-22 each configuration calibrated its own. With the plastic and frozen weights no more than 5 % apart,
    the frozen arm still took 4,216 selection-half trades to the chosen arm's 2,609: the arms traded different slices
    because of their lines, so "plastic beats frozen" measured line calibration, not plasticity. A shared line leaves
    the weights as the only difference between arms, which is the question the replay exists to answer."""
    default_ch = chain or (str(ds.chains()[order[0]]) if (hasattr(ds, "chains") and len(order)) else "sol")
    for sl, s_, ci in _slots_of(slots, len(lags)):
        lag, H = lags[s_], holds_min[s_]
        a, b = _window(ts_o, now, lag, fly_calibrate.WINDOW_DAYS * DAY_S)
        rows = order[a:b]; y = _labels(ds, H)[rows]
        sc = scores[0, s_, a:b]; has = np.isfinite(sc)
        if ci is not None:
            has = has & (slots.cidx_o[a:b] == ci)                    # this chain's rows only: its own line and budget
        target = None
        if allowed is not None:                  # the teacher's trades over the same window: the match rule's budget
            al = allowed[a:b, s_][has] & np.isfinite(y[has])
            target = len(taken_idx(ds.ts[rows[has]], ds.mint[rows[has]], H * 60.0, np.flatnonzero(al)))
        cal = fly_calibrate.calibrate(ds.ts[rows[has]], ds.mint[rows[has]], H * 60.0, sc[has], y[has], prev_line=float(lines[0, sl]), prev_sizing=sizings[0][sl],
                                      rule=fly_calibrate.RULE, target_trades=target)
        for c in range(lines.shape[0]):
            key = (c, sl)
            if key not in line_log:
                line_log[key] = [(-math.inf, float(lines[c, sl]))]
            lines[c, sl] = cal.line; sizings[c][sl] = cal.sizing
            line_log[key].append((now, float(cal.line)))
        if size_log is not None and names is not None:       # shared by every configuration, like the line
            ch_sl = slots.chain(sl) if slots is not None else default_ch
            size_log.setdefault(slot_key(names[s_], ch_sl), []).append((now, list(cal.sizing)))


def _governance(ds, order, ts_o, scores, lines, line_log, bank, now, lags, holds_min, counts, slots: Slots | None = None,
                gate: np.ndarray | None = None) -> None:
    from .strategies import RANDOM_REMOVAL_CAP
    is_dict = isinstance(bank, dict)
    default_ch = next(iter(bank)) if is_dict else "sol"
    for sl, s_, ci in _slots_of(slots, len(lags)):
        ch = slots.chains[ci] if (slots is not None and ci is not None) else default_ch
        bk = bank[ch] if is_dict else bank
        lag, H = lags[s_], holds_min[s_]
        a3, b3 = _window(ts_o, now, lag, gov.SHADOW_DAYS * DAY_S); a1, b1 = _window(ts_o, now, lag, gov.IC_HOURS * HOUR_S)
        r3 = order[a3:b3]; r1 = order[a1:b1]; y = _labels(ds, H)
        lf = _line_at(line_log, (0, sl), ts_o[a3:b3], float(lines[0, sl]))
        sf = scores[0, s_, a3:b3]
        if ci is not None:                                       # this chain's rows: the others are judged against their own lines
            other3 = slots.cidx_o[a3:b3] != ci; sf = np.where(other3, np.nan, sf)
        if gate is not None:
            g3 = gate[r3, s_] & (True if ci is None else ~other3)
            rf = y[r3][taken_idx(ds.ts[r3], ds.mint[r3], H * 60.0, np.flatnonzero(g3 & np.isfinite(y[r3])))]
        else:
            rf = gov.picks_returns(ds.ts[r3], ds.mint[r3], H * 60.0, np.nan_to_num(sf, nan=-np.inf), lf, y[r3])
        drift = bk.drift(s_).tolist() if bk.learn.shape[0] > 1 else bk.drift().tolist()
        for c in range(1, lines.shape[0]):
            lc = _line_at(line_log, (c, sl), ts_o[a3:b3], float(lines[c, sl]))
            sc3 = scores[c, s_, a3:b3]
            if ci is not None:
                sc3 = np.where(other3, np.nan, sc3)
            if gate is not None:
                veto3 = np.isfinite(sc3) & np.isfinite(sf) & (sc3 < sf - config.FLY_LEARNED_VETO)
                rp = y[r3][taken_idx(ds.ts[r3], ds.mint[r3], H * 60.0, np.flatnonzero(g3 & ~veto3 & np.isfinite(y[r3])))]
            else:
                sc3_n = np.nan_to_num(sc3, nan=-np.inf)
                rp = gov.picks_returns(ds.ts[r3], ds.mint[r3], H * 60.0, sc3_n, lc, y[r3])
            s1 = scores[c, s_, a1:b1]; f1 = scores[0, s_, a1:b1]; has = np.isfinite(s1) & np.isfinite(f1)
            if ci is not None:
                has = has & (slots.cidx_o[a1:b1] == ci)
            out = gov.check((rp, rf), (s1[has], y[r1][has]), drift[c], ic_frozen_rows=(f1[has], y[r1][has]),
                            return_cap=RANDOM_REMOVAL_CAP)   # as live: against the frozen shadow (memecoin cap)
            ck = (ch, c, s_) if (ch, c, s_) in counts else (c, s_)
            counts[ck]["checks"] += 1
            for t in out["triggers"]:
                counts[ck][t] += 1
            counts[ck]["any"] += bool(out["triggers"])


def _arm(ds, order, ts_o, scores_cs, line_log, key, default_line, mask_pos, slots: Slots | None = None, slot_defaults=None) -> tuple[np.ndarray, np.ndarray]:
    """Full-length (N) scores and per-row lines of (configuration, strategy) ``key`` on ``mask_pos`` (NaN elsewhere); with
    ``slots`` each row gets its own chain's line (``slot_defaults``: the bootstrap line per chain)."""
    S_full = np.full(len(ds.y), np.nan); L_full = np.full(len(ds.y), np.inf)
    pos = np.flatnonzero(mask_pos & np.isfinite(scores_cs))
    S_full[order[pos]] = scores_cs[pos]
    if slots is None:
        L_full[order[pos]] = _line_at(line_log, key, ts_o[pos], default_line)
    else:
        c, s_ = key
        for ci in range(len(slots.chains)):
            pc = pos[slots.cidx_o[pos] == ci]
            L_full[order[pc]] = _line_at(line_log, (c, s_ + slots.NS * ci), ts_o[pc], slot_defaults[ci])
    return S_full, L_full


def _gated_ok(ds, order, ts_o, scores, line_log, c: int, s_: int, Sf, Lf, mask_pos, gate, slots: Slots | None, slot_defaults, boot_line) -> np.ndarray:
    """Rows configuration ``c`` trades for strategy ``s_``: its line without a gate; with one, the teacher's own decisions
    (``gate``) minus the learned vetoes (its score more than FLY_LEARNED_VETO below the frozen fly's, configuration 0)."""
    if gate is None:
        return Sf >= Lf
    in_mask = np.zeros(len(ds.y), bool); in_mask[order[mask_pos]] = True
    S0, _ = _arm(ds, order, ts_o, scores[0, s_], line_log, (0, s_), boot_line, mask_pos, slots, slot_defaults)
    veto = np.isfinite(Sf) & np.isfinite(S0) & (Sf < S0 - config.FLY_LEARNED_VETO)
    return gate[:, s_] & in_mask & ~veto


def _book(ds, order, ts_o, scores, line_log, choice: list[int] | dict[str, list[int]], boot_lines: list[float], holds_min, mask_pos, detail: bool = False,
          slots: Slots | None = None, boot_slot_lines=None, gate: np.ndarray | None = None, size_log: dict | None = None,
          names: list[str] | None = None, combine: str = "score"):
    """The combined book of the per-strategy choices (flat list, or per-chain dict): per row, among the strategies
    at/above their line in force, the one with the largest margin (or band Kelly fraction when ``combine == 'kelly'``
    and ``size_log`` is provided); returns (pick, per-row hold s, per-row return), and with ``detail`` also (per-row
    strategy index or -1, per-row margin over its line)."""
    from ..agent import sizing
    N = len(ds.y); key = np.full(N, -np.inf); pick = np.zeros(N, bool); hold = np.zeros(N); ret = np.full(N, np.nan, np.float32); who = np.full(N, -1)
    margin_out = np.full(N, -np.inf)
    row_chain = ds.chains()
    if isinstance(choice, dict):
        ch_o = row_chain[order]
        groups = [(ch_choice, mask_pos & (ch_o == ch)) for ch, ch_choice in choice.items()]
    else:
        groups = [(choice, mask_pos)]
    use_kelly = (combine == "kelly" and bool(size_log) and bool(names))
    for ch_choice, m_pos in groups:
        if not np.any(m_pos):
            continue
        for s_, c in enumerate(ch_choice):
            sd = [boot_slot_lines[s_ + slots.NS * ci] for ci in range(len(slots.chains))] if slots else None
            Sf, Lf = _arm(ds, order, ts_o, scores[c, s_], line_log, (c, s_), boot_lines[s_], m_pos, slots, sd)
            lab = _labels(ds, holds_min[s_])
            ok = _gated_ok(ds, order, ts_o, scores, line_log, c, s_, Sf, Lf, m_pos, gate, slots, sd, boot_lines[s_]) & np.isfinite(lab)   # no label: not a trade
            raw_m = np.where(np.isfinite(Sf - Lf), Sf - Lf, 0.0)
            if use_kelly:
                kv = np.full(N, -np.inf)
                for i in np.flatnonzero(ok):
                    skey = slot_key(names[s_], row_chain[i])
                    tab = _table_at(size_log.get(skey, []), float(ds.ts[i]))
                    kv[i] = float(((sizing.band_for(tab, float(raw_m[i])) or {}).get("kelly")) or 0.0) + 1e-9 * float(raw_m[i])
                m = kv
            else:
                m = np.where(ok, raw_m, -np.inf)
            take = ok & (m > key)
            key = np.where(take, m, key); margin_out = np.where(take, raw_m, margin_out); pick |= ok; who = np.where(take, s_, who)
            hold = np.where(take, holds_min[s_] * 60.0, hold); ret = np.where(take, lab, ret)
    return (pick, hold, ret, who, margin_out) if detail else (pick, hold, ret)


def _table_at(log_s: list, t: float) -> list:
    """The sizing table in force at ``t`` (the last recalibration at or before it)."""
    cur = log_s[0][1] if log_s else []
    for t0, tab in log_s:
        if t0 <= t:
            cur = tab
    return cur


def _dump_trades(ds, order, ts_o, scores, line_log, size_log, choice, boot_lines, holds_min, names, mask_pos, day_o, sel_days, slots: Slots | None = None,
                 boot_slot_lines=None, gate: np.ndarray | None = None, combine: str = "score") -> str | None:
    """The chosen book's trades over the replay's live days (one position per token, as ``evaluate`` counts them): entry
    time, token, strategy, margin over the line in force, hold, net return (at the label size), the pool's quote reserve,
    the half, and the sizing table in force — what ``agent/sizing.simulate_bankroll`` needs to replay a sizing rule on the
    fly's own out-of-sample trades. Written next to the verdict as ``data/brain/replay/trades_<S>.json``."""
    pick, hold, ret, who, margin = _book(ds, order, ts_o, scores, line_log, choice, boot_lines, holds_min, mask_pos, detail=True, slots=slots,
                                         boot_slot_lines=boot_slot_lines, gate=gate, size_log=size_log, names=names, combine=combine)
    row_chain = ds.chains()
    rows = np.flatnonzero(who >= 0)
    if not len(rows):
        return None
    tr = np.sort(taken_idx(ds.ts, ds.mint, np.where(hold > 0, hold, 60.0), rows))
    tr = tr[np.argsort(ds.ts[tr], kind="stable")]
    resq = np.expm1(ds.X[tr, ds.cols.index("log_liquidity_sol")].astype(np.float64)) / 2.0 if "log_liquidity_sol" in ds.cols else np.full(len(tr), np.nan)
    from .. import markets
    for c in sorted(set(row_chain[tr].tolist())):
        if c != "sol":
            resq = np.where(row_chain[tr] == c, resq * markets.for_chain(c).k(), resq)     # restore native reserve for EVM bankroll replays
    tables: list = []; tix: dict = {}
    def tab_id(tab):
        k = json.dumps(tab, sort_keys=True, default=str)
        if k not in tix:
            tix[k] = len(tables); tables.append(tab)
        return tix[k]
    sel = set(sel_days)
    key = lambda i: slot_key(names[int(who[i])], row_chain[i])
    trades = [{"ts": float(ds.ts[i]), "mint": str(ds.mint[i]), "strategy": names[int(who[i])], "chain": str(row_chain[i]), "margin": float(margin[i]),
               "hold_s": float(hold[i]), "ret": float(ret[i]), "resq": float(resq[k]), "half": "selection" if ds.day[i] in sel else "evaluation",
               "table": tab_id(_table_at(size_log.get(key(i), []), float(ds.ts[i])))} for k, i in enumerate(tr)]
    TRADES_DIR.mkdir(parents=True, exist_ok=True)
    path = TRADES_DIR / f"trades_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(prog._finite({"strategies": names, "tables": tables, "trades": trades}), default=str)); tmp.replace(path)
    return str(path)


def other_chain_lead() -> int:
    """Days from a second chain's first day to the bootstrap: its own training days, then the calibration week and purge."""
    return RH_REPLAY_TRAIN_DAYS + fly_selector.CALIB_DAYS + fly_selector.PURGE_DAYS


def merge_chains(row, out: dict, only_chains: tuple) -> dict:
    """The stored verdict with ``out``'s verdicts for ``only_chains`` put in; the other chains keep theirs (each with the
    replay start it was judged from). A stored verdict on other definitions is replaced whole."""
    old = (row["value"] if isinstance(row["value"], dict) else json.loads(row["value"])) if row else None
    if not old or not isinstance(out.get("data"), dict) or not selector.defs_match(old.get("data"), out["data"]) or "chains" not in old:
        return out
    chains = dict(old["chains"])
    for c in only_chains:
        if c in (out.get("chains") or {}):
            chains[c] = {**out["chains"][c], "S": str(out.get("S"))}
    merged = {**old, "chains": chains, "passed": any(v.get("passed") for v in chains.values()),
              "reason": "; ".join(f"{c}: {'passed' if v.get('passed') else 'failed'} — {v.get('reason')}" for c, v in chains.items())}
    merged.setdefault("rejudged", []).append({"chains": list(only_chains), "S": str(out.get("S")), "at": out.get("finished_at")})
    return merged


def _verdict(ds, order, ts_o, live_from, scores, line_log, configs, bank, gov_counts, boot, S, save_verdict, secs, fly, names, holds_min, lines, learn=None,
             size_log: dict | None = None, slots: Slots | None = None, only_chains: tuple | None = None, teacher_gate: np.ndarray | None = None,
             fill_info: dict | None = None, dump_trades: bool | None = None, coupled_eval_fn=None, stop: threading.Event | None = None) -> dict:
    from .strategies import RANDOM_REMOVAL_CAP
    days_r = sorted(set(ds.day[order[live_from:]].tolist()))
    sel_days, ev_days = days_r[: len(days_r) // 2], days_r[len(days_r) // 2:]
    day_o = ds.day[order]
    live_pos = np.arange(len(order)) >= live_from
    sel_pos = live_pos & np.isin(day_o, sel_days); ev_pos = live_pos & np.isin(day_o, ev_days)
    row_chain = ds.chains()
    ch_o = row_chain[order]
    chains = list(slots.chains) if slots is not None else [str(ch_o[0]) if len(ch_o) else (str(row_chain[0]) if len(row_chain) else "sol")]
    boot_lines = [fly.line_for(k, chains[0]) for k in names]
    NS = len(names)
    boot_slot = [fly.line_for(names[sl % NS], slots.chains[sl // NS]) for sl in range(slots.n)] if slots else None
    slot_def = lambda s_: [boot_slot[s_ + NS * ci] for ci in range(len(slots.chains))] if slots else None

    def _gov_for(ch_filter: str | None, c: int, s_: int):
        if ch_filter is not None and (ch_filter, c, s_) in gov_counts:
            return gov_counts[(ch_filter, c, s_)]
        if (c, s_) in gov_counts:
            return gov_counts[(c, s_)]
        agg = {"shadow": 0, "ic": 0, "drift": 0, "any": 0, "checks": 0}
        found = False
        for ch_ in chains:
            g = gov_counts.get((ch_, c, s_))
            if g:
                found = True
                for k_ in agg:
                    agg[k_] += int(g.get(k_, 0))
        return agg if found else None

    def _select_for(ch_filter: str | None) -> tuple[list[int], dict, bool, bool]:
        m_sel = sel_pos if ch_filter is None else (sel_pos & (ch_o == ch_filter))
        per = {}; ch_list = []
        for s_, name in enumerate(names):
            y = _labels(ds, holds_min[s_]); table = []
            for c, (alpha, hl) in enumerate(configs):
                Sf, Lf = _arm(ds, order, ts_o, scores[c, s_], line_log, (c, s_), boot_lines[s_], m_sel, slots, slot_def(s_))
                okc = _gated_ok(ds, order, ts_o, scores, line_log, c, s_, Sf, Lf, m_sel, teacher_gate, slots, slot_def(s_), boot_lines[s_])
                tr = taken_idx(ds.ts, ds.mint, holds_min[s_] * 60.0, np.flatnonzero(okc))
                r_raw = np.asarray(y[tr], dtype=np.float64)
                r_fin = r_raw[np.isfinite(r_raw)]
                r_clip = np.clip(r_fin, -1.0, RANDOM_REMOVAL_CAP)
                table.append({"config": c, "alpha": alpha, "half_life_days": hl if math.isfinite(hl) else None, "trades": int(len(r_clip)),
                              "total": float(r_clip.sum()), "mean": float(r_clip.mean()) if len(r_clip) else None,
                              "governance": _gov_for(ch_filter, c, s_)})
            # Include frozen (alpha == 0) in selection: a plastic config only wins if it meets MIN_TRADES and strictly beats
            # frozen on the selection half (otherwise frozen stays, never forcing a degrading alpha > 0).
            ok_all = [t for t in table if t["trades"] >= MIN_TRADES]
            ok_plastic = [t for t in ok_all if t["alpha"] > 0]
            frozen_t = table[0]
            if ok_plastic:
                best_p = max(ok_plastic, key=lambda t: t["total"])
                best = best_p["config"] if (frozen_t["trades"] < MIN_TRADES or best_p["total"] > frozen_t["total"]) else 0
            else:
                best = 0
            ch_list.append(best)
            is_p = bool(table[best]["alpha"] > 0)
            per[name] = {"configs": table, "chosen": table[best] if is_p else None, "alpha": table[best]["alpha"],
                         "half_life_days": table[best]["half_life_days"], "hold_min": holds_min[s_],
                         "plastic": is_p, "eligible": bool(ok_all)}
        return ch_list, per, any(v["eligible"] for v in per.values()), any(v["plastic"] for v in per.values())

    fly_combine = getattr(fly, "combine", "score")

    def judge_detail(ch, chain: str | None = None, *, scores_override: np.ndarray | None = None):
        """The evaluation half's book of configuration choice ``ch``: every chain together, or only ``chain``'s rows,
        matching each strategy's hold duration in the memecoin random baseline."""
        sc_use = scores if scores_override is None else scores_override
        pick, hold, ret = _book(ds, order, ts_o, sc_use, line_log, ch, boot_lines, holds_min, ev_pos, slots=slots,
                                boot_slot_lines=boot_slot, gate=teacher_gate, size_log=size_log, names=names, combine=fly_combine)
        test = np.zeros(len(ds.y), bool); test[order[ev_pos]] = True
        if chain is not None:
            test &= row_chain == chain
        ret_clip = np.where(np.isfinite(ret), np.clip(ret, -1.0, RANDOM_REMOVAL_CAP), np.nan)
        ev = evaluate(ds, np.where(pick, 1.0, np.nan), test & pick, 0.5, "fly", hold_s=hold, returns=ret_clip)
        tr = taken_idx(ds.ts, ds.mint, np.where(hold > 0, hold, 60.0), np.flatnonzero(test & pick & np.isfinite(ret_clip)))
        rnd_parts = []
        if len(tr):
            h_tr = hold[tr]
            for h_s in sorted(set(float(x) for x in h_tr if x > 0)):
                n_h = int(np.sum(h_tr == h_s))
                h_m = int(round(h_s / 60.0))
                lab_h = np.clip(np.asarray(_labels(ds, h_m), dtype=np.float64), -1.0, RANDOM_REMOVAL_CAP)
                rr = _draw_random(ds, test, n_h, hold_s=h_s, returns=lab_h)
                if len(rr):
                    rnd_parts.append(np.clip(np.asarray(rr, dtype=np.float64), -1.0, RANDOM_REMOVAL_CAP))
        if rnd_parts:
            rnd = summarize(np.concatenate(rnd_parts))
        else:
            rnd = summarize(np.clip(np.asarray(_draw_random(ds, test, max(1, int(ev["pooled"]["n"] or 1))), dtype=np.float64), -1.0, RANDOM_REMOVAL_CAP))
        ev["edge_p"] = edge_p(ret_clip[tr], ds.day[tr])
        return ev, rnd, ret_clip[tr], ds.day[tr]

    def judge(ch, chain: str | None = None):
        ev, rnd, _, _ = judge_detail(ch, chain)
        return ev, rnd

    # Selection-half choice across the full slice (kept invariant to evaluation-half labels for auditability).
    v_chain = chains[0] if len(chains) == 1 else "sol"
    choice_sel, per_sel, any_elig_sel, _ = _select_for(None)
    out = {"chain": v_chain, "S": str(S), "selection_days": [str(sel_days[0]), str(sel_days[-1])] if sel_days else None, "evaluation_days": [str(ev_days[0]), str(ev_days[-1])] if ev_days else None,
           "strategies": names, "per_strategy": per_sel, "configs": per_sel[names[0]]["configs"],
           "bootstrap": {k: boot.get(k) for k in ("lines", "calibration", "diagnostics", "gates_ok", "gate_failures")}, "data": fly_selector.verdict_version(v_chain),
           "secs": secs, "finished_at": datetime.now(timezone.utc).isoformat(), "learning": _learning_series(learn or {}), "fill_info": fill_info}
    ev0, rnd0, r0_all, d0_all = judge_detail([0] * NS)
    out["frozen"] = {**ev0["pooled"], "random": rnd0}

    # Per-chain selection, evaluation, and plastic -> frozen fallback: if a chain's chosen plastic config fails its
    # gate (e.g. fails plastic_beats_frozen or edge_p) while the frozen autonomous bootstrap passes all gates on that
    # chain, that chain cleanly falls back to alpha=0 (frozen) without dragging down or cross-contaminating other chains.
    out["chains"] = {}
    eff_choice_by_chain: dict[str, list[int]] = {}
    coupled_by_chain: dict[str, np.ndarray] = {}
    for ch in chains:
        choice_ch, per_ch, elig_ch, plast_ch = (choice_sel, per_sel, any_elig_sel, any(v["plastic"] for v in per_sel.values())) if len(chains) == 1 else _select_for(ch)
        e0, r0, rf_tr, df_tr = judge_detail([0] * NS, ch)
        p0, w0 = gate(e0["pooled"], r0, e0["edge_p"], frozen=e0["pooled"], is_plastic=False)
        fallback = False
        plastic_attempted = None
        pf_p = None
        used_coupled = False
        if not elig_ch:
            evc, rndc, pc, wc = e0, r0, False, f"no strategy made {MIN_TRADES} trades on the selection half"
            eff_ch = [0] * NS; eff_per = per_ch; is_plast_eff = False; p_beats_f = False
        elif plast_ch:
            coupled_sc = coupled_eval_fn(ch, choice_ch) if (coupled_eval_fn is not None and NS > 1 and len(set(choice_ch)) > 1) else None
            if stop is not None and stop.is_set():
                return {"stopped": True}
            if coupled_sc is not None:
                used_coupled = True
                evc, rndc, rp_tr, dp_tr = judge_detail([1] * NS, ch, scores_override=np.stack([scores[0], coupled_sc], axis=0))
            else:
                evc, rndc, rp_tr, dp_tr = judge_detail(choice_ch, ch)
            pf_p = paired_edge_p(rp_tr, dp_tr, rf_tr, df_tr)
            pf_p_gate = 1.0 if (pf_p is None and len(ev_days) >= 2) else pf_p
            pc, wc = gate(evc["pooled"], rndc, evc["edge_p"], frozen=e0["pooled"], is_plastic=True, plastic_vs_frozen_p=pf_p_gate)
            p_beats_f = bool((evc["pooled"]["mean"] or -1) > (e0["pooled"]["mean"] or -1) and pf_p is not None and pf_p <= EDGE_P)
            if pc:
                eff_ch = choice_ch; eff_per = per_ch; is_plast_eff = True
                if coupled_sc is not None:
                    coupled_by_chain[ch] = coupled_sc
            elif p0:
                fallback = True
                plastic_attempted = {"alpha": per_ch[names[0]]["alpha"], "half_life_days": per_ch[names[0]]["half_life_days"],
                                     "evaluation": evc["pooled"], "edge_p": evc.get("edge_p"), "paired_p": pf_p, "reason": wc}
                eff_ch = [0] * NS; is_plast_eff = False
                eff_per = {k: {**v, "selected_alpha": v["alpha"], "selected_half_life_days": v["half_life_days"],
                               "alpha": 0.0, "half_life_days": None, "plastic": False}
                           for k, v in per_ch.items()}
                evc, rndc, pc = e0, r0, True
                wc = f"fell back to frozen bootstrap ({w0}); plastic failed: {wc}"
            else:
                eff_ch = choice_ch; eff_per = per_ch; is_plast_eff = True
                if coupled_sc is not None:
                    coupled_by_chain[ch] = coupled_sc
        else:
            evc, rndc, pc, wc = e0, r0, p0, w0
            eff_ch = [0] * NS; eff_per = per_ch; is_plast_eff = False; p_beats_f = False
        eff_choice_by_chain[ch] = eff_ch
        ch_rec = {"passed": bool(pc), "reason": wc, "evaluation": evc["pooled"], "random": rndc, "edge_p": evc.get("edge_p"),
                  "frozen": e0["pooled"], "frozen_edge_p": e0.get("edge_p"), "frozen_passed": bool(p0),
                  "is_plastic": is_plast_eff, "fallback_to_frozen": fallback, "plastic_beats_frozen": p_beats_f,
                  "coupled_eval": used_coupled, "paired_vs_frozen_p": pf_p,
                  "alpha": eff_per[names[0]]["alpha"], "half_life_days": eff_per[names[0]]["half_life_days"],
                  "per_strategy": eff_per}
        if plastic_attempted is not None:
            ch_rec["plastic_attempted"] = plastic_attempted
        out["chains"][ch] = ch_rec

    any_eligible = any_elig_sel or any(v["passed"] for v in out["chains"].values())
    scores_eff: np.ndarray | None = None
    if any_eligible and coupled_by_chain:
        scores_eff = np.stack([scores[0], scores[0].copy()], axis=0)
        for ch in chains:
            m_ch = (ch_o == ch) if len(chains) > 1 else slice(None)
            if ch in coupled_by_chain:
                scores_eff[1, :, m_ch] = coupled_by_chain[ch][:, m_ch]
            else:
                for s_, c_s in enumerate(eff_choice_by_chain[ch]):
                    scores_eff[1, s_, m_ch] = scores[c_s, s_, m_ch]
    if not any_eligible:
        out.update(passed=False, reason=f"no strategy made {MIN_TRADES} trades on the selection half", fallback_to_frozen=False)
    else:
        if scores_eff is not None:
            ev_eff, rnd_eff, reff_tr, deff_tr = judge_detail([1] * NS, scores_override=scores_eff)
        else:
            eff_arg: list[int] | dict[str, list[int]] = eff_choice_by_chain if len(chains) > 1 else eff_choice_by_chain[chains[0]]
            ev_eff, rnd_eff, reff_tr, deff_tr = judge_detail(eff_arg)
        eff_pf_p = paired_edge_p(reff_tr, deff_tr, r0_all, d0_all) if any(v.get("is_plastic") for v in out["chains"].values()) else None
        ch0 = chains[0]; cv0 = out["chains"][ch0]
        out.update(chosen=per_sel[names[0]]["chosen"], evaluation=ev_eff["pooled"], random=rnd_eff, per_day=ev_eff["per_day"],
                   alpha=cv0["alpha"], half_life_days=cv0["half_life_days"],
                   paired_vs_frozen_p=eff_pf_p,
                   plastic_beats_frozen=bool(any(v.get("is_plastic") for v in out["chains"].values())
                                             and (ev_eff["pooled"]["mean"] or -1) > (ev0["pooled"]["mean"] or -1)
                                             and eff_pf_p is not None and eff_pf_p <= EDGE_P),
                   fallback_to_frozen=any(v.get("fallback_to_frozen") for v in out["chains"].values()))
        if len(chains) > 1:
            out["passed"] = any(v["passed"] for v in out["chains"].values())
            out["reason"] = "; ".join(f"{c}: {'passed' if v['passed'] else 'failed'} — {v['reason']}" for c, v in out["chains"].items())
        else:
            out["passed"] = bool(cv0["passed"])
            out["reason"] = cv0["reason"]
            out["per_strategy"] = cv0["per_strategy"]

    do_dump = (size_log is not None) if dump_trades is None else (bool(dump_trades) and size_log is not None)
    if do_dump and any_eligible:
        try:
            if scores_eff is not None:
                dump_scores, dump_choice = scores_eff, [1] * NS
            else:
                dump_scores = scores
                dump_choice = eff_choice_by_chain if len(chains) > 1 else eff_choice_by_chain[chains[0]]
            out["trades_file"] = _dump_trades(ds, order, ts_o, dump_scores, line_log, size_log, dump_choice, boot_lines, holds_min, names, live_pos, day_o, sel_days,
                                              slots=slots, boot_slot_lines=boot_slot, gate=teacher_gate, combine=fly_combine)
        except Exception:
            log.exception("could not write the replay's trades (the verdict is unaffected)")
    log.info("fly replay from %s: %s — %s | frozen %s", S, "PASSED" if out.get("passed") else "FAILED", out.get("reason"), out["frozen"])
    log.info("fly replay verdict: %s", {k: out.get(k) for k in ("passed", "reason", "evaluation", "frozen", "random", "fallback_to_frozen")})
    if save_verdict:
        store_key = verdict_key(v_chain)
        record_event("info" if out.get("passed") else "warning", "fly_replay", f"[{v_chain}] fly replay " + ("passed" if out.get("passed") else "failed"),
                     {k: out.get(k) for k in ("chain", "S", "passed", "reason", "evaluation", "random", "frozen", "plastic_beats_frozen", "fallback_to_frozen")} |
                     {"chains": {c: {x: v[x] for x in ("passed", "alpha", "half_life_days", "is_plastic", "fallback_to_frozen")} for c, v in out["chains"].items()}})
        try:        # NaN is valid Python and invalid JSON: never let the store discard a finished replay
            with transaction() as conn:
                stored = out
                if only_chains and len(chains) > 1:    # legacy multi-chain partial merge
                    stored = merge_chains(conn.execute("SELECT value FROM ui_settings WHERE key = %s", (store_key,)).fetchone(), out, only_chains)
                conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                             (store_key, json.dumps(prog._finite(stored), default=str)))
        except Exception:
            log.exception("could not store the replay verdict; it is in the log above and the fly cannot be armed until it is stored")
        if v_chain == "sol":
            try:        # the chosen configuration's learning, where the console already looks for it
                c0 = eff_choice_by_chain[chains[0]][0] if eff_choice_by_chain.get(chains[0]) else 0
                with transaction() as conn:
                    for rec in out["learning"]:
                        d = date.fromisoformat(rec["day"]); pick = lambda k: (rec[k][c0] if len(rec.get(k) or []) > c0 else None)
                        conn.execute("INSERT INTO fly_updates (hour, n, mean_delta, mean_abs_delta, step, capped, drift, ic, detail) "
                                     "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (hour) DO NOTHING",
                                     (datetime(d.year, d.month, d.day, tzinfo=timezone.utc), rec["n"], pick("mean_delta"), pick("mean_abs_delta"),
                                      pick("step"), pick("capped"), pick("drift"), None,
                                      json.dumps({"source": "replay", "config": c0, "per_config_drift": rec["drift"]}, default=str)))
            except Exception:
                log.exception("could not store the replay's learning statistics (the verdict is stored)")
    prog.update(f"fly replay ({v_chain}): done", 1, 1, force=True, chain=v_chain, passed=out.get("passed"), reason=out.get("reason"))
    return out


def edge_p(r: np.ndarray, days: np.ndarray, reps: int = EDGE_RESAMPLES, seed: int = 0) -> float | None:
    """The chance that the mean per trade is zero or less, resampling whole days with replacement (a day's trades move
    together, and one +400 % token must not carry a verdict by itself). None without two days of trades."""
    r = np.asarray(r, dtype=np.float64); ok = np.isfinite(r); r, days = r[ok], np.asarray(days)[ok]
    keys = sorted(set(days.tolist()))
    if len(keys) < 2:
        return None
    sums = np.array([r[days == k].sum() for k in keys]); cnts = np.array([(days == k).sum() for k in keys], dtype=np.float64)
    pick = np.random.default_rng(seed).integers(0, len(keys), size=(reps, len(keys)))
    means = sums[pick].sum(1) / np.maximum(cnts[pick].sum(1), 1.0)
    return float((means <= 0).mean())


def paired_edge_p(r_plastic: np.ndarray, days_plastic: np.ndarray, r_frozen: np.ndarray, days_frozen: np.ndarray,
                  reps: int = EDGE_RESAMPLES, seed: int = 0) -> float | None:
    """Paired whole-day bootstrap p-value for H0: mean(plastic) - mean(frozen) <= 0."""
    rp = np.asarray(r_plastic, dtype=np.float64); dp = np.asarray(days_plastic)
    rf = np.asarray(r_frozen, dtype=np.float64); df = np.asarray(days_frozen)
    okp, okf = np.isfinite(rp), np.isfinite(rf)
    rp, dp = rp[okp], dp[okp]; rf, df = rf[okf], df[okf]
    keys = sorted(set(dp.tolist()) | set(df.tolist()))
    if len(keys) < 2 or not len(rp) or not len(rf):
        return None
    sp = np.array([rp[dp == k].sum() for k in keys]); cp = np.array([(dp == k).sum() for k in keys], dtype=np.float64)
    sf = np.array([rf[df == k].sum() for k in keys]); cf = np.array([(df == k).sum() for k in keys], dtype=np.float64)
    pick = np.random.default_rng(seed).integers(0, len(keys), size=(reps, len(keys)))
    cp_s = cp[pick].sum(1); cf_s = cf[pick].sum(1)
    valid = (cp_s > 0) & (cf_s > 0)
    if not valid.any():
        return None
    diffs = sp[pick].sum(1)[valid] / cp_s[valid] - sf[pick].sum(1)[valid] / cf_s[valid]
    return float((diffs <= 0.0).mean())


def gate(p: dict, rb: dict, p_edge: float | None, frozen: dict | None = None, is_plastic: bool = False,
         plastic_vs_frozen_p: float | None = None) -> tuple[bool, str]:
    """The fly's verdict: at least ``MIN_TRADES``, a positive mean that beats random picks, a day-resampled chance of
    no edge of at most ``EDGE_P``, and—when plasticity is active (``is_plastic``)—significantly outperforming the frozen fly."""
    n = int(p.get("n") or 0)
    if n < MIN_TRADES:
        return False, f"too few backtest trades to judge ({n} < {MIN_TRADES})"
    if p.get("mean") is None or p["mean"] <= 0:
        return False, f"its backtest lost money ({(p.get('mean') or 0) * 100:+.2f}% per trade after costs)"
    if rb.get("mean") is not None and p["mean"] <= rb["mean"]:
        return False, "it did not beat random picks"
    if p_edge is None or p_edge > EDGE_P:
        return False, f"its edge is not distinguishable from none ({'-' if p_edge is None else f'{p_edge:.1%}'} of day resamples at or below zero)"
    if is_plastic and frozen is not None and frozen.get("mean") is not None:
        if p["mean"] <= frozen["mean"]:
            return False, (f"plasticity did not beat the frozen fly on the evaluation half "
                           f"({p['mean'] * 100:+.2f}% vs frozen {frozen['mean'] * 100:+.2f}%)")
        if plastic_vs_frozen_p is not None and plastic_vs_frozen_p > EDGE_P:
            return False, (f"plasticity margin over frozen fly is not significant "
                           f"(paired day bootstrap p={plastic_vs_frozen_p:.1%} > {EDGE_P:.1%})")
    return True, (f"its backtest made {p['mean'] * 100:+.2f}% per trade after costs over {n} trades (random {(rb.get('mean') or 0) * 100:+.2f}%; "
                  f"{p_edge:.1%} of day resamples at or below zero)")


def verdict(chain: str | None = None) -> dict | None:
    """The stored replay verdict for ``chain`` on its current fly definitions, or None."""
    c = chain or "sol"
    key = verdict_key(c)
    with transaction() as conn:
        r = conn.execute("SELECT value FROM ui_settings WHERE key = %s", (key,)).fetchone()
    v = (r["value"] if isinstance(r["value"], dict) else json.loads(r["value"] or "{}")) if r else None
    return v if v and selector.defs_match(v.get("data"), fly_selector.verdict_version(c)) else None


def _run_chain(chain: str, days: int | None = None, start_day: int | None = None, stop_event: threading.Event | None = None) -> dict:
    prog.set_stop_event(stop_event); prog.clear()
    out = run(days=days, start_day=start_day, stop=stop_event, chain=chain)
    if out.get("passed") and not (stop_event is not None and stop_event.is_set()):
        with transaction() as conn:
            have = fly_selector.latest_deployable(conn, chain=chain)
        if have is None:
            log.info("[%s] replay passed: bootstrapping the live fly", chain)
            out["live_bootstrap"] = {k: v for k, v in fly_selector.main(days=days, stop_event=stop_event, chain=chain).items()
                                     if k in ("snapshot_id", "lines", "gates_ok", "gate_failures", "calibration")}
    return out


def main(days: int | None = None, start_day: int | None = None, stop_event: threading.Event | None = None, only_chains: tuple | None = None,
         chain: str | None = None) -> dict:
    """The replay; when it passes and no fly may trade yet on that chain, that chain's live fly is bootstrapped at once.
    When ``chain`` is given, runs only that chain; when None, runs each chain in ``only_chains`` (or every enabled chain)
    independently on its own curve."""
    if chain is not None:
        return _run_chain(chain, days=days, start_day=start_day, stop_event=stop_event)
    from .. import markets
    targets = list(only_chains) if only_chains else [m.chain for m in markets.enabled()]
    if len(targets) == 1:
        return _run_chain(targets[0], days=days, start_day=start_day, stop_event=stop_event)
    out: dict[str, dict] = {}
    for c in targets:
        if stop_event is not None and stop_event.is_set():
            return {"stopped": True, "chains": out}
        res = _run_chain(c, days=days, start_day=start_day, stop_event=stop_event)
        out[c] = res
        if res.get("stopped"):
            return {"stopped": True, "chains": out}
    lead = out.get("sol") or next(iter(out.values()))
    return {**lead, "chains": out}
