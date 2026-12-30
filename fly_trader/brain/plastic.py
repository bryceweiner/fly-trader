"""Mushroom-body plasticity: after its bootstrap the fly keeps learning from the market, at the KC→MBON synapses only.

Rule (dopamine-gated three-factor; Hige 2015, Cohn 2015, Bennett 2021; masked like the connectome, FlyModel-style
associative updates, Shen/Dasgupta/Navlakha 2023). A plastic change ``D`` [n_KC, n_MBON] of the KC→MBON weights acts
at the network's last step (``FlyNet.readout``). For a scored minute with KC code ``k`` (presynaptic activity), MBON
activity ``m`` and, 120 minutes later, its realized net return ``r``:

    δ   = clip(clip(r, ±1) − ŷ, ±DELTA_CLIP)                  dopamine: the prediction error (ŷ recomputed with the current D)
    g_j = c_j γ_j (1 − m_j²) / (σ_j · scale)                   how MBON j moves the prediction (∂ŷ/∂D_ij = k_i g_j, exact)
    ΔD  = (α/ν) · M ⊙ Σ_rows w δ k gᵀ                          w = 1 on minutes scored at/above the line, else 0

which is gradient descent on the weighted squared prediction error: reward (δ > 0) depresses KC→avoid-MBON synapses
(c < 0) and potentiates KC→approach ones; punishment the reverse. ``ν`` (the median squared norm of one row's update,
fixed at bootstrap) makes ``α`` the share of a row's error one update corrects. Changes decay toward the bootstrap weights
with half-life ``τ½`` in event time (dopamine-gated forgetting, Berry 2012), each update is capped at ``STEP_CAP`` of the
bootstrap weights' norm, and ``D`` stays within [−w0, 2·w0] (effective weights within [0, 3·w0]). ``β_pot`` < 1 damps
potentiation (depression-dominant; still a descent direction). ``D = 0`` is the frozen fly (the shadow).

The label arrives two hours after the decision, far beyond any biological eligibility window (seconds: Handler 2019),
so each scored minute leaves a synaptic tag (``PendingTags``: its KC code, MBON pre-activation and descending output)
that is captured when the label resolves (synaptic tag-and-capture, Frey & Morris 1997).

Two teaching signals, two pathways (``PlasticBank.choose_fill``): each strategy's own compartments are split between
an outcome pathway, whose dopamine is what the trade made (the book's realized return; the market label for a row it
did not trade), and a fill pathway — one compartment — whose dopamine is what the wallet's real fills added to that
(live realized − outcome: latency, slippage, fees, rent, failures). A row's score is its teacher's plus both pathways'
changes, so a learned bad fill can veto a trade. Each pathway's prediction error is its own: the outcome pathway
predicts the outcome (fill columns at their bootstrap), the fill pathway predicts the residual alone.

``PlasticBank`` holds ``C`` configurations side by side (the replay's grid; 1 live).
"""
from __future__ import annotations

import bisect
import itertools
import logging
import math
from dataclasses import dataclass

import numpy as np
import torch

log = logging.getLogger(__name__)

DELTA_CLIP = 0.5
RET_CLIP = 1.0
TOP_WEIGHT = 10.0
STEP_CAP = 1e-3              # ‖ΔD‖_F per update ≤ STEP_CAP · ‖w0‖_F
DAY_S = 86400.0


@dataclass
class Tags:
    """A batch of captured tags: row keys, the parts cached at scoring and each configuration's weight [C, B]."""
    keys: list
    ts: np.ndarray
    y_dn: torch.Tensor      # [B]
    u0: torch.Tensor        # [B, n_MBON]
    k: torch.Tensor         # [B, n_KC] dense KC code
    w: torch.Tensor         # [C, B]
    s: np.ndarray = None    # [B] strategy (dopamine channel) of each tag; None = channel 0

    def __post_init__(self):
        if self.s is None:
            self.s = np.zeros(len(self.keys), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.keys)

    def subset(self, keep: np.ndarray) -> "Tags":
        keep = np.asarray(keep, dtype=bool); i = torch.as_tensor(np.flatnonzero(keep), device=self.y_dn.device)
        return Tags([k for k, m in zip(self.keys, keep) if m], self.ts[keep], self.y_dn[i], self.u0[i], self.k[i], self.w[:, i], self.s[keep])


class PendingTags:
    """Scored minutes waiting for their labels, kept in due order (strategies hold for different times). The KC code is
    stored sparsely (its active cells)."""

    def __init__(self, n_kc: int, k_active: int):
        self.n_kc, self.k_active = n_kc, k_active
        self.q: list = []; self.n = 0; self._seq = itertools.count()

    def __len__(self) -> int:
        return self.n

    def push(self, keys: list, ts: np.ndarray, due: float, y_dn: torch.Tensor, u0: torch.Tensor, k: torch.Tensor, w: torch.Tensor, s=None) -> None:
        """Tags capturable from event time ``due`` on (all rows of one push share it); ``s``: their strategy channel(s)."""
        if len(keys) == 0:
            return
        vals, idx = k.detach().topk(min(self.k_active, k.shape[1]), dim=1)
        ch = np.broadcast_to(np.asarray(0 if s is None else s, dtype=np.int64), (len(keys),)).copy()
        chunk = {"due": float(due), "keys": list(keys), "ts": np.asarray(ts, dtype=np.float64), "y_dn": y_dn.detach().float().cpu(), "s": ch,
                 "u0": u0.detach().float().cpu(), "idx": idx.to(torch.int32).cpu(), "vals": vals.float().cpu(), "w": w.detach().float().cpu()}
        bisect.insort(self.q, (float(due), next(self._seq), chunk))
        self.n += len(keys)

    def pop_due(self, now: float, device=None) -> Tags | None:
        out = []
        while self.q and self.q[0][0] <= now:
            out.append(self.q.pop(0)[2])
        if not out:
            return None
        self.n -= sum(len(c["keys"]) for c in out)
        return self._tags(out, device)

    def clear(self) -> None:
        self.q.clear(); self.n = 0

    def _tags(self, chunks: list[dict], device=None) -> Tags:
        idx = torch.cat([c["idx"] for c in chunks]).long(); vals = torch.cat([c["vals"] for c in chunks])
        k = torch.zeros(len(idx), self.n_kc).scatter_(1, idx, vals)
        dev = device or "cpu"
        return Tags(keys=[key for c in chunks for key in c["keys"]], ts=np.concatenate([c["ts"] for c in chunks]),
                    y_dn=torch.cat([c["y_dn"] for c in chunks]).to(dev), u0=torch.cat([c["u0"] for c in chunks]).to(dev), k=k.to(dev),
                    w=torch.cat([c["w"] for c in chunks], dim=1).to(dev), s=np.concatenate([c["s"] for c in chunks]))


def assign_channels(comp: np.ndarray, km_mass: np.ndarray, c_sign: np.ndarray, n_strategies: int) -> tuple[np.ndarray, np.ndarray]:
    """Each strategy's own dopamine channel: its mushroom-body compartments. ``comp`` [J]: each MBON's compartment (−1: no
    DAN), ``km_mass`` [J]: KC→MBON synapse mass per MBON, ``c_sign`` [J]: readout sign (+1 approach, −1 avoid, 0 other).
    Compartments are split by their MBONs' majority valence and, within each valence, dealt in descending synapse mass to
    the strategy with the least mass so far (deterministic, balanced, every strategy gets both valences when there are
    enough). Returns ``learn`` [S, J] (the strategy's own MBONs: its outcomes change only their KC synapses) and ``read``
    [S, J] (its own + the MBONs no compartment claims, which stay fixed). One strategy: everything, as before; no DAN
    data: every MBON is its own compartment."""
    J = len(c_sign); S = int(n_strategies)
    if S <= 1:
        return np.ones((1, J), bool), np.ones((1, J), bool)
    comp = np.asarray(comp, int) if comp is not None and len(comp) == J else np.full(J, -1)
    if (comp < 0).all():
        comp = np.arange(J)
    learn = np.zeros((S, J), bool)
    ids = sorted(set(comp[comp >= 0].tolist()))
    val = {k: int(np.sign(np.sum(np.sign(c_sign[comp == k])))) for k in ids}
    mass = {k: float(np.asarray(km_mass)[comp == k].sum()) for k in ids}
    for v in (1, -1, 0):
        load = np.zeros(S)
        for k in sorted([k for k in ids if val[k] == v], key=lambda k: (-mass[k], k)):
            s_ = int(np.argmin(load)); learn[s_, comp == k] = True; load[s_] += mass[k]
    free = ~learn.any(0)
    return learn, learn | free[None, :]


def net_compartments(net) -> tuple[np.ndarray | None, list[str]]:
    """([J] each MBON's mushroom-body compartment in the current connectome, −1: none; the compartments' names, their
    dopamine-neuron clusters), or (None, []) when the connectome cannot be read or does not match the net."""
    import logging
    try:
        from .connectome import Connectome
        c = Connectome.load(device="cpu")
        if c.mbon_compartment is not None and len(c.mbon_compartment) == net.learn.shape[1]:
            return np.asarray(c.mbon_compartment, int), list(c.compartment_names)
    except Exception:
        logging.getLogger(__name__).exception("connectome unreadable")
    return None, []


def row_weights(scores: torch.Tensor, lines: torch.Tensor) -> torch.Tensor:
    """[C, B]: 1 where a configuration scored the row at or above its own line, else 0 — it learns from the outcome of
    its own decisions and nothing else.

    Until 2026-09-21 every candidate row was tagged, weighting the ones above the line 10x. Candidates are overwhelmingly
    losers (4.58M of them averaged -5.70% over the 2026-07-27 replay while the rows actually traded averaged +6.30%), so
    even at 10x the losing population outweighed the tradeable rows by more than 100:1 and dragged every prediction
    toward the candidate mean. Learning then made the fly worse than the same network frozen (PF 1.012 vs 1.098). A row
    below the line is not a decision, so it carries no weight."""
    return torch.where(scores >= (lines if lines.dim() == 2 else lines[:, None]), 1.0, 0.0)      # lines [C] or per row [C, B] (each row's chain)


class PlasticBank:
    """Plastic changes ``D`` [C, n_KC, n_MBON] of a FlyNet's KC→MBON weights under ``C`` configurations (α, τ½ in days;
    τ½ = inf: no decay). The net is read, never modified."""

    def __init__(self, net, configs: list[tuple[float, float]], scale: float, nu: float = 1.0, beta_pot: float = 1.0, step_cap: float = STEP_CAP,
                 learn: np.ndarray | None = None, read: np.ndarray | None = None, fill: np.ndarray | None = None):
        self.net, self.scale, self.nu, self.beta_pot, self.step_cap = net, float(scale), float(nu), float(beta_pot), float(step_cap)
        dev = net.dev
        with torch.no_grad():
            self.w0 = net.w_km().detach().clone()
            self.mask = net.mask.float()
            self.c = net.c.detach().clone(); self.gamma = net.gain[net.mb0:net.mb1].detach().clone()
            mu, sd = net.mbon_stats(); self.mu, self.sigma = mu.detach().clone(), sd.detach().clone()
        self.w0_norm = float(torch.linalg.norm(self.w0))
        self.configs = [(float(a), float(h)) for a, h in configs]
        C = len(self.configs)
        J = self.w0.shape[1]
        self.learn = torch.as_tensor(np.ones((1, J), bool) if learn is None else learn, device=dev)          # [S, J] per-strategy channels
        self.read = torch.as_tensor(np.ones((1, J), bool) if read is None else read, device=dev)
        # [S, J] each strategy's fill pathway (choose_fill; all False: none, every own column learns outcomes as before)
        self.fill = torch.as_tensor(np.zeros(tuple(self.learn.shape), bool) if fill is None else fill, device=dev) & self.learn
        self.nu_fill = torch.ones(self.learn.shape[0], device=dev)                                          # [S] the fill pathways' ν
        self._fill_rate_x = torch.ones(self.learn.shape[0], device=dev)                                     # [S] choose_fill's outcome alpha multiplier
        self._base_alphas = torch.tensor([a for a, _ in self.configs], device=dev, dtype=torch.float32)[:, None].repeat(1, self.learn.shape[0])  # [C, S]
        self.alpha = torch.tensor([a for a, _ in self.configs], device=dev)[:, None].repeat(1, J)            # [C, J]: per-channel rates
        self.half_life_s = torch.tensor([h * DAY_S if math.isfinite(h) else float("inf") for _, h in self.configs], device=dev)[:, None].repeat(1, J)
        self.D = torch.zeros(C, *self.w0.shape, device=dev)
        self.t_last: float | None = None
        self.dev = dev

    @property
    def C(self) -> int:
        return len(self.configs)

    # ---- prediction ----
    def _read(self, s, B: int) -> torch.Tensor:
        """[B, J] the MBONs each row's strategy reads (all MBONs with one strategy)."""
        if self.read.shape[0] == 1 or s is None:
            return self.read[0].float()[None].expand(B, -1)
        return self.read[torch.as_tensor(np.asarray(s), device=self.dev)].float()

    def predict(self, y_dn: torch.Tensor, u0: torch.Tensor, k: torch.Tensor, D: torch.Tensor | None = None, s=None, now: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """(scores [C, B] in net-return units, MBON activity [C, B, n_MBON]) under each configuration's ``D``; ``s``: each
        row's strategy (its head output is ``y_dn``; it reads its own compartments and the unclaimed ones). When ``now``
        is given and ``D`` is not overridden, decays ``self.D`` toward the bootstrap weights up to event time ``now``
        first so quiet stretches respect the configured half-life."""
        if now is not None and D is None:
            self.decay_to(now)
        D = self.D if D is None else D
        u = u0[None] + self.gamma * torch.einsum("bi,cij->cbj", k, D * self.mask)
        m = torch.tanh(u)
        return (y_dn[None] + (((m - self.mu) / self.sigma) * self._read(s, len(y_dn))) @ self.c) / self.scale, m

    def head_for(self, target: torch.Tensor, u0: torch.Tensor, s=None) -> torch.Tensor:
        """The head output under which the frozen score (D = 0) is exactly ``target`` (net-return units) [B]: with it,
        ``predict`` is ``target`` plus the plastic change of the MBON readout, and ``update`` learns the error of that
        sum -- the fly that scores as its teacher plus a learned correction (config.FLY_SCORE = teacher)."""
        return target * self.scale - (((torch.tanh(u0) - self.mu) / self.sigma) * self._read(s, len(target))) @ self.c

    def frozen(self, y_dn: torch.Tensor, u0: torch.Tensor, s=None) -> torch.Tensor:
        """The shadow: the bootstrap fly's score (D = 0) [B]."""
        return (y_dn + (((torch.tanh(u0) - self.mu) / self.sigma) * self._read(s, len(y_dn))) @ self.c) / self.scale

    def grad_factor(self, m: torch.Tensor, s=None) -> torch.Tensor:
        """g [C, B, n_MBON] with ∂ŷ/∂D_ij = k_i g_j (zero on MBONs the row's strategy does not read)."""
        return self.c * self.gamma * (1.0 - m * m) / (self.sigma * self.scale) * self._read(s, m.shape[1])

    # ---- learning ----
    def decay_to(self, t: float) -> None:
        """Decay toward the bootstrap weights up to event time ``t`` (seconds)."""
        if self.t_last is not None and t > self.t_last:
            f = torch.pow(2.0, -(t - self.t_last) / self.half_life_s)            # [C, J]; inf half-life → 1
            self.D *= f[:, None, :]
        self.t_last = t if self.t_last is None else max(self.t_last, t)

    def estimate_nu(self, y_dn: torch.Tensor, u0: torch.Tensor, k: torch.Tensor) -> float:
        """Median squared norm of one row's update direction at D = 0 (sets the scale ``α`` is measured in); each fill
        pathway's own ν is the same over its columns only, so its ``α`` is the share of a fill error one update corrects."""
        sq = self._row_energy(u0, k).sum(1)
        v = float(sq.median()) if len(sq) else 0.0
        self.nu = v if v > 0 else 1.0
        self.estimate_nu_fill(u0, k)
        return self.nu

    def _row_energy(self, u0: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """[B, J] each column's share of one row's squared update norm at D = 0."""
        m = torch.tanh(u0)
        g = self.c * self.gamma * (1.0 - m * m) / (self.sigma * self.scale)          # [B, J]
        return (k * k) @ self.mask * g * g

    def estimate_nu_fill(self, u0: torch.Tensor, k: torch.Tensor) -> None:
        """Each fill pathway's ν alone."""
        per = self._row_energy(u0, k)
        for s_ in range(self.fill.shape[0]):
            if bool(self.fill[s_].any()) and len(per):
                f = float(per[:, self.fill[s_]].sum(1).median())
                self.nu_fill[s_] = f if f > 0 else 1.0

    def choose_fill(self, u0: torch.Tensor, k: torch.Tensor, comp: np.ndarray | None, range_min: float) -> dict:
        """Each strategy's fill pathway, from a sample of scored rows: of its own compartments (``comp`` [J]; None: every
        MBON its own), the one taking the least of its update energy (``_row_energy``, the measure ν is taken in) among
        those that can lower its score by at least ``range_min`` with their synapses at their bounds -- a weaker one could
        never express a bad fill nor reach the learned veto (on fly #157 the lightest compartments reach 0.2–2 %); none
        qualifying, the one that can lower it most. The outcome pathway keeps the rest with its rate raised by the energy
        it gave up, so an update moves a row's outcome prediction as far as the whole channel's did; the fill pathway
        gets its own ν. The chosen columns start from the bootstrap. Returns per strategy what was chosen."""
        S, J = self.learn.shape
        if bool(self.fill.any()):
            self.drop_fill()
        comp = np.asarray(comp, int) if comp is not None and len(comp) == J else np.arange(J)
        per = self._row_energy(u0, k); approach = self.c > 0; B = len(u0); zero = torch.zeros(B, device=self.dev)
        fill = torch.zeros_like(self.fill); out = {}
        self._fill_rate_x = torch.ones(S, device=self.dev)
        for s_ in range(S):
            own = self.learn[s_].cpu().numpy(); ids = sorted(set(comp[own & (comp >= 0)].tolist()))
            if len(ids) < 2:
                continue
            sv = np.full(B, s_); base = self.frozen(zero, u0, s=sv); e_own = float(per[:, self.learn[s_]].sum(1).median())
            cand = []
            for kk in ids:
                cols = torch.as_tensor(own & (comp == kk), device=self.dev)
                D = torch.zeros_like(self.D[:1])                    # its lowest reach: approach synapses off, avoid ones at their cap
                D[:, :, cols & approach] = -self.w0[:, cols & approach]; D[:, :, cols & ~approach] = 2.0 * self.w0[:, cols & ~approach]
                low, _ = self.predict(zero, u0, k, D=D * self.mask, s=sv)
                cand.append((kk, -float((low[0] - base).median()), float(per[:, cols].sum(1).median()) / max(e_own, 1e-30), cols))
            ok = [c_ for c_ in cand if c_[1] >= range_min]
            kk, reach, share, cols = min(ok, key=lambda c_: (c_[2], c_[0])) if ok else max(cand, key=lambda c_: (c_[1], -c_[0]))
            fill[s_] = cols; rest = self.learn[s_] & ~cols
            e_rest = float(per[:, rest].sum(1).median()); rho = e_own / e_rest if e_rest > 0 else 1.0
            self.alpha[:, rest] *= rho
            self._fill_rate_x[s_] = float(rho)
            out[s_] = {"compartment": int(kk), "lowers_by": reach, "energy_share": share, "outcome_rate_x": rho}
        self.fill = fill
        self.reset_columns(fill.any(0))
        self.estimate_nu_fill(u0, k)
        return out

    def _nu_cols(self) -> torch.Tensor:
        """[J] the ν each column's updates are scaled by: the fill pathways' own, ν elsewhere."""
        out = torch.full((self.w0.shape[1],), float(self.nu), device=self.dev)
        for s_ in range(self.fill.shape[0]):
            out[self.fill[s_]] = self.nu_fill[s_]
        return out

    def _only(self, cols: torch.Tensor, D: torch.Tensor | None = None) -> torch.Tensor:
        """``D`` with every column outside ``cols`` [J] at its bootstrap (zero change)."""
        return (self.D if D is None else D) * cols.float()[None, None, :]

    def pathway_scores(self, y_dn: torch.Tensor, u0: torch.Tensor, k: torch.Tensor, s=None) -> tuple[torch.Tensor, torch.Tensor]:
        """(outcome-pathway score [C, B]: the score with every fill pathway at its bootstrap, fill-pathway change [C, B]:
        what the fill pathways add) -- the two predictions each pathway's dopamine is measured against."""
        fill_any = self.fill.any(0)
        y_out, _ = self.predict(y_dn, u0, k, D=self._only(~fill_any), s=s)
        y_fill, _ = self.predict(y_dn, u0, k, D=self._only(fill_any), s=s)
        return y_out, y_fill - self.frozen(y_dn, u0, s=s)[None]

    def update(self, tags: Tags, r: torch.Tensor, t: float, pathway: str = "outcome", y_pred: torch.Tensor | None = None) -> dict:
        """Capture ``tags`` with their target ``r`` [B] at event time ``t``; returns per-configuration statistics.
        ``pathway`` "outcome": ``r`` is the realized net return and the outcome pathway learns its error (with no fill
        pathways: every own column, as before); "fill": ``r`` is the live fill residual and the fill pathways learn it.
        ``y_pred``: optional [C, B] or [B] prediction computed by full end-to-end connectome propagation with D active."""
        self.decay_to(t)
        if len(tags) == 0:
            return {"n": 0}
        r = r.to(self.dev).float()
        y_dn = tags.y_dn.to(self.dev).float()
        u0 = tags.u0.to(self.dev).float()
        k = tags.k.to(self.dev).float()
        w = tags.w.to(self.dev).float()
        y_out, y_fill = self.pathway_scores(y_dn, u0, k, s=tags.s)
        _, m = self.predict(y_dn, u0, k, s=tags.s)                                   # a column's activity depends on its own D only
        if y_pred is not None and pathway == "outcome":
            yp = y_pred.to(self.dev).float()
            yhat = yp[None] if yp.dim() == 1 else yp
            if yhat.dim() != 2 or tuple(yhat.shape) not in ((self.C, len(tags)), (1, len(tags))):
                raise ValueError(f"y_pred shape {tuple(yhat.shape)} incompatible with C={self.C}, B={len(tags)}")
            if yhat.shape[0] == 1 and self.C > 1:
                yhat = yhat.expand(self.C, -1)
        else:
            yhat = y_fill if pathway == "fill" else y_out
        ok = (
            torch.isfinite(r)
            & torch.isfinite(y_dn)
            & torch.isfinite(u0).all(dim=1)
            & torch.isfinite(k).all(dim=1)
            & torch.isfinite(w).all(dim=0)
            & torch.isfinite(yhat).all(dim=0)
            & torch.isfinite(m).all(dim=(0, 2))
        )
        if not bool(ok.all()):
            n_bad = int((~ok).sum().item())
            log.warning("PlasticBank.update skipping %d/%d non-finite tag row(s)", n_bad, len(tags))
            if not bool(ok.any()):
                return {"n": 0, "skipped_nonfinite": n_bad}
            ok_np = ok.detach().cpu().numpy()
            tags = tags.subset(ok_np)
            r, k, w = r[ok], k[ok], w[:, ok]
            yhat, m = yhat[:, ok], m[:, ok, :]
        r = r.clamp(-RET_CLIP, RET_CLIP)
        delta = (r[None] - yhat).clamp(-DELTA_CLIP, DELTA_CLIP)                     # [C, B]
        cols = self.fill if pathway == "fill" else self.learn & ~self.fill
        own = cols.float()[torch.as_tensor(tags.s, device=self.dev)] if cols.shape[0] > 1 else cols[0].float()[None]
        g = self.grad_factor(m, tags.s) * own                                       # [C, B, J]: only the row's own pathway learns
        dD = torch.einsum("bi,cbj->cij", k, (w * delta)[:, :, None] * g) * self.mask
        if self.beta_pot != 1.0:
            dD = torch.where(dD > 0, dD * self.beta_pot, dD)
        dD = dD * (self.alpha / self._nu_cols()[None, :])[:, None, :]
        if not bool(torch.isfinite(dD).all()):
            log.warning("PlasticBank.update produced non-finite dD; skipping state mutation")
            return {"n": 0, "skipped_nonfinite": len(tags)}
        norms = torch.linalg.norm(dD.flatten(1), dim=1)
        cap = self.step_cap * self.w0_norm
        capped = norms > cap
        dD = dD * torch.where(capped, cap / norms.clamp(min=1e-30), torch.ones_like(norms))[:, None, None]
        D = self.D + dD
        D_next = torch.maximum(torch.minimum(D, 2.0 * self.w0), -self.w0) * self.mask
        if not bool(torch.isfinite(D_next).all()):
            log.warning("PlasticBank.update produced non-finite D; skipping state mutation")
            return {"n": 0, "skipped_nonfinite": len(tags)}
        self.D = D_next
        return {"n": len(tags), "mean_delta": delta.mean(1).tolist(), "mean_abs_delta": delta.abs().mean(1).tolist(),
                "step": torch.linalg.norm(dD.flatten(1), dim=1).tolist(), "capped": capped.tolist(), "drift": self.drift().tolist()}

    def drift(self, s: int | None = None, pathway: str | None = None) -> torch.Tensor:
        """‖D‖_F / ‖w0‖_F per configuration (``s``: over that strategy's own channel only; ``pathway`` "outcome" or
        "fill": over that pathway's columns of it)."""
        if s is None:
            return torch.linalg.norm(self.D.flatten(1), dim=1) / max(self.w0_norm, 1e-30)
        cols = self.learn[s] if pathway is None else self.fill[s] if pathway == "fill" else self.learn[s] & ~self.fill[s]
        if not bool(cols.any()):
            return torch.zeros(self.C, device=self.dev)
        return torch.linalg.norm(self.D[:, :, cols].flatten(1), dim=1) / max(float(torch.linalg.norm(self.w0[:, cols])), 1e-30)

    def reset_columns(self, cols: torch.Tensor) -> None:
        """Columns ``cols`` [J] back to their bootstrap weights (D = 0 there)."""
        self.D[:, :, cols] = 0.0

    # ---- state ----
    def state(self) -> dict:
        m = self.mask.bool()
        return {"D": self.D[:, m].cpu(), "t_last": self.t_last, "configs": self.configs, "nu": self.nu, "beta_pot": self.beta_pot, "step_cap": self.step_cap,
                "alpha": self.alpha.cpu(), "half_life_s": self.half_life_s.cpu(), "learn": self.learn.cpu(), "read": self.read.cpu(),
                "fill": self.fill.cpu(), "nu_fill": self.nu_fill.cpu(), "fill_rate_x": self._fill_rate_x.cpu(),
                "base_alphas": self._base_alphas.cpu()}

    def load_state(self, s: dict) -> None:
        """Restore a saved state, its fill pathways included (``choose_fill`` chose them once; a state from before them
        has no ``fill`` key and leaves this bank's; a state with ``fill`` restores it even when all-False)."""
        if not isinstance(s, dict):
            raise ValueError("plastic state must be a dict")
        if [tuple(c) for c in s["configs"]] != self.configs:
            raise ValueError(f"plastic state for configurations {s['configs']} does not match {self.configs}")
        nu = float(s["nu"])
        if not (math.isfinite(nu) and nu > 0.0):
            raise ValueError(f"plastic state nu must be finite and > 0, got {s['nu']!r}")
        t_last = s["t_last"]
        if t_last is not None and not math.isfinite(float(t_last)):
            raise ValueError(f"plastic state t_last must be None or finite, got {t_last!r}")
        m = self.mask.bool()
        d_flat = s["D"].to(self.dev).float()
        want_d = (self.C, int(m.sum().item()))
        if tuple(d_flat.shape) != want_d:
            raise ValueError(f"plastic state D shape {tuple(d_flat.shape)} does not match {want_d}")
        if not bool(torch.isfinite(d_flat).all()):
            raise ValueError("plastic state D contains non-finite values")
        beta_pot = float(s.get("beta_pot", self.beta_pot))
        step_cap = float(s.get("step_cap", self.step_cap))
        if not (math.isfinite(beta_pot) and beta_pot >= 0.0):
            raise ValueError(f"plastic state beta_pot must be finite and >= 0, got {beta_pot!r}")
        if not (math.isfinite(step_cap) and step_cap >= 0.0):
            raise ValueError(f"plastic state step_cap must be finite and >= 0, got {step_cap!r}")
        J = self.w0.shape[1]
        alpha_new, hl_new, learn_new, read_new = self.alpha, self.half_life_s, self.learn, self.read
        if "alpha" in s:
            alpha_new = s["alpha"].to(self.dev).float()
            hl_new = s["half_life_s"].to(self.dev).float()
            learn_new = s["learn"].to(self.dev).bool()
            read_new = s["read"].to(self.dev).bool()
            if tuple(alpha_new.shape) != (self.C, J) or not bool((torch.isfinite(alpha_new) & (alpha_new >= 0.0)).all()):
                raise ValueError(f"plastic state alpha invalid (shape {tuple(alpha_new.shape)})")
            if tuple(hl_new.shape) != (self.C, J) or not bool(((~torch.isnan(hl_new)) & (hl_new > 0.0)).all()):
                raise ValueError(f"plastic state half_life_s invalid (shape {tuple(hl_new.shape)})")
            if learn_new.dim() != 2 or learn_new.shape[1] != J or tuple(read_new.shape) != tuple(learn_new.shape):
                raise ValueError(f"plastic state learn/read shapes invalid: {tuple(learn_new.shape)}, {tuple(read_new.shape)}")
        fill_new, nu_fill_new = self.fill, self.nu_fill
        if "fill" in s:
            fill_raw = s["fill"].to(self.dev).bool()
            if tuple(fill_raw.shape) != tuple(learn_new.shape):
                raise ValueError(f"plastic state fill shape {tuple(fill_raw.shape)} does not match learn shape {tuple(learn_new.shape)}")
            fill_new = fill_raw & learn_new
            if "nu_fill" in s:
                nu_fill_new = s["nu_fill"].to(self.dev).float()
                if tuple(nu_fill_new.shape) != (learn_new.shape[0],) or not bool((torch.isfinite(nu_fill_new) & (nu_fill_new > 0.0)).all()):
                    raise ValueError(f"plastic state nu_fill invalid (shape {tuple(nu_fill_new.shape)})")
            else:
                nu_fill_new = torch.ones(learn_new.shape[0], device=self.dev)
        elif tuple(fill_new.shape) != tuple(learn_new.shape):
            fill_new = torch.zeros(tuple(learn_new.shape), dtype=torch.bool, device=self.dev)
            nu_fill_new = torch.ones(learn_new.shape[0], device=self.dev)
        rate_x_new = torch.ones(learn_new.shape[0], device=self.dev)
        if "fill_rate_x" in s:
            rx = s["fill_rate_x"].to(self.dev).float()
            if tuple(rx.shape) != (learn_new.shape[0],) or not bool((torch.isfinite(rx) & (rx > 0.0)).all()):
                raise ValueError(f"plastic state fill_rate_x invalid (shape {tuple(rx.shape)})")
            rate_x_new = rx
        n_strat = learn_new.shape[0]
        if "base_alphas" in s:
            ba = s["base_alphas"].to(self.dev).float()
            if tuple(ba.shape) != (self.C, n_strat) or not bool((torch.isfinite(ba) & (ba >= 0.0)).all()):
                raise ValueError(f"plastic state base_alphas invalid (shape {tuple(ba.shape)})")
            base_alphas_new = ba
        else:
            cfg_a = torch.tensor([a for a, _ in self.configs], device=self.dev, dtype=torch.float32)[:, None]
            base_alphas_new = cfg_a.repeat(1, n_strat)
            if "alpha" in s:
                for s_ in range(n_strat):
                    fc_s = fill_new[s_]
                    rest_s = learn_new[s_] & ~fc_s
                    if bool(fc_s.any()):
                        base_alphas_new[:, s_] = alpha_new[:, fc_s][:, 0]
                    elif bool(rest_s.any()):
                        rho_s = float(rate_x_new[s_].item())
                        base_alphas_new[:, s_] = alpha_new[:, rest_s][:, 0] / (rho_s if (math.isfinite(rho_s) and rho_s > 0.0) else 1.0)
        D = torch.zeros_like(self.D)
        D[:, m] = d_flat
        self.D, self.t_last, self.nu = D, None if t_last is None else float(t_last), nu
        self.alpha, self.half_life_s, self.learn, self.read = alpha_new, hl_new, learn_new, read_new
        self.fill, self.nu_fill, self._fill_rate_x = fill_new, nu_fill_new, rate_x_new
        self._base_alphas = base_alphas_new
        self.beta_pot, self.step_cap = beta_pot, step_cap

    def drop_fill(self) -> None:
        """No fill pathways: their columns back to the bootstrap (what they learned was fills) and to the outcome,
        restoring each strategy's unscaled outcome learning rate."""
        if bool(self.fill.any()):
            base_cfg = torch.tensor([a for a, _ in self.configs], device=self.dev, dtype=torch.float32)[:, None]
            for s_ in range(self.fill.shape[0]):
                fc = self.fill[s_]
                if not bool(fc.any()):
                    continue
                rest = self.learn[s_] & ~fc
                rho = float(self._fill_rate_x[s_].item()) if s_ < len(self._fill_rate_x) else 1.0
                if bool(rest.any()) and math.isfinite(rho) and rho > 0.0 and rho != 1.0:
                    self.alpha[:, rest] = self.alpha[:, rest] / rho
                    self.alpha[:, fc] = self.alpha[:, rest][:, 0:1]
                    self.half_life_s[:, fc] = self.half_life_s[:, rest][:, 0:1]
                else:
                    if s_ < self._base_alphas.shape[1]:
                        base_s = self._base_alphas[:, s_:s_ + 1]
                    elif bool(rest.any()):
                        base_s = self.alpha[:, rest][:, 0:1]
                    else:
                        base_s = base_cfg
                    self.alpha[:, self.learn[s_]] = base_s
                    if bool(rest.any()):
                        self.half_life_s[:, fc] = self.half_life_s[:, rest][:, 0:1]
        self.reset_columns(self.fill.any(0))
        self.fill = torch.zeros_like(self.fill)
        self._fill_rate_x = torch.ones(self.learn.shape[0], device=self.dev)

    def select(self, i: int) -> "PlasticBank":
        """A single-configuration bank holding configuration ``i``'s current ``D`` (the replay's winner, going live)."""
        b = PlasticBank(self.net, [self.configs[i]], self.scale, self.nu, self.beta_pot, self.step_cap, self.learn.cpu().numpy(), self.read.cpu().numpy(),
                        self.fill.cpu().numpy())
        b.D = self.D[i:i + 1].clone(); b.t_last = self.t_last; b.nu_fill = self.nu_fill.clone()
        b.alpha = self.alpha[i:i + 1].clone(); b.half_life_s = self.half_life_s[i:i + 1].clone()
        b._fill_rate_x = self._fill_rate_x.clone()
        b._base_alphas = self._base_alphas[i:i + 1].clone()
        return b

    def select_per_strategy(self, best: list[int]) -> "PlasticBank":
        """One bank with each strategy's own winning configuration: strategy s's channel columns (D, α, half-life) and
        base alpha come from configuration ``best[s]``. Note: while each strategy's plastic updates only modify its own
        KC→MBON columns, end-to-end propagation (``FlyNet._propagate(x, D=D)``) couples strategies through shared
        downstream pathways, so heterogeneous choices must be evaluated together on this combined ``D`` bank."""
        b = self.select(best[0])
        for s_, i in enumerate(best):
            cols = self.learn[s_]
            b.D[0][:, cols] = self.D[i][:, cols]; b.alpha[0, cols] = self.alpha[i, cols]; b.half_life_s[0, cols] = self.half_life_s[i, cols]
            b._base_alphas[0, s_] = self._base_alphas[i, s_]
        b.configs = [(float(self.configs[int(best[0])][0]), float(self.configs[int(best[0])][1]))]
        b.per_strategy_choice = tuple(int(i) for i in best)
        return b
