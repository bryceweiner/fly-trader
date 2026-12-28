"""The FlyWire connectome the fly (``train/fly_selector.py``) is built on: the artifact written by ``build-connectome``
(``brain/connectome_build.py``), loaded as signed synapse counts with population ranges, and restricted to a set of
populations by ``SubConnectome``.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
from pathlib import Path

import numpy as np
import torch

from .. import config

log = logging.getLogger(__name__)

CONNECTOME_DIR = config.BRAIN_DIR / "connectome"
CURRENT_FILE = CONNECTOME_DIR / "current.txt"
SCALE_FILE = CONNECTOME_DIR / "scale.json"
AFFERENT_POPS = ("ORN_FOOD", "ORN_DANGER", "GRN_SWEET", "GRN_BITTER", "GRN_OTHER", "MECH_JO", "MECH_BRISTLE",
                 "MECH_OTHER", "THERMO_WARM", "THERMO_COOL", "THERMO_OTHER")     # sensory neurons: where the features enter
EFFERENT_POP = "DESCENDING"                                                     # brain-to-body neurons: where the decoder reads


def resolve_device(name: str | None = None) -> torch.device:
    """config.DEVICE (or ``name``) as a device — CPU, CUDA, ROCm or MPS, with fallback to the CPU — through ``brain/device.py``,
    the one resolver every network shares."""
    from .device import resolve
    return resolve(name)


def current_connectome_path() -> Path:
    if not CURRENT_FILE.exists():
        raise FileNotFoundError(f"{CURRENT_FILE} missing: run `fly-trader build-connectome` first")
    if CURRENT_FILE.is_symlink():
        raise ValueError(f"{CURRENT_FILE} must not be a symlink")
    root = CONNECTOME_DIR.resolve(strict=False)
    name = CURRENT_FILE.read_text().strip()
    if not name or "\x00" in name:
        raise ValueError(f"{CURRENT_FILE} is empty or invalid")
    path = Path(name) if Path(name).is_absolute() else CONNECTOME_DIR / name
    if path.is_symlink():
        raise ValueError(f"connectome {path} named in current.txt must not be a symlink")
    resolved = path.resolve(strict=False)
    if not resolved.is_relative_to(root):
        raise ValueError(f"connectome {path} named in current.txt escapes {CONNECTOME_DIR}")
    if not resolved.exists():
        raise FileNotFoundError(f"connectome {path} named in current.txt does not exist")
    parent_res = path.parent.resolve(strict=True)
    if parent_res.is_relative_to(root):
        cur = root
        for part in parent_res.relative_to(root).parts:
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"symlink {cur} inside {CONNECTOME_DIR} is forbidden")
    return resolved


def _scale_for(connectome_file: str) -> dict | None:
    """The calibrated scale if scale.json exists and refers to this artifact."""
    if not SCALE_FILE.exists():
        return None
    if SCALE_FILE.is_symlink():
        raise ValueError(f"{SCALE_FILE} must not be a symlink")
    try:
        d = json.loads(SCALE_FILE.read_text())
    except (OSError, json.JSONDecodeError) as e:
        log.error("corrupt connectome scale file %s: %s", SCALE_FILE, e)
        raise ValueError(f"corrupt connectome scale file {SCALE_FILE}: {e}") from e
    if not isinstance(d, dict):
        raise ValueError(f"corrupt connectome scale file {SCALE_FILE}: expected JSON object")
    return d if d.get("connectome") in (connectome_file, Path(connectome_file).name) else None


def _verify_content_sha256(z, expected: str, *, require_full: bool) -> None:
    if not expected:
        raise ValueError("connectome artifact missing content_sha256")
    if "root_ids" not in z.files or "nt_sign_mode" not in z.files:
        if require_full:
            raise ValueError("connectome artifact missing root_ids/nt_sign_mode required for content_sha256 verification")
        return
    h = hashlib.sha256()
    for part in (
        np.ascontiguousarray(z["indices"]).tobytes(),
        np.ascontiguousarray(z["values_raw"]).tobytes(),
        np.ascontiguousarray(z["W_KM0"]).tobytes(),
        np.ascontiguousarray(z["root_ids"]).tobytes(),
        str(z["pop_ranges"]).encode(),
        str(z["nt_sign_mode"]).encode(),
    ):
        h.update(part)
    actual = h.hexdigest()
    if not hmac.compare_digest(actual, expected.strip().lower()):
        raise ValueError(f"connectome content_sha256 mismatch (expected {expected[:12]}..., got {actual[:12]}...)")


MB_POPS = ("KC", "MBON_APP", "MBON_AV", "MBON_OTHER")    # the mushroom-body block the build keeps apart from the sparse graph
DAN_POPS = ("DAN_PAM", "DAN_PPL1", "DAN_OTHER")


def mbon_compartments(indices: torch.Tensor, values_raw: torch.Tensor, pop_ranges: dict, cell_type=None) -> tuple[np.ndarray, list[str]]:
    """Each MBON column's compartment: the dopamine cell type (or, without cell types, the DAN population) sending it the
    most synapse mass in the raw graph — before scale.json's gains silence DAN→MBON as fast edges (Aso et al. 2014: a
    compartment = the DAN type innervating that MBON's dendrites). −1 when no DAN reaches the MBON."""
    if not all(p in pop_ranges for p in ("MBON_APP", "MBON_OTHER")):
        return np.zeros(0, int), []
    m0, m1 = pop_ranges["MBON_APP"][0], pop_ranges["MBON_OTHER"][1]
    post, pre = indices[0].numpy(), indices[1].numpy(); w = np.abs(values_raw.numpy())
    dan = np.zeros(len(pre), bool); label = np.full(len(pre), "", dtype=object)
    for pop in DAN_POPS:
        if pop in pop_ranges:
            a, b = pop_ranges[pop]; sel = (pre >= a) & (pre < b); dan |= sel
            label[sel] = np.asarray(cell_type, dtype=object)[pre[sel]] if cell_type is not None else pop
    e = dan & (post >= m0) & (post < m1)
    names = sorted({str(x) or "DAN" for x in label[e]})
    comp = np.full(m1 - m0, -1, int)
    if not e.any():
        return comp, names
    mass = np.zeros((m1 - m0, len(names))); col = {n: i for i, n in enumerate(names)}
    np.add.at(mass, (post[e] - m0, np.array([col[str(x) or "DAN"] for x in label[e]])), w[e])
    has = mass.sum(1) > 0; comp[has] = mass[has].argmax(1)
    return comp, names


def apply_pathway_gains(indices: torch.Tensor, values_raw: torch.Tensor, pop_ranges: dict, gains: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Multiply the edges from population A to population B by ``gains['A->B']``; edges scaled to 0 are dropped.
    scale.json silences the direct DAN→MBON/KC edges: dopamine acts on the mushroom body through KC→MBON plasticity,
    not fast excitation (Hige 2015, Handler 2019)."""
    post, pre = indices[0], indices[1]
    v = values_raw.clone()
    for key, g in (gains or {}).items():
        a, _, b = key.partition("->")
        if a not in pop_ranges or b not in pop_ranges:
            continue
        (a0, a1), (b0, b1) = pop_ranges[a], pop_ranges[b]
        v[(pre >= a0) & (pre < a1) & (post >= b0) & (post < b1)] *= float(g)
    keep = v != 0
    return indices[:, keep], v[keep]


class Connectome:
    """Signed synapse counts ``values_raw`` [E] on edges ``indices`` [2, E] (row = post, col = pre) over ``N`` neurons,
    population ``pop_ranges``, and the weight scale ``s`` (scale.json when it refers to this artifact, else the build's
    s0). The KC→MBON synapses are not in the sparse graph: the build keeps them as the dense block ``W_KM0``
    [n_KC, n_MBON] (synapse counts; MBON columns = MBON_APP, MBON_AV, MBON_OTHER in population order) with the mask
    ``M_KM`` of the pairs that exist. scale.json's ``pathway_gains`` are applied to the sparse graph. Tensors stay on
    the CPU; ``device`` is where models built on it should run."""

    def __init__(self, path: str | Path | None = None, device: torch.device | str | None = None):
        is_default = path is None
        path = current_connectome_path() if is_default else Path(path)
        if path.is_symlink():
            raise ValueError(f"connectome {path} must not be a symlink")
        z = np.load(path, allow_pickle=False)
        self.path = path
        self.content_sha256 = str(z["content_sha256"])
        _verify_content_sha256(z, self.content_sha256, require_full=is_default)
        self.N = int(z["N"])
        self.pop_ranges = {k: (int(a), int(b)) for k, (a, b) in json.loads(str(z["pop_ranges"])).items()}
        scale = _scale_for(path.name)
        self.pathway_gains = dict((scale or {}).get("pathway_gains") or {})
        raw_i = torch.from_numpy(np.ascontiguousarray(z["indices"])).to(torch.int64); raw_v = torch.from_numpy(np.ascontiguousarray(z["values_raw"])).to(torch.float32)
        self.mbon_compartment, self.compartment_names = mbon_compartments(raw_i, raw_v, self.pop_ranges, z["cell_type"] if "cell_type" in z.files else None)
        self.indices, self.values_raw = apply_pathway_gains(torch.from_numpy(np.ascontiguousarray(z["indices"])).to(torch.int64),
                                                            torch.from_numpy(np.ascontiguousarray(z["values_raw"])).to(torch.float32),
                                                            self.pop_ranges, self.pathway_gains)
        self.W_KM0 = torch.from_numpy(np.ascontiguousarray(z["W_KM0"])).to(torch.float32)
        self.M_KM = torch.from_numpy(np.ascontiguousarray(z["M_KM"])).to(torch.bool)
        # FlyBrain's finer annotation per neuron (VIS_R1R6, VIS_ME, LPTC, ...): the Kalshi fly finds its photoreceptors by it
        self.flybrain_group = np.asarray(z["flybrain_group"]) if "flybrain_group" in z.files else None
        self.flybrain_group_names = [str(x) for x in z["flybrain_group_names"]] if "flybrain_group_names" in z.files else []
        self.spectral_radius_raw = float(z["spectral_radius_raw"])
        self.s = float(scale["s"]) if scale and "s" in scale else float(z["s0"])
        self.s_km = float(scale["s_km"]) if scale and "s_km" in scale else None
        self.device = device if isinstance(device, torch.device) else resolve_device(device)

    @classmethod
    def load(cls, path: str | Path | None = None, device: torch.device | str | None = None) -> "Connectome":
        """The artifact named in data/brain/connectome/current.txt (or ``path``)."""
        return cls(path, device=device)


class SubConnectome:
    """A connectome restricted to a set of populations (e.g. everything but the optic lobes)."""

    def __init__(self, c, exclude: tuple[str, ...] = ("VISUAL",)):
        keep = torch.ones(c.N, dtype=torch.bool)
        for name in exclude:
            if name in c.pop_ranges:
                lo, hi = c.pop_ranges[name]
                keep[lo:hi] = False
        new_index = torch.cumsum(keep.to(torch.int64), 0) - 1
        post, pre = c.indices[0], c.indices[1]
        m = keep[post] & keep[pre]
        self.indices = torch.stack([new_index[post[m]], new_index[pre[m]]])
        self.values_raw = c.values_raw[m].clone()
        self.N = int(keep.sum())
        self.pop_ranges = {}
        for name, (lo, hi) in c.pop_ranges.items():
            if name in exclude or hi <= lo:
                continue
            self.pop_ranges[name] = (int(new_index[lo]), int(new_index[hi - 1]) + 1)
        self.device = c.device
        self.s = getattr(c, "s", None)
        self.s_km = getattr(c, "s_km", None)
        self.spectral_radius_raw = getattr(c, "spectral_radius_raw", None)
        self.content_sha256 = getattr(c, "content_sha256", None)
        lost = [p for p in MB_POPS if p in c.pop_ranges and not bool(keep[c.pop_ranges[p][0]:c.pop_ranges[p][1]].all())]
        if lost:
            raise ValueError(f"a sub-connectome must keep the whole mushroom body (KC→MBON block); excluded: {lost}")
        self.W_KM0 = getattr(c, "W_KM0", None)          # unchanged: KC and MBON rows keep their order and ranges
        self.mbon_compartment = getattr(c, "mbon_compartment", None); self.compartment_names = getattr(c, "compartment_names", [])
        self.M_KM = getattr(c, "M_KM", None)
        self.pathway_gains = getattr(c, "pathway_gains", {})
        self.excluded = exclude
        self.keep = keep
        fg = getattr(c, "flybrain_group", None)
        self.flybrain_group = fg[keep.numpy()] if fg is not None else None
        self.flybrain_group_names = list(getattr(c, "flybrain_group_names", []))


# ---------------------------------------------------------------- the Kalshi fly's graph: the optic lobes kept, the memecoin senses dropped
VISUAL_SUB = tuple(AFFERENT_POPS)                # exclude these and VISUAL stays: the second fly's sub-connectome
PHOTORECEPTOR_GROUPS = ("VIS_R1R6", "VIS_R7R8")  # FlyBrain groups of the retina's photoreceptors (R7R8 is absent in the v783 join)


def photoreceptor_rows(graph) -> torch.Tensor:
    """Rows of ``graph`` (a Connectome or SubConnectome) that are photoreceptors: VISUAL neurons whose FlyBrain group is
    R1–R6 or R7–R8. The Kalshi fly's features enter here and travel the optic lobes into the central brain."""
    if "VISUAL" not in graph.pop_ranges:
        raise ValueError("this graph has no VISUAL population: the Kalshi fly needs the optic lobes")
    fg = getattr(graph, "flybrain_group", None); names = list(getattr(graph, "flybrain_group_names", []) or [])
    lo, hi = graph.pop_ranges["VISUAL"]
    if fg is None or not names:
        raise ValueError("the connectome artifact carries no flybrain_group annotation; rebuild it (brain/build.py)")
    want = [i for i, n in enumerate(names) if n in PHOTORECEPTOR_GROUPS]
    rows = np.flatnonzero(np.isin(fg[lo:hi], want)) + lo
    if not len(rows):
        raise ValueError(f"no photoreceptor rows: VISUAL groups present are {sorted(set(names[int(g)] for g in set(fg[lo:hi].tolist()) if int(g) < len(names)))}")
    return torch.from_numpy(rows.astype(np.int64))
