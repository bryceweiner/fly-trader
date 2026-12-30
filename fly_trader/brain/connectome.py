"""The FlyWire connectome the fly (``train/fly_selector.py``) is built on: the artifact written by ``build-connectome``
(``brain/connectome_build.py``), loaded as signed synapse counts with population ranges, and restricted to a set of
populations by ``SubConnectome``.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from .. import config
from ..train import model_io

log = logging.getLogger(__name__)

CONNECTOME_DIR = config.BRAIN_DIR / "connectome"
CURRENT_FILE = CONNECTOME_DIR / "current.txt"
SCALE_FILE = CONNECTOME_DIR / "scale.json"
AFFERENT_POPS = ("ORN_FOOD", "ORN_DANGER", "GRN_SWEET", "GRN_BITTER", "GRN_OTHER", "MECH_JO", "MECH_BRISTLE",
                 "MECH_OTHER", "THERMO_WARM", "THERMO_COOL", "THERMO_OTHER")     # sensory neurons: where the features enter
EFFERENT_POP = "DESCENDING"                                                     # brain-to-body neurons: where the decoder reads
_OS_ROOT_ALIASES = frozenset({"/tmp", "/var", "/etc"})


def resolve_device(name: str | None = None) -> torch.device:
    """config.DEVICE (or ``name``) as a device — CPU, CUDA, ROCm or MPS, with fallback to the CPU — through ``brain/device.py``,
    the one resolver every network shares."""
    from .device import resolve
    return resolve(name)


def _reject_unrooted_symlinks(path: Path) -> None:
    """Reject any symlink component in ``path`` (leaf or intermediate directory) when no ``allow_root`` is given,
    permitting only OS root-level aliases (e.g. macOS ``/tmp -> /private/tmp``)."""
    p = path if path.is_absolute() else (Path.cwd() / path)
    if p.is_symlink():
        raise ValueError(f"connectome {path} must not be a symlink")
    parts = p.parts
    if not parts:
        return
    cur = Path(parts[0])
    for part in parts[1:]:
        cur = cur / part
        if cur.is_symlink():
            if os.name == "posix" and str(cur) in _OS_ROOT_ALIASES:
                cur = cur.resolve(strict=False)
                continue
            raise ValueError(f"symlink {cur} in connectome path {path} is forbidden")


def current_connectome_path() -> Path:
    try:
        raw, _ = model_io.load_verified_bytes(CURRENT_FILE, allow_root=CONNECTOME_DIR)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"{CURRENT_FILE} missing: run `fly-trader build-connectome` first") from e
    except model_io.UnsafeModel as e:
        raise ValueError(str(e)) from e
    name = raw.decode("utf-8", errors="strict").strip()
    if not name or "\x00" in name:
        raise ValueError(f"{CURRENT_FILE} is empty or invalid")
    path = Path(name) if Path(name).is_absolute() else CONNECTOME_DIR / name
    try:
        return model_io._verify_containment(path, CONNECTOME_DIR)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"connectome {path} named in current.txt does not exist") from e
    except model_io.UnsafeModel as e:
        raise ValueError(f"connectome {path} named in current.txt rejected: {e}") from e


def _scale_for(
    connectome_file: str,
    *,
    scale_path: Path | None = None,
    content_sha256: str | None = None,
) -> dict | None:
    """The calibrated scale if scale.json exists, refers to this artifact, and matches ``content_sha256`` when both are present."""
    sf = SCALE_FILE if scale_path is None else Path(scale_path)
    try:
        raw, _ = model_io.load_verified_bytes(sf, allow_root=sf.parent)
    except FileNotFoundError:
        return None
    except model_io.UnsafeModel as e:
        raise ValueError(str(e)) from e
    try:
        d = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        log.error("corrupt connectome scale file %s: %s", sf, e)
        raise ValueError(f"corrupt connectome scale file {sf}: {e}") from e
    if not isinstance(d, dict):
        raise ValueError(f"corrupt connectome scale file {sf}: expected JSON object")
    if d.get("connectome") not in (connectome_file, Path(connectome_file).name):
        return None
    scale_sha = d.get("content_sha256")
    if scale_sha and content_sha256:
        if not isinstance(scale_sha, str) or not hmac.compare_digest(scale_sha.strip().lower(), content_sha256.strip().lower()):
            log.warning(
                "ignoring %s: content_sha256 mismatch for %s (scale=%s, connectome=%s)",
                sf, Path(connectome_file).name, str(scale_sha)[:12], content_sha256[:12],
            )
            return None
    return d


def compute_content_sha256(z) -> str:
    """Canonical content digest over every structural and annotation array of a connectome archive:
    ``indices``, ``values_raw``, ``W_KM0``, ``M_KM``, ``root_ids``, ``pop_ranges``, ``nt_sign_mode``,
    ``s0``, ``flybrain_group`` (+ ``flybrain_group_names``), and ``cell_type``."""
    h = hashlib.sha256()

    def _feed(tag: bytes, payload: bytes) -> None:
        h.update(tag)
        h.update(len(payload).to_bytes(8, "big"))
        h.update(payload)

    files = set(z.files) if hasattr(z, "files") else set(z.keys())
    for key in ("indices", "values_raw", "W_KM0", "M_KM", "root_ids"):
        if key in files:
            arr = np.ascontiguousarray(z[key])
            _feed(f"arr:{key}:{arr.dtype.str}:{arr.shape}".encode(), arr.tobytes())
        else:
            _feed(f"missing:{key}".encode(), b"")
    _feed(b"str:pop_ranges", str(z["pop_ranges"]).encode("utf-8") if "pop_ranges" in files else b"")
    _feed(b"str:nt_sign_mode", str(z["nt_sign_mode"]).encode("utf-8") if "nt_sign_mode" in files else b"")
    if "s0" in files:
        _feed(b"f64:s0", np.array(float(z["s0"]), dtype="<f8").tobytes())
    else:
        _feed(b"missing:s0", b"")
    if "flybrain_group" in files:
        arr = np.ascontiguousarray(z["flybrain_group"])
        _feed(f"arr:flybrain_group:{arr.dtype.str}:{arr.shape}".encode(), arr.tobytes())
    else:
        _feed(b"missing:flybrain_group", b"")
    if "flybrain_group_names" in files:
        names = "\x00".join(str(x) for x in np.asarray(z["flybrain_group_names"]).tolist()).encode("utf-8")
        _feed(b"str:flybrain_group_names", names)
    else:
        _feed(b"missing:flybrain_group_names", b"")
    if "cell_type" in files:
        ct = "\x00".join(str(x) for x in np.asarray(z["cell_type"]).tolist()).encode("utf-8")
        _feed(b"str:cell_type", ct)
    else:
        _feed(b"missing:cell_type", b"")
    return h.hexdigest()


def compute_legacy_v1_content_sha256(z) -> str:
    """Pre-v2 connectome content digest (untagged concatenation of core arrays) used solely to verify
    authenticity of existing v1 archives before ``migrate_connectome_v2`` upgrades them to v2."""
    h = hashlib.sha256()
    for key in ("indices", "values_raw", "W_KM0", "root_ids"):
        h.update(np.ascontiguousarray(z[key]).tobytes())
    h.update(str(z["pop_ranges"]).encode("utf-8"))
    h.update(str(z["nt_sign_mode"]).encode("utf-8"))
    return h.hexdigest()


def _verify_content_sha256(
    z,
    expected: str,
    *,
    require_full: bool,
    external_expected: str | None = None,
) -> None:
    files = set(z.files) if hasattr(z, "files") else set(z.keys())
    if external_expected is not None:
        ext = external_expected.strip().lower() if isinstance(external_expected, str) else ""
        if len(ext) != 64 or any(ch not in "0123456789abcdef" for ch in ext):
            raise ValueError("invalid expected_content_sha256")
        actual = compute_content_sha256(z)
        if not hmac.compare_digest(actual, ext):
            raise ValueError(f"connectome external content_sha256 mismatch (expected {ext[:12]}..., got {actual[:12]}...)")
        if expected and not hmac.compare_digest(actual, expected.strip().lower()):
            raise ValueError(f"connectome content_sha256 mismatch (expected {expected[:12]}..., got {actual[:12]}...)")
        return
    if not expected:
        raise ValueError("connectome artifact missing content_sha256")
    required = ("root_ids", "nt_sign_mode", "M_KM", "s0")
    missing = [k for k in required if k not in files]
    if missing:
        if require_full:
            raise ValueError(f"connectome artifact missing {missing} required for content_sha256 verification")
        return
    actual = compute_content_sha256(z)
    exp = expected.strip().lower()
    if not hmac.compare_digest(actual, exp):
        hint = ""
        if all(k in files for k in ("indices", "values_raw", "W_KM0", "root_ids", "pop_ranges", "nt_sign_mode")):
            if hmac.compare_digest(compute_legacy_v1_content_sha256(z), exp):
                hint = "; authentic v1 digest — run `fly-trader migrate-connectome` to upgrade to v2"
        raise ValueError(f"connectome content_sha256 mismatch (expected {expected[:12]}..., got {actual[:12]}...{hint})")


def _atomic_write_text(path: Path, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
        model_io._fsync_dir(p.parent)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def save_connectome(path: str | Path, arrays: dict, *, write_sha256_sidecar: bool = False) -> tuple[str, str]:
    """Atomically write a connectome ``.npz`` with the full canonical ``content_sha256`` (covering ``M_KM``,
    ``flybrain_group``, ``s0``, ``cell_type`` plus weights/indices) and return ``(file_sha256, content_sha256)``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(arrays)
    chash = compute_content_sha256(payload)
    payload["content_sha256"] = np.array(chash)
    fd, tmp_name = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".npz")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        np.savez_compressed(tmp, **payload)
        model_io._fsync_file(tmp)
        os.replace(tmp, p)
        model_io._fsync_dir(p.parent)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    _, file_sha = model_io.load_verified_bytes(p, allow_root=p.parent)
    if write_sha256_sidecar:
        _atomic_write_text(p.with_name(p.name + ".sha256"), file_sha + "\n")
    return file_sha, chash


def migrate_connectome_v2(
    path: str | Path | None = None,
    *,
    geometry_dir: str | Path | None = None,
    write_sha256_sidecar: bool = True,
) -> dict:
    """Verify an existing connectome archive and upgrade authentic legacy v1 digests to v2 atomically.

    Refuses corrupted or tampered files: an archive whose embedded ``content_sha256`` matches neither the
    v2 canonical digest nor the exact pre-v2 v1 digest raises ``ValueError`` and is never modified. Also
    refuses if an existing ``.sha256`` sidecar disagrees with the on-disk bytes. Syncs matching ``scale.json``
    and static 3D brain ``geometry*.json`` metadata when their ``content_sha256`` / ``connectome_sha256``
    equaled the verified old v1 digest.
    """
    is_default = path is None
    p = current_connectome_path() if is_default else Path(path)
    eff_root = CONNECTOME_DIR if is_default else None
    side = p.with_name(p.name + ".sha256")
    eff_sha: str | None = None
    if side.exists() or side.is_symlink():
        try:
            if eff_root is not None:
                side_raw, _ = model_io.load_verified_bytes(side, allow_root=eff_root)
            else:
                _reject_unrooted_symlinks(side)
                _, side_raw, _ = model_io._read_verified_bytes_and_sha(side, allow_root=None)
            eff_sha = side_raw.decode("utf-8", errors="strict").strip().split()[0]
        except (UnicodeDecodeError, IndexError, model_io.UnsafeModel) as e:
            raise ValueError(f"invalid connectome sidecar {side}: {e}") from e
    try:
        if eff_root is not None:
            raw, file_sha = model_io.load_verified_bytes(p, allow_root=eff_root, expected_sha256=eff_sha)
        else:
            _reject_unrooted_symlinks(p)
            _, raw, file_sha = model_io._read_verified_bytes_and_sha(p, expected_sha256=eff_sha, allow_root=None)
        z = model_io.load_npz_bytes(raw, name=p.name)
    except model_io.UnsafeModel as e:
        raise ValueError(str(e)) from e

    files = set(z.files) if hasattr(z, "files") else set(z.keys())
    required = ("indices", "values_raw", "W_KM0", "M_KM", "root_ids", "pop_ranges", "nt_sign_mode", "s0")
    missing = [k for k in required if k not in files]
    if missing:
        raise ValueError(f"connectome artifact missing {missing} required for v2 digest")

    embedded = str(z["content_sha256"]).strip().lower() if "content_sha256" in files else ""
    if not embedded:
        raise ValueError("connectome artifact missing content_sha256")
    v2_sha = compute_content_sha256(z)
    v1_sha = compute_legacy_v1_content_sha256(z)

    if hmac.compare_digest(v2_sha, embedded):
        status = "already_v2"
        old_sha = v1_sha
        new_file_sha = file_sha
        if write_sha256_sidecar and eff_sha is None:
            _atomic_write_text(side, new_file_sha + "\n")
    elif hmac.compare_digest(v1_sha, embedded):
        arrays = {k: z[k] for k in files}
        new_file_sha, v2_sha = save_connectome(p, arrays, write_sha256_sidecar=write_sha256_sidecar)
        status = "migrated"
        old_sha = v1_sha
    else:
        raise ValueError(
            f"connectome content_sha256 failed both v2 and legacy v1 verification "
            f"(embedded {embedded[:12]}..., v2 {v2_sha[:12]}..., v1 {v1_sha[:12]}...); refusing to migrate"
        )

    scale_updated = False
    scale_path = SCALE_FILE if is_default else (p.parent / "scale.json")
    if scale_path.exists() and not scale_path.is_symlink():
        try:
            scale_data = json.loads(scale_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise ValueError(f"corrupt connectome scale file {scale_path}: {e}") from e
        if (
            isinstance(scale_data, dict)
            and scale_data.get("connectome") in (str(p), p.name)
            and scale_data.get("content_sha256") in (None, "", old_sha)
            and scale_data.get("content_sha256") != v2_sha
        ):
            scale_data["content_sha256"] = v2_sha
            _atomic_write_text(scale_path, json.dumps(scale_data, indent=1) + "\n")
            scale_updated = True

    gdir = Path(geometry_dir) if geometry_dir is not None else (Path(__file__).resolve().parents[1] / "ui" / "static" / "brain")
    geometry_updated: list[str] = []
    for gname in ("geometry.json", "geometry_full.json"):
        gp = gdir / gname
        if not gp.exists() or gp.is_symlink():
            continue
        try:
            gmeta = json.loads(gp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (
            isinstance(gmeta, dict)
            and gmeta.get("connectome_file") == p.name
            and gmeta.get("connectome_sha256") == old_sha
        ):
            gmeta["connectome_sha256"] = v2_sha
            _atomic_write_text(gp, json.dumps(gmeta))
            geometry_updated.append(gname)

    return {
        "status": status,
        "path": str(p),
        "file_sha256": new_file_sha,
        "old_content_sha256": old_sha,
        "content_sha256": v2_sha,
        "sidecar": str(side) if side.exists() else None,
        "scale_updated": scale_updated,
        "geometry_updated": geometry_updated,
    }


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

    def __init__(
        self,
        path: str | Path | None = None,
        device: torch.device | str | None = None,
        *,
        expected_sha256: str | None = None,
        expected_content_sha256: str | None = None,
        allow_root: str | Path | None = None,
    ):
        is_default = path is None
        path = current_connectome_path() if is_default else Path(path)
        eff_root = CONNECTOME_DIR if (is_default and allow_root is None) else (Path(allow_root) if allow_root is not None else None)
        eff_sha = expected_sha256
        if is_default and eff_sha is None:
            side = path.with_name(path.name + ".sha256")
            try:
                side_raw, _ = model_io.load_verified_bytes(side, allow_root=CONNECTOME_DIR)
                eff_sha = side_raw.decode("utf-8", errors="strict").strip().split()[0]
            except FileNotFoundError:
                pass
            except (UnicodeDecodeError, IndexError, model_io.UnsafeModel) as e:
                raise ValueError(f"invalid connectome sidecar {side}: {e}") from e
        try:
            if eff_root is not None:
                raw, file_sha = model_io.load_verified_bytes(path, allow_root=eff_root, expected_sha256=eff_sha)
            else:
                _reject_unrooted_symlinks(path)
                _, raw, file_sha = model_io._read_verified_bytes_and_sha(path, expected_sha256=eff_sha, allow_root=None)
            z = model_io.load_npz_bytes(raw, name=path.name)
        except model_io.UnsafeModel as e:
            raise ValueError(str(e)) from e
        self.path = path
        self.file_sha256 = file_sha
        self.content_sha256 = str(z["content_sha256"]) if "content_sha256" in z else ""
        _verify_content_sha256(z, self.content_sha256, require_full=is_default, external_expected=expected_content_sha256)
        self.N = int(z["N"])
        self.pop_ranges = {k: (int(a), int(b)) for k, (a, b) in json.loads(str(z["pop_ranges"])).items()}
        local_scale = path.parent / "scale.json"
        if local_scale.exists() or local_scale.is_symlink() or not is_default:
            scale = _scale_for(path.name, scale_path=local_scale, content_sha256=self.content_sha256)
        else:
            scale = _scale_for(path.name, scale_path=SCALE_FILE, content_sha256=self.content_sha256)
        self.pathway_gains = dict((scale or {}).get("pathway_gains") or {})
        raw_i = torch.from_numpy(np.ascontiguousarray(z["indices"])).to(torch.int64); raw_v = torch.from_numpy(np.ascontiguousarray(z["values_raw"])).to(torch.float32)
        self.mbon_compartment, self.compartment_names = mbon_compartments(raw_i, raw_v, self.pop_ranges, z["cell_type"] if "cell_type" in z else None)
        self.indices, self.values_raw = apply_pathway_gains(raw_i, raw_v, self.pop_ranges, self.pathway_gains)
        self.W_KM0 = torch.from_numpy(np.ascontiguousarray(z["W_KM0"])).to(torch.float32)
        self.M_KM = torch.from_numpy(np.ascontiguousarray(z["M_KM"])).to(torch.bool)
        # FlyBrain's finer annotation per neuron (VIS_R1R6, VIS_ME, LPTC, ...): the Kalshi fly finds its photoreceptors by it
        self.flybrain_group = np.asarray(z["flybrain_group"]) if "flybrain_group" in z else None
        self.flybrain_group_names = [str(x) for x in z["flybrain_group_names"]] if "flybrain_group_names" in z else []
        self.spectral_radius_raw = float(z["spectral_radius_raw"])
        self.s = float(scale["s"]) if scale and "s" in scale else float(z["s0"])
        self.s_km = float(scale["s_km"]) if scale and "s_km" in scale else None
        self.device = device if isinstance(device, torch.device) else resolve_device(device)

    @classmethod
    def load(
        cls,
        path: str | Path | None = None,
        device: torch.device | str | None = None,
        *,
        expected_sha256: str | None = None,
        expected_content_sha256: str | None = None,
        allow_root: str | Path | None = None,
    ) -> "Connectome":
        """The artifact named in data/brain/connectome/current.txt (or ``path``)."""
        return cls(
            path,
            device=device,
            expected_sha256=expected_sha256,
            expected_content_sha256=expected_content_sha256,
            allow_root=allow_root,
        )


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
        raise ValueError("the connectome artifact carries no flybrain_group annotation; rebuild it (brain/connectome_build.py)")
    want = [i for i, n in enumerate(names) if n in PHOTORECEPTOR_GROUPS]
    rows = np.flatnonzero(np.isin(fg[lo:hi], want)) + lo
    if not len(rows):
        raise ValueError(f"no photoreceptor rows: VISUAL groups present are {sorted(set(names[int(g)] for g in set(fg[lo:hi].tolist()) if int(g) < len(names)))}")
    return torch.from_numpy(rows.astype(np.int64))
