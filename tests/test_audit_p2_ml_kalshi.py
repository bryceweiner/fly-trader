"""Comprehensive regression tests for P2 ML/Kalshi audit remediation:
- CRYPTO-02: model_io O_NOFOLLOW dir_fd containment, load_verified_bytes (zero TOCTOU), .npz pickle rejection;
             connectome intermediate-symlink check, full canonical digest (M_KM/flybrain_group/s0/cell_type) + external sha256;
             kalshi/selector safe non-pickle .skops atomic serialization & load_verified_bytes.
- CRYPTO-08: shared kalshi/auth.py (canonical_sign_path query-strip, expanduser, O_NOFOLLOW, 0600 mode, key cache)
             wired into kalshi/client.py and kalshi/stream.py.
- CONS-12:   kalshi/stream.py thread-safe fill_queue marshalling, kalshi_ws_cursors persistence, REST fill catch-up dedup.
- STRUCT-05: kalshi/live.py pre-HTTP deterministic client_order_id + timeout/startup reconcile + anti-resurrection;
             kalshi/maker.py strict bid_cents < ask_cents & opposing-quote cancel-before-post;
             kalshi/paper.py minute-0 cash reservation & FIFO binary $0/$1 multi-lot/partial settlement.
- GAP-01:    kalshi/fly_replay.py O(1) pos_of lookup, market-relative brier_skill, AND gate + kalshi/selector.py reachable holdout gate.
- GAP-03:    train/fly_replay.py single-chain rh/ely slot_key + fly.line_for / fly.sizing_for / size_log['ev@rh'] parity.
- GAP-04:    train/strategies.py & train/fly_calibrate.py market-parameterized return_cap (None for Kalshi binaries, 3.0 for memecoins).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import threading
import time
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from sklearn.ensemble import HistGradientBoostingClassifier

from fly_trader import config
from fly_trader.brain import connectome as cn
from fly_trader.kalshi import (
    auth as k_auth,
    client as k_client,
    fly as k_fly,
    fly_replay as k_replay,
    live as k_live,
    maker as k_maker,
    paper as k_paper,
    selector as k_sel,
    stream as k_stream,
)
from fly_trader.kalshi.features import K_COLS, MarketMeta
from fly_trader.train import (
    decisions,
    fly_calibrate,
    fly_replay,
    fly_selector,
    model_io,
    strategies as S,
)
from fly_trader.train.scaling import RobustScaler
from tests.test_fly_distill import _graph as _memecoin_graph, _market_ds
from tests.test_kalshi_fly import _ds as _kalshi_ds, _graph as _kalshi_graph, _teacher as _kalshi_teacher


# =====================================================================
# Helpers
# =====================================================================


def _gen_rsa_pem() -> tuple[rsa.RSAPrivateKey, bytes]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    return key, pem


def _full_connectome_arrays() -> dict:
    pops = {
        "KC": [0, 4],
        "MBON_APP": [4, 5],
        "MBON_AV": [5, 6],
        "MBON_OTHER": [6, 7],
        "DAN_PAM": [7, 8],
        "VISUAL": [8, 10],
        "DESCENDING": [10, 12],
    }
    post = [4, 0, 10, 11, 9, 10]
    pre = [7, 7, 4, 5, 8, 9]
    W = np.zeros((4, 3), np.float32)
    W[0, 0] = 7.0
    W[1, 1] = 2.0
    W[3, 2] = 1.0
    fg = np.array([9, 9, 9, 9, 9, 9, 9, 9, 0, 1, 9, 9], dtype=np.int32)
    fg_names = np.array(["VIS_R1R6", "VIS_ME", "X", "Y", "Z", "A", "B", "C", "D", "CENTRAL"])
    cell_type = np.array([f"CT_{i}" for i in range(12)], dtype=str)
    return {
        "N": np.int64(12),
        "indices": np.array([post, pre], dtype=np.int64),
        "values_raw": np.array([3, 2, 5, -4, 1, 6], dtype=np.float32),
        "pop_ranges": np.array(json.dumps(pops)),
        "W_KM0": W,
        "M_KM": W != 0,
        "root_ids": np.arange(100, 112, dtype=np.int64),
        "nt_sign_mode": np.array("shiu"),
        "flybrain_group": fg,
        "flybrain_group_names": fg_names,
        "cell_type": cell_type,
        "spectral_radius_raw": np.float64(10.0),
        "s0": np.float64(0.1),
    }


def _beat(conn):
    run = str(uuid.uuid4())
    conn.execute("INSERT INTO runs (run_id, kind, status) VALUES (%s, 'kalshi_fly', 'running')", (run,))
    m1 = datetime(2026, 9, 22, 12, 0, tzinfo=timezone.utc)
    beat = conn.execute(
        "INSERT INTO beats (run_id, ts, beat_no, n_slots_active) VALUES (%s,%s,1,0) RETURNING id",
        (run, m1),
    ).fetchone()["id"]
    return run, beat, m1


# =====================================================================
# 1. [CRYPTO-02] model_io, connectome, kalshi/selector
# =====================================================================


def test_crypto02_model_io_rejects_intermediate_dir_symlink_and_verifies_bytes(tmp_path):
    root = tmp_path / "root"
    real_dir = root / "real_sub"
    real_dir.mkdir(parents=True)
    target = real_dir / "weights.pt"
    model_io.torch_save({"w": torch.ones(3)}, target)

    # Intermediate symlink directory INSIDE allow_root pointing to another directory inside allow_root.
    # Old p.parent.resolve() missed this completely!
    link_dir = root / "link_sub"
    link_dir.symlink_to(real_dir)
    via_link_dir = link_dir / "weights.pt"

    with pytest.raises(model_io.UnsafeModel, match="symlink"):
        model_io._verify_containment(via_link_dir, root)
    with pytest.raises(model_io.UnsafeModel, match="symlink"):
        model_io.load_verified_bytes(via_link_dir, allow_root=root)

    # Intermediate symlink directory pointing OUTSIDE allow_root.
    ext_dir = tmp_path / "external"
    ext_dir.mkdir()
    ext_file = ext_dir / "evil.pt"
    model_io.torch_save({"w": torch.zeros(2)}, ext_file)
    escape_dir = root / "escape_sub"
    escape_dir.symlink_to(ext_dir)
    with pytest.raises(model_io.UnsafeModel, match="symlink"):
        model_io._verify_containment(escape_dir / "evil.pt", root)
    with pytest.raises(model_io.UnsafeModel, match="symlink"):
        model_io.load_verified_bytes(escape_dir / "evil.pt", allow_root=root)

    # Leaf symlink rejected.
    leaf_link = real_dir / "leaf.pt"
    leaf_link.symlink_to(target)
    with pytest.raises(model_io.UnsafeModel, match="symlink"):
        model_io.load_verified_bytes(leaf_link, allow_root=root)

    # Parent traversal rejected.
    with pytest.raises(model_io.UnsafeModel, match="escapes"):
        model_io.load_verified_bytes(root / "real_sub" / ".." / "real_sub" / "weights.pt", allow_root=root)

    # Legitimate path returns exact (bytes, sha256) and verifies expected_sha256.
    raw, sha = model_io.load_verified_bytes(target, allow_root=root)
    assert sha == hashlib.sha256(raw).hexdigest()
    raw2, sha2 = model_io.load_verified_bytes(target, allow_root=root, expected_sha256=sha)
    assert raw2 == raw and sha2 == sha
    with pytest.raises(model_io.UnsafeModel, match="sha256"):
        model_io.load_verified_bytes(target, allow_root=root, expected_sha256="f" * 64)


def test_crypto02_model_io_npz_rejects_object_pickle_payload(tmp_path):
    root = tmp_path / "m"
    root.mkdir()
    good = root / "good.npz"
    np.savez(good, a=np.array([1.0, 2.0], dtype=np.float32))
    model_io.check_file(good, allow_root=root)

    bad = root / "bad.npz"
    obj_arr = np.array([{"evil": 1}], dtype=object)
    np.savez(bad, payload=obj_arr)
    with pytest.raises(model_io.UnsafeModel, match="allow_pickle=False|object"):
        model_io.check_file(bad, allow_root=root)
    raw_bad, _ = model_io.load_verified_bytes(bad, allow_root=root)
    with pytest.raises(model_io.UnsafeModel):
        model_io.load_npz_bytes(raw_bad, name="bad.npz")


def test_crypto02_connectome_intermediate_symlink_full_digest_and_external_sha(tmp_path, monkeypatch):
    cdir = tmp_path / "connectome"
    sub = cdir / "v1"
    sub.mkdir(parents=True)
    monkeypatch.setattr(cn, "CONNECTOME_DIR", cdir)
    monkeypatch.setattr(cn, "CURRENT_FILE", cdir / "current.txt")
    monkeypatch.setattr(cn, "SCALE_FILE", cdir / "scale.json")

    arrays = _full_connectome_arrays()
    art = sub / "c.npz"
    file_sha, content_sha = cn.save_connectome(art, arrays)
    (cdir / "current.txt").write_text("v1/c.npz\n")

    # Clean load with external file sha256 AND external content sha256 succeeds.
    loaded = cn.Connectome.load(device="cpu", expected_sha256=file_sha, expected_content_sha256=content_sha)
    assert loaded.N == 12 and loaded.file_sha256 == file_sha and loaded.content_sha256 == content_sha

    # Intermediate symlink directory rejected by current_connectome_path AND Connectome.
    link_dir = cdir / "link_v1"
    link_dir.symlink_to(sub)
    (cdir / "current.txt").write_text("link_v1/c.npz\n")
    with pytest.raises(ValueError, match="symlink"):
        cn.current_connectome_path()
    with pytest.raises(ValueError, match="symlink"):
        cn.Connectome(link_dir / "c.npz", device="cpu", allow_root=cdir)
    with pytest.raises(ValueError, match="symlink"):
        cn.Connectome(link_dir / "c.npz", device="cpu")

    # External expected_sha256 catches tampering even if attacker rewrites internal content_sha256!
    tampered_arrays = {**arrays, "s0": np.float64(0.99)}
    tampered = sub / "tampered.npz"
    _t_file_sha, _t_content_sha = cn.save_connectome(tampered, tampered_arrays)
    with pytest.raises(ValueError, match="sha256"):
        cn.Connectome(tampered, device="cpu", expected_sha256=file_sha, allow_root=cdir)
    with pytest.raises(ValueError, match="content_sha256"):
        cn.Connectome(tampered, device="cpu", expected_content_sha256=content_sha, allow_root=cdir)

    # Mutating ANY of M_KM, flybrain_group, s0, or cell_type breaks canonical content_sha256!
    mutations = {
        "M_KM": np.zeros_like(arrays["M_KM"]),
        "flybrain_group": arrays["flybrain_group"] + 1,
        "s0": np.float64(0.25),
        "cell_type": np.array(["MUTATED"] * 12, dtype=str),
    }
    for field_name, bad_val in mutations.items():
        mutated = {**arrays, field_name: bad_val, "content_sha256": np.array(content_sha)}
        p_mut = sub / f"mut_{field_name}.npz"
        np.savez_compressed(p_mut, **mutated)
        assert cn.compute_content_sha256(mutated) != content_sha, f"digest missed mutation of {field_name}"
        with pytest.raises(ValueError, match="content_sha256 mismatch"):
            cn.Connectome(p_mut, device="cpu", allow_root=cdir)


def test_crypto02_connectome_migrate_v1_to_v2_and_reject_tamper(tmp_path, monkeypatch):
    cdir = tmp_path / "connectome"
    gdir = tmp_path / "geometry"
    cdir.mkdir(parents=True)
    gdir.mkdir(parents=True)
    monkeypatch.setattr(cn, "CONNECTOME_DIR", cdir)
    monkeypatch.setattr(cn, "CURRENT_FILE", cdir / "current.txt")
    monkeypatch.setattr(cn, "SCALE_FILE", cdir / "scale.json")

    arrays = _full_connectome_arrays()
    v1_sha = cn.compute_legacy_v1_content_sha256(arrays)
    v2_sha = cn.compute_content_sha256(arrays)
    assert v1_sha != v2_sha

    art = cdir / "fafb783_legacy.npz"
    np.savez_compressed(art, **{**arrays, "content_sha256": np.array(v1_sha)})
    (cdir / "current.txt").write_text("fafb783_legacy.npz\n")
    (cdir / "scale.json").write_text(json.dumps({
        "connectome": "fafb783_legacy.npz",
        "content_sha256": v1_sha,
        "s": 0.004,
    }))
    for gname in ("geometry.json", "geometry_full.json"):
        (gdir / gname).write_text(json.dumps({
            "version": 1,
            "connectome_file": "fafb783_legacy.npz",
            "connectome_sha256": v1_sha,
        }))

    # Pre-migration load strictly fails closed (with migration hint).
    with pytest.raises(ValueError, match="migrate-connectome"):
        cn.Connectome.load(device="cpu")

    # Tampered v1 archive is refused by migrate_connectome_v2 and never gets a sidecar.
    bad = cdir / "tampered_v1.npz"
    bad_arrays = {**arrays, "values_raw": arrays["values_raw"] * 2.0, "content_sha256": np.array(v1_sha)}
    np.savez_compressed(bad, **bad_arrays)
    with pytest.raises(ValueError, match="refusing to migrate"):
        cn.migrate_connectome_v2(bad, geometry_dir=gdir)
    assert not (cdir / "tampered_v1.npz.sha256").exists()

    # Authentic v1 archive upgrades cleanly to v2 + sidecar + scale.json + geometry*.json.
    res = cn.migrate_connectome_v2(geometry_dir=gdir)
    assert res["status"] == "migrated"
    assert res["old_content_sha256"] == v1_sha
    assert res["content_sha256"] == v2_sha
    assert res["scale_updated"] is True
    assert set(res["geometry_updated"]) == {"geometry.json", "geometry_full.json"}
    side = cdir / "fafb783_legacy.npz.sha256"
    assert side.exists() and side.read_text().strip() == res["file_sha256"]
    assert json.loads((cdir / "scale.json").read_text())["content_sha256"] == v2_sha
    assert json.loads((gdir / "geometry.json").read_text())["connectome_sha256"] == v2_sha
    assert json.loads((gdir / "geometry_full.json").read_text())["connectome_sha256"] == v2_sha

    # Strict Connectome.load() now passes with both canonical v2 digest and .sha256 sidecar.
    loaded = cn.Connectome.load(device="cpu")
    assert loaded.content_sha256 == v2_sha
    assert loaded.file_sha256 == res["file_sha256"]

    # Idempotent re-run reports already_v2.
    res2 = cn.migrate_connectome_v2(geometry_dir=gdir)
    assert res2["status"] == "already_v2"
    assert res2["content_sha256"] == v2_sha

    # Corrupt sidecar is rejected rather than overwritten.
    side.write_text("0" * 64 + "\n")
    with pytest.raises(ValueError, match="sha256"):
        cn.migrate_connectome_v2(geometry_dir=gdir)


def test_crypto02_kalshi_selector_safe_non_pickle_round_trip_and_rejections(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "BRAIN_DIR", tmp_path)
    monkeypatch.setattr(k_sel, "SELECTOR_DIR", tmp_path / "kalshi_selectors")

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int8)
    sc = RobustScaler.fit(X)
    clf = HistGradientBoostingClassifier(max_iter=5, random_state=0).fit(sc.transform(X), y)
    model = k_sel.KalshiSelectorModel(
        stack={
            "strategies": {
                "ev": {
                    "gbm": clf, "scaler": sc, "cols": ["a", "b", "c", "d"],
                    "line": 0.01, "hold_min": "taker", "thr": {}, "high": None, "meta": None, "sizing": [],
                }
            },
            "veto": None, "combine": "score", "spec": "kalshi",
        },
        cols=["a", "b", "c", "d"],
        trained_through="2026-10-01",
        metrics={"deployable": True, "data": dict(k_sel.DATA_VERSION)},
    )

    out_dir = tmp_path / "kalshi_selectors"
    out_dir.mkdir(parents=True)
    skops_path, sha = k_sel.save_artifact(model, out_dir / "kalshi_test.skops")
    loaded = k_sel.load_verified_selector(str(skops_path), sha, allow_root=tmp_path)
    assert isinstance(loaded, k_sel.KalshiSelectorModel)
    assert np.allclose(
        model.probabilities(X, ["a", "b", "c", "d"])["ev"],
        loaded.probabilities(X, ["a", "b", "c", "d"])["ev"],
    )

    # Wrong SHA rejected.
    assert k_sel.load_verified_selector(str(skops_path), "0" * 64, allow_root=tmp_path) is None
    # Missing SHA rejected.
    assert k_sel.load_verified_selector(str(skops_path), "", allow_root=tmp_path) is None
    # .joblib file rejected outright (zero joblib.load!).
    jb = out_dir / "legacy.joblib"
    jb.write_bytes(b"\x80\x04N.")
    jb_sha = hashlib.sha256(jb.read_bytes()).hexdigest()
    assert k_sel.load_verified_selector(str(jb), jb_sha, allow_root=tmp_path) is None
    # Intermediate symlink rejected.
    link_dir = tmp_path / "link_sel"
    link_dir.symlink_to(out_dir)
    assert k_sel.load_verified_selector(str(link_dir / "kalshi_test.skops"), sha, allow_root=tmp_path) is None
    # Path escaping allow_root rejected.
    ext_skops, ext_sha = k_sel.save_artifact(model, tmp_path.parent / f"ext_{tmp_path.name}.skops")
    try:
        assert k_sel.load_verified_selector(str(ext_skops), ext_sha, allow_root=tmp_path) is None
    finally:
        ext_skops.unlink(missing_ok=True)


# =====================================================================
# 2. [CRYPTO-08] Shared Kalshi RSA-PSS Auth Helper
# =====================================================================


def test_crypto08_kalshi_auth_canonical_path_permissions_symlink_cache_and_signing(tmp_path, monkeypatch):
    k_auth.clear_key_cache()

    # Query strings and fragments are ALWAYS stripped.
    assert k_auth.canonical_sign_path("https://api.elections.kalshi.com/trade-api/v2/portfolio/orders?status=resting&limit=50") == "/trade-api/v2/portfolio/orders"
    assert k_auth.canonical_sign_path("wss://api.elections.kalshi.com/trade-api/ws/v2?token=abc#frag") == "/trade-api/ws/v2"
    assert k_auth.canonical_sign_path("/trade-api/v2/markets?cursor=xyz") == "/trade-api/v2/markets"
    assert k_auth.canonical_sign_path("trade-api/ws/v2?x=1") == "/trade-api/ws/v2"
    with pytest.raises(ValueError):
        k_auth.canonical_sign_path("   ")
    with pytest.raises(ValueError):
        k_auth.canonical_sign_path("/trade-api/v2/markets\r\nX-Inject: 1")

    key_obj, pem_bytes = _gen_rsa_pem()
    kdir = tmp_path / "keys"
    kdir.mkdir(mode=0o700)
    pem_file = kdir / "kalshi.pem"
    pem_file.write_bytes(pem_bytes)

    # Group/world readable mode (0644) MUST be rejected.
    os.chmod(pem_file, 0o644)
    with pytest.raises(PermissionError, match="0600"):
        k_auth.load_private_key(pem_file)
    os.chmod(pem_file, 0o640)
    with pytest.raises(PermissionError, match="0600"):
        k_auth.load_private_key(pem_file)

    # 0600 succeeds, caches per (resolved_path, mtime_ns, size).
    os.chmod(pem_file, 0o600)
    parse_calls = []
    real_load = serialization.load_pem_private_key

    def spy_load(data, password=None):
        parse_calls.append(1)
        return real_load(data, password=password)

    monkeypatch.setattr(k_auth.serialization, "load_pem_private_key", spy_load)
    k1 = k_auth.load_private_key(pem_file)
    k2 = k_auth.load_private_key(pem_file)
    assert k1 is k2 and len(parse_calls) == 1

    # Leaf symlink and intermediate directory symlink rejected.
    leaf_link = kdir / "leaf.pem"
    leaf_link.symlink_to(pem_file)
    with pytest.raises(ValueError, match="symlink"):
        k_auth.load_private_key(leaf_link)
    dir_link = tmp_path / "keys_link"
    dir_link.symlink_to(kdir)
    with pytest.raises(ValueError, match="symlink"):
        k_auth.load_private_key(dir_link / "kalshi.pem")

    # expanduser() works cleanly (HOME -> tmp_path).
    monkeypatch.setenv("HOME", str(tmp_path))
    k3 = k_auth.load_private_key("~/keys/kalshi.pem")
    assert k3 is k1

    # Verify cryptographic signature via both kalshi/client.py and kalshi/stream.py (query stripped!).
    monkeypatch.setattr(config, "KALSHI_API_KEY_ID", "kid-test-123")
    monkeypatch.setattr(config, "KALSHI_PRIVATE_KEY_PATH", "~/keys/kalshi.pem")
    monkeypatch.setattr(config, "KALSHI_WS_URL", "wss://api.elections.kalshi.com/trade-api/ws/v2?session=abc&foo=bar")

    ts_ms = 1790000000123
    ws_hdrs = k_stream.auth_headers(ts_ms=ts_ms)
    assert ws_hdrs is not None
    assert ws_hdrs["KALSHI-ACCESS-KEY"] == "kid-test-123"
    assert ws_hdrs["KALSHI-ACCESS-TIMESTAMP"] == str(ts_ms)
    import base64
    sig_ws = base64.b64decode(ws_hdrs["KALSHI-ACCESS-SIGNATURE"])
    key_obj.public_key().verify(
        sig_ws,
        f"{ts_ms}GET/trade-api/ws/v2".encode("utf-8"),
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
        hashes.SHA256(),
    )

    cli = k_client.KalshiRest(subaccount=1, base_url="http://127.0.0.1:9")
    rest_hdrs = cli.auth_headers("GET", "https://api.elections.kalshi.com/trade-api/v2/portfolio/fills?min_ts=100", ts_ms=ts_ms)
    sig_rest = base64.b64decode(rest_hdrs["KALSHI-ACCESS-SIGNATURE"])
    key_obj.public_key().verify(
        sig_rest,
        f"{ts_ms}GET/trade-api/v2/portfolio/fills".encode("utf-8"),
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
        hashes.SHA256(),
    )


# =====================================================================
# 3. [CONS-12] Kalshi Stream Queue Marshalling, Cursors & REST Fill Catch-up
# =====================================================================


def test_cons12_stream_fill_queue_cursors_and_rest_catchup_dedup(db_conn):
    db_conn.execute("DELETE FROM kalshi_fills WHERE trade_id LIKE 'p2-t%'")
    db_conn.execute("DELETE FROM kalshi_ws_cursors WHERE channel IN ('fill', 'ticker', 'user_orders')")
    db_conn.commit()

    agg = k_stream.Aggregator()
    base_ts = 1790090000.0
    agg.ingest({"type": "subscribed", "msg": {"channel": "fill", "sid": 4}})

    # Marshal 40 fills from 4 producer threads concurrently into fill_queue.
    def _produce(worker_id: int):
        for i in range(10):
            tid = f"p2-t{worker_id}-{i}"
            agg.ingest({
                "type": "fill",
                "msg": {
                    "trade_id": tid, "order_id": f"ord-{worker_id}", "market_ticker": "TST-Q",
                    "side": "yes", "action": "buy", "yes_price_dollars": "0.5200", "count_fp": "2.00",
                    "fee_cost_dollars": "0.0200", "is_taker": True, "ts": base_ts + worker_id * 10 + i,
                },
            })

    threads = [threading.Thread(target=_produce, args=(w,)) for w in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Also record a sequenced fill to verify persisted last_seq.
    agg.ingest({
        "type": "fill", "sid": 4, "seq": 17,
        "msg": {
            "trade_id": "p2-tseq", "order_id": "ord-seq", "market_ticker": "TST-Q",
            "side": "yes", "action": "buy", "yes_price_dollars": "0.5500", "count_fp": "1.00",
            "fee_cost_dollars": "0.0100", "is_taker": False, "ts": base_ts + 100.0,
        },
    })
    assert agg.fill_queue.qsize() == 41

    written = agg.write_private()
    assert written == 41 and agg.fill_queue.empty()

    cur = k_stream.load_ws_cursor(db_conn, "fill")
    assert cur is not None and int(cur["last_seq"]) == 17
    assert cur["last_fill_ts"] == datetime.fromtimestamp(base_ts + 100.0, timezone.utc)

    # REST catch-up starts at persisted cursor minus 60s, deduplicates p2-tseq, and inserts missed fill p2-trest!
    seen_min_ts = []

    class FakeRestFills:
        def fills(self, subaccount=None, min_ts=None):
            seen_min_ts.append(min_ts)
            return [
                {
                    "trade_id": "p2-tseq", "order_id": "ord-seq", "ticker": "TST-Q",
                    "side": "yes", "action": "buy", "yes_price_dollars": "0.5500", "count_fp": "1.00",
                    "fee_cost_dollars": "0.0100", "is_taker": False, "ts": base_ts + 100.0,
                },
                {
                    "trade_id": "p2-trest", "order_id": "ord-rest", "ticker": "TST-Q",
                    "side": "yes", "action": "buy", "yes_price_dollars": "0.6000", "count_fp": "3.00",
                    "fee_cost_dollars": "0.0300", "is_taker": True, "ts": base_ts + 150.0,
                },
            ]

    n1 = k_stream.catchup_fills_rest(rest=FakeRestFills(), subaccount=1, agg=agg)
    assert n1 == 1
    assert seen_min_ts[0] == int(base_ts + 100.0) - 60
    # Second catch-up inserts 0 duplicates.
    n2 = k_stream.catchup_fills_rest(rest=FakeRestFills(), subaccount=1, agg=agg)
    assert n2 == 0
    cur2 = k_stream.load_ws_cursor(db_conn, "fill")
    assert cur2["last_fill_ts"] == datetime.fromtimestamp(base_ts + 150.0, timezone.utc)
    cnt_db = db_conn.execute("SELECT count(*) AS c FROM kalshi_fills WHERE trade_id LIKE 'p2-t%'").fetchone()["c"]
    assert int(cnt_db) == 42

    db_conn.execute("DELETE FROM kalshi_fills WHERE trade_id LIKE 'p2-t%'")
    db_conn.execute("DELETE FROM kalshi_ws_cursors WHERE channel IN ('fill', 'ticker', 'user_orders')")
    db_conn.commit()


# =====================================================================
# 4. [STRUCT-05] kalshi/live.py, kalshi/maker.py, kalshi/paper.py
# =====================================================================


def test_struct05_live_cloid_pre_persisted_timeout_reconcile_and_no_resurrection(db_conn, monkeypatch):
    monkeypatch.setattr(config, "KALSHI_SUBACCOUNT", 7)
    monkeypatch.setattr(config, "KALSHI_CAPITAL_USD", 100.0)
    monkeypatch.setattr(config, "KALSHI_CASH_FLOOR_USD", 5.0)
    monkeypatch.setattr(config, "KALSHI_TAKER_LIVE", True)
    monkeypatch.setattr(config, "KALSHI_MAKER_LIVE", True)
    for tbl in ("kalshi_positions", "kalshi_orders", "kalshi_fills"):
        db_conn.execute(f"DELETE FROM {tbl}")
    run, beat, m1 = _beat(db_conn)
    did1 = db_conn.execute(
        "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, size_sol, forced) VALUES (%s,%s,%s,'K1','yes','kalshi_maker_post',1.0,false) RETURNING id",
        (beat, run, m1),
    ).fetchone()["id"]
    did2 = db_conn.execute(
        "INSERT INTO decisions (beat_id, run_id, ts, mint, pool, kind, size_sol, forced) VALUES (%s,%s,%s,'K2','yes','kalshi_maker_post',1.0,false) RETURNING id",
        (beat, run, m1),
    ).fetchone()["id"]

    # 1. Verify client_order_id is persisted in kalshi_orders BEFORE HTTP create_order executes,
    #    and verify timeout order is reconciled strictly by client_order_id (adopt or cancel orphan).
    saw_pre_persisted = []
    canceled_ids = []

    class TimeoutRest:
        def __init__(self):
            self.exchange_orders = []
            self.create_count = 0

        def create_order(self, ticker, side, price_cents, count, *, tif, post_only, expiration_ts, client_order_id, subaccount, action="buy"):
            self.create_count += 1
            row = db_conn.execute(
                "SELECT status, client_order_id FROM kalshi_orders WHERE book = %s AND client_order_id = %s",
                (k_live.BOOKS["maker"], client_order_id),
            ).fetchone()
            saw_pre_persisted.append(dict(row) if row else None)
            # Simulate exchange accepted order on the wire, then HTTP response timed out!
            self.exchange_orders.append({
                "order_id": f"ex-{self.create_count}",
                "client_order_id": client_order_id,
                "ticker": ticker, "side": side, "status": "resting",
                "fill_count_fp": "0.00", "remaining_count_fp": f"{count:.2f}",
                "yes_price_dollars": f"{price_cents / 100:.4f}",
            })
            raise TimeoutError("simulated read timeout")

        def orders(self, status=None, subaccount=None, **kw):
            if status == "resting":
                return [o for o in self.exchange_orders if o["status"] == "resting"]
            return list(self.exchange_orders)

        def cancel_order(self, order_id, sub=None):
            canceled_ids.append(order_id)
            for o in self.exchange_orders:
                if o["order_id"] == order_id:
                    o["status"] = "canceled"
            return {"order_id": order_id, "status": "canceled"}

        def fills(self, sub=None, **kw):
            return []

        def positions(self, sub=None):
            return [
                # Stale exchange snapshot for already-closed position P-CLOSED (timestamp before close!)
                {
                    "ticker": "P-CLOSED", "position_fp": "5.00",
                    "market_exposure_dollars": "2.50", "fees_paid_dollars": "0.05",
                    "last_updated_ts": (m1 - timedelta(minutes=10)).isoformat(),
                },
            ]

    rest = TimeoutRest()
    mirror = k_live.KalshiLiveMirror(rest=rest)

    # First submission times out, immediately adopts by client_order_id!
    resp1, row1 = mirror._submit(
        db_conn, book=k_live.BOOKS["maker"], decision_id=did1, ticker="K1", side="yes",
        price=55, count=2.0, tif="good_till_canceled", post_only=True, exp_ts=m1.timestamp() + 3600, strategy="ev",
    )
    assert saw_pre_persisted == [{"status": "submitting", "client_order_id": f"fly-{did1}"}]
    assert resp1 is not None and resp1["order_id"] == "ex-1"
    saved1 = db_conn.execute("SELECT order_id, status, client_order_id FROM kalshi_orders WHERE id = %s", (row1,)).fetchone()
    assert saved1["order_id"] == "ex-1" and saved1["status"] == "resting" and saved1["client_order_id"] == f"fly-{did1}"

    # Duplicate submit with same decision_id/cloid MUST NOT send a second HTTP create_order!
    _resp_dup, row_dup = mirror._submit(
        db_conn, book=k_live.BOOKS["maker"], decision_id=did1, ticker="K1", side="yes",
        price=55, count=2.0, tif="good_till_canceled", post_only=True, exp_ts=m1.timestamp() + 3600, strategy="ev",
    )
    assert row_dup == row1 and rest.create_count == 1

    # Orphan resting order left in status='timeout' cancelled cleanly on reconcile_by_client_order_id(cancel_orphans=True).
    coid2 = f"fly-{did2}"
    db_conn.execute(
        "INSERT INTO kalshi_orders (book, client_order_id, decision_id, ticker, side, action, price_cents, count, tif, post_only, status, subaccount) "
        "VALUES (%s,%s,%s,'K2','yes','buy',45,3,'good_till_canceled',true,'timeout',7)",
        (k_live.BOOKS["maker"], coid2, did2),
    )
    rest.exchange_orders.append({
        "order_id": "ex-orphan-2", "client_order_id": coid2, "ticker": "K2", "side": "yes",
        "status": "resting", "fill_count_fp": "0.00", "remaining_count_fp": "3.00", "yes_price_dollars": "0.4500",
    })
    rec = mirror.reconcile_by_client_order_id(db_conn, cancel_orphans=True)
    assert rec["canceled"] == 1 and "ex-orphan-2" in canceled_ids
    row2 = db_conn.execute("SELECT order_id, status FROM kalshi_orders WHERE client_order_id = %s", (coid2,)).fetchone()
    assert row2["order_id"] == "ex-orphan-2" and row2["status"] == "canceled"

    # 2. Prevent position resurrection: closed position + old fill MUST NOT be re-opened by stale exchange snapshot!
    db_conn.execute(
        "INSERT INTO kalshi_positions (book, ticker, side, contracts, cost_cents, fee_cents, avg_price_cents, opened_at, closed_at, order_id, status, realized_cents) "
        "VALUES (%s,'P-CLOSED','yes',5,250,5,50,%s,%s,'ord-closed-1','closed',-10)",
        (k_live.BOOKS["taker"], m1 - timedelta(minutes=15), m1 - timedelta(minutes=2)),
    )
    db_conn.execute(
        "INSERT INTO kalshi_fills (trade_id, order_id, book, ticker, side, price_cents, count, fee_cents, is_taker, action, ts) "
        "VALUES ('fill-closed-1','ord-closed-1',%s,'P-CLOSED','yes',50,5,5,true,'buy',%s)",
        (k_live.BOOKS["taker"], m1 - timedelta(minutes=15)),
    )
    ctx = SimpleNamespace(conn=db_conn, m1=m1, m1_epoch=m1.timestamp(), quotes={}, metas={})
    adopted = mirror._sync_positions_rest(db_conn, ctx)
    assert adopted == 0
    assert k_paper.open_positions(db_conn, k_live.BOOKS["taker"]) == []
    assert k_paper.open_positions(db_conn, k_live.BOOKS["maker"]) == []


def test_struct05_maker_enforces_non_crossing_and_cancels_opposing_before_post(db_conn, monkeypatch):
    monkeypatch.setattr(config, "KALSHI_CAPITAL_USD", 100.0)
    monkeypatch.setattr(config, "KALSHI_MAKER_QUIET_MIN", 30.0)
    monkeypatch.setattr(config, "KALSHI_MAKER_TTL_H", 6.0)
    for tbl in ("kalshi_positions", "kalshi_orders"):
        db_conn.execute(f"DELETE FROM {tbl}")
    run, beat, m1 = _beat(db_conn)
    now = m1.timestamp()
    book = k_paper.BOOKS["maker"]
    table = [{"lo": 0.0, "n": 50, "mean": 0.05, "win": 0.7, "kelly": 0.10}]
    metas = {"M1": MarketMeta("M1", close_ts=now + 2 * 86400, maker_fee=0.0)}

    # Strict bid_cents < ask_cents in rest_price.
    with pytest.raises(ValueError, match="crossed|invalid"):
        k_maker.rest_price(50.0, 50.0)
    with pytest.raises(ValueError, match="crossed|invalid"):
        k_maker.rest_price(55.0, 50.0)
    assert k_maker.rest_price(50.0, 52.0) == 51
    assert k_maker.opposing_quotes_cross(55.0, 45.0) is True   # 55 >= 100 - 45 (matches!)
    assert k_maker.opposing_quotes_cross(54.0, 45.0) is False  # 54 < 55 (strictly non-crossing)

    # Locked/crossed market quote in decide_plan is blocked (not posted).
    d_bad = k_maker.decide_plan(
        db_conn, book=book, run_id=run, beat_id=beat, ts=m1, now=now,
        picks=[{"ticker": "M1", "side": "yes", "p": 0.8, "edge": 0.08, "line": 0.02, "table": table, "strategy": "ev"}],
        quotes={"M1": (60.0, 60.0)}, metas=metas,
    )
    assert d_bad["posted"] == []

    # Same-minute opposing picks whose rest prices would cross/match (yes 50 + no 50 >= 100) keep only higher edge.
    # Market quote (49, 51): yes rest=50, no bid=49 ask=51 -> no rest=50 -> 50+50=100 crosses!
    d_same = k_maker.plan(
        db_conn, book=book, run_id=run, beat_id=beat, ts=m1, now=now,
        picks=[
            {"ticker": "M1", "side": "yes", "p": 0.65, "edge": 0.09, "line": 0.02, "table": table, "strategy": "ev"},
            {"ticker": "M1", "side": "no", "p": 0.60, "edge": 0.05, "line": 0.02, "table": table, "strategy": "ev"},
        ],
        quotes={"M1": (49.0, 51.0)}, metas=metas,
    )
    assert len(d_same["posted"]) == 1 and d_same["posted"][0]["side"] == "yes"
    rest_now = k_maker.resting(db_conn, book)
    assert len(rest_now) == 1 and rest_now[0]["side"] == "yes" and rest_now[0]["price_cents"] == 50

    # Existing resting YES @ 50c; next minute quotes move to (44, 46) so NO bid=54, NO ask=56 -> NO rest=55c!
    # 50 + 55 = 105 >= 100 -> crosses resting YES @ 50c! Even if BOTH YES and NO were still picked (or NO alone),
    # opposing resting YES MUST be cancelled BEFORE posting NO @ 55c!
    d_opp = k_maker.decide_plan(
        db_conn, book=book, run_id=run, beat_id=beat, ts=m1, now=now + 60,
        picks=[
            {"ticker": "M1", "side": "no", "p": 0.70, "edge": 0.12, "line": 0.02, "table": table, "strategy": "ev"},
        ],
        quotes={"M1": (44.0, 46.0)}, metas=metas,
    )
    assert len(d_opp["cancels"]) == 1 and d_opp["cancels"][0]["side"] == "yes"
    assert len(d_opp["posted"]) == 1 and d_opp["posted"][0]["side"] == "no" and d_opp["posted"][0]["price_cents"] == 55
    k_maker.book_plan(db_conn, d_opp)
    rest_after = k_maker.resting(db_conn, book)
    assert [(o["side"], int(o["price_cents"])) for o in rest_after] == [("no", 55)]

    # Direct defensive check: resting NO @ 55c while YES @ 50c is ALSO kept in picks (still crosses 50+55>=100!).
    # Wait: if NO @ 55c is resting, and new quote (48, 50) wants YES @ 49c (49 + 55 = 104 >= 100!), opposing NO is canceled before YES posts!
    d_opp2 = k_maker.decide_plan(
        db_conn, book=book, run_id=run, beat_id=beat, ts=m1, now=now + 120,
        picks=[
            {"ticker": "M1", "side": "yes", "p": 0.70, "edge": 0.15, "line": 0.02, "table": table, "strategy": "ev"},
            {"ticker": "M1", "side": "no", "p": 0.60, "edge": 0.04, "line": 0.02, "table": table, "strategy": "ev"},
        ],
        quotes={"M1": (48.0, 50.0)}, metas=metas,
    )
    assert any(c["side"] == "no" for c in d_opp2["cancels"])
    assert len(d_opp2["posted"]) == 1 and d_opp2["posted"][0]["side"] == "yes"
    k_maker.book_plan(db_conn, d_opp2)
    rest_final = k_maker.resting(db_conn, book)
    assert len(rest_final) == 1 and rest_final[0]["side"] == "yes"


def test_struct05_paper_minute0_cash_reservation_and_fifo_binary_settlement(db_conn, monkeypatch):
    for tbl in ("kalshi_positions", "kalshi_orders"):
        db_conn.execute(f"DELETE FROM {tbl}")
    db_conn.execute("DELETE FROM wealth_marks WHERE book LIKE '%kalshi%'")
    db_conn.execute("DELETE FROM book_state WHERE book LIKE '%kalshi%'")
    run, beat, m1 = _beat(db_conn)
    book = k_paper.BOOKS["taker"]

    # 1. Minute-0 cash reservation check: $15 capital, $10 floor -> only $5 (500c) spendable on minute 0!
    monkeypatch.setattr(config, "KALSHI_CAPITAL_USD", 15.0)
    monkeypatch.setattr(config, "KALSHI_CASH_FLOOR_USD", 10.0)
    monkeypatch.setattr(config, "KALSHI_MIN_PAYOUT_CENTS", 50.0)
    table_hi = [{"lo": 0.0, "n": 50, "mean": 0.10, "win": 0.8, "kelly": 0.50}]
    # MAX_POSITION_FRACTION=0.10 of $15 = 150c per pick (~2 contracts @ 50c = ~104c each).
    # 6 picks on minute 0 want 6 * ~104c = ~624c > 500c spendable! Must cap entries so cash >= $10 floor!
    quotes = {f"T{i}": (48.0, 50.0, 50.0, 50.0) for i in range(6)}
    picks = [
        {"ticker": f"T{i}", "side": "yes", "p": 0.85, "edge": 0.25, "line": 0.02, "table": table_hi, "strategy": "ev", "hold_s": 3600.0}
        for i in range(6)
    ]
    out = k_paper.taker_entries(db_conn, book=book, run_id=run, beat_id=beat, ts=m1, picks=picks, quotes=quotes)
    assert 1 <= out["entered"] < 6
    remaining_cash = k_paper.cash_cents(db_conn, book)
    assert remaining_cash >= config.KALSHI_CASH_FLOOR_USD * 100.0 - 1e-6

    # Verify book_taker_entries also refuses to breach cash floor if cash tightened between plan and book.
    db_conn.execute("DELETE FROM kalshi_positions")
    monkeypatch.setattr(config, "KALSHI_CAPITAL_USD", 15.0)
    monkeypatch.setattr(config, "KALSHI_CASH_FLOOR_USD", 10.0)
    planned = k_paper.plan_taker_entries(db_conn, book=book, run_id=run, beat_id=beat, ts=m1, picks=picks[:3], quotes=quotes)
    assert planned["entered"] == 3
    monkeypatch.setattr(config, "KALSHI_CASH_FLOOR_USD", 13.5)  # only 150c now available above floor -> at most 1 books!
    booked = k_paper.book_taker_entries(db_conn, planned)
    assert booked["entered"] == 1 and k_paper.cash_cents(db_conn, book) >= 1350.0 - 1e-6

    # Clean and test strict minute-0 zero-spendable cash (capital == floor -> 0 entries allowed!).
    db_conn.execute("DELETE FROM kalshi_positions")
    monkeypatch.setattr(config, "KALSHI_CAPITAL_USD", 5.0)
    monkeypatch.setattr(config, "KALSHI_CASH_FLOOR_USD", 5.0)
    out_zero = k_paper.taker_entries(db_conn, book=book, run_id=run, beat_id=beat, ts=m1, picks=picks[:1], quotes=quotes)
    assert out_zero["entered"] == 0 and k_paper.open_positions(db_conn, book) == []

    # 2. FIFO binary $0/$1 settlement across multi-lot and partial positions!
    monkeypatch.setattr(config, "KALSHI_CAPITAL_USD", 100.0)
    db_conn.execute("DELETE FROM kalshi_positions")
    # Lot 1 (older): 4 YES @ 40c (cost=160, fee=4); Lot 2 (newer): 6 YES @ 60c (cost=360, fee=6).
    k_paper.open_position(
        db_conn, book=book, ticker="FIFO1", side="yes", contracts=4.0, cost_cents=160.0, fee_cents=4.0,
        avg_price=40.0, decision_id=None, order_id="o1", strategy="ev", arm="maker", score=0.1, line=0.0, ts=m1,
    )
    k_paper.open_position(
        db_conn, book=book, ticker="FIFO1", side="yes", contracts=6.0, cost_cents=360.0, fee_cents=6.0,
        avg_price=60.0, decision_id=None, order_id="o2", strategy="ev", arm="maker", score=0.1, line=0.0, ts=m1 + timedelta(minutes=5),
    )
    # Full settlement with ticker-level exchange payout (1000c, 20c fee) MUST NOT double-count 1000c per lot!
    settled_full = k_paper.settle(
        db_conn, book=book, results={"FIFO1": "yes"}, ts=m1 + timedelta(hours=1),
        run_id=run, beat_id=beat, payouts={"FIFO1": (1000.0, 20.0)},
    )
    assert len(settled_full) == 2
    assert settled_full[0]["payout_cents"] == pytest.approx(400.0)
    assert settled_full[1]["payout_cents"] == pytest.approx(600.0)
    assert sum(s["payout_cents"] for s in settled_full) == pytest.approx(1000.0)
    # Total realized = 1000 - (160+360) - (4+6) - 20 = 450.0 exact!
    assert sum(s["realized_cents"] for s in settled_full) == pytest.approx(450.0)
    assert k_paper.realized_cents(db_conn, book) == pytest.approx(450.0)

    # Partial FIFO settlement: 4 + 6 contracts -> settle 5 contracts FIFO (all 4 of Lot 1 + 1 of Lot 2!).
    db_conn.execute("DELETE FROM kalshi_positions")
    k_paper.open_position(
        db_conn, book=book, ticker="FIFO2", side="yes", contracts=4.0, cost_cents=160.0, fee_cents=4.0,
        avg_price=40.0, decision_id=None, order_id="o3", strategy="ev", arm="maker", score=0.1, line=0.0, ts=m1,
    )
    k_paper.open_position(
        db_conn, book=book, ticker="FIFO2", side="yes", contracts=6.0, cost_cents=360.0, fee_cents=6.0,
        avg_price=60.0, decision_id=None, order_id="o4", strategy="ev", arm="maker", score=0.1, line=0.0, ts=m1 + timedelta(minutes=5),
    )
    cash_before = k_paper.cash_cents(db_conn, book)
    assert cash_before == pytest.approx(10_000.0 - 530.0)
    settled_part = k_paper.settle(
        db_conn, book=book, results={"FIFO2": "yes"}, ts=m1 + timedelta(hours=1),
        run_id=run, beat_id=beat, contracts_by_ticker={"FIFO2": 5.0},
    )
    assert len(settled_part) == 2
    assert settled_part[0]["contracts"] == pytest.approx(4.0) and settled_part[0]["payout_cents"] == pytest.approx(400.0)
    assert settled_part[0]["realized_cents"] == pytest.approx(400.0 - 160.0 - 4.0)
    assert settled_part[1]["contracts"] == pytest.approx(1.0) and settled_part[1]["payout_cents"] == pytest.approx(100.0)
    assert settled_part[1]["realized_cents"] == pytest.approx(100.0 - 60.0 - 1.0)
    rem_open = k_paper.open_positions(db_conn, book)
    assert len(rem_open) == 1 and rem_open[0]["contracts"] == pytest.approx(5.0)
    assert rem_open[0]["cost_cents"] == pytest.approx(300.0) and rem_open[0]["fee_cents"] == pytest.approx(5.0)
    # Exact cash conservation: cash increased by exact +500c payout!
    assert k_paper.cash_cents(db_conn, book) == pytest.approx(cash_before + 500.0)


# =====================================================================
# 5. [GAP-01] Kalshi Promotion Gate, O(1) pos_of, Market-Relative Brier, Reachable Holdout
# =====================================================================


def test_gap01_kalshi_pos_of_hits_all_unsorted_rows_and_brier_uses_market_baseline(monkeypatch):
    monkeypatch.setattr(fly_selector.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(k_fly.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(k_replay.prog, "update", lambda *a, **k: None)

    # Build a synthetic Kalshi dataset whose rows are NOT sorted by timestamp (so order != np.sort(order)!).
    ds_orig = _kalshi_ds(days=20, per_day=40, seed=11)
    perm = np.random.default_rng(7).permutation(len(ds_orig.y))
    ds = decisions.DecisionSet(
        X=ds_orig.X[perm].copy(),
        y=ds_orig.y[perm].copy(),
        fwd=ds_orig.fwd[perm].copy(),
        fwd_pess=ds_orig.fwd_pess[perm].copy(),
        day=ds_orig.day[perm].copy(),
        ts=ds_orig.ts[perm].copy(),
        mint=ds_orig.mint[perm].copy(),
        cols=list(ds_orig.cols),
        horizon_s=ds_orig.horizon_s,
        fwd_h={h: v[perm].copy() for h, v in ds_orig.fwd_h.items()},
    )
    ds.gate = "significance"
    ds.return_cap = None
    for attr in ("hold_s", "outcome", "side", "ticker", "category"):
        setattr(ds, attr, getattr(ds_orig, attr)[perm].copy())
    # Ensure side_mid is set cleanly around 85c (high-favorite market where climatology would fake a huge Brier skill!).
    c_mid = ds.cols.index("side_mid")
    c_ask = ds.cols.index("side_ask")
    c_bid = ds.cols.index("side_bid")
    c_eff = ds.cols.index("eff_price")
    ds.X[:, c_mid] = 85.0
    ds.X[:, c_bid] = 84.0
    ds.X[:, c_ask] = 86.0
    ds.X[:, c_eff] = 86.5
    rng = np.random.default_rng(12)
    y = (rng.random(len(ds.y)) < 0.85).astype(np.float32)
    ds.outcome = y
    ds.fwd_pess = ((100.0 * y - 86.5) / 86.5).astype(np.float32)

    # Confirm order is genuinely unsorted by row index!
    order = np.argsort(ds.ts, kind="stable")
    assert not np.all(np.diff(order) > 0)

    # Set distinct per-row model p_hat = 0.90 -> edge = 0.90 - 0.865 = +0.035 on every row.
    # Verify exact match with manual BS(0.90) vs BS(0.85) — proving 100% of traded rows hit pos_of (0% fallback to eff_r=0.865)!
    scores = np.full((1, 1, len(order)), 0.035, dtype=np.float32)
    fake_fly = SimpleNamespace(lines={"ev": 0.0})
    out = k_replay._verdict(
        ds, order, ds.ts[order], live_from=0, scores=scores, line_log={},
        configs=[(0.0, math.inf)], bank=None, gov_counts={}, boot={},
        Sday=ds.days[0], save_verdict=False, secs=0.1, fly=fake_fly,
        names=["ev"], arms=["taker"], learn={},
    )
    bs_got = out["frozen"]["brier_skill"]
    assert out["frozen"]["brier_baseline"] == "market_implied"
    # Recompute exact traded rows in ev_pos to confirm bs_got matches BS(0.90) vs BS(0.85) down to 1e-6!
    days_r = sorted(set(ds.day[order].tolist()))
    ev_days = days_r[len(days_r) // 2:]
    ev_pos = np.isin(ds.day[order], ev_days)
    pick, hold, ret, _, _ = k_replay._book(ds, order, ds.ts[order], scores, {}, [0], [0.0], ["taker"], ev_pos, detail=True)
    test = np.zeros(len(ds.y), bool); test[order[ev_pos]] = True
    tr = decisions.taken_idx(ds.ts, ds.mint, hold, np.flatnonzero(test & pick))
    y_tr = ds.outcome[tr].astype(np.float64)
    expected_bs = round(1.0 - float(np.mean((0.90 - y_tr) ** 2)) / float(np.mean((0.85 - y_tr) ** 2)), 6)
    fallback_bs = round(1.0 - float(np.mean((0.865 - y_tr) ** 2)) / float(np.mean((0.85 - y_tr) ** 2)), 6)
    assert bs_got == pytest.approx(expected_bs, abs=1e-6)
    assert abs(bs_got - fallback_bs) > 1e-3

    # Direct unit verification of market_brier_skill:
    p_mkt = np.array([0.85] * 200 + [0.15] * 200)
    y_bin = np.array(([1] * 170 + [0] * 30) + ([1] * 30 + [0] * 170), dtype=np.float64)
    # Matching the market gives EXACT 0.0 skill (unlike climatology mean(y)=0.50 which gave +0.49!).
    assert k_sel.market_brier_skill(p_mkt, p_mkt, y_bin) == pytest.approx(0.0, abs=1e-9)
    # Better than market gives strictly positive skill.
    p_good = np.where(y_bin == 1, np.minimum(0.99, p_mkt + 0.08), np.maximum(0.01, p_mkt - 0.08))
    assert k_sel.market_brier_skill(p_good, p_mkt, y_bin) > 0.0


def test_gap01_kalshi_gate_and_holdout_enforce_and_and_are_reachable():
    n_ok = max(100, int(k_sel.MIN_LINE_TRADES))
    rb = {"n": n_ok, "mean": 0.0}
    good_holdout = {
        "n": n_ok, "mean": 0.05, "random_mean": 0.0,
        "ev_ci_lo": 0.02, "edge_p": 0.01, "brier_skill": 0.03,
        "n_days": 20, "days": ["2026-09-01", "2026-09-21"],
    }
    # List-valued `days: [d0, d1]` must NOT crash holdout_passes (reads n_days cleanly)!
    ok_h, _ = k_sel.holdout_passes(good_holdout, require_native=True)
    assert ok_h is True

    # OR bypasses MUST FAIL under AND gate (both holdout_passes and _kalshi_gate)!
    # Case A: positive brier_skill, negative ev_ci_lo / high edge_p -> MUST FAIL!
    bad_ev = {**good_holdout, "ev_ci_lo": -0.01, "edge_p": 0.35}
    assert k_sel.holdout_passes(bad_ev, require_native=True)[0] is False
    assert k_replay._kalshi_gate(bad_ev, rb, 0.35)[0] is False

    # Case B: positive ev_ci_lo & low edge_p, zero/negative brier_skill -> MUST FAIL!
    bad_brier = {**good_holdout, "brier_skill": -0.005}
    assert k_sel.holdout_passes(bad_brier, require_native=True)[0] is False
    assert k_replay._kalshi_gate(bad_brier, rb, 0.01)[0] is False
    assert k_sel.holdout_passes({**good_holdout, "brier_skill": 0.0}, require_native=True)[0] is False

    # Case C: too few distinct days (< 14) -> MUST FAIL!
    assert k_sel.holdout_passes({**good_holdout, "n_days": 10}, require_native=True)[0] is False
    assert k_replay._kalshi_gate({**good_holdout, "n_days": 10}, rb, 0.01)[0] is False

    # Case D: good evaluation stats, but failed blind holdout -> MUST FAIL!
    assert k_replay._kalshi_gate(good_holdout, rb, 0.01, holdout=bad_brier)[0] is False
    # Case E: good evaluation stats AND passing blind holdout -> PASSES!
    assert k_replay._kalshi_gate(good_holdout, rb, 0.01, holdout=good_holdout)[0] is True

    # Verify score_kalshi_holdout populates market-native keys & gate fingerprint (reachable end-to-end!).
    ds = _kalshi_ds(days=20, per_day=30, seed=3)
    train_mask = ds.day < ds.days[5]
    teacher = _kalshi_teacher(ds, train_mask)
    h_out = k_sel.score_kalshi_holdout(ds, teacher.models, list(ds.days[5:]))
    for required_key in ("ev_ci_lo", "ev_ci_hi", "edge_p", "brier_skill", "n_days", "gate_version", "gate_fingerprint", "data_version"):
        assert required_key in h_out
    assert h_out["brier_baseline"] == "market_implied"
    assert h_out["gate_fingerprint"] == k_sel.GATE_FINGERPRINT
    # Feeding score_kalshi_holdout output directly into holdout_passes(require_native=True) works with zero crash!
    res_ok, res_why = k_sel.holdout_passes(h_out, require_native=True)
    assert isinstance(res_ok, bool) and isinstance(res_why, str)


# =====================================================================
# 6. [GAP-03] train/fly_replay.py Single-Chain rh/ely Bootstrap Line & Kelly size_log Key
# =====================================================================


def test_gap03_single_chain_rh_uses_line_for_and_matches_size_log_key(monkeypatch, tmp_path):
    assert fly_replay.slot_key("ev", "sol") == "ev"
    assert fly_replay.slot_key("ev", "rh") == "ev@rh"
    assert fly_replay.slot_key("ev", "ely") == "ev@ely"
    assert fly_selector.slot_key("ev", "rh") == "ev@rh"

    monkeypatch.setattr(config, "FLY_SCORE", "own")
    monkeypatch.setattr(config, "FLY_TEACHER_GATE", False)
    monkeypatch.setattr(fly_replay.fly_calibrate, "RULE", "total")
    monkeypatch.setattr(fly_selector.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(fly_replay.prog, "update", lambda *a, **k: None)
    monkeypatch.setattr(fly_replay, "TRADES_DIR", tmp_path)

    # Single-chain RH dataset (len(chains) == 1 -> slots is None!).
    # Use 44 days so start_day=36 clears RH other_chain_lead()=36 with 8 replay days (4 sel + 4 eval).
    ds = _market_ds(days=44, per_day=50)
    ds.chain = np.full(len(ds.y), "rh", dtype=object)
    ds.cols = list(ds.cols) + ["log_liquidity_sol"]
    ds.X = np.c_[ds.X, np.full(len(ds.y), np.log1p(200.0))].astype(ds.X.dtype)

    fly, boot = fly_selector.bootstrap(ds, ds.days[36], graph=_memecoin_graph(), device="cpu")
    # Set intentionally DISTINCT Solana vs RH bootstrap lines and sizing tables!
    rh_table = [{"lo": 0.0, "n": 100, "mean": 0.08, "win": 0.7, "kelly": 0.25}]
    fly.lines["ev"] = 999.0                # Solana line absurdly high (would block ALL trades if mistakenly read!)
    fly.sizings["ev"] = []                 # Solana sizing empty
    fly.set_line("ev", "rh", -5.0, rh_table)  # RH line allows trades and carries rh_table!
    fly.combine = "kelly"

    # Keep calibration returning prev_line / prev_sizing so bootstrap line & sizing propagate cleanly.
    seen_prev_lines = []
    seen_prev_sizings = []

    def spy_cal(ts, mint, hold_s, sc, y, prev_line=None, prev_sizing=None, **kw):
        seen_prev_lines.append(prev_line)
        seen_prev_sizings.append(list(prev_sizing or []))
        return SimpleNamespace(line=prev_line, sizing=list(prev_sizing or []), trades=0, mean=None, total=0.0, changed=False, lines=[])

    monkeypatch.setattr(fly_replay.fly_calibrate, "calibrate", spy_cal)

    out = fly_replay.run(
        ds=ds, fly=fly, boot=boot, start_day=36,
        configs=[(0.0, math.inf)], save_verdict=False, dump_trades=True,
    )
    # 1. Single-chain RH read fly.line_for("ev", "rh") == -5.0, NOT fly.lines["ev"] == 999.0!
    assert seen_prev_lines and all(v == pytest.approx(-5.0) for v in seen_prev_lines)
    assert seen_prev_sizings and all(t == rh_table for t in seen_prev_sizings)
    # 2. Trades were actually taken (proving _verdict's boot_lines ALSO used fly.line_for("ev", "rh"), not 999.0!).
    assert out["frozen"]["n"] > 0
    # 3. _dump_trades resolved size_log['ev@rh'] cleanly and attached rh_table (NOT empty [])!
    assert out.get("trades_file")
    dumped = json.loads(Path(out["trades_file"]).read_text())
    assert dumped["trades"] and dumped["tables"]
    assert all(dumped["tables"][t["table"]] == rh_table for t in dumped["trades"])


# =====================================================================
# 7. [GAP-04] Market-Parameterized Return Cap (Kalshi 10c +9.0 vs Memecoin 3.0)
# =====================================================================


def test_gap04_score_trades_and_calibrate_respect_market_return_cap():
    d0 = date(2026, 9, 1)
    n = 100
    days = np.array([d0 + timedelta(days=i // 5) for i in range(n)], dtype=object)
    ts = np.arange(n, dtype=np.float64) * 3600.0
    mint = np.array([f"M{i}" for i in range(n)], dtype=object)

    # 10c binary contract: 15% win rate -> +9.0 return on win, -1.0 on loss.
    # True EV = 0.15 * (+9.0) + 0.85 * (-1.0) = +0.50 (+50%)!
    # Under hardcoded RANDOM_REMOVAL_CAP=3.0: 0.15 * (+3.0) + 0.85 * (-1.0) = -0.40 (-40%)!
    rets = np.full(n, -1.0, dtype=np.float32)
    rets[:15] = 9.0

    ds_kalshi = decisions.DecisionSet(
        X=np.zeros((n, 1), dtype=np.float32), y=(rets > 0).astype(np.int8),
        fwd=rets, fwd_pess=rets, day=days, ts=ts, mint=mint, cols=["a"], horizon_s=60.0,
    )
    ds_kalshi.gate = "significance"
    ds_kalshi.return_cap = None

    sc_k = S.score_trades(ds_kalshi, np.arange(n), rets, d0)
    assert sc_k.mean == pytest.approx(0.50, abs=1e-9)
    assert sc_k.total == pytest.approx(50.0, abs=1e-9)

    # Even if return_cap attribute is omitted, gate="significance" defaults to return_cap=None!
    delattr(ds_kalshi, "return_cap")
    sc_k2 = S.score_trades(ds_kalshi, np.arange(n), rets, d0)
    assert sc_k2.mean == pytest.approx(0.50, abs=1e-9)

    # Memecoin DecisionSet STILL clips extreme moonshots at RANDOM_REMOVAL_CAP = 3.0!
    ds_meme = decisions.DecisionSet(
        X=np.zeros((n, 1), dtype=np.float32), y=(rets > 0).astype(np.int8),
        fwd=rets, fwd_pess=rets, day=days, ts=ts, mint=mint, cols=["a"], horizon_s=60.0,
    )
    sc_m = S.score_trades(ds_meme, np.arange(n), rets, d0)
    assert sc_m.mean == pytest.approx((15 * S.RANDOM_REMOVAL_CAP - 85 * 1.0) / n, abs=1e-9)
    assert sc_m.mean < 0.0

    # fly_calibrate.calibrate preserves +0.50 EV for Kalshi (return_cap=None / rule='significance'),
    # while clipping to RANDOM_REMOVAL_CAP=3.0 for memecoins!
    scores = np.full(n, 0.10, dtype=np.float64)
    cal_k = fly_calibrate.calibrate(ts, mint, 60.0, scores, rets, min_trades=20, rule="significance")
    assert cal_k.mean == pytest.approx(0.50, abs=1e-9)
    cal_k_match = fly_calibrate.calibrate(ts, mint, 60.0, scores, rets, min_trades=20, rule="match", target_trades=n, return_cap=None)
    assert cal_k_match.mean == pytest.approx(0.50, abs=1e-9)
    cal_m = fly_calibrate.calibrate(ts, mint, 60.0, scores, rets, min_trades=20, rule="total", prev_line=0.05)
    assert cal_m.mean == pytest.approx((15 * S.RANDOM_REMOVAL_CAP - 85 * 1.0) / n, abs=1e-9)


def test_cmd_models_convert_wires_sha256_flag(monkeypatch):
    from types import SimpleNamespace
    from fly_trader import __main__ as cli_main

    seen: list = []
    monkeypatch.setattr(model_io, "convert_legacy", lambda expected_sha256=None: (seen.append(expected_sha256), [])[1])
    h1 = "a" * 64
    h2 = "b" * 64

    cli_main._cmd_models(SimpleNamespace(action="convert", sha256=[h1]))
    assert seen[-1] == h1

    cli_main._cmd_models(SimpleNamespace(action="convert", sha256=[f"12={h1}", f"13={h2}"]))
    assert seen[-1] == {"12": h1, "13": h2}

    cli_main._cmd_models(SimpleNamespace(action="convert", sha256=[]))
    assert seen[-1] is None
