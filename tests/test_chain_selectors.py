"""Each chain its own selector (Bryce, 2026-11-28): over 11-09..11-26 one model made -5.9 % a trade on Solana and +12.9 % on
Robinhood Chain, and weekly refits halved the Solana loss but cut Robinhood Chain to +7.9 % (data/scratch/gap_20261127).
A chain trades its own pin, else the newest snapshot that may go to work on it; a refit goes to work on the chains where it
beat that chain's selector on its holdout; the fly (one network for both chains) follows each chain's selector."""
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fly_trader import markets
from fly_trader.agent import selector_session as ss
from fly_trader.train import selector as sel
from fly_trader.train.decisions import DecisionSet


def _pin(conn, key, sid):
    conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", (key, json.dumps({"id": sid})))


def test_a_chains_own_pin_wins_over_the_shared_one_and_none_means_its_newest(db_conn):
    db_conn.execute("DELETE FROM ui_settings WHERE key LIKE 'pinned_selector_snapshot%%'")
    assert ss.chain_pin(db_conn, "sol") is None and ss.chain_pin(db_conn) is None
    _pin(db_conn, ss.pin_key(None), 154)
    assert ss.chain_pin(db_conn, "sol") == 154 and ss.chain_pin(db_conn, "rh") == 154 and ss.chain_pin(db_conn) == 154     # the shared pin
    _pin(db_conn, ss.pin_key("sol"), 800)
    assert ss.chain_pin(db_conn, "sol") == 800 and ss.chain_pin(db_conn, "rh") == 154 and ss.chain_pin(db_conn) == 154     # Solana's own
    _pin(db_conn, ss.pin_key("rh"), None)
    assert ss.chain_pin(db_conn, "rh") is None                                # its own "none": its newest deployable, whatever the shared pin


def _meta(chain: str = "sol", **chains):
    return {"chain": chain, "data": sel.data_version(chain), "deployable": True, "chains": chains}


def test_a_refit_goes_to_work_only_on_the_chains_where_it_won(db_conn, tmp_path):
    db_conn.execute("DELETE FROM ui_settings WHERE key LIKE 'pinned_selector_snapshot%%'")
    f = tmp_path / "s.skops"; f.write_bytes(b"x")
    edge = {"n": 40, "mean": 0.1, "random_mean": -0.03, "deployable": True}

    def snap(meta):
        return db_conn.execute("INSERT INTO brain_snapshots (path, sha256, kind, note) VALUES (%s, %s, 'selector', %s) RETURNING id",
                               (str(f), "t", json.dumps(meta))).fetchone()["id"]
    old_sol = snap(_meta("sol", sol={"n": 50}))
    old_rh = snap(_meta("rh", rh=edge))
    new_sol = snap(_meta("sol", sol={"n": 60, "vs": {"id": old_sol, "wins": True}}))
    new_rh_lose = snap(_meta("rh", rh={**edge, "vs": {"id": old_rh, "wins": False, "why": "rh holdout: +1.00 against #old's +2.00"}}))
    assert sel.latest_current(db_conn, "sol")["id"] == new_sol and sel.latest_current(db_conn, "rh")["id"] == old_rh
    assert sel.latest_current(db_conn)["id"] == new_rh_lose                    # no chain: the newest deployable of any current chain
    assert ss.deployed(db_conn, "sol")["id"] == new_sol and ss.deployed(db_conn, "rh")["id"] == old_rh
    _pin(db_conn, ss.pin_key("rh"), new_rh_lose)
    assert ss.deployed(db_conn, "rh")["id"] == new_rh_lose                     # a pin overrides the comparison on the same chain
    solo = snap(_meta("sol", sol={"n": 70, "vs": {"id": new_sol, "wins": True}}))
    db_conn.execute("DELETE FROM ui_settings WHERE key LIKE 'pinned_selector_snapshot%%'")
    assert ss.deployed(db_conn, "sol")["id"] == solo and ss.deployed(db_conn, "rh")["id"] == old_rh    # a Solana fit never trades Robinhood Chain


def test_chain_ok_needs_the_verdict_and_the_win():
    edge = {"n": 40, "mean": 0.1, "random_mean": -0.03, "deployable": True}
    assert markets.RH.has("chain_verdict") and markets.SOL.has("chain_verdict")
    assert markets.RH.has("own_selector") and markets.SOL.has("own_selector")
    assert sel.chain_ok(_meta("rh", rh=edge), "rh") == (True, "rh holdout: 40 trades, mean +10.00% (random -3.00%)")
    assert sel.chain_ok(_meta("rh", rh={**edge, "deployable": False}), "rh")[0] is False
    assert sel.chain_ok(_meta("rh"), "rh") == (False, "the selector was not judged on rh rows")
    assert sel.chain_ok(_meta("sol"), "sol") == (False, "the selector was not judged on sol rows")
    assert sel.chain_ok(_meta("sol", sol=edge), "sol") == (True, "sol holdout: 40 trades, mean +10.00% (random -3.00%)")
    assert sel.chain_ok(_meta("sol", sol={**edge, "deployable": False}), "sol")[0] is False
    assert sel.chain_ok(_meta("sol", sol={**edge, "vs": {"wins": False, "why": "lost"}}), "sol") == (False, "lost")
    assert sel.chain_verdict(_meta("sol", rh=edge), "rh", pinned=True)[0] is False   # wrong-chain selector refused even when pinned
    assert sel.chain_verdict(_meta("rh", sol=edge), "sol", pinned=True)[0] is False
    model = SimpleNamespace(metrics=_meta("sol", sol={**edge, "vs": {"wins": False}}))
    assert ss.chain_deployable(model, "sol")[0] is True                       # a pin is judged by the verdict alone


def test_training_compares_each_chain_with_the_selector_it_trades(monkeypatch):
    d = [date(2026, 11, 1), date(2026, 11, 2)]
    n = 4
    ds = DecisionSet(X=np.zeros((n, 1), np.float32), y=np.zeros(n, np.int8), fwd=np.zeros(n, np.float32), fwd_pess=np.zeros(n, np.float32),
                     day=np.array([d[0], d[1], d[0], d[1]], dtype=object), ts=np.arange(n, dtype=np.float64), mint=np.array(list("abcd"), dtype=object),
                     cols=["a"], horizon_s=14400.0, fwd_h={}, chain=np.array(["sol", "sol", "rh", "rh"], dtype=object))
    trades = {"sol": {"id": 791, "path": "p"}, "rh": {"id": 791, "path": "p"}}
    monkeypatch.setattr(ss, "deployed", lambda conn, chain: trades[chain])
    monkeypatch.setattr(sel, "load_snapshot", lambda sid: SimpleNamespace(stack={"strategies": {"ev": {"cols": ["a"]}}}, trained_through="2026-10-31"))
    seen = []

    def score(sub, stack, days):
        c = sub.chains()[0]; seen.append((c, len(sub.y), days))
        return {"n": 10, "total": {"sol": -6.0, "rh": 16.0}[c], "mean": 0.0, "days": [str(days[0]), str(days[-1])]}
    import fly_trader.train.strategies as S
    monkeypatch.setattr(S, "score_holdout", score)
    by = {"sol": {"n": 12, "total": -2.0, "days": ["2026-11-01", "2026-11-02"]}, "rh": {"n": 9, "total": 13.6, "days": ["2026-11-01", "2026-11-02"]}}
    sel.versus_deployed(ds, by, d)
    assert by["sol"]["vs"]["wins"] is True and by["sol"]["vs"]["id"] == 791 and by["sol"]["vs"]["total"] == -6.0
    assert by["rh"]["vs"]["wins"] is False and "#791" in by["rh"]["vs"]["why"]
    assert seen == [("sol", 2, d), ("rh", 2, d)]                              # each chain's rows, the same holdout days
    trades["rh"] = None
    sel.versus_deployed(ds, by, d)
    assert by["rh"]["vs"]["wins"] is True and by["rh"]["vs"]["id"] is None    # no selector traded it: the refit goes to work
    monkeypatch.setattr(sel, "load_snapshot", lambda sid: SimpleNamespace(stack={"strategies": {"ev": {"cols": ["gone"]}}}))
    sel.versus_deployed(ds, by, d)
    assert by["sol"]["vs"]["wins"] is True and "could not be scored" in by["sol"]["vs"]["why"]   # it could not trade these inputs either


def test_each_chains_selector_book_loads_its_own(monkeypatch, tmp_path):
    from fly_trader.db.connection import transaction
    from fly_trader.train import model_io
    paths = {c: str(tmp_path / f"{c}.skops") for c in ("sol", "rh")}
    for f in paths.values():
        open(f, "wb").close()
    monkeypatch.setattr(ss, "deployed", lambda conn, chain: {"id": None, "path": paths[chain]})
    loaded = []
    edge = {"n": 40, "mean": 0.1, "random_mean": 0.0, "deployable": True}
    models = {c: SimpleNamespace(metrics={"chain": c, "chains": {"sol": edge, "rh": edge}}, threshold=0.05, horizon_min=240, cols=[]) for c in ("sol", "rh")}
    monkeypatch.setattr(model_io, "load_selector", lambda p: loaded.append(p) or models[Path(p).stem])
    try:
        ss.SelectorBook("sol"); ss.SelectorBook("rh")
        assert loaded == [paths["sol"], paths["rh"]]
    finally:
        with transaction() as conn:
            conn.execute("DELETE FROM events WHERE source = 'selector' AND message = 'selector session started'")


def test_a_release_sets_each_chains_pin_and_clears_the_ones_it_does_not_name(db_conn):
    from fly_trader.ops import release
    db_conn.execute("DELETE FROM ui_settings WHERE key LIKE 'pinned_selector_snapshot%%'")
    ids = {"aa": 900, "bb": 901}
    release.apply_pins(db_conn, {"seq": 24, "pinned_selector_sha256": "aa", "pinned_selector_by_chain": {"sol": "aa", "rh": "bb"}}, ids)
    assert ss.chain_pin(db_conn, "sol") == 900 and ss.chain_pin(db_conn, "rh") == 901 and ss.chain_pin(db_conn) == 900
    release.apply_pins(db_conn, {"seq": 25, "pinned_selector_sha256": "bb"}, ids)    # an older seed: one selector for both
    assert ss.chain_pin(db_conn, "sol") == 901 and ss.chain_pin(db_conn, "rh") == 901


def test_explicit_pin_allows_positive_chain_holdout_from_15_trades_and_refuses_losers():
    sparse_win = {"n": 20, "mean": 0.21, "random_mean": -0.04, "deployable": False}
    sparse_lose = {"n": 20, "mean": -0.05, "random_mean": -0.04, "deployable": False}
    too_few = {"n": 10, "mean": 0.21, "random_mean": -0.04, "deployable": False}
    assert sel.chain_verdict(_meta("rh", rh=sparse_win), "rh")[0] is False
    assert sel.chain_verdict(_meta("rh", rh=sparse_win), "rh", pinned=True)[0] is True
    assert sel.chain_verdict(_meta("rh", rh=sparse_lose), "rh", pinned=True)[0] is False
    assert sel.chain_verdict(_meta("rh", rh=too_few), "rh", pinned=True)[0] is False
    assert sel.chain_verdict(_meta("rh"), "rh", pinned=True)[0] is False
