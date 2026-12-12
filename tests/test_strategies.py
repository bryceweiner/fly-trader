"""The strategy stack: every fit records the best setting it reached even when none clears the bars; the objective (win rate, profit factor, trade count; weekly totals recorded, not required) orders settings with
admissible ones first; a filter must beat random removal; on a planted edge the stack finds an admissible ev strategy,
records every component with a reason, and the live decision reproduces the fitted rule."""
import threading
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from fly_trader.train import strategies as S
from fly_trader.train.decisions import X_COLS, DecisionSet


@pytest.fixture(autouse=True)
def _cache_in_tmp(tmp_path, monkeypatch):
    """The walk-forward cache belongs to the corpus: no test may write into it."""
    monkeypatch.setattr(S, "CACHE_DIR", tmp_path / "stack_cache")


def _ds(days=42, per_day=600, seed=0):
    rng = np.random.default_rng(seed); n = days * per_day
    X = np.zeros((n, len(X_COLS)), np.float32); c = {k: i for i, k in enumerate(X_COLS)}
    X[:, c["age_known"]] = 0.0
    X[:, c["meta_known"]] = 1.0; X[:, c["curve_known"]] = 1.0          # launch and curve seen: creator facts known (selector.in_universe)
    sig = rng.normal(size=n).astype(np.float32); X[:, c["imb_5m"]] = sig
    X[:, c["ret_1m"]] = rng.normal(0, 0.02, n); X[:, c["mkt_vol_1h"]] = rng.normal(5, 1, n)
    d0 = datetime(2026, 7, 1, tzinfo=timezone.utc); k = np.arange(n)
    ts = np.array([(d0 + timedelta(days=int(i // per_day), minutes=int(i % per_day) * 2)).timestamp() for i in k])
    day = np.array([(d0 + timedelta(days=int(i // per_day))).date() for i in k], dtype=object)
    good = sig > 1.2
    fwd = np.where(good, np.where(rng.random(n) < 0.8, 0.05, -0.04), rng.normal(-0.01, 0.03, n)).astype(np.float32)
    fh = {h: fwd.copy() for h in S.HOLDS_MIN}
    return DecisionSet(X=X, y=(fwd > 0).astype(np.int8), fwd=fwd, fwd_pess=fwd, day=day, ts=ts, mint=np.array([f"m{i % 150}" for i in k]),
                       cols=list(X_COLS), horizon_s=7200.0, fwd_h=fh)


def test_score_sign_test_and_ordering(monkeypatch):
    monkeypatch.setattr(S, "_min_trades", lambda: 5)
    ds = _ds(days=21, per_day=50)
    r = np.where(np.arange(len(ds.y)) % 10 < 7, 0.02, -0.01).astype(np.float32)
    s = S.score_trades(ds, np.arange(len(ds.y)), r, ds.day[0])
    assert s.win == pytest.approx(0.7) and s.pf == pytest.approx((0.7 * 0.02) / (0.3 * 0.01)) and s.weeks == 3 and s.weeks_pos == 3
    assert not s.sign_ok and s.base_ok                                # the weekly statistic is recorded, no longer a bar
    a = S.Score(n=200, win=0.7, pf=2.0, total=5.0, weeks=8, weeks_pos=8, sign_ok=True)
    b = S.Score(n=200, win=0.5, pf=2.0, total=50.0, weeks=8, weeks_pos=8, sign_ok=True)
    assert a.admissible and not b.admissible and b.base_ok
    assert S.better(a, b) and not S.better(b, a)                      # admissible beats a larger fallback total
    assert S.passes(b, fallback=True) and not S.passes(b, fallback=False)


def test_filter_must_beat_random_removal():
    ds = _ds(days=21, per_day=40)
    before = np.ones(len(ds.y), bool); after = before & (ds.fwd_pess > 0)          # removes exactly the losers
    ok, info = S.beats_random_removal(ds, before, after, 7200.0, ds.fwd_pess, ds.day[0])
    assert ok and info["filtered_total"] > info["random_total"]


def test_stack_finds_the_planted_edge_and_decides_like_it(monkeypatch):
    monkeypatch.setattr(S, "STRATEGIES", {"ev": {**S.STRATEGIES["ev"], "holds": (30, 120)}})    # two holds: the scan runs, the test stays quick
    monkeypatch.setattr(S, "GROUPS", {})
    import fly_trader.train.strategies as mod
    monkeypatch.setattr(mod, "LEGACY_COLS", ["imb_5m", "ret_1m", "age_known", "log_age_h"])
    ds = _ds(days=100, per_day=400)                                   # enough weeks per half for the walk-forward
    st = S.fit_stack(ds)
    names = [c["name"] for c in st.components]
    assert "strategy: ev" in names and "dump veto" in names and any(n.startswith("meta-label") for n in names)
    assert not any("gates" in n for n in names)                       # removed 2026-09-20: they did not survive the holdout
    ev = next(c for c in st.components if c["name"] == "strategy: ev")
    assert ev["passed"] and ev["selection"]["win"] >= S.WIN_MIN and ev["evaluation"]["win"] >= S.WIN_MIN
    assert st.deployable and not st.fallback
    models = S.final_models(ds, st)
    X = ds.X[:200]; d = S.decide(models, X, ds.cols, float(ds.ts[0]))
    good = X[:, ds.cols.index("imb_5m")] > 1.2
    assert (d["strategy"][good] == "ev").mean() > 0.8 and (d["strategy"][~good] == None).mean() > 0.8   # noqa: E711
    assert set(np.unique(d["reason"])) <= ({"trade", "no strategy fires", "win filter (meta-label)"}
                                           | {r for r in d["reason"] if "veto" in r or "gated" in r or r.startswith("correctness")})
    assert any(n.startswith("correctness: ") for n in names)          # the correctness component is judged (kept or not)
    book = next(c for c in st.components if c["name"] == "combination")
    assert f"the selection half's last {S.RECENT_BOOK_DAYS} days" in book["reason"]   # memecoins choose the book inside selection only


def test_a_fit_that_clears_nothing_records_what_it_reached(monkeypatch):
    """A dropped component must say how close it came: the most profitable setting tried, whether or not it passed."""
    monkeypatch.setattr(S, "STRATEGIES", {"ev": {**S.STRATEGIES["ev"], "holds": (120,)}})
    monkeypatch.setattr(S, "PF_MIN", 99.0)                            # nothing can clear the profit factor
    ds = _ds(days=60, per_day=200)                                    # past the walk-forward warmup, so settings really are scored
    uni = np.ones(len(ds.y), bool); sel = (ds.day >= ds.days[25]) & (ds.day < ds.days[45])   # inside the scored region, past the warmup
    f = S.fit_strategy(ds, "ev", ["imb_5m", "ret_1m", "age_known", "log_age_h"], uni, sel, ds.day[0])
    assert f.selection == {} and f.trials > 0 and "no setting met" in f.reason
    assert f.best_seen and f.best_seen["n"] > 0 and f.best_seen["win"] is not None    # the numbers survive the failure
    assert f.best_seen["total"] != 0.0                                                # a setting that traded, not the empty pick


def test_empty_inputs_are_skipped_and_groups_are_judged_at_one_hold(monkeypatch):
    """Walk-forwards are the expensive part: an input group with no signal costs none, and the group comparison runs at a
    single hold, while each strategy still fits its hold from the whole grid."""
    monkeypatch.setattr(S, "STRATEGIES", {"ev": {**S.STRATEGIES["ev"], "holds": (30, 120)}})
    monkeypatch.setattr(S, "GROUPS", {"empty": ["age_known"], "market": ["mkt_vol_1h"]})     # age_known never varies here
    import fly_trader.train.strategies as mod
    monkeypatch.setattr(mod, "LEGACY_COLS", ["imb_5m", "ret_1m", "log_age_h"])
    monkeypatch.setattr(S, "HOLDOUT_DAYS", 0)          # this test is about the group trials, not the holdout: keep its full day budget
    calls = []; real = S.fit_strategy
    monkeypatch.setattr(S, "fit_strategy", lambda *a, **k: (calls.append((a[1], k.get("holds"))), real(*a, **k))[1])
    st = S.fit_stack(_ds(days=100, per_day=150))
    empty = next(c for c in st.components if c["name"] == "inputs: empty")
    assert not empty["passed"] and "empty in this corpus" in empty["reason"] and empty["trials"] == 0
    n_inputs = sum(1 for c in st.components if c["name"].startswith("inputs:") and c["trials"])
    assert all(h == (S.EV_HOLD,) for _, h in calls[:1 + n_inputs])            # the baseline and every group trial: one hold
    assert any(h is None for _, h in calls[1 + n_inputs:])                    # the strategies themselves scan the whole grid


def test_walk_forward_scores_are_cached_and_never_partial():
    """A killed fit must resume from disk, and a fit that was interrupted must leave nothing behind to resume from."""
    ds = _ds(days=20, per_day=40); calls = []

    def compute():
        calls.append(1); return np.arange(len(ds.y), dtype=np.float32)
    v1 = S._cached(ds, ["a"], "ev|hold120", None, compute)
    v2 = S._cached(ds, ["a"], "ev|hold120", None, compute)
    assert len(calls) == 1 and np.array_equal(v1, v2)                       # the second fit reuses the file
    ev = threading.Event(); ev.set()
    S._cached(ds, ["a"], "ev|hold30", ev, compute)
    assert len(calls) == 2 and not S._cache_path(ds, ["a"], "ev|hold30").exists()      # interrupted: nothing written
    assert S._cache_path(ds, ["a"], "ev|hold120") != S._cache_path(ds, ["b"], "ev|hold120")   # the inputs are part of the key


def test_random_removal_scores_each_book_with_its_own_holds():
    """The filtered book carries no hold for a row the filter removed. Passing those zeros for the unfiltered book made
    taken_idx re-enter the same minute forever (three training runs died this way) and scored the dropped trades as 0."""
    ds = _ds(days=30, per_day=60)
    before = np.zeros(len(ds.y), bool); before[:400] = True
    after = before.copy(); after[200:400] = False
    hold_after = np.where(after, 1800.0, 0.0); ret_after = np.where(after, ds.fwd_pess, np.nan)
    hold_before = np.where(before, 1800.0, 0.0); ret_before = np.where(before, ds.fwd_pess, np.nan)
    with pytest.raises(ValueError, match="hold of zero"):
        S.beats_random_removal(ds, before, after, hold_after, ret_after, ds.day[0])
    ok, info = S.beats_random_removal(ds, before, after, hold_after, ret_after, ds.day[0],
                                      hold_before=hold_before, returns_before=ret_before)
    assert isinstance(ok, bool) and info["removed"] > 0
    wrong = S.beats_random_removal(ds, before, after, hold_after, ret_after, ds.day[0],          # what the old call effectively did:
                                   hold_before=hold_before, returns_before=np.nan_to_num(ret_after))[1]   # removed trades scored as zero
    assert info["random_total"] != pytest.approx(wrong["random_total"], abs=1e-9)
    assert info["filtered_total"] == pytest.approx(float(np.nansum(ret_after[S.taken_idx(ds.ts, ds.mint, hold_after, np.flatnonzero(after))])), abs=1e-6)


def test_cache_keys_separate_fits_whose_inputs_share_column_names():
    """The wallet-skill candidates all use the same column names but different values: without a tag they would reuse
    each other's walk-forward scores and every candidate would look identical."""
    ds = _ds(days=20, per_day=40); cols = ["imb_5m", "ret_1m"]
    a = S._cache_path(ds, cols, "ev|hold120|h20-L7")
    b = S._cache_path(ds, cols, "ev|hold120|h30-L7")
    assert a != b and S._cache_path(ds, cols, "ev|hold120|h20-L7") == a


def test_the_holdout_is_never_fitted_on_and_is_scored_once(monkeypatch):
    """The last HOLDOUT_DAYS days must not reach any fit; the finished book is scored on them exactly once, for the
    record. Anything that fitted against them would make the number worthless."""
    monkeypatch.setattr(S, "STRATEGIES", {"ev": {**S.STRATEGIES["ev"], "holds": (30, 120)}})
    monkeypatch.setattr(S, "GROUPS", {})
    import fly_trader.train.strategies as mod
    monkeypatch.setattr(mod, "LEGACY_COLS", ["imb_5m", "ret_1m", "age_known", "log_age_h"])
    monkeypatch.setattr(S, "HOLDOUT_DAYS", 10)
    ds = _ds(days=100, per_day=150)
    seen = []
    real = S.score_pick
    monkeypatch.setattr(S, "score_pick", lambda d_, pick, *a, **k: (seen.append(set(d_.day[pick])), real(d_, pick, *a, **k))[1])
    st = S.fit_stack(ds)
    hold = set(ds.days[-10:])
    assert not [i for i, days in enumerate(seen) if days & hold], "no fit may score the holdout"
    assert st.holdout_days == list(ds.days[-10:])
    fitted = []
    real_fr = S.fit_regressor
    monkeypatch.setattr(S, "fit_regressor", lambda X, y, seed: (fitted.append(len(X)), real_fr(X, y, seed))[1])
    S.final_models(ds, st)                                                 # deployment: every day
    S.final_models(ds, st, exclude_days=st.holdout_days)                   # measurement: the holdout left out
    assert fitted[-1] < fitted[0], "excluding the holdout must reduce the training rows"
    monkeypatch.undo()
    h = S.score_holdout(ds, S.final_models(ds, st, exclude_days=st.holdout_days), st.holdout_days)
    assert h["n"] > 0 and h["days"] == [str(ds.days[-10]), str(ds.days[-1])] and h.get("random_mean") is not None


def test_the_evaluation_half_confirms_on_the_races_minimum():
    """The evaluation half confirms on about half the selection half's days: 87 trades at PF 1.98 pass on the race's own
    minimum (EVAL_MIN_TRADES), while the selection half keeps MIN_LINE_TRADES; Kalshi's significance gate keeps its own."""
    s = S.Score(n=87, win=0.5, pf=1.98, total=6.9, mean=0.079)
    assert not s.base_ok                                              # the selection bar: MIN_LINE_TRADES
    e = S._on_eval(s)
    assert e.base_ok and S.passes(e, fallback=True) and e.min_n == S.EVAL_MIN_TRADES
    assert not S._on_eval(S.Score(n=29, win=0.5, pf=2.0, total=1.0, mean=0.03)).base_ok
    assert not S._on_eval(S.Score(n=87, win=0.5, pf=1.24, total=1.0, mean=0.01)).base_ok     # the profit-factor bar still holds
    k = S.Score(n=87, mean=0.05, sign_ok=True, gate="significance")
    assert S._on_eval(k) is k


def test_book_growth_ranks_clean_kelly_compounding_above_high_drawdown_churn():
    """_book_growth simulates capital-constrained Kelly compounding and drawdown: a high-edge, low-drawdown book
    outscores a thin-edge high-churn book with larger flat-stake sum and heavier drawdown."""
    from datetime import date, timedelta
    d0 = date(2026, 9, 1)

    def _mk(rets, kelly, hold_s=14400.0):
        n = len(rets)
        ds = S.DecisionSet(
            X=np.zeros((n, 1), np.float32), y=np.zeros(n, np.int8), fwd=np.asarray(rets, np.float32),
            fwd_pess=np.asarray(rets, np.float32), day=np.array([d0 + timedelta(days=i // 10) for i in range(n)], dtype=object),
            ts=np.arange(n, dtype=np.float64) * 3600.0, mint=np.array([f"M{i}" for i in range(n)], dtype=object),
            cols=["a"], horizon_s=hold_s, fwd_h={},
        )
        fit = S.StrategyFit("s", int(hold_s // 60), 0.0, {}, None, ["a"], oos=np.full(n, 0.1, np.float32))
        pk = np.ones(n, bool); hd = np.full(n, hold_s); rt = np.asarray(rets, np.float32); who = np.zeros(n, int)
        tbl = {"s": [{"lo": 0.0, "n": n, "mean": float(np.mean(rets)), "win": 0.5, "kelly": kelly}]}
        return S._book_growth(ds, [fit], pk, hd, rt, who, tbl, kelly_frac=0.25, max_pos_frac=0.05)

    # Clean high-edge book: 80 trades, steady +8% winners / -4% losers (flat sum ~+2.4, low drawdown, high Kelly)
    clean_r = [0.08, 0.08, -0.04, 0.08] * 20
    # High-churn noisy book: 300 trades with a deep 25-trade losing streak (-20% each) before recovering (+3.3 flat sum)
    churn_r = ([-0.20] * 25 + [0.075] * 125) * 2
    cal_clean, g_clean, dd_clean = _mk(clean_r, kelly=0.50)
    cal_churn, g_churn, dd_churn = _mk(churn_r, kelly=0.12)
    assert sum(churn_r) > sum(clean_r)                          # flat-stake total favored the churner
    assert dd_churn > dd_clean and cal_clean > cal_churn        # risk-adjusted Kelly Calmar favors the clean book
    assert g_clean > 0 and g_churn > 0
