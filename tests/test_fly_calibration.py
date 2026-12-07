"""The fly's daily calibration: the vectorised one-position-per-token rule equals the original loop, the line with the
most total profit over enough trades wins (quantile candidates included), and too few trades keep the previous line."""
import numpy as np
import pytest

from fly_trader.train import fly_calibrate
from fly_trader.train.decisions import taken_idx


def _loop(ts, mint, horizon_s, idx):
    idx = np.asarray(idx, dtype=int)
    idx = idx[np.lexsort((ts[idx], mint[idx]))]; out = []; last_mint = None; last_t = -1e18
    for i in idx:
        if mint[i] != last_mint:
            last_mint = mint[i]; last_t = -1e18
        if ts[i] >= last_t + horizon_s:
            out.append(i); last_t = ts[i]
    return np.asarray(out, dtype=int)


@pytest.mark.parametrize("seed", range(5))
def test_taken_idx_equals_the_loop(seed):
    rng = np.random.default_rng(seed); n = 3000
    ts = rng.integers(0, 20000, n).astype(float) * 60; mint = rng.choice([f"m{i}" for i in range(40)], n)
    idx = rng.choice(n, 1200, replace=False)
    assert np.array_equal(taken_idx(ts, mint, 1800.0, idx), _loop(ts, mint, 1800.0, idx))
    assert len(taken_idx(ts, mint, 1800.0, np.array([], dtype=int))) == 0


def test_calibrate_picks_the_most_profitable_line_and_keeps_it_when_too_few_trades():
    rng = np.random.default_rng(0); n = 20000
    ts = np.arange(n, dtype=float) * 60; mint = np.array([f"m{i % 500}" for i in range(n)])
    scores = rng.normal(0, 0.001, n)                                               # a compressed scale: fixed candidates alone never trade
    rets = np.where(scores > np.quantile(scores, 0.98), 0.02, -0.01) + rng.normal(0, 0.001, n)
    cal = fly_calibrate.calibrate(ts, mint, 1800.0, scores, rets)
    assert cal.changed and cal.trades >= 100 and cal.mean > 0 and cal.line >= np.quantile(scores, 0.95) - 1e-12
    assert cal.line in fly_calibrate.candidates(scores) and cal.sizing
    few = fly_calibrate.calibrate(ts[:50], mint[:50], 1800.0, scores[:50], rets[:50], prev_line=0.123, prev_sizing=[{"lo": 0.0, "kelly": 0.1}])
    assert few.line == 0.123 and not few.changed and few.sizing == [{"lo": 0.0, "kelly": 0.1}]


def test_a_losing_line_never_wins_even_when_it_is_the_only_one_with_enough_trades():
    """With a day of resolved rows only the lowest line clears 100 trades; on 2026-09-23 it took the live fly from a 4.1 %
    line to 0.25 % on 119 trades that lost 1.1 % each. Most total profit means profit: a losing line keeps the previous one."""
    rng = np.random.default_rng(1); n = 400
    ts = np.arange(n, dtype=float) * 60; mint = np.array([f"m{i % 200}" for i in range(n)])
    scores = rng.uniform(0.0, 0.03, n); rets = np.full(n, -0.011) + rng.normal(0, 0.001, n)            # everything above 0.0025 trades and loses
    cal = fly_calibrate.calibrate(ts, mint, 1800.0, scores, rets, prev_line=0.0406, prev_sizing=[{"lo": 0.0, "kelly": 0.2}])
    assert cal.line == 0.0406 and not cal.changed                                                       # the bootstrap's line survives the bad day
    assert any(t["trades"] >= 100 and t["total"] < 0 for t in cal.lines)                                # the losing candidate was there and was refused
    assert fly_calibrate.calibrate(ts, mint, 1800.0, scores, rets).line == fly_calibrate.MIN_EV           # no previous line: the floor, never the loser


def test_the_selector_rule_prefers_a_selective_line_over_volume():
    """Fly #133's week: the total rule took 414 trades at +2.8 % over 115 at +7.3 %; its teacher took 13 at +8.5 %.
    The selector's objective asks for the profit-factor bar (and winners) before total profit."""
    from fly_trader.train import fly_calibrate as fc
    rng = np.random.default_rng(0); n = 3000
    ts = np.arange(n) * 3600.0; mint = np.array([f"m{i}" for i in range(n)], dtype=object)      # one row per token: every row is a trade
    sc = rng.uniform(0, 0.2, n)
    r = np.where(sc > 0.15, rng.normal(0.08, 0.05, n), rng.normal(0.004, 0.10, n))            # a strong tail, a thin broad middle
    tot = fc.calibrate(ts, mint, 60.0, sc, r, rule="total", min_trades=100)
    sel = fc.calibrate(ts, mint, 60.0, sc, r, rule="selector", min_trades=100)
    assert sel.line > tot.line and sel.mean > tot.mean and sel.trades < tot.trades
    none = fc.calibrate(ts, mint, 60.0, sc, -np.abs(r), rule="selector", prev_line=0.123, min_trades=100)
    assert none.line == 0.123                                                                    # nothing meets the bar: the line stays


def test_the_match_rule_takes_as_many_trades_as_the_teacher():
    from fly_trader.train import fly_calibrate as fc
    rng = np.random.default_rng(1); n = 2000
    ts = np.sort(rng.uniform(0, 7 * 86400, n)); mint = np.array([f"m{i % 300}" for i in range(n)], dtype=object)
    sc = rng.normal(size=n); r = rng.normal(0.0, 0.1, n)
    for target in (1, 13, 120):
        c = fc.calibrate(ts, mint, 4 * 3600.0, sc, r, rule="match", target_trades=target)
        assert 0 < c.trades <= target and c.trades >= 0.8 * target                             # as selective as the teacher, give or take a re-entry
    with pytest.raises(ValueError):
        fc.calibrate(ts, mint, 60.0, sc, r, rule="match")                                        # the budget must be given


def test_the_match_rule_keeps_prev_line_when_teacher_took_zero_trades():
    """On a quiet window where the teacher took 0 trades, match_line returns max(scores) + 1e-9; overwriting prev_line
    slashed the live fly's bootstrap lines on 2026-12-06 (sol:ev 0.3037 → 0.1892, rh:ev 0.2543 → 0.0697)."""
    from fly_trader.train import fly_calibrate as fc
    rng = np.random.default_rng(7); n = 500
    ts = np.arange(n, dtype=float) * 60.0; mint = np.array([f"m{i % 50}" for i in range(n)], dtype=object)
    quiet_scores = rng.uniform(-0.05, 0.18, n); rets = rng.normal(0.0, 0.1, n)
    prev_sizing = [{"lo": 0.0, "n": 60, "mean": 0.04, "win": 0.5, "kelly": 0.2}]
    c = fc.calibrate(ts, mint, 4 * 3600.0, quiet_scores, rets, prev_line=0.3037, prev_sizing=prev_sizing, rule="match", target_trades=0)
    assert c.line == pytest.approx(0.3037) and not c.changed and c.sizing == prev_sizing
    # Without a prior line, target=0 still sets the line above every observed score.
    fresh = fc.calibrate(ts, mint, 4 * 3600.0, quiet_scores, rets, prev_line=None, rule="match", target_trades=0)
    assert fresh.line > float(quiet_scores.max()) and fresh.trades == 0
