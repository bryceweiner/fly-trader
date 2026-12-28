"""Each memecoin entry strategy is defined once (train/strategies.REGISTRY) and reproduces the definitions it replaced
exactly; a deployed model's strategy the registry does not define never trades, with one warning, in the selector's
decision and in the fly's triggers alike; config.STRATEGIES_OFF switches a strategy off, per chain, for the selector
book, the fly's gate and the ungated fly, while training and the record of what the model itself would trade stay as fitted."""
import logging
from types import SimpleNamespace

import numpy as np
import pytest

from fly_trader import config
from fly_trader.agent import fly_session
from fly_trader.kalshi.strategies import KALSHI
from fly_trader.train import fly_selector, selector
from fly_trader.train import strategies as S
from fly_trader.train.decisions import X_COLS


# ---------------------------------------------------------------- the definitions the registry replaced (2026-11-25), frozen
_OLD_STRATEGIES = {
    "ev": {"holds": S.HOLDS_MIN, "vars": (), "highs": (None,)},
    "capitulation": {"holds": S.HOLDS_MIN, "vars": ("neg_ret_1m", "top_sell_share_1m", "buyers_ret"), "highs": (None,)},
    "breakout": {"holds": S.HOLDS_MIN, "vars": ("org_imb_5m", "buyers_slope", "log_org_vol_15m"), "highs": ("dd_1h", "dd_3h")},
}


def _c(cols, X, name):
    return X[:, cols.index(name)]


def _old_base_mask(name, X, cols, high=None):
    if name == "ev":
        return np.ones(len(X), bool)
    if name == "capitulation":
        return (_c(cols, X, "ret_1m") < 0) & (_c(cols, X, "insider_sell_share_1m") == 0)
    if name == "breakout":
        return (_c(cols, X, "org_imb_5m") > 0) & (_c(cols, X, "buyers_slope") > 0) & (_c(cols, X, high or "dd_1h") >= 0)
    raise KeyError(name)


def _old_trigger_value(name, var, X, cols):
    if var == "neg_ret_1m":
        return -_c(cols, X, "ret_1m")
    # Unit-bearing RH inputs are now normalized once in decisions.normalize_chain_units / minute_engine._features,
    # so trigger evaluation reads the column directly without double-converting.
    return _c(cols, X, var)


def _rows(n=4000, seed=0):
    rng = np.random.default_rng(seed); X = rng.normal(0, 1, (n, len(X_COLS))).astype(np.float32); c = X_COLS.index
    X[:, c("chain_rh")] = rng.random(n) < 0.4
    X[rng.random(n) < 0.5, c("insider_sell_share_1m")] = 0.0
    X[:, c("log_org_vol_15m")] = np.abs(X[:, c("log_org_vol_15m")]) * 3
    return X


def test_the_registry_reproduces_the_definitions_it_replaced():
    for name, spec in _OLD_STRATEGIES.items():
        assert S.STRATEGIES[name] == spec, name                               # original names, holds, trigger variables and high windows
    X = _rows()
    for name, st in _OLD_STRATEGIES.items():
        for high in (None, "dd_1h", "dd_3h"):
            assert np.array_equal(S.base_mask(name, X, X_COLS, high), _old_base_mask(name, X, X_COLS, high)), (name, high)
        for var in st["vars"] + ("imb_5m",):                              # a variable a strategy does not declare: the column
            assert np.array_equal(S.trigger_value(name, var, X, X_COLS), _old_trigger_value(name, var, X, X_COLS), equal_nan=True), (name, var)
        thr = {v: float(np.quantile(_old_trigger_value(name, v, X, X_COLS), 0.3)) for v in st["vars"]}
        old = _old_base_mask(name, X, X_COLS, st["highs"][-1]) & np.all([_old_trigger_value(name, v, X, X_COLS) >= t for v, t in thr.items()] or [True], axis=0)
        assert np.array_equal(S.fires(name, {"thr": thr, "high": st["highs"][-1]}, X, X_COLS), old), name
    assert [t.var for t in S.REGISTRY["breakout"].triggers if t.unit_log] == ["log_org_vol_15m"]


# ---------------------------------------------------------------- a two-strategy stack with stub models
class _Score:
    """A fitted model's stand-in: the score is its first input plus ``add``."""

    def __init__(self, add=0.0):
        self.add = add

    def predict(self, X):
        return np.asarray(X, dtype=np.float64)[:, 0] + self.add

    def transform(self, X):
        return X


def _strategy(add, thr, hold):
    return {"gbm": _Score(add), "scaler": _Score(), "cols": ["imb_5m"], "line": 0.05, "hold_min": hold, "thr": thr, "high": None, "meta": None,
            "hours": [], "regimes": [], "sizing": [], "clean": None}


def _models(**extra):
    return {"strategies": {"ev": _strategy(0.0, {}, 120), "capitulation": _strategy(0.1, {"neg_ret_1m": 0.01}, 240), **extra}, "veto": None, "combine": "score"}


def _minute():
    """Per chain (Solana rows 0-2, Robinhood Chain rows 3-5): both strategies trade (capitulation scores higher), only
    capitulation clears its line, only ev fires."""
    X = np.zeros((6, len(X_COLS)), np.float32); c = X_COLS.index
    X[:, c("imb_5m")] = [0.2, -0.02, 0.2] * 2
    X[:, c("ret_1m")] = [-0.05, -0.05, 0.01] * 2
    X[3:, c("chain_rh")] = 1.0
    return X


def test_a_switched_off_strategy_leaves_the_book_as_if_it_were_not_in_it(monkeypatch):
    X = _minute(); m = _models()
    d = S.decide(m, X, X_COLS, 0.0, off="")
    assert d["strategy"].tolist() == ["capitulation", "capitulation", "ev"] * 2 and d["allow"].all()
    d = S.decide(m, X, X_COLS, 0.0, off="capitulation")
    assert d["strategy"].tolist() == ["ev", "capitulation", "ev"] * 2              # where ev would trade it, ev takes the row
    assert d["allow"].tolist() == [True, False, True] * 2
    assert d["reason"][1] == d["reason"][4] == "capitulation off by setting" and d["hold_s"][0] == 7200.0
    d = S.decide(m, X, X_COLS, 0.0, off="rh:capitulation")                        # one chain: Solana's rows as before
    assert d["strategy"].tolist() == ["capitulation", "capitulation", "ev", "ev", "capitulation", "ev"]
    assert d["allow"].tolist() == [True, True, True, True, False, True]
    d = S.decide(m, X, X_COLS, 0.0, off="ev")
    assert d["strategy"].tolist() == ["capitulation", "capitulation", "ev"] * 2 and d["reason"][2] == "ev off by setting" and not d["allow"][2]
    per = S.decide_all(m, X, X_COLS, 0.0, off="sol:capitulation")
    assert per["capitulation"]["off"].tolist() == [True, True, False, False, False, False]
    assert np.array_equal(per["capitulation"]["score"], S.decide_all(m, X, X_COLS, 0.0, off="")["capitulation"]["score"])   # still scored
    monkeypatch.setattr(config, "STRATEGIES_OFF", "capitulation")                  # the setting itself (off None)
    assert S.decide(m, X, X_COLS, 0.0)["allow"].tolist() == [True, False, True] * 2
    assert S.decide(m, X, X_COLS, 0.0, off="")["allow"].all()                      # training and holdout scoring pass "": the model as fitted


def test_a_misspelt_switch_is_ignored_with_a_warning(caplog):
    S.strategies_off.cache_clear()
    with caplog.at_level(logging.WARNING, logger=S.log.name):
        assert S.strategies_off(" Capitulation , rh:ev,") == {("sol", "capitulation"), ("rh", "capitulation"), ("ely", "capitulation"), ("rh", "ev")}
        assert S.strategies_off("capitulaton,eth:ev") == frozenset()
    assert sum("ignored" in r.message for r in caplog.records) == 2
    X = _minute(); assert S.decide(_models(), X, X_COLS, 0.0, off="capitulaton")["allow"].all()
    assert not S.off_rows("ev", X, X_COLS, "ev", KALSHI).any()                     # memecoin strategies only: Kalshi's ev is its own


def test_the_selector_book_and_the_fly_gate_obey_the_switch(monkeypatch):
    monkeypatch.setattr(config, "STRATEGIES_OFF", "rh:capitulation")
    X = _minute(); m = _models()
    book = selector.SelectorModel(gbm=None, scaler=None, cols=[], threshold=0.0, horizon_min=120, trained_through="", stack=m)
    assert book.decide(X, X_COLS, 0.0)["allow"].tolist() == [True, True, True, True, False, True]     # the selector book (selector_session)
    me = SimpleNamespace(names=["ev", "capitulation"], holds={"ev": 7200.0, "capitulation": 14400.0}, teacher_live=m, teacher_groups=set(), teacher_models=m)
    me._teacher_decision = lambda c, per=None: fly_session.FlyBook._teacher_decision(me, c, per)
    ctx = SimpleNamespace(mints=[f"m{i}" for i in range(6)], infos=[{}] * 6, X=X, t_start=0.0)
    V = np.full((6, 2), 0.3); g = fly_session.FlyBook._gated(me, ctx, V, V.copy())
    assert g["allow"].tolist() == [True, True, True, True, False, True]             # the gate, and so the wallet
    assert g["reason"][4] == "selector: capitulation off by setting" and g["strategy"][3] == "ev"
    ta = fly_session.FlyBook._teacher_allow(me, X, 0.0)                             # fly_scored.teacher_allow: the model as fitted
    assert ta["capitulation"].tolist() == [True, True, False, True, True, False]
    teacher = fly_selector.StackTeacher(m, _Score(), X_COLS)                        # the fly's training targets: as fitted
    assert teacher.targets(X, np.zeros(6))[1][:, 1].tolist() == [True, True, False, True, True, False]


def test_the_ungated_fly_obeys_the_switch():
    rules = {"ev": {"thr": {}, "high": None, "hold_min": 120}, "capitulation": {"thr": {"neg_ret_1m": 0.01}, "high": None, "hold_min": 240}}
    fly = fly_selector.FlyModel(None, None, X_COLS, 120, rules=rules, lines={"ev": 0.05, "capitulation": 0.05})
    X = _minute(); V = np.tile([[0.2, 0.3]], (6, 1))
    assert fly_selector.fly_decide(fly, X, X_COLS, V, off="")["strategy"].tolist() == ["capitulation", "capitulation", "ev"] * 2
    assert fly_selector.fly_decide(fly, X, X_COLS, V, off="sol:capitulation")["strategy"].tolist() == ["ev", "ev", "ev", "capitulation", "capitulation", "ev"]


def test_an_unknown_strategy_never_trades_and_is_warned_once(monkeypatch, caplog):
    monkeypatch.setattr(S, "_unknown_warned", set())
    X = _minute(); m = _models(moonshot=_strategy(0.5, {}, 60))
    with caplog.at_level(logging.WARNING, logger=S.log.name):
        per = S.decide_all(m, X, X_COLS, 0.0)
        d = S.decide(m, X, X_COLS, 0.0)
        rules = {k: {"thr": v["thr"], "high": v["high"], "hold_min": v["hold_min"]} for k, v in m["strategies"].items()}
        trig = fly_selector.FlyModel.triggers(SimpleNamespace(strategies=list(rules), rules=rules), X, X_COLS)
        kal = S.fires("moonshot", {}, X, X_COLS, KALSHI)
    assert not per["moonshot"]["trig"].any() and not per["moonshot"]["allow"].any() and np.isneginf(per["moonshot"]["score"]).all()
    assert "moonshot" not in d["strategy"].tolist() and d["allow"].all()            # the strategies it knows trade as before
    assert trig[:, 0].all() and not trig[:, 2].any()                                 # the fly: never fires (it used to fire on every row)
    assert not kal.any()                                                             # Kalshi's fly: never fires (its triggers raised)
    warned = [r.message for r in caplog.records if "moonshot" in r.message]
    assert len(warned) == 2 and any("memecoin" in w for w in warned) and any("kalshi" in w for w in warned)   # once per stack and name
