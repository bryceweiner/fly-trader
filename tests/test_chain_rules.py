"""Which chain-scoped rule applies on which chain: fly_trader/markets.RULES, read through ``MarketSpec.has`` -- the one
place that says so. ``TABLE`` is today's; a rule moved onto or off a chain is one cell there and one here."""
from types import SimpleNamespace

import pytest

from fly_trader import config, markets

CHAINS = ("sol", "rh", "ely")
TABLE = {                    # rule: (Solana, Robinhood Chain, Elysium), at the code's defaults
    "take_profit":          (True,  True,  True),       # TAKE_PROFIT_CHAINS
    "take_profit_choice":   (True,  True,  True),
    "repick_add":           (True,  True,  True),       # REPICK_ADD_CHAINS
    "crash_exit":           (True,  False, False),
    "crash_rebuy_cooldown": (True,  False, False),
    "creator_held_filter":  (True,  False, False),
    "quiet_bar":            (True,  False, False),
    "clean_gate":           (True,  False, False),
    "rising_clean":         (True,  False, False),
    "chain_verdict":        (True,  True,  True),
    "own_selector":         (True,  True,  True),
    "plain_v4":             (False, True,  True),
    "v4_wallet":            (False, False, False),      # RH_V4_WALLET / ELY_V4_WALLET
    "strategy_rotator":     (False, True,  False),
    "farm_guard":           (False, False, False),      # SOL_FARM_GUARD
    "farm_veto_live":       (False, False, False),      # SOL_FARM_VETO_LIVE
}
KELLY = (0.25, 0.25, 0.25)   # KELLY_FRACTION, RH_KELLY_FRACTION, ELY_KELLY_FRACTION
MAX_POS = (0.05, 0.10, 0.10) # SOL 5%, RH 10%, ELY 10%


@pytest.fixture
def code_defaults(monkeypatch):
    """The code's defaults of the settings that decide a cell, whatever the operator's .env says."""
    monkeypatch.setattr(config, "TAKE_PROFIT_CHAINS", ["sol", "rh", "ely"])
    monkeypatch.setattr(config, "REPICK_ADD_CHAINS", ["sol", "rh", "ely"])
    monkeypatch.setattr(config, "RH_V4_WALLET", False)
    monkeypatch.setattr(config, "ELY_V4_WALLET", False)
    monkeypatch.setattr(config, "SOL_FARM_GUARD", False)
    monkeypatch.setattr(config, "SOL_FARM_VETO_LIVE", False)


def test_the_rule_by_chain_table(code_defaults, capsys):
    got = {r: tuple(markets.MARKETS[c].has(r) for c in CHAINS) for r in markets.RULES}
    kelly = tuple(markets.MARKETS[c].kelly_fraction() for c in CHAINS)
    max_pos = tuple(markets.MARKETS[c].max_position_fraction() for c in CHAINS)
    with capsys.disabled():
        print("\n" + "\n".join([f"{'rule':22} {'sol':>6} {'rh':>6} {'ely':>6}"]
                               + [f"{r:22} {str(s):>6} {str(h):>6} {str(e):>6}" for r, (s, h, e) in got.items()]
                               + [f"{'kelly_fraction':22} {kelly[0]:>6g} {kelly[1]:>6g} {kelly[2]:>6g}",
                                  f"{'max_position_fraction':22} {max_pos[0]:>6g} {max_pos[1]:>6g} {max_pos[2]:>6g}"]))
    assert got == TABLE and kelly == KELLY and max_pos == MAX_POS
    assert {r: markets.chains_with(r) for r in TABLE} == {r: tuple(c for c, on in zip(CHAINS, v) if on) for r, v in TABLE.items()}


def test_every_rule_has_a_cell_on_every_chain_and_a_misspelt_one_is_an_error():
    assert all(set(cells) == set(markets.MARKETS) for cells in markets.RULES.values())
    with pytest.raises(KeyError):
        markets.SOL.has("take_profits")


def test_a_settings_cell_is_read_at_call_time(monkeypatch):
    monkeypatch.setattr(config, "TAKE_PROFIT_CHAINS", ["rh"]); monkeypatch.setattr(config, "REPICK_ADD_CHAINS", [])
    monkeypatch.setattr(config, "RH_V4_WALLET", True); monkeypatch.setattr(config, "KELLY_FRACTION", 0.125); monkeypatch.setattr(config, "RH_KELLY_FRACTION", 0.5)
    monkeypatch.setattr(config, "MAX_POSITION_FRACTION", 0.10); monkeypatch.setattr(config, "SOL_MAX_POSITION_FRACTION", 0.05); monkeypatch.setattr(config, "RH_MAX_POSITION_FRACTION", 0.0)
    assert markets.chains_with("take_profit") == ("rh",) and markets.chains_with("repick_add") == () and markets.RH.has("v4_wallet")
    assert (markets.SOL.kelly_fraction(), markets.RH.kelly_fraction()) == (0.125, 0.5)
    assert (markets.SOL.max_position_fraction(), markets.RH.max_position_fraction()) == (0.05, 0.10)


def test_a_flipped_cell_reaches_its_call_sites(monkeypatch):
    """The checks read the map, not the chain's name: one cell moves the rule."""
    from fly_trader.agent import fly_session, minute_engine as me, selector_session

    def flip(rule, **cells):
        monkeypatch.setitem(markets.RULES, rule, {**markets.RULES[rule], **cells})
    flip("creator_held_filter", rh=True); flip("quiet_bar", sol=False); flip("take_profit_choice", sol=True, rh=False)
    flip("chain_verdict", sol=True, rh=False)
    info = {"broken": False, "resq": 100.0, "logvol_15m": 100.0, "source": "pons", "seen_h": 10.0, "creator_held": 0.5}
    rh, sol = me.MinuteEngine(market=markets.RH), me.MinuteEngine()
    assert not rh.eligible(info) and rh.exits is None and sol.quiet is None and sol.exits is not None
    assert selector_session.chain_deployable(SimpleNamespace(metrics={"chain": "rh"}), "rh") == (True, "ok")
    assert not selector_session.chain_deployable(SimpleNamespace(metrics={"chain": "sol"}), "sol")[0]
    assert fly_session.chain_passed({"passed": True}, "rh")[0] and not fly_session.chain_passed({"passed": True}, "sol")[0]


def test_a_paper_minutes_rules_are_listed_in_precedence_order_each_with_its_chain_scope():
    """agent/paper_trading: the exits and the entry blocks are named lists plan_minute walks in order (the first that fires
    wins); a chain-scoped one names its RULES row. A rule checks alone: the take-profit sells on a fresh close only."""
    from datetime import datetime, timezone
    from fly_trader.agent import paper_trading as pt
    assert [(r.name, r.scope) for r in pt.EXIT_RULES] == [("hold", None), ("crash", "crash_exit"), ("stop_loss", None), ("take_profit", "take_profit")]
    assert [(r.name, r.scope) for r in pt.ENTRY_BLOCKS] == [("block", None), ("stale_minute", None), ("kill_switch", None), ("paused", None), ("book_halted", None),
                                                           ("held", None), ("took_profit", "take_profit"), ("crashed", "crash_rebuy_cooldown"), ("denied", None),
                                                           ("rotator_paused", "strategy_rotator"), ("sizing", None)]
    assert all(r.scope in markets.RULES for r in pt.EXIT_RULES + pt.ENTRY_BLOCKS if r.scope)
    tp = {r.name: r for r in pt.EXIT_RULES}["take_profit"]
    p = {"mint": "X", "take_profit_x": 2.0, "entry_price": 1.0, "opened_at": datetime(2026, 11, 26, tzinfo=timezone.utc)}
    assert tp.check(SimpleNamespace(prices={"X": 2.0}, lag_s=0.0), p, 60.0, 14400.0) == ("take_profit", 2.0)
    assert tp.check(SimpleNamespace(prices={"X": 2.0}, lag_s=config.ENTRY_MAX_LAG_S + 1), p, 60.0, 14400.0) is None
    assert tp.check(SimpleNamespace(prices={"X": 1.9}, lag_s=0.0), p, 60.0, 14400.0) is None
