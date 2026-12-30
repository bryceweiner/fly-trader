"""Unit tests for the pure Kalshi fee & orderbook sizing module (``fly_trader.kalshi.fees``)
and confirmation that the dead vendored stack has been removed."""
from pathlib import Path

import pytest

from fly_trader.kalshi import fees as kf

ROOT = Path(__file__).resolve().parents[1]


def test_dead_vendor_directory_is_pruned():
    import importlib
    assert not (ROOT / "fly_trader" / "kalshi" / "vendor").exists()
    assert not (ROOT / "tools" / "vendor_kalshi.py").exists()
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("fly_trader.kalshi." + "vendor")


def test_fee_model_and_orderbook_sizing_math():
    assert kf.kalshi_fee_rate_cents(50) == pytest.approx(1.75)
    assert kf.kalshi_fee_rate_cents(90) == pytest.approx(0.63)
    assert kf.effective_price_cents(90) == pytest.approx(90.63)
    assert kf.kalshi_trading_fee_cents(50, 100) == 175
    assert kf.kalshi_trading_fee_cents(50, 1) == 2
    assert kf.net_odds_at(50.0) == pytest.approx(1.0)
    assert kf.net_odds_at(0.0) == 0.0

    # Per-series fee cache halves fees for 0.5x series and defaults to 1.0x for unknown series.
    orig = dict(kf._series_fee_cache)
    try:
        kf._series_fee_cache["KXHALF"] = {"fee_type": "quadratic", "fee_multiplier": 0.5}
        assert kf.series_fee_multiplier("KXHALF-26-A") == pytest.approx(0.5)
        assert kf.kalshi_fee_rate_cents(50, "KXHALF-26-A") == pytest.approx(0.875)
        assert kf.series_fee_multiplier("KXUNK-26-A") == pytest.approx(kf.DEFAULT_FEE_MULTIPLIER)
    finally:
        kf._series_fee_cache.clear()
        kf._series_fee_cache.update(orig)

    book = kf.parse_kalshi_orderbook(
        {"orderbook_fp": {"yes_dollars": [["0.40", "10"]], "no_dollars": [["0.55", "20"]]}},
        "KXTEST-1",
    )
    assert book.best_ask("yes") == 45 and book.best_ask("no") == 60
    assert kf.validate_against_quote(book, "yes", 45) is True
    assert kf.validate_against_quote(book, "yes", 50) is False

    fill = kf.fill_budget(book, "yes", 0.70, 500, min_payout_cents=25)
    assert fill.is_fillable and fill.quantity == 10 and fill.limit_price_cents == 45
    assert fill.fee_cents == kf.kalshi_trading_fee_cents(45, 10, "KXTEST-1")
    assert fill.cost_cents == 450 + fill.fee_cents

    walked = kf.walk_book(book, "yes", 0.70, 10_000, kelly_fraction=0.25, min_payout_cents=25)
    assert walked.is_fillable and walked.quantity <= 20
