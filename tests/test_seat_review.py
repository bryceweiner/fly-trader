"""The seat review (Bryce, 2026-11-07): every SEAT_REVIEW_HOURS the paper book that returned more per SOL staked over the window
leads the live wallet -- the fly while it did better, the selector while it did better -- and a tie keeps the holder. Until then the
handover was one way and retired the selector book, whose P&L froze at the handover and then read as beating a fly that
kept trading (the vault, 2026-11-04: handed over on a tie, +0.434 each, selector book +0.42 SOL from then on)."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from fly_trader import config, markets
from fly_trader.agent import fly_session, handover
from fly_trader.db.connection import transaction

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
H = timedelta(hours=1)


def _stub(chain="sol", race=NOW - timedelta(days=20)):
    m = markets.for_chain(chain)
    return SimpleNamespace(race_started_at=race.timestamp(), boot_id=641, chain=chain, market=m, BOOK=m.fly_book)


@pytest.fixture
def clean(db_conn, monkeypatch):
    def wipe():
        with transaction() as conn:
            for chain in ("sol", "rh"):
                k = handover._key(chain)
                conn.execute("DELETE FROM ui_settings WHERE key IN (%s, %s)", (k, k + handover.REVIEW_SUFFIX))
            conn.execute("DELETE FROM positions WHERE mint LIKE 'SEAT_%%'")
    monkeypatch.setattr(config, "HANDOVER_DAYS", 14); monkeypatch.setattr(config, "HANDOVER_MIN_RACE_DAYS", 1.0)
    monkeypatch.setattr(config, "HANDOVER_MIN_TRADES", 3)
    monkeypatch.setattr(config, "HANDOVER_BEAT_SELECTOR", True); monkeypatch.setattr(config, "SEAT_REVIEW_HOURS", 24.0)
    wipe()
    yield
    wipe()


def _trades(book, pnls, at, chain="sol", cost=0.1):
    with transaction() as conn:
        for i, p in enumerate(pnls):
            conn.execute("INSERT INTO positions (book, mint, qty, cost_sol, realized_sol, status, closed_at, chain) VALUES (%s, %s, 0, %s, %s, 'closed', %s, %s)",
                         (book, f"SEAT_{book}_{int(at.timestamp())}_{i}", cost, p, at + timedelta(minutes=i), chain))


def _review(stub, now):
    with transaction() as conn:
        fly_session.FlyBook._handover_check(stub, conn, now.timestamp())
        return handover.state(conn, stub.chain), handover.last_review(conn, stub.chain)


def _seat(chain="sol", reviewed_at=None):
    with transaction() as conn:
        handover.record(conn, {"bootstrap": 641, "at": "2026-11-01T00:00:00+00:00"}, chain)
        if reviewed_at is not None:
            handover.record_review(conn, {"at": reviewed_at.timestamp(), "lead": "fly"}, chain)


def test_the_lead_follows_the_book_that_made_more_both_ways_once_a_day(clean):
    s = _stub(); t0 = NOW - timedelta(days=3)
    _trades("paper_fly", [0.05, 0.02, -0.01], t0); _trades("paper_selector", [0.05, -0.02, -0.01], t0)
    seat, r1 = _review(s, NOW)
    assert seat and seat["bootstrap"] == 641 and r1["lead"] == "fly" and r1["changed"] and r1["fly_trades"] == 3
    _trades("paper_selector", [0.10], NOW + H)                          # the selector pulls ahead: 0.12 vs 0.06
    seat, r2 = _review(s, NOW + 23 * H)
    assert seat and r2 == r1                                            # not reviewed again inside 24 h
    seat, r3 = _review(s, NOW + 24 * H)
    assert seat is None and r3["lead"] == "selector" and r3["changed"]
    _trades("paper_fly", [0.06], NOW + 25 * H)                          # level: 0.12 each, summed in another order
    seat, r4 = _review(s, NOW + 48 * H)
    assert seat is None and r4["lead"] == "selector" and not r4["changed"]


def test_a_tie_keeps_the_fly_when_it_leads(clean):
    s = _stub(); _seat(reviewed_at=NOW - 25 * H)
    _trades("paper_fly", [0.02, 0.02, 0.02], NOW - timedelta(days=2)); _trades("paper_selector", [0.02, 0.02, 0.0205], NOW - timedelta(days=2))
    seat, r = _review(s, NOW)                                           # 20.00 % vs 20.17 % per SOL staked: within the tie band
    assert seat and r["lead"] == "fly" and not r["changed"]
    ev_inc = handover.evaluate(NOW.timestamp(), s.race_started_at, 0.06, 0.3, 3, 0.0605, 0.3, 3, True,
                               days=14, min_race_days=1.0, min_trades=3, beat_selector=True)
    ev_ch = handover.evaluate(NOW.timestamp(), s.race_started_at, 0.06, 0.3, 3, 0.0605, 0.3, 3, False,
                              days=14, min_race_days=1.0, min_trades=3, beat_selector=True)
    assert ev_inc["beats_ok"] is True and ev_inc["lead"] == "fly"
    assert ev_ch["beats_ok"] is False and ev_ch["lead"] == "selector"


def test_the_richer_books_bigger_stakes_do_not_decide_the_seat(clean):
    """The books size from their own paper wealth: on the same picks the fly's bigger stakes lose more SOL in a falling
    market (2026-11-19..24 on the Mac). Return per SOL staked is what the review compares, so that is a tie."""
    s = _stub(); _seat(reviewed_at=NOW - 25 * H)
    _trades("paper_fly", [-0.012, -0.012, -0.012], NOW - timedelta(days=2), cost=0.12)          # -10 % each on 0.12 SOL stakes
    _trades("paper_selector", [-0.01, -0.01, -0.01], NOW - timedelta(days=2), cost=0.10)       # -10 % each on 0.10 SOL stakes
    seat, r = _review(s, NOW)
    assert seat and r["lead"] == "fly" and not r["changed"] and r["fly_pnl"] < r["selector_pnl"]
    assert r["fly_return"] == pytest.approx(r["selector_return"])


def test_the_fly_needs_its_race_and_its_trades_the_selector_does_not(clean):
    young = _stub(race=NOW - timedelta(hours=12))
    _trades("paper_fly", [0.05, 0.05, 0.05], NOW - timedelta(hours=6)); _trades("paper_selector", [0.01], NOW - timedelta(hours=6))
    seat, r = _review(young, NOW)
    assert seat is None and r["lead"] == "selector" and r["min_race_days"] == 1.0     # 12h into a 24h holdout
    with transaction() as conn:
        conn.execute("DELETE FROM positions WHERE mint LIKE 'SEAT_%%'")
    _trades("paper_fly", [0.05, 0.05], NOW + 2 * H); _trades("paper_selector", [0.01], NOW + 2 * H)
    seat, r = _review(_stub(), NOW + 24 * H)
    assert seat is None and r["fly_trades"] == 2                       # ahead on 2 trades of the 3 required
    _seat(reviewed_at=NOW + 24 * H)                                     # a seat on a young race: the selector need not wait
    _trades("paper_selector", [0.30], NOW + 30 * H)
    seat, r = _review(young, NOW + 48 * H)
    assert seat is None and r["lead"] == "selector" and r["changed"]


def test_shortened_holdout_re_evaluates_immediately_and_preserves_window_from(clean):
    """A pre-split review (days=14, no min_race_days) re-evaluates right away when HANDOVER_MIN_RACE_DAYS shrinks to 1.0,
    handing the seat to an eligible fly inside the 14d window while preserving window_from and resuming the 24h cooldown."""
    wf = (NOW - timedelta(days=10)).timestamp()
    with transaction() as conn:
        handover.record_review(conn, {"at": (NOW - timedelta(hours=2)).timestamp(), "days": 14, "lead": "selector", "window_from": wf}, "sol")
    _trades("paper_fly", [0.05, 0.05, 0.05], NOW - timedelta(days=1))
    _trades("paper_selector", [0.01, 0.01, 0.01], NOW - timedelta(days=1))
    seat, r1 = _review(_stub(race=NOW - timedelta(days=2)), NOW)
    assert seat and seat["bootstrap"] == 641 and seat["min_race_days"] == 1.0
    assert r1["lead"] == "fly" and r1["changed"] and r1["min_race_days"] == 1.0 and r1["window_from"] == wf
    # Next minute respects the normal 24h cooldown even though lead stayed/changed
    _trades("paper_selector", [0.50], NOW + timedelta(minutes=1))
    seat, r2 = _review(_stub(race=NOW - timedelta(days=2)), NOW + timedelta(minutes=2))
    assert seat and r2 == r1


def test_shortened_holdout_still_waits_for_new_min_race_days_and_resumes_cooldown(clean):
    with transaction() as conn:
        handover.record_review(conn, {"at": (NOW - timedelta(hours=2)).timestamp(), "days": 14, "lead": "selector"}, "sol")
    _trades("paper_fly", [0.05, 0.05, 0.05], NOW - timedelta(hours=6))
    _trades("paper_selector", [0.01], NOW - timedelta(hours=6))
    young = _stub(race=NOW - timedelta(hours=12))
    seat, r1 = _review(young, NOW)
    assert seat is None and r1["lead"] == "selector" and r1["min_race_days"] == 1.0
    seat, r2 = _review(_stub(race=NOW - timedelta(days=2)), NOW + timedelta(minutes=1))
    assert seat is None and r2 == r1                                    # normal cooldown resumed after recording min_race_days=1.0


def test_beat_selector_off_gives_the_fly_ties_but_never_the_lead_while_behind(clean, monkeypatch):
    monkeypatch.setattr(config, "HANDOVER_DAYS", 0); monkeypatch.setattr(config, "HANDOVER_BEAT_SELECTOR", False)
    s = _stub(race=NOW - timedelta(days=3))
    _trades("paper_fly", [-0.01, -0.01, -0.01], NOW - timedelta(days=2))   # the old rule handed this fly the seat
    seat, r = _review(s, NOW)
    assert seat is None and r["lead"] == "selector"
    _trades("paper_selector", [-0.03], NOW + H)
    seat, r = _review(s, NOW + 24 * H)
    assert seat and r["lead"] == "fly" and r["changed"]


def test_a_one_way_seat_keeps_the_fly_and_restarts_the_window(clean, monkeypatch):
    """A seat from the one-way handover: the selector book was retired, so its sum froze while the fly's kept moving."""
    monkeypatch.setattr(config, "HANDOVER_DAYS", 0)
    s = _stub(race=NOW - timedelta(days=6)); _seat()
    _trades("paper_selector", [0.40], NOW - timedelta(days=5)); _trades("paper_fly", [0.40, -0.10, -0.10], NOW - timedelta(days=5))
    seat, r = _review(s, NOW)
    assert seat and r["window_from"] == NOW.timestamp() and r["lead"] == "fly"
    _trades("paper_fly", [0.01, 0.01, 0.01], NOW + H); _trades("paper_selector", [0.01], NOW + H)
    seat, r = _review(s, NOW + 24 * H)
    assert seat and r["lead"] == "fly" and r["selector_pnl"] == pytest.approx(0.01)    # the frozen +0.40 is outside the window
    _trades("paper_selector", [0.05], NOW + 30 * H)
    seat, r = _review(s, NOW + 48 * H)
    assert seat is None and r["lead"] == "selector" and r["window_from"] == NOW.timestamp()


def test_each_chain_reviews_its_own_books_and_seat(clean):
    _seat("sol", reviewed_at=NOW - 25 * H)
    _trades("paper_rh_fly", [0.002, 0.002, 0.002], NOW - timedelta(days=1), chain="rh"); _trades("paper_rh_selector", [0.001], NOW - timedelta(days=1), chain="rh")
    seat, r = _review(_stub("rh"), NOW)
    assert seat and r["unit"] == "ETH" and r["chain"] == "rh" and r["lead"] == "fly"
    with transaction() as conn:
        assert handover.state(conn, "sol") and handover.last_review(conn, "sol")["at"] == (NOW - 25 * H).timestamp()
