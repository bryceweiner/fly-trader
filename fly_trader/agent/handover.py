"""The seat: whose decisions the live wallet trades on a chain, the plastic fly's or the selector's (agent/fly_session.py
reviews it; ui_settings['handover'] holds it while the fly leads, ui_settings['handover_review'] the last review).

Both paper books trade throughout, so the race stays like for like: every ``config.SEAT_REVIEW_HOURS`` the book that made
more over the window takes the lead, and a tie keeps the holder (Bryce, 2026-11-07). Until then the handover was one way:
the selector stopped entering, exited to flat and was dropped, so its book's P&L froze at the handover and later read as
"the selector beats the fly" against a fly that kept trading. While the fly leads, the weekly training schedule stops
(train/pipeline.due runs only on request). If no fly can trade (replaced definitions, a failed re-bootstrap), the
selector's decisions trade.
"""
from __future__ import annotations

import json

KEY = "handover"
REVIEW_SUFFIX = "_review"


def _key(chain: str | None) -> str:
    """Each chain's fly takes its own chain's seat (fly_trader/markets: 'handover', 'handover_rh')."""
    if chain in (None, "sol"):
        return KEY
    from ..markets import for_chain
    return for_chain(chain).handover_key


def _get(conn, key: str) -> dict | None:
    r = conn.execute("SELECT value FROM ui_settings WHERE key = %s", (key,)).fetchone()
    if not r or r["value"] is None:
        return None
    v = r["value"] if isinstance(r["value"], dict) else json.loads(r["value"])
    return v or None


def _put(conn, key: str, detail: dict) -> None:
    conn.execute("INSERT INTO ui_settings (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                 (key, json.dumps(detail, default=str)))


def state(conn, chain: str | None = "sol") -> dict | None:
    return _get(conn, _key(chain))


def clear(conn, chain: str | None = "sol") -> None:
    """The chain's seat goes back to the selector (agent/fly_session.FlyBook._new_race, or a review the selector won)."""
    conn.execute("DELETE FROM ui_settings WHERE key = %s", (_key(chain),))


def record(conn, detail: dict, chain: str | None = "sol") -> None:
    _put(conn, _key(chain), detail)


def last_review(conn, chain: str | None = "sol") -> dict | None:
    """The chain's last seat review (``at``: epoch seconds, both books' P&L, who leads), None before the first."""
    return _get(conn, _key(chain) + REVIEW_SUFFIX)


def record_review(conn, detail: dict, chain: str | None = "sol") -> None:
    _put(conn, _key(chain) + REVIEW_SUFFIX, detail)
