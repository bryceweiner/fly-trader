"""A plain Uniswap v4 memecoin's contract, checked before its pools are indexed (rh/v4_universe.py): delegates to
the canonical shared core in ``fly_trader/evm/token_check.py`` bound to ``rh/templates.py``."""
from __future__ import annotations

from ..evm import token_check as _core
from . import templates

POWERS = _core.POWERS
TAXES = _core.TAXES
ROLES = _core.ROLES
ADMINS = _core.ADMINS
SEL = _core.SEL
TAX_SEL = _core.TAX_SEL
ROLE_SEL = _core.ROLE_SEL
ADMIN_SEL = _core.ADMIN_SEL
OWNER_SEL = _core.OWNER_SEL
IMPL_SLOT = _core.IMPL_SLOT
ADMIN_SLOT = _core.ADMIN_SLOT
BEACON_SLOT = _core.BEACON_SLOT
MAX_TOKEN_TAX_BPS = _core.MAX_TOKEN_TAX_BPS
CLONE_PREFIXES = _core.CLONE_PREFIXES
DEAD = _core.DEAD
MAJORS = _core.MAJORS
STOCK_NAME = _core.STOCK_NAME
TRANSFER_FROM = _core.TRANSFER_FROM
DEAD_ADDR = _core.DEAD_ADDR
PROBE_BUYER = _core.PROBE_BUYER
_FOT_PROBE_CODE = _core._FOT_PROBE_CODE

selectors = _core.selectors
has_delegatecall = _core.has_delegatecall
clone_target = _core.clone_target
judge = _core.judge
creator_can_move = _core.creator_can_move
find_recent_buyer = _core.find_recent_buyer
probe_amount_for_decimals = _core.probe_amount_for_decimals
simulate_round_trip = _core.simulate_round_trip
_word_address = _core._word_address
_str = _core._str


def check(rpc, token: str, **kwargs) -> dict:
    """The contract check of ``token`` using the shared core and ``rh.templates``."""
    return _core.check(rpc, token, templates_mod=templates, **kwargs)
