"""Key generation and small live round-trip smoke test for any EVM chain spec."""
from __future__ import annotations

import os
import re
from pathlib import Path

from .. import config
from ..db.connection import transaction
from ..ops.secret_io import atomic_write_secret, file_lock
from . import accounting as A, kyber as K, router
from .exec import EvmExecutor, EvmRequest
from .rpc import EvmChainRpc
from .spec import EvmChainSpec
from .tx import address_of
from .wallet import EvmWallet

WEI = 10 ** 18
SMOKE = "smoke"


def new_key(spec: EvmChainSpec, env_path: Path | None = None) -> str:
    from coincurve import PrivateKey
    path = Path(env_path or config.REPO_ROOT / ".env")
    if path.is_symlink():
        raise OSError(f"refusing to read or overwrite symlink: {path}")
    lock_path = path.with_name(f".{path.name}.lock")
    key_env, addr_env = spec._bot_key_env, spec._bot_address
    with file_lock(lock_path):
        if path.is_symlink():
            raise OSError(f"refusing to read or overwrite symlink: {path}")
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        if re.search(rf"^(?:export\s+)?{re.escape(key_env)}=\S", text, re.M) or config.env_str(key_env):
            raise SystemExit(f"{key_env} is already set: refusing to replace a key that may hold funds")
        while True:
            key = os.urandom(32)
            try:
                PrivateKey(key); break
            except ValueError:
                continue
        addr = address_of(key)
        text = re.sub(rf"^(?:export\s+)?{re.escape(addr_env)}=.*\n?", "", text, flags=re.M)
        if text and not text.endswith("\n"):
            text += "\n"
        text += (
            f"# the {spec.market.name} bot wallet (fly-trader {spec.chain}-wallet new); "
            f"fund it with {spec.market.unit}\n{key_env}=0x{key.hex()}\n{addr_env}={addr}\n"
        )
        atomic_write_secret(path, text, mode=0o600)
    return addr


def run(spec: EvmChainSpec, size: float = 0.05, cap: float = 0.25) -> dict:
    if 3 * size > cap:
        raise SystemExit(f"three round trips of {size} {spec.market.unit} exceed the {cap} {spec.market.unit} cap")
    w = EvmWallet(spec, EvmChainRpc(spec))
    native = w.balance()
    need = size + spec.market.gas_reserve()
    if native < int(need * WEI):
        raise SystemExit(f"the {spec.market.name} wallet {w.address} holds {native / WEI:.6f} {spec.market.unit}: fund at least {need:.4f}")
    zero = "0x" + "00" * 20
    lp_col = "is_pons" if spec.chain == "rh" else "is_launchpad"
    q = (f"SELECT p.pool_id, p.token, p.currency0, p.currency1, p.fee, p.tick_spacing, p.hooks, p.quote_asset "
         f"FROM {spec.t('pools')} p JOIN {spec.t('tokens')} t ON t.token = p.token "
         f"WHERE t.status = 'graduated' AND p.{lp_col} AND (p.quote_asset = %s) = %s "
         f"ORDER BY (SELECT count(*) FROM {spec.t('swaps')} s WHERE s.pool_id = p.pool_id) DESC LIMIT 1")
    with transaction() as conn:
        pools = {k: dict(v) for k, v in (("native", conn.execute(q, (zero, True)).fetchone()),
                                         ("base", conn.execute(q, (zero, False)).fetchone())) if v}
        A.reconcile(conn, spec, w)
    if "native" not in pools:
        raise SystemExit(f"no graduated {spec.market.unit}-quoted pool indexed yet")

    class _NoKyber:
        def get_route(self, *a, **k):
            raise K.KyberError("smoke: direct router fallback")

    fallback = lambda account, tin, tout, amount, slip, rpc=None, pool=None: router.plan_swap(spec, account, tin, tout, amount, slip, kyber=_NoKyber(), rpc=rpc, pool=pool)
    trips = [(f"kyber, {spec.market.unit} pool", pools["native"], None), ("fallback, native pool", pools["native"], fallback)]
    if "base" in pools:
        trips.append(("kyber, non-native quote", pools["base"], None))
    out = []
    for name, pool, planner in trips:
        ex = EvmExecutor(spec, w, planner=planner, start=False)
        b = ex.execute(EvmRequest(kind="buy", token=pool["token"], quote_asset=pool["quote_asset"], amount_in=int(size * WEI),
                                  slippage_bps=300, max_slippage_bps=800, pool=pool, hold_s=60.0, strategy=SMOKE))
        trip = {"trip": name, "token": pool["token"], "buy": {"ok": b.ok, "route": b.route, "error": b.error}}
        if b.ok:
            with transaction() as conn:
                qty = int(conn.execute("SELECT qty FROM positions WHERE id = %s", (b.position_id,)).fetchone()["qty"])
            s = ex.execute(EvmRequest(kind="sell", token=pool["token"], quote_asset=pool["quote_asset"], amount_in=qty,
                                      slippage_bps=300, max_slippage_bps=800, pool=pool, position_id=b.position_id, strategy=SMOKE))
            trip["sell"] = {"ok": s.ok, "route": s.route, "error": s.error}
        out.append(trip)
    with transaction() as conn:
        rec = A.reconcile(conn, spec, w)
    return {"wallet": w.address, "start": native / WEI, "end": w.balance() / WEI, "trips": out, "reconcile": rec,
            "passed": all(t["buy"]["ok"] and t.get("sell", {}).get("ok") for t in out) and rec["ok"]}
