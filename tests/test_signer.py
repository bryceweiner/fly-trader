"""The signer: what it signs and what it refuses (fly_trader/signer), offline with a fake RPC."""
import base64
import json
import struct
from pathlib import Path

import pytest
from solders.hash import Hash
from solders.instruction import AccountMeta, Instruction
from solders.keypair import Keypair
from solders.message import MessageV0
from solders.pubkey import Pubkey
from solders.signature import Signature
from solders.system_program import TransferParams, transfer
from solders.transaction import VersionedTransaction

from fly_trader.signer import client, core, policy
from fly_trader.signer.ledger import Ledger
from fly_trader.signer.policy import JUPITER_V6, NATIVE_MINT, TOKEN, PolicyError, Snapshot

FIX = json.loads((Path(__file__).parent / "fixtures" / "ultra_orders.json").read_text())
TRADING = Keypair.from_seed(bytes([7]) * 32)
ME = TRADING.pubkey()
MEME = Keypair.from_seed(bytes([10]) * 32).pubkey()
OTHER = Keypair.from_seed(bytes([11]) * 32).pubkey()
BH = "11111111111111111111111111111111"


def token_data(mint: Pubkey, owner: Pubkey, amount: int) -> bytes:
    return bytes(mint) + bytes(owner) + struct.pack("<Q", amount) + bytes(165 - 72)


def mint_data(decimals: int = 6) -> bytes:
    return bytes(44) + bytes([decimals]) + bytes(37)


class FakeRpc:
    def __init__(self):
        self.acc: dict[Pubkey, dict] = {}
        self.post: dict[Pubkey, dict | None] = {}
        self.sim_err = None
        self.prices = {str(NATIVE_MINT): 150.0, str(MEME): 7.5}

    def account(self, k, commitment="confirmed"):
        return self.acc.get(k)

    def accounts(self, keys, commitment="confirmed"):
        return [self.acc.get(k) for k in keys]

    def token_accounts(self, owner, program):
        return [k for k, a in self.acc.items() if a["owner"] == program and bytes(a["data"][32:64]) == bytes(owner)]

    def blockhash(self):
        return BH, 150

    def simulate(self, tx, addresses):
        out = []
        for a in addresses:
            v = self.post[a] if a in self.post else self.acc.get(a)
            out.append(None if v is None else {"lamports": v["lamports"], "owner": str(v["owner"]), "data": [base64.b64encode(v["data"]).decode(), "base64"]})
        return {"err": self.sim_err, "logs": [], "accounts": out}

    def usd_prices(self, mints):
        return {m: self.prices[m] for m in mints if m in self.prices}


def signer(rpc=None, **cfg) -> core.Signer:
    return core.Signer(TRADING, rpc or FakeRpc(), core.SignerConfig(**cfg), Ledger())


def _jup_route_v2_data(in_amount=50_000_000, quoted_out=1_000_000, slip_bps=300, plat_bps=10, extra_bps=0, n_steps=1) -> bytes:
    return (policy.JUP_DISC_ROUTE_V2
            + struct.pack("<QQHHHI", in_amount, quoted_out, slip_bps, plat_bps, extra_bps, n_steps)
            + b"\x11\x01\x10\x27\x00\x01" * n_steps)


def swap_tx(extra: list[Instruction] | None = None, price_micro: int = 1000, route_accounts=None, *,
            in_amount: int = 50_000_000) -> str:
    wsol = policy.ata(ME, NATIVE_MINT)
    out_ata = policy.ata(ME, MEME)
    jup_accs = [
        AccountMeta(ME, True, True),
        AccountMeta(wsol, False, True),
        AccountMeta(out_ata, False, True),
        AccountMeta(NATIVE_MINT, False, False),
        AccountMeta(MEME, False, False),
        AccountMeta(TOKEN, False, False),
        AccountMeta(TOKEN, False, False),
        *(route_accounts or []),
    ]
    ixs = [Instruction(policy.COMPUTE_BUDGET, bytes([2]) + struct.pack("<I", 300_000), []),
           Instruction(policy.COMPUTE_BUDGET, bytes([3]) + struct.pack("<Q", price_micro), []),
           transfer(TransferParams(from_pubkey=ME, to_pubkey=wsol, lamports=in_amount)),
           Instruction(TOKEN, bytes([17]), [AccountMeta(wsol, False, True)]),
           Instruction(JUPITER_V6, _jup_route_v2_data(in_amount=in_amount), jup_accs),
           Instruction(TOKEN, bytes([9]), [AccountMeta(wsol, False, True), AccountMeta(ME, False, True), AccountMeta(ME, True, False)]),
           *(extra or [])]
    msg = MessageV0.try_compile(ME, ixs, [], Hash.from_string(BH))
    return base64.b64encode(bytes(VersionedTransaction.populate(msg, [Signature.default()] * msg.header.num_required_signatures))).decode()


def wallet(rpc: FakeRpc, lamports=3 * 10**9, meme=0):
    rpc.acc[ME] = {"lamports": lamports, "owner": policy.SYSTEM, "data": b""}
    rpc.acc[MEME] = {"lamports": 1_461_600, "owner": TOKEN, "data": mint_data(6)}
    rpc.acc[NATIVE_MINT] = {"lamports": 1_000_000, "owner": TOKEN, "data": mint_data(9)}
    if meme:
        rpc.acc[policy.ata(ME, MEME)] = {"lamports": 2_039_280, "owner": TOKEN, "data": token_data(MEME, ME, meme)}


def after_buy(rpc: FakeRpc, spent=50_005_000, got=1_000_000, to=None):
    """Post-state of a buy: the wallet paid ``spent`` (incl. the new ATA's rent) and ``got`` tokens arrived at ``to``."""
    rpc.post[ME] = {**rpc.acc[ME], "lamports": rpc.acc[ME]["lamports"] - spent - (2_039_280 if to is None else 0)}
    dst = to or policy.ata(ME, MEME)
    rpc.post[dst] = {"lamports": 2_039_280, "owner": TOKEN, "data": token_data(MEME, ME if to is None else OTHER, got)}


# ------------------------------------------------------------------ static rules
def test_real_ultra_orders_pass_the_static_rules():
    tables = {k: [Pubkey.from_string(a) for a in v] for k, v in FIX["lookup_tables"].items()}
    for o in FIX["orders"]:
        tx = VersionedTransaction.from_bytes(base64.b64decode(o["transaction"]))
        chk = policy.check_swap_static(tx, Pubkey.from_string(o["taker"]), lambda k: tables[str(k)], 5_000_000)
        assert chk.signer_index == 0


@pytest.mark.parametrize("bad, why", [
    ([transfer(TransferParams(from_pubkey=ME, to_pubkey=OTHER, lamports=1))], "System"),
    ([Instruction(TOKEN, bytes([3]) + struct.pack("<Q", 5), [AccountMeta(policy.ata(ME, MEME), False, True), AccountMeta(OTHER, False, True), AccountMeta(ME, True, False)])], "token instruction 3"),
    ([Instruction(TOKEN, bytes([4]) + struct.pack("<Q", 5), [AccountMeta(policy.ata(ME, MEME), False, True), AccountMeta(OTHER, False, False), AccountMeta(ME, True, False)])], "token instruction 4"),
    ([Instruction(TOKEN, bytes([9]), [AccountMeta(policy.ata(ME, MEME), False, True), AccountMeta(OTHER, False, True), AccountMeta(ME, True, False)])], "close"),
    ([Instruction(policy.MEMO, b"hi", [])], "not one a swap may call"),
    ([Instruction(policy.ATA, bytes([1]), [AccountMeta(ME, True, True), AccountMeta(OTHER, False, True), AccountMeta(OTHER, False, False)])], "another wallet"),
])
def test_static_rules_refuse(bad, why):
    tx = VersionedTransaction.from_bytes(base64.b64decode(swap_tx(bad)))
    with pytest.raises(PolicyError, match=why):
        policy.check_swap_static(tx, ME, lambda k: [], 5_000_000)


def test_priority_fee_cap_and_signer_role():
    tx = VersionedTransaction.from_bytes(base64.b64decode(swap_tx(price_micro=10**9)))
    with pytest.raises(PolicyError, match="priority fee"):
        policy.check_swap_static(tx, ME, lambda k: [], 5_000_000)
    tx = VersionedTransaction.from_bytes(base64.b64decode(swap_tx()))
    with pytest.raises(PolicyError, match="does not sign"):
        policy.check_swap_static(tx, OTHER, lambda k: [], 5_000_000)


# ------------------------------------------------------------------ effects
def snap(lamports, **tok):
    return Snapshot(lamports=lamports, tokens={k: v for k, v in tok.items()})


def test_effects_buy_and_sell():
    a = policy.ata(ME, MEME)
    pre = Snapshot(10**9, {}); post = Snapshot(10**9 - 50_000_000 - 2_039_280 - 5000, {a: (MEME, 700, 2_039_280)})
    assert policy.check_swap_effects(pre, post, in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000, min_out=600, slack_lamports=20_000) == {"sol": -50_005_000, "token": 700}
    with pytest.raises(PolicyError, match="below the minimum"):                           # tokens went elsewhere
        policy.check_swap_effects(pre, Snapshot(post.lamports + 2_039_280, {}), in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000, min_out=600, slack_lamports=20_000)
    with pytest.raises(PolicyError, match="spends"):
        policy.check_swap_effects(pre, Snapshot(post.lamports - 10**8, post.tokens), in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000, min_out=600, slack_lamports=20_000)
    b = Keypair().pubkey(); other_mint = Keypair().pubkey()
    with pytest.raises(PolicyError, match="another holding"):
        policy.check_swap_effects(Snapshot(10**9, {b: (other_mint, 5, 2_039_280)}), Snapshot(post.lamports, {**post.tokens, b: (other_mint, 0, 2_039_280)}),
                                  in_mint=NATIVE_MINT, out_mint=MEME, in_amount=50_000_000, min_out=600, slack_lamports=20_000)
    pre = Snapshot(10**9, {a: (MEME, 700, 2_039_280)})
    post = Snapshot(10**9 + 40_000_000, {a: (MEME, 0, 2_039_280)})
    assert policy.check_swap_effects(pre, post, in_mint=MEME, out_mint=NATIVE_MINT, in_amount=700, min_out=39_000_000, slack_lamports=20_000)["sol"] == 40_000_000
    with pytest.raises(PolicyError, match="sells"):
        policy.check_swap_effects(pre, post, in_mint=MEME, out_mint=NATIVE_MINT, in_amount=500, min_out=39_000_000, slack_lamports=20_000)
    with pytest.raises(PolicyError, match="below the minimum"):
        policy.check_swap_effects(pre, Snapshot(10**9 + 10, post.tokens), in_mint=MEME, out_mint=NATIVE_MINT, in_amount=700, min_out=39_000_000, slack_lamports=20_000)


def test_value_floor():
    with pytest.raises(PolicyError, match="value"):
        policy.check_value("buy", -10**9, 80 * 10**6, 6, 1.0, 150.0, 0.6)              # 1 SOL ($150) for $80 of tokens
    assert policy.check_value("buy", -10**9, 140 * 10**6, 6, 1.0, 150.0, 0.6) == pytest.approx(140 / 150)
    assert policy.check_value("sell", 10**9, 100 * 10**6, 6, None, 150.0, 0.6) is None  # no price: the other checks stand


# ------------------------------------------------------------------ sign_swap end to end (fake RPC)
def test_sign_swap_signs_a_good_buy_and_refuses_diverted_output():
    rpc = FakeRpc(); wallet(rpc); after_buy(rpc)
    s = signer(rpc)
    out = s.sign_swap(swap_tx(), str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)
    tx = VersionedTransaction.from_bytes(base64.b64decode(out["tx"]))
    assert tx.verify_with_results() == [True] and out["simulated"]["token"] == 1_000_000
    rpc = FakeRpc(); wallet(rpc); after_buy(rpc, to=Keypair().pubkey())                   # the route pays another wallet
    with pytest.raises(PolicyError, match="below the minimum"):
        signer(rpc).sign_swap(swap_tx(), str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)


def test_a_multi_hop_buys_account_for_its_intermediate_token_is_the_wallets_not_spent():
    """A route through an intermediate token (SOL -> USDC -> the token) opens the wallet's account for it with an ATA
    instruction: its rent stays the wallet's (their close returns it), so the buy does not overspend (such buys were
    refused 2026-10-23..24). The same rent without the account opened in the transaction, or in an account there that is
    not the wallet's, is spent."""
    usdc = Keypair.from_seed(bytes([15]) * 32).pubkey(); hop = policy.ata(ME, usdc); rent = 1_488_440
    open_hop = Instruction(policy.ATA, bytes([1]), [AccountMeta(ME, True, True), AccountMeta(hop, False, True), AccountMeta(ME, False, False),
                                                    AccountMeta(usdc, False, False), AccountMeta(policy.SYSTEM, False, False), AccountMeta(TOKEN, False, False)])

    def chain(owner):
        rpc = FakeRpc(); wallet(rpc); after_buy(rpc)
        rpc.post[ME] = {**rpc.post[ME], "lamports": rpc.post[ME]["lamports"] - rent}
        rpc.post[hop] = {"lamports": rent, "owner": TOKEN, "data": token_data(usdc, owner, 0)}
        return rpc
    tx = VersionedTransaction.from_bytes(base64.b64decode(swap_tx([open_hop])))
    assert policy.check_swap_static(tx, ME, lambda k: [], 5_000_000).opens == [hop]
    out = signer(chain(ME)).sign_swap(swap_tx([open_hop]), str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)
    assert out["simulated"] == {"sol": -50_005_000, "token": 1_000_000}
    with pytest.raises(PolicyError, match="spends"):
        signer(chain(ME)).sign_swap(swap_tx(), str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)
    with pytest.raises(PolicyError, match="spends"):
        signer(chain(OTHER)).sign_swap(swap_tx([open_hop]), str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)


def test_a_fee_vault_the_route_opens_at_the_buyers_expense_is_not_an_overspend():
    """Pump.fun's AMM opened a fee vault's empty wSOL account inside the route at the buyer's expense (34Ct2K, 2026-11-06:
    1,488,440 lamports to an account of a program address); the signer refused the buy twice as spending more than ordered.
    That rent is allowed; rent into a wallet's account, an account holding tokens, an account that existed, or a third
    vault is not."""
    rent = 1_488_440
    vault_owner = Pubkey.find_program_address([b"creator_vault"], JUPITER_V6)[0]          # off the curve: a program's
    vaults = [Keypair.from_seed(bytes([20 + i]) * 32).pubkey() for i in range(3)]

    def tx(n=1):
        return swap_tx(route_accounts=[AccountMeta(v, False, True) for v in vaults[:n]])

    def chain(n=1, owner=vault_owner, amount=0, existed=False, lamports=rent):
        rpc = FakeRpc(); wallet(rpc); after_buy(rpc)
        rpc.post[ME] = {**rpc.post[ME], "lamports": rpc.post[ME]["lamports"] - n * lamports}
        for v in vaults[:n]:
            rpc.post[v] = {"lamports": lamports, "owner": TOKEN, "data": token_data(NATIVE_MINT, owner, amount)}
            if existed:
                rpc.acc[v] = {"lamports": lamports, "owner": TOKEN, "data": token_data(NATIVE_MINT, owner, amount)}
                rpc.post[v] = {**rpc.post[v], "lamports": 2 * lamports}
        return rpc
    t = VersionedTransaction.from_bytes(base64.b64decode(tx()))
    assert vaults[0] in policy.check_swap_static(t, ME, lambda k: [], 5_000_000).writable
    out = signer(chain()).sign_swap(tx(), str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)
    assert out["vault_rent"] == rent and out["simulated"]["sol"] == -50_005_000 - rent
    assert signer(chain(2)).sign_swap(tx(2), str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)["vault_rent"] == 2 * rent
    for rpc, n in ((chain(owner=OTHER), 1), (chain(amount=5), 1), (chain(existed=True), 1), (chain(3), 3), (chain(lamports=3_000_000), 1)):
        with pytest.raises(PolicyError, match="spends"):                               # a wallet's; tokens; old; a third; more than rent
            signer(rpc).sign_swap(tx(n), str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)


def test_buy_caps():
    rpc = FakeRpc(); wallet(rpc); after_buy(rpc)
    s = signer(rpc, max_buy_lamports=10_000_000)
    with pytest.raises(PolicyError, match="per-trade cap"):
        s.sign_swap(swap_tx(), str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)
    s = signer(rpc, daily_buy_lamports=120_000_000)
    s.sign_swap(swap_tx(), str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)
    s.sign_swap(swap_tx(), str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)
    with pytest.raises(PolicyError, match="daily") as e:
        s.sign_swap(swap_tx(), str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)
    assert e.value.code == "cap"


def test_only_the_served_methods_can_be_called():
    c = client.LocalSigner(signer())
    assert c.call("pubkeys") == {"trading": str(ME)}
    with pytest.raises(PolicyError, match="unknown method"):
        c.call("_built")


def test_local_signer_wraps_rpc_errors_as_signer_unavailable():
    from fly_trader.signer.rpc import RpcError as SignerRpcError

    class _FakeSigner:
        def sign_swap(self, **_kw):
            raise SignerRpcError("getMultipleAccounts: HTTP 403: Forbidden")

        def close_atas(self, **_kw):
            raise PolicyError("refused by policy", code="policy")

    c = client.LocalSigner(_FakeSigner())
    with pytest.raises(client.SignerUnavailable, match="RpcError: getMultipleAccounts: HTTP 403"):
        c.call("sign_swap", tx="x")
    with pytest.raises(PolicyError, match="refused by policy"):
        c.call("close_atas", accounts=["x"])


def test_signer_rpc_scrubs_api_key_on_http_error():
    import httpx
    from fly_trader.chain.cluster_guard import clear_genesis_cache
    from fly_trader.signer.rpc import Rpc, RpcError as SignerRpcError

    clear_genesis_cache()
    rpc = Rpc("https://mainnet.helius-rpc.com/?api-key=super-secret-key-999")
    rpc.http = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(403, text="Forbidden")))
    try:
        with pytest.raises(SignerRpcError) as exc:
            rpc.call("getMultipleAccounts", [])
        msg = str(exc.value)
        assert "403" in msg
        assert "super-secret-key-999" not in msg
        assert "api-key" not in msg
    finally:
        clear_genesis_cache()


def test_signer_rpc_fails_over_on_503_403_and_skips_cooldown_on_429():
    import json
    import httpx
    from fly_trader.chain.cluster_guard import MAINNET_GENESIS_HASH, clear_genesis_cache
    from fly_trader.signer.rpc import Rpc, RpcError as SignerRpcError

    clear_genesis_cache()
    primary = "https://primary-node.example.invalid"
    fb_dead = "https://dead-provider.example.invalid/?api-key=secret-fb-key"
    fb_ok = "https://healthy-fallback.example.invalid"
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        body = json.loads(req.content)
        if not seen or seen[-1] != url:
            seen.append(url)
        if url == primary:
            return httpx.Response(503, json={"jsonrpc": "2.0", "id": body["id"],
                                             "error": {"code": -32005, "data": {"numSlotsBehind": 512},
                                                       "message": "Node is behind by 512 slots"}})
        if url == fb_dead:
            return httpx.Response(403, text="Forbidden")
        if body["method"] == "getGenesisHash":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": MAINNET_GENESIS_HASH})
        if body["method"] == "getAccountInfo":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"],
                                             "error": {"code": -32602, "message": "Invalid param"}})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": 123_456})

    try:
        rpc = Rpc(primary, fallback_urls=(fb_dead, fb_ok), unhealthy_ttl_s=60.0)
        rpc.http = httpx.Client(transport=httpx.MockTransport(handler))
        assert rpc.call("getSlot", []) == 123_456
        assert seen == [primary, fb_dead, fb_ok]

        seen.clear()
        assert rpc.call("getSlot", []) == 123_456
        assert seen == [fb_ok]

        with pytest.raises(SignerRpcError, match="-32602"):
            rpc.call("getAccountInfo", ["bad"])

        pinned = rpc.view(primary)
        with pytest.raises(SignerRpcError) as exc:
            pinned.call("getMultipleAccounts", [])
        assert exc.value.failover is True and "503" in str(exc.value) and "-32005" in str(exc.value)
        assert "secret-fb-key" not in str(exc.value) and primary not in str(exc.value)

        # Transient -32005 upstream HTTP 429 fails over for the call without cooling down primary
        clear_genesis_cache()
        calls = {"p": 0}

        def rl_handler(req: httpx.Request) -> httpx.Response:
            url = str(req.url)
            body = json.loads(req.content)
            if url == primary:
                calls["p"] += 1
                if calls["p"] == 1:
                    return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"],
                                                     "error": {"code": -32005, "message": "upstream HTTP 429"}})
                if body["method"] == "getGenesisHash":
                    return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": MAINNET_GENESIS_HASH})
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": 100})
            if body["method"] == "getGenesisHash":
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": MAINNET_GENESIS_HASH})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": 200})

        sr = Rpc(primary, fallback_urls=(fb_ok,), unhealthy_ttl_s=60.0)
        sr.http = httpx.Client(transport=httpx.MockTransport(rl_handler))
        assert sr.call("getSlot", []) == 200
        assert sr.candidate_urls()[0] == primary
        assert sr.call("getSlot", []) == 100
    finally:
        clear_genesis_cache()


def test_http_rpc_multi_fallback_and_transient_429(monkeypatch):
    import json
    import httpx
    from fly_trader import config
    from fly_trader.chain.cluster_guard import MAINNET_GENESIS_HASH, clear_genesis_cache
    from fly_trader.chain.rpc import HttpSolanaRpc
    from fly_trader.logging_setup import scrub

    clear_genesis_cache()
    primary = "http://127.0.0.1:18899"
    fb_dead = "https://dead-fb.example.invalid/?api-key=secret-1"
    fb_ok = "https://ok-fb.example.invalid"
    seen: list[str] = []
    mode = {"p": "503"}

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        body = json.loads(req.content)
        if not seen or seen[-1] != url:
            seen.append(url)
        if url == primary:
            if mode["p"] == "503":
                return httpx.Response(503, json={"error": {"code": -32005, "message": "Node is behind"}})
            if mode["p"] == "429":
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"],
                                                 "error": {"code": -32005, "message": "upstream HTTP 429"}})
            if body["method"] == "getGenesisHash":
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": MAINNET_GENESIS_HASH})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"],
                                             "result": {"context": {"slot": 1}, "value": 111}})
        if url == fb_dead:
            return httpx.Response(403, text="Forbidden")
        if body["method"] == "getGenesisHash":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": MAINNET_GENESIS_HASH})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"],
                                         "result": {"context": {"slot": 1}, "value": 222}})

    try:
        rpc = HttpSolanaRpc(primary, fallback_urls=(fb_dead, fb_ok), health_ttl_s=60.0)
        rpc._client = httpx.Client(transport=httpx.MockTransport(handler))
        assert rpc.get_balance("Pubkey1111111111111111111111111111111111111") == 222
        assert seen == [primary, fb_dead, fb_ok]

        seen.clear()
        assert rpc.get_balance("Pubkey1111111111111111111111111111111111111") == 222
        assert seen == [fb_ok]

        # Transient upstream 429 on primary does not cool down primary
        clear_genesis_cache()
        rpc2 = HttpSolanaRpc(primary, fallback_urls=(fb_ok,), health_ttl_s=60.0)
        rpc2._client = httpx.Client(transport=httpx.MockTransport(handler))
        mode["p"] = "429"
        assert rpc2.get_balance("Pubkey1111111111111111111111111111111111111") == 222
        mode["p"] = "ok"
        assert rpc2.get_balance("Pubkey1111111111111111111111111111111111111") == 111

        # Comma-separated fallback URLs are secret and individually scrubbed
        monkeypatch.setenv("SIGNER_RPC_FALLBACK_URLS", f"{fb_dead},{fb_ok}")
        monkeypatch.setenv("SOLANA_RPC_FALLBACK_URLS", f"{fb_dead},{fb_ok}")
        snap = config.summary()
        assert "SIGNER_RPC_FALLBACK_URLS" not in snap and "SOLANA_RPC_FALLBACK_URLS" not in snap
        redacted = scrub(f"failed {fb_dead} then {fb_ok}")
        assert fb_dead not in redacted and fb_ok not in redacted
    finally:
        clear_genesis_cache()


def test_sign_swap_fails_over_atomically_on_503_and_not_on_policy_error():
    from fly_trader.signer.rpc import RpcError

    primary = "https://primary.example.invalid"
    fallback = "https://fallback.example.invalid"

    class MultiRpc(FakeRpc):
        def __init__(self, fail_mode="503_pre"):
            super().__init__()
            self.fail_mode = fail_mode
            self.calls = []
            self.unhealthy = set()
            self.healthy = set()

        def candidate_urls(self):
            return [u for u in (primary, fallback) if u not in self.unhealthy] + [u for u in (primary, fallback) if u in self.unhealthy]

        def mark_unhealthy(self, url, cooldown_s=None):
            self.unhealthy.add(url)

        def mark_healthy(self, url):
            self.unhealthy.discard(url)
            self.healthy.add(url)

        def view(self, url):
            parent = self

            class _V:
                def accounts(self, keys, commitment="confirmed"):
                    parent.calls.append((url, "accounts"))
                    if url == primary and parent.fail_mode == "503_pre" and ME in keys:
                        raise RpcError("getMultipleAccounts: HTTP 503: Service Unavailable", failover=True)
                    return parent.accounts(keys, commitment)

                def account(self, key, commitment="confirmed"):
                    parent.calls.append((url, "account"))
                    return parent.account(key, commitment)

                def token_accounts(self, owner, program):
                    parent.calls.append((url, "token_accounts"))
                    return parent.token_accounts(owner, program)

                def simulate(self, tx, addresses):
                    parent.calls.append((url, "simulate"))
                    if url == primary and parent.fail_mode == "sim_err":
                        return {"err": {"InstructionError": [0, "Custom"]}, "logs": ["slippage"], "accounts": []}
                    return parent.simulate(tx, addresses)

            return _V()

    rpc = MultiRpc("503_pre"); wallet(rpc); after_buy(rpc)
    out = signer(rpc).sign_swap(swap_tx(), str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)
    assert out["signature"] and primary in rpc.unhealthy and fallback in rpc.healthy
    fb_methods = [m for u, m in rpc.calls if u == fallback]
    assert "accounts" in fb_methods and "simulate" in fb_methods and "token_accounts" not in fb_methods

    rpc2 = MultiRpc("sim_err"); wallet(rpc2); after_buy(rpc2)
    with pytest.raises(PolicyError, match="fails in simulation"):
        signer(rpc2).sign_swap(swap_tx(), str(NATIVE_MINT), str(MEME), 50_000_000, 900_000)
    assert not any(u == fallback for u, _ in rpc2.calls)
