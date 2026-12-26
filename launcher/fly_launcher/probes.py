"""Live API key and RPC probes for the desktop tray launcher (strictly scrubbed, no secrets logged)."""
from __future__ import annotations

from dataclasses import dataclass

import httpx

from .env_file import scrub_text

_SOL_WSOL = "So11111111111111111111111111111111111111112"
_HELIUS_HTTP = "https://mainnet.helius-rpc.com/"
_JUPITER_TOKENS_BASE = "https://api.jup.ag/tokens/v2"
_RH_HYPERSYNC = "https://robinhood.hypersync.xyz"
_ELY_HYPERSYNC = "https://elysium.hypersync.xyz"
_ELY_DEFAULT_RPC = "https://rpc.montramarkets.xyz"


@dataclass(frozen=True)
class ProbeResult:
    name: str
    ok: bool
    status: str   # "ok" | "error" | "warn"
    message: str


def _make_client(timeout_s: float = 10.0) -> httpx.Client:
    return httpx.Client(timeout=timeout_s, headers={"User-Agent": "fly-trader-launcher/0.1"})


def probe_helius(api_key: str, client: httpx.Client | None = None) -> ProbeResult:
    key = api_key.strip()
    if not key:
        return ProbeResult("helius", False, "error", "HELIUS_API_KEY is empty.")
    owns = client is None
    cli = client or _make_client()
    try:
        r = cli.post(f"{_HELIUS_HTTP}?api-key={key}", json={"jsonrpc": "2.0", "id": 1, "method": "getHealth"})
        if r.status_code == 200 and r.json().get("result") == "ok":
            return ProbeResult("helius", True, "ok", "Helius API key accepted and healthy.")
        if r.status_code in (401, 403):
            return ProbeResult("helius", False, "error", f"Helius rejected the key (HTTP {r.status_code}).")
        return ProbeResult("helius", False, "warn", f"Helius check inconclusive (HTTP {r.status_code}).")
    except Exception as e:
        return ProbeResult("helius", False, "warn", f"Helius unreachable: {scrub_text(type(e).__name__, {'HELIUS_API_KEY': key})}")
    finally:
        if owns:
            cli.close()


def probe_jupiter(api_key: str, client: httpx.Client | None = None) -> ProbeResult:
    key = api_key.strip()
    if not key:
        return ProbeResult("jupiter", False, "error", "JUPITER_API_KEY is empty.")
    owns = client is None
    cli = client or _make_client()
    try:
        r = cli.get(f"{_JUPITER_TOKENS_BASE}/search", params={"query": _SOL_WSOL}, headers={"x-api-key": key})
        if r.status_code == 200:
            return ProbeResult("jupiter", True, "ok", "Jupiter API key accepted.")
        if r.status_code in (401, 403):
            return ProbeResult("jupiter", False, "error", f"Jupiter rejected the key (HTTP {r.status_code}).")
        return ProbeResult("jupiter", False, "warn", f"Jupiter check inconclusive (HTTP {r.status_code}).")
    except Exception as e:
        return ProbeResult("jupiter", False, "warn", f"Jupiter unreachable: {scrub_text(type(e).__name__, {'JUPITER_API_KEY': key})}")
    finally:
        if owns:
            cli.close()


def probe_solana_rpc(url: str, label: str = "SIGNER_RPC_URL", client: httpx.Client | None = None) -> ProbeResult:
    target = url.strip()
    if not target:
        return ProbeResult("signer_rpc", False, "warn", f"{label} is empty.")
    owns = client is None
    cli = client or _make_client()
    try:
        r = cli.post(target, json={"jsonrpc": "2.0", "id": 1, "method": "getHealth"})
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if r.status_code == 200 and isinstance(body, dict) and "error" not in body:
            return ProbeResult("signer_rpc", True, "ok", f"{label} healthy.")
        if r.status_code in (401, 403):
            return ProbeResult("signer_rpc", False, "error", f"{label} refused auth (HTTP {r.status_code}).")
        return ProbeResult("signer_rpc", False, "warn", f"{label} check inconclusive (HTTP {r.status_code}).")
    except Exception as e:
        return ProbeResult("signer_rpc", False, "warn", f"{label} unreachable: {scrub_text(type(e).__name__, {'SIGNER_RPC_URL': target})}")
    finally:
        if owns:
            cli.close()


def probe_envio(token: str, hypersync_url: str = _RH_HYPERSYNC, client: httpx.Client | None = None) -> ProbeResult:
    tok = token.strip()
    if not tok:
        return ProbeResult("envio", False, "error", "ENVIO_API_TOKEN is empty.")
    owns = client is None
    cli = client or _make_client()
    try:
        r = cli.get(hypersync_url.rstrip("/") + "/height", headers={"Authorization": f"Bearer {tok}"})
        if r.status_code == 200:
            return ProbeResult("envio", True, "ok", "Envio HyperSync token accepted.")
        if r.status_code in (401, 403):
            return ProbeResult("envio", False, "error", f"Envio rejected the token (HTTP {r.status_code}).")
        return ProbeResult("envio", False, "warn", f"Envio check inconclusive (HTTP {r.status_code}).")
    except Exception as e:
        return ProbeResult("envio", False, "warn", f"Envio unreachable: {scrub_text(type(e).__name__, {'ENVIO_API_TOKEN': tok})}")
    finally:
        if owns:
            cli.close()


def probe_evm_rpc(url: str, expected_chain_id: int, label: str, secret_val: str = "", client: httpx.Client | None = None) -> ProbeResult:
    target = url.strip()
    if not target:
        return ProbeResult(label.lower(), False, "warn", f"{label} is empty.")
    owns = client is None
    cli = client or _make_client()
    try:
        r = cli.post(target, json={"jsonrpc": "2.0", "id": 1, "method": "eth_chainId", "params": []})
        if r.status_code == 200:
            res = r.json().get("result")
            if isinstance(res, str):
                got = int(res, 16)
                if got == expected_chain_id:
                    return ProbeResult(label.lower(), True, "ok", f"{label} reachable (chain {got}).")
                return ProbeResult(label.lower(), False, "error", f"{label} chain mismatch: got {got}, expected {expected_chain_id}.")
            return ProbeResult(label.lower(), False, "warn", f"{label} returned unexpected eth_chainId payload.")
        if r.status_code in (401, 403):
            return ProbeResult(label.lower(), False, "error", f"{label} refused auth (HTTP {r.status_code}).")
        return ProbeResult(label.lower(), False, "warn", f"{label} check inconclusive (HTTP {r.status_code}).")
    except Exception as e:
        return ProbeResult(label.lower(), False, "warn", f"{label} unreachable: {scrub_text(type(e).__name__, {'K': secret_val or target})}")
    finally:
        if owns:
            cli.close()


def probe_alchemy_rh(api_key: str, testnet: bool = False, client: httpx.Client | None = None) -> ProbeResult:
    key = api_key.strip()
    if not key:
        return ProbeResult("alchemy_rh", False, "warn", "ALCHEMY_API_KEY is empty.")
    host = "robinhood-testnet.g.alchemy.com" if testnet else "robinhood-mainnet.g.alchemy.com"
    expected = 46630 if testnet else 4663
    return probe_evm_rpc(f"https://{host}/v2/{key}", expected, "Alchemy RH", secret_val=key, client=client)


def probe_quicknode_rh(url: str, api_key: str = "", testnet: bool = False, client: httpx.Client | None = None) -> ProbeResult:
    u = url.strip()
    k = api_key.strip()
    full = u if (not k or k in u) else (u.rstrip("/") + "/" + k)
    expected = 46630 if testnet else 4663
    return probe_evm_rpc(full, expected, "QuickNode RH", secret_val=k or u, client=client)


def probe_elysium_rpc(url: str = _ELY_DEFAULT_RPC, expected_chain_id: int = 99901, client: httpx.Client | None = None) -> ProbeResult:
    return probe_evm_rpc(url or _ELY_DEFAULT_RPC, expected_chain_id, "Elysium RPC", client=client)


def probe_all(values: dict[str, str]) -> list[ProbeResult]:
    """Run all configured provider probes in one shared HTTP client."""
    out: list[ProbeResult] = []
    with _make_client() as cli:
        out.append(probe_helius(values.get("HELIUS_API_KEY", ""), cli))
        out.append(probe_jupiter(values.get("JUPITER_API_KEY", ""), cli))
        if (values.get("SIGNER_RPC_URL") or "").strip():
            out.append(probe_solana_rpc(values["SIGNER_RPC_URL"], "SIGNER_RPC_URL", cli))
        rh_on = values.get("RH_ENABLED", "0").strip().lower() in ("1", "true", "yes", "on")
        ely_on = values.get("ELY_ENABLED", "0").strip().lower() in ("1", "true", "yes", "on")
        if (rh_on or ely_on) and (values.get("ENVIO_API_TOKEN") or "").strip():
            hs = values.get("RH_HYPERSYNC_URL") or (_RH_HYPERSYNC if rh_on else _ELY_HYPERSYNC)
            out.append(probe_envio(values["ENVIO_API_TOKEN"], hs, cli))
        testnet = values.get("RH_TESTNET", "0").strip().lower() in ("1", "true", "yes", "on")
        if rh_on and (values.get("ALCHEMY_API_KEY") or "").strip():
            out.append(probe_alchemy_rh(values["ALCHEMY_API_KEY"], testnet=testnet, client=cli))
        if rh_on and (values.get("QUICKNODE_RH_API_URL") or "").strip():
            out.append(probe_quicknode_rh(values["QUICKNODE_RH_API_URL"], values.get("QUICKNODE_RH_API_KEY", ""), testnet=testnet, client=cli))
        if ely_on:
            ely_url = (values.get("ELY_RPC_URL_TX") or values.get("ELY_RPC_URL") or _ELY_DEFAULT_RPC).strip()
            try:
                ely_cid = int(values.get("ELY_CHAIN_ID") or 99901)
            except ValueError:
                ely_cid = 99901
            out.append(probe_elysium_rpc(ely_url, expected_chain_id=ely_cid, client=cli))
    return out
