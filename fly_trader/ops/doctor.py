"""Installation diagnostics and open-position restart-safety checks (``fly-trader doctor`` and
``fly-trader check-restart-safety``).

Never prints or returns secret values (API keys, private keys, tokens, or authenticated RPC URLs).
Every network probe uses short timeouts and scrubs exception text before reporting.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from .. import config, markets
from . import autoupdate

_B58_SECRET_RE = re.compile(r"\b[1-9A-HJ-NP-Za-km-z]{87,88}\b")
_HEX_SECRET_RE = re.compile(r"\b(?:0x)?[0-9a-fA-F]{64}\b")
_QS_SECRET_RE = re.compile(r"([?&](?:api[-_]?key|token|auth|key)=)[^&\s\"']+", re.IGNORECASE)
_KV_SECRET_RE = re.compile(r"(\b(?:password|passwd|pwd|secret|token|api[-_]?key)\s*[:=]\s*['\"]?)[^\s,'\";&]+", re.IGNORECASE)
_BEARER_RE = re.compile(r"(bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)
_HEADER_SECRET_RE = re.compile(r"(['\"]?x-api-key['\"]?\s*[:=]\s*['\"]?)[^'\",\s}]+", re.IGNORECASE)
_URL_PASS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://[^:/\s]+:)[^@\s]+(@)")
_KEY_NAME_RE = re.compile(r"(SECRET|TOKEN|PRIVATE_KEY|PASSWORD|API_KEY)", re.IGNORECASE)
_NUMERIC_TEXT_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?$")
_EMPTY_WALLET_KEYS = ("BOT_PRIVATE_KEY", "RH_BOT_PRIVATE_KEY", "ELY_BOT_PRIVATE_KEY")
_SOL_WSOL = "So11111111111111111111111111111111111111112"


def scrub_secrets(text: str, env_map: dict[str, str] | None = None) -> str:
    """Remove secret env values, private keys, bearer tokens, and URL credentials from text."""
    out = str(text or "")
    out = _URL_PASS_RE.sub(r"\1<redacted>\2", out)
    out = _QS_SECRET_RE.sub(r"\1<redacted>", out)
    out = _KV_SECRET_RE.sub(r"\1<redacted>", out)
    out = _BEARER_RE.sub(r"\1<redacted>", out)
    out = _HEADER_SECRET_RE.sub(r"\1<redacted>", out)
    out = _B58_SECRET_RE.sub("<redacted-secret>", out)
    out = _HEX_SECRET_RE.sub("<redacted-hex>", out)
    secrets: set[str] = set()
    for name in config.SECRET_ENV_NAMES:
        val = (env_map or {}).get(name) if env_map is not None else config.env_str(name)
        if not val:
            val = os.environ.get(name, "")
        if val:
            parts = [p.strip() for p in val.split(",")] if name.endswith("_URLS") else [val.strip()]
            for p in parts:
                if len(p) >= 8:
                    secrets.add(p)
    for k, v in (env_map or {}).items():
        if _KEY_NAME_RE.search(k) and v and len(v.strip()) >= 8:
            secrets.add(v.strip())
    for s in sorted(secrets, key=len, reverse=True):
        out = out.replace(s, "<redacted>")
    return out


def parse_env_file(path: Path) -> tuple[dict[str, str], list[str], dict]:
    """Parse a .env file without mutating ``os.environ``.

    Returns ``(values, warnings, meta)`` where ``values`` keeps bare Docker Compose semantics,
    ``warnings`` flags CRLF, inline comments, and empty wallet key lines, and ``meta`` records
    non-secret file metadata.
    """
    warnings: list[str] = []
    meta = {"exists": False, "crlf": False, "mode": None, "empty_wallet_keys": [], "inline_comment_keys": []}
    if not path.is_file():
        return {}, [f".env file not found at {path}"], meta
    meta["exists"] = True
    raw = path.read_bytes()
    if b"\r\n" in raw:
        meta["crlf"] = True
        warnings.append(".env contains Windows CRLF line endings; rewrite with LF endings.")
    if os.name == "posix":
        mode = stat.S_IMODE(path.stat().st_mode)
        meta["mode"] = oct(mode)
        if mode & 0o077:
            warnings.append(f".env permissions are {oct(mode)}; recommend 0600 (chmod 600 .env).")
    values: dict[str, str] = {}
    for lineno, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("export "):
            s = s[7:].lstrip()
        if "=" not in s:
            warnings.append(f"Line {lineno}: missing '='")
            continue
        k, v = s.split("=", 1)
        key = k.strip()
        val = v.strip()
        if not key:
            continue
        if val and val[0] not in ("'", '"') and " #" in val:
            meta["inline_comment_keys"].append(key)
            warnings.append(f"{key} has an inline '# comment' (Docker Compose includes comments as part of the value).")
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key in _EMPTY_WALLET_KEYS and val == "":
            meta["empty_wallet_keys"].append(key)
            warnings.append(f"{key}= is present and empty; remove that line before running wallet new.")
        values[key] = val
    return values, warnings, meta


def _truthy(val: str | None, default: bool = False) -> bool:
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _flt(val: str | None, default: float) -> float:
    try:
        return float(val) if val is not None and val.strip() != "" else default
    except ValueError:
        return default


def _item(name: str, status: str, message: str, **detail) -> dict:
    out = {"name": name, "status": status, "message": message}
    if detail:
        out["detail"] = detail
    return out


def check_env_items(env_path: Path) -> tuple[dict[str, str], list[dict]]:
    values, warnings, meta = parse_env_file(env_path)
    items: list[dict] = []
    if not meta["exists"]:
        items.append(_item("env_file", "error", f".env missing at {env_path}"))
        return values, items
    if warnings:
        items.append(_item("env_file", "warn", "; ".join(warnings), mode=meta["mode"], crlf=meta["crlf"]))
    else:
        items.append(_item("env_file", "ok", ".env parsed cleanly (LF, restricted mode, no empty key lines)", mode=meta["mode"]))

    for req_key in ("HELIUS_API_KEY", "JUPITER_API_KEY"):
        if values.get(req_key):
            items.append(_item(f"env:{req_key}", "ok", f"{req_key} is set"))
        else:
            items.append(_item(f"env:{req_key}", "error", f"{req_key} is missing"))

    pub = (values.get("CONSOLE_PUBLISH") or "127.0.0.1").strip()
    allowed = (values.get("CONSOLE_ALLOWED_HOSTS") or "").strip()
    if pub not in ("127.0.0.1", "localhost", "::1") and not allowed:
        items.append(_item("console_network", "warn", f"CONSOLE_PUBLISH={pub} exposes the dashboard without CONSOLE_ALLOWED_HOSTS set (only use on trusted LAN)."))
    elif pub not in ("127.0.0.1", "localhost", "::1"):
        items.append(_item("console_network", "warn", f"CONSOLE_PUBLISH={pub} exposes the loginless dashboard to your network (allowed hosts: {allowed})."))
    else:
        items.append(_item("console_network", "ok", "Dashboard bound to loopback (127.0.0.1)."))

    rh_on = _truthy(values.get("RH_ENABLED"), False)
    ely_on = _truthy(values.get("ELY_ENABLED"), False)
    if (rh_on or ely_on) and not values.get("ENVIO_API_TOKEN"):
        items.append(_item("env:ENVIO_API_TOKEN", "warn", "RH or Elysium is enabled without ENVIO_API_TOKEN; public RPC backfills are very slow."))
    elif rh_on or ely_on:
        items.append(_item("env:ENVIO_API_TOKEN", "ok", "ENVIO_API_TOKEN is set"))

    if values.get("RH_BOT_PRIVATE_KEY") and not values.get("RH_BOT_ADDRESS"):
        items.append(_item("env:RH_BOT_ADDRESS", "error", "RH_BOT_PRIVATE_KEY is set without matching RH_BOT_ADDRESS."))
    if values.get("ELY_BOT_PRIVATE_KEY") and not values.get("ELY_BOT_ADDRESS"):
        items.append(_item("env:ELY_BOT_ADDRESS", "error", "ELY_BOT_PRIVATE_KEY is set without matching ELY_BOT_ADDRESS."))
    if _truthy(values.get("HL_LIVE_ENABLED"), False) and (not values.get("HL_WALLET_ADDRESS") or not values.get("HL_PRIVATE_KEY")):
        items.append(_item("env:HL_LIVE", "warn", "HL_LIVE_ENABLED=1 requires HL_WALLET_ADDRESS and a delegated API/agent HL_PRIVATE_KEY."))
    return values, items


def effective_modes(env_map: dict[str, str]) -> dict[str, dict]:
    """Summarize paper vs live-when-funded status per chain without exposing secret values."""
    sol_missing = []
    cluster = (env_map.get("SOLANA_CLUSTER") or config.SOLANA_CLUSTER or "mainnet-beta").strip()
    sol_live = _truthy(env_map.get("LIVE_ENABLED"), True)
    sol_handover = _truthy(env_map.get("LIVE_WITHOUT_HANDOVER"), True)
    if cluster != "mainnet-beta":
        sol_missing.append("SOLANA_CLUSTER=mainnet-beta")
    if not sol_live:
        sol_missing.append("LIVE_ENABLED=1")
    if _flt(env_map.get("CAPITAL_SOL"), config.CAPITAL_SOL) <= 0:
        sol_missing.append("CAPITAL_SOL")
    if _flt(env_map.get("MAX_POSITION_SOL"), config.MAX_POSITION_SOL) <= 0:
        sol_missing.append("MAX_POSITION_SOL")
    if _flt(env_map.get("GAS_RESERVE_SOL"), config.GAS_RESERVE_SOL) <= 0:
        sol_missing.append("GAS_RESERVE_SOL")
    if not env_map.get("BOT_PRIVATE_KEY") and not env_map.get("BOT_PRIVATE_KEY_FILE"):
        sol_missing.append("BOT_PRIVATE_KEY")
    if not env_map.get("HELIUS_API_KEY"):
        sol_missing.append("HELIUS_API_KEY")
    if not env_map.get("JUPITER_API_KEY"):
        sol_missing.append("JUPITER_API_KEY")

    rh_on = _truthy(env_map.get("RH_ENABLED"), False)
    rh_live = _truthy(env_map.get("RH_LIVE_ENABLED"), True)
    rh_missing = []
    if rh_on:
        if not rh_live:
            rh_missing.append("RH_LIVE_ENABLED=1")
        if not env_map.get("RH_BOT_PRIVATE_KEY"):
            rh_missing.append("RH_BOT_PRIVATE_KEY")
        if not env_map.get("RH_BOT_ADDRESS"):
            rh_missing.append("RH_BOT_ADDRESS")

    ely_on = _truthy(env_map.get("ELY_ENABLED"), False)
    ely_live = _truthy(env_map.get("ELY_LIVE_ENABLED"), True)
    ely_missing = []
    if ely_on:
        if not ely_live:
            ely_missing.append("ELY_LIVE_ENABLED=1")
        if not env_map.get("ELY_BOT_PRIVATE_KEY"):
            ely_missing.append("ELY_BOT_PRIVATE_KEY")
        if not env_map.get("ELY_BOT_ADDRESS"):
            ely_missing.append("ELY_BOT_ADDRESS")

    hl_on = _truthy(env_map.get("HL_ENABLED") or env_map.get("PERPS_ENABLED"), False)
    hl_live = _truthy(env_map.get("HL_LIVE_ENABLED") or env_map.get("PERPS_LIVE_ENABLED"), False)
    hl_missing = []
    if hl_on and hl_live:
        if not (env_map.get("HL_WALLET_ADDRESS") or env_map.get("HYPERLIQUID_WALLET_ADDRESS")):
            hl_missing.append("HL_WALLET_ADDRESS")
        if not (env_map.get("HL_PRIVATE_KEY") or env_map.get("HYPERLIQUID_PRIVATE_KEY")):
            hl_missing.append("HL_PRIVATE_KEY")

    def _mode(enabled: bool, live_flag: bool, missing: list[str], wait_handover: bool = False) -> str:
        if not enabled:
            return "disabled"
        if not live_flag:
            return "paper_only"
        if missing:
            return "paper_until_configured"
        if wait_handover:
            return "paper_until_handover"
        return "live_when_funded"

    return {
        "sol": {"enabled": True, "mode": _mode(True, sol_live, sol_missing, not sol_handover), "missing": sol_missing,
                "live_without_handover": sol_handover},
        "rh": {"enabled": rh_on, "mode": _mode(rh_on, rh_live, rh_missing), "missing": rh_missing},
        "ely": {"enabled": ely_on, "mode": _mode(ely_on, ely_live, ely_missing), "missing": ely_missing},
        "hl": {"enabled": hl_on, "mode": _mode(hl_on, hl_live, hl_missing), "missing": hl_missing},
    }


def _http_json(url: str, method: str = "GET", headers: dict[str, str] | None = None, body: dict | None = None, timeout_s: float = 10.0) -> tuple[int, dict | list | None, str | None]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"User-Agent": "fly-trader-doctor/1"}
    if body is not None:
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            raw = r.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw) if raw.strip() else None
            except ValueError:
                parsed = None
            return int(r.status), parsed, None
    except urllib.error.HTTPError as e:
        return int(e.code), None, f"HTTP {e.code}"
    except Exception as e:
        return 0, None, type(e).__name__


def probe_providers(env_map: dict[str, str], timeout_s: float = 10.0) -> list[dict]:
    items: list[dict] = []
    helius = (env_map.get("HELIUS_API_KEY") or "").strip()
    if helius:
        code, data, err = _http_json(
            f"{config.HELIUS_HTTP}?api-key={helius}", method="POST",
            body={"jsonrpc": "2.0", "id": 1, "method": "getHealth"}, timeout_s=timeout_s,
        )
        if code == 200 and isinstance(data, dict) and data.get("result") == "ok":
            items.append(_item("probe:helius", "ok", "Helius RPC reachable and healthy"))
        elif code in (401, 403):
            items.append(_item("probe:helius", "error", f"Helius API key refused (HTTP {code})"))
        else:
            items.append(_item("probe:helius", "warn", f"Helius probe inconclusive ({scrub_secrets(err or f'HTTP {code}', env_map)})"))

    jup = (env_map.get("JUPITER_API_KEY") or "").strip()
    if jup:
        code, _, err = _http_json(
            f"{config.JUPITER_TOKENS_BASE}/search?query={_SOL_WSOL}",
            headers={"x-api-key": jup}, timeout_s=timeout_s,
        )
        if code == 200:
            items.append(_item("probe:jupiter", "ok", "Jupiter API key accepted"))
        elif code in (401, 403):
            items.append(_item("probe:jupiter", "error", f"Jupiter API key refused (HTTP {code})"))
        else:
            items.append(_item("probe:jupiter", "warn", f"Jupiter probe inconclusive ({scrub_secrets(err or f'HTTP {code}', env_map)})"))

    signer_rpc = (env_map.get("SIGNER_RPC_URL") or "").strip()
    if signer_rpc:
        code, data, err = _http_json(
            signer_rpc, method="POST",
            body={"jsonrpc": "2.0", "id": 1, "method": "getHealth"}, timeout_s=timeout_s,
        )
        if code == 200 and isinstance(data, dict) and "error" not in data:
            items.append(_item("probe:signer_rpc", "ok", "SIGNER_RPC_URL reachable"))
        elif code in (401, 403):
            items.append(_item("probe:signer_rpc", "error", f"SIGNER_RPC_URL refused auth (HTTP {code})"))
        else:
            items.append(_item("probe:signer_rpc", "warn", f"SIGNER_RPC_URL probe inconclusive ({scrub_secrets(err or f'HTTP {code}', env_map)})"))

    envio = (env_map.get("ENVIO_API_TOKEN") or "").strip()
    rh_on = _truthy(env_map.get("RH_ENABLED"), False)
    ely_on = _truthy(env_map.get("ELY_ENABLED"), False)
    if envio and (rh_on or ely_on):
        hs_url = (env_map.get("RH_HYPERSYNC_URL") or config.RH_HYPERSYNC_URL) if rh_on else (env_map.get("ELY_HYPERSYNC_URL") or config.ELY_HYPERSYNC_URL)
        code, _, err = _http_json(hs_url.rstrip("/") + "/height", headers={"Authorization": f"Bearer {envio}"}, timeout_s=timeout_s)
        if code == 200:
            items.append(_item("probe:envio", "ok", "Envio HyperSync token accepted"))
        elif code in (401, 403):
            items.append(_item("probe:envio", "error", f"Envio HyperSync token refused (HTTP {code})"))
        else:
            items.append(_item("probe:envio", "warn", f"Envio HyperSync probe inconclusive ({scrub_secrets(err or f'HTTP {code}', env_map)})"))

    rh_expected = 46630 if _truthy(env_map.get("RH_TESTNET"), False) else int(env_map.get("RH_CHAIN_ID") or config.RH_CHAIN_ID)
    alchemy = (env_map.get("ALCHEMY_API_KEY") or "").strip()
    if alchemy and rh_on:
        url = f"https://robinhood-testnet.g.alchemy.com/v2/{alchemy}" if rh_expected == 46630 else f"https://robinhood-mainnet.g.alchemy.com/v2/{alchemy}"
        items.append(_probe_evm_chain("probe:alchemy_rh", "Alchemy RH RPC", url, rh_expected, env_map, timeout_s))

    qn_url = (env_map.get("QUICKNODE_RH_API_URL") or "").strip()
    qn_key = (env_map.get("QUICKNODE_RH_API_KEY") or "").strip()
    if qn_url and rh_on:
        full = qn_url if (not qn_key or qn_key in qn_url) else (qn_url.rstrip("/") + "/" + qn_key)
        items.append(_probe_evm_chain("probe:quicknode_rh", "QuickNode RH RPC", full, rh_expected, env_map, timeout_s))

    if ely_on:
        ely_expected = int(env_map.get("ELY_CHAIN_ID") or config.ELY_CHAIN_ID)
        ely_url = (env_map.get("ELY_RPC_URL_TX") or env_map.get("ELY_RPC_URL") or config.ELY_RPC_URL or "").strip()
        if ely_url:
            items.append(_probe_evm_chain("probe:ely_rpc", "Elysium RPC", ely_url, ely_expected, env_map, timeout_s))
    return items


def _probe_evm_chain(name: str, label: str, url: str, expected_id: int, env_map: dict[str, str], timeout_s: float) -> dict:
    code, data, err = _http_json(
        url, method="POST",
        body={"jsonrpc": "2.0", "id": 1, "method": "eth_chainId", "params": []}, timeout_s=timeout_s,
    )
    if code == 200 and isinstance(data, dict) and isinstance(data.get("result"), str):
        try:
            got_id = int(data["result"], 16)
        except ValueError:
            return _item(name, "warn", f"{label} returned invalid chain id")
        if got_id == expected_id:
            return _item(name, "ok", f"{label} reachable (chain {got_id})")
        return _item(name, "error", f"{label} chain mismatch: got {got_id}, expected {expected_id}")
    if code in (401, 403):
        return _item(name, "error", f"{label} refused auth (HTTP {code})")
    return _item(name, "warn", f"{label} probe inconclusive ({scrub_secrets(err or f'HTTP {code}', env_map)})")


def _ram_gb() -> tuple[float | None, float | None]:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        vals: dict[str, int] = {}
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    vals[parts[0].rstrip(":")] = int(parts[1])
            tot = vals.get("MemTotal")
            avail = vals.get("MemAvailable")
            return (round(tot / (1024 * 1024), 2) if tot else None, round(avail / (1024 * 1024), 2) if avail else None)
        except OSError:
            pass
    if sys.platform == "darwin":
        try:
            r = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5)
            if r.returncode == 0 and r.stdout.strip().isdigit():
                return round(int(r.stdout.strip()) / (1024 ** 3), 2), None
        except Exception:
            pass
    return None, None


def check_system(env_map: dict[str, str], root: Path | None = None) -> list[dict]:
    base = Path(root) if root is not None else config.REPO_ROOT
    items: list[dict] = []
    items.append(_item("python", "ok", f"Python {platform.python_version()} ({platform.machine()})", cpus=os.cpu_count() or 1))
    total_gb, avail_gb = _ram_gb()
    if total_gb is not None:
        st = "warn" if total_gb < 12 else "ok"
        msg = f"{total_gb:.1f} GB RAM total" + (f" ({avail_gb:.1f} GB available)" if avail_gb is not None else "")
        if total_gb < 12:
            msg += " — 16 GB+ recommended."
        items.append(_item("memory", st, msg, total_gb=total_gb, available_gb=avail_gb))
    target = config.DATA_DIR if config.DATA_DIR.exists() else base
    try:
        usage = shutil.disk_usage(target)
        free_gb = round(usage.free / (1024 ** 3), 2)
        rh_on = _truthy(env_map.get("RH_ENABLED"), False)
        need = 35.0 if rh_on else 5.0
        st = "error" if free_gb < 2.0 else ("warn" if free_gb < need else "ok")
        msg = f"{free_gb:.1f} GB free at {target}"
        if st != "ok":
            msg += f" (recommend >= {need:.0f} GB{' with RH enabled' if rh_on else ''})."
        items.append(_item("disk", st, msg, free_gb=free_gb))
    except OSError as e:
        items.append(_item("disk", "warn", f"Could not inspect disk space: {type(e).__name__}"))
    return items


def check_models_and_data(root: Path | None = None, verify_hash: bool = True) -> list[dict]:
    base = Path(root) if root is not None else config.REPO_ROOT
    items: list[dict] = []
    signers = base / "release" / "allowed_signers"
    if signers.is_file():
        keys = [l for l in signers.read_text(encoding="utf-8").splitlines() if l.strip() and not l.lstrip().startswith("#")]
        if keys:
            items.append(_item("release_signers", "ok", f"{len(keys)} trusted release signing key(s) present"))
        else:
            items.append(_item("release_signers", "warn", "release/allowed_signers has no active keys; auto-updates will refuse all releases."))
    else:
        items.append(_item("release_signers", "warn", "release/allowed_signers missing; auto-updates disabled."))

    seed = base / "seed" / "release_seed.json"
    items.append(_item("release_seed", "ok" if seed.is_file() else "warn", "seed/release_seed.json present" if seed.is_file() else "seed/release_seed.json missing"))

    t_name_file = base / "models" / "wallet_skill" / "TABLE"
    t_sha_file = base / "models" / "wallet_skill" / "TABLE.sha256"
    if t_name_file.is_file() and t_sha_file.is_file():
        t_name = t_name_file.read_text(encoding="utf-8").strip()
        want_sha = t_sha_file.read_text(encoding="utf-8").strip().split()[0]
        table_path = config.DATA_DIR / "corpus" / "wallet_skill" / t_name
        if not table_path.is_file():
            items.append(_item("wallet_skill_table", "warn", f"Wallet-skill table {t_name} not yet downloaded at {table_path}"))
        elif not verify_hash:
            items.append(_item("wallet_skill_table", "ok", f"Wallet-skill table {t_name} present (hash check skipped)"))
        else:
            h = hashlib.sha256()
            with table_path.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            got_sha = h.hexdigest()
            if got_sha == want_sha:
                items.append(_item("wallet_skill_table", "ok", f"Wallet-skill table {t_name} matches pinned SHA-256"))
            else:
                items.append(_item("wallet_skill_table", "error", f"Wallet-skill table {t_name} SHA-256 mismatch!"))
    else:
        items.append(_item("wallet_skill_table", "warn", "models/wallet_skill/TABLE or TABLE.sha256 missing"))
    return items


def _table_exists(conn, name: str) -> bool:
    row = conn.execute("SELECT to_regclass(%s) AS r", (f"public.{name}",)).fetchone()
    if isinstance(row, dict):
        return row.get("r") is not None
    return bool(row and row[0] is not None)


def _row_to_dict(cur, row) -> dict:
    if isinstance(row, dict):
        return row
    cols = [d.name if hasattr(d, "name") else d[0] for d in cur.description]
    return dict(zip(cols, row))


_INFLIGHT_QUERIES = (
    ("orders", "SELECT count(*) AS n FROM orders WHERE book = 'live' AND status IN ('ordered', 'executed') AND ts > now() - interval '10 minutes'", "sol_live_orders"),
    ("rh_intents", "SELECT count(*) AS n FROM rh_intents WHERE state NOT IN ('done', 'failed', 'aborted')", "rh_open_intents"),
    ("rh_txs", "SELECT count(*) AS n FROM rh_txs WHERE status IN ('signed', 'sent') AND applied_at IS NULL", "rh_pending_txs"),
    ("ely_intents", "SELECT count(*) AS n FROM ely_intents WHERE state NOT IN ('done', 'failed', 'aborted')", "ely_open_intents"),
    ("ely_txs", "SELECT count(*) AS n FROM ely_txs WHERE status IN ('signed', 'sent') AND applied_at IS NULL", "ely_pending_txs"),
    ("hl_order_intents", "SELECT count(*) AS n FROM hl_order_intents WHERE state IN ('pending', 'sent', 'acked', 'unknown')", "hl_open_intents"),
)


def _live_books() -> set[str]:
    return {m.live_book for m in markets.MARKETS.values()} | {"live_hl_v2"}


def _collect_inflight(conn) -> list[dict]:
    found: list[dict] = []
    for tbl, sql, label in _INFLIGHT_QUERIES:
        if not _table_exists(conn, tbl):
            continue
        cur = conn.execute(sql)
        r = _row_to_dict(cur, cur.fetchone())
        n = int(r.get("n") or 0)
        if n > 0:
            found.append({"kind": label, "table": tbl, "count": n})
    return found


def live_money_status(conn=None) -> dict:
    """Return whether all live money books across every chain are completely flat (fail-closed on DB error).

    Unlike ``check_restart_safety(window_min=60)``, ANY open live position blocks (regardless of time to exit),
    plus any in-flight live order, intent, or pending transaction.
    """
    live_books = sorted(_live_books())
    out: dict = {
        "flat": False,
        "unknown_state": False,
        "open_live": 0,
        "open_by_book": {},
        "in_flight": [],
        "reason": "",
        "error": None,
    }

    def _run_on(c) -> None:
        for tbl in ("positions", "hl_positions"):
            if not _table_exists(c, tbl):
                continue
            cur = c.execute(
                f"SELECT book, count(*) AS n FROM {tbl} WHERE status = 'open' AND book = ANY(%s) GROUP BY book",
                (live_books,),
            )
            for raw in cur.fetchall():
                r = _row_to_dict(cur, raw)
                n = int(r.get("n") or 0)
                if n > 0:
                    b = str(r.get("book") or "")
                    out["open_by_book"][b] = out["open_by_book"].get(b, 0) + n
                    out["open_live"] += n
        out["in_flight"] = _collect_inflight(c)

    try:
        if conn is not None:
            _run_on(conn)
        else:
            from ..db.connection import transaction
            with transaction() as c:
                _run_on(c)
    except Exception as e:
        err = f"{type(e).__name__}: {scrub_secrets(str(e))[:200]}"
        out["unknown_state"] = True
        out["error"] = err
        out["reason"] = f"cannot verify live positions ({err})"
        return out

    reasons: list[str] = []
    if out["open_by_book"]:
        parts = ", ".join(f"{b} ({n})" for b, n in sorted(out["open_by_book"].items()))
        reasons.append(f"open live positions: {parts}")
    if out["in_flight"]:
        parts = ", ".join(f"{x['kind']} ({x['count']})" for x in out["in_flight"])
        reasons.append(f"in-flight live orders: {parts}")
    out["flat"] = not reasons
    out["reason"] = "; ".join(reasons) if reasons else "no open live money positions or in-flight live orders"
    return out


def check_restart_safety(window_min: int = 60, conn=None, now: datetime | None = None) -> dict:
    """Inspect ALL open positions and in-flight orders/intents across all chains.

    Marks ``safe=False`` whenever ANY live open position is within ``window_min`` minutes of
    scheduled exit (including overdue positions), has a missing/invalid exit timestamp, or has
    an in-flight order/intent/tx — or when the database cannot be checked.
    """
    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    live_books = _live_books()
    out = {
        "safe": False,
        "all_safe": False,
        "unknown_state": False,
        "window_min": int(window_min),
        "checked_at": ref_now.isoformat(timespec="seconds"),
        "unsafe_live": [],
        "paper_within_window": [],
        "in_flight": [],
        "safe_live_open": 0,
        "safe_paper_open": 0,
        "error": None,
    }

    def _run_on(c) -> None:
        if _table_exists(c, "positions"):
            has_decisions = _table_exists(c, "decisions")
            if has_decisions:
                sql = (
                    "SELECT p.id, p.book, p.mint, p.opened_at, p.hold_s, d.detail->>'hold_s' AS decision_hold_s "
                    "FROM positions p LEFT JOIN decisions d ON d.id = p.entry_decision_id "
                    "WHERE p.status = 'open'"
                )
            else:
                sql = "SELECT p.id, p.book, p.mint, p.opened_at, p.hold_s, NULL::text AS decision_hold_s FROM positions p WHERE p.status = 'open'"
            cur = c.execute(sql)
            for raw in cur.fetchall():
                r = _row_to_dict(cur, raw)
                book = str(r.get("book") or "")
                is_live = book in live_books
                hold_raw = r.get("hold_s")
                if hold_raw is None:
                    d_hs = r.get("decision_hold_s")
                    if isinstance(d_hs, str) and _NUMERIC_TEXT_RE.match(d_hs.strip()):
                        hold_raw = float(d_hs.strip())
                opened_at = r.get("opened_at")
                if isinstance(opened_at, str):
                    try:
                        opened_at = datetime.fromisoformat(opened_at.replace("Z", "+00:00"))
                    except ValueError:
                        opened_at = None
                if opened_at is not None and opened_at.tzinfo is None:
                    opened_at = opened_at.replace(tzinfo=timezone.utc)
                rec = {
                    "table": "positions",
                    "id": r.get("id"),
                    "book": book,
                    "chain": markets.for_book(book).chain,
                    "asset": r.get("mint"),
                    "is_live": is_live,
                }
                hold_val = None
                if hold_raw is not None:
                    try:
                        hv = float(hold_raw)
                        if math.isfinite(hv) and hv > 0:
                            hold_val = hv
                    except (TypeError, ValueError):
                        pass
                if opened_at is None or hold_val is None:
                    rec["reason"] = "unknown_exit_time"
                    rec["minutes_to_exit"] = None
                    (out["unsafe_live"] if is_live else out["paper_within_window"]).append(rec)
                else:
                    min_left = (opened_at.timestamp() + hold_val - ref_now.timestamp()) / 60.0
                    rec["minutes_to_exit"] = round(min_left, 1)
                    if min_left <= window_min:
                        rec["reason"] = "overdue" if min_left <= 0 else "exit_within_window"
                        (out["unsafe_live"] if is_live else out["paper_within_window"]).append(rec)
                    elif is_live:
                        out["safe_live_open"] += 1
                    else:
                        out["safe_paper_open"] += 1

        if _table_exists(c, "hl_positions"):
            cur = c.execute("SELECT id, book, asset, opened_at, due_at FROM hl_positions WHERE status = 'open'")
            for raw in cur.fetchall():
                r = _row_to_dict(cur, raw)
                book = str(r.get("book") or "")
                is_live = book in live_books
                due_at = r.get("due_at")
                if isinstance(due_at, str):
                    try:
                        due_at = datetime.fromisoformat(due_at.replace("Z", "+00:00"))
                    except ValueError:
                        due_at = None
                if due_at is not None and due_at.tzinfo is None:
                    due_at = due_at.replace(tzinfo=timezone.utc)
                rec = {"table": "hl_positions", "id": r.get("id"), "book": book, "chain": "hl", "asset": r.get("asset"), "is_live": is_live}
                if due_at is None:
                    rec["reason"] = "unknown_exit_time"
                    rec["minutes_to_exit"] = None
                    (out["unsafe_live"] if is_live else out["paper_within_window"]).append(rec)
                else:
                    min_left = (due_at.timestamp() - ref_now.timestamp()) / 60.0
                    rec["minutes_to_exit"] = round(min_left, 1)
                    if min_left <= window_min:
                        rec["reason"] = "overdue" if min_left <= 0 else "exit_within_window"
                        (out["unsafe_live"] if is_live else out["paper_within_window"]).append(rec)
                    elif is_live:
                        out["safe_live_open"] += 1
                    else:
                        out["safe_paper_open"] += 1

        out["in_flight"] = _collect_inflight(c)

    try:
        if conn is not None:
            _run_on(conn)
        else:
            from ..db.connection import transaction
            with transaction() as c:
                _run_on(c)
    except Exception as e:
        out["unknown_state"] = True
        out["error"] = f"{type(e).__name__}: {scrub_secrets(str(e))[:200]}"
        return out

    out["safe"] = not out["unsafe_live"] and not out["in_flight"]
    out["all_safe"] = out["safe"] and not out["paper_within_window"]
    return out


def check_database(window_min: int = 60, conn=None) -> tuple[list[dict], dict]:
    items: list[dict] = []
    try:
        def _probe(c):
            cur = c.execute("SELECT count(*) AS n FROM information_schema.tables WHERE table_schema = 'public'")
            n_tables = int(_row_to_dict(cur, cur.fetchone())["n"])
            workers = None
            if _table_exists(c, "processes"):
                wcur = c.execute("SELECT count(*) AS n FROM processes WHERE stopped_at IS NULL AND cmd[1] = 'thread'")
                workers = int(_row_to_dict(wcur, wcur.fetchone())["n"])
            snaps = None
            if _table_exists(c, "brain_snapshots"):
                scur = c.execute("SELECT count(*) AS n FROM brain_snapshots")
                snaps = int(_row_to_dict(scur, scur.fetchone())["n"])
            return n_tables, workers, snaps

        if conn is not None:
            n_tables, workers, snaps = _probe(conn)
        else:
            from ..db.connection import transaction
            with transaction() as c:
                n_tables, workers, snaps = _probe(c)
        items.append(_item("database", "ok", f"PostgreSQL reachable ({n_tables} tables)", tables=n_tables, workers=workers, snapshots=snaps))
        if workers is not None and workers == 0:
            items.append(_item("workers", "warn", "No active worker threads recorded in processes table."))
        elif workers is not None:
            items.append(_item("workers", "ok", f"{workers} active worker thread(s)"))
    except Exception as e:
        items.append(_item("database", "error", f"PostgreSQL check failed: {type(e).__name__}: {scrub_secrets(str(e))[:160]}"))
        return items, {
            "safe": False, "all_safe": False, "unknown_state": True, "window_min": int(window_min),
            "unsafe_live": [], "paper_within_window": [], "in_flight": [], "safe_live_open": 0, "safe_paper_open": 0,
            "error": f"{type(e).__name__}",
        }
    safety = check_restart_safety(window_min=window_min, conn=conn)
    if safety["unknown_state"]:
        items.append(_item("restart_safety", "warn", f"Restart safety unknown: {safety['error']}"))
    elif not safety["safe"]:
        items.append(_item("restart_safety", "warn", f"Unsafe to restart right now: {len(safety['unsafe_live'])} live position(s) within {window_min}m or unknown, {len(safety['in_flight'])} in-flight group(s)."))
    else:
        msg = f"Safe to restart (no live positions within {window_min}m, no in-flight orders)."
        if safety["paper_within_window"]:
            msg += f" Note: {len(safety['paper_within_window'])} paper position(s) within {window_min}m."
        items.append(_item("restart_safety", "ok", msg))
    return items, safety


def run_doctor(
    env_file: Path | None = None,
    offline: bool = False,
    window_min: int = 60,
    verify_table_hash: bool = True,
    root: Path | None = None,
    conn=None,
) -> dict:
    base = Path(root) if root is not None else config.REPO_ROOT
    env_path = Path(env_file) if env_file is not None else (base / ".env")
    env_map, items = check_env_items(env_path)
    items.extend(check_system(env_map, root=base))
    items.extend(check_models_and_data(root=base, verify_hash=verify_table_hash))
    upd = autoupdate.update_status(
        check_remote=not offline,
        app_dir=base,
        image_infra_file=autoupdate.IMAGE_INFRA_FILE if root is None else None,
        auto_update=_truthy(env_map.get("AUTO_UPDATE"), True) if "AUTO_UPDATE" in env_map else None,
        repo=(env_map.get("HF_REPO") or None),
    )
    upd_status = "warn" if upd["state"] in ("restart_required", "update_failed") else ("ok" if upd["state"] in ("up_to_date", "update_available", "updating", "disabled") else "warn")
    items.append(_item("updates", upd_status, upd["message"], state=upd["state"], action=upd.get("action")))
    if not offline:
        items.extend(probe_providers(env_map))
    db_items, safety = check_database(window_min=window_min, conn=conn)
    items.extend(db_items)
    statuses = {c["status"] for c in items}
    overall = "error" if "error" in statuses else ("warn" if "warn" in statuses else "ok")
    return {
        "ok": overall != "error",
        "status": overall,
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "modes": effective_modes(env_map),
        "update": upd,
        "restart_safety": safety,
        "checks": items,
    }


def format_report(report: dict) -> str:
    icon = {"ok": "OK  ", "warn": "WARN", "error": "FAIL"}
    lines = [f"fly-trader doctor — status: {report['status'].upper()}"]
    for c in report["checks"]:
        lines.append(f"  [{icon.get(c['status'], 'INFO')}] {c['name']}: {c['message']}")
    lines.append("  Trading modes:")
    for chain, info in report["modes"].items():
        miss = f" (missing: {', '.join(info['missing'])})" if info.get("missing") else ""
        lines.append(f"    {chain}: {info['mode']}{miss}")
    return "\n".join(lines)
