"""Inode-safe .env parser, writer, masker, redactor, validators, and presets.

CRITICAL: Docker bind-mounts ``./.env:/app/.env`` as a single file. Replacing ``.env`` via
``os.replace()`` changes the inode and detaches the running container from updates (including
keys written by ``fly-trader wallet new``). ``write_inplace()`` therefore rewrites existing
files in place (``r+b``, ``seek(0)``, ``write``, ``truncate``, ``fsync``) and enforces
``0600`` on POSIX / owner-only ACL via ``icacls`` on Windows.
"""
from __future__ import annotations

import json
import os
import re
import stat
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

ALLOWED_COMPOSE_FILES: frozenset[str] = frozenset({
    "docker-compose.yml",
    "docker-compose.cuda.yml",
    "docker-compose.rocm.yml",
    "docker/compose.volumes.yml",
})

SECRET_KEYS: frozenset[str] = frozenset({
    "HELIUS_API_KEY",
    "JUPITER_API_KEY",
    "BOT_PRIVATE_KEY",
    "KALSHI_API_KEY_ID",
    "KALSHI_PRIVATE_KEY_PATH",
    "RELAY_SECRET",
    "TELEGRAM_BOT_TOKEN",
    "SIGNER_RPC_URL",
    "SIGNER_RPC_FALLBACK_URLS",
    "SOLANA_RPC_FALLBACK_URLS",
    "SOLANA_RPC_URL",
    "SOLANA_WSS_URL",
    "SOLANA_TX_RPC_URL",
    "HEALTHCHECK_URL",
    "ENVIO_API_TOKEN",
    "ALCHEMY_API_KEY",
    "QUICKNODE_API_KEY",
    "QUICKNODE_RH_API_KEY",
    "QUICKNODE_RH_API_URL",
    "RH_BOT_PRIVATE_KEY",
    "RH_SPOT_BOT_PRIVATE_KEY",
    "RH_RPC_URL",
    "RH_RPC_URL_LOGS",
    "RH_RPC_URL_TX",
    "RH_RPC_URL_BLOCKS",
    "ELY_BOT_PRIVATE_KEY",
    "ELY_RPC_URL",
    "ELY_RPC_URL_LOGS",
    "ELY_RPC_URL_TX",
    "ELY_RPC_URL_BLOCKS",
    "HL_PRIVATE_KEY",
    "HL_SPOT_PRIVATE_KEY",
    "HYPERLIQUID_PRIVATE_KEY",
    "STREAM_RELAY_TOKEN",
    "DATABASE_URL",
})

WALLET_PRIVATE_KEY_VARS: frozenset[str] = frozenset({
    "BOT_PRIVATE_KEY",
    "RH_BOT_PRIVATE_KEY",
    "RH_SPOT_BOT_PRIVATE_KEY",
    "ELY_BOT_PRIVATE_KEY",
    "HL_PRIVATE_KEY",
    "HL_SPOT_PRIVATE_KEY",
    "HYPERLIQUID_PRIVATE_KEY",
})

_SECRET_NAME_RE = re.compile(r"(SECRET|TOKEN|PRIVATE_KEY|PASSWORD|API_KEY)", re.IGNORECASE)
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")
_B58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_B58_MAP = {c: i for i, c in enumerate(_B58_ALPHABET)}
_B58_SECRET_RE = re.compile(r"\b[1-9A-HJ-NP-Za-km-z]{84,88}\b")
_BYTE_ARRAY_SECRET_RE = re.compile(r"\[\s*(?:(?:25[0-5]|2[0-4]\d|1?\d{1,2})\s*,\s*){63}(?:25[0-5]|2[0-4]\d|1?\d{1,2})\s*\]")
_HEX_SECRET_RE = re.compile(r"\b(?:0x)?[0-9a-fA-F]{64}\b")
_QS_SECRET_RE = re.compile(r"([?&](?:api[-_]?key|token|auth|key)=)[^&\s\"']+", re.IGNORECASE)
_KV_SECRET_RE = re.compile(r"(\b(?:password|passwd|pwd|secret|token|api[-_]?key)\s*[:=]\s*['\"]?)[^\s,'\";&]+", re.IGNORECASE)
_BEARER_RE = re.compile(r"(bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)
_HEADER_SECRET_RE = re.compile(r"(['\"]?x-api-key['\"]?\s*[:=]\s*['\"]?)[^'\",\s}]+", re.IGNORECASE)
_URL_PASS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://[^:/\s]+:)[^@\s]+(@)")
_EVM_ADDR_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")
_EVM_PRIV_RE = re.compile(r"^(?:0x)?[0-9a-fA-F]{64}$")
_HOST_RE = re.compile(r"^[A-Za-z0-9.\-:\[\]]+$")

PRESETS: dict[str, dict[str, str]] = {
    "paper_only": {
        "LIVE_ENABLED": "0",
        "RH_LIVE_ENABLED": "0",
        "ELY_LIVE_ENABLED": "0",
        "HL_LIVE_ENABLED": "0",
    },
    "live_solana_05": {
        "LIVE_ENABLED": "1",
        "LIVE_WITHOUT_HANDOVER": "1",
        "CAPITAL_SOL": "0.5",
        "MAX_POSITION_SOL": "0.05",
        "MAX_POSITION_FRACTION": "0.10",
        "MIN_POSITION_SOL": "0.02",
        "GAS_RESERVE_SOL": "0.05",
        "KILL_SWITCH_DRAWDOWN": "0.20",
        "KILL_SWITCH_LIQUIDATE": "1",
        "RH_ENABLED": "0",
        "ELY_ENABLED": "0",
        "HL_ENABLED": "0",
    },
    "custom": {},
}


def is_secret_key(name: str) -> bool:
    return name in SECRET_KEYS or bool(_SECRET_NAME_RE.search(name))


def scrub_text(text: str, env_values: dict[str, str] | None = None) -> str:
    """Scrub secret keys, tokens, URL credentials, base58 private keys, and 64-hex private keys."""
    out = str(text or "")
    out = _URL_PASS_RE.sub(r"\1<redacted>\2", out)
    out = _QS_SECRET_RE.sub(r"\1<redacted>", out)
    out = _KV_SECRET_RE.sub(r"\1<redacted>", out)
    out = _BEARER_RE.sub(r"\1<redacted>", out)
    out = _HEADER_SECRET_RE.sub(r"\1<redacted>", out)
    out = _B58_SECRET_RE.sub("<redacted-secret>", out)
    out = _BYTE_ARRAY_SECRET_RE.sub("<redacted-key-array>", out)
    out = _HEX_SECRET_RE.sub("<redacted-hex>", out)
    secrets: set[str] = set()
    for k, v in (env_values or {}).items():
        if is_secret_key(k) and v:
            parts = [p.strip() for p in v.split(",")] if k.endswith("_URLS") else [v.strip()]
            min_len = 4 if k in SECRET_KEYS else 8
            for p in parts:
                if len(p) >= min_len:
                    secrets.add(p)
                    stripped = p.rstrip("/")
                    if len(stripped) >= 8:
                        secrets.add(stripped)
    for s in sorted(secrets, key=len, reverse=True):
        out = out.replace(s, "<redacted>")
    return out


def b58decode(text: str) -> bytes:
    """Strict pure-Python Bitcoin/Solana base58 decoder."""
    if not text:
        raise ValueError("empty base58 string")
    num = 0
    for ch in text:
        if ch not in _B58_MAP:
            raise ValueError(f"invalid base58 char {ch!r}")
        num = num * 58 + _B58_MAP[ch]
    pad = len(text) - len(text.lstrip("1"))
    raw = num.to_bytes((num.bit_length() + 7) // 8, "big") if num else b""
    return (b"\x00" * pad) + raw


def validate_solana_pubkey(addr: str) -> str | None:
    s = addr.strip()
    if not s:
        return "empty Solana address"
    try:
        raw = b58decode(s)
    except ValueError as e:
        return f"invalid Solana address: {e}"
    if len(raw) != 32:
        return f"Solana address must decode to 32 bytes (got {len(raw)})"
    return None


def validate_solana_secret(raw: str) -> str | None:
    s = raw.strip()
    if not s:
        return "empty Solana private key"
    try:
        if s.startswith("["):
            arr = json.loads(s)
            if not isinstance(arr, list) or not all(isinstance(x, int) and 0 <= x <= 255 for x in arr):
                return "JSON private key must be an array of integers 0..255"
            data = bytes(arr)
        else:
            data = b58decode(s)
    except Exception:
        return "Solana private key must be base58 or a JSON byte array"
    if len(data) not in (32, 64):
        return f"Solana private key must decode to 32 or 64 bytes (got {len(data)})"
    return None


def validate_evm_address(addr: str) -> str | None:
    s = addr.strip()
    if not _EVM_ADDR_RE.match(s):
        return "EVM address must be 0x followed by 40 hex characters"
    return None


def validate_evm_private_key(raw: str) -> str | None:
    s = raw.strip()
    if not _EVM_PRIV_RE.match(s):
        return "EVM private key must be 64 hex characters (optional 0x prefix)"
    return None


def _is_localhost_host(host: str | None) -> bool:
    return (host or "").strip().lower() in ("localhost", "127.0.0.1", "::1")


def validate_http_url(url: str, allow_empty: bool = True, require_https_remote: bool = False) -> str | None:
    s = url.strip()
    if not s:
        return None if allow_empty else "URL is required"
    if any(ch in s for ch in ("\r", "\n", "\0")):
        return "URL must not contain control characters"
    p = urlsplit(s)
    if p.scheme not in ("http", "https") or not p.netloc:
        return "URL must start with http:// or https:// and include a hostname"
    if any(ch.isspace() for ch in s):
        return "URL must not contain whitespace"
    if require_https_remote and p.scheme == "http" and not _is_localhost_host(p.hostname):
        return "non-localhost RPC URL must use https:// (plaintext http:// is allowed only for localhost)"
    return None


def validate_positive_float(val: str, name: str, allow_zero: bool = False) -> str | None:
    s = val.strip()
    if not s:
        return None
    try:
        f = float(s)
    except ValueError:
        return f"{name} must be a number"
    if f != f or f in (float("inf"), float("-inf")):
        return f"{name} must be finite"
    if allow_zero:
        if f < 0:
            return f"{name} must be >= 0"
    elif f <= 0:
        return f"{name} must be > 0"
    return None


def validate_fraction(val: str, name: str) -> str | None:
    err = validate_positive_float(val, name, allow_zero=False)
    if err:
        return err
    if val.strip() and float(val.strip()) > 1.0:
        return f"{name} must be <= 1.0"
    return None


def validate_hosts_list(val: str) -> str | None:
    s = val.strip()
    if not s:
        return None
    for part in s.split(","):
        h = part.strip()
        if not h:
            continue
        if "://" in h or "/" in h or any(c.isspace() for c in h) or not _HOST_RE.match(h):
            return f"invalid host entry {h!r} (use hostname or IP only, no http:// or path)"
    return None


def validate_compose_file(val: str) -> str | None:
    s = val.strip()
    if not s:
        return None
    sep = ";" if (";" in s and os.name == "nt") else ":"
    entries = [p.strip() for p in s.split(sep) if p.strip()]
    if not entries:
        return "COMPOSE_FILE must name at least one allowed compose file"
    for entry in entries:
        norm = entry.replace("\\", "/")
        if norm.startswith("-") or norm.startswith("/") or ".." in norm.split("/") or ":" in norm or "," in norm:
            return f"invalid COMPOSE_FILE entry {entry!r} (use ':' separated allowed compose files)"
        if norm not in ALLOWED_COMPOSE_FILES:
            return f"disallowed COMPOSE_FILE entry {entry!r}; allowed: {', '.join(sorted(ALLOWED_COMPOSE_FILES))}"
    return None


def validate_address_list(val: str, chain: str) -> str | None:
    s = val.strip()
    if not s:
        return None
    for part in s.split(","):
        addr = part.strip()
        if not addr:
            continue
        err = validate_solana_pubkey(addr) if chain == "sol" else validate_evm_address(addr)
        if err:
            return f"invalid {chain.upper()} allowlist address: {err}"
    return None


def validate_settings(values: dict[str, str]) -> list[str]:
    """Validate syntax and cross-field financial invariants for ``.env`` values."""
    errors: list[str] = []
    for k, v in values.items():
        if not _ENV_KEY_RE.match(k):
            errors.append(f"Invalid environment variable name: {k!r}")
        if any(ch in str(v) for ch in ("\r", "\n", "\0")):
            errors.append(f"{k}: value must not contain newlines or NUL bytes.")
    for k in ("HELIUS_API_KEY", "JUPITER_API_KEY"):
        if not (values.get(k) or "").strip():
            errors.append(f"{k} is required.")
    for k in ("SIGNER_RPC_URL", "RH_RPC_URL", "RH_RPC_URL_BLOCKS", "QUICKNODE_RH_API_URL", "ELY_RPC_URL", "ELY_RPC_URL_TX"):
        err = validate_http_url(values.get(k, ""), allow_empty=True, require_https_remote=True)
        if err:
            errors.append(f"{k}: {err}")
    for k in ("SIGNER_RPC_FALLBACK_URLS", "SOLANA_RPC_FALLBACK_URLS"):
        for u in (values.get(k) or "").split(","):
            if u.strip():
                err = validate_http_url(u, allow_empty=False, require_https_remote=True)
                if err:
                    errors.append(f"{k}: {err}")
    if (values.get("BOT_PRIVATE_KEY") or "").strip():
        err = validate_solana_secret(values["BOT_PRIVATE_KEY"])
        if err:
            errors.append(f"BOT_PRIVATE_KEY: {err}")
    for k, addr_k in (("RH_BOT_PRIVATE_KEY", "RH_BOT_ADDRESS"), ("ELY_BOT_PRIVATE_KEY", "ELY_BOT_ADDRESS")):
        pv = (values.get(k) or "").strip()
        av = (values.get(addr_k) or "").strip()
        if pv:
            err = validate_evm_private_key(pv)
            if err:
                errors.append(f"{k}: {err}")
            if not av:
                errors.append(f"{addr_k} must be set when {k} is configured.")
        if av:
            err = validate_evm_address(av)
            if err:
                errors.append(f"{addr_k}: {err}")
    if (values.get("HL_PRIVATE_KEY") or "").strip():
        err = validate_evm_private_key(values["HL_PRIVATE_KEY"])
        if err:
            errors.append(f"HL_PRIVATE_KEY: {err}")
    if (values.get("HL_WALLET_ADDRESS") or "").strip():
        err = validate_evm_address(values["HL_WALLET_ADDRESS"])
        if err:
            errors.append(f"HL_WALLET_ADDRESS: {err}")
    for k in ("CAPITAL_SOL", "MAX_POSITION_SOL", "MIN_POSITION_SOL", "GAS_RESERVE_SOL",
              "SIGNER_MAX_BUY_SOL", "SIGNER_DAILY_BUY_SOL", "SIGNER_MAX_PRIORITY_SOL", "ENVIO_HYPERSYNC_RPM"):
        err = validate_positive_float(values.get(k, ""), k, allow_zero=False)
        if err:
            errors.append(err)
    for k in ("MAX_POSITION_FRACTION", "SOL_MAX_POSITION_FRACTION", "MAX_POOL_SHARE", "KELLY_FRACTION", "KILL_SWITCH_DRAWDOWN", "SIGNER_MIN_VALUE_RATIO"):
        err = validate_fraction(values.get(k, ""), k)
        if err:
            errors.append(err)
    try:
        cap = float(values["CAPITAL_SOL"]) if values.get("CAPITAL_SOL", "").strip() else None
        gas = float(values["GAS_RESERVE_SOL"]) if values.get("GAS_RESERVE_SOL", "").strip() else None
        mn = float(values["MIN_POSITION_SOL"]) if values.get("MIN_POSITION_SOL", "").strip() else None
        mx = float(values["MAX_POSITION_SOL"]) if values.get("MAX_POSITION_SOL", "").strip() else None
        if cap is not None and gas is not None and gas >= cap:
            errors.append("GAS_RESERVE_SOL must be smaller than CAPITAL_SOL.")
        if mn is not None and mx is not None and mn > mx:
            errors.append("MIN_POSITION_SOL cannot exceed MAX_POSITION_SOL.")
    except ValueError:
        pass
    err = validate_hosts_list(values.get("CONSOLE_ALLOWED_HOSTS", ""))
    if err:
        errors.append(f"CONSOLE_ALLOWED_HOSTS: {err}")
    err = validate_compose_file(values.get("COMPOSE_FILE", ""))
    if err:
        errors.append(f"COMPOSE_FILE: {err}")
    hf_repo = (values.get("HF_REPO") or "").strip()
    if hf_repo:
        from . import updates
        if not updates.is_valid_hf_repo(hf_repo):
            errors.append(f"HF_REPO: invalid Hugging Face repository {hf_repo!r} (expected owner/repo).")
    err = validate_positive_float(values.get("UPDATE_INTERVAL_S", ""), "UPDATE_INTERVAL_S", allow_zero=False)
    if err:
        errors.append(err)
    for k, ch in (("FUNDING_ADDRESSES", "sol"), ("RH_FUNDING_ADDRESSES", "rh"), ("ELY_FUNDING_ADDRESSES", "ely")):
        err = validate_address_list(values.get(k, ""), ch)
        if err:
            errors.append(f"{k}: {err}")
    return errors


def _mask_value(key: str, val: str) -> str:
    if not val:
        return "<unset>"
    if is_secret_key(key):
        return f"<set ({len(val)} chars)>"
    return val


def masked_diff(old_values: dict[str, str], new_values: dict[str, str], removed_keys: set[str] | None = None) -> list[tuple[str, str, str]]:
    """Return ``[(key, old_display, new_display)]`` for changed keys, strictly masking secrets."""
    removed = removed_keys or set()
    all_keys = sorted(set(old_values) | set(new_values) | removed)
    diffs: list[tuple[str, str, str]] = []
    for k in all_keys:
        if k in removed:
            if k in old_values:
                diffs.append((k, _mask_value(k, old_values[k]), "<removed>"))
            continue
        ov = old_values.get(k, "")
        nv = new_values.get(k, "")
        if ov != nv:
            if is_secret_key(k):
                old_d = "<unset>" if not ov else f"<set ({len(ov)} chars)>"
                new_d = "<unset>" if not nv else f"<changed ({len(nv)} chars)>"
                diffs.append((k, old_d, new_d))
            else:
                diffs.append((k, ov or "<unset>", nv or "<unset>"))
    return diffs


def _strip_matching_quotes(v: str) -> str:
    if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
        inner = v[1:-1]
        if v[0] == '"':
            return inner.replace('\\"', '"').replace("\\\\", "\\")
        return inner
    return v


def _format_env_value(val: str) -> str:
    """Quote values with whitespace, '#', quotes, or leading/trailing spaces aligned with python-dotenv."""
    if not val:
        return ""
    needs_quotes = (
        val != val.strip()
        or any(ch.isspace() or ch in ("#", "'", '"', "\\") for ch in val)
    )
    if not needs_quotes:
        return val
    escaped = val.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


@dataclass
class _Line:
    raw: str
    key: str | None = None
    export_prefix: str = ""


@dataclass
class EnvDocument:
    """Lossless ``.env`` document preserving comments, blank lines, ordering, and unknown keys."""

    lines: list[_Line] = field(default_factory=list)
    values: dict[str, str] = field(default_factory=dict)
    raw_present_keys: set[str] = field(default_factory=set)

    @classmethod
    def parse(cls, text: str) -> "EnvDocument":
        doc = cls()
        for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                doc.lines.append(_Line(raw=raw_line))
                continue
            prefix = ""
            body = raw_line
            lstripped = raw_line.lstrip()
            if lstripped.startswith("export "):
                lead = raw_line[: len(raw_line) - len(lstripped)]
                prefix = lead + "export "
                body = lstripped[7:]
            k_part, v_part = body.split("=", 1)
            key = k_part.strip()
            if not key or not _ENV_KEY_RE.match(key):
                doc.lines.append(_Line(raw=raw_line))
                continue
            doc.lines.append(_Line(raw=raw_line, key=key, export_prefix=prefix))
            doc.raw_present_keys.add(key)
            v_stripped = v_part.strip()
            doc.values[key] = "" if v_stripped.startswith("#") else _strip_matching_quotes(v_stripped)
        # Drop trailing synthetic empty element if original text ended with newline
        if doc.lines and doc.lines[-1].raw == "" and doc.lines[-1].key is None and text.endswith(("\n", "\r")):
            doc.lines.pop()
        return doc

    @classmethod
    def load(cls, path: Path, template_path: Path | None = None) -> "EnvDocument":
        if path.is_file():
            return cls.parse(path.read_text(encoding="utf-8", errors="replace"))
        if template_path is not None and template_path.is_file():
            return cls.parse(template_path.read_text(encoding="utf-8", errors="replace"))
        return cls()

    def get(self, key: str, default: str = "") -> str:
        return self.values.get(key, default)

    def render(self, updates: dict[str, str], remove_keys: set[str] | None = None) -> str:
        """Render updated LF-terminated ``.env`` text preserving comments, order, and unknown keys."""
        remove = remove_keys or set()
        for k, v in updates.items():
            if not _ENV_KEY_RE.match(k):
                raise ValueError(f"invalid .env key: {k!r}")
            if any(ch in str(v) for ch in ("\r", "\n", "\0")):
                raise ValueError(f"invalid control character in value for {k}")
        for k in remove:
            if not _ENV_KEY_RE.match(k):
                raise ValueError(f"invalid .env key to remove: {k!r}")
        written: set[str] = set()
        out_lines: list[str] = []
        for line in self.lines:
            if line.key is None:
                out_lines.append(line.raw)
                continue
            if line.key in remove:
                continue
            if line.key in updates:
                if line.key in self.values and updates[line.key] == self.values[line.key]:
                    out_lines.append(line.raw)
                    written.add(line.key)
                    continue
                if line.key not in written:
                    out_lines.append(f"{line.export_prefix}{line.key}={_format_env_value(updates[line.key])}")
                    written.add(line.key)
                # Drop duplicate occurrences of an updated key
                continue
            out_lines.append(line.raw)
            written.add(line.key)
        for k, v in updates.items():
            if k not in written and k not in remove:
                out_lines.append(f"{k}={_format_env_value(v)}")
                written.add(k)
        return "\n".join(out_lines) + ("\n" if out_lines else "")


def harden_permissions(path: Path) -> tuple[bool, str]:
    """Restrict ``.env`` permissions to the current user (0600 on POSIX, owner-only ACL via icacls on Windows)."""
    if os.name == "posix":
        try:
            os.chmod(path, 0o600)
            mode = stat.S_IMODE(path.stat().st_mode)
            if mode & 0o077:
                return False, f"mode remained {oct(mode)}"
            return True, "chmod 0600 applied"
        except OSError as e:
            return False, f"chmod failed: {e}"
    # Windows: restrict ACL to current user only
    user = os.environ.get("USERNAME", "").strip()
    domain = os.environ.get("USERDOMAIN", "").strip()
    principal = f"{domain}\\{user}" if domain and user else user
    if not principal:
        return False, "could not determine Windows user for icacls"
    try:
        icacls_kwargs: dict = {"capture_output": True, "text": True, "timeout": 15}
        if os.name == "nt":
            icacls_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        r = subprocess.run(
            ["icacls", str(path), "/inheritance:r", "/grant:r", f"{principal}:(R,W)"],
            **icacls_kwargs,
        )
        if r.returncode == 0:
            return True, f"icacls restricted to {principal}"
        return False, (r.stderr or r.stdout).strip()[:200] or f"icacls exited {r.returncode}"
    except Exception as e:
        return False, f"icacls failed: {type(e).__name__}"


def write_inplace(path: Path, content: str) -> dict:
    """Write LF-terminated ``.env`` in place, preserving the inode for Docker single-file bind-mounts."""
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    data = normalized.encode("utf-8")
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    binary = getattr(os, "O_BINARY", 0)
    existed = os.path.lexists(path)
    if existed and path.is_symlink():
        raise OSError(f"Refusing to write through symlink: {path}")
    inode_before = path.stat().st_ino if existed else None
    if existed:
        fd = os.open(path, os.O_RDWR | nofollow | binary)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            raise OSError(f"Refusing to write non-regular file: {path}")
        inode_before = st.st_ino
        with os.fdopen(fd, "r+b") as f:
            f.seek(0)
            f.write(data)
            f.truncate()
            f.flush()
            os.fsync(f.fileno())
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow | binary
        fd = os.open(path, flags, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    inode_after = path.stat().st_ino
    acl_ok, acl_msg = harden_permissions(path)
    return {
        "existed": existed,
        "inode_before": inode_before,
        "inode_after": inode_after,
        "preserved_inode": (inode_before == inode_after) if existed else True,
        "acl_ok": acl_ok,
        "acl_message": acl_msg,
    }


def apply_preset(preset_id: str, current: dict[str, str]) -> dict[str, str]:
    """Return a copy of ``current`` with the named preset's keys overlaid."""
    out = dict(current)
    out.update(PRESETS.get(preset_id, {}))
    return out
