"""Bot wallet keys (plan §9; pattern lifted from VOC dexlp/keys.py).

The secret lives ONLY in the gitignored ``.env`` as ``BOT_PRIVATE_KEY`` — base58 of the 64-byte
secret key (what ``create_wallet`` writes) or a JSON int array (what ``solana-keygen`` writes). It
is never logged, never printed and never placed in an exception message: errors name the source
and the failure type only. Note that ``str(Keypair)`` IS the base58 secret, so no Keypair object
is ever formatted, repr'd or passed to a logger in this module.
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

import base58
from psycopg.types.json import Jsonb
from solders.keypair import Keypair

from .. import config
from ..db.connection import transaction
from ..ops import secret_io

log = logging.getLogger(__name__)

ENV_NAME = "BOT_PRIVATE_KEY"
FILE_ENV_NAME = "BOT_PRIVATE_KEY_FILE"
ENV_PATH = config.REPO_ROOT / ".env"
_ENV_LINE = re.compile(r"^\s*(?:export\s+)?BOT_PRIVATE_KEY\s*=")
_FILE_ENV_LINE = re.compile(r"^\s*(?:export\s+)?BOT_PRIVATE_KEY_FILE\s*=\s*\S")


class WalletKeyError(RuntimeError):
    """Missing or malformed bot key. The message never includes secret material."""


class WalletExists(RuntimeError):
    """``create_wallet`` refused because a BOT_PRIVATE_KEY already exists."""


def _keypair_from(raw: str | None) -> Keypair:
    raw = (raw or "").strip()
    if not raw:
        raise WalletKeyError(f"{ENV_NAME} not set")
    try:
        if raw.startswith("["):
            arr = json.loads(raw)
            if not isinstance(arr, list):
                raise ValueError("not a list")
            if any(not isinstance(x, int) or isinstance(x, bool) or not (0 <= x <= 255) for x in arr):
                raise ValueError("key array elements must be integers in 0..255")
            data = bytes(arr)
        else:
            data = base58.b58decode(raw)
    except Exception as e:  # never surface the value
        raise WalletKeyError(f"could not decode {ENV_NAME}: {type(e).__name__}") from None
    try:
        if len(data) == 64:
            return Keypair.from_bytes(data)
        if len(data) == 32:  # a bare seed (solana-keygen never writes this, but accept it)
            return Keypair.from_seed(data)
    except Exception as e:
        raise WalletKeyError(f"invalid {ENV_NAME} bytes: {type(e).__name__}") from None
    raise WalletKeyError(f"{ENV_NAME} must decode to 64 bytes (got {len(data)})")


def load_keypair(raw: str | None = None) -> Keypair:
    """Keypair from ``BOT_PRIVATE_KEY`` (or ``raw``), else from the file ``BOT_PRIVATE_KEY_FILE`` names (a key mounted
    read-only there never sits in the container's environment). Base58 or a JSON int array."""
    if raw is None:
        raw = os.environ.get(ENV_NAME)
        if not (raw or "").strip() and os.environ.get(FILE_ENV_NAME, "").strip():
            key_path = Path(os.environ[FILE_ENV_NAME].strip())
            try:
                mode = key_path.stat().st_mode & 0o777
                if mode & 0o077:
                    log.warning("%s has overly permissive mode %04o; restrict to 0600 or 0400", FILE_ENV_NAME, mode)
                raw = key_path.read_text(encoding="utf-8")
            except OSError as e:
                raise WalletKeyError(f"could not read {FILE_ENV_NAME}: {type(e).__name__}") from None
    return _keypair_from(raw)


def bot_pubkey(raw: str | None = None) -> str:
    return str(load_keypair(raw).pubkey())


def key_available() -> bool:
    try:
        load_keypair()
        return True
    except WalletKeyError:
        return False


def env_file_has_key(path: Path | None = None) -> bool:
    path = Path(path) if path else ENV_PATH
    if not path.exists():
        return False
    with open(path, encoding="utf-8") as f:
        return any(_ENV_LINE.match(line) or _FILE_ENV_LINE.match(line) for line in f)


def create_wallet(env_path: Path | None = None, url: str | None = None) -> str:
    """Generate the bot keypair once and atomically write it to ``.env`` (mode 600). Returns the pubkey.

    Refuses if ``BOT_PRIVATE_KEY`` or ``BOT_PRIVATE_KEY_FILE`` is already present in the process environment or in the
    file, or if ``env_path`` is a symlink. Serializes concurrent callers via a sibling advisory lock file and writes
    strictly via ``secret_io.atomic_write_secret`` (zero pre-chmod world-readable window, ``O_NOFOLLOW``).
    Only the pubkey is logged; a ``wallet_events(kind='created')`` row records the event.
    """
    path = Path(env_path) if env_path else ENV_PATH
    if os.environ.get(ENV_NAME, "").strip():
        raise WalletExists(f"{ENV_NAME} is already set in the environment; refusing to create another wallet")
    if os.environ.get(FILE_ENV_NAME, "").strip():
        raise WalletExists(f"{FILE_ENV_NAME} is already set in the environment; refusing to create another wallet")
    if path.is_symlink():
        raise OSError(f"refusing to write secret to symlink: {path}")
    lock_path = path.with_name(f".{path.name}.lock")
    with secret_io.file_lock(lock_path):
        if path.is_symlink():
            raise OSError(f"refusing to write secret to symlink: {path}")
        existing = ""
        if path.exists():
            rfd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            try:
                f = os.fdopen(rfd, "r", encoding="utf-8")
            except Exception:
                os.close(rfd)
                raise
            with f:
                existing = f.read()
        if any(_ENV_LINE.match(line) for line in existing.splitlines()):
            raise WalletExists(f"{path} already contains {ENV_NAME}; refusing to overwrite")
        if any(_FILE_ENV_LINE.match(line) for line in existing.splitlines()):
            raise WalletExists(f"{path} already contains {FILE_ENV_NAME}; refusing to overwrite")
        kp = Keypair()
        pubkey = str(kp.pubkey())
        secret_b58 = base58.b58encode(bytes(kp)).decode()
        secret_io.validate_env_kv(ENV_NAME, secret_b58)
        sep = "\n" if existing and not existing.endswith("\n") else ""
        new_content = f"{existing}{sep}{ENV_NAME}={secret_b58}\n"
        secret_io.atomic_write_secret(path, new_content, mode=0o600)
        del secret_b58, new_content, kp
    try:
        with transaction(url) as conn:
            conn.execute(
                "INSERT INTO wallet_events (kind, pubkey, detail) VALUES ('created', %s, %s)",
                (pubkey, Jsonb({"env_path": str(path)})),
            )
    except Exception as e:  # the key is already safely on disk; do not lose it over a DB hiccup
        log.warning("wallet_events insert failed after wallet creation: %s", type(e).__name__)
    log.info("bot wallet created: %s", pubkey)
    return pubkey


def show_wallet(rpc=None, url: str | None = None) -> str:
    """Pubkey + SOL balance (read-only RPC); records ``wallet_events(kind='balance_snapshot')``."""
    pubkey = bot_pubkey()
    if rpc is None:
        from .rpc import HttpSolanaRpc
        rpc = HttpSolanaRpc()
    lamports = int(rpc.get_balance(pubkey))
    sol = lamports / config.LAMPORTS_PER_SOL
    try:
        with transaction(url) as conn:
            conn.execute(
                "INSERT INTO wallet_events (kind, pubkey, detail) VALUES ('balance_snapshot', %s, %s)",
                (pubkey, Jsonb({"lamports": lamports, "sol": sol})),
            )
    except Exception as e:
        log.warning("wallet_events insert failed: %s", type(e).__name__)
    return f"pubkey={pubkey} sol={sol:.9f} lamports={lamports}"
