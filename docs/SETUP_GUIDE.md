# fly-trader Complete Setup & Account Guide

> **This software signs real blockchain transactions from wallets you fund. It can lose everything in those wallets,
> quickly.** Run it only with money you can afford to lose entirely, on dedicated wallets used for nothing else.

This guide covers every account, API key, system requirement, safety setting, and operational command for running
**fly-trader** on Windows, macOS, and Linux.

## Quick Overview: Choosing Your Setup Path

| Platform | Easiest path | Power-user / CLI path |
|---|---|---|
| **macOS** | Signed & notarized **App Console** (`.dmg` from [GitHub Releases](https://github.com/bryceweiner/fly-trader/releases/latest)) | `./install.sh` in Terminal |
| **Windows** | **App Console** (`fly-trader-launcher.exe` from [GitHub Releases](https://github.com/bryceweiner/fly-trader/releases/latest); signing pending) | WSL 2 + Ubuntu + `./install.sh` (see [INSTALL.md](../INSTALL.md)) |
| **Linux** | `./install.sh` | Manual `cp .env.example .env && docker compose up -d --build` |

fly-trader uses two windows:
- **App Console** (native desktop tray window from the FlyWire brain icon): Start/Stop/Restart/Rebuild, API keys with
  per-key **Help** buttons, `.env` settings, wallets/QR codes, prerequisite checks, Doctor diagnostics, logs, and
  restart-required update alerts. Closing it hides it to the tray while trading keeps running.
- **Dashboard** (your regular web browser at <http://127.0.0.1:8501>): live trades, PnL, 3D fly brain visualization,
  Safety & wallet controls, and worker status.

For the guided visual walkthrough, visit <https://fly-trader.app/downloads.html>.

---

## 1. Hardware, RAM, and Disk Requirements

| Configuration | Recommended RAM | Free Disk | Notes |
|---|---|---|---|
| **Solana only** (default) | 16 GB (8 GB minimum) | 5 GB+ | Image + PostgreSQL + ~300 MB wallet-skill table + rolling candles |
| **Solana + Robinhood Chain** (`RH_ENABLED=1`) | 16 GB+ | 40 GB+ | Full Pons history from `RH_START_DAY` adds ~30 GB (`RH_START_DAY` ~40 days back uses less) |
| **Solana + RH + Elysium** (`ELY_ENABLED=1`) | 16 GB+ | 50 GB+ | Shares the Envio HyperSync RPM budget with Robinhood Chain |

**CPU vs GPU:**
- Any modern 64-bit CPU runs the trader smoothly (scoring runs once per minute).
- **NVIDIA GPU** (optional, Linux or Windows WSL 2): driver 560+ and NVIDIA Container Toolkit (Linux) or Windows driver + `wsl --update` (Windows). Layer `docker-compose.cuda.yml` (`COMPOSE_FILE=docker-compose.yml:docker-compose.cuda.yml`).
- **AMD GPU** (optional, Linux x86-64 only): `amdgpu` kernel driver. Layer `docker-compose.rocm.yml`. Not supported inside Docker Desktop on Windows or macOS.
- **Apple Silicon Macs:** Docker runs on CPU; Apple Metal GPUs are not exposed to Linux containers.

---

## 2. Required Software (Docker)

Install Docker with Compose v2 (`docker compose version` must respond) and **Git**. Both the desktop tray launcher
and `./install.sh` check for every required tool automatically — if anything is missing or not running, a popup/prompt
gives you direct clickable download links (and copyable install commands) before continuing:

- **Windows & macOS:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) (on macOS, [OrbStack](https://orbstack.dev) is a lighter alternative).
- **Linux:** [Docker Engine + Compose plugin](https://docs.docker.com/engine/install/). Add your user to the `docker` group or run with `sudo`.
- **Windows WSL 2 note:** Clone the repository inside your Ubuntu home directory (`~/fly-trader`), **not** under `/mnt/c/...`. If you must run Docker against a folder outside WSL 2, layer `docker/compose.volumes.yml` so Postgres and `/app/data` stay in fast Linux named volumes:
  ```bash
  docker compose -f docker-compose.yml -f docker/compose.volumes.yml up -d --build
  ```

Keep your PC from sleeping while trading (**Settings → Power → Sleep: Never** when plugged in). While asleep, the
trader cannot monitor feeds or close open positions on schedule.

---

## 3. External Accounts & API Keys

### Required for Solana (always enabled)

| Service | Env variable | Signup URL | Tier & notes |
|---|---|---|---|
| **Helius** | `HELIUS_API_KEY` | <https://dashboard.helius.dev> | Free tier is enough to start. Used for Solana RPC reads, transaction submission, and default pre-sign simulation. |
| **Jupiter** | `JUPITER_API_KEY` | <https://portal.jup.ag> | Required for quotes, Metis-only swaps, and token metadata. |

### Strongly recommended for live Solana trading

| Service | Env variable | Purpose & notes |
|---|---|---|
| **Second Solana RPC** | `SIGNER_RPC_URL` | An independent RPC provider (QuickNode, Triton, Alchemy Solana, Shyft, etc.) so pre-sign swap simulation and balance verification do not rely on Helius alone. |
| **Fallback RPC URLs** | `SIGNER_RPC_FALLBACK_URLS`, `SOLANA_RPC_FALLBACK_URLS` | Comma-separated backup HTTPS RPC URLs tried automatically on rate-limit (`429`) or provider errors. |

### Optional: Robinhood Chain (`RH_ENABLED=1`)

Off by default. To index and trade Robinhood Chain (Pons graduates into Uniswap v4, settled in ETH on chain `4663`):

| Service | Env variable | Signup URL | Tier & notes |
|---|---|---|---|
| **Envio HyperSync** | `ENVIO_API_TOKEN` | <https://envio.dev/app/api-tokens> | Free personal token available. **Required** in practice: the public RPC is far too slow for backfill. Rate limit (`ENVIO_HYPERSYNC_RPM`, default `40`) is **shared** across Robinhood Chain and Elysium when both are enabled. |
| **Alchemy** *(optional)* | `ALCHEMY_API_KEY` | <https://dashboard.alchemy.com> | Used ahead of QuickNode for Robinhood Chain transactions (`chain 4663`). |
| **QuickNode** *(optional)* | `QUICKNODE_RH_API_URL` | <https://www.quicknode.com> | Alternative/backup transaction endpoint for Robinhood Chain. Note: `eth_getLogs` on QuickNode Robinhood Chain plans is limited to ~5 blocks per call — keep Envio HyperSync for bulk logs. |

Public RPC defaults are already preconfigured (`RH_RPC_URL=https://rpc.mainnet.chain.robinhood.com`,
`RH_RPC_URL_BLOCKS=https://robinhood-rpc.publicnode.com`).

### Optional: Elysium L2 (`ELY_ENABLED=1`)

Off by default. To index and trade Elysium L2 (Montra + plain Uniswap v4, settled in HYPE on chain `99901`):

| Service | Env variable | Signup URL | Tier & notes |
|---|---|---|---|
| **Envio HyperSync** | `ENVIO_API_TOKEN` | <https://envio.dev/app/api-tokens> | Same token as Robinhood Chain; shares the `ENVIO_HYPERSYNC_RPM` rate limit. |
| **Dedicated tx RPC** *(optional)* | `ELY_RPC_URL_TX` | Provider of your choice | Defaults to `https://rpc.montramarkets.xyz` (blocks fallback: `https://elysium.drpc.org`). |

### Optional: Hyperliquid Perpetuals (`HL_ENABLED=1`)

Off and paper-only by default (`HL_ENABLED=0`, `HL_LIVE_ENABLED=0`):

| Service | Env variable | Signup URL | Security rule |
|---|---|---|---|
| **Hyperliquid API / Agent Wallet** | `HL_WALLET_ADDRESS`, `HL_PRIVATE_KEY` | <https://app.hyperliquid.xyz/API> | **Always** create a delegated API/agent wallet without withdrawal permissions. Never place your main wallet's private key in `.env`. |

---

## 4. Paper vs Live Trading (Safe Default)

Out of the box, **live flags are ON** (`LIVE_ENABLED=1`, `LIVE_WITHOUT_HANDOVER=1`, `RH_LIVE_ENABLED=1`,
`ELY_LIVE_ENABLED=1`), while the bot wallets are **empty**.

- **Empty wallet = Paper trading.** While a wallet holds no funds (or before its key is created), that chain safely
  runs in paper mode and displays its status in the dashboard.
- **Funded wallet = Live trading.** As soon as you send funds to the bot wallet (`0.5 SOL` recommended start for
  Solana), the engine automatically begins signing live trades within your risk caps and pre-sign checks.
- **Permanent paper-only mode:** Set `LIVE_ENABLED=0` (and/or `RH_LIVE_ENABLED=0`, `ELY_LIVE_ENABLED=0`) in `.env`
  and run `docker compose up -d --force-recreate fly` (or pick the **Paper only** preset in the tray launcher).

Always remember: editing `.env` requires **`docker compose up -d --force-recreate fly`**. A plain
`docker compose restart fly` keeps the old environment variables from when the container was created.

---

## 5. Wallet Creation, Backups & Withdrawal Allowlists

Create wallets using the tray launcher's **Wallets & Allowlists** tab or via CLI (never add an empty
`BOT_PRIVATE_KEY=` line to `.env` — wallet generators refuse to overwrite any existing line):

```bash
docker compose exec fly fly-trader wallet new       # Solana (writes BOT_PRIVATE_KEY)
docker compose exec fly fly-trader rh-wallet new    # Robinhood Chain (writes RH_BOT_PRIVATE_KEY + RH_BOT_ADDRESS)
docker compose exec fly fly-trader ely-wallet new   # Elysium (writes ELY_BOT_PRIVATE_KEY + ELY_BOT_ADDRESS)
```

After generating a wallet, run `docker compose up -d --force-recreate fly` so the running container loads it.

> **Backup warning:** `.env` holds the **only** copy of your bot wallet private key(s).
> - Back it up immediately to an **offline USB drive** or an encrypted **password manager**.
> - **Never** store `.env` in OneDrive, iCloud Drive, Dropbox, Google Drive, or any folder synced to the cloud
>   (on Windows and macOS, `Desktop` and `Documents` are often cloud-synced).
> - Keep file permissions restricted (`chmod 600 .env` on macOS/Linux; owner-only ACL on Windows — the launcher sets
>   this automatically).

**Withdrawal allowlists:** To withdraw funds from the dashboard's **Safety & wallet** page, list only your own
trusted wallet addresses in `.env`:

- `FUNDING_ADDRESSES` — comma-separated Solana public keys
- `RH_FUNDING_ADDRESSES` — comma-separated EVM addresses (`0x...`) for Robinhood Chain
- `ELY_FUNDING_ADDRESSES` — comma-separated EVM addresses (`0x...`) for Elysium

---

## 6. Safe LAN Access (Dashboard Has No Login)

The dashboard has **no login** — anyone who can load it can stop workers, clear the kill switch, and trigger
allowlisted withdrawals. By default it binds only to `127.0.0.1:8501`.

**Never expose port 8501 to the internet or forward it on your router.**

To reach it from another device on a **trusted home network or VPN (e.g., Tailscale)**:

1. Set in `.env`:
   ```env
   CONSOLE_PUBLISH=0.0.0.0
   CONSOLE_ALLOWED_HOSTS=192.168.1.20
   ```
   (Replace `192.168.1.20` with your host's LAN IP, hostname, or Tailscale domain; comma-separate multiple names.)
2. Apply:
   ```bash
   docker compose up -d --force-recreate fly
   ```
3. Allow port `8501` only on Private/LAN firewall profiles.

---

## 7. Automatic Updates & Restart-Required Notices

When `AUTO_UPDATE=1` (default), the container checks Hugging Face every hour for **signed** releases verified against
`release/allowed_signers`. Valid releases install automatically, run `bootstrap.sh`, and restart the dashboard in
place (usually ~1 minute). Bad or unsigned releases are refused, and failed updates automatically roll back.

**When a host restart or rebuild is required:** An in-container self-update cannot rebuild the Docker image or reload
changes to `Dockerfile`, `.dockerignore`, `docker-compose*.yml`, or `docker/entrypoint.sh`. When an update touches
those files (or when `AUTO_UPDATE=0` and a newer release exists), `data/autoupdate_status.json` and the desktop tray
launcher's status bar instruct you to **Rebuild & Restart** (or run `git pull && docker compose up -d --build`).

Always check open positions before restarting or rebuilding:

```bash
docker compose exec fly fly-trader check-restart-safety
```

The command exits `0` only when no live open position is within 60 minutes of scheduled exit (or has an unknown exit
time) and no live orders/intents/txs are in flight. The tray launcher runs this check automatically before every
restart or stop.

---

## 8. Diagnostics (`fly-trader doctor`)

Run the built-in health checker at any time (never prints secret values):

```bash
docker compose exec fly fly-trader doctor
docker compose exec fly fly-trader doctor --json
docker compose exec fly fly-trader doctor --offline
```

It validates `.env` formatting/permissions/line endings, API keys and RPC chain IDs, wallet-skill table SHA-256,
release signing keys, available RAM/disk, database connectivity, worker heartbeats, update/restart state, and
open-position restart safety.

---

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `wallet new` refuses (`BOT_PRIVATE_KEY` exists) | Delete any blank `BOT_PRIVATE_KEY=` line in `.env` (never delete a key that holds funds!). |
| Key edited in `.env` had no effect | Run `docker compose up -d --force-recreate fly` — `restart` keeps old env vars. |
| Single-file `.env` mount out of sync | Always edit `.env` in place (or via the launcher/`install.sh`), never via atomic rename editors; run `docker compose up -d --force-recreate fly`. |
| `host '...' is not allowed` | Add the hostname/IP you opened in the browser to `CONSOLE_ALLOWED_HOSTS`, then recreate `fly`. |
| `exec /app/docker/entrypoint.sh: ...` | File has Windows CRLF line endings. Re-clone inside WSL/Linux or convert `docker/*.sh` to LF. |
| Robinhood / Elysium backfill stalls | Check `ENVIO_API_TOKEN` with `fly-trader doctor` and confirm `ENVIO_HYPERSYNC_RPM` stays within your Envio plan. |
| Tray launcher warns "Update requires rebuild" | Click **Rebuild & Restart** (or run `git pull && docker compose up -d --build`) once no live position is within 60 min of exit. |
| Dashboard unreachable | Run `docker compose ps` and `docker compose logs --tail 80 fly`. First boot downloads ~300 MB and takes a few minutes. |
