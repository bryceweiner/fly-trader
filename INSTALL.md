# Installing fly-trader on Windows (Docker)

> **This software signs real transactions from a wallet you fund. It can lose everything in that wallet, quickly.**
> Run it only with money you can lose entirely, on a wallet used for nothing else. Read
> [the distribution README](README.md) and the full [Setup & Account Guide](docs/SETUP_GUIDE.md) first.

You end up with two containers in Docker Desktop (PostgreSQL and the trader), the **App Console** (system tray
window for Start/Stop/Settings/Logs), and the **Dashboard** in your browser at <http://127.0.0.1:8501>.

**Easiest option:** Follow the step-by-step [Downloads & Setup](https://fly-trader.app/downloads.html) page to install
Git, WSL 2, Docker Desktop, and save your API keys — then download the **fly-trader App Console** from
[GitHub Releases](https://github.com/bryceweiner/fly-trader/releases/latest) (see [`launcher/README.md`](launcher/README.md)).
It verifies prerequisites with direct links, clones `distribution` with live `Downloading x%` progress, includes per-key
**Help** buttons, checks open positions before restarting, and shows a quick App Console vs Dashboard guide after setup.

**CLI option:** Steps 1 and 2 install WSL 2 and Docker Desktop. After that, every command runs in an **Ubuntu
terminal**, not in PowerShell, and `./install.sh` does the rest.

## What you need

- Windows 11, or Windows 10 22H2, 64-bit ([Docker's current list](https://docs.docker.com/desktop/setup/install/windows-install/)).
- Virtualization turned on: Task Manager → Performance → CPU shows **Virtualization: Enabled** (turn on Intel VT-x or
  AMD SVM in UEFI/BIOS if not).
- 16 GB of memory recommended. ~5 GB free disk (Robinhood Chain adds ~30 GB when enabled).
- A [Helius](https://dashboard.helius.dev) API key (free tier works) and a [Jupiter](https://portal.jup.ag) API key.
  Optional: an [Envio HyperSync](https://envio.dev/app/api-tokens) token if enabling Robinhood Chain or Elysium.
- Optional: 0.5 SOL you are prepared to lose (an empty wallet safely trades paper by default).

## 1. Install WSL 2 and Ubuntu

Open **PowerShell as Administrator**:

```powershell
wsl --install
```

Restart when asked. Open Ubuntu from the Start menu and choose a Linux username and password. If WSL was already
installed, run `wsl --update` and `wsl --install -d Ubuntu`. `wsl -l -v` must show Ubuntu on VERSION **2**.

## 2. Install Docker Desktop

Download it from [docker.com](https://www.docker.com/products/docker-desktop/), or run in PowerShell:

```powershell
winget install -e --id Docker.DockerDesktop
```

Keep **Use WSL 2 instead of Hyper-V** enabled. In Docker Desktop Settings:

- **Resources → WSL integration**: turn on **Ubuntu**, then **Apply & restart**.
- **General**: keep **Start Docker Desktop when you sign in** on, so the trader comes back after a reboot.

**Memory (if your PC has less than 32 GB):** Create `$env:USERPROFILE\.wslconfig` with:

```ini
[wsl2]
memory=12GB
```

(Leave ~4 GB for Windows.) Then run `wsl --shutdown` in PowerShell and restart Docker Desktop.

## 3. Download fly-trader

Open **Ubuntu** from the Start menu:

```bash
cd ~
git clone -b distribution https://github.com/bryceweiner/fly-trader.git
cd fly-trader
```

Keep it in your Ubuntu home folder (`~`), not under `/mnt/c/...`. If you must run outside WSL 2, layer
`docker/compose.volumes.yml` (see [docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md)).

## 4. Run the installer

```bash
./install.sh
```

It checks every required tool (and prints direct download links plus offers to open the page if anything is missing),
validates your Helius and Jupiter keys, optionally asks whether to enable Robinhood Chain or Elysium
(with Envio token validation), detects NVIDIA GPUs, builds and starts the containers, waits until healthy, creates
your bot wallet(s), recreates the container so the new `.env` values load, runs `fly-trader doctor --offline`, and
opens the dashboard in your browser.

It is safe to re-run: existing keys, wallets, and data are preserved.

## 5. Back up `.env`

**`.env` holds the only copy of your bot wallet key(s).** Run `explorer.exe .` and copy `.env` to a USB drive or save
the private key line(s) in an encrypted password manager. **Never** copy `.env` into OneDrive, iCloud Drive, Dropbox,
or Google Drive (`Desktop`, `Documents`, and `Pictures` are often cloud-synced).

## 6. Paper vs live trading

Live trading flags default to ON (`LIVE_ENABLED=1`, `LIVE_WITHOUT_HANDOVER=1`), **but while a wallet is empty it
trades paper**. When you are ready for live trading, send **0.5 SOL** to the address printed by `install.sh`
(`docker compose exec fly fly-trader wallet show`).

For permanent paper-only trading, set `LIVE_ENABLED=0` in `.env` and run `docker compose up -d --force-recreate fly`.

## Day to day

From `~/fly-trader` in Ubuntu:

| Want to | Do |
|---|---|
| Run diagnostics | `docker compose exec fly fly-trader doctor` |
| Check restart safety | `docker compose exec fly fly-trader check-restart-safety` |
| See logs | `docker compose logs -f fly` (**Ctrl+C** exits log tail only) |
| Pause new entries | Safety & wallet → **Pause entries**, or `docker compose exec fly fly-trader pause-entries` |
| Change a setting | `nano .env`, then `docker compose up -d --force-recreate fly` |
| Stop everything | `docker compose down` (**open positions stay open in the wallet** until started again) |
| Update / rebuild | Signed updates install hourly inside Docker; when a rebuild is required, run `git pull && docker compose up -d --build` |
| Reset database & data | `docker compose down -v && sudo rm -rf data/` (`.env` stays intact) |

See [docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md) for safe LAN access, all optional providers, withdrawal allowlists,
GPU setup, and troubleshooting.
