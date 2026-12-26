# fly-trader — distribution

**A fruit-fly connectome that trades memecoins with your money: on Solana, and optionally on Robinhood Chain or Elysium.**

> ## ⚠️ Read this first
>
> This software signs real transactions from a wallet you fund. It buys tokens that graduated from pump.fun (and, if
> enabled, Pons on Robinhood Chain or Montra on Elysium), holds them for hours, and sells. **It can lose everything in
> that wallet, quickly.** The model was trained on historical data; the market it trades is adversarial and changes.
> Nothing here is a claim of profit or financial advice. Run it only with money you can lose entirely, on a dedicated
> wallet used for nothing else. MIT licence — no warranty of any kind. See [LICENSE](LICENSE).

Links: [fly-trader.app](https://fly-trader.app) · [Downloads & Step-by-Step Install](https://fly-trader.app/downloads.html) ·
[X Community](https://x.com/i/communities/2038854012578173030) ·
[Complete Setup & Account Guide](docs/SETUP_GUIDE.md) · [Windows WSL 2 Guide](INSTALL.md) ·
[App Console (`launcher/`)](launcher/README.md)

This is the ready-to-run branch: the trading engine, its browser console, trained models, the connectome, and an
optional native desktop tray launcher.

## What it does

- Every minute it scores every eligible token that graduated at least six hours ago, from live 1-minute candles.
- The fly — the FlyWire *Drosophila* central brain (41,756 neurons) as a rate network on its real signed synapses —
  scores each token with the selector's predicted net return, and its mushroom body's KC→MBON synapses learn from
  realized trade rewards to adjust and veto entries.
- **Every transaction is checked before it is signed** (`fly_trader/signer`): Solana swaps use Jupiter Metis routes
  only, simulate before signing, reject unexpected debits/recipients/holdings changes, and enforce per-trade, daily,
  and per-minute caps.
- **Live is enabled by default, safe while empty:** `LIVE_ENABLED=1` and `LIVE_WITHOUT_HANDOVER=1` ship enabled, so
  while a bot wallet is **empty** that chain trades **paper**; once funded, it automatically trades the wallet live
  within your risk rails. Set `LIVE_ENABLED=0` (or `RH_LIVE_ENABLED=0` / `ELY_LIVE_ENABLED=0`) for permanent paper-only
  trading.
- **Rails:** 20 % drawdown from peak halts entries and sells open positions (`KILL_SWITCH_DRAWDOWN=0.20`,
  `KILL_SWITCH_LIQUIDATE=1`); repeated tx failures trip a circuit breaker; stale feeds halt entries.
- **Watch it think:** The Overview page renders the fly's 3D brain lit by the minute's scoring and learned synapse
  updates.

## Requirements

- **Docker** with Compose v2 (Desktop on macOS/Windows, Engine on Linux; see [docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md)).
- A [Helius](https://dashboard.helius.dev) API key (free tier works) and a [Jupiter](https://portal.jup.ag) API key.
  Optional: an independent second Solana RPC as `SIGNER_RPC_URL`.
- **16 GB RAM** recommended, **5 GB+ free disk** for Solana only (**40 GB+** if enabling Robinhood Chain).
- Optional: **0.5 SOL** you are prepared to lose (leave wallet empty to stay on paper).

> ### ⚠️ Robinhood Chain & Elysium are opt-in and need an Envio HyperSync token
>
> Both `RH_ENABLED=0` and `ELY_ENABLED=0` default off. To enable either chain, create a token in the
> [Envio dashboard](https://envio.dev/app/api-tokens) (personal accounts get one free), set `ENVIO_API_TOKEN` in `.env`,
> and flip `RH_ENABLED=1` and/or `ELY_ENABLED=1`. Both chains share the `ENVIO_HYPERSYNC_RPM` rate-limit budget.

## Start trading

### Option A — App Console (macOS signed & notarized DMG, Windows EXE)

Follow the guided [Downloads & Step-by-Step Install](https://fly-trader.app/downloads.html) page or grab the latest
release from [GitHub Releases](https://github.com/bryceweiner/fly-trader/releases/latest) (see
[`launcher/README.md`](launcher/README.md)). It checks prerequisites with direct download links, offers one-click
`distribution` cloning with live `Downloading x%` progress, includes per-key **Help** buttons, checks open positions
before restarting, shows restart-required update banners, and introduces the two windows:

- **App Console** (menu bar / system tray icon): Start/Stop/Restart/Rebuild, API keys, `.env`, wallets, logs.
- **Dashboard** (your browser at `http://127.0.0.1:8501`): live trades, PnL, 3D fly brain, Safety & wallet.

### Option B — One-command CLI (`./install.sh`)

```bash
git clone -b distribution https://github.com/bryceweiner/fly-trader.git
cd fly-trader
./install.sh
```

On Windows, install WSL 2 and Docker Desktop first via [INSTALL.md](INSTALL.md).

### Option C — Manual Docker Compose

1. `cp .env.example .env` and fill in `HELIUS_API_KEY` and `JUPITER_API_KEY`.
2. `docker compose up -d --build`
3. Create your bot wallet(s):
   ```bash
   docker compose exec fly fly-trader wallet new
   ```
   **Back up `.env` immediately** to an offline USB drive or password manager (never OneDrive/iCloud/Dropbox).
4. Recreate the container so it loads the wallet key:
   ```bash
   docker compose up -d --force-recreate fly
   ```
5. Open <http://127.0.0.1:8501> in your browser. When ready for live trading, send `0.5 SOL` to the printed address.

## Day to day

| Want to | Do |
|---|---|
| Open dashboard | <http://127.0.0.1:8501> |
| Run full self-check | `docker compose exec fly fly-trader doctor` |
| Check open positions before restart | `docker compose exec fly fly-trader check-restart-safety` |
| Pause new entries | Safety & wallet → **Pause entries**, or `docker compose exec fly fly-trader pause-entries` |
| Clear kill switch | Safety & wallet → **Clear kill switch**, or `docker compose exec fly fly-trader reset-circuit --kill` |
| Apply `.env` edits | `docker compose up -d --force-recreate fly` (plain `restart` keeps old env values) |
| View logs | `docker compose logs -f fly` |
| Stop everything | `docker compose down` (**open positions remain open until restarted**) |
| Reach dashboard on trusted LAN | Set `CONSOLE_PUBLISH=0.0.0.0` and `CONSOLE_ALLOWED_HOSTS=<ip>`, then recreate `fly` (no login — never expose to the internet!) |

## Updates

With `AUTO_UPDATE=1` (default), the container polls Hugging Face
[`bryceweiner/fly-trader`](https://huggingface.co/bryceweiner/fly-trader) hourly for **signed** releases verified
against `release/allowed_signers`. Code and model updates install automatically with rollback on health-check failure.

If a release changes Docker build/compose files (`Dockerfile`, `docker-compose*.yml`, `.dockerignore`) or
`docker/entrypoint.sh`, the updater writes `restart_required` to `data/autoupdate_status.json` (exposed via
`/api/topic/meta`, `fly-trader doctor`, and the tray launcher status bar). Once no live position is within 60 minutes
of exit, run:

```bash
git pull && docker compose up -d --build
```

## Key Settings (`.env`)

| Variable | Shipped | Meaning |
|---|---|---|
| `LIVE_ENABLED` | `1` | Live on when wallet is funded; empty wallet trades paper. Set `0` for paper only. |
| `LIVE_WITHOUT_HANDOVER` | `1` | Selector trades live when funded without waiting for fly handover (`0` waits). |
| `CAPITAL_SOL` | `0.5` | Reference bankroll (also used for paper books) |
| `MAX_POSITION_FRACTION` | `0.10` | Global cap per position (`SOL_MAX_POSITION_FRACTION` defaults to `0.05`) |
| `GAS_RESERVE_SOL` | `0.05` | Never spent |
| `KILL_SWITCH_DRAWDOWN` / `KILL_SWITCH_LIQUIDATE` | `0.20` / `1` | Drawdown from peak that halts and liquidates open positions |
| `RH_ENABLED` / `ELY_ENABLED` | `0` / `0` | Opt-in Robinhood Chain / Elysium L2 (need `ENVIO_API_TOKEN`) |
| `AUTO_UPDATE` | `1` | Hourly signed self-updates inside Docker (`0` disables) |

Full variable reference and GPU instructions: [docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md).

## Also on Hugging Face

- Signed releases & models: [`bryceweiner/fly-trader`](https://huggingface.co/bryceweiner/fly-trader)
- Training corpus dataset: [`bryceweiner/fly-trader-seed`](https://huggingface.co/datasets/bryceweiner/fly-trader-seed)

## Credits

FlyWire consortium, Dorkenwald et al., *Neuronal wiring diagram of an adult brain*, Nature 2024; annotations Schlegel
et al. 2024; synapse signs Shiu et al. 2024. Connectome export: [snedea/flybrain](https://github.com/snedea/flybrain)
(MIT). Market data: [PumpAPI](https://pumpapi.io); routing: [Jupiter](https://jup.ag) (Metis routes only).

[MIT](LICENSE).
