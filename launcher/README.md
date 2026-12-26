# fly-trader App Console (Desktop Tray Launcher)

A lightweight **native Qt (`PySide6-Essentials`)** system tray app and `.env` configurator for macOS and Windows.
It intentionally does **not** bundle Chromium — it uses the **FlyWire central brain** icon from `fly-trader.app` and
keeps two clearly separated windows:

- **App Console** (this desktop window, accessible from the menu bar / system tray → **Open App Console…**): Start,
  Stop, Restart, Recreate, Rebuild, API keys with per-key **Help** guides, `.env` settings, wallets & QR codes,
  prerequisite checks, Doctor diagnostics, container logs, and restart-required update alerts. Closing the App Console
  only hides it to the tray — trading keeps running.
- **Dashboard** (your regular web browser at `http://127.0.0.1:8501`): live trades, PnL, 3D fly brain visualization,
  Safety & wallet controls, and worker status.

This subproject has its own `pyproject.toml` so GUI libraries are never installed inside the trading Docker image.

## Features

- **Automatic prerequisite gate:** checks Git, Docker, Docker Compose v2, whether Docker is running, and WSL 2 (on
  Windows) on startup and via **Check Prerequisites**. Missing required items block launch with direct clickable
  download links and copyable install commands.
- **First-run folder setup (`RepoSetupDialog`):** replaces bare folder pickers with a clear prompt to select an existing
  `distribution` checkout or click **Clone fly-trader Here** with live monotonic **`Downloading x%`** progress from
  `git clone --progress` (plus cloud-sync folder warnings).
- **Per-key `Help` buttons:** every API key and RPC field (in both Wizard Step 3 and **API Keys & RPCs**) has a
  **Help** button next to **Show** with the official provider URL, step-by-step instructions, and security caveats.
- **First-run App Console vs Dashboard guide:** a one-time welcome dialog appears right after entering your API keys
  (reopen anytime via **Quick Guide** in **Status & Controls**).
- **Auto-update & restart-required status bar:** reads `data/autoupdate_status.json`, `/api/topic/meta`, and Hugging Face
  `release.json`, showing a clear action banner whenever a signed update requires a host restart or rebuild.
- **Inode-safe native `.env` editor:** rewrites `.env` in place (preserving its inode for Docker's single-file
  `./.env:/app/.env` bind mount), enforces LF endings, sets `chmod 0600` (POSIX) or owner-only ACL (`icacls`, Windows),
  preserves comments and unknown keys, validates inputs, and displays a masked diff before saving.
- **Wallets & withdrawal allowlists:** generates missing Solana/RH/ELY wallets via the container CLI (never overwrites
  existing keys), masks private keys with an explicit 30-second reveal confirmation, renders sharp deposit QR codes, and
  warns against cloud-synced backup folders.
- **Open-position restart guard:** queries `fly-trader check-restart-safety --json` across all chains before stopping,
  restarting, recreating, or rebuilding, blocking casual restarts when live positions are within 60 minutes of exit (or
  unknown / in flight).

## Running from source

```bash
cd launcher
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m fly_launcher
```

Set `FLY_TRADER_REPO=/path/to/fly-trader` if launching from outside the repository directory.

## Building packages locally

- **macOS (unsigned dev build):** `./build_macos.sh` → `dist/fly-trader Launcher.app` + `dist/fly-trader-Launcher-macOS.dmg`
- **macOS (signed + notarized + stapled):**
  ```bash
  MACOS_SIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)" \
  APPLE_NOTARY_PROFILE="fly-trader-notary" \
  ./build_macos.sh
  ```
  (Or pass `APPLE_NOTARY_KEY_PATH`, `APPLE_NOTARY_KEY_ID`, and `APPLE_NOTARY_ISSUER_ID` instead of `APPLE_NOTARY_PROFILE`.)
- **Windows:** `.\build_windows.ps1` → `dist\fly-trader-launcher.exe` (Windows code signing pending)

## Signed macOS Release via GitHub Actions

Workflow: [`.github/workflows/launcher-build.yml`](../.github/workflows/launcher-build.yml).

### One-time repository secrets (`Settings → Secrets and variables → Actions`)

Add these 6 secrets on `bryceweiner/fly-trader` (never commit them):

| Secret | Value |
|---|---|
| `MACOS_CERT_P12_BASE64` | Base64 of your exported Developer ID Application `.p12` (`base64 -i devid.p12 \| tr -d '\n' \| pbcopy`) |
| `MACOS_CERT_PASSWORD` | Password set when exporting `devid.p12` |
| `MACOS_SIGN_IDENTITY` | Exact identity string, e.g. `Developer ID Application: Your Name (TEAMID)` |
| `APPLE_NOTARY_KEY_BASE64` | Base64 of `AuthKey_<KEYID>.p8` (`base64 -i AuthKey_<KEYID>.p8 \| tr -d '\n' \| pbcopy`) |
| `APPLE_NOTARY_KEY_ID` | 10-character App Store Connect API Key ID |
| `APPLE_NOTARY_ISSUER_ID` | App Store Connect Issuer UUID |

### Publishing a release

Push a tag matching `launcher-v*` (or run **Actions → Build & Release Launcher → Run workflow** with `release_tag`):

```bash
git tag launcher-v0.1.0
git push public launcher-v0.1.0
```

Release tags **fail fast** if any required macOS signing/notarization secret is missing (never silently publish an
unsigned macOS DMG on a tag). The workflow builds, signs, notarizes, staples, generates `SHA256SUMS.txt`, and publishes
`fly-trader-Launcher-macOS.dmg`, `fly-trader-launcher.exe`, and `SHA256SUMS.txt` to GitHub Releases.

## Tests

```bash
cd launcher
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q
```
