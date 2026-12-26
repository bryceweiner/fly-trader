# fly-trader Desktop Tray Launcher

A lightweight **native Qt (PySide6)** system tray app and `.env` configurator for Windows and macOS. It intentionally
does **not** bundle Chromium — clicking **Open Dashboard** launches `http://127.0.0.1:8501` in your normal web browser.

This subproject has its own `pyproject.toml` so GUI libraries are never installed inside the trading Docker image.

## Features

- **Automatic prerequisite gate:** on startup (and via **Check Prerequisites**), checks Docker, Docker Compose v2,
  whether Docker is running, Git, and WSL 2 (on Windows). If anything required is missing or stopped, a modal window
  pops up blocking launch until installed — with direct clickable download links and copyable install commands.
- **System tray icon** with live health indicator (green / amber / red / gray), Open Dashboard, Pause/Resume Entries,
  Start / Stop / Restart / Rebuild, Copy Redacted Diagnostics, Launch at Login, Quit Tray (keep trading), and Stop & Quit.
- **Auto-update & restart-required status bar:** reads `data/autoupdate_status.json`, `/api/topic/meta`, and Hugging Face
  `release.json`. When a signed update changes Docker build/compose/entrypoint files (or when `AUTO_UPDATE=0` and a newer
  release exists), the status bar displays a clear action banner and button instructing you to restart or rebuild.
- **Inode-safe native `.env` editor:** rewrites `.env` in place (preserving its inode for Docker's single-file
  `./.env:/app/.env` bind mount), enforces LF endings, sets `chmod 0600` (POSIX) or owner-only ACL (`icacls`, Windows),
  preserves comments and unknown keys, validates inputs, and displays a masked diff before saving.
- **Live key & RPC tests:** tests Helius, Jupiter, Signer RPC, Envio HyperSync, Alchemy RH, QuickNode RH, and Elysium
  RPC without logging secrets.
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

## Building packages

- **macOS (unsigned dev build):** `./build_macos.sh` → `dist/fly-trader Launcher.app` + `dist/fly-trader-Launcher-macOS.dmg`
- **macOS (signed + notarized + stapled):**
  ```bash
  MACOS_SIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)" \
  APPLE_NOTARY_PROFILE="fly-trader-notary" \
  ./build_macos.sh
  ```
  (Or pass `APPLE_NOTARY_KEY_PATH`, `APPLE_NOTARY_KEY_ID`, and `APPLE_NOTARY_ISSUER_ID` instead of `APPLE_NOTARY_PROFILE`.)
- **Windows:** `.\build_windows.ps1` → `dist\fly-trader-launcher.exe` (Windows code signing is applied at distribution
  time)

CI workflow: [`.github/workflows/launcher-build.yml`](../.github/workflows/launcher-build.yml).

## Tests

```bash
cd launcher
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q
```
