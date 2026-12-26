#!/usr/bin/env bash
# Build an unsigned macOS .app bundle for fly-trader Launcher.
# Signing/notarization with Apple Developer ID will be wired at distribution release time:
#   codesign --deep --force --options runtime --sign "Developer ID Application: ..." "dist/fly-trader Launcher.app"
#   xcrun notarytool submit ... --wait && xcrun stapler staple ...
set -euo pipefail
cd "$(dirname "$0")"

if command -v uv >/dev/null 2>&1; then
  uv venv .venv --python 3.13
  uv pip install --python .venv/bin/python -e ".[dev]"
  .venv/bin/pyinstaller --clean --noconfirm fly_trader_launcher.spec
else
  python3 -m venv .venv
  .venv/bin/pip install -e ".[dev]"
  .venv/bin/pyinstaller --clean --noconfirm fly_trader_launcher.spec
fi

echo "Built unsigned bundle at: $(pwd)/dist/fly-trader Launcher.app"
