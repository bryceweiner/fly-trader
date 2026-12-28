#!/usr/bin/env bash
# Build macOS .app bundle + .dmg for fly-trader Launcher.
#
# Unsigned dev build:
#   ./build_macos.sh
#
# Signed build (local Keychain identity):
#   MACOS_SIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)" ./build_macos.sh
#
# Signed + notarized + stapled build (choose ONE notary method):
#   Option 1 — Keychain profile (recommended on macOS):
#     MACOS_SIGN_IDENTITY="Developer ID Application: ..." \
#     APPLE_NOTARY_PROFILE="fly-trader-notary" \
#     ./build_macos.sh
#   Option 2 — App Store Connect API key (.p8):
#     MACOS_SIGN_IDENTITY="Developer ID Application: ..." \
#     APPLE_NOTARY_KEY_PATH="$HOME/Downloads/AuthKey_XXXXXXXXXX.p8" \
#     APPLE_NOTARY_KEY_ID="XXXXXXXXXX" \
#     APPLE_NOTARY_ISSUER_ID="xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx" \
#     ./build_macos.sh
set -euo pipefail
cd "$(dirname "$0")"

APP="dist/fly-trader Launcher.app"
DMG="dist/fly-trader-Launcher-macOS.dmg"
ENTITLEMENTS="entitlements.plist"
IDENTITY="${MACOS_SIGN_IDENTITY:-}"
KEYCHAIN_ARGS=()
if [ -n "${MACOS_KEYCHAIN:-}" ]; then
  KEYCHAIN_ARGS=(--keychain "$MACOS_KEYCHAIN")
fi

# 1. Build .app via PyInstaller inside isolated launcher venv
if command -v uv >/dev/null 2>&1; then
  [ -d .venv ] || uv venv .venv --python 3.13
  uv pip install --python .venv/bin/python -e ".[dev]"
  .venv/bin/pyinstaller --clean --noconfirm fly_trader_launcher.spec
else
  [ -d .venv ] || python3 -m venv .venv
  .venv/bin/pip install -e ".[dev]"
  .venv/bin/pyinstaller --clean --noconfirm fly_trader_launcher.spec
fi

[ -d "$APP" ] || { echo "Expected bundle missing: $APP" >&2; exit 1; }

# 2. Bottom-up Developer ID signing (never rely on --deep alone for notarization)
if [ -n "$IDENTITY" ]; then
  echo "==> Signing nested binaries and frameworks with: $IDENTITY"
  sign_nested() {
    local target=$1
    codesign --force --options runtime --timestamp \
      --sign "$IDENTITY" "${KEYCHAIN_ARGS[@]}" "$target"
  }

  # Sign nested .dylib, .so, and standalone Mach-O executables (deepest paths first, portable on BSD macOS)
  # Entitlements are applied only to the main executable below, never to nested libraries.
  while IFS= read -r -d '' f; do
    sign_nested "$f"
  done < <(python3 - "$APP" <<'PY'
import os, subprocess, sys
app = sys.argv[1]
main_bin = os.path.normpath(os.path.join(app, "Contents", "MacOS", "fly-trader-launcher"))
targets = []
for root, _, files in os.walk(os.path.join(app, "Contents")):
    for name in files:
        full = os.path.normpath(os.path.join(root, name))
        if full == main_bin or os.path.islink(full):
            continue
        if name.endswith((".dylib", ".so")):
            targets.append(full)
        elif os.access(full, os.X_OK):
            out = subprocess.check_output(["file", "-b", "--", full], text=True)
            if "Mach-O" in out:
                targets.append(full)
targets.sort(key=lambda p: (p.count(os.sep), len(p)), reverse=True)
for t in targets:
    sys.stdout.buffer.write(t.encode("utf-8") + b"\0")
PY
)

  # Sign nested .framework and .app bundles (deepest first, without main-app entitlements)
  while IFS= read -r -d '' d; do
    codesign --force --options runtime --timestamp \
      --sign "$IDENTITY" "${KEYCHAIN_ARGS[@]}" "$d"
  done < <(find "$APP/Contents" -depth -type d \( -name "*.framework" -o -name "*.app" \) -print0)

  # Sign main executable and outer .app bundle (outer bundle signing sets entitlements on the main executable)
  codesign --force --options runtime --timestamp --entitlements "$ENTITLEMENTS" \
    --sign "$IDENTITY" "${KEYCHAIN_ARGS[@]}" "$APP/Contents/MacOS/fly-trader-launcher"
  codesign --force --options runtime --timestamp --entitlements "$ENTITLEMENTS" \
    --sign "$IDENTITY" "${KEYCHAIN_ARGS[@]}" "$APP"

  echo "==> Verifying .app signature"
  codesign --verify --deep --strict --verbose=2 "$APP"
else
  echo "==> MACOS_SIGN_IDENTITY not set — leaving bundle unsigned"
fi

# 3. Package into drag-and-drop compressed .dmg
echo "==> Packaging $DMG"
rm -f "$DMG"
STAGE=$(mktemp -d -t fly-dmg)
trap 'rm -rf "$STAGE"' EXIT
cp -R "$APP" "$STAGE/"
ln -s /Applications "$STAGE/Applications"
hdiutil create -volname "fly-trader Launcher" -srcfolder "$STAGE" -ov -format UDZO "$DMG" >/dev/null

if [ -n "$IDENTITY" ]; then
  codesign --force --timestamp --sign "$IDENTITY" "${KEYCHAIN_ARGS[@]}" "$DMG"
fi

# 4. Notarize + staple when credentials are provided
NOTARY_ARGS=()
if [ -n "${APPLE_NOTARY_PROFILE:-}" ]; then
  NOTARY_ARGS=(--keychain-profile "$APPLE_NOTARY_PROFILE")
  if [ -n "${MACOS_KEYCHAIN:-}" ]; then
    NOTARY_ARGS+=(--keychain "$MACOS_KEYCHAIN")
  fi
elif [ -n "${APPLE_NOTARY_KEY_PATH:-}" ] && [ -n "${APPLE_NOTARY_KEY_ID:-}" ] && [ -n "${APPLE_NOTARY_ISSUER_ID:-}" ]; then
  NOTARY_ARGS=(--key "$APPLE_NOTARY_KEY_PATH" --key-id "$APPLE_NOTARY_KEY_ID" --issuer "$APPLE_NOTARY_ISSUER_ID")
fi

if [ -n "$IDENTITY" ] && [ "${#NOTARY_ARGS[@]}" -gt 0 ]; then
  echo "==> Submitting $DMG for Apple notarization (waiting for result)..."
  xcrun notarytool submit "$DMG" "${NOTARY_ARGS[@]}" --wait
  echo "==> Stapling notarization ticket"
  xcrun stapler staple "$DMG"
  xcrun stapler validate "$DMG"
  xcrun stapler staple "$APP"
  xcrun stapler validate "$APP"
  echo "==> Gatekeeper assessment"
  spctl --assess --type open --context context:primary-signature -vv "$DMG"
  spctl --assess --type execute -vv "$APP"
else
  echo "==> Skipping notarization (set APPLE_NOTARY_PROFILE or APPLE_NOTARY_KEY_PATH/KEY_ID/ISSUER_ID to notarize)"
fi

echo "==> Done:"
ls -lh "$APP" "$DMG"
