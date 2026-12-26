# PyInstaller spec for fly-trader native desktop tray launcher (macOS & Windows, unsigned until distribution).
# Build from launcher/:
#   pyinstaller --clean --noconfirm fly_trader_launcher.spec

import sys
from PyInstaller.utils.hooks import collect_submodules

block_cipher = None
hidden = collect_submodules("fly_launcher") + ["qrcode"]

a = Analysis(
    ["launcher_entry.py"],
    pathex=["."],
    binaries=[],
    datas=[("fly_launcher/assets", "fly_launcher/assets")],
    hiddenimports=hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["PySide6.QtWebEngine", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebChannel", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuickWidgets", "tkinter"],
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

if sys.platform == "darwin":
    exe = EXE(
        pyz, a.scripts, [],
        exclude_binaries=True,
        name="fly-trader-launcher",
        debug=False,
        strip=False,
        upx=False,
        console=False,
        icon="fly_launcher/assets/app_icon.icns",
    )
    coll = COLLECT(exe, a.binaries, a.zipfiles, a.datas, strip=False, upx=False, name="fly-trader-launcher")
    app = BUNDLE(
        coll,
        name="fly-trader Launcher.app",
        icon="fly_launcher/assets/app_icon.icns",
        bundle_identifier="app.flytrader.launcher",
        info_plist={
            "CFBundleDisplayName": "fly-trader Launcher",
            "CFBundleShortVersionString": "0.1.0",
            "LSUIElement": True,  # tray / menu-bar app
            "NSHighResolutionCapable": True,
        },
    )
else:
    exe = EXE(
        pyz, a.scripts, a.binaries, a.zipfiles, a.datas, [],
        name="fly-trader-launcher",
        debug=False,
        strip=False,
        upx=False,
        console=False,
        icon="fly_launcher/assets/app_icon.ico",
    )
