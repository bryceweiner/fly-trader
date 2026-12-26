"""Launch-at-login registration for macOS (LaunchAgent plist) and Windows (HKCU Run registry)."""
from __future__ import annotations

import os
import plistlib
import shlex
import sys
from pathlib import Path

APP_LABEL = "app.flytrader.launcher"
WIN_VALUE_NAME = "FlyTraderLauncher"


def launch_command() -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--tray-only"]
    return [sys.executable, "-m", "fly_launcher", "--tray-only"]


def macos_plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{APP_LABEL}.plist"


def build_macos_plist(args: list[str] | None = None) -> bytes:
    payload = {
        "Label": APP_LABEL,
        "ProgramArguments": list(args if args is not None else launch_command()),
        "RunAtLoad": True,
        "KeepAlive": False,
    }
    return plistlib.dumps(payload, fmt=plistlib.FMT_XML)


def format_windows_run_command(args: list[str] | None = None) -> str:
    parts = list(args if args is not None else launch_command())
    return " ".join(f'"{p}"' if (" " in p or "\t" in p) else p for p in parts)


def is_enabled() -> bool:
    if sys.platform == "darwin":
        return macos_plist_path().is_file()
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run", 0, winreg.KEY_READ) as k:
                winreg.QueryValueEx(k, WIN_VALUE_NAME)
                return True
        except OSError:
            return False
    return False


def set_enabled(enabled: bool) -> tuple[bool, str]:
    if sys.platform == "darwin":
        p = macos_plist_path()
        try:
            if enabled:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(build_macos_plist())
                return True, f"Launch at login enabled ({p.name})."
            if p.exists():
                p.unlink()
            return True, "Launch at login disabled."
        except OSError as e:
            return False, f"Could not update LaunchAgent: {e}"
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run", 0, winreg.KEY_SET_VALUE) as k:
                if enabled:
                    winreg.SetValueEx(k, WIN_VALUE_NAME, 0, winreg.REG_SZ, format_windows_run_command())
                    return True, "Launch at login enabled (HKCU Run)."
                try:
                    winreg.DeleteValue(k, WIN_VALUE_NAME)
                except FileNotFoundError:
                    pass
                return True, "Launch at login disabled."
        except OSError as e:
            return False, f"Could not update registry: {e}"
    return False, f"Launch at login is not configured automatically on {sys.platform} ({shlex.join(launch_command())})."
