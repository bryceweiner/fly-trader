"""Entry point for ``python -m fly_launcher`` and packaged binaries."""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path


def _log_fatal(exc: BaseException) -> None:
    try:
        if sys.platform == "darwin":
            log_path = Path.home() / "Library" / "Logs" / "fly-trader-launcher.log"
        elif os.name == "nt":
            base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
            log_path = base / "fly-trader-launcher" / "launcher.log"
        else:
            log_path = Path.home() / ".local" / "state" / "fly-trader-launcher" / "launcher.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(traceback.format_exc() + "\n")
    except Exception:
        pass


def main() -> int:
    try:
        from fly_launcher.app import run
        return run(sys.argv[1:])
    except Exception as exc:
        _log_fatal(exc)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
