"""PyInstaller entry script (runs package entry point without relative-import failures)."""
from __future__ import annotations

from fly_launcher.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
