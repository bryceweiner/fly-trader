"""Entry point for ``python -m fly_launcher`` and packaged binaries."""
from __future__ import annotations

import sys


def main() -> int:
    from .app import run
    return run(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
