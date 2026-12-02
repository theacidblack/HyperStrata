"""Entry point: python -m hyperlab [--check] [--self-test]."""

from __future__ import annotations

import argparse

from . import brand, terminal
from .app import PAGE_NAMES, HyperLab


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hyperlab", description=f"{brand.FAMILY} lab")
    parser.add_argument(
        "--check",
        action="store_true",
        help="print the page names and exit 0",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run the offscreen self-tests and exit 0 when they pass",
    )
    args = parser.parse_args(argv)
    if args.check:
        for name in PAGE_NAMES:
            print(name)
        return 0
    if args.self_test:
        from . import selfcheck

        return selfcheck.run()
    terminal.prepare(brand.TITLE)
    try:
        HyperLab().run()
    finally:
        terminal.restore()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
