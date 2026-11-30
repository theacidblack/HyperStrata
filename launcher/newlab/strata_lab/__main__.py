"""Entry point: python -m strata_lab [--check]."""

from __future__ import annotations

import argparse

from . import brand
from .app import PAGE_NAMES, StrataLab


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="strata_lab", description=f"{brand.FAMILY} lab")
    parser.add_argument(
        "--check",
        action="store_true",
        help="print the page names and exit 0",
    )
    args = parser.parse_args(argv)
    if args.check:
        for name in PAGE_NAMES:
            print(name)
        return 0
    StrataLab().run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
