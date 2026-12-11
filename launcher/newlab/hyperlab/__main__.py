"""Entry point: python -m hyperlab [--check] [--self-test]."""

from __future__ import annotations

import argparse

from . import brand, terminal, termtheme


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
        from .app import PAGE_NAMES

        for name in PAGE_NAMES:
            print(name)
        return 0
    if args.self_test:
        from . import selfcheck

        return selfcheck.run()
    terminal.prepare(brand.TITLE)
    from .app import HyperLab
    # Keep the UI thread on the reserved low cores while the engine has the rest.
    from .services import cpu_affinity

    cpu_affinity.pin_ui_thread(say=print)
    # Ask the terminal for its own background once, before the first frame, so
    # a white or pale host gets the dark-on-light ramp instead of invisible
    # white text.  A silent terminal keeps the shipped dark ramp.
    from .tokens import palette

    palette.set_light(termtheme.light_mode())
    try:
        HyperLab().run()
    finally:
        terminal.restore()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
