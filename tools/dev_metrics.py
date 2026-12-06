"""Read a run's developer log into a table, and name the slow requests.

A run with ``STRATA_DEV_LOG=1`` (the ``engine log`` switch in the lab) writes one
``DEV `` line per request and one ``DEV_RUN `` line at exit.  This tool reads a
log, prints one row per request, then the run totals and two medians.  A request
whose ``ttft_ms`` or ``answer_ms`` is above twice the median of the run is
flagged, because that is the request that shows the bottleneck.

Plain Python, no model, no card, no network.  The formatter is pure so a test
can pin the table without a log file.

Usage:
    python tools/dev_metrics.py hyper-lab/logs/<run>.engine.log
    python tools/dev_metrics.py <log> --strict   # exit 1 when a row is flagged
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path
from typing import Iterable

# The columns worth printing, in the order the engine writes them.  A key the
# engine did not emit is shown as "-" and never crashes the table.
COLUMNS: tuple[str, ...] = (
    "req",
    "asked",
    "reused",
    "read",
    "pp",
    "gen",
    "tg",
    "ttft_ms",
    "answer_ms",
    "draft_ms",
    "drafts_ok",
    "drafts_n",
    "gpu",
    "cpu",
    "swaps",
    "ple_pages",
    "ple_ms",
    "free_vram_mib",
)
FLAG_COLUMNS: tuple[str, ...] = ("ttft_ms", "answer_ms")


def parse_kv(line: str) -> dict[str, str] | None:
    """Split one ``DEV key=value ...`` line.  None when it is not a dev line."""
    text = line.strip()
    if text.startswith("DEV_RUN "):
        text = text[len("DEV_RUN ") :]
    elif text.startswith("DEV "):
        text = text[len("DEV ") :]
    else:
        return None
    pairs: dict[str, str] = {}
    for token in text.split():
        key, sep, value = token.partition("=")
        if not sep or not key:
            continue
        pairs[key] = value
    return pairs or None


def parse_log(text: str) -> tuple[list[dict[str, str]], dict[str, str] | None]:
    """Every request row in order, and the last run line, if there is one."""
    requests: list[dict[str, str]] = []
    run: dict[str, str] | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("DEV_RUN "):
            run = parse_kv(stripped)
        elif stripped.startswith("DEV "):
            row = parse_kv(stripped)
            if row is not None:
                requests.append(row)
    return requests, run


def number(value: str | None) -> float | None:
    """A field as a number, or None.  A missing or non-numeric value is None."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def medians(requests: Iterable[dict[str, str]]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for key in FLAG_COLUMNS:
        values = [number(row.get(key)) for row in requests]
        clean = [value for value in values if value is not None]
        out[key] = statistics.median(clean) if clean else None
    return out


def slow_rows(requests: Iterable[dict[str, str]]) -> list[int]:
    """Indices of the requests above twice the median of TTFT or total time."""
    rows = list(requests)
    limits = medians(rows)
    flagged: list[int] = []
    for index, row in enumerate(rows):
        for key in FLAG_COLUMNS:
            limit = limits.get(key)
            value = number(row.get(key))
            if limit and value is not None and value > 2.0 * limit:
                flagged.append(index)
                break
    return flagged


def _cell(row: dict[str, str], key: str) -> str:
    value = row.get(key)
    return "-" if value is None else value


def render_table(requests: list[dict[str, str]]) -> list[str]:
    """One header line, one line per request, a star on a flagged request."""
    lines = ["idx  " + "  ".join(f"{name:>10}" for name in COLUMNS)]
    flagged = set(slow_rows(requests))
    for index, row in enumerate(requests):
        mark = "*" if index in flagged else " "
        cells = "  ".join(f"{_cell(row, name):>10}" for name in COLUMNS)
        lines.append(f"{mark}{index:<4} " + cells)
    return lines


def render_summary(requests: list[dict[str, str]], run: dict[str, str] | None) -> list[str]:
    """The run totals, the two medians, and the slow rows by index."""
    limits = medians(requests)
    lines: list[str] = []
    if run:
        pairs = " ".join(f"{key}={value}" for key, value in run.items())
        lines.append("run  " + pairs)
    else:
        lines.append("run  -")
    for key in FLAG_COLUMNS:
        value = limits[key]
        lines.append(f"median_{key}  " + ("-" if value is None else f"{value:.1f}"))
    flagged = slow_rows(requests)
    lines.append("slow  " + (", ".join(str(index) for index in flagged) if flagged else "-"))
    return lines


def report(text: str) -> str:
    requests, run = parse_log(text)
    lines = render_table(requests)
    lines.extend(render_summary(requests, run))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read a DEV/DEV_RUN engine log.")
    parser.add_argument("log", type=Path, help="the engine log file")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 when a request is above twice the median",
    )
    args = parser.parse_args(argv)
    text = args.log.read_text(encoding="utf-8", errors="replace")
    requests, _ = parse_log(text)
    if not requests:
        print(f"no DEV lines in {args.log}", file=sys.stderr)
        return 2
    print(report(text))
    if args.strict and slow_rows(requests):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
