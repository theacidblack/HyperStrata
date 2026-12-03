"""Read the run's raw logs as short, readable feed rows.

The Server page used to print the engine log and the server log side by side,
word for word.  A real run then looked like this::

    info  hyper: STRATA_FATTN_Q4: a q4_0 prompt batch through the flash-attention kernel (STRATA_FATTN_Q4=0 k
    load  hyper: load: 0% (warm)
    load  hyper: load: 10% (warm)
    ...

Three things made that hard to read.  The tag was written twice, once by the
server and once by this page.  Ten progress rows said the same thing.  And a
failed start printed the engine's whole option list, about 130 rows, into the
feed.

This module keeps every line but removes those three shapes.  It is a pure
function of the raw lines, so a test can pin it.  Nothing is invented: a line
that this module does not recognise passes through unchanged.

Cleaning, in order:

- an engine stamp ``[hyper] 2026-12-01 19:36:41`` moves to the clock column;
- the ``hyper:`` tag goes, because the row has its own kind column;
- a trailing ``STRATA_X=...`` hint goes, because it is help text, not a fact;
- a leading absolute path keeps only the file name;
- a run of ``load: N% (stage)`` rows becomes one row with the last percentage;
- a ``usage: hyper`` block becomes one row that says the option list printed;
- a request line becomes one short row with its three rates;
- an engine start line becomes ``engine started`` and its facts.

The Server page and the Logs page both show rows through ``line_view``; only the
Server page cleans, because only it knows the lines are a run log.
"""

from __future__ import annotations

import re

from .line_view import RunRow, kind_of

DOT = " \u00b7 "

# ``  load   profile matched ...``: the server writes its own tag column.
_STATUS_TAG = re.compile(
    r"^\s*(info|load|ready|chat|warn|note|err|error)\s{2,}(.*?)\s*$", re.IGNORECASE
)
_TAG_KIND = {
    "info": "info",
    "load": "load",
    "ready": "ready",
    "chat": "chat",
    "note": "info",
    "warn": "info",
    "err": "error",
    "error": "error",
}

# ``[hyper] 2026-12-01 19:36:41 ...`` or ``[hyper] 19:36:41 ...``.
_STAMP = re.compile(
    r"^\[hyper\]\s+(?:(\d{4}-\d{2}-\d{2})[ T])?(\d{2}:\d{2}:\d{2})(?:[.,]\d+)?\s*"
)
_HYPER = re.compile(r"^hyper:\s*")
_BARE_HYPER = re.compile(r"^\[hyper\]\s*")
_USAGE = re.compile(r"^usage:\s+hyper\b")
_PROGRESS = re.compile(r"^load:\s*(\d+)%\s*\(([a-z]+)\)$")
_LOAD_PREFIX = re.compile(r"^load:\s*")
_PATH_LEAD = re.compile(r"^(?:[A-Za-z]:[\\/]|/)[^\r\n]*[\\/]([^\\/\r\n]+?\.gguf):\s*")
_VERSION = re.compile(
    r"^hyper\s+([\d.]+),\s+built for (\w+);\s+this card is (\w+)\s*\(([^)]+)\)\s*$"
)
_HINT = re.compile(r"STRATA_[A-Z0-9_]+=")
_ERROR_CODE = re.compile(r"\(\s*error\s+\d+\s*\)", re.IGNORECASE)
_REQUEST = re.compile(
    r"^strata serve:\s*prompt\s+([\d,]+)\s+tokens\s*=\s*([\d,]+)\s+reused\s*\+\s*([\d,]+)\s+read\s+"
    r"in\s+[\d,.]+\s*ms\s*\(([\d.]+)\s+tok/s\),\s*"
    r"([\d,]+)\s+generated\s+in\s+[\d,.]+\s*ms\s*\(([\d.]+)\s+tok/s\)"
    r"(?:,\s*drafts\s+accepted\s+([\d,]+)\s+of\s+([\d,]+))?"
)
_REUSE = re.compile(
    r"^([\d,]+)\s+of\s+([\d,]+)\s+prompt tokens were not read again\s+\(([\d.]+)%\);"
    r".*?([\d,]+)\s+MiB of VRAM free at the end"
)
_STAGE_NAME = {"weights": "loading weights", "warm": "warming experts"}
_LOADED = re.compile(
    r"^loaded in ([\d.]+) s;\s*([\d,]+) of ([\d,]+) routed experts in VRAM "
    r"\(([^)]+)\),\s*(.+?)\s*$"
)
_PINNED = re.compile(
    r"^([\d.]+) of the ([\d.]+) GiB of experts outside VRAM held in RAM; "
    r"VirtualLock refused the rest\s*\(error \d+\),\s*so they stay in the file cache$"
)
# A server row that only repeats an engine row the feed already carries.
_COVERED: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (re.compile(r"^reading the weights\b"), re.compile(r"^reading .* GiB for the card")),
    (re.compile(r"^profile matched\b"), re.compile(r"^expert profile: matched\b")),
)

# A line that starts a new engine event; it ends a usage block.
_EVENT_START = re.compile(r"^\[hyper\]|^hyper:|^strata serve:|^hyper\s+\d")


def strip_hint(text: str) -> str:
    """Cut the ``STRATA_X=`` help text at the end of a line, with its clause.

    Two shapes appear in the engine log: ``...; STRATA_X=0 turns it off`` and
    ``... (STRATA_X=0 turns it off)``.  Both are help, not a fact.
    """
    found = _HINT.search(text)
    if not found:
        return text
    cut = max(text.rfind(" (", 0, found.start()), text.rfind("; ", 0, found.start()))
    if cut > 0:
        text = text[:cut].rstrip()
    # A cut at a "; " can leave the opening "(" of a longer clause behind.
    while text.count("(") > text.count(")") and " (" in text:
        text = text[: text.rfind(" (")].rstrip()
    return text


def _engine_started(text: str) -> str:
    """``engine started`` and the three flags a reader needs; never the argv."""
    parts = text.split()
    facts: list[str] = []

    def value(flag: str) -> str:
        try:
            return parts[parts.index(flag) + 1]
        except (ValueError, IndexError):
            return ""

    context = value("--max-context")
    if context.isdigit():
        facts.append(f"ctx {int(context):,}")
    kv = value("--kv")
    if kv:
        facts.append(f"kv {kv}")
    threads = value("--threads")
    if threads:
        facts.append(f"{threads} threads")
    return "engine started" + ("  " + DOT.join(facts) if facts else "")


def _rate(text: str) -> str:
    """A rate the way ``services.live`` prints it: 1,989 not 1989.0."""
    try:
        value = float(str(text).replace(",", ""))
    except (TypeError, ValueError):
        return str(text)
    if value >= 100:
        return f"{value:,.0f}"
    return f"{value:.1f}"


def _count(text: str) -> str:
    try:
        return f"{int(str(text).replace(',', '')):,}"
    except (TypeError, ValueError):
        return str(text)


def _request(text: str) -> str | None:
    found = _REQUEST.match(text)
    if not found:
        return None
    prompt, _reused, _fresh, read_rate, _out, answer_rate, accepted, offered = (
        found.groups()
    )
    parts = [
        f"prompt {_count(prompt)} tok",
        f"read {_rate(read_rate)} tok/s",
        f"answer {_rate(answer_rate)} tok/s",
    ]
    if offered:
        parts.append(f"drafts {_count(accepted)}/{_count(offered)}")
    return DOT.join(parts)


def _reuse(text: str) -> str | None:
    found = _REUSE.search(text)
    if not found:
        return None
    _seen, _total, percent, free = found.groups()
    return f"{percent}% of prompt tokens reused{DOT}{free} MiB VRAM free"


def _version(text: str) -> str | None:
    found = _VERSION.match(text)
    if not found:
        return None
    version, built, card, name = found.groups()
    return f"engine {version}{DOT}{name}{DOT}built for {built}, this card is {card}"


def clean_line(line: str) -> RunRow:
    """One raw line as a feed row: clock, kind and a short body."""
    text = str(line or "").strip()
    if not text:
        return RunRow("")

    clock = ""
    found = _STAMP.match(text)
    if found:
        clock = found.group(2)
        text = text[found.end():]
    else:
        text = _BARE_HYPER.sub("", text, count=1)

    tag_kind = ""
    found = _STATUS_TAG.match(text)
    if found:
        tag_kind = _TAG_KIND.get(found.group(1).lower(), "")
        text = found.group(2)

    text = _HYPER.sub("", text, count=1).strip()
    if text.startswith("engine started:"):
        return RunRow(_engine_started(text), clock, tag_kind or "load")

    request = _request(text)
    if request:
        return RunRow(request, clock, "chat")

    reuse = _reuse(text)
    if reuse:
        return RunRow(reuse, clock, "info")

    version = _version(text)
    if version:
        return RunRow(version, clock, "info")

    found = _LOADED.match(text)
    if found:
        seconds, hot, total, size, threads = found.groups()
        return RunRow(
            DOT.join(
                [
                    f"loaded in {seconds} s",
                    f"{_count(hot)} of {_count(total)} experts in VRAM ({size})",
                    threads,
                ]
            ),
            clock,
            "load",
        )

    found = _PINNED.match(text)
    if found:
        held, total = found.groups()
        return RunRow(
            f"{held} of {total} GiB of experts held in RAM; "
            "the rest stay in the file cache (VirtualLock refused them)",
            clock,
            "info",
        )

    kind = tag_kind or "info"
    if text.lower().startswith("unknown option"):
        kind = "error"
    found = _LOAD_PREFIX.match(text)
    if found:
        kind = "load"
        text = text[found.end():]
    if not tag_kind and kind == "info":
        # A Windows error code in brackets ("VirtualLock ... (error 1453)") is
        # part of an ordinary notice, not a failed line.
        kind = kind_of(_ERROR_CODE.sub("", text))
    text = _PATH_LEAD.sub(lambda m: m.group(1) + ": ", text)
    text = strip_hint(text).strip()
    return RunRow(text, clock, kind or "info")


def _covered(rows: list[RunRow], text: str) -> bool:
    """True when a server row only repeats an engine row already in the feed."""
    for server, engine in _COVERED:
        if not server.match(text):
            continue
        if any(engine.match(str(row)) for row in rows):
            return True
    return False


def _finish_usage(rows: list[RunRow], at: int, count: int) -> None:
    """Name how many help rows the option list took, once its end is known."""
    if count:
        rows[at] = RunRow(
            f"engine printed its option list  ({count} rows; open Logs for the text)",
            "",
            "info",
        )


def clean_lines(lines) -> list[RunRow]:
    """Every raw line as one row, with the three noisy shapes collapsed."""
    rows: list[RunRow] = []
    usage_at: int | None = None
    usage_count = 0
    progress_stage = ""
    last_text = ""

    for raw in lines:
        text = str(raw or "").strip()
        if not text:
            continue

        if usage_at is not None:
            if _EVENT_START.match(text):
                _finish_usage(rows, usage_at, usage_count)
                usage_at = None
            else:
                usage_count += 1
                continue

        if _USAGE.match(text):
            usage_at = len(rows)
            usage_count = 0
            progress_stage = ""
            rows.append(RunRow("engine printed its option list", "", "info"))
            continue

        found = _PROGRESS.match(_HYPER.sub("", text, count=1).strip())
        if found:
            stage, percent = found.group(2), found.group(1)
            row = RunRow(f"{_STAGE_NAME.get(stage, stage)}  {percent}%", "", "load")
            if progress_stage == stage and rows and rows[-1].kind == "load":
                rows[-1] = row
            else:
                rows.append(row)
            progress_stage = stage
            last_text = str(row)
            continue
        progress_stage = ""

        row = clean_line(text)
        if not str(row).strip():
            continue
        if str(row) == last_text:
            continue
        if _STATUS_TAG.match(text) and _covered(rows, str(row)):
            continue
        if str(row).startswith("engine started") and rows and str(rows[-1]) != "":
            # One blank row between two runs, so a restart is visible.
            rows.append(RunRow(""))
        rows.append(row)
        last_text = str(row)

    if usage_at is not None:
        _finish_usage(rows, usage_at, usage_count)
    return rows


__all__ = ["DOT", "clean_line", "clean_lines", "strip_hint"]
