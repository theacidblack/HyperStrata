"""Plain text for the Server page: aligned facts and a stable activity grid.

Everything here is a pure function of data the page already holds: the
service snapshot, the run's own lines, the live reading and the heat snapshot.
No number is invented.  A value the engine has not written is ``n/a`` and never
a zero.  Columns keep one width, so a rate changing from ``9`` to ``100`` never
moves the label or the column beside it.

Nothing in this module touches a widget, a socket or a clock.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from rich.text import Text

from hyperlab.services.live import LiveReading, rate_text, spark
from hyperlab.services.sensors import GpuInfo, HeatSnapshot
from hyperlab.tokens import palette

from .line_view import clip
from .run_lines import DOT

LABEL_WIDTH = 10
ACT_LABEL = 9
ACT_VALUE = 13
ACT_GAP = 3
SPARK_MIN = 2

# The one busy indicator on the Server page.  It moves only when there is no
# engine percentage; with a percentage the bar carries the number instead.
BUSY_FRAMES: tuple[str, ...] = ("[.  ]", "[ . ]", "[  .]", "[ . ]")
BAR_WIDTH = 18

_LOAD_PERCENT = re.compile(
    r"(?i)\bload(?:ing)?[^%\n]{0,24}?(\d{1,3})\s*%\s*(?:\((\w+)\))?"
)

_REQ = re.compile(r"^\s*req\s")
_SERVE = re.compile(r"strata serve:")

_STATE_ROLE = {
    "ready": "ok",
    "done": "ok",
    "loading": "warn",
    "prefill": "warn",
    "answering": "warn",
    "failed": "bad",
    "stopped": "muted",
}


# --------------------------------------------------------------------------
# Facts: one per row, label column fixed
# --------------------------------------------------------------------------
def context_from_run_file(run_file: Path | None) -> int | None:
    """The ``--max-context`` the run config carries, or None."""
    if run_file is None:
        return None
    try:
        payload = json.loads(Path(run_file).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    args = payload.get("args") if isinstance(payload, dict) else None
    if not isinstance(args, list):
        return None
    for index, item in enumerate(args):
        if str(item) == "--max-context" and index + 1 < len(args):
            try:
                return int(float(str(args[index + 1])))
            except (TypeError, ValueError):
                return None
    return None


def context_text(health_ctx: int | None, run_file: Path | None) -> str:
    ctx = health_ctx if health_ctx else context_from_run_file(run_file)
    return f"{int(ctx):,}" if ctx else "n/a"


def model_file_text(run_file: Path | None, fallback: str = "") -> str:
    """The GGUF path the run config was given, else the model's display name."""
    if run_file is not None:
        try:
            payload = json.loads(Path(run_file).read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            payload = None
        args = payload.get("args") if isinstance(payload, dict) else None
        if isinstance(args, list):
            for index, item in enumerate(args):
                if str(item) == "--model" and index + 1 < len(args):
                    value = str(args[index + 1] or "")
                    if value:
                        return value
    return fallback or "n/a"


def state_role(state: str) -> str:
    return _STATE_ROLE.get(str(state or "").lower(), "text")


def fact_rows(
    *,
    state: str,
    model: str,
    port: int | None,
    context: str,
    elapsed: str,
    endpoint: str,
    newest: str,
    compact: bool = False,
) -> list[tuple[str, str, str]]:
    """(label, value, role) rows; the address is never dropped."""
    rows = [
        ("State", state or "n/a", state_role(state)),
        ("Model", model or "n/a", "text" if model else "dim"),
        ("Port", f"{int(port)}" if port else "n/a", "text" if port else "dim"),
        ("Context", context or "n/a", "text" if context != "n/a" else "dim"),
        ("Uptime", elapsed or "n/a", "text" if elapsed not in ("", "n/a") else "dim"),
        ("Endpoint", endpoint or "n/a", "text" if endpoint != "n/a" else "dim"),
        ("Newest", newest or "n/a", "text" if newest else "dim"),
    ]
    return rows


def render_facts(
    rows: list[tuple[str, str, str]],
    theme: str = palette.DEFAULT_THEME,
    width: int | None = None,
) -> Text:
    """One aligned block; a long value is cut once, with an ellipsis."""
    text = Text()
    for index, (label, value, role) in enumerate(rows):
        if index:
            text.append("\n")
        text.append(f"{label:<{LABEL_WIDTH}}", style=palette.colour(theme, "dim"))
        room = None if width is None else max(1, width - LABEL_WIDTH)
        text.append(
            clip(value, room) if room is not None else str(value),
            style=palette.colour(theme, role),
        )
    return text


# --------------------------------------------------------------------------
# Activity: fixed label and value cells, two per row
# --------------------------------------------------------------------------
def number_text(value: float | int | None, unit: str = "") -> str:
    if value is None:
        return "n/a"
    return f"{value}{unit}"


def percent_text(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0f}%"


def rate_value(reading: LiveReading, key: str) -> str:
    value = reading.value(key)
    if value is None:
        return "n/a"
    if key in ("prefill", "decode"):
        return f"{rate_text(float(value))} tok/s"
    if key == "tokens":
        return f"{int(value)} tok"
    return f"{float(value):.1f}%"


def requests_seen(lines: list[str]) -> int | None:
    """Request lines in the current tail, or None when there is no log yet."""
    if not lines:
        return None
    count = sum(1 for line in lines if _REQ.match(line))
    if count:
        return count
    return sum(1 for line in lines if _SERVE.search(line))


def requests_text(count: int | None) -> str:
    return "n/a" if count is None else f"{count} seen"


def vram_text(gpu: GpuInfo) -> str:
    if gpu.vram_used_mib is None or gpu.vram_total_mib is None:
        return "n/a"
    return f"{gpu.vram_used_mib / 1024:.1f} / {gpu.vram_total_mib / 1024:.1f} GB"


def ram_text(heat: HeatSnapshot) -> str:
    cpu = heat.cpu
    if cpu.ram_used_gb is None or cpu.ram_total_gb is None:
        return "n/a"
    return f"{cpu.ram_used_gb:.1f} / {cpu.ram_total_gb:.1f} GB"


def activity_cells(
    reading: LiveReading,
    heat: HeatSnapshot,
    requests: int | None,
) -> list[tuple[str, str]]:
    """Ten cells, in reading order: rates, work, cache, then the machine."""
    return [
        ("prefill", rate_value(reading, "prefill")),
        ("decode", rate_value(reading, "decode")),
        ("tokens", rate_value(reading, "tokens")),
        ("requests", requests_text(requests)),
        ("cache", rate_value(reading, "kv")),
        ("hit", rate_value(reading, "hit")),
        ("GPU", percent_text(heat.gpu.busy)),
        ("VRAM", vram_text(heat.gpu)),
        ("CPU", percent_text(heat.cpu.percent)),
        ("RAM", ram_text(heat)),
    ]


def _cell(label: str, value: str) -> str:
    return f"{label:<{ACT_LABEL}}{value:>{ACT_VALUE}}"


def _append_cell(text: Text, label: str, value: str, theme: str) -> None:
    muted = "dim" if value == "n/a" else "log"
    text.append(f"{label:<{ACT_LABEL}}", style=palette.colour(theme, "dim"))
    text.append(f"{value:>{ACT_VALUE}}", style=palette.colour(theme, muted))


def render_activity(
    reading: LiveReading,
    heat: HeatSnapshot,
    requests: int | None,
    history: tuple[float, ...] = (),
    theme: str = palette.DEFAULT_THEME,
    width: int | None = None,
    compact: bool = False,
) -> Text:
    """A title, two fixed cells per row, then history and the n/a reason."""
    text = Text()
    text.append("Activity", style=palette.colour(theme, "text-soft"))
    cells = activity_cells(reading, heat, requests)
    for index in range(0, len(cells), 2):
        text.append("\n")
        text.append("  ")
        _append_cell(text, *cells[index], theme)
        if index + 1 < len(cells):
            text.append(" " * ACT_GAP)
            _append_cell(text, *cells[index + 1], theme)
    if compact:
        return text

    recent = tuple(history)
    if len(recent) >= SPARK_MIN:
        room = 20 if width is None else max(8, min(40, width - 20))
        text.append("\n")
        text.append("  decode history  ", style=palette.colour(theme, "dim"))
        text.append(spark(recent, room), style=palette.colour(theme, "text-soft"))

    reason = missing_reason(reading)
    if reason:
        text.append("\n")
        text.append("  n/a  ", style=palette.colour(theme, "dim"))
        room = None if width is None else max(4, width - 7)
        text.append(clip(reason, room) if room is not None else reason,
                    style=palette.colour(theme, "dim"))
    return text


def missing_reason(reading: LiveReading) -> str:
    """One sentence for the first engine number the log has not carried."""
    for key in ("prefill", "decode", "tokens", "kv", "hit"):
        if reading.value(key) is None:
            return str(reading.reason(key))
    return ""


# --------------------------------------------------------------------------
# The busy strip: what a start or a stop is doing right now
# --------------------------------------------------------------------------
def busy_frame(tick: int) -> str:
    """One indeterminate frame; a pure function of the tick, never a clock."""
    return BUSY_FRAMES[int(tick) % len(BUSY_FRAMES)]


def load_percent(lines) -> tuple[int, str] | None:
    """The newest percentage the engine printed, and its pass, or None."""
    newest: tuple[int, str] | None = None
    for line in lines:
        found = _LOAD_PERCENT.search(str(line))
        if not found:
            continue
        value = int(found.group(1))
        if 0 <= value <= 100:
            newest = (value, (found.group(2) or "").lower())
    return newest


def activity_bar(percent: int | None, width: int = BAR_WIDTH) -> str:
    track = max(4, int(width))
    if percent is None:
        # No percentage: the moving frame carries the motion, the track stays
        # empty so it never looks like progress the engine did not report.
        filled = 0
    else:
        value = max(0, min(100, int(percent)))
        filled = round(track * value / 100)
    return "[" + "#" * filled + "-" * (track - filled) + "]"


def steps_text(
    steps: list[tuple[str, bool]], percent: int | None = None
) -> str:
    """The start's own steps, done or not, in one line."""
    parts: list[str] = []
    for name, done in steps:
        if done:
            parts.append(f"{name} ok")
        elif name == "engine" and percent is not None:
            parts.append(f"{name} {percent}%")
        else:
            parts.append(f"{name} ..")
    return DOT.join(parts)


def activity_text(
    *,
    word: str,
    detail: str,
    percent: int | None,
    tick: int,
    steps: list[tuple[str, bool]] | None = None,
    elapsed: str = "",
    theme: str = palette.DEFAULT_THEME,
) -> Text:
    """Two rows: the moving frame and the stage, then the steps.

    The frame moves only while there is no percentage.  A percentage always
    comes from the engine's own line; nothing here makes one up.
    """
    text = Text()
    text.append(busy_frame(tick), style=palette.colour(theme, "accent"))
    text.append("  ")
    text.append(str(word).upper(), style=palette.colour(theme, "ok"))
    if percent is None:
        if detail:
            text.append("  " + detail, style=palette.colour(theme, "text"))
    else:
        text.append("  " + activity_bar(percent), style=palette.colour(theme, "text-soft"))
        text.append(f" {int(percent)}%", style=palette.colour(theme, "text"))
        if detail:
            text.append("  " + detail, style=palette.colour(theme, "text-soft"))
    if elapsed:
        text.append("  " + elapsed, style=palette.colour(theme, "dim"))
    if steps:
        text.append("\n  " + steps_text(steps, percent), style=palette.colour(theme, "dim"))
    return text


__all__ = [
    "ACT_GAP",
    "ACT_LABEL",
    "ACT_VALUE",
    "BAR_WIDTH",
    "BUSY_FRAMES",
    "LABEL_WIDTH",
    "activity_bar",
    "activity_cells",
    "activity_text",
    "busy_frame",
    "context_from_run_file",
    "context_text",
    "fact_rows",
    "load_percent",
    "missing_reason",
    "model_file_text",
    "number_text",
    "percent_text",
    "ram_text",
    "rate_value",
    "render_activity",
    "render_facts",
    "requests_seen",
    "requests_text",
    "state_role",
    "steps_text",
    "vram_text",
]
