"""The stages a load and an unload really pass through.

A stage is added only when the run feed or the service state proves it.  The
mini log on the intro screens is built from these marks, so it never shows a
step the engine has not reached and never repeats a raw engine line.

Times are seconds since the view opened, recorded when the lab first saw the
evidence.  They are not engine timings and are never presented as such.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterable

# The engine's own percentage line, e.g. "load: 42% (warm)".  Kept here so the
# stage evidence and the progress bar read one pattern.
LOAD_PERCENT_RE = re.compile(
    r"(?i)\bload(?:ing)?[^%\n]{0,24}?(\d{1,3})\s*%\s*(?:\((\w+)\))?"
)


@dataclass(frozen=True)
class StageMark:
    """One stage the service has actually reached."""

    key: str
    label: str
    at: float | None = None
    current: bool = False

    def time_text(self) -> str:
        if self.at is None:
            return ""
        seconds = max(0, int(self.at))
        minutes, secs = divmod(seconds, 60)
        return f"{minutes}:{secs:02d}"


# Load steps, in the order a start passes them.  A step is only marked when a
# line or a phase proves it; the order here is display order, not a claim that
# every start visits every step.
LOAD_STEPS: tuple[tuple[str, str], ...] = (
    ("config", "reading config"),
    ("weights", "mapping the weights"),
    ("experts", "loading the experts"),
    ("kv", "warming the cache"),
    ("port", "binding the port"),
    ("ready", "ready"),
)

# The unload mirror.  "stopping the engine" is marked when the service says it
# is unloading; the rest need their own line or the closed port.
UNLOAD_STEPS: tuple[tuple[str, str], ...] = (
    ("drain", "draining requests"),
    ("kv", "releasing the cache"),
    ("vram", "freeing video memory"),
    ("engine", "stopping the engine"),
    ("port", "port closed"),
)

# --- evidence -------------------------------------------------------------
_PORT = re.compile(r"(?i)\bserver:\s|serve[\\/]server\.py|\bbinding\b|\bbound to\b|listening")
_EXPERTS = re.compile(r"(?i)\bexperts?\b")
_KV = re.compile(r"(?i)\bkv\b|cache warm|warming.{0,12}(?:kv|cache)|kv cache")
_WEIGHTS = re.compile(
    r"(?i)\bweights?\b|reading the model|mapping|\bloading the model\b|"
    r"\bload(?:ing)?:?\s*\d+\s*%"
)
_CONFIG = re.compile(
    r"(?i)\bconfig\b|\bresolve\b|tokenizer:|run file|chat template"
)

_UN_DRAIN = re.compile(r"(?i)\bdrain|\bin-?flight\b|\brequests?\b")
_UN_KV = re.compile(r"(?i)\bkv\b|\bcache\b")
_UN_VRAM = re.compile(r"(?i)\bvram\b|freeing|video memory")
_UN_PORT = re.compile(r"(?i)\bport\b|closed|released")
_UN_ENGINE = re.compile(r"(?i)\bstop(?:ping|ped)?\b|unload|exit|shut")


def load_evidence(line: str) -> str | None:
    """The load step one engine line proves, or ``None``."""
    text = str(line or "")
    found = LOAD_PERCENT_RE.search(text)
    if found:
        kind = (found.group(2) or "").lower()
        return "experts" if kind == "warm" else "weights"
    if _PORT.search(text):
        return "port"
    if _EXPERTS.search(text):
        return "experts"
    if _KV.search(text):
        return "kv"
    if _WEIGHTS.search(text):
        return "weights"
    if _CONFIG.search(text):
        return "config"
    return None


def unload_evidence(line: str) -> str | None:
    """The unload step one service line proves, or ``None``."""
    text = str(line or "")
    if _UN_DRAIN.search(text):
        return "drain"
    if _UN_KV.search(text):
        return "kv"
    if _UN_VRAM.search(text):
        return "vram"
    if _UN_PORT.search(text):
        return "port"
    if _UN_ENGINE.search(text):
        return "engine"
    return None


class StageTracker:
    """The reached stages, first evidence wins, one entry per step."""

    def __init__(
        self,
        steps: Iterable[tuple[str, str]],
        evidence: Callable[[str], str | None],
    ) -> None:
        self.steps = tuple(steps)
        self._evidence = evidence
        self._order = {key: index for index, (key, _label) in enumerate(self.steps)}
        self._labels = dict(self.steps)
        self._seen: dict[str, float | None] = {}

    def reset(self) -> None:
        self._seen.clear()

    def mark(self, key: str | None, now: float | None = None) -> str | None:
        """Record one step.  Returns its key when this call first marked it."""
        if key is None or key not in self._order or key in self._seen:
            return None
        self._seen[key] = now
        return key

    def observe(self, line: str, now: float | None = None) -> str | None:
        return self.mark(self._evidence(str(line)), now)

    def observe_many(self, lines: Iterable[str], now: float | None = None) -> list[str]:
        added: list[str] = []
        for line in lines:
            key = self.observe(line, now)
            if key is not None:
                added.append(key)
        return added

    @property
    def reached(self) -> tuple[str, ...]:
        return tuple(key for key, _label in self.steps if key in self._seen)

    @property
    def current(self) -> str:
        if not self._seen:
            return ""
        return max(self._seen, key=lambda key: self._order[key])

    def marks(self) -> tuple[StageMark, ...]:
        latest = self.current
        out: list[StageMark] = []
        for key, label in self.steps:
            if key not in self._seen:
                continue
            out.append(
                StageMark(
                    key=key,
                    label=label,
                    at=self._seen[key],
                    current=key == latest,
                )
            )
        return tuple(out)


def load_tracker() -> StageTracker:
    return StageTracker(LOAD_STEPS, load_evidence)


def unload_tracker() -> StageTracker:
    return StageTracker(UNLOAD_STEPS, unload_evidence)


def marks_from_lines(
    lines: Iterable[str], tracker: StageTracker | None = None
) -> tuple[StageMark, ...]:
    """Reached stages from a plain list of lines, with no timestamps."""
    found = tracker or load_tracker()
    found.observe_many(lines)
    return found.marks()


__all__ = [
    "LOAD_PERCENT_RE",
    "LOAD_STEPS",
    "StageMark",
    "StageTracker",
    "UNLOAD_STEPS",
    "load_evidence",
    "load_tracker",
    "marks_from_lines",
    "unload_evidence",
    "unload_tracker",
]
