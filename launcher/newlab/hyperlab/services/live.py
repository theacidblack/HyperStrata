"""Live run numbers, read from the engine's own lines.

The server log is one grid: a request is two lines, ``done`` (tokens, time,
decode, drafts/cache) and ``req`` (prompt, cached, read ms, prefill, decode).
Older builds printed ``done: N tokens in S s (R tok/s), expert cache H% hit``
and ``request prompt P cached C output O ...``; those shapes are read too.

No number is invented.  A field the newest lines do not carry stays ``None``
and keeps one reason sentence, which every caller shows as ``n/a - reason``.

Ported from ``legacy/lab/live.ps1`` (``Get-RunState``, ``Update-Live``) and the
memory note "Server log is one grid".  The module only parses; reading files is
the caller's job, so the page decides when a second has passed.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Mapping

SAMPLE_SECONDS = 1.0
HISTORY_LEN = 60

# One field per number the Launchers page shows.
FIELDS = ("prefill", "decode", "tokens", "time", "kv", "hit")

SPARK_LEVELS = "_.:-=+*#%@"

_READ = re.compile(
    r"^\s*read\s+([\d,]+)\s*/\s*([\d,]+)\s+[\d.]+ s\s+([\d.,]+|-)\s+tok/s"
)
_ANSWER = re.compile(
    r"^\s*(?:think|answer)\s+([\d,]+)\s+/\s+([\d,]+)\s+[\d.]+ s\s+([\d.,]+|-)\s+tok/s"
)
_WRITE = re.compile(
    r"^\s*write\s+([\d,]+)\s+/\s+([\d,]+)\s+[\d.]+ s\s+([\d.,]+|-)\s+tok/s"
)
_DONE = re.compile(
    r"^\s*done\s+([\d,]+)\s+([\d.]+)\s*s\s+([\d.,]+|-)\s+tok/s(.*)$"
)
_REQ = re.compile(
    r"^\s*req\s+([\d,]+)\s+([\d,]+)\s+[\d,]+ ms\s+([\d.,]+|-)\s+tok/s\s+([\d.,]+|-)\s+tok/s"
)
_DONE_TOTAL = re.compile(
    r"done:\s*(\d+) tokens in ([\d.]+) s \(([\d.]+) tok/s\).*?expert cache ([\d.]+)% hit"
)
_HYPER_SERVE = re.compile(
    r"hyper serve: prompt (\d+) tokens = .*?read in \d+ ms \(([\d.]+) tok/s\), "
    r"(\d+) generated in \d+ ms \(([\d.]+) tok/s\)"
)
_OLD_REQUEST = re.compile(
    r"request prompt (\d+) cached (\d+) output (\d+) .*?prefill ([\d.]+) tok/s "
    r"decode ([\d.]+) tok/s"
)
_READING = re.compile(
    r"reading the prompt:\s*([\d,]+) of ([\d,]+) tokens"
    r"(?:,\s*([\d,.]+) tok/s,\s*(\d+) s so far)?"
)
_TYPING = re.compile(
    r"(thinking|answering):\s*(\d+) of (?:budget \d+ \(max \d+\)|max \d+) tokens,\s*"
    r"([\d.]+) tok/s,\s*(\d+) s"
)
_TOOL = re.compile(
    r"writing a tool call:.*?(\d+) of max \d+ tokens,\s*([\d.]+) tok/s,\s*(\d+) s"
)
_CACHE_TAIL = re.compile(r"cache\s+([\d.]+)%")
_HIT_TAIL = re.compile(r"expert cache\s+([\d.]+)%\s*hit")

_PHASE_READY = re.compile(r"^\s*ready\s|ready:\s+http")
_PHASE_LOAD = re.compile(r"^\s*load\s|loading the model|reading the model")
_PHASE_FAILED = re.compile(r"(?i)\bfatal\b|error:|out of memory|failed to|could not load")


# --------------------------------------------------------------------------
# Value
# --------------------------------------------------------------------------
@dataclass
class LiveReading:
    """The newest engine numbers; every missing value keeps its reason."""

    phase: str = "idle"
    prefill_rate: float | None = None
    prefill_tokens: int | None = None
    decode_rate: float | None = None
    tokens: int | None = None
    seconds: float | None = None
    kv_percent: float | None = None
    hit_percent: float | None = None
    drafts: str = ""
    last: str = ""
    reasons: dict[str, str] = field(default_factory=dict)

    @property
    def has_run(self) -> bool:
        return self.tokens is not None or self.decode_rate is not None

    def reason(self, key: str) -> str:
        return self.reasons.get(key) or "the engine has not written that number"

    def value(self, key: str) -> float | int | None:
        return {
            "prefill": self.prefill_rate,
            "decode": self.decode_rate,
            "tokens": self.tokens,
            "time": self.seconds,
            "kv": self.kv_percent,
            "hit": self.hit_percent,
        }.get(key)

    def text(self, key: str) -> str:
        """The number with its unit, or ``n/a`` and the reason."""
        value = self.value(key)
        if value is None:
            return f"n/a - {self.reason(key)}"
        if key in ("prefill", "decode"):
            return f"{rate_text(float(value))} tok/s"
        if key == "tokens":
            return f"{int(value)} tok"
        if key == "time":
            return f"{float(value):.1f} s"
        return f"{float(value):.1f}%"


def rate_text(value: float) -> str:
    """661, not 661.0; 81.3 keeps its decimal; 1,989 keeps its comma."""
    return f"{value:,.0f}" if value >= 100 else f"{value:.1f}"


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------
def _number(text: str) -> float | None:
    text = (text or "").strip().replace(",", "")
    if not text or text == "-":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _whole(text: str) -> int | None:
    value = _number(text)
    return int(value) if value is not None else None


def detect_phase(lines: Iterable[str]) -> str:
    """The word the newest engine line names, or ``idle``."""
    for line in reversed(list(lines)):
        text = str(line)
        if _READ.search(text) or _READING.search(text) or _REQ.match(text):
            return "prefill"
        if _ANSWER.search(text) or _WRITE.search(text) or _TYPING.search(text):
            return "answering"
        if _DONE.match(text) or _DONE_TOTAL.search(text) or text.startswith("[hyper] done:"):
            return "done"
        if _PHASE_FAILED.search(text):
            return "failed"
        if _PHASE_READY.search(text):
            return "ready"
        if _PHASE_LOAD.search(text):
            return "loading"
    return "idle"


def parse(lines: Iterable[str]) -> LiveReading:
    """Read the newest line that carries each number.  Never guesses a rate."""
    tail = [str(line) for line in lines if str(line).strip()][-400:]
    reading = LiveReading(last=tail[-1] if tail else "")
    if not tail:
        reading.reasons = {key: "the log has no engine line yet" for key in FIELDS}
        return reading

    reading.phase = detect_phase(tail)
    for line in reversed(tail):
        match = _DONE.match(line)
        if match:
            if reading.tokens is None:
                reading.tokens = _whole(match.group(1))
            if reading.seconds is None:
                reading.seconds = _number(match.group(2))
            if reading.decode_rate is None:
                reading.decode_rate = _number(match.group(3))
            rest = match.group(4) or ""
            if reading.kv_percent is None:
                found = _CACHE_TAIL.search(rest)
                if found:
                    reading.kv_percent = _number(found.group(1))
            if reading.hit_percent is None:
                found = _HIT_TAIL.search(rest)
                if found:
                    reading.hit_percent = _number(found.group(1))
            continue

        match = _DONE_TOTAL.search(line)
        if match:
            if reading.tokens is None:
                reading.tokens = _whole(match.group(1))
            if reading.seconds is None:
                reading.seconds = _number(match.group(2))
            if reading.decode_rate is None:
                reading.decode_rate = _number(match.group(3))
            if reading.hit_percent is None:
                reading.hit_percent = _number(match.group(4))
            continue

        match = _HYPER_SERVE.search(line)
        if match:
            if reading.prefill_tokens is None:
                reading.prefill_tokens = _whole(match.group(1))
            if reading.prefill_rate is None:
                reading.prefill_rate = _number(match.group(2))
            if reading.tokens is None:
                reading.tokens = _whole(match.group(3))
            if reading.decode_rate is None:
                reading.decode_rate = _number(match.group(4))
            continue

        match = _REQ.match(line)
        if match:
            if reading.prefill_tokens is None:
                reading.prefill_tokens = _whole(match.group(1))
            if reading.prefill_rate is None:
                reading.prefill_rate = _number(match.group(3))
            if reading.decode_rate is None:
                reading.decode_rate = _number(match.group(4))
            continue

        match = _OLD_REQUEST.search(line)
        if match:
            cached = _whole(match.group(2)) or 0
            if reading.prefill_tokens is None:
                reading.prefill_tokens = _whole(match.group(1))
            # A cached prompt's prefill rate covers its new tokens only.
            if reading.prefill_rate is None and cached == 0:
                reading.prefill_rate = _number(match.group(4))
            if reading.tokens is None:
                reading.tokens = _whole(match.group(3))
            if reading.decode_rate is None:
                reading.decode_rate = _number(match.group(5))
            continue

        match = _READ.search(line)
        if match:
            if reading.prefill_tokens is None:
                reading.prefill_tokens = _whole(match.group(2))
            if reading.prefill_rate is None:
                reading.prefill_rate = _number(match.group(3))
            continue

        match = _READING.search(line)
        if match:
            if reading.prefill_tokens is None:
                reading.prefill_tokens = _whole(match.group(2))
            if reading.prefill_rate is None:
                reading.prefill_rate = _number(match.group(3) or "")
            continue

        match = _ANSWER.search(line)
        if match:
            if reading.tokens is None:
                reading.tokens = _whole(match.group(1))
            if reading.decode_rate is None:
                reading.decode_rate = _number(match.group(3))
            continue

        match = _WRITE.search(line)
        if match:
            if reading.tokens is None:
                reading.tokens = _whole(match.group(1))
            if reading.decode_rate is None:
                reading.decode_rate = _number(match.group(3))
            continue

        match = _TYPING.search(line)
        if match:
            if reading.tokens is None:
                reading.tokens = _whole(match.group(2))
            if reading.decode_rate is None:
                reading.decode_rate = _number(match.group(3))
            continue

        match = _TOOL.search(line)
        if match:
            if reading.tokens is None:
                reading.tokens = _whole(match.group(1))
            if reading.decode_rate is None:
                reading.decode_rate = _number(match.group(2))
            continue

        if all(reading.value(key) is not None for key in FIELDS):
            break

    reading.reasons = _reasons(reading)
    return reading


def _reasons(reading: LiveReading) -> dict[str, str]:
    reasons: dict[str, str] = {}
    if reading.prefill_rate is None:
        reasons["prefill"] = (
            "the log has no read rate"
            if reading.prefill_tokens is not None
            else "the log has no request line yet"
        )
    if reading.decode_rate is None:
        reasons["decode"] = "the log has no done line yet"
    if reading.tokens is None:
        reasons["tokens"] = "the log has no done line yet"
    if reading.seconds is None:
        reasons["time"] = "the log has no done line yet"
    if reading.kv_percent is None:
        reasons["kv"] = "the log has no cache cell"
    if reading.hit_percent is None:
        reasons["hit"] = "the log has no expert cache line"
    return reasons


# --------------------------------------------------------------------------
# The 60-sample ring, one deque per rate
# --------------------------------------------------------------------------
def spark(values: Iterable[float | None], width: int = 40) -> str:
    """One row of glyphs; a gap stays blank and a zero stays visible."""
    recent = list(values)[-max(1, width):]
    top = max((value for value in recent if value is not None), default=0.0)
    if top <= 0:
        return " " * len(recent)
    chars = []
    for value in recent:
        if value is None:
            chars.append(" ")
            continue
        index = int(max(0.0, min(1.0, value / top)) * (len(SPARK_LEVELS) - 1))
        chars.append(SPARK_LEVELS[index])
    return "".join(chars)


class LiveFeed:
    """The newest reading plus one ring buffer per rate."""

    def __init__(self, length: int = HISTORY_LEN) -> None:
        self.length = length
        self.prefill: deque[float] = deque(maxlen=length)
        self.decode: deque[float] = deque(maxlen=length)
        self.reading = LiveReading(
            reasons={key: "the log has no engine line yet" for key in FIELDS}
        )

    def observe(self, lines: Iterable[str], sample: bool = True) -> LiveReading:
        """Parse the lines; append the rates only when a second has passed."""
        self.reading = parse(lines)
        if sample:
            if self.reading.prefill_rate is not None:
                self.prefill.append(float(self.reading.prefill_rate))
            if self.reading.decode_rate is not None:
                self.decode.append(float(self.reading.decode_rate))
        return self.reading

    def samples(self, rate: str = "decode") -> tuple[float, ...]:
        return tuple(self.decode if rate == "decode" else self.prefill)

    def spark(self, rate: str = "decode", width: int = 40) -> str:
        return spark(self.samples(rate), width)


__all__ = [
    "FIELDS",
    "HISTORY_LEN",
    "SAMPLE_SECONDS",
    "LiveFeed",
    "LiveReading",
    "SPARK_LEVELS",
    "detect_phase",
    "parse",
    "rate_text",
    "spark",
]
