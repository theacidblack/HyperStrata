"""Read a run's raw lines as one record per finished inference request.

The Server page is about serving, not about text.  Two different logs exist in
the workspace and they never meet here:

* the ENGINE/BUILD log - process stdout, load stages, compile and option
  errors - belongs to the Build page and to the Logs file view;
* the SERVER/INFERENCE activity - a request, its prompt, its prefill, its
  answer, its cache reuse and its errors - is this module's only subject.

The engine writes one summary line per finished request.  Two shapes exist in
the field and both are read::

    hyper serve: prompt 14259 tokens = 0 reused + 14259 read in 7169 ms
        (1989.0 tok/s), 68 generated in 714 ms (95.2 tok/s), drafts accepted 42 of 51

    [hyper] request prompt 14259 cached 0 output 68 prompt_read 7169 ms
        total 7883 ms prefill 1989.0 tok/s decode 95.2 tok/s, drafts accepted 42 of 51

Every other line is ignored unless it is a lifecycle marker (the server is up)
or an error, because those are things a person watching a server needs to see.
Nothing is invented: a field the line does not carry stays ``None`` and the
page prints ``not measured``.  In particular the engine's prompt-read time is
not a time to first token, so this module never calls it one.

A live tick (``[hyper] decode 170t/s 4s``) is not a record; it is the newest
thing the engine is doing, kept as ``Current`` for the summary strip.  A
request line's optional debug prefix (``[hyper] req /v1/chat/completions``)
names the endpoint when the run was started with ``HYPER_DEBUG=1``; without
it the kind stays empty and the page says ``not measured``.

``scan`` is a pure function of a list of lines, so a test can pin every field.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from hyperlab.services.live import rate_text

STAMP = re.compile(
    r"^\[hyper\]\s+(?:\d{4}-\d{2}-\d{2}[ T])?(\d{2}:\d{2}:\d{2})(?:[.,]\d+)?\s*"
)
BARE_STAMP = re.compile(
    r"^\s*\[?(?:\d{4}-\d{2}-\d{2}[ T])?(\d{2}:\d{2}:\d{2})(?:[.,]\d+)?\]?\s+"
)
CORE_REQUEST = re.compile(
    r"^hyper serve:\s*prompt\s+(?P<prompt>[\d,]+)\s+tokens\s*=\s*"
    r"(?P<reused>[\d,]+)\s+reused\s*\+\s*[\d,]+\s*(?:of\s+[\d,]+\s*)?read\s+in\s+"
    r"(?P<read>[\d.]+)\s*ms\s*\(\s*(?P<pp>[\d.,]+|-)\s+tok/s\s*\),\s*"
    r"(?P<gen>[\d,]+)\s+generated\s+in\s+(?P<gen_ms>[\d.]+)\s*ms\s*"
    r"\(\s*(?P<tg>[\d.,]+|-)\s+tok/s\s*\)"
    r"(?:,\s*drafts\s+accepted\s+(?P<da>[\d,]+)\s+of\s+(?P<do>[\d,]+))?"
)
ECHO_REQUEST = re.compile(
    r"^\[hyper\]\s*request\s+prompt\s+(?P<prompt>[\d,]+)\s+cached\s+(?P<reused>[\d,]+)\s+"
    r"output\s+(?P<gen>[\d,]+)\s+prompt_read\s+(?P<read>[\d.]+)\s*ms\s+"
    r"total\s+(?P<total>[\d.]+)\s*ms\s+prefill\s+(?P<pp>[\d.,]+|-)\s+tok/s\s+"
    r"decode\s+(?P<tg>[\d.,]+|-)\s+tok/s"
    r"(?:,\s*drafts\s+accepted\s+(?P<da>[\d,]+)\s+of\s+(?P<do>[\d,]+))?"
)
DEBUG_REQ = re.compile(r"^\[hyper\]\s*req\s+(?P<api>[^:]+):")
READY = re.compile(
    r"^\s*(?:ready\b|ready:\s+http|server is up|listening on|READY\s)", re.IGNORECASE
)
STARTED = re.compile(r"engine started(?::|$)", re.IGNORECASE)
ERROR = re.compile(
    r"\b(error|critical|fatal|fail|failed|failure|traceback|refused|rejected)\b"
    r"|out of memory|could not|did not|cannot|unknown option|unrecognized argument",
    re.IGNORECASE,
)
# A Windows status code inside a notice is not a failure: "VirtualLock refused
# the rest (error 1453)" describes a fallback that worked.
WINDOWS_NOTICE = re.compile(r"\(\s*error\s+\d+\s*\)", re.IGNORECASE)
LIVE = re.compile(
    r"^(?:\[hyper\]\s*)?(?P<word>prefill|decode|thinking|tool|drafts)\b"
    r"(?:(?!\d)[^\d\n])*?(?P<rate>\d[\d,]*(?:\.\d+)?)\s*t/s"
)
STOP = re.compile(r"(?:,|\s)\s*(?:stop|finish)(?:_reason)?\s*[=:]\s*(?P<stop>[a-z_]+)",
                  re.IGNORECASE)

MAX_RECORDS = 1200

LIVE_WORD = {
    "prefill": "reading the prompt",
    "decode": "writing the answer",
    "thinking": "thinking",
    "tool": "writing a tool call",
    "drafts": "checking drafts",
}


def _number(value: str | None) -> float | None:
    if value is None:
        return None
    text = str(value).replace(",", "")
    if text in ("", "-"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _count(value: str | None) -> int | None:
    number = _number(value)
    return None if number is None else int(number)


@dataclass(frozen=True)
class Request:
    """One finished request, every field the engine really printed."""

    at: str = ""
    kind: str = ""
    prompt: int = 0
    reused: int = 0
    read_ms: float = 0.0
    prefill: float = 0.0
    output: int = 0
    decode_ms: float = 0.0
    decode: float = 0.0
    drafts_ok: int = 0
    drafts_all: int = 0
    stop: str = ""

    @property
    def cache_percent(self) -> float:
        if not self.prompt:
            return 0.0
        return self.reused / self.prompt * 100.0

    @property
    def total_ms(self) -> float:
        return float(self.read_ms or 0.0) + float(self.decode_ms or 0.0)

    def __str__(self) -> str:
        return (
            f"{self.at} {self.kind or 'req'} {self.prompt:,} in, {self.output:,} out, "
            f"prefill {rate_text(self.prefill)} t/s, "
            f"decode {rate_text(self.decode)} t/s, "
            f"{self.total_ms / 1000:.1f} s"
        )


@dataclass(frozen=True)
class Event:
    """One lifecycle or failure row: a state the server reached or left."""

    at: str = ""
    word: str = ""
    text: str = ""

    def __str__(self) -> str:
        return f"{self.word} {self.text}".strip()


@dataclass(frozen=True)
class Current:
    """What the engine is doing right now, from its newest live tick."""

    word: str = ""
    rate: float | None = None
    at: str = ""

    @property
    def sentence(self) -> str:
        label = LIVE_WORD.get(self.word, self.word or "working")
        if self.rate is None:
            return label
        return f"{label} {rate_text(self.rate)} t/s"


@dataclass(frozen=True)
class Summary:
    """Totals over the requests in the window; None where nothing was read."""

    requests: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    reused_tokens: int = 0
    prefill: float | None = None
    decode: float | None = None
    total_ms: float | None = None
    peak_decode: float | None = None
    drafts_ok: int = 0
    drafts_all: int = 0

    @property
    def cache_percent(self) -> float | None:
        if not self.prompt_tokens:
            return None
        return self.reused_tokens / self.prompt_tokens * 100.0

    @property
    def draft_percent(self) -> float | None:
        if not self.drafts_all:
            return None
        return 100.0 * self.drafts_ok / self.drafts_all

    def slow(self, decode: float | None) -> bool:
        """True when a rate is under half this window's best answer."""
        if decode is None or self.peak_decode is None or self.requests < 3:
            return False
        return decode < 0.5 * self.peak_decode


@dataclass(frozen=True)
class Scan:
    """Everything one window of lines says, in reading order."""

    records: tuple = ()
    current: Current | None = None
    kind: str = ""
    seen_requests: int = 0
    seen_events: int = 0


def _request(match: re.Match[str], at: str, kind: str, text: str) -> Request | None:
    prompt = _count(match.group("prompt"))
    if not prompt:
        return None
    groups = match.groupdict()
    read_ms = _number(match.group("read")) or 0.0
    total = _number(groups.get("total"))
    if total is not None:
        decode_ms = max(0.0, total - read_ms)
    else:
        decode_ms = _number(groups.get("gen_ms")) or 0.0
    stopped = STOP.search(text)
    return Request(
        at=at,
        kind=kind,
        prompt=prompt,
        reused=_count(match.group("reused")) or 0,
        read_ms=read_ms,
        prefill=_number(match.group("pp")) or 0.0,
        output=_count(match.group("gen")) or 0,
        decode_ms=decode_ms,
        decode=_number(match.group("tg")) or 0.0,
        drafts_ok=_count(groups.get("da")) or 0,
        drafts_all=_count(groups.get("do")) or 0,
        stop=(stopped.group("stop") if stopped else "").lower(),
    )


def scan(lines, kind: str = "") -> Scan:
    """Every request, lifecycle row and live tick in one window of raw lines."""
    records: list = []
    current: Current | None = None
    requests = 0
    events = 0
    for raw in lines:
        text = str(raw or "").strip()
        if not text:
            continue
        stamp = STAMP.match(text) or BARE_STAMP.match(text)
        at = stamp.group(1) if stamp else ""

        debug = DEBUG_REQ.match(text)
        if debug:
            kind = debug.group("api").strip()
            continue

        live = LIVE.match(text)
        if live:
            current = Current(
                word=live.group("word").lower(),
                rate=_number(live.group("rate")),
                at=at,
            )
            continue

        core = CORE_REQUEST.match(text)
        echo = None if core else ECHO_REQUEST.match(text)
        if core or echo:
            request = _request(core or echo, at, kind, text)  # type: ignore[arg-type]
            kind = ""
            if request is not None:
                records.append(request)
                requests += 1
            continue

        if STARTED.search(text):
            records.append(Event(at=at, word="READY", text="engine is up"))
            events += 1
            continue
        if READY.search(text):
            records.append(Event(at=at, word="SERVING", text="accepting requests"))
            events += 1
            continue
        probe = WINDOWS_NOTICE.sub("", text)
        if WINDOWS_NOTICE.search(text):
            # "(error 1453)" names a Windows fallback that worked; the words
            # around it ("refused the rest") describe that fallback, not a
            # failure.  A real error word elsewhere on the line still counts.
            probe = re.sub(r"\b(refused|rejected)\b", "", probe, flags=re.IGNORECASE)
        if ERROR.search(probe):
            records.append(Event(at=at, word="FAILED", text=text))
            events += 1
    return Scan(tuple(records), current, kind, requests, events)


def requests_of(records) -> list[Request]:
    return [item for item in records if isinstance(item, Request)]


def summarise(records) -> Summary:
    """Totals over the request records; the last one gives the live rates."""
    items = requests_of(records)
    if not items:
        return Summary()
    last = items[-1]
    decode_rates = [item.decode for item in items if item.decode]
    return Summary(
        requests=len(items),
        prompt_tokens=sum(item.prompt for item in items),
        output_tokens=sum(item.output for item in items),
        reused_tokens=sum(item.reused for item in items),
        prefill=last.prefill or None,
        decode=last.decode or None,
        total_ms=last.total_ms,
        peak_decode=max(decode_rates) if decode_rates else None,
        drafts_ok=sum(item.drafts_ok for item in items),
        drafts_all=sum(item.drafts_all for item in items),
    )


class SummaryAccumulator:
    """Running totals for a bounded ring: add the new row, remove the evicted.

    ``summarise`` rescans every retained row, so a long run got slower each
    tick (V-SRV-12).  This keeps the same ``Summary`` in O(1), recomputing the
    peak only when the row that held it leaves the ring.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._prompt = 0
        self._output = 0
        self._reused = 0
        self._drafts_ok = 0
        self._drafts_all = 0
        self._requests = 0
        self._last: Request | None = None
        # A count per rate, not every rate ever seen: the totals outlive the
        # ring now, so the store must not grow with the run.
        self._decodes: Counter = Counter()
        self._peak: float | None = None

    def _summary(self) -> Summary:
        last = self._last
        return Summary(
            requests=self._requests,
            prompt_tokens=self._prompt,
            output_tokens=self._output,
            reused_tokens=self._reused,
            prefill=(last.prefill or None) if last else None,
            decode=(last.decode or None) if last else None,
            total_ms=last.total_ms if last else None,
            peak_decode=self._peak,
            drafts_ok=self._drafts_ok,
            drafts_all=self._drafts_all,
        )

    def add(self, record) -> Summary:
        if isinstance(record, Request):
            self._requests += 1
            self._prompt += record.prompt
            self._output += record.output
            self._reused += record.reused
            self._drafts_ok += record.drafts_ok
            self._drafts_all += record.drafts_all
            self._last = record
            if record.decode:
                self._decodes[record.decode] += 1
                self._peak = max(self._peak or 0.0, record.decode)
        return self._summary()

    def remove(self, record) -> Summary:
        if isinstance(record, Request):
            self._requests = max(0, self._requests - 1)
            self._prompt = max(0, self._prompt - record.prompt)
            self._output = max(0, self._output - record.output)
            self._reused = max(0, self._reused - record.reused)
            self._drafts_ok = max(0, self._drafts_ok - record.drafts_ok)
            self._drafts_all = max(0, self._drafts_all - record.drafts_all)
            if record.decode:
                self._decodes[record.decode] -= 1
                if self._decodes[record.decode] <= 0:
                    del self._decodes[record.decode]
                if record.decode == self._peak:
                    self._peak = max(self._decodes) if self._decodes else None
            if self._last is record:
                self._last = None
        return self._summary()

    def summary(self) -> Summary:
        return self._summary()


def newest_summary(records) -> str:
    """One line for the footer: the last request in plain words, or ``""``."""
    items = requests_of(records)
    if not items:
        return ""
    last = items[-1]
    return (
        f"{last.prompt:,} in, {last.output:,} out, "
        f"prefill {rate_text(last.prefill)} t/s, "
        f"decode {rate_text(last.decode)} t/s, "
        f"{last.total_ms / 1000:.1f} s"
    )


__all__ = [
    "Current",
    "Event",
    "MAX_RECORDS",
    "Request",
    "Scan",
    "Summary",
    "SummaryAccumulator",
    "newest_summary",
    "requests_of",
    "scan",
    "summarise",
]
