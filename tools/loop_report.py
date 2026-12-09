"""Read-only loop incidence report for HyperStrata server and run logs.

The logs that ``dev/serve/server.py`` and the engine write are line oriented:
a finished request is one ``[hyper] request ... output N ...`` line, the
thinking and answer progress lines carry the cap as ``used/cap``, and the
loop-related guards print fixed phrases.  This tool counts those facts so the
loop incidence is measured instead of guessed.  It never writes a log and it
never invents a number: if a log carries no answer text, the n-gram section
says so.

    python tools/loop_report.py hyper-lab/logs/qwen4-worker.log
    python tools/loop_report.py hyper-lab/logs/*.log --cap 8192
    python tools/loop_report.py big.log --limit 20000
"""
import argparse
import re
import sys
from dataclasses import dataclass, field

DEFAULT_CAP = 8192          # the historical max_tokens when the log does not say
DEFAULT_NEAR = 16           # "at or near the cap": within this many output tokens
DEFAULT_NGRAM = 8

# The real strings dev/serve/server.py prints.  Each is counted on its own.
MARKERS = (
    ("thinking budget", re.compile(r"thinking budget", re.I)),
    ("reasoning_budget_tokens", re.compile(r"reasoning_budget_tokens", re.I)),
    ("repeated reasoning detected", re.compile(r"repeated reasoning detected", re.I)),
    ("reply repeated a phrase", re.compile(r"the reply repeated a phrase", re.I)),
    ("reasoning_loop_recovery", re.compile(r"reasoning_loop_recovery", re.I)),
    ("max tokens ended while thinking", re.compile(r"max tokens ended while thinking", re.I)),
)

NUM = r"([0-9][0-9,]*)"
REQUEST_RE = re.compile(r"^\[hyper\]\s+request\s+prompt\s+" + NUM + r"\s+cached\s+" + NUM
                        + r"\s+output\s+" + NUM)
CAP_NOTE_RE = re.compile(r"capped at\s+" + NUM + r"\s+of\s+" + NUM)
# thinking / tool / answer / decode progress lines end with "used/cap".
# prefill also ends with "used/total", but that total is the prompt, not a cap.
PROGRESS_RE = re.compile(r"^\[hyper\]\s+(?:thinking|tool|answer|decode)\s+.*?"
                         + NUM + r"/" + NUM + r"\s*$")
# A log only carries answer text when it prints an explicit text line.
TEXT_RE = re.compile(r"^(?:\[?\s*(?:answer|content|text|completion)\s*\]?[:=])\s*(\S.*)$", re.I)
WORD_RE = re.compile(r"\S+")


def _num(text):
    return int(text.replace(",", ""))


@dataclass
class FileReport:
    path: str
    lines_read: int = 0
    truncated: bool = False
    requests: int = 0
    outputs: list = field(default_factory=list)
    cap: int = DEFAULT_CAP
    cap_source: str = "default"
    capped: int = 0
    markers: dict = field(default_factory=dict)
    text_chars: int = 0
    ngram_total: int = 0
    ngram_repeated: int = 0

    @property
    def max_output(self):
        return max(self.outputs) if self.outputs else 0


def read_log(path, limit=0):
    """Return (text, lines_read, truncated).  Handles UTF-16LE and UTF-8 logs.

    --limit caps the lines returned; that truncation is reported, never hidden.
    """
    with open(path, "rb") as fh:
        raw = fh.read()
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        text = raw.decode("utf-16", errors="replace")
    elif raw.startswith(b"\xef\xbb\xbf"):
        text = raw.decode("utf-8-sig", errors="replace")
    else:
        text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines(True)
    if limit and limit > 0 and len(lines) > limit:
        return "".join(lines[:limit]), limit, True
    count = text.count("\n") + (0 if text.endswith("\n") else 1) if text else 0
    return text, count, False


def repeated_ngrams(text, n=DEFAULT_NGRAM):
    """(total n-grams, n-grams already seen).  Words, exact match, case kept."""
    words = WORD_RE.findall(text)
    if len(words) < n:
        return 0, 0
    seen = set()
    total = 0
    repeated = 0
    for i in range(len(words) - n + 1):
        gram = tuple(words[i:i + n])
        total += 1
        if gram in seen:
            repeated += 1
        else:
            seen.add(gram)
    return total, repeated


def parse_text(text, path="<memory>", cap=DEFAULT_CAP, near=DEFAULT_NEAR,
               ngram=DEFAULT_NGRAM, cap_given=False):
    """Parse one log's text into a FileReport.  Pure: no file access."""
    report = FileReport(path=path)
    report.markers = {name: 0 for name, _ in MARKERS}

    detected_caps = []
    text_lines = []
    for line in text.splitlines():
        report.lines_read += 1

        m = CAP_NOTE_RE.search(line)
        if m:
            detected_caps.append(_num(m.group(2)))

        m = PROGRESS_RE.match(line)
        if m:
            detected_caps.append(_num(m.group(2)))

        m = REQUEST_RE.match(line)
        if m:
            report.requests += 1
            report.outputs.append(_num(m.group(3)))

        for name, pattern in MARKERS:
            if pattern.search(line):
                report.markers[name] += 1

        m = TEXT_RE.match(line)
        if m:
            text_lines.append(m.group(1))

    if cap_given:
        report.cap = cap
        report.cap_source = "option"
    elif detected_caps:
        report.cap = max(detected_caps)
        report.cap_source = "log"
    else:
        report.cap = cap
        report.cap_source = "default"

    threshold = max(0, report.cap - near)
    report.capped = sum(1 for n in report.outputs if n >= threshold and n > 0)

    joined = "\n".join(text_lines)
    report.text_chars = len(joined)
    report.ngram_total, report.ngram_repeated = repeated_ngrams(joined, ngram)
    return report


def parse_log(path, cap=DEFAULT_CAP, near=DEFAULT_NEAR, ngram=DEFAULT_NGRAM,
              limit=0, cap_given=False):
    text, _, truncated = read_log(path, limit)
    report = parse_text(text, path=path, cap=cap, near=near, ngram=ngram,
                        cap_given=cap_given)
    report.truncated = truncated
    return report


def _n(value):
    return "{:,}".format(value)


def format_report(report, near=DEFAULT_NEAR, ngram=DEFAULT_NGRAM):
    out = [report.path]
    tail = "  (--limit %d lines read)" % report.lines_read if report.truncated else ""
    out.append("  lines %s%s" % (_n(report.lines_read), tail))
    out.append("  requests %s   cap %s (from %s)   max output %s   capped %s (>= %s)"
               % (_n(report.requests), _n(report.cap), report.cap_source,
                  _n(report.max_output), _n(report.capped),
                  _n(max(0, report.cap - near))))
    markers = "   ".join("%s %s" % (name, _n(report.markers.get(name, 0)))
                         for name, _ in MARKERS)
    out.append("  markers: " + markers)
    if report.text_chars:
        out.append("  text %s chars   repeated %d-grams %s of %s"
                   % (_n(report.text_chars), ngram,
                      _n(report.ngram_repeated), _n(report.ngram_total)))
    else:
        out.append("  repeated %d-grams: no text in log" % ngram)
    return "\n".join(out)


def summarize(reports):
    names = [name for name, _ in MARKERS]
    totals = {name: 0 for name in names}
    requests = 0
    capped = 0
    text_logs = 0
    for r in reports:
        requests += r.requests
        capped += r.capped
        if r.text_chars:
            text_logs += 1
        for name in names:
            totals[name] += r.markers.get(name, 0)
    parts = ["requests %s" % _n(requests), "capped %s" % _n(capped)]
    parts += ["%s %s" % (name, _n(totals[name])) for name in names]
    parts.append("logs with text %s" % _n(text_logs))
    return "summary: " + "   ".join(parts)


def build_parser():
    p = argparse.ArgumentParser(
        description="Read-only loop incidence report for HyperStrata server/run logs.")
    p.add_argument("logs", nargs="+", help="one or more log files to read")
    p.add_argument("--cap", type=int, default=None,
                   help="override the output cap in tokens; default: the cap the log "
                        "declares, else %d" % DEFAULT_CAP)
    p.add_argument("--near", type=int, default=DEFAULT_NEAR,
                   help="count an output as capped within this many tokens of the cap "
                        "(default %d)" % DEFAULT_NEAR)
    p.add_argument("--ngram", type=int, default=DEFAULT_NGRAM,
                   help="n-gram size for the repetition measure (default %d)"
                        % DEFAULT_NGRAM)
    p.add_argument("--limit", type=int, default=0,
                   help="read at most this many lines per file (0: all)")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    reports = []
    failed = False
    for path in args.logs:
        try:
            report = parse_log(path, cap=args.cap or DEFAULT_CAP, near=args.near,
                               ngram=args.ngram, limit=args.limit,
                               cap_given=args.cap is not None)
        except OSError as e:
            print("%s: cannot read: %s" % (path, e), file=sys.stderr)
            failed = True
            continue
        reports.append(report)
        print(format_report(report, args.near, args.ngram))
        print()
    print(summarize(reports))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
