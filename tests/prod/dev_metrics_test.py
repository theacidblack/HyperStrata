"""tests/prod/dev_metrics_test.py - the shipped dev log reader reads its own format.

A run with the engine log on writes one ``DEV`` line per request and one ``DEV_RUN`` line.  The
reader in ``tools/dev_metrics.py`` must turn that into a table, keep the request order, survive a
missing field, and flag the request that is above twice the run's median.  It is a plain unit test:
no model, no card, no log file, no server.
"""
from __future__ import annotations

import io
import sys
from contextlib import redirect_stderr
from pathlib import Path

DEV = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DEV / "tests" / "lib"))
sys.path.insert(0, str(DEV / "tools"))
from suite import Suite  # noqa: E402
import dev_metrics as DM  # noqa: E402

FIXTURE = """\
hyper: loaded in 12.3 s; expert cache 1000 experts
DEV req=1 pos=20000 ctx=131072 asked=20000 reused=0 read=20000 prompt_ms=20000 pp=1000 gen=10 dec_ms=200 ttft_ms=20000 answer_ms=20200 ple_pages=800
DEV req=2 pos=20100 ctx=131072 asked=100 reused=20000 read=100 prompt_ms=30 pp=3333 gen=5 dec_ms=50 ttft_ms=30 answer_ms=80 ple_pages=10
a normal engine line that is not a dev line
DEV req=3 pos=20200 ctx=131072 asked=100 reused=20100 read=100 prompt_ms=1200 pp=83 gen=5 dec_ms=50 ttft_ms=1200 answer_ms=1250 ple_pages=820
DEV_RUN requests=3 asked=20200 reused=40100 read=20200 gen=20 dec_ms=300 token_weighted_tg=66.7 ttft_med=1200
"""


def main() -> int:
    s = Suite("dev_metrics")

    requests, run = DM.parse_log(FIXTURE)
    s.eq([row["req"] for row in requests], ["1", "2", "3"], "every request, in order")
    s.check(run is not None, "the run line is found")
    s.eq((run or {}).get("token_weighted_tg"), "66.7", "the run totals keep their values")

    s.eq(DM.parse_log("xDEV req=1\n")[0], [], "a prefixed line is not a dev line")
    s.check(DM.parse_log("xDEV_RUN requests=1\n")[1] is None, "a prefixed run line is ignored")
    s.check(DM.parse_kv("strata serve: prompt 20000 tokens") is None, "an engine line is ignored")
    s.check(DM.parse_kv("") is None, "an empty line is ignored")
    s.eq(DM.parse_kv("DEV req=1 keepme noequals bad==x"),
         {"req": "1", "bad": "=x"}, "a malformed token is skipped, the rest survives")

    s.eq(DM.slow_rows(requests), [0], "only the request above twice the median is flagged")
    s.eq(DM.slow_rows(DM.parse_log("DEV req=1 ttft_ms=900 answer_ms=1000\n")[0]), [],
         "one request is its own median, so it is never slow")

    header = DM.render_table(requests)[0]
    s.eq(header.split(), ["idx", *DM.COLUMNS], "the table keeps the pinned column order")
    table = DM.render_table(requests)
    s.eq(len(table), 4, "one header plus one line per request")
    s.check(table[1].startswith("*"), "the slow request carries the star")
    s.check(table[3].startswith(" "), "a normal request carries no star")
    s.has(DM.render_table(DM.parse_log("DEV req=7\n")[0])[1], "-", "a missing column prints a dash")

    summary = "\n".join(DM.render_summary(requests, run))
    s.has(summary, "median_ttft_ms  1200.0", "the TTFT median is printed")
    s.has(summary, "slow  0", "the slow rows are named by index")
    s.has(summary, "requests=3", "the run line is printed")

    s.check((DEV / "tools" / "dev_metrics.py").is_file(), "the tool ships with the tree")
    with redirect_stderr(io.StringIO()):
        code = DM.main([str(DEV / "README.md")])
    s.eq(code, 2, "a log with no DEV line is an error")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
