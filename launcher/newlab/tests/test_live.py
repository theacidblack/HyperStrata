"""The live parser: real log shapes, reasons, and the 60-sample ring."""

from __future__ import annotations

import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services.live import (  # noqa: E402
    FIELDS,
    HISTORY_LEN,
    SAMPLE_SECONDS,
    LiveFeed,
    LiveReading,
    parse,
    spark,
)

READ = "   read      8,192 /   8,192     12.4 s     661 tok/s"
REQ = "    req    8,192       0     12 ms    661 tok/s    81.3 tok/s"
DONE = "   done       41      0.5 s    81.3 tok/s   drafts 72%   cache 88.4%"


# --------------------------------------------------------------------------
# Real-shaped lines
# --------------------------------------------------------------------------
def test_done_and_req_lines_give_every_number() -> None:
    reading = parse([READ, REQ, DONE])
    assert reading.prefill_rate == 661.0
    assert reading.prefill_tokens == 8192
    assert reading.decode_rate == 81.3
    assert reading.tokens == 41
    assert reading.seconds == 0.5
    assert reading.kv_percent == 88.4
    assert reading.hit_percent is None
    assert "expert cache" in reading.reason("hit")
    assert reading.phase == "done"


def test_done_line_alone_still_carries_tokens_time_and_cache() -> None:
    reading = parse([DONE])
    assert (reading.tokens, reading.seconds, reading.decode_rate) == (41, 0.5, 81.3)
    assert reading.kv_percent == 88.4


def test_old_done_line_carries_the_expert_cache_hit() -> None:
    line = (
        "done: 41 tokens in 0.5 s (81.3 tok/s), "
        "expert cache 91.2% hit, drafts accepted 30 of 41"
    )
    reading = parse([line])
    assert reading.hit_percent == 91.2
    assert reading.decode_rate == 81.3
    assert reading.phase == "done"


def test_request_line_prefill_rate_is_not_reported_for_a_cached_prompt() -> None:
    line = "request prompt 8192 cached 4096 output 41 something prefill 900.0 tok/s decode 81.3 tok/s"
    reading = parse([line])
    assert reading.prefill_tokens == 8192
    assert reading.prefill_rate is None
    assert reading.decode_rate == 81.3
    assert reading.tokens == 41


def test_a_live_answer_line_sets_the_phase_and_the_rate() -> None:
    reading = parse([" answer      41 /     512      0.5 s    81.3 tok/s"])
    assert reading.phase == "answering"
    assert reading.decode_rate == 81.3


def test_a_missing_number_reads_n_a_with_its_reason_and_never_zero() -> None:
    reading = parse([])
    for key in FIELDS:
        text = reading.text(key)
        assert text.startswith("n/a - "), key
        assert text != "0"
    assert reading.phase == "idle"


def test_an_empty_value_is_never_shown_as_zero() -> None:
    reading = parse([" done      41      0.5 s       - tok/s"])
    assert reading.tokens == 41
    assert reading.decode_rate is None
    assert reading.text("decode").startswith("n/a - ")


def test_unknown_lines_leave_every_number_empty() -> None:
    reading = parse(["an ordinary line", "another line"])
    assert reading.decode_rate is None
    assert reading.tokens is None
    assert reading.text("kv").startswith("n/a - ")


# --------------------------------------------------------------------------
# Ring buffer and sparkline
# --------------------------------------------------------------------------
def test_the_sparkline_keeps_the_last_sixty_samples() -> None:
    feed = LiveFeed()
    for index in range(1, 71):
        feed.observe([f" answer  {index} / 512  0.5 s  {index}.0 tok/s"])
    samples = feed.samples("decode")
    assert len(samples) == HISTORY_LEN
    assert samples[0] == 11.0
    assert samples[-1] == 70.0
    glyphs = feed.spark("decode", width=60)
    assert len(glyphs) == 60
    assert " " not in glyphs


def test_rates_have_their_own_rings_and_sampling_can_be_off() -> None:
    feed = LiveFeed()
    feed.observe([REQ, DONE], sample=True)
    feed.observe([REQ], sample=False)
    assert feed.samples("decode") == (81.3,)
    assert feed.samples("prefill") == (661.0,)


def test_spark_leaves_a_gap_blank_and_scales_to_the_top() -> None:
    assert spark([], width=8) == ""
    assert spark([None, None], width=8) == "  "
    glyphs = spark([10.0, 20.0], width=8)
    assert len(glyphs) == 2
    assert glyphs[0] < glyphs[1]


def test_the_sample_period_is_one_second() -> None:
    assert SAMPLE_SECONDS == 1.0
    assert HISTORY_LEN == 60
    assert isinstance(LiveReading(), LiveReading)
