"""Every flag the registry offers has one plain, short, specific sentence."""

from __future__ import annotations

import re
import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services import flag_docs, flags  # noqa: E402

BANNED = ("simply", "powerful", "seamless", "blazing", "amazing", "best-in-class")
ARCHES = ("qwen35moe", "flint", "inkling2")

def sentences(text: str) -> list[str]:
    return [part for part in re.split(r"[.!?]+", text) if part.strip()]


def test_every_visible_flag_has_a_specific_short_sentence() -> None:
    checked = 0
    for arch in ARCHES:
        for flag in flags.visible_flags(arch):
            assert flag_docs.is_documented(flag.name, flag.field), (
                f"{arch}: {flag.name} falls back to the generic sentence"
            )
            text = flag_docs.describe(flag.name, flag.field)
            parts = sentences(text)
            assert len(parts) == 1, f"{flag.name} is more than one sentence: {text}"
            assert len(text.split()) <= 20, f"{flag.name} is too long: {text}"
            assert len(text) <= flag_docs.MAX_DOC_CHARS, (
                f"{flag.name} runs past the WHAT IT DOES cell: {text}"
            )
            lowered = text.lower()
            for word in BANNED:
                assert word not in lowered, f"{flag.name} uses {word}: {text}"
            checked += 1
    assert checked > 0


def test_every_documented_field_key_has_a_sentence() -> None:
    for key in flag_docs.FIELD_DOCS:
        text = flag_docs.describe("", key)
        assert text == flag_docs.FIELD_DOCS[key]
        assert len(sentences(text)) == 1
        assert len(text.split()) <= 20
        assert len(text) <= flag_docs.MAX_DOC_CHARS, f"{key} is too wide: {text}"


def test_a_missing_entry_gets_the_one_safe_fallback() -> None:
    text = flag_docs.describe("--not-a-real-flag")
    assert text
    assert not flag_docs.is_documented("--not-a-real-flag")
    assert len(sentences(text)) == 1


# --- the full entry table the value picker reads -----------------------


def registry_names() -> set[str]:
    return {row.name for row in flags.all_rows()}


def test_every_registry_row_has_a_docs_entry() -> None:
    missing = sorted(name for name in registry_names() if not flag_docs.has_entry(name))
    assert not missing, f"rows with no entry: {missing}"


def test_no_docs_entry_invents_a_row() -> None:
    known = registry_names() | set(flag_docs.NEW_KEYS)
    extra = sorted(set(flag_docs.DOC_ENTRIES) - known)
    assert not extra, f"entries that are in no registry: {extra}"


def test_every_entry_says_what_it_does() -> None:
    for name, entry in flag_docs.DOC_ENTRIES.items():
        assert entry.what.strip(), name
        assert entry.what != "PENDING", name
        assert entry.channel in ("argv", "env"), name
        assert entry.sent in (True, False, "PENDING"), name
        assert entry.saved in (True, False, "PENDING"), name
        assert entry.why.strip(), name


def test_every_switch_entry_names_both_meanings() -> None:
    checked = 0
    for row in flags.all_rows():
        if row.kind != "switch":
            continue
        entry = flag_docs.entry(row.name)
        assert entry.choices.get("on"), f"{row.name} does not say what on means"
        assert entry.choices.get("off"), f"{row.name} does not say what off means"
        checked += 1
    assert checked > 0


def test_a_numeric_entry_keeps_its_standard_inside_the_range() -> None:
    # Only a row whose range the code states carries both bounds; a row with
    # no recorded bounds is not a numeric entry and is left to PENDING.
    checked = 0
    for name, entry in flag_docs.DOC_ENTRIES.items():
        if entry.minimum is None or entry.maximum is None:
            continue
        assert entry.minimum <= entry.maximum, name
        assert entry.standard not in ("", "PENDING"), name
        try:
            standard = float(entry.standard)
        except ValueError:
            # A word is not a value in the range: auto lets the engine pick,
            # unset keeps the engine's compiled value.
            assert entry.standard in ("auto", "unset"), name
            continue
        assert entry.minimum <= standard <= entry.maximum, name
        checked += 1
    assert checked >= 7, f"only {checked} entries state a range"


def test_the_new_mtp_and_qwen4_rows_state_their_values() -> None:
    assert flag_docs.entry("--mtp-min-p").standard == "0.05"
    assert flag_docs.entry("--mtp-top-p").standard == "0.95"
    assert flag_docs.entry("--mtp-temperature").standard == "0.7"
    depth = flag_docs.entry("--mtp-max-depth")
    assert (depth.minimum, depth.maximum, depth.standard) == (1, 3, "3")
    draft = flag_docs.entry("HYPER_QWEN4_DRAFT_MAX")
    assert (draft.minimum, draft.maximum, draft.standard) == (1, 3, "3")
    for name in flag_docs.NEW_KEYS:
        assert flag_docs.has_entry(name), name

