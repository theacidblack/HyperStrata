"""The lab's bundle resolver: one lane per supported card, a refusal otherwise.

The table mirrors the engine's own lane table (kLanes / kLaneRules) and the
release split: CUDA 12 only for 60, 61 and 70; CUDA 13 only for 100, 103 and
120; either for 75, 80, 86, 89 and 90, with CUDA 13 preferred.  No process, no
card and no file: every case is the pure function.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services import bundle  # noqa: E402

BUNDLE_CASES = (
    ("6.0", "cuda12"),
    ("61", "cuda12"),
    ("7.0", "cuda12"),
    ("7.5", "cuda13"),
    ("8.0", "cuda13"),
    ("8.6", "cuda13"),
    ("8.9", "cuda13"),
    ("9.0", "cuda13"),
    ("10.0", "cuda13"),
    ("10.3", "cuda13"),
    ("12.0", "cuda13"),
    ("86-real", "cuda13"),
    ("sm_86", "cuda13"),
)

REFUSAL_CASES = (
    ("12.1", "refused at load"),
    ("7.2", "not a lane this engine builds for"),
    ("11.0", "not a lane this engine builds for"),
    ("69", "not a lane this engine builds for"),
    ("", "compute capability is unknown"),
)


@pytest.mark.parametrize("cc,bundle_id", BUNDLE_CASES)
def test_a_supported_lane_takes_its_bundle(cc: str, bundle_id: str) -> None:
    row = bundle.verdict(cc, "windows")
    assert row.ok, row.sentence
    assert row.bundle == bundle_id
    assert bundle_id in row.sentence
    assert row.lane


@pytest.mark.parametrize("cc,reason", REFUSAL_CASES)
def test_a_refused_lane_is_named(cc: str, reason: str) -> None:
    row = bundle.verdict(cc, "linux")
    assert row.ok is False
    assert row.bundle == ""
    assert reason in row.sentence


def test_121_is_refused_at_load_not_silently_bundled() -> None:
    row = bundle.verdict("12.1", "windows")
    assert row.ok is False
    assert "sm_121" in row.sentence
    assert "DGX Spark" in row.sentence


def test_a_jetson_module_is_refused_by_name() -> None:
    xavier = bundle.verdict("7.2", "linux")
    thor = bundle.verdict("11.0", "linux")
    assert "Jetson Xavier" in xavier.sentence
    assert "Jetson Thor" in thor.sentence


def test_macos_is_a_cuda_only_refusal_on_every_card() -> None:
    row = bundle.verdict("8.6", "macos")
    assert row.ok is False
    assert "CUDA only" in row.sentence
    assert "cuda13" in row.sentence, "the refusal names both bundles"


def test_the_overlap_prefers_cuda_13() -> None:
    for cc in bundle.OVERLAP:
        row = bundle.verdict(cc, "windows")
        assert row.family == "13", f"sm_{cc} runs on either bundle; 13 is preferred"


def test_install_note_is_silent_when_the_pick_fits() -> None:
    assert bundle.install_note("8.6", "windows", "hyper-cu13-0.2.0.exe") == ""
    assert bundle.install_note("6.1", "linux", "hyper-cu12-0.2.0") == ""
    assert bundle.install_note("8.6", "windows", "hyper.exe") == ""


def test_install_note_names_a_mismatched_bundle_by_its_file_name() -> None:
    note = bundle.install_note("8.6", "windows", "hyper-cu12-0.2.0.exe")
    assert "cu12" in note
    assert "cuda13" in note


def test_install_note_surfaces_a_refusal() -> None:
    note = bundle.install_note("7.2", "windows", "hyper.exe")
    assert "Jetson Xavier" in note
