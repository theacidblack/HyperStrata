"""Which released bundle fits this PC, and the sentence when none does.

The engine resolves its own lane at run time, in its own workspace:
``arch/<arch>/platform/gpu_lane.cpp`` holds ``kLanes`` (one row a compute
capability), ``platform/gpu_tier.hpp`` holds ``kLaneRules`` (the kernel tier a
lane may run), and ``platform/device.cu`` holds ``cuda_arch_problem()`` (the
refusal a card gets when the binary carries no code for it).  This module is
the lab's copy of the same decision, made before a release bundle is picked:

* CUDA 13 alone covers the Blackwell lanes 100, 103 and 120;
* CUDA 12 alone covers the Pascal and Volta lanes 60, 61 and 70;
* 75, 80, 86, 89 and 90 run on either fat bundle, and CUDA 13 is preferred;
* 121 is in the engine's lane table but refused at load (DGX Spark / GB10),
  and 72 and 110 (Jetson Xavier and Thor) are not lanes the engine builds;
* macOS has no CUDA driver at all, so neither bundle can run there.

No subprocess, no network and no file read: every function takes the compute
capability and the OS name the host probe already found (``plan.Host.gpu_cc``
and ``plan._host_os(host)``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# The two compile families (dev/AGENTS.md, "the engine builds"; plan.py).
CUDA12_ONLY: tuple[int, ...] = (60, 61, 70)
CUDA13_ONLY: tuple[int, ...] = (100, 103, 120)
OVERLAP: tuple[int, ...] = (75, 80, 86, 89, 90)

# Lanes the engine deliberately does not build: the aarch64 Jetson modules.
JETSON_ONLY: dict[int, str] = {72: "Jetson Xavier", 110: "Jetson Thor"}
# In kLanes, refused at load: GB10 shares one memory pool with the CPU.
REFUSED_AT_LOAD: frozenset[int] = frozenset({121})

BUNDLE_IDS: dict[str, str] = {"12": "cuda12", "13": "cuda13"}

# The lane list the engine's own refusal names (gpu_lane.cpp: kLanes).
LANE_TEXT = "sm_60, sm_61, sm_70, sm_75, sm_80, sm_86, sm_89, sm_90, sm_100, sm_103, sm_120, sm_121"


@dataclass(frozen=True)
class BundleVerdict:
    """The bundle this PC takes, or the refusal that names why none does."""

    ok: bool
    lane: str
    bundle: str = ""
    family: str = ""
    sentence: str = ""


def lane_from_cc(cc: str | int | None) -> str:
    """``86``, ``8.6``, ``sm_86`` or ``86-real`` -> ``"86"``; ``12.0`` -> ``"120"``."""
    text = str("" if cc is None else cc).strip()
    match = re.match(r"^(?:sm_)?(\d+)(?:\.(\d+))?", text, re.IGNORECASE)
    if not match:
        return ""
    major, minor = match.group(1), match.group(2)
    return f"{major}{minor}" if minor is not None else major


def _is_macos(os_name: str) -> bool:
    return str(os_name or "").strip().lower() in ("mac", "macos", "darwin", "osx")


def _refuse(lane: str, sentence: str) -> BundleVerdict:
    return BundleVerdict(False, lane, sentence=sentence)


def _bundle(lane: str, family: str, sentence: str) -> BundleVerdict:
    return BundleVerdict(True, lane, BUNDLE_IDS[family], family, sentence)


def verdict(cc: str | int | None, os_name: str = "windows") -> BundleVerdict:
    """The recommended release bundle for one card on one OS."""
    lane = lane_from_cc(cc)
    if _is_macos(os_name):
        return _refuse(
            lane,
            "HyperStrata is CUDA only: macOS has no NVIDIA CUDA driver, so "
            "neither the cuda12 nor the cuda13 bundle can run there; use "
            "Windows or Linux on a supported NVIDIA card",
        )
    if not lane:
        return _refuse(
            "",
            "the compute capability is unknown, so no bundle can be picked; "
            "read it with nvidia-smi --query-gpu=name,compute_cap",
        )
    number = int(lane)
    if number in JETSON_ONLY:
        return _refuse(
            lane,
            f"sm_{lane} ({JETSON_ONLY[number]}) is not a lane this engine builds "
            f"for; the lanes are {LANE_TEXT}. It needs a build on the device "
            "itself, so no released bundle can be picked",
        )
    if number in REFUSED_AT_LOAD:
        return _refuse(
            lane,
            f"sm_{lane} is in the engine's lane table but refused at load "
            "(DGX Spark / GB10 shares one memory pool with the CPU); the "
            "released bundles cover lanes 60 to 120, so no bundle is picked",
        )
    if number in CUDA12_ONLY:
        return _bundle(
            lane,
            "12",
            f"this PC takes the cuda12 bundle: sm_{lane} is a CUDA-12-only lane "
            "that CUDA 13 dropped",
        )
    if number in CUDA13_ONLY:
        return _bundle(
            lane,
            "13",
            f"this PC takes the cuda13 bundle: sm_{lane} needs CUDA 13",
        )
    if number in OVERLAP:
        return _bundle(
            lane,
            "13",
            f"this PC takes the cuda13 bundle: sm_{lane} runs on either fat "
            "bundle, and the newer toolkit is preferred",
        )
    return _refuse(
        lane,
        f"sm_{lane} is not a lane this engine builds for; the lanes are "
        f"{LANE_TEXT}",
    )


def _same_bundle(verdict_row: BundleVerdict, file_name: str) -> bool:
    """True when the file name names no bundle, or the one this PC takes."""
    if not file_name:
        return True
    found = re.search(r"cu(12|13)", str(file_name), re.IGNORECASE)
    if found is None:
        return True
    return BUNDLE_IDS[found.group(1)] == verdict_row.bundle


def install_note(
    cc: str | int | None, os_name: str, file_name: str = ""
) -> str:
    """The one sentence an engine install adds, or '' when the pick fits.

    A refusal is always named.  A file name that carries ``cu12`` or ``cu13``
    is checked against the verdict, so a bundle picked by hand for the wrong
    toolkit family is said out loud.  Nothing here blocks: the engine still
    refuses a card it has no code for, at its own load.
    """
    row = verdict(cc, os_name)
    if not row.ok:
        return row.sentence
    if not _same_bundle(row, file_name):
        found = re.search(r"cu(12|13)", str(file_name), re.IGNORECASE)
        named = f"cu{found.group(1)}" if found is not None else "another bundle"
        return (
            f"{file_name} names {named} but this PC takes the {row.bundle} "
            "bundle; the engine refuses a lane it has no code for at load"
        )
    return ""


__all__ = [
    "BUNDLE_IDS",
    "BundleVerdict",
    "CUDA12_ONLY",
    "CUDA13_ONLY",
    "JETSON_ONLY",
    "LANE_TEXT",
    "OVERLAP",
    "REFUSED_AT_LOAD",
    "install_note",
    "lane_from_cc",
    "verdict",
]
