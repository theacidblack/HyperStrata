"""GPU lane advice: the sentence a run warning and the editor KV row show.

A pure port of ``launcher/legacy/lab/platform.ps1``: ``Get-GpuLane``,
``Get-GpuLaneNote``, ``Get-GpuLaneKvNote``, ``Test-GpuLaneKvWarn``,
``Get-GpuLaneHint``, ``Get-GpuLaneCuda``, ``Get-GpuLaneEngineCuda`` and
``Get-GpuLaneToolkitDrift``.  The text is the same the legacy lab showed; the
engine's own table is the reference for the numbers.

No subprocess, no file read, no hardware: every function is pure and takes the
compute capability as the lab stores it (``"86"`` or ``"86-real"``).

Usage::

    advice = lane_advice("86", "q4_0", 131072)
    advice.hint      # editor row: lane sm_86 Ampere (consumer) ...
    advice.kv_note   # '' when the lane has nothing to say about the format
    advice.warn      # True only for lane 60, the warning case
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Lane:
    """One row of the legacy lane table (platform.ps1: GpuLaneTable)."""

    cc: str
    family: str
    cuda: str
    note: str = ""
    engine_cuda: str = ""


LANES: tuple[Lane, ...] = (
    Lane(
        "60",
        "Pascal (GP100)",
        "12.9",
        "GP100 has no DP4A and no mma.sync: attention and the int8 cache run "
        "the portable fallback, and half arithmetic is the only fast unit here",
    ),
    Lane(
        "61",
        "Pascal (GP10x)",
        "12.9",
        "this lane has no tensor cores and half arithmetic runs at 1/64, so "
        "q8_0 (DP4A) is expected to be the faster cache here, not q4_0 (not measured)",
    ),
    Lane(
        "70",
        "Volta",
        "12.9",
        "Volta has no ldmatrix, no cp.async and no int8 tensor cores: attention "
        "runs the Pascal fallback",
    ),
    Lane(
        "75",
        "Turing",
        "current",
        "Turing has no cp.async and no m16n8k16/k32 int8 mma; it has IMMA "
        "m8n8k16, which this engine does not use",
    ),
    Lane(
        "80",
        "Ampere (data centre)",
        "current",
        "8.0 holds 2048 threads an SM and 163 KiB of shared memory, unlike 8.6",
    ),
    Lane("86", "Ampere (consumer)", "current"),
    Lane(
        "89",
        "Ada Lovelace",
        "current",
        "8.9 holds 1536 threads an SM; GeForce Ada runs FP32-accumulate tensor "
        "math at half rate",
    ),
    Lane(
        "90",
        "Hopper",
        "current",
        "Hopper offers 227 KiB of shared memory, but the engine uses mma.sync "
        "rather than wgmma",
    ),
    Lane(
        "100",
        "Blackwell (data centre)",
        "current",
        "a plain sm_100 build has no tcgen05; mma.sync is native here. FP4 "
        "weights need the a/f target, which this build does not produce; MXFP4 "
        "files run the int8 tiles",
        engine_cuda="12.8",
    ),
    Lane(
        "103",
        "Blackwell Ultra",
        "current",
        "10.3 runs the int8 tensor path at a fraction of 10.0's rate: correct, "
        "but not the fast arm",
        engine_cuda="12.9",
    ),
    Lane(
        "120",
        "Blackwell (consumer)",
        "current",
        "12.0 holds 1536 threads an SM and 99 KiB of shared memory, not "
        "Hopper's 227 KiB",
        engine_cuda="12.8",
    ),
    Lane(
        "121",
        "Grace-Blackwell (GB10)",
        "current",
        "GB10 shares one memory pool with the CPU: the free-VRAM figure "
        "under-reports, and an overcommit freezes the machine",
        engine_cuda="12.9",
    ),
)

LANE_BY_CC: dict[str, Lane] = {lane.cc: lane for lane in LANES}

# The lab's supported build rule for Blackwell-class lanes (dev/AGENTS.md).
BUILD_FLOOR_CC = 100
BUILD_FLOOR_CUDA = "13.0"


@dataclass(frozen=True)
class LaneAdvice:
    """Everything the lab says about one lane for one run or edit."""

    cc: str
    family: str
    kv: str
    ctx: int
    note: str = ""
    kv_note: str = ""
    warn: bool = False
    hint: str = ""
    cuda: str = ""
    engine_cuda: str = ""
    toolkit_drift: str = ""

    @property
    def label(self) -> str:
        return f"lane sm_{self.cc} {self.family}" if self.cc else ""


def lane(cc: str | int | None) -> Lane | None:
    """The table row for ``86``, ``86-real`` or ``sm_86``; None when unknown."""
    text = "" if cc is None else str(cc)
    match = re.match(r"^(?:sm_)?(\d+)", text.strip(), re.IGNORECASE)
    if not match:
        return None
    return LANE_BY_CC.get(match.group(1))


def lane_note(cc: str | int | None) -> str:
    """The card sentence a start shows, or '' when the lane has nothing to say."""
    row = lane(cc)
    return row.note if row else ""


def lane_kv_note(cc: str | int | None, kv: str, ctx: int = 0) -> str:
    """The cache advice for a lane, a KV format and a context."""
    row = lane(cc)
    if row is None:
        return ""
    value = "" if kv is None else str(kv)
    if row.cc == "61":
        if value == "q4_0":
            return (
                "this lane has DP4A and only 1/64-rate half arithmetic, so "
                "q8_0 is expected to beat q4_0 here (not measured)"
            )
        if value == "q8_0":
            return (
                "q8_0 is the expected fast cache on this lane (not measured); "
                "q4_0 is the default"
            )
    if row.cc == "60":
        if value == "q8_0":
            return (
                "GP100 has no DP4A, so q8_0 runs the portable int8 path here: "
                "the engine can run it, but it is not the fast arm"
            )
        if value == "fp16" and ctx >= 131072:
            return (
                "fp16 KV takes about 3.6 times the q4_0 bytes, and at 131072 it "
                "usually runs out of memory on this lane; q4_0 is the safe choice"
            )
    return ""


def lane_kv_warn(cc: str | int | None, kv: str, ctx: int = 0) -> bool:
    """Whether that advice is a warning for this run (legacy lane 60 cases)."""
    row = lane(cc)
    if row is None or row.cc != "60":
        return False
    value = "" if kv is None else str(kv)
    if value == "q8_0":
        return True
    if value == "fp16" and ctx >= 131072:
        return True
    return False


def lane_cuda(cc: str | int | None) -> str:
    """The last toolkit that compiles the lane."""
    row = lane(cc)
    return row.cuda if row else ""


def lane_engine_cuda(cc: str | int | None) -> str:
    """The first toolkit the engine's own lane table allows, when known."""
    row = lane(cc)
    return row.engine_cuda if row else ""


def lane_toolkit_drift(cc: str | int | None) -> str:
    """One sentence where the lab rule and the engine table start differently."""
    row = lane(cc)
    if row is None or not row.engine_cuda:
        return ""
    return (
        f"the engine table builds this lane from CUDA {row.engine_cuda} to "
        f"current; the lab's build page needs CUDA {BUILD_FLOOR_CUDA} or newer, "
        "and that rule is unchanged"
    )


def lane_hint(cc: str | int | None, kv: str = "q4_0", ctx: int = 0) -> str:
    """One line for the editor: lane, its note and the cache advice."""
    row = lane(cc)
    if row is None:
        return ""
    text = f"lane sm_{row.cc} {row.family}"
    if row.note:
        text += ": " + row.note
    note = lane_kv_note(row.cc, kv, ctx)
    if note:
        text += f"   KV {kv}: {note}"
    return text


def lane_advice(
    cc: str | int | None, kv: str = "q4_0", ctx: int = 0
) -> LaneAdvice:
    """One lane's full advice; an unknown lane yields an empty ``cc``.

    ``kv`` is the run's cache format (``q4_0``, ``q8_0`` or ``fp16``) and
    ``ctx`` the context in tokens.  The same text is what the legacy lab put on
    the run warning and the editor KV row.
    """
    row = lane(cc)
    if row is None:
        return LaneAdvice(cc="", family="", kv=str(kv or ""), ctx=int(ctx or 0))
    value = str(kv or "")
    return LaneAdvice(
        cc=row.cc,
        family=row.family,
        kv=value,
        ctx=int(ctx or 0),
        note=row.note,
        kv_note=lane_kv_note(row.cc, value, ctx),
        warn=lane_kv_warn(row.cc, value, ctx),
        hint=lane_hint(row.cc, value, ctx),
        cuda=row.cuda,
        engine_cuda=row.engine_cuda,
        toolkit_drift=lane_toolkit_drift(row.cc),
    )


__all__ = [
    "BUILD_FLOOR_CC",
    "BUILD_FLOOR_CUDA",
    "LANES",
    "LANE_BY_CC",
    "Lane",
    "LaneAdvice",
    "lane",
    "lane_advice",
    "lane_cuda",
    "lane_engine_cuda",
    "lane_hint",
    "lane_kv_note",
    "lane_kv_warn",
    "lane_note",
    "lane_toolkit_drift",
]
