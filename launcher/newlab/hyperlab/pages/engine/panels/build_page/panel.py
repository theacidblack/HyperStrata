"""Build settings: one aligned field per build choice.

The GPU lane list and the CPU floor list are not printed here.  Each is one
row that opens the same picker the ``p`` and ``i`` keys open, so the choice is
reachable, editable and shown once.  The exact commands are written to the
build log when a build starts, which is where the build is read.
"""

from __future__ import annotations

from pathlib import Path

from textual.app import ComposeResult

from hyperlab.components import KvRow, Section
from hyperlab.services import build_config

LANE_ROWS = (
    ("Current GPU (auto)", "", "this card", True),
    ("Pascal P100", "60-real", "CUDA 12.x only", False),
    ("Pascal GTX 10", "61-real", "CUDA 12.x only", False),
    ("Volta V100", "70-real", "CUDA 12.x only", False),
    ("Turing GTX 16 / RTX 20", "75-real", "CUDA 12 or 13", False),
    ("Ampere A100 / A30", "80-real", "CUDA 12 or 13", False),
    ("Ampere RTX 30 / A10 / A40", "86-real", "CUDA 12 or 13", False),
    ("Ada RTX 40 / L4 / L40", "89-real", "CUDA 12 or 13", False),
    ("Hopper H100 / H200", "90-real", "CUDA 12 or 13", False),
    ("Blackwell B100 / B200", "100-real", "CUDA 13 only", False),
    ("Blackwell B300 / GB300", "103-real", "CUDA 13 only", False),
    ("Blackwell RTX 50", "120-real", "CUDA 13.0+", False),
    ("GB10 / DGX Spark", "121-real", "aarch64: refused, no NEON kernels", False),
)

ISA_ROWS = (
    ("This CPU", "auto", "native on this CPU", True),
    ("AVX-512", "avx512", "x86-64-v4: F/CD/BW/DQ/VL, 2017+", False),
    ("AVX2", "avx2", "x86-64-v3: AVX2, FMA, F16C, BMI2, 2013+", False),
    ("AVX", "avx", "SSE4.2 + AVX, no FMA, 2011", False),
    ("SSE4.2", "none", "SSE4.2, 2008+", False),
)


class PageSettingsPanel(Section):
    ROWS = (
        ("GPU lanes", "build-gpu"),
        ("CPU floor", "build-cpu"),
        ("toolkit", "build-toolkit"),
        ("generator", "build-generator"),
        ("jobs", "build-jobs"),
        ("folder", "build-folder"),
        ("extra", "build-extra"),
        ("bundle", "build-bundle"),
        ("sm60", "build-sm60"),
        ("plan", "build-note"),
    )

    def __init__(self) -> None:
        super().__init__("Build settings")
        self._rows: dict[str, KvRow] = {}
        self._view = None

    def compose(self) -> ComposeResult:
        yield self.header()
        for label, row_id in self.ROWS:
            # The plan notes are read-only; only a control Enter can change is
            # a cursor stop.
            classes = "sel-row" if row_id != "build-note" else ""
            row = KvRow(label, "", value_id=row_id, id=f"row-{row_id}", classes=classes)
            self._rows[row_id] = row
            yield row

    def set_view(self, host, settings, current, build, cost: str) -> None:
        self._view = (host, settings, current, build, cost)
        self._paint()

    def _paint(self) -> None:
        if self._view is None:
            return
        host, settings, current, build, cost = self._view
        arch_label = "auto"
        if settings.lanes:
            arch_label = "manual (" + ";".join(str(lane) for lane in settings.lanes) + ")"
        elif current.arch:
            arch_label = f"auto ({current.arch})"
        # A value names both the choice and what it resolved to, once: the
        # note is left for the key, never for a second copy of the value.
        toolkit = settings.toolkit or "auto"
        if toolkit == "auto" and current.toolkit:
            toolkit = f"auto ({current.toolkit})"
        generator = settings.generator or "auto"
        if generator == "auto" and current.generator:
            generator = f"auto ({current.generator})"
        folder = Path(current.build_dir).name if current.build_dir else ""
        floor, _floor_note = build_config.floor_display(settings, host)
        values = {
            "build-gpu": arch_label,
            "build-cpu": floor,
            "build-toolkit": toolkit,
            "build-generator": generator,
            "build-jobs": str(settings.jobs or ""),
            "build-folder": folder,
            "build-extra": settings.extra.strip() or "none",
            "build-bundle": "on" if str(settings.bundle) == "1" else "off",
            "build-sm60": str(settings.sm60 or "auto"),
            "build-note": "\n".join(current.notes),
        }
        notes = {
            "build-gpu": "Enter picks",
            "build-cpu": "Enter picks",
            "build-toolkit": "Enter cycles",
            "build-generator": "Enter cycles",
            "build-jobs": "Enter edits",
            "build-folder": "Enter edits",
            "build-extra": "Enter edits, - clears",
            "build-bundle": "Enter toggles",
            "build-sm60": "Enter cycles",
            "build-note": "",
        }
        for row_id, row in self._rows.items():
            row.set_value(values[row_id], notes[row_id])
        # No plan notes: an empty selectable row is not a control.
        self._rows["build-note"].display = bool(current.notes)


__all__ = [
    "ISA_ROWS",
    "LANE_ROWS",
    "PageSettingsPanel",
]
