"""The rest of the Build page, in the old page's words and order.

BUILD SETTINGS is a plain field list; GPU LANES and CPU INSTRUCTION SET are two
aligned columns; the cost sentence and EXACT COMMANDS close the page.  Every
value wraps at the label column and is never cut; a missing value is blank.
"""

from __future__ import annotations

import re
from pathlib import Path

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.message import Message
from textual.widgets import Static

from hyperlab import plan
from hyperlab.components import KvRow, Section
from hyperlab.services import build_config
from hyperlab.tokens import palette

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

LANE_NOTE = (
    "Click a lane to tick it, or press P: enter or space ticks and unticks, "
    "backspace returns to the page."
)
ISA_NOTE = (
    "Click a floor to tick it, or press I: tick several to build for the "
    "oldest, so one engine runs on all."
)


def _theme_colour(widget, role: str) -> str:
    theme = getattr(widget.app, "theme", palette.DEFAULT_THEME)
    return palette.colour(theme, role)


class PageSettingsPanel(Section):
    ROWS = (
        ("gpu", "build-gpu"),
        ("toolkit", "build-toolkit"),
        ("cuda path", "build-cuda-path"),
        ("generator", "build-generator"),
        ("jobs", "build-jobs"),
        ("folder", "build-folder"),
        ("extra", "build-extra"),
        ("bundle", "build-bundle"),
        ("notes", "build-note"),
    )

    def __init__(self) -> None:
        super().__init__("Build settings")
        self._rows: dict[str, KvRow] = {}
        self._view = None

    def compose(self) -> ComposeResult:
        yield self.header()
        for label, row_id in self.ROWS:
            row = KvRow(label, "", value_id=row_id, id=f"row-{row_id}", classes="sel-row")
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
        toolkit = settings.toolkit or "auto"
        toolkit_note = "Enter cycles"
        if toolkit == "auto" and current.toolkit:
            toolkit_note = f"uses CUDA {current.toolkit}   Enter cycles"
        cuda_path = ""
        if current.toolkit:
            for item in host.toolkits:
                if item.version == current.toolkit:
                    cuda_path = item.path
                    break
        generator = settings.generator or "auto"
        generator_note = "Enter cycles"
        if generator == "auto" and current.generator:
            generator_note = f"resolves to {current.generator}   Enter cycles"
        folder = Path(current.build_dir).name if current.build_dir else ""
        folder_note = "Enter edits"
        if folder and folder == settings.dir or (
            folder.startswith("build-hyper") and settings.dir.startswith("build-hyper")
        ):
            folder_note = "follows the lane   Enter edits"
        extra = settings.extra.strip() or "(none)"
        target_label = str(getattr(current, "target_word", "") or "") or (
            build_config.target_label(settings, host)
        )
        target_note = str(getattr(current, "target_note", "") or "") or "Enter picks"
        values = {
            "build-gpu": arch_label,
            "build-toolkit": toolkit,
            "build-cuda-path": cuda_path,
            "build-generator": generator,
            "build-jobs": str(settings.jobs or ""),
            "build-folder": folder,
            "build-extra": extra,
            "build-bundle": "on" if str(settings.bundle) == "1" else "off",
            "build-note": "\n".join(current.notes),
        }
        notes = {
            "build-run": "Enter builds",
            "build-target": target_note,
            "build-gpu": "Enter jumps to the lanes below",
            "build-toolkit": toolkit_note,
            "build-cuda-path": "",
            "build-generator": generator_note,
            "build-jobs": "Enter edits",
            "build-folder": folder_note,
            "build-extra": "Enter edits, - clears",
            "build-bundle": "Enter toggles",
            "build-note": "",
        }
        for row_id, row in self._rows.items():
            row.set_value(values[row_id], notes[row_id])
        self._rows["build-cuda-path"].display = bool(cuda_path)
        # No plan notes: an empty selectable row is not a control.
        self._rows["build-note"].display = bool(current.notes)


class LanesPanel(Section):
    """The lane list, one selectable row per lane.

    The page owns the cursor and the tick; the picker applies the same values,
    so both paths write the same ``build.json``.
    """

    DEFAULT_CSS = """
    LanesPanel .lane-row,
    LanesPanel .section-note {
        height: 1;
        width: 1fr;
    }
    LanesPanel .lane-row.on {
        color: $accent;
    }
    LanesPanel .section-note {
        height: auto;
        color: $on-surface-variant;
    }
    """

    class Toggled(Message):
        """One lane changed; ``lane`` 0 clears the list back to auto."""

        def __init__(self, lane: int) -> None:
            self.lane = lane
            super().__init__()

    def __init__(self) -> None:
        super().__init__("GPU lanes")
        self._settings = None
        self._host = None
        self._arch = ""
        self.index = 0

    def compose(self) -> ComposeResult:
        yield self.header()
        for position, _row in enumerate(LANE_ROWS):
            yield Static("", classes="lane-row sel-row", id=f"lane-row-{position}")
        yield Static(LANE_NOTE, classes="section-note")

    def set_view(self, host, settings, current, build, cost: str) -> None:
        self._host = host
        self._settings = settings
        self._arch = current.arch or ""
        self._paint()

    def on_resize(self, event: events.Resize) -> None:
        self._paint()

    def _marks(self) -> list[bool]:
        lanes = list(getattr(self._settings, "lanes", ()) or ())
        marks: list[bool] = []
        for _label, lane, _note, is_auto in LANE_ROWS:
            if is_auto:
                marks.append(not lanes)
                continue
            base = int(lane.split("-")[0])
            marks.append(base in lanes)
        return marks

    def _support(self, base: int) -> str:
        """Why this lane will not build with the current choices, or ""."""
        toolkit = str(getattr(self._settings, "toolkit", "") or "auto")
        if base and base < 75 and toolkit.startswith("13"):
            return "not supported yet: needs CUDA 12"
        if base >= 100 and toolkit.startswith("12"):
            return "not supported yet: needs CUDA 13"
        if base == 121:
            host = getattr(self, "_host", None)
            os_name = ""
            try:
                os_name = plan._host_os(host) if host is not None else ""
            except Exception:  # noqa: BLE001 - first frame
                os_name = ""
            if os_name and os_name != "linux":
                return "not supported yet: Linux aarch64 only"
        return ""

    def _paint(self) -> None:
        marks = self._marks()
        try:
            width = int(self.size.width or self.content_size.width or 100)
        except Exception:  # noqa: BLE001 - first frame
            width = 100
        compact = width < 80
        label_width = 20 if compact else 26
        for position, ((label, lane, note, is_auto), mark) in enumerate(
            zip(LANE_ROWS, marks)
        ):
            try:
                row = self.query_one(f"#lane-row-{position}", Static)
            except Exception:  # noqa: BLE001 - first frame
                return
            shown = self._arch if is_auto and self._arch else lane
            note_text = note.split(",")[0] if compact else note
            text = (
                f"[{'x' if mark else ' '}] {label[:label_width].ljust(label_width)} "
                f"{shown.ljust(10)} {note_text}"
            )
            base = 0
            try:
                base = int(str(lane).split("-")[0] or 0)
            except ValueError:
                base = 0
            support = "" if is_auto else self._support(base)
            if support:
                text += "   " + support
            row.update(text)
            row.set_class(mark, "on")
            row.set_class(bool(support), "unsupported")

    def move(self, delta: int) -> None:
        self.index = max(0, min(len(LANE_ROWS) - 1, self.index + int(delta)))
        self._paint()

    def _position_of(self, widget) -> int | None:
        ident = str(getattr(widget, "id", "") or "")
        if ident.startswith("lane-row-"):
            try:
                return int(ident.rsplit("-", 1)[1])
            except ValueError:
                return None
        return None

    def action_up(self) -> None:
        self.move(-1)

    def action_down(self) -> None:
        self.move(1)

    def action_toggle(self) -> None:
        _label, lane, _note, is_auto = LANE_ROWS[self.index]
        if is_auto:
            self.post_message(self.Toggled(0))
            return
        try:
            self.post_message(self.Toggled(int(lane.split("-")[0])))
        except ValueError:
            return

    def action_untick(self) -> None:
        _label, lane, _note, is_auto = LANE_ROWS[self.index]
        if is_auto:
            return
        lanes = list(getattr(self._settings, "lanes", ()) or ())
        try:
            base = int(lane.split("-")[0])
        except ValueError:
            return
        if base in lanes:
            self.post_message(self.Toggled(base))


class IsaPanel(Section):
    """The CPU floor list, with the same cursor, click and tick as the lanes."""

    can_focus = True
    DEFAULT_CSS = """
    IsaPanel .isa-row,
    IsaPanel .isa-build,
    IsaPanel .section-note {
        height: 1;
        width: 1fr;
    }
    IsaPanel .isa-row.on {
        color: $accent;
    }
    IsaPanel .isa-build,
    IsaPanel .section-note {
        height: auto;
        color: $on-surface-variant;
    }
    """

    class Toggled(Message):
        """The picked floors; an empty tuple plus auto is the native build."""

        def __init__(self, values: tuple[str, ...]) -> None:
            self.values = tuple(values)
            super().__init__()

    def __init__(self) -> None:
        super().__init__("CPU instruction set")
        self._view = None
        self.index = 0

    def compose(self) -> ComposeResult:
        yield self.header()
        for position, _row in enumerate(ISA_ROWS):
            yield Static("", classes="isa-row sel-row", id=f"isa-row-{position}")
        yield Static("", classes="isa-build")
        yield Static(ISA_NOTE, classes="section-note")

    def set_view(self, host, settings, current, build, cost: str) -> None:
        self._view = (host, settings, current, build, cost)
        self._paint()

    def on_resize(self, event: events.Resize) -> None:
        self._paint()

    def _picked(self) -> list[str]:
        if self._view is None:
            return []
        floor = str(getattr(self._view[1], "floor", "auto") or "auto")
        pieces = [piece.strip().lower() for piece in floor.split(";") if piece.strip()]
        if not pieces or "auto" in pieces:
            return []
        return pieces

    def _marks(self) -> list[bool]:
        picked = self._picked()
        marks: list[bool] = []
        for _name, value, _desc, is_auto in ISA_ROWS:
            if is_auto:
                marks.append(not picked)
            else:
                marks.append(value in picked)
        return marks

    def _paint(self) -> None:
        if self._view is None:
            return
        host, settings, current, build, cost = self._view
        marks = self._marks()
        for position, ((name, value, desc, is_auto), mark) in enumerate(
            zip(ISA_ROWS, marks)
        ):
            try:
                row = self.query_one(f"#isa-row-{position}", Static)
            except Exception:  # noqa: BLE001 - first frame
                continue
            what = (
                f"auto - native {plan.ISA_LABEL.get(host.cpu_isa, host.cpu_isa or 'native')}"
                if is_auto
                else desc
            )
            row.update(
                f"[{'x' if mark else ' '}] {name.ljust(12)} {what}"
            )
            row.set_class(mark, "on")
        resolved = plan.resolve_floor(settings.floor, host)
        isa_label = plan.ISA_LABEL.get(
            resolved.floor or resolved.isa, resolved.floor or resolved.isa or "native"
        )
        if not resolved.floor:
            build_line = f"build: native for this CPU ({isa_label}), ggml native on"
        elif resolved.is_auto:
            build_line = f"build: {isa_label}, because this CPU has no AVX2; ggml native off"
        else:
            names = " + ".join(
                plan.ISA_LABEL.get(item, item)
                for item in sorted(resolved.picked, key=lambda x: plan.ISA_RANK[x])
            )
            build_line = f"build: {isa_label} (oldest of {names}); ggml native off"
        try:
            self.query_one(".isa-build", Static).update(build_line)
        except Exception:  # noqa: BLE001 - first frame
            pass

    def move(self, delta: int) -> None:
        self.index = max(0, min(len(ISA_ROWS) - 1, self.index + int(delta)))
        self._paint()

    def _position_of(self, widget) -> int | None:
        ident = str(getattr(widget, "id", "") or "")
        if ident.startswith("isa-row-"):
            try:
                return int(ident.rsplit("-", 1)[1])
            except ValueError:
                return None
        return None

    def action_up(self) -> None:
        self.move(-1)

    def action_down(self) -> None:
        self.move(1)

    def _post_values(self, picked: list[str]) -> None:
        order = [value for _n, value, _d, auto in ISA_ROWS if not auto]
        values = [value for value in order if value in picked]
        self.post_message(self.Toggled(tuple(values)))

    def action_toggle(self) -> None:
        _name, value, _desc, is_auto = ISA_ROWS[self.index]
        picked = self._picked()
        if is_auto:
            self._post_values([])
            return
        if value in picked:
            picked.remove(value)
        else:
            picked.append(value)
        self._post_values(picked)

    def action_untick(self) -> None:
        _name, value, _desc, is_auto = ISA_ROWS[self.index]
        if is_auto:
            return
        picked = self._picked()
        if value in picked:
            picked.remove(value)
            self._post_values(picked)



class CostNote(Static):
    DEFAULT_CSS = """
    CostNote {
        height: auto;
        width: 1fr;
        margin-top: $space-1;
        color: $on-surface-variant;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__("", **kwargs)

    def set_view(self, host, settings, current, build, cost: str) -> None:
        text = (
            "The first build fetches about 36 MB of llama.cpp once, then compiles "
            "every CUDA unit: minutes."
        )
        if cost == "recompile":
            text = (
                "These settings are new: every CUDA unit recompiles, about five "
                "minutes on this PC."
            )
        self.update(text)


class ExactPanel(Section):
    DEFAULT_CSS = """
    ExactPanel .exact-body {
        height: auto;
        width: 1fr;
    }
    """

    def __init__(self) -> None:
        super().__init__("Exact commands")
        self._view = None

    def compose(self) -> ComposeResult:
        yield self.header()
        yield Static("", classes="exact-body")

    def set_view(self, host, settings, current, build, cost: str) -> None:
        self._view = (host, settings, current, build, cost)
        self._paint()

    def on_resize(self, event: events.Resize) -> None:
        self._paint()

    def _paint(self) -> None:
        if self._view is None:
            return
        host, settings, current, build, cost = self._view
        try:
            width = self.content_size.width or self.size.width
        except Exception:  # noqa: BLE001 - first frame
            width = 0
        if width <= 0:
            width = 100
        lines: list[str] = []
        for label, argv in (
            ("configure", current.command),
            ("build", current.build),
            ("exe", [current.exe_path]),
        ):
            lines.extend(_wrap_command(label, _join(argv), width))
        resolved = plan.resolve_floor(settings.floor, host)
        if resolved.floor:
            label = plan.ISA_LABEL.get(resolved.floor, resolved.floor)
            cpu_note = (
                f"CPU floor {label} (STRATA_ISA_FLOOR={resolved.floor}): ggml and "
                f"the kernels build for it, not for this CPU."
            )
        else:
            cpu_note = "GGML_NATIVE=ON: the build uses this CPU's own instruction set."
        lines.append("")
        lines.append(cpu_note)
        try:
            self.query_one(".exact-body", Static).update("\n".join(lines))
        except Exception:  # noqa: BLE001 - first frame
            pass


def _join(argv: list[str]) -> str:
    out = []
    for item in argv:
        text = str(item)
        if re.search(r"\s", text):
            out.append(f'"{text}"')
        else:
            out.append(text)
    return " ".join(out)


def _wrap_command(label: str, text: str, width: int) -> list[str]:
    """Wrap one command at spaces under the value column, as the old page does."""
    lead = " " * 14
    avail = max(24, width - 14)
    rest = text
    lines: list[str] = []
    first = True
    while len(rest) > avail:
        cut = rest.rfind(" ", 0, avail)
        if cut < avail // 2:
            cut = avail
        piece = rest[:cut].rstrip()
        rest = rest[cut:].lstrip()
        lines.append(((label.ljust(14) if first else lead) + piece))
        first = False
    lines.append((label.ljust(14) if first else lead) + rest)
    return lines


__all__ = [
    "ISA_NOTE",
    "ISA_ROWS",
    "LANE_NOTE",
    "LANE_ROWS",
    "CostNote",
    "ExactPanel",
    "IsaPanel",
    "LanesPanel",
    "PageSettingsPanel",
]
