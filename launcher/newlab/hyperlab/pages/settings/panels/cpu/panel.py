"""PERFORMANCE section: the CPU affinity choice for every launcher.

Owner decision 2026-12-05: Process Lasso already sets the engine's affinity on
the target PC, so auto must mean "do not touch affinity".  The one threads grid
shows every logical processor the topology reader allows, grouped by physical
core; a cell reads ``T6/c3``: thread 6 on core 3.

Two states:

* ``auto`` - the shipped default.  The engine keeps the system or Process Lasso
  mask; the launcher sends no pin flag.  The grid is read only.
* ``custom`` - the user selected threads; the engine is pinned with exactly that
  logical mask through ``--cpu-threads``.

Selecting a thread switches to custom.  The auto key returns to auto and keeps
the last mask only to show it.  A topology that cannot be read keeps pinning off
and shows its plain sentence; it never raises.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from textual.app import ComposeResult
from textual.widgets import Static

from ...report import KvRow, Section
from hyperlab.services import cpu_topology as topo
from hyperlab.services import pin_selection
from ...store import SettingsStore
from .picker import CpuPicker

CATEGORY = "performance"
DEFAULT_CORE_COUNT = pin_selection.DEFAULT_CORE_COUNT


@dataclass(frozen=True)
class PinView:
    """What this panel shows and the page reports: the kind, mask and flag."""

    threads: tuple[int, ...]
    cores: tuple[int, ...]
    kind: str = pin_selection.KIND_AUTO
    mode: str = "threads"

    @property
    def is_auto(self) -> bool:
        return self.kind != pin_selection.KIND_CUSTOM

    @property
    def flag_text(self) -> str:
        if self.is_auto or not self.threads:
            return ""
        return f"--cpu-threads {pin_selection.format_mask(self.threads)}"


def all_threads(topology: topo.Topology) -> tuple[int, ...]:
    """Every logical processor the topology knows, in core order."""
    return tuple(thread for core in topology.cores for thread in core.threads)


def default_logical(topology: topo.Topology) -> tuple[int, ...]:
    """First thread of each of the six highest-numbered physical cores."""
    return pin_selection.default_mask(topology)


def primary_of_cores(topology: topo.Topology, cores) -> tuple[int, ...]:
    """The first logical processor of each named physical core."""
    wanted = set(cores)
    return tuple(
        sorted(core.primary for core in topology.cores if core.index in wanted)
    )


class CpuPanel(Section):
    """Reads the topology once, then follows the saved logical mask."""

    DEFAULT_CSS = """
    CpuPanel .cpu-note {
        color: $on-surface-variant;
        height: auto;
        padding-left: $space-2;
    }
    CpuPanel .cpu-map {
        color: $on-surface-variant;
        height: auto;
        padding-left: $space-2;
        margin-top: $space-1;
    }
    """

    def __init__(self, store: SettingsStore, topology: topo.Topology | None = None) -> None:
        super().__init__("Performance", category=CATEGORY)
        self.store = store
        self.topology = topology or topo.read_topology()

    # --- data ----------------------------------------------------------
    def kind(self) -> str:
        """``auto`` keeps the system mask; ``custom`` pins the saved mask."""
        return self.store.values.pin.kind

    def is_auto(self) -> bool:
        return self.kind() != pin_selection.KIND_CUSTOM

    def remembered_mask(self) -> tuple[int, ...]:
        """The last custom mask, kept for display even while the kind is auto."""
        known = set(all_threads(self.topology))
        return tuple(
            sorted(
                {thread for thread in self.store.values.pin.logical if thread in known}
            )
        )

    def logical_mask(self) -> tuple[int, ...]:
        """The mask the run pins.  Auto pins nothing, so the mask is empty."""
        if not self.topology.pinning_available or self.is_auto():
            return ()
        return self.remembered_mask()

    def shown_mask(self) -> tuple[int, ...]:
        """The mask the grid marks: the custom mask, or the shipped default."""
        return self.remembered_mask() or default_logical(self.topology)

    def selection(self) -> PinView:
        mask = self.logical_mask()
        cores = tuple(
            sorted(
                {self.topology.core_for_thread(thread) for thread in mask} - {-1}
            )
        )
        return PinView(threads=mask, cores=cores, kind=self.kind())

    def effective(self) -> tuple[PinView, bool]:
        """The pin the run carries.  A custom mask is used exactly as saved."""
        return self.selection(), False

    def summary(self) -> str:
        if self.is_auto():
            return "auto: no pin, the system mask is kept"
        mask = self.logical_mask()
        text = ",".join(str(thread) for thread in mask) if mask else "no pin"
        return f"custom: {text}"

    def logical_text(self) -> str:
        if self.is_auto():
            return "kept by the system"
        mask = self.logical_mask()
        return ",".join(str(thread) for thread in mask) if mask else "none"

    def cell_text(self, thread: int, core_index: int) -> str:
        mark = "*" if thread in set(self.logical_mask()) else " "
        return f"{mark}T{thread}/c{core_index}"

    def map_lines(self, width: int = 120) -> list[str]:
        if not self.topology.pinning_available:
            return [self.topology.pinning_reason or topo.UNAVAILABLE_WORD]
        mask = set(self.logical_mask())
        header = (
            f"{self.topology.core_count} physical cores, "
            f"{self.topology.thread_count} logical threads - {topo.platform_note()}"
        )
        classes = self.topology.describe_classes()
        if classes and not classes.startswith(topo.UNKNOWN_KIND + " "):
            header = (
                f"{self.topology.core_count} physical cores, "
                f"{self.topology.thread_count} logical threads"
                f" - {classes} - {topo.platform_note()}"
            )
        lines = [header]
        if self.is_auto():
            lines.append("auto: the system or Process Lasso mask is kept; no pin is sent")
        blocks: list[str] = []
        for core in self.topology.cores:
            cells = " ".join(
                f"{'*' if thread in mask else ' '}T{thread}/c{core.index}"
                for thread in core.threads
            )
            blocks.append(f"[ {cells} ]")
        limit = max(24, int(width))
        line = ""
        for block in blocks:
            joined = block if not line else f"{line}  {block}"
            if line and len(joined) > limit:
                lines.append(line)
                line = block
            else:
                line = joined
        if line:
            lines.append(line)
        lines.append(
            "* = custom selection   T6/c3 = thread 6 on core 3   [ ] = one physical core"
        )
        return lines

    def source_text(self) -> str:
        try:
            # The effective path, not base: a LAB_HOME override moves the file.
            exists = Path(self.store.paths().settings_file).is_file()
        except Exception:  # noqa: BLE001 - a status read never fails the page
            exists = False
        return (
            "saved mask"
            if exists
            else f"detected on this PC: {self.topology.core_count} physical cores, "
            f"{self.topology.thread_count} logical threads"
        )

    def note_text(self) -> str:
        if not self.topology.pinning_available:
            reason = self.topology.pinning_reason or topo.UNAVAILABLE_WORD
            return f"Pinning stays off. {reason.rstrip('.')}."
        if self.is_auto():
            return (
                "Auto keeps the system or Process Lasso mask; no pin flag is sent. "
                "Selecting a thread switches to custom."
            )
        return (
            "Custom pins one logical mask: exactly these logical processors, with "
            "--cpu-threads, and keeps the system mask when you return to auto."
        )

    # --- edit ----------------------------------------------------------
    def save_mask(self, logical) -> None:
        mask = sorted({int(thread) for thread in logical})
        if not mask:
            mask = list(default_logical(self.topology))
        self.store.set_pin(mask)
        self.reload()

    def set_auto(self) -> None:
        """Kind auto: no pin flag; keep the last mask only to show it."""
        keep = self.remembered_mask() or default_logical(self.topology)
        self.store.set_pin_selection(
            pin_selection.PinSelection(kind=pin_selection.KIND_AUTO, logical=keep)
        )
        self.reload()

    def save_selection(self, mode: str, cores, threads) -> None:  # noqa: ANN001
        """The page's save entry: auto, else a logical list, else the cores."""
        if str(mode or "").strip().lower() == "auto":
            self.set_auto()
            return
        if threads:
            self.save_mask(threads)
            return
        self.save_mask(primary_of_cores(self.topology, cores))

    def cycle_mode(self) -> str:
        """Kept for the page's key path: return to auto, the shipped choice."""
        self.set_auto()
        return "auto"

    def set_mode(self, mode: str) -> str:  # noqa: ANN001 - legacy page entry
        chosen = str(mode or "").strip().lower()
        if chosen == "all":
            self.save_mask(all_threads(self.topology))
        elif chosen in ("", "auto"):
            self.set_auto()
        else:
            self.save_mask(self.logical_mask())
        return "auto" if chosen in ("", "auto") else "threads"

    def reset_default(self) -> None:
        if self.topology.pinning_available:
            self.set_auto()

    def toggle_thread(self, thread: int) -> None:
        chosen = set(self.logical_mask())
        if thread in chosen:
            chosen.discard(thread)
        else:
            chosen.add(thread)
        self.save_mask(sorted(chosen))

    def toggle_core(self, index: int) -> None:
        """Select every thread of one core, or clear them all; one mask either way."""
        core = next((item for item in self.topology.cores if item.index == index), None)
        if core is None:
            return
        chosen = set(self.logical_mask())
        if set(core.threads) <= chosen:
            chosen -= set(core.threads)
        else:
            chosen.update(core.threads)
        self.save_mask(sorted(chosen))

    def open_picker(self, app, on_save=None) -> None:  # noqa: ANN001 - Textual app
        """Open the thread grid; ``on_save`` writes the answer, never this panel."""
        app.push_screen(
            CpuPicker(self.topology, self.remembered_mask(), self.kind()),
            lambda answer: self._picked(answer, on_save),
        )

    def _picked(self, answer, on_save=None) -> None:  # noqa: ANN001
        if answer is None:
            return
        mode, cores, threads = answer
        if callable(on_save):
            on_save(mode, list(cores), list(threads))
            return
        self.save_selection(mode, cores, threads)

    # --- paint ----------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield from self.header()
        yield KvRow("state", "-", value_id="settings-cpu-kind")
        yield KvRow("in use", "-", value_id="settings-cpu-use")
        yield KvRow("selection", "-", value_id="settings-cpu-selection")
        yield KvRow("run pin", "-", value_id="settings-cpu-flag")
        yield KvRow("cores", "-", value_id="settings-cpu-cores")
        yield KvRow("source", "-", value_id="settings-cpu-source")
        yield Static("", id="settings-cpu-map", classes="cpu-map", markup=False)
        yield Static("", id="settings-cpu-note", classes="cpu-note", markup=False)

    def row_texts(self) -> dict[str, tuple[str, str]]:
        """Every row as ``value, note``: the choice alone, the facts beside it."""
        mask = self.logical_mask()
        selection = self.selection()
        auto = self.is_auto()
        changed = "changed, not saved" if self.store.is_changed("pin") else ""
        kind = "auto" if auto else "custom"
        kind_note = (
            "keeps the system or Process Lasso mask; no pin flag"
            if auto
            else "sends one --cpu-threads mask to every launcher"
        )
        if auto:
            use = "no pin"
            use_note = (
                f"{self.topology.thread_count} logical processors allowed; "
                "the system sets the mask"
            )
            selected = "kept by the system"
            selected_note = "the grid shows every allowed processor, read only"
            pin = "no pin (auto)"
            pin_note = "the engine keeps the mask it already has"
        else:
            use = f"{len(mask)} of {self.topology.thread_count} threads"
            use_note = "logical processors selected"
            selected = self.logical_text()
            selected_note = "the saved logical mask"
            pin = selection.flag_text or "no pin"
            pin_note = "added to every run; replaces the launcher's own --threads"
        use_note = changed or use_note
        cores = (
            f"{self.topology.core_count} physical cores, "
            f"{self.topology.thread_count} logical threads"
        )
        return {
            "settings-cpu-kind": (kind, kind_note),
            "settings-cpu-use": (use, use_note),
            "settings-cpu-selection": (selected, selected_note),
            "settings-cpu-flag": (pin, pin_note),
            "settings-cpu-cores": (cores, topo.platform_note()),
            "settings-cpu-source": (self.source_text(), ""),
        }

    def reload(self) -> None:
        for row_id, (value, note) in self.row_texts().items():
            try:
                row = self.query_one(f"#{row_id}", Static).parent
            except Exception:  # noqa: BLE001 - not mounted yet
                continue
            if isinstance(row, KvRow):
                row.set_value(value, note)
        try:
            width = int(self.size.width or 120)
        except Exception:  # noqa: BLE001 - before the first layout
            width = 120
        try:
            self.query_one("#settings-cpu-map", Static).update(
                "\n".join(self.map_lines(width))
            )
        except Exception:  # noqa: BLE001 - not mounted yet
            pass
        try:
            self.query_one("#settings-cpu-note", Static).update(self.note_text())
        except Exception:  # noqa: BLE001 - not mounted yet
            pass

    def _repaint_map(self) -> None:
        """Re-render the map at the current width from the cached topology."""
        try:
            width = int(self.size.width or 120)
        except Exception:  # noqa: BLE001 - before the first layout
            width = 120
        try:
            self.query_one("#settings-cpu-map", Static).update(
                "\n".join(self.map_lines(width))
            )
        except Exception:  # noqa: BLE001 - not mounted yet
            pass

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        """A resize is a repaint, not a reload: debounce, then redraw the map."""
        if getattr(self, "_resize_timer", None) is not None:
            self._resize_timer.stop()
        self._resize_timer = self.set_timer(0.1, self._resize_done)

    def _resize_done(self) -> None:
        self._resize_timer = None
        self._repaint_map()


__all__ = [
    "CATEGORY",
    "CpuPanel",
    "DEFAULT_CORE_COUNT",
    "PinView",
    "all_threads",
    "default_logical",
    "primary_of_cores",
]
