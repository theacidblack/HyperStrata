"""PERFORMANCE section: the CPU pin the lab puts on every run.

The rows show the choice, the flag the engine will really receive, the cores
the system keeps and the cap.  A run replaces a pin that takes a system core
with the default cores (``runconfig._pin`` -> ``cpu_topology.repair_pin``), so
the "run pin" row shows the repaired flag, never the saved one.  The map under
the rows marks every core: pinned, kept by the system, or free.
"""

from __future__ import annotations

from pathlib import Path

from textual.app import ComposeResult
from textual.widgets import Static

from ...report import KvRow, Section
from hyperlab.services import cpu_topology as topo
from ...store import SettingsStore
from .picker import CpuPicker

CATEGORY = "performance"

MODE_TEXT = {
    "auto": "auto (last cores)",
    "all": "all allowed",
    "cores": "fixed cores",
    "threads": "fixed threads",
}


class CpuPanel(Section):
    """Reads the topology once, then follows the saved choice."""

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
    def selection(self) -> topo.Selection:
        values = self.store.values
        return topo.resolve_selection(self.topology, values.mode, values.cores, values.threads)

    def effective(self) -> tuple[topo.Selection, bool]:
        """The pin the run will carry, and whether it differs from the saved one."""
        saved = self.selection()
        raw = saved.threads if saved.mode == "threads" else saved.cores
        chosen, mode = topo.repair_pin(self.topology, saved.mode, raw)
        if tuple(chosen) == tuple(raw) and mode == saved.mode:
            return saved, False
        repaired = topo.resolve_selection(
            self.topology,
            mode,
            chosen if mode == "cores" else (),
            chosen if mode == "threads" else (),
        )
        return repaired, True

    def summary(self) -> str:
        selection = self.selection()
        return f"{selection.mode}: {selection.flag_text or 'no pin'}"

    def reserved_cores(self) -> tuple[int, ...]:
        return tuple(range(topo.system_cores(self.topology)))

    def map_lines(self, width: int = 120) -> list[str]:
        if self.topology.core_count < 1:
            return [self.topology.pinning_reason or topo.UNAVAILABLE_WORD]
        selection = self.selection()
        chosen = set(selection.cores)
        reserve = set(self.reserved_cores())
        header = (
            f"{self.topology.core_count} cores, {self.topology.thread_count} threads"
            f" - {topo.platform_note()}"
        )
        classes = self.topology.describe_classes()
        if classes and not classes.startswith(topo.UNKNOWN_KIND + " "):
            header = (
                f"{self.topology.core_count} cores, {self.topology.thread_count} threads"
                f" - {classes} - {topo.platform_note()}"
            )
        cells: list[str] = []
        for core in self.topology.cores:
            threads = ",".join(str(item) for item in core.threads)
            if core.index in reserve:
                mark = "sys"
            elif core.index in chosen:
                mark = "pin"
            else:
                mark = "free"
            cells.append(f"{core.index:>2} {core.kind} {threads:<7} {mark}")
        cell_width = max(17, max(len(cell) for cell in cells)) + 1
        columns = max(1, (max(24, int(width)) - 2) // cell_width)
        lines = [header]
        for start in range(0, len(cells), columns):
            lines.append("".join(cell.ljust(cell_width) for cell in cells[start : start + columns]).rstrip())
        lines.append("pin = this choice   sys = kept by the system   free = not used")
        if not self.topology.pinning_available:
            lines.append(self.topology.pinning_reason or topo.UNAVAILABLE_WORD)
        return lines

    def logical_text(self, selection: topo.Selection) -> str:
        if selection.mode == "threads":
            return ",".join(str(item) for item in selection.threads)
        threads = []
        for index in selection.cores:
            for core in self.topology.cores:
                if core.index == index:
                    threads.append(str(core.primary))
                    break
        return ",".join(threads)

    def source_text(self) -> str:
        try:
            exists = Path(self.store.base.settings_file).is_file()
        except Exception:  # noqa: BLE001 - a status read never fails the page
            exists = False
        return (
            "saved choice"
            if exists
            else f"detected on this PC: {self.topology.core_count} cores, "
            f"{self.topology.thread_count} threads"
        )

    #: The CPU choice is not a default for new launchers: runconfig writes it
    #: on every run and replaces the launcher's own --threads.  Say so, so the
    #: override is never silent.
    GLOBAL_NOTE = (
        "This pin applies to every launcher and replaces its own --threads count."
    )

    def note_text(self) -> str:
        if not self.topology.pinning_available:
            return f"{self.GLOBAL_NOTE} {self.topology.pinning_reason or topo.UNAVAILABLE_WORD}"
        values = self.store.values
        chosen = values.threads if topo.normalize_mode(values.mode) == "threads" else values.cores
        _effective, repaired = self.effective()
        if repaired:
            local = (
                "The saved choice takes a core the system keeps, so a run uses the "
                "default cores instead; the run pin row shows that pin."
            )
        elif topo.takes_system_core(self.topology, values.mode, chosen):
            local = (
                "This choice takes a core the system keeps; a run uses the last cores "
                "instead, as the recorded fast run did."
            )
        elif values.mode == "threads":
            local = (
                "Logical processors are pinned as chosen; SMT siblings are allowed "
                "in this mode."
            )
        else:
            local = "One thread per chosen physical core; SMT siblings are never used."
        return f"{self.GLOBAL_NOTE} {local}"

    # --- edit ----------------------------------------------------------
    def save_selection(self, mode: str, cores, threads) -> None:
        selection = topo.resolve_selection(self.topology, mode, cores, threads)
        self.store.set_selection(selection.mode, selection.cores, selection.threads)
        self.reload()

    def cycle_mode(self) -> str:
        values = self.store.values
        current = topo.normalize_mode(values.mode)
        index = topo.MODES.index(current)
        mode = topo.MODES[(index + 1) % len(topo.MODES)]
        selection = topo.resolve_selection(self.topology, mode, values.cores, values.threads)
        self.store.set_selection(mode, selection.cores, selection.threads)
        self.reload()
        return mode

    def set_mode(self, mode: str) -> str:
        values = self.store.values
        selection = topo.resolve_selection(self.topology, mode, values.cores, values.threads)
        self.store.set_selection(selection.mode, selection.cores, selection.threads)
        self.reload()
        return selection.mode

    def reset_default(self) -> None:
        self.save_selection("auto", (), ())

    def toggle_core(self, index: int) -> None:
        selection = self.selection()
        if selection.mode not in ("cores", "auto", "all"):
            selection = topo.resolve_selection(self.topology, "cores", selection.cores, ())
        chosen = set(selection.cores)
        if index in chosen:
            chosen.discard(index)
        elif len(chosen) < topo.core_cap(self.topology):
            chosen.add(index)
        self.save_selection("cores", tuple(sorted(chosen)), ())

    def toggle_thread(self, thread: int) -> None:
        selection = self.selection()
        chosen = set(selection.threads) if selection.mode == "threads" else set()
        if thread in chosen:
            chosen.discard(thread)
        else:
            chosen.add(thread)
        self.save_selection("threads", (), tuple(sorted(chosen)))

    def open_picker(self, app, on_save=None) -> None:  # noqa: ANN001 - Textual app
        """Open the picker; ``on_save`` writes the answer, never this panel.

        The panel only holds the topology.  Saving is the page's job, because
        the page owns the file the run reads (settings.json).
        """
        selection = self.selection()
        app.push_screen(
            CpuPicker(self.topology, selection),
            lambda answer: self._picked(answer, on_save),
        )

    def _picked(self, answer, on_save=None) -> None:  # noqa: ANN001
        if answer is None:
            return
        mode, cores, threads = answer
        if callable(on_save):
            on_save(mode, list(cores), list(threads))
            return
        self.store.set_selection(mode, cores, threads)
        self.reload()

    # --- paint ----------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield from self.header()
        yield KvRow("in use", "-", value_id="settings-cpu-use")
        yield KvRow("mode", "-", value_id="settings-cpu-mode", kind="choice")
        yield KvRow("run pin", "-", value_id="settings-cpu-flag")
        yield KvRow("system", "-", value_id="settings-cpu-reserve")
        yield KvRow("limit", "-", value_id="settings-cpu-limit")
        yield KvRow("source", "-", value_id="settings-cpu-source")
        yield Static("", id="settings-cpu-map", classes="cpu-map", markup=False)
        yield Static("", id="settings-cpu-note", classes="cpu-note", markup=False)

    def row_texts(self) -> dict[str, tuple[str, str]]:
        """Every row as ``value, note``: the choice alone, the facts beside it."""
        selection = self.selection()
        effective, repaired = self.effective()
        total = (
            self.topology.thread_count
            if selection.mode == "threads"
            else self.topology.core_count
        )
        count = len(selection.threads) if selection.mode == "threads" else len(selection.cores)
        logical = self.logical_text(selection)
        cap = topo.core_cap(self.topology)
        defaults = self.store.defaults()
        changed = (
            "changed, not saved"
            if self.store.is_changed("mode", "cores", "threads")
            else ""
        )
        use = f"{count} of {total} " + ("threads" if selection.mode == "threads" else "cores")
        mode_note = " - ".join(
            part
            for part in (
                changed,
                f"default {MODE_TEXT.get(defaults.mode, defaults.mode)}",
                "enter steps auto, all, fixed cores, fixed threads",
            )
            if part
        )
        reserve = self.reserved_cores()
        if reserve:
            reserve_text = (
                f"cores {', '.join(str(index) for index in reserve)} stay free"
            )
            reserve_note = (
                "the OS, driver and lab use them; a pin there is replaced by the default cores"
            )
        else:
            reserve_text = "none on this CPU"
            reserve_note = "too few cores to keep two for the system"
        if repaired:
            pin_note = (
                "the saved choice takes a system core; the run uses the default cores "
                "instead (one thread per core)"
            )
        else:
            pin_note = "added to every run; replaces the launcher's own --threads"
        return {
            "settings-cpu-use": (
                use,
                (f"logical {logical} - " if logical else "") + "one thread per physical core",
            ),
            "settings-cpu-mode": (MODE_TEXT.get(selection.mode, selection.mode), mode_note),
            "settings-cpu-flag": (
                effective.flag_text or "no pin",
                pin_note,
            ),
            "settings-cpu-reserve": (reserve_text, reserve_note),
            "settings-cpu-limit": (
                f"{cap} cores max"
                + (
                    f", {topo.thread_cap(self.topology)} threads max"
                    if selection.mode == "threads"
                    else ""
                ),
                "80% of cores, 2 cores left for the system",
            ),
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

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        self.reload()


__all__ = ["CATEGORY", "CpuPanel", "MODE_TEXT"]
