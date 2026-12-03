"""PERFORMANCE section: the core choice the old Settings page prints."""

from __future__ import annotations

from pathlib import Path

from textual.app import ComposeResult
from textual.widgets import Static

from ...report import KvRow, Section
from hyperlab.services import cpu_topology as topo
from ...store import SettingsStore
from .picker import CpuPicker


class CpuPanel(Section):
    """Reads the topology once, then follows the saved choice."""

    DEFAULT_CSS = """
    CpuPanel .cpu-note {
        color: $on-surface-variant;
        height: auto;
        padding-left: $space-2;
    }
    """

    def __init__(self, store: SettingsStore, topology: topo.Topology | None = None) -> None:
        super().__init__("Performance")
        self.store = store
        self.topology = topology or topo.read_topology()

    # --- data ----------------------------------------------------------
    def selection(self) -> topo.Selection:
        values = self.store.values
        return topo.resolve_selection(self.topology, values.mode, values.cores, values.threads)

    def summary(self) -> str:
        selection = self.selection()
        return f"{selection.mode}: {selection.flag_text or 'no pin'}"

    def map_lines(self) -> list[str]:
        if self.topology.core_count < 1:
            return [self.topology.pinning_reason or topo.UNAVAILABLE_WORD]
        cells = [
            f"{core.kind}{core.index:02d}  {','.join(str(item) for item in core.threads)}"
            for core in self.topology.cores
        ]
        return ["   ".join(cells)]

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
        if topo.takes_system_core(self.topology, values.mode, chosen):
            local = (
                "This choice takes a core the system keeps; a run uses the last cores "
                "instead, as the recorded fast run did."
            )
        elif self.store.values.mode == "threads":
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
        yield KvRow("CPU cores", "-", value_id="settings-cpu-use")
        yield KvRow("mode", "-", value_id="settings-cpu-mode")
        yield KvRow("limit", "-", value_id="settings-cpu-limit")
        yield KvRow("source", "-", value_id="settings-cpu-source")
        yield Static("", id="settings-cpu-note", classes="cpu-note")

    def row_texts(self) -> dict[str, tuple[str, str]]:
        """Every row as ``value, note``: the choice alone, the facts beside it."""
        selection = self.selection()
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
        use = f"{count} of {total}" + (f" (logical {logical})" if logical else "")
        mode_note = " - ".join(
            part
            for part in (
                changed,
                f"default {defaults.mode}",
                f"saved in {self.store.config_file.name}",
            )
            if part
        )
        return {
            "settings-cpu-use": (use, ""),
            "settings-cpu-mode": (selection.mode, mode_note),
            "settings-cpu-limit": (
                f"{cap} cores max",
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
            self.query_one("#settings-cpu-note", Static).update(self.note_text())
        except Exception:  # noqa: BLE001 - not mounted yet
            pass

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        self.reload()


__all__ = ["CpuPanel"]
