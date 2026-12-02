"""The core/thread picker: space toggles one row, M swaps the two lists."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from hyperlab.services import cpu_topology as topo


class CpuPicker(ModalScreen[tuple[str, list[int], list[int]] | None]):
    """Return ``(mode, cores, threads)``, or None on Escape."""

    DEFAULT_CSS = """
    CpuPicker {
        align: center middle;
        background: $surface 80%;
    }
    CpuPicker .cpu-form {
        width: 76;
        max-height: 32;
        padding: $space-2 $space-3;
        background: $surface-container-high;
        border: $shape-hard $outline;
    }
    CpuPicker .cpu-title {
        color: $on-surface;
        text-style: bold;
        margin-bottom: $space-1;
    }
    CpuPicker .cpu-hint {
        color: $on-surface-variant;
    }
    CpuPicker OptionList {
        height: auto;
        max-height: 20;
        background: $surface-container;
    }
    """

    BINDINGS = [
        Binding("m", "mode", "Cores/threads"),
        Binding("space", "toggle", "Toggle"),
        Binding("s", "save", "Save"),
        Binding("enter", "toggle", "Toggle"),
        Binding("escape", "cancel", "Cancel"),
    ]

    def __init__(self, topology: topo.Topology, selection: topo.Selection, **kwargs) -> None:
        super().__init__(**kwargs)
        self.topology = topology
        self.mode = "threads" if selection.mode == "threads" else "cores"
        self.cores = set(selection.cores)
        self.threads = set(selection.threads)
        self.index = 0

    # --- data ----------------------------------------------------------
    def options(self) -> list[Option]:
        out: list[Option] = []
        if self.mode == "threads":
            for core in self.topology.cores:
                for thread in core.threads:
                    mark = "[x]" if thread in self.threads else "[ ]"
                    out.append(
                        Option(
                            f"{mark} t{thread:<3d} core {core.index:02d} {core.kind}",
                            id=f"t{thread}",
                        )
                    )
        else:
            for core in self.topology.cores:
                mark = "[x]" if core.index in self.cores else "[ ]"
                threads = ",".join(str(item) for item in core.threads)
                out.append(
                    Option(
                        f"{mark} {core.kind}{core.index:02d} threads {threads}",
                        id=f"c{core.index}",
                    )
                )
        return out

    def title_text(self) -> str:
        if self.mode == "threads":
            return (
                f"Threads: {len(self.threads)} of {self.topology.thread_count}, "
                f"at most {topo.thread_cap(self.topology)}"
            )
        return (
            f"Cores: {len(self.cores)} of {self.topology.core_count}, "
            f"at most {topo.core_cap(self.topology)}"
        )

    def _refresh(self) -> None:
        listing = self.query_one("#cpu-options", OptionList)
        listing.clear_options()
        listing.add_options(self.options())
        if listing.option_count:
            listing.highlighted = min(self.index, listing.option_count - 1)
        self.query_one("#cpu-title", Static).update(self.title_text())

    # --- paint ----------------------------------------------------------
    def compose(self) -> ComposeResult:
        with Vertical(classes="cpu-form"):
            yield Static(self.title_text(), id="cpu-title", classes="cpu-title")
            yield OptionList(*self.options(), id="cpu-options")
            yield Static(
                "space toggles   M cores/threads   S saves   Esc cancels",
                classes="cpu-hint",
            )

    def on_mount(self) -> None:
        listing = self.query_one("#cpu-options", OptionList)
        listing.focus()
        self._refresh()

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        self.index = event.option_index

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.action_toggle()

    # --- actions ---------------------------------------------------------
    def action_toggle(self) -> None:
        listing = self.query_one("#cpu-options", OptionList)
        index = listing.highlighted
        if index is None:
            index = self.index
        self.index = index
        if self.mode == "threads":
            order = [thread for core in self.topology.cores for thread in core.threads]
            if 0 <= index < len(order):
                thread = order[index]
                if thread in self.threads:
                    self.threads.discard(thread)
                else:
                    self.threads.add(thread)
        else:
            if 0 <= index < self.topology.core_count:
                core = self.topology.cores[index]
                if core.index in self.cores:
                    self.cores.discard(core.index)
                else:
                    self.cores.add(core.index)
        self._refresh()

    def action_mode(self) -> None:
        if self.mode == "cores":
            chosen = {
                thread
                for core in self.topology.cores
                if core.index in self.cores
                for thread in core.threads[:1]
            }
            self.threads = chosen or set(topo.default_threads(self.topology))
            self.mode = "threads"
        else:
            self.cores = {
                self.topology.core_for_thread(thread)
                for thread in self.threads
                if self.topology.core_for_thread(thread) >= 0
            } or set(topo.default_cores(self.topology))
            self.mode = "cores"
        self.index = 0
        self._refresh()

    def action_save(self) -> None:
        if self.mode == "threads":
            self.dismiss(
                ("threads", [], sorted(self.threads)[: topo.thread_cap(self.topology)])
            )
            return
        self.dismiss(("cores", sorted(self.cores)[: topo.core_cap(self.topology)], []))

    def action_cancel(self) -> None:
        self.dismiss(None)


__all__ = ["CpuPicker"]
