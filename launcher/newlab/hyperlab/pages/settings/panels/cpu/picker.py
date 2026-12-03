"""The CPU picker: one row per core or thread, with the cap stated up front.

Space (or Enter) toggles one row.  ``M`` steps the mode: auto, all, fixed
cores, fixed threads; ``A``, ``L``, ``C`` and ``T`` jump straight to one.  The
list marks the cores the system keeps, the count line states the cap, and an
over-cap choice is refused with a sentence instead of being dropped at save.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from hyperlab.services import cpu_topology as topo

MODE_TEXT = {
    "auto": "auto (the last cores)",
    "all": "all allowed cores",
    "cores": "fixed cores",
    "threads": "fixed threads",
}


class CpuPicker(ModalScreen[tuple[str, list[int], list[int]] | None]):
    """Return ``(mode, cores, threads)``, or None on Escape."""

    DEFAULT_CSS = """
    CpuPicker {
        align: center middle;
        background: $surface 80%;
    }
    CpuPicker .cpu-form {
        width: 84;
        max-height: 34;
        padding: $space-2 $space-3;
        background: $surface-container-high;
        border: $shape-hard $outline;
    }
    CpuPicker .cpu-title {
        color: $on-surface;
        text-style: bold;
    }
    CpuPicker .cpu-sub {
        color: $on-surface-variant;
    }
    CpuPicker .cpu-message {
        color: $warning;
        height: auto;
    }
    CpuPicker .cpu-hint {
        color: $on-surface-variant;
    }
    CpuPicker OptionList {
        height: auto;
        max-height: 18;
        background: $surface-container;
    }
    """

    BINDINGS = [
        Binding("w", "move(-1)", "Up", show=False),
        Binding("s", "move(1)", "Down", show=False),
        Binding("up", "move(-1)", "Up", show=False),
        Binding("down", "move(1)", "Down", show=False),
        Binding("m", "mode", "Mode"),
        Binding("c", "cores", "Cores"),
        Binding("t", "threads", "Threads"),
        Binding("space", "toggle", "Toggle"),
        Binding("enter", "toggle", "Toggle", priority=True),
        Binding("ctrl+s", "save", "Save"),
        Binding("escape", "cancel", "Cancel"),
    ]

    def __init__(self, topology: topo.Topology, selection: topo.Selection, **kwargs) -> None:
        super().__init__(**kwargs)
        self.topology = topology
        self.mode = topo.normalize_mode(selection.mode)
        self.cores = set(selection.cores)
        self.threads = set(selection.threads)
        self.index = 0
        self.message = ""

    # --- data ----------------------------------------------------------
    def reserve(self) -> set[int]:
        return set(range(topo.system_cores(self.topology)))

    def display(self) -> tuple[set[int], set[int]]:
        """The selection the list shows for the current mode."""
        if self.mode == "auto":
            cores = set(topo.default_cores(self.topology))
            return cores, set(self.topology.threads_of(cores))
        if self.mode == "all":
            cores = set(range(topo.core_cap(self.topology)))
            return cores, set(self.topology.threads_of(cores))
        if self.mode == "threads":
            threads = set(self.threads) or set(topo.default_threads(self.topology))
            cores = {
                self.topology.core_for_thread(thread)
                for thread in threads
                if self.topology.core_for_thread(thread) >= 0
            }
            return cores, threads
        cores = set(self.cores) or set(topo.default_cores(self.topology))
        return cores, set(self.topology.threads_of(cores))

    def order(self) -> list[tuple[str, int]]:
        """The list order: one entry per core, or one per logical processor."""
        if self.mode == "threads":
            return [("t", thread) for core in self.topology.cores for thread in core.threads]
        return [("c", core.index) for core in self.topology.cores]

    def options(self) -> list[Option]:
        cores, threads = self.display()
        out: list[Option] = []
        reserve = self.reserve()
        if self.mode == "threads":
            for core in self.topology.cores:
                for thread in core.threads:
                    mark = "[x]" if thread in threads else "[ ]"
                    kept = "  system" if core.index in reserve else ""
                    out.append(
                        Option(
                            f"{mark} t{thread:<3d} core {core.index:02d} {core.kind}{kept}",
                            id=f"t{thread}",
                        )
                    )
        else:
            for core in self.topology.cores:
                mark = "[x]" if core.index in cores else "[ ]"
                threads_text = ",".join(str(item) for item in core.threads)
                kept = "  system" if core.index in reserve else ""
                out.append(
                    Option(
                        f"{mark} core {core.index:02d} {core.kind}  threads {threads_text}{kept}",
                        id=f"c{core.index}",
                    )
                )
        return out

    def title_text(self) -> str:
        return (
            f"CPU: {self.topology.core_count} cores, "
            f"{self.topology.thread_count} threads - {MODE_TEXT.get(self.mode, self.mode)}"
        )

    def counts_text(self) -> str:
        cores, threads = self.display()
        reserve = self.reserve()
        kept = f"; {len(reserve)} kept by the system" if reserve else ""
        if self.mode == "threads":
            return (
                f"{len(threads)} of {self.topology.thread_count} threads chosen "
                f"(limit {topo.thread_cap(self.topology)}){kept}"
            )
        return (
            f"{len(cores)} of {self.topology.core_count} cores chosen "
            f"(limit {topo.core_cap(self.topology)}){kept}"
        )

    def _refresh(self) -> None:
        listing = self.query_one("#cpu-options", OptionList)
        listing.clear_options()
        listing.add_options(self.options())
        if listing.option_count:
            listing.highlighted = min(self.index, listing.option_count - 1)
        self.query_one("#cpu-title", Static).update(self.title_text())
        self.query_one("#cpu-counts", Static).update(self.counts_text())
        message = self.query_one("#cpu-message", Static)
        message.update(self.message)
        message.display = bool(self.message)

    # --- paint ----------------------------------------------------------
    def compose(self) -> ComposeResult:
        with Vertical(classes="cpu-form"):
            yield Static(self.title_text(), id="cpu-title", classes="cpu-title")
            yield Static(self.counts_text(), id="cpu-counts", classes="cpu-sub")
            yield OptionList(*self.options(), id="cpu-options")
            yield Static(self.message, id="cpu-message", classes="cpu-message")
            yield Static(
                "w/s moves   space toggles   M changes mode   Ctrl+S saves   Esc cancels",
                classes="cpu-hint",
            )

    def on_mount(self) -> None:
        listing = self.query_one("#cpu-options", OptionList)
        listing.focus()
        self._refresh()

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        self.index = event.option_index

    def action_move(self, delta: int) -> None:
        """w/s and the arrows move the highlight; they never change a value."""
        listing = self.query_one("#cpu-options", OptionList)
        count = listing.option_count
        if not count:
            return
        current = listing.highlighted if listing.highlighted is not None else 0
        listing.highlighted = max(0, min(count - 1, current + int(delta)))

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.action_toggle()

    # --- actions ---------------------------------------------------------
    def action_toggle(self) -> None:
        listing = self.query_one("#cpu-options", OptionList)
        index = listing.highlighted
        if index is None:
            index = self.index
        self.index = index
        order = self.order()
        if not (0 <= index < len(order)):
            return
        kind, value = order[index]
        cores, threads = self.display()
        self.cores, self.threads = set(cores), set(threads)
        self.mode = "threads" if kind == "t" else "cores"
        self.message = ""
        if kind == "t":
            if value in self.threads:
                self.threads.discard(value)
            else:
                core = self.topology.core_for_thread(value)
                cores_now = {
                    self.topology.core_for_thread(thread) for thread in self.threads
                } - {-1}
                if (
                    core not in cores_now
                    and len(cores_now) >= topo.core_cap(self.topology)
                ):
                    self.message = (
                        f"at most {topo.core_cap(self.topology)} cores: 80% rule, "
                        "two cores stay with the system"
                    )
                elif len(self.threads) >= topo.thread_cap(self.topology):
                    self.message = (
                        f"at most {topo.thread_cap(self.topology)} threads: four "
                        "logical processors stay with the system"
                    )
                else:
                    self.threads.add(value)
                    if core in self.reserve():
                        self.message = (
                            f"core {core:02d} is kept by the system; a run replaces "
                            "this pin with the default cores"
                        )
        else:
            if value in self.cores:
                self.cores.discard(value)
            else:
                if len(self.cores) >= topo.core_cap(self.topology):
                    self.message = (
                        f"at most {topo.core_cap(self.topology)} cores: 80% rule, "
                        "two cores stay with the system"
                    )
                else:
                    self.cores.add(value)
                    if value in self.reserve():
                        self.message = (
                            f"core {value:02d} is kept by the system; a run replaces "
                            "this pin with the default cores"
                        )
        self._refresh()

    def action_mode(self) -> None:
        self._set_mode(topo.MODES[(topo.MODES.index(self.mode) + 1) % len(topo.MODES)])

    def _set_mode(self, mode: str) -> None:
        chosen = topo.normalize_mode(mode)
        if chosen == self.mode:
            return
        if chosen in ("auto", "all"):
            self.mode = chosen
            self.cores = set()
            self.threads = set()
        elif chosen == "cores":
            cores, _threads = self.display()
            self.mode = "cores"
            self.cores = cores
            self.threads = set(self.topology.threads_of(cores))
        else:
            cores, _threads = self.display()
            self.mode = "threads"
            self.threads = set(self.topology.threads_of(cores))
            self.cores = cores
        self.message = ""
        self.index = 0
        self._refresh()

    def action_cores(self) -> None:
        self._set_mode("cores")

    def action_threads(self) -> None:
        self._set_mode("threads")

    def action_save(self) -> None:
        if self.mode in ("auto", "all"):
            self.dismiss((self.mode, [], []))
            return
        if self.mode == "threads":
            if not self.threads:
                self.message = "choose at least one thread, or press A for auto"
                self._refresh()
                return
            self.dismiss(("threads", [], sorted(self.threads)))
            return
        if not self.cores:
            self.message = "choose at least one core, or press A for auto"
            self._refresh()
            return
        self.dismiss(("cores", sorted(self.cores), []))

    def action_cancel(self) -> None:
        self.dismiss(None)


__all__ = ["CpuPicker", "MODE_TEXT"]
