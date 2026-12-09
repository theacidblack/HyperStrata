"""The CPU thread grid: one row per logical processor, grouped by physical core.

Owner correction 2026-12-05: Process Lasso already sets the engine's affinity,
so auto must mean "do not touch affinity".  The grid opens in auto as a read-only
view of every allowed processor.  Space (or Enter) toggles one thread and
switches to custom.  ``C`` selects or clears every thread of the core under the
highlight.  ``A`` returns to auto and sends no pin flag.  Ctrl+S saves and Escape
cancels.

Threads of one core sit together and carry a shared ``+ core N`` lead so the core
boundary is obvious.  The answer is ``(mode, cores, threads)``: ``("auto", [], [])``
for auto, else ``("threads", [], logical_mask)``.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from hyperlab.services import cpu_topology as topo
from hyperlab.services import pin_selection

MAX_THREADS = 512


def _mask_of(selection) -> set[int]:  # noqa: ANN001 - Selection or an iterable
    values = getattr(selection, "threads", selection)
    out: set[int] = set()
    try:
        for item in values:
            try:
                out.add(int(item))
            except (TypeError, ValueError):
                continue
    except TypeError:
        return set()
    return out


class CpuPicker(ModalScreen[tuple[str, list[int], list[int]] | None]):
    """Return ``("threads", [], logical_mask)`` or ``("auto", [], [])``."""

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
        Binding("space", "toggle", "Toggle"),
        Binding("enter", "toggle", "Toggle", priority=True),
        Binding("c", "core", "Core"),
        Binding("a", "auto", "Auto"),
        Binding("ctrl+s", "save", "Save"),
        Binding("escape", "cancel", "Cancel"),
    ]

    def __init__(self, topology: topo.Topology, selection=None, kind: str = "", **kwargs) -> None:  # noqa: ANN001
        super().__init__(**kwargs)
        self.topology = topology
        self.kind = (
            pin_selection.normalize_kind(kind)
            if kind
            else pin_selection.KIND_AUTO
        )
        self.remembered = _mask_of(selection)
        self.threads = set(self.remembered) if self.is_custom() else set()
        self.index = 0
        self.message = ""

    # --- data ----------------------------------------------------------
    def is_custom(self) -> bool:
        return self.kind == pin_selection.KIND_CUSTOM

    def order(self) -> list[tuple[str, int]]:
        """One entry per logical processor, threads of a core kept together."""
        return [("t", thread) for core in self.topology.cores for thread in core.threads]

    def label_for(self, core: topo.CoreInfo, thread: int) -> str:
        first = core.threads[0] if core.threads else thread
        if thread == first:
            lead = f"+ core {core.index:02d}"
        else:
            lead = "|      "
        if not self.is_custom():
            mark = "[.]"
        else:
            mark = "[x]" if thread in self.threads else "[ ]"
        return f"{lead}  {mark} T{thread}/c{core.index}"

    def options(self) -> list[Option]:
        out: list[Option] = []
        for core in self.topology.cores:
            for thread in core.threads:
                out.append(Option(self.label_for(core, thread), id=f"t{thread}"))
        return out

    def title_text(self) -> str:
        state = "custom" if self.is_custom() else "auto"
        return (
            f"CPU: {self.topology.core_count} physical cores, "
            f"{self.topology.thread_count} logical processors - {state}"
        )

    def counts_text(self) -> str:
        if not self.is_custom():
            return (
                "auto: the system or Process Lasso mask is kept; no pin flag is sent"
            )
        return (
            f"{len(self.threads)} of {self.topology.thread_count} logical processors "
            "chosen; the engine pins exactly these with --cpu-threads"
        )

    def core_for_highlight(self) -> int:
        listing = self.query_one("#cpu-options", OptionList)
        index = listing.highlighted
        if index is None:
            index = self.index
        order = self.order()
        if not (0 <= index < len(order)):
            return -1
        _kind, thread = order[index]
        return self.topology.core_for_thread(thread)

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
                "w/s moves   space toggles one thread   c toggles a whole core"
                "   a returns to auto   Ctrl+S saves   Esc cancels",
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
    def _to_custom(self) -> None:
        if not self.is_custom():
            self.kind = pin_selection.KIND_CUSTOM
            # Start from the mask that was remembered, not from empty: the
            # first tick used to discard the earlier choice.
            self.threads = set(self.remembered)
            if self.threads:
                self.message = (
                    "starting from the remembered mask; it is not applied "
                    "until Ctrl+S"
                )

    def action_toggle(self) -> None:
        listing = self.query_one("#cpu-options", OptionList)
        index = listing.highlighted
        if index is None:
            index = self.index
        self.index = index
        order = self.order()
        if not (0 <= index < len(order)):
            return
        _kind, thread = order[index]
        self.message = ""
        if not self.is_custom():
            # The first selection leaves auto; the remembered mask is the base.
            self._to_custom()
        if thread in self.threads:
            self.threads.discard(thread)
        elif len(self.threads) >= MAX_THREADS:
            self.message = f"at most {MAX_THREADS} logical processors"
        else:
            self.threads.add(thread)
        self._refresh()

    def action_core(self) -> None:
        """Select or clear every thread of the core under the highlight."""
        index = self.core_for_highlight()
        if index < 0:
            return
        core = next((item for item in self.topology.cores if item.index == index), None)
        if core is None:
            return
        members = set(core.threads)
        self.message = ""
        if not self.is_custom():
            self._to_custom()
            self.threads |= members
            self.message = f"core {index:02d} selected; state is custom"
        elif members <= self.threads:
            self.threads -= members
            self.message = f"core {index:02d} cleared"
        else:
            self.threads |= members
            self.message = f"core {index:02d} selected"
        self._refresh()

    def action_auto(self) -> None:
        """Return to auto: no pin flag; the system mask is kept."""
        self.dismiss(("auto", [], []))

    def action_save(self) -> None:
        if not self.is_custom():
            self.dismiss(("auto", [], []))
            return
        if not self.threads:
            self.kind = pin_selection.KIND_AUTO
            self.message = "no thread chosen, so the state stays auto"
            self._refresh()
            return
        self.dismiss(("threads", [], sorted(self.threads)))

    def action_cancel(self) -> None:
        self.dismiss(None)


__all__ = ["CpuPicker", "MAX_THREADS"]
