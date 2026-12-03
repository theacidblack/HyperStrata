"""Advanced engine flags pane: the right half of the two-category layout.

Every flag the registry offers for this arch, minus the ones the essentials
pane already carries, sorted into the groups in
:mod:`hyperlab.pages.editor.layout`.  Enter edits the selected flag through the
same path its field uses, X clears it, and the footer shows the flag's own help
line.  A flag this engine file does not list stays on the list as unavailable,
with one plain sentence.
"""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.widgets import DataTable, Static

from hyperlab import catalog
from hyperlab.components import Panel
from hyperlab.services import flags as flag_service
from hyperlab.tokens.type import tracked
from ...layout import STATE_WIDTH, FlagRow, label_width, right_rows, value_width

# The editor field each flag is drawn beside, so the two panes agree.
FIELD_FOR_FLAG = {
    "--max-context": "ctx",
    "--kv": "kv",
    "--kv-whole": "kv_whole",
    "--kv-rotate": "kv_rotate",
    "--threads": "threads",
    "--prompt-batch": "batch",
    "--expert-swaps": "swaps",
    "--ram-experts-mib": "ram_experts",
    "--vram-reserve-mib": "vram_reserve",
    "--stage-mib": "stage_mib",
    "--stage-read-mib": "stage_read_mib",
    "--phase-swap": "phase_prefill",
    "--window": "window",
    "--draft": "draft",
    "--mtp": "mtp",
    "--mtp-guesses": "mtp_guesses",
    "--ngram": "ngram",
    "--ngram-guesses": "ngram_guesses",
    "--ngram-match": "ngram_match",
    "--draft-model": "draft_model",
    "--draft-vocab": "draft_vocab",
    "--batch-mtp": "batch_mtp",
    "--temperature": "temp",
    "--top-k": "top_k",
    "--top-p": "top_p",
    "--min-p": "min_p",
}

GROUP_LABEL = {
    "CONTEXT": "CONTEXT",
    "CPU": "CPU",
    "EXPERTS": "EXPERTS",
    "PROMPT": "PROMPT",
    "DECODE": "DECODE",
    "CACHE": "CACHE",
    "TUNING": "TUNING",
    "INKLING": "INKLING",
    "SAMPLING": "SAMPLING",
}


class FlagReferencePanel(Panel):
    DEFAULT_CSS = """
    FlagReferencePanel {
        height: 1fr;
        min-height: 0;
    }
    FlagReferencePanel #editor-reference {
        height: 1fr;
        min-height: 0;
    }
    FlagReferencePanel #editor-flag-help {
        height: 2;
        color: $on-surface-variant;
    }
    """

    def __init__(self) -> None:
        super().__init__("Advanced flags", "Enter edits, X clears.")
        self.rows: list[flag_service.Flag] = []
        self.keys: list[str | None] = []
        self.row: dict | None = None
        self._entries: list[FlagRow] = []
        self._plain: dict[str, str] = {}
        self._override: flag_service.Flag | None = None
        self._width_used = 0
        self._label_width = 0

    def set_label_width(self, width: int) -> None:
        """The page hands both panes one label width, so values line up."""
        self._label_width = max(1, int(width or 0))

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield DataTable(id="editor-reference", zebra_stripes=False, cursor_type="row")
        yield Static("", id="editor-flag-help")

    def reload(self) -> None:
        pass

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        width = self._width()
        if self._width_used and width != self._width_used:
            self.show(self.row)

    def _lab(self):
        return getattr(self.app, "lab_paths", None)

    def _width(self) -> int:
        table = self.query_one("#editor-reference", DataTable)
        return table.size.width or max(24, (self.size.width or 60) - 2)

    def _columns(self) -> tuple[int, int]:
        width = self._width()
        label = self._label_width or label_width(width)
        label = min(label, max(10, width - STATE_WIDTH - 2))
        return label, value_width(width, label)

    def show(self, row: dict | None) -> None:
        """Draw every advanced flag this model can carry, keeping the cursor."""
        table = self.query_one("#editor-reference", DataTable)
        keep = self.selected().name if self.selected() is not None else ""
        self.row = row
        table.clear(columns=True)
        self.rows = []
        self.keys = []
        self._entries = []
        self._plain = {}
        self._override = None
        if row is None:
            self._set_help("")
            return
        label, value = self._columns()
        self._width_used = self._width()
        table.add_column(tracked("FLAG"), width=label)
        table.add_column(tracked("VALUE"), width=value)
        table.add_column(tracked("STATE"), width=STATE_WIDTH)
        for entry in right_rows(row, self._lab()):
            flag_row = entry.flag
            if entry.group:
                table.add_row(Text(entry.group, style="bold"), "", "", key=None)
                self.keys.append(None)
            self.rows.append(flag_row)
            self.keys.append(flag_row.name)
            self._entries.append(entry)
            self._plain[flag_row.name] = entry.value
            cell = entry.value if entry.ok else "unavailable"
            table.add_row(
                catalog.shorten_middle(flag_row.name, label),
                catalog.shorten_middle(cell, value),
                "" if entry.ok else "n/a",
                key=flag_row.name,
            )
        self._restore(keep)
        self._set_help(self.help_text())

    def _restore(self, name: str) -> None:
        table = self.query_one("#editor-reference", DataTable)
        for index, key in enumerate(self.keys):
            if key and key == name:
                table.move_cursor(row=index)
                return
        for index, key in enumerate(self.keys):
            if key:
                table.move_cursor(row=index)
                return

    def current_key(self) -> str | None:
        table = self.query_one("#editor-reference", DataTable)
        if table.cursor_row < 0 or table.cursor_row >= len(self.keys):
            return None
        return self.keys[table.cursor_row]

    def selected(self) -> flag_service.Flag | None:
        # A flag that belongs to the essentials pane is not drawn here, but a
        # caller may still name it; help and edit resolve it from the registry.
        if self._override is not None:
            return self._override
        key = self.current_key()
        for flag_row in self.rows:
            if flag_row.name == key:
                return flag_row
        return None

    def entry(self, name: str | None = None) -> FlagRow | None:
        key = name or self.current_key()
        for item in self._entries:
            if item.flag.name == key:
                return item
        return None

    def select_for_field(self, key: str) -> None:
        name = flag_service.FIELD_FLAG_MAP.get(key, "")
        if not name:
            return
        self.select_name(name)

    def select_name(self, name: str) -> bool:
        table = self.query_one("#editor-reference", DataTable)
        for index, item in enumerate(self.keys):
            if item == name:
                self._override = None
                table.move_cursor(row=index)
                return True
        flag_row = flag_service.flag(name)
        if flag_row is not None:
            # The flag lives on the essentials pane or is filtered for this
            # arch: keep the name for help and the edit path, draw no row.
            self._override = flag_row
            self._set_help(self.help_text())
            return True
        return False

    def focus_table(self) -> None:
        self._override = None
        self.query_one("#editor-reference", DataTable).focus()

    def help_text(self) -> str:
        flag_row = self.selected()
        if flag_row is None:
            return ""
        entry = self.entry(flag_row.name)
        if entry is not None and not entry.ok and entry.reason:
            return entry.reason
        return flag_service.help_line(flag_row)

    def _set_help(self, text: str) -> None:
        self.query_one("#editor-flag-help", Static).update(text)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id == "editor-reference":
            self._override = None
            self._set_help(self.help_text())


__all__ = ["FIELD_FOR_FLAG", "FlagReferencePanel"]
