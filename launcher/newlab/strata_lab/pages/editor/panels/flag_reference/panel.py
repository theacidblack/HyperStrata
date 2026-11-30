"""Engine-flag reference pane for the selected editor row."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static

from strata_lab.components import Panel
from strata_lab.services import models as service

FLAG_FOR_FIELD = {
    "ctx": "--max-context",
    "kv": "--kv",
    "kv_whole": "--kv-whole",
    "kv_rotate": "--kv-rotate",
    "threads": "--threads",
    "batch": "--prompt-batch",
    "tail_skip": "--tail-skip",
    "swaps": "--expert-swaps",
    "stage_read_mib": "--stage-read-mib",
    "stage_mib": "--stage-mib",
    "phase_prefill": "--phase-swap",
    "phase_decode": "--phase-swap",
    "window": "--window",
    "lookup": "--lookup",
    "draft": "--no-draft",
    "draft_vocab": "--draft-vocab",
    "draft_model": "--draft-model",
    "batch_mtp": "--batch-mtp",
    "temp": "--temperature",
    "top_p": "--top-p",
    "top_k": "--top-k",
    "min_p": "--min-p",
    "presence": "in the run config",
    "ram_experts": "--ram-experts-mib",
    "vram_reserve": "--vram-reserve-mib",
    "port": "the server port",
    "name": "launcher name",
    "gguf": "--model",
    "family": "preset row",
    "vision": "picture encoder",
    "mmproj": "--mmproj",
    "preserve_thinking": "run config",
}


class FlagReferencePanel(Panel):
    def __init__(self) -> None:
        super().__init__("Engine flags", "The flag this row writes.")
        self._text = ""

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield Static("", id="editor-reference")

    def reload(self) -> None:
        pass

    def show(self, row: service.EditorRow | None) -> None:
        body = self.query_one("#editor-reference", Static)
        if row is None:
            body.update("")
            return
        flag = FLAG_FOR_FIELD.get(row.key, "no engine flag")
        lines = [flag, row.kind]
        if row.ok:
            lines.append(row.help)
        else:
            lines.append(f"n/a: {row.reason}")
        body.update("\n".join(lines))
