"""Engine versions screen: every engine file, activate, delete, keep.

One row per engine on disk: active marker, name, arch list, build time, size,
hash and path.  The rows drop columns in a fixed order as the terminal narrows,
so a line never runs past the screen and the name keeps the room left.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import Screen
from textual.widgets import Static

from hyperlab import catalog
from hyperlab.components import Dialog
from hyperlab.services import engines
from hyperlab.services.server import get_service
from .ask import AskScreen


def _service_running() -> bool:
    try:
        return bool(get_service().is_alive())
    except Exception:  # noqa: BLE001 - a dead service is not a running model
        return False


def _service_model() -> tuple[str, int | None]:
    try:
        snapshot = get_service().snapshot()
    except Exception:  # noqa: BLE001 - no service means no model to name
        return "", None
    return str(snapshot.model or ""), snapshot.pid


def _date(value: Any) -> str:
    text = str(value or "")
    if not text:
        return "date unknown"
    if "T" in text:
        text = text.replace("T", " ")
    return text[:16]


def _size(value: Any) -> str:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = 0
    if number <= 0:
        return "-"
    return f"{number / (1024 * 1024):.0f} MB"


def arch_text(row: dict[str, Any]) -> str:
    arch = [str(item) for item in (row.get("arch") or []) if str(item)]
    return "sm_" + ";".join(arch) if arch else "arch unknown"


def format_row(row: dict[str, Any], width: int, selected: bool = False) -> str:
    """One row, fitted to ``width``; columns drop from the right."""
    cursor = ">" if selected else " "
    number = str(row.get("number") or " ")
    mark = "*" if row.get("active") else " "
    prefix = f"{cursor}{number}{mark} "
    name = str(row.get("label") or row.get("version") or "")
    if not name:
        name = Path(str(row.get("file") or "")).stem or "engine"
    parts = [
        arch_text(row),
        _date(row.get("built")),
        _size(row.get("size")),
        str(row.get("sha256") or "")[:8],
    ]
    while parts and len(parts) > 1:
        cost = len(prefix) + len(name) + sum(len(part) + 1 for part in parts)
        if cost <= width:
            break
        parts.pop()
    cost = len(prefix) + sum(len(part) + 1 for part in parts)
    room = max(1, width - cost)
    shown = catalog.shorten_middle(name, room) if len(name) > room else name
    line = prefix + shown.ljust(room) + "".join(" " + part for part in parts)
    return line[:width]


def detail_text(row: dict[str, Any] | None, probe_error: str = "") -> str:
    if row is None:
        return "No engine is recorded yet."
    file = Path(str(row.get("file") or ""))
    version = str(row.get("version") or "version unknown")
    pieces = [
        version,
        arch_text(row),
        _size(row.get("size")),
        str(row.get("sha256") or "sha unknown")[:12],
        _date(row.get("built")),
        file.name,
    ]
    if probe_error:
        pieces.append(probe_error)
    return " | ".join(pieces)


def changes_lines(row: dict[str, Any] | None, limit: int = 8) -> list[str]:
    """What changed in the selected engine, from the UPDATES.md it ships.

    The engine carries its own evolution record; the lab only reads it.
    A binary with no shipped record shows nothing extra.
    """
    if row is None:
        return []
    try:
        changes = engines.engine_changes(str(row.get("file") or ""))
    except Exception:  # noqa: BLE001 - no changes is not an error state
        return []
    lines: list[str] = []
    for entry in changes:
        for item in entry.get("items") or []:
            lines.append(f"{entry.get('version') or ''}: {item}")
            if len(lines) >= limit:
                return lines
    return lines


class VersionsScreen(Screen[None]):
    DEFAULT_CSS = """
    VersionsScreen {
        background: $surface;
        color: $on-surface;
    }
    VersionsScreen .versions-body {
        height: 1fr;
        padding: 0 $space-2;
    }
    VersionsScreen .page-head {
        height: 1;
        margin: 0 $space-2 $space-1 $space-2;
    }
    VersionsScreen #versions-rows {
        height: 1fr;
    }
    VersionsScreen #versions-detail {
        height: auto;
        color: $on-surface-variant;
    }
    """

    BINDINGS = [
        Binding("escape", "close", "Close"),
        Binding("backspace", "close", "Close", show=False),
        Binding("enter", "activate", "Activate"),
        Binding("delete", "remove", "Delete"),
        Binding("k", "keep", "Keep count"),
        Binding("w", "up", "Up", show=False),
        Binding("s", "down", "Down", show=False),
        Binding("up", "up", "Up", show=False),
        Binding("down", "down", "Down", show=False),
        Binding("home", "home", "First", show=False),
        Binding("end", "end", "Last", show=False),
        *[
            Binding(str(number), f"pick({number})", f"Restore backup {number}", show=False)
            for number in range(1, 10)
        ],
    ]

    def __init__(
        self,
        lab: catalog.LabPaths | None = None,
        *,
        is_running: Any = None,
        running_model: Any = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.lab = lab or catalog.paths()
        self.running_check = is_running or _service_running
        self.model_probe = running_model or _service_model
        self.rows: list[dict[str, Any]] = []
        self.selected = 0
        self.keep = engines.get_keep(self.lab)
        self.note = ""
        self.state_note = ""

    def compose(self) -> ComposeResult:
        from textual.containers import Horizontal

        with Horizontal(classes="page-head"):
            yield Static("Engine versions", classes="title")
            yield Static(
                "Enter activates, Del removes, 1-9 restores a backup. Esc closes.",
                classes="subtitle",
            )
        with Vertical(classes="versions-body"):
            yield Static("", id="versions-head", classes="caption")
            yield Static("", id="versions-rows")
            yield Static("", id="versions-detail", classes="caption")

    def on_mount(self) -> None:
        self.reload_rows()

    # --- data -----------------------------------------------------------
    def reload_rows(self) -> None:
        self.rows = engines.list_engines(self.lab)
        self.keep = engines.get_keep(self.lab)
        self.state_note = engines.state_note(self.lab)
        if self.selected >= len(self.rows):
            self.selected = max(0, len(self.rows) - 1)
        self.render_rows()

    def current(self) -> dict[str, Any] | None:
        if not self.rows:
            return None
        return self.rows[max(0, min(self.selected, len(self.rows) - 1))]

    def _width(self) -> int:
        try:
            width = self.size.width
        except Exception:  # noqa: BLE001 - the screen may be built before it mounts
            width = 0
        if width <= 0:
            width = 80
        return max(20, width - 4)

    def _body_rows(self) -> int:
        try:
            height = self.size.height
        except Exception:  # noqa: BLE001 - the screen may be built before it mounts
            height = 0
        return max(1, height - 5)

    def render_rows(self) -> None:
        width = self._width()
        # The old screen's line: what the marker means, how many are kept and
        # the key that changes it.  A read failure is not content.
        head = f"* active   keeps the newest {self.keep}   k keep"
        if "bak" in self.state_note:
            head += "   (engines.json read from .bak)"
        lines = [format_row(row, width, index == self.selected) for index, row in enumerate(self.rows)]
        body = lines or ["No engine is recorded yet. Build it, or press U to update."]
        if len(body) > self._body_rows():
            body = body[: self._body_rows()]
        current = self.current()
        probe_error = ""
        if current is not None:
            info = engines.probe_version(str(current.get("file") or ""))
            probe_error = info.error
        detail = detail_text(current, probe_error)
        note = self.note or self.state_note
        # What changed in the selected engine (its shipped UPDATES.md),
        # shown per engine so an update is never a surprise.
        changed = changes_lines(current)
        changes_block = "\n".join(f"  {line}" for line in changed)
        try:
            self.query_one("#versions-head", Static).update(
                catalog.shorten_middle(head, width)
            )
            self.query_one("#versions-rows", Static).update("\n".join(body))
            self.query_one("#versions-detail", Static).update(
                catalog.shorten_middle(detail, width)
                + (f"  {note}" if note and note not in detail else "")
                + (f"\nchanges in this engine:\n{changes_block}" if changes_block else "")
            )
        except Exception:  # noqa: BLE001 - the screen may not be mounted yet
            pass

    # --- keys -----------------------------------------------------------
    def action_up(self) -> None:
        self.selected = max(0, self.selected - 1)
        self.render_rows()

    def action_down(self) -> None:
        self.selected = min(max(0, len(self.rows) - 1), self.selected + 1)
        self.render_rows()

    def action_home(self) -> None:
        self.selected = 0
        self.render_rows()

    def action_end(self) -> None:
        self.selected = max(0, len(self.rows) - 1)
        self.render_rows()

    def action_close(self) -> None:
        self.dismiss(None)

    def action_activate(self) -> None:
        self.activate()

    def action_remove(self) -> None:
        self.remove_engine()

    def action_keep(self) -> None:
        self.app.push_screen(
            AskScreen(
                "Engines to keep",
                "How many engine files should the lab keep?",
                value=str(self.keep),
                hint="A number from 1 to 20. Enter accepts. Esc cancels.",
            ),
            self._keep_answer,
        )

    def action_pick(self, number: int) -> None:
        """The legacy 1-9 keys: restore backup ``number`` after a confirm."""
        self.restore_backup(int(number))

    # --- actions --------------------------------------------------------
    def running_refusal(self, verb: str) -> str:
        """One sentence naming the running model and pid, or an empty string."""
        try:
            if not self.running_check():
                return ""
        except Exception:  # noqa: BLE001 - a dead probe is not a running model
            return ""
        try:
            name, pid = self.model_probe()
        except Exception:  # noqa: BLE001 - the model name is a convenience
            name, pid = "", None
        who = str(name or "a model")
        where = f" (pid {pid})" if pid else ""
        return f"{who} is running{where}; stop it before you {verb} an engine."

    def activate(self, confirm: bool = False) -> tuple[bool, str]:
        row = self.current()
        if row is None:
            return False, "there is no engine to activate"
        if row.get("active"):
            return False, "that engine is active already"
        refusal = self.running_refusal("activate")
        if refusal:
            self.note = refusal
            self.render_rows()
            return False, refusal
        if not confirm:
            try:
                self.app.push_screen(
                    Dialog(
                        "Activate this engine?",
                        f"Copy {Path(str(row.get('file') or '')).name} over the installed "
                        f"engine? The present engine is saved first; nothing is compiled.",
                        confirm="Activate",
                        cancel="Cancel",
                    ),
                    lambda answer: self.activate(confirm=True) if answer else None,
                )
            except Exception:  # noqa: BLE001 - no screen in a headless call
                pass
            return False, "activation needs a confirm"
        ok, message, _backup = engines.activate_engine(
            self.lab, str(row.get("file") or "")
        )
        self.note = message
        self.reload_rows()
        return ok, message

    def restore_backup(self, index: int = 1, confirm: bool = False) -> tuple[bool, str]:
        """Restore backup ``index`` (1-9); the present engine is saved first."""
        refusal = self.running_refusal("restore")
        if refusal:
            self.note = refusal
            self.render_rows()
            return False, refusal
        rows = engines.backup_rows(self.lab)
        if not rows:
            return False, "there is no engine backup to restore"
        if index < 1 or index > len(rows):
            return False, f"backup {index} does not exist; {len(rows)} are saved"
        chosen = rows[index - 1]
        if not confirm:
            try:
                self.app.push_screen(
                    Dialog(
                        "Restore this backup?",
                        f"Copy {chosen['name']} over the installed engine? "
                        f"The present engine is saved first.",
                        confirm="Restore",
                        cancel="Cancel",
                    ),
                    lambda answer: self.restore_backup(index, confirm=True) if answer else None,
                )
            except Exception:  # noqa: BLE001 - no screen in a headless call
                pass
            return False, "a restore needs a confirm"
        ok, message, _chosen = engines.restore_backup(self.lab, index)
        self.note = message
        self.reload_rows()
        return ok, message

    def remove_engine(self, confirm: bool = False) -> tuple[bool, str]:
        row = self.current()
        if row is None:
            return False, "there is no engine to delete"
        if row.get("active"):
            return False, "this is the active engine; activate another one first"
        if len(self.rows) <= 1:
            return False, "that is the only engine in the list; keep one engine"
        if not confirm:
            try:
                self.app.push_screen(
                    Dialog(
                        "Delete this engine?",
                        f"Delete {Path(str(row.get('file') or '')).name}? "
                        f"This cannot be undone.",
                        confirm="Delete",
                        cancel="Cancel",
                    ),
                    lambda answer: self.remove_engine(confirm=True) if answer else None,
                )
            except Exception:  # noqa: BLE001 - no screen in a headless call
                pass
            return False, "deletion needs a confirm"
        ok, message = engines.delete_engine(self.lab, str(row.get("file") or ""))
        self.note = message
        self.reload_rows()
        return ok, message

    def apply_keep(self, value: Any) -> int:
        """Save the keep count; the service clamps it to 1..20."""
        self.keep = engines.set_keep(self.lab, value)
        self.note = f"keeps {self.keep} engine(s)"
        self.render_rows()
        return self.keep

    def _keep_answer(self, value: str | None) -> None:
        if value is None:
            return
        try:
            number = int(str(value).strip())
        except ValueError:
            self.note = "use a number from 1 to 20"
            self.render_rows()
            return
        self.apply_keep(number)


__all__ = ["VersionsScreen", "arch_text", "detail_text", "format_row"]
