"""Migrate an old lab: show what will copy, what will skip, then copy.

The source folder is only ever read.  A file that is newer here is never
replaced silently: it is listed as a skip with its reason.  Nothing is deleted.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Static

from hyperlab import brand, catalog
from hyperlab.components import Dialog

FILE_NAMES = ("models.json", "settings.json", "presets.json", "build.json")
# A build choice alone does not prove a folder is an old lab; keep the
# detection set to the files every lab writes.
DETECT_NAMES = ("models.json", "settings.json", "presets.json")
DIR_NAMES = ("packs", "logs", "run")
# The oldest data folder spells the family name; build it from the brand so
# this module never carries the product name as a literal.
_OLD_DATA = brand.FAMILY + "-data"


def find_old_lab(path: str | Path) -> Path | None:
    """The folder that holds an old lab's data, if any candidate does."""
    base = Path(str(path or "")).expanduser()
    if not str(base):
        return None
    candidates = [
        base,
        base / "hyper-lab",
        base.parent / "hyper-lab",
        base / "launcher",
        base / _OLD_DATA,
        base / "PolyStrata-data",
        base / "Strata-data",
        base.parent / _OLD_DATA,
        base.parent / "PolyStrata-data",
    ]
    for candidate in candidates:
        try:
            if not candidate.is_dir():
                continue
        except OSError:
            continue
        if any((candidate / name).is_file() for name in DETECT_NAMES):
            return candidate
        if (candidate / "packs").is_dir():
            return candidate
    return None


def _item(src: Path, dst: Path) -> dict[str, Any]:
    action = "copy"
    reason = ""
    try:
        if dst.exists():
            if dst.is_dir():
                action = "skip"
                reason = "a folder is already here"
            elif dst.stat().st_mtime > src.stat().st_mtime:
                action = "skip"
                reason = "a newer file is here; it is kept"
            else:
                reason = "replaces an older file here"
    except OSError:
        action = "skip"
        reason = "the file could not be read"
    return {
        "src": str(src),
        "dst": str(dst),
        "name": src.name,
        "action": action,
        "reason": reason,
    }


def plan_migration(old: str | Path, lab: catalog.LabPaths) -> dict[str, Any]:
    """What the copy would do, without touching either side."""
    root = Path(str(old))
    items: list[dict[str, Any]] = []
    targets = {
        "models.json": lab.runtime_models_file,
        "settings.json": lab.settings_file,
        "presets.json": lab.user_presets_file,
        "build.json": lab.build_file,
    }
    for name in FILE_NAMES:
        src = root / name
        if src.is_file():
            items.append(_item(src, Path(str(targets[name]))))
    dirs = {
        "packs": lab.packs_dir,
        "logs": lab.logs_dir,
        "run": lab.run_dir,
    }
    for name in DIR_NAMES:
        src = root / name
        if not src.is_dir():
            continue
        try:
            files = sorted(item for item in src.rglob("*") if item.is_file())
        except OSError:
            files = []
        for file in files:
            dest = Path(str(dirs[name])) / file.relative_to(src)
            items.append(_item(file, dest))
    copy = [item for item in items if item["action"] == "copy"]
    skip = [item for item in items if item["action"] == "skip"]
    return {"root": str(root), "copy": copy, "skip": skip, "lab": lab}


def apply_migration(plan: dict[str, Any], confirm: bool = False) -> tuple[bool, str]:
    """Copy the planned files; refuse without a confirm; never delete a source."""
    if not confirm:
        return False, "the copy needs a confirm"
    copied = 0
    failed = 0
    for item in plan.get("copy", []):
        src = Path(str(item["src"]))
        dst = Path(str(item["dst"]))
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1
        except OSError:
            failed += 1
    skipped = len(plan.get("skip", [])) + failed
    message = (
        f"copied {copied} file(s) from {plan.get('root')}; "
        f"skipped {skipped}; the old folder is untouched"
    )
    return True, message


def format_count(plan: dict[str, Any]) -> str:
    return (
        f"{len(plan.get('copy', []))} to copy, "
        f"{len(plan.get('skip', []))} to skip"
    )


class MigrateScreen(Screen[None]):
    DEFAULT_CSS = """
    MigrateScreen {
        background: $surface;
        color: $on-surface;
    }
    MigrateScreen .migrate-body {
        height: 1fr;
        padding: 0 $space-2;
    }
    MigrateScreen .page-head {
        height: 1;
        margin: 0 $space-2 $space-1 $space-2;
    }
    MigrateScreen #migrate-rows {
        height: 1fr;
    }
    MigrateScreen #migrate-note {
        height: auto;
        color: $on-surface-variant;
    }
    """

    BINDINGS = [
        Binding("escape", "close", "Close"),
        Binding("enter", "copy", "Copy"),
    ]

    def __init__(
        self,
        plan: dict[str, Any] | None = None,
        lab: catalog.LabPaths | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.lab = lab or catalog.paths()
        self.plan = plan or {"root": "", "copy": [], "skip": []}
        self.note = ""
        self.last_message = ""

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Migrate an old lab", classes="title")
            yield Static("Enter copies. Esc closes. Nothing is deleted.", classes="subtitle")
        with Vertical(classes="migrate-body"):
            yield Static("", id="migrate-head", classes="caption")
            yield Static("", id="migrate-rows")
            yield Static("", id="migrate-note", classes="caption")

    def on_mount(self) -> None:
        self.render_plan()

    def _width(self) -> int:
        try:
            width = self.size.width
        except Exception:  # noqa: BLE001 - the screen may be built before it mounts
            width = 0
        if width <= 0:
            width = 80
        return max(20, width - 4)

    def lines(self) -> list[str]:
        """What the screen shows: one line per copy, then one per skip."""
        rows: list[str] = []
        for item in self.plan.get("copy", []):
            rows.append(f"copy  {item['name']}  ->  {item['dst']}")
        for item in self.plan.get("skip", []):
            rows.append(f"skip  {item['name']}  ({item['reason']})")
        return rows

    def render_plan(self) -> None:
        width = self._width()
        root = str(self.plan.get("root") or "")
        head = f"{root}  {format_count(self.plan)}"
        rows = self.lines()
        try:
            height = self.size.height
        except Exception:  # noqa: BLE001 - built before it mounts
            height = 0
        room = max(1, height - 5)
        if len(rows) > room:
            hidden = len(rows) - (room - 1)
            rows = rows[: room - 1] + [f"... {hidden} more"]
        body = rows or ["Nothing to copy: no models, settings, presets, packs, logs or runs."]
        note = self.note or self.last_message or "Enter copies these files into the lab folder."
        try:
            self.query_one("#migrate-head", Static).update(
                catalog.shorten_middle(head, width)
            )
            self.query_one("#migrate-rows", Static).update(
                "\n".join(catalog.shorten_middle(row, width) for row in body)
            )
            self.query_one("#migrate-note", Static).update(
                catalog.shorten_middle(note, width)
            )
        except Exception:  # noqa: BLE001 - the screen may not be mounted yet
            pass

    def action_close(self) -> None:
        self.dismiss(None)

    def action_copy(self) -> None:
        self.apply()

    def apply(self, confirm: bool = False) -> tuple[bool, str]:
        if not self.plan.get("copy"):
            return False, "there is nothing to copy"
        if not confirm:
            try:
                self.app.push_screen(
                    Dialog(
                        "Copy the old lab?",
                        f"{format_count(self.plan)} into {self.lab.lab_home}? "
                        f"The old folder is never changed or deleted.",
                        confirm="Copy",
                        cancel="Cancel",
                    ),
                    lambda answer: self.apply(confirm=True) if answer else None,
                )
            except Exception:  # noqa: BLE001 - no screen in a headless call
                pass
            return False, "the copy needs a confirm"
        ok, message = apply_migration(self.plan, confirm=True)
        self.note = message
        self.last_message = message
        self.render_plan()
        return ok, message


__all__ = [
    "MigrateScreen",
    "apply_migration",
    "find_old_lab",
    "format_count",
    "plan_migration",
]
