"""Engine page: build facts, actions, the installed binary and lifecycle keys.

The page starts the product through ``services/server.py``: the tokenizer stage,
then ``serve/server.py --engine hyper --config ...``.  Building keeps the
engine path: the Build screen owns setup, and a source folder picked here is
applied to the plan before the page builds it.

Keys come from ``keymap.screen_keys("engine")``: B build, S start, o tuned,
t target, p GPU picker, i CPU picker, c/C CUDA arch, k/K toolkit, g generator,
j jobs, e extra, f folder, F source, h build from a folder, H update the code
from a folder, v pictures (a note: they are always on),
u update, l versions, m migrate, r restart, Enter/space act on the row.
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import replace
from pathlib import Path

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Input, Static
from rich.text import Text

from hyperlab import catalog, keymap, plan, platform
from hyperlab.actions import ActionResult
from hyperlab.components import Dialog, KvRow, PageHeader
from hyperlab.pages.base import LabPage
from hyperlab.services import (
    build,
    build_config,
    bundle,
    engines,
    linux_build,
    update_source,
    zip_update,
)
from hyperlab.tokens import palette
from hyperlab.services.process import Runner
from hyperlab.services.server import ServerService, get_service, port_is_open
from .panels.binary.panel import BinaryPanel
from .panels.build_log.panel import BuildLogPanel
from .panels.build_page.panel import ISA_ROWS, LANE_ROWS, PageSettingsPanel
from .panels.facts.panel import FactsPanel
from .pickers import MultiPick
from hyperlab.components.report import Report
from .screens.ask import AskScreen
from .screens.build_screen import BuildScreen
from .screens.migrate import MigrateScreen, find_old_lab, plan_migration
from .screens.versions import VersionsScreen

RESTART_PORT_WAIT_S = 20.0


def _sentence(text: str) -> str:
    line = " ".join(str(text).split()).strip()
    if not line:
        line = "The action did not report a reason"
    if line[-1] not in ".!?":
        line += "."
    return line[:240]


def _clean_path(value: str) -> str:
    """A dropped path arrives quoted; strip the quotes and the spaces."""
    return str(value or "").strip().strip('"').strip("'").strip()


def _size_text(total: int) -> str:
    """Bytes as one short word, the same shape the update service prints."""
    value = float(total)
    for unit in ("B", "kB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{int(total)} B"


def _command_text(argv) -> str:
    """One argv as one copyable line; a part with a space is quoted."""
    out = []
    for item in argv:
        text = str(item)
        out.append(f'"{text}"' if re.search(r"\s", text) else text)
    return " ".join(out)


def open_folder(folder: str | Path) -> bool:
    """Open one folder in the OS file manager. A missing tool answers False.

    The opener itself lives in :mod:`hyperlab.platform`, the one OS seam.
    """
    return platform.open_folder(folder)


class InlineEdit(Vertical):
    """One value, edited in place: the row name, then the current value.

    Enter saves, Backspace or Esc cancels (owner order 2026-12-01).  It never
    opens a modal, so the page behind stays readable.
    """

    DEFAULT_CSS = """
    InlineEdit {
        height: auto;
        width: 1fr;
        margin-top: $space-1;
    }
    InlineEdit #inline-label {
        height: 1;
        color: $on-surface-variant;
    }
    InlineEdit #inline-input {
        height: 1;
        border: none;
        background: $surface-container;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=False, priority=True),
        Binding("backspace", "cancel", "Cancel", show=False, priority=True),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.on_save = None
        self.on_cancel = None
        self.display = False

    def compose(self) -> ComposeResult:
        yield Static("", id="inline-label")
        yield Input(id="inline-input")

    def begin(self, label: str, value: str, on_save, on_cancel) -> None:
        self.on_save = on_save
        self.on_cancel = on_cancel
        self.query_one("#inline-label", Static).update(f"{label}: {value}")
        field = self.query_one("#inline-input", Input)
        field.value = str(value)
        # The value is being changed, not replaced: put the cursor after it
        # instead of selecting it all, so one keypress cannot wipe the path.
        field.cursor_position = len(str(value))
        self.display = True
        field.focus()

    def finish(self) -> None:
        self.display = False
        self.on_save = None
        self.on_cancel = None
        owner = getattr(self, "owner", None)
        try:
            if owner is not None:
                owner.focus()
        except Exception:  # noqa: BLE001 - focus is a nicety
            pass

    def on_input_submitted(self, event: Input.Submitted) -> None:
        callback = self.on_save
        value = event.value
        if callable(callback):
            callback(value)
        self.finish()

    def action_cancel(self) -> None:
        callback = self.on_cancel
        if callable(callback):
            callback()
        self.finish()


class EnginePage(LabPage):
    PAGE_NAME = "Build"
    DEFAULT_CSS = """
    EnginePage {
        overflow-y: auto;
    }
    EnginePage .report {
        height: auto;
    }
    EnginePage .engine-log {
        display: none;
    }
    EnginePage #engine-lane-banner {
        display: none;
        height: auto;
        color: $error;
    }
    EnginePage #engine-build-state {
        display: none;
        height: 1;
        padding: 0 1;
        background: $surface-raise;
        color: $on-surface;
        text-wrap: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    EnginePage #engine-build-state.-bad {
        color: $error;
    }
    EnginePage #engine-cost {
        height: auto;
        width: 1fr;
        color: $on-surface-variant;
    }
    EnginePage .sel-row.cursor-row {
        background: transparent;
        color: $primary;
    }
    EnginePage .sel-row.cursor-row .sel-name {
        text-style: bold;
    }
    Screen.-compact .compact-hide {
        display: none;
    }
    """
    # B is priority: the generated page binding alone lost to the focused
    # inline-edit field / app-level keys, so the footer key did nothing
    # while Enter on the build row worked. Priority makes shift+B build
    # from anywhere on this page except while actually editing a value.
    BINDINGS = [
        *keymap.page_bindings("engine"),
        Binding("B", "build", "Build", show=False, priority=True),
    ]

    def __init__(self, server: ServerService | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.masthead = PageHeader("engine")
        self.host: plan.Host | None = None
        self.settings: build_config.BuildSettings | None = None
        self.current_plan: plan.Plan | None = None
        self.source_root: Path | None = None
        self.runner = Runner()
        self.build_lines: list[str] = []
        self._build_screen: BuildScreen | None = None
        self._versions_screen: VersionsScreen | None = None
        self.server = server or get_service()
        self.folder_opener = open_folder
        self.port_waiter = None  # callable(port) -> True when the port is clear
        self.last_message = ""
        self._build_state = "ready"  # ready | running | failed
        self._build_failure = ""
        # One build per page, not one per screen: a reopened screen is a new
        # object and used to allow a second cmake in the same folder.
        self.build_running = False
        self.build_started: float | None = None
        self._cost_note = ""
        self.cursor = 0
        self._rows: list[str] = []
        self._linux_key: tuple[str, str] | None = None
        self._linux_status: linux_build.WslStatus | None = None
        self._linux_host: plan.Host | None = None
        self._build_info: catalog.BuildInfo | None = None
        self._pending_source: tuple[Path, update_source.UpdatePlan] | None = None

    def compose(self) -> ComposeResult:
        yield self.masthead
        # The reading path is state, this PC's lane, the installed engine, then
        # the one action.  Facts and the engine rows are read-only text, so the
        # cursor never stops on a value that Enter cannot change.
        yield Static("", id="engine-lane-banner")
        # One durable line for the build's own state: a failure stays visible
        # after the toast is gone, and the next key is named beside it.
        yield Static("", id="engine-build-state")
        with Report():
            yield FactsPanel()
        with Report():
            yield BinaryPanel()
        with Report(id="engine-actions"):
            yield Static("BUILD", classes="section-head", id="engine-actions-head")
            yield KvRow(
                "build", "", value_id="fact-build-value", id="row-build-run", classes="sel-row"
            )
            yield KvRow(
                "target", "", value_id="fact-target-value", id="row-build-target", classes="sel-row"
            )
            # The cost is part of the decision, so it sits with the action and
            # is painted before a key can start the work, not below the fold.
            yield KvRow("", "", value_id="engine-cost")
        with Report():
            yield PageSettingsPanel()
        yield InlineEdit()
        yield BuildLogPanel(classes="engine-log")

    def on_mount(self) -> None:
        self.call_after_refresh(self._apply_compact)
        self.call_after_refresh(self.reload)
        self.set_timer(0.1, self._apply_compact)

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        self.set_timer(0.05, self._apply_compact)

    def _apply_compact(self) -> None:
        try:
            compact = self.screen.has_class("-compact")
        except Exception:  # noqa: BLE001 - no screen yet
            return
        for panel in self.query(".compact-hide"):
            panel.display = not compact

    # --- cursor hooks (K03) ---------------------------------------------
    def _rebuild_rows(self) -> None:
        """Every selectable row, in page order, from the composed widgets."""
        try:
            widgets = list(self.query(".sel-row"))
        except Exception:  # noqa: BLE001 - first frame
            return
        self._rows = [widget.id for widget in widgets if widget.id and widget.display]
        if not self._rows:
            self.cursor = 0
            return
        self.cursor = max(0, min(self.cursor, len(self._rows) - 1))
        self._paint_cursor()

    def _paint_cursor(self, scroll: bool = False) -> None:
        try:
            widgets = list(self.query(".sel-row"))
        except Exception:  # noqa: BLE001 - first frame
            return
        current = self.current_row
        for widget in widgets:
            widget.set_class(widget.id == current, "cursor-row")
            if scroll and widget.id == current:
                # Only a cursor move asks to be seen, and then by the least
                # amount; a reload or a wheel must never recentre the view.
                try:
                    widget.scroll_visible(animate=False)
                except Exception:  # noqa: BLE001 - not mounted
                    pass
        self._tell_selection()

    def _tell_selection(self) -> None:
        try:
            setter = getattr(self.app, "set_selection_hint", None)
        except Exception:  # noqa: BLE001 - a page built without an app
            setter = None
        if callable(setter):
            try:
                setter(self.selection_hint())
            except Exception:  # noqa: BLE001 - a hint never stops a move
                pass

    def has_items(self) -> bool:
        """True while a Build row exists under the cursor."""
        return bool(getattr(self, "_rows", ()))

    @property
    def current_row(self) -> str:
        if not self._rows:
            return ""
        return self._rows[max(0, min(self.cursor, len(self._rows) - 1))]

    def select_row(self, ident: str) -> None:
        if ident in self._rows:
            self.cursor = self._rows.index(ident)
            self._paint_cursor(scroll=True)

    def at_first_row(self) -> bool:
        return not self._rows or int(getattr(self, "cursor", 0) or 0) <= 0

    def move_cursor(self, delta: int) -> bool:
        if not self._rows:
            self._rebuild_rows()
        if not self._rows:
            return False
        self.cursor = max(0, min(len(self._rows) - 1, self.cursor + int(delta)))
        self._paint_cursor(scroll=True)
        return True

    def page_move(self, direction: int) -> bool:
        """PgUp/PgDn: page the view; the cursor keeps its position."""
        step = max(3, int(self.size.height or 24) - 4)
        try:
            self.scroll_relative(y=int(direction) * step, animate=False)
        except Exception:  # noqa: BLE001 - not mounted yet
            return False
        return True

    def cursor_home(self) -> bool:
        self.cursor = 0
        self._paint_cursor()
        try:
            self.scroll_home(animate=False)
        except Exception:  # noqa: BLE001 - not mounted yet
            pass
        return True

    def cursor_end(self) -> bool:
        self.cursor = max(0, len(self._rows) - 1)
        self._paint_cursor()
        try:
            self.scroll_end(animate=False)
        except Exception:  # noqa: BLE001 - not mounted yet
            pass
        return True

    def selection_hint(self) -> str:
        """The Build page repeats nothing: every row is already on the page.

        The shell then uses the one row for the scroll position, which is the
        only fact a row-by-row report cannot show.
        """
        return ""

    def _section_of(self, ident: str) -> str:
        # The cursor only stops on rows Enter can change: the two build rows
        # and then the settings rows.  a/d hops between those two groups.
        if ident in ("row-build-run", "row-build-target"):
            return "BUILD"
        if ident.startswith("row-build-"):
            return "SETTINGS"
        return ident

    def _move_section(self, delta: int) -> bool:
        """Move the cursor to the next section; False when there is no move."""
        groups: list[str] = []
        for ident in self._rows:
            group = self._section_of(ident)
            if group not in groups:
                groups.append(group)
        if not groups:
            return False
        here = self._section_of(self.current_row)
        try:
            index = groups.index(here)
        except ValueError:
            index = 0
        target_index = max(0, min(len(groups) - 1, index + int(delta)))
        if target_index == index:
            return False
        target = groups[target_index]
        for position, ident in enumerate(self._rows):
            if self._section_of(ident) == target:
                self.cursor = position
                break
        self._paint_cursor(scroll=True)
        return True

    # --- row actions ----------------------------------------------------
    def action_change_row(self) -> None:
        self._act_on(self.current_row)

    def action_row_up(self) -> None:
        # The shell owns the ladder: Up at the first row returns to the tab
        # row, one level down, never a silent clamp inside the page.
        up = getattr(self.app, "action_cursor_up", None)
        if callable(up):
            up()
            return
        self.move_cursor(-1)

    def action_row_down(self) -> None:
        down = getattr(self.app, "action_cursor_down", None)
        if callable(down):
            down()
            return
        self.move_cursor(1)

    def action_toggle_row(self) -> None:
        self._act_on(self.current_row, toggle=True)

    def action_side_left(self) -> bool:
        return self._move_section(-1)

    def action_side_right(self) -> bool:
        return self._move_section(1)

    def action_back_level(self) -> None:
        editor = self._editor()
        if editor is not None and editor.display:
            editor.action_cancel()
            return
        back = getattr(self.app, "action_back", None)
        if callable(back):
            back()

    def _editor(self):
        try:
            return self.query_one(InlineEdit)
        except Exception:  # noqa: BLE001 - first frame
            return None

    def _act_on(self, ident: str, toggle: bool = False) -> None:
        if not ident:
            return
        action = self._row_actions().get(ident)
        if action is None:
            self._set_note("That row is read-only.")
            return
        action()

    def _row_actions(self) -> dict:
        return {
            "row-build-run": self.action_build,
            "row-build-target": self.action_target,
            "row-build-gpu": self.action_focus_lanes,
            "row-build-cpu": self.action_pick_cpu,
            "row-build-toolkit": self.action_toolkit,
            "row-build-generator": self.action_generator,
            "row-build-jobs": self.action_jobs,
            "row-build-folder": self.action_folder,
            "row-build-extra": self.action_extra,
            "row-build-bundle": self._toggle_bundle,
            "row-build-sm60": self.action_sm60,
            "row-engine-dir": self._open_build_dir,
            "row-engine-installed": self.open_versions,
            "row-engine-install": self.open_versions,
        }

    def _toggle_bundle(self) -> None:
        settings = build_config.toggle_bundle(self._settings())
        self._save_choice(
            settings,
            "Bundle on: one binary per CUDA family from the ticked lanes."
            if settings.bundle == "1"
            else "Bundle off: one family per build.",
        )

    def action_sm60(self) -> None:
        """Cycle the experimental sm_60 build: auto, on, off."""
        settings = build_config.next_sm60(self._settings())
        self._save_choice(
            settings,
            f"sm_60 build {settings.sm60}."
            + (
                " A Pascal card needs CUDA 12.x."
                if settings.sm60 == "on"
                else ""
            ),
        )

    def _open_build_dir(self) -> None:
        current = self.current_plan
        folder = (
            build.build_folder(self._lab_paths(), current)
            if current is not None
            else Path(self._lab_paths().dev_root)
        )
        try:
            opened = bool(self.folder_opener(folder))
        except Exception:  # noqa: BLE001 - the folder manager is not fatal
            opened = False
        self._set_note(
            f"Opened {folder}" if opened else "The build folder did not open."
        )

    def on_click(self, event) -> None:  # noqa: ANN001 - Textual event
        widget = getattr(event, "widget", None)
        ident = ""
        clickable = set(self._rows) | set(self._row_actions())
        while widget is not None:
            candidate = getattr(widget, "id", "") or ""
            if candidate in clickable:
                ident = candidate
                break
            widget = getattr(widget, "parent", None)
        if not ident:
            return
        event.stop()
        # A read-only fact row is not a cursor stop; a click still acts on the
        # engine rows that do something (versions, pictures).
        if ident in self._rows:
            self.select_row(ident)
        if int(getattr(event, "chain", 1) or 1) >= 2:
            self._act_on(ident)

    # --- data -----------------------------------------------------------
    @property
    def status(self) -> str:
        """The chip above the page: the state the page can prove, not a hope.

        A build that failed, a build record with no engine file and an engine
        built for another card each get their own word, so the header alone
        tells the owner where the machine stands.
        """
        build = self._build_info
        if build is None:
            build = catalog.load_build(getattr(self.app, "lab_paths", None))
            self._build_info = build
        if self._build_state == "running":
            return "BUILDING"
        if self._build_state == "failed":
            return "BUILD FAILED"
        if build.exists and not build.engine_exists:
            return "NOT INSTALLED"
        if build.exists and self._wrong_lane(build):
            return f"WRONG LANE {catalog.lane_text(build.lane)}".strip()
        return catalog.build_chip(build)

    def _lab_paths(self) -> catalog.LabPaths:
        return getattr(self.app, "lab_paths", None) or catalog.paths()

    def _host(self) -> plan.Host:
        if self.host is None:
            try:
                self.host = plan.detect_host()
            except Exception:  # noqa: BLE001 - a probe must never stop the page
                self.host = plan.Host()
        return self.host

    def _plan(self, settings: build_config.BuildSettings) -> plan.Plan:
        host = self._host()
        target = build_config.resolved_target(settings, host)
        request = replace(
            build_config.to_request(settings),
            target=target,
            os=target,
        )
        if self.source_root is not None:
            request = replace(request, root=str(self.source_root))
        if target == "linux":
            if plan._host_os(host) == "windows":
                wsl_host, status = self._linux()
            else:
                wsl_host, status = host, linux_build.WslStatus(True)
            current = plan.plan(request, wsl_host)
            note = linux_build.explanation("linux", plan._host_os(host), status)
            if not status.ok:
                current = replace(current, blockers=[status.sentence])
            return replace(
                current,
                target_note=note,
                target_word=build_config.target_label(settings, host),
            )
        if target == "windows" and plan._host_os(host) != "windows":
            current = plan.plan(request, host)
            note = linux_build.WINDOWS_FROM_LINUX
            return replace(
                current,
                blockers=[note],
                target_note=note,
                target_word=build_config.target_label(settings, host),
            )
        current = plan.plan(request, host)
        return replace(
            current,
            target_note="",
            target_word=build_config.target_label(settings, host),
        )

    def _validation_host(self, settings) -> plan.Host:
        if (
            build_config.resolved_target(settings, self._host()) == "linux"
            and plan._host_os(self._host()) == "windows"
        ):
            return self._linux()[0]
        return self._host()

    def _linux(self) -> tuple[plan.Host, linux_build.WslStatus]:
        """The Linux host and status, cached until the distro or card moves."""
        host = self._host()
        distro = linux_build.configured_distro(self._lab_paths())
        key = (distro, str(host.gpu_cc or ""))
        if self._linux_key != key or self._linux_status is None:
            status = linux_build.probe(distro)
            self._linux_key = key
            self._linux_status = status
            self._linux_host = linux_build.linux_host(host, distro, status)
        assert self._linux_host is not None
        return self._linux_host, self._linux_status

    def reload(self) -> None:
        lab = self._lab_paths()
        real_host = self._host()
        if self.settings is None:
            self.settings = build_config.load(lab, real_host.cores)
        target = build_config.resolved_target(self.settings, real_host)
        host = real_host
        if target == "linux" and plan._host_os(real_host) == "windows":
            host = self._linux()[0]
        current = self._plan(self.settings)
        self.current_plan = current
        build = catalog.load_build(lab)
        self._build_info = build
        cost = "recompile" if (
            Path(lab.dev_root) / current.build_dir / "CMakeCache.txt"
        ).is_file() else "first build"
        self._cost_note = cost

        running = self._server_alive()
        self._set_lane_banner(host, build)
        self._set_build_state_line(build)
        for panel_type in (
            FactsPanel,
            BinaryPanel,
            PageSettingsPanel,
        ):
            try:
                panel = self.query_one(panel_type)
            except Exception:  # noqa: BLE001 - first frame may precede the panels
                continue
            setter = getattr(panel, "set_view", None) or getattr(panel, "reload", None)
            if callable(setter):
                try:
                    setter(host, self.settings, current, build, cost)
                except TypeError:
                    setter()
        if self._build_screen is not None and self._build_screen.is_mounted:
            self._build_screen.refresh_from_page()
        self._apply_compact()
        self._sync_chip()
        self._paint_action_bar()
        self.call_after_refresh(self._rebuild_rows)

    def _paint_action_bar(self) -> None:
        """The build and target rows, with the cost beneath them.

        One catalog read per reload feeds both the state line and this row:
        the same build record used to be loaded twice on every paint.
        """
        try:
            settings = self.settings or self._settings()
            host = self._host()
            target = build_config.target_label(settings, host)
            info = self._build_info
            if info is None:
                info = catalog.load_build(self._lab_paths())
            version = str(getattr(info, "version", "") or "").strip()
            lane = str(getattr(info, "lane", "") or "").strip()
            if info.exists and info.engine_exists:
                built = version or "the engine"
                if lane:
                    built += f" (sm_{lane})"
                built = f"built {built}"
            else:
                built = "not built yet"
            if self._build_state == "running":
                note = "building now"
            elif self._build_state == "failed":
                note = "build failed; Enter rebuilds"
            elif not info.engine_exists:
                note = "Enter builds"
            else:
                note = "Enter rebuilds"
            self.query_one("#row-build-run", KvRow).set_value(built, note)
            choices = build_config.target_choices(settings, host)
            values = [value for _label, value, _why in choices]
            current = build_config.target_value(settings)
            index = values.index(current) if current in values else 0
            next_label = choices[(index + 1) % len(choices)][0]
            target_note = f"Enter: {next_label}"
            if build_config.resolved_target(settings, host) == "linux":
                # The WSL distro is a stored setting with no row of its own:
                # name it where the target is chosen.
                target_note += f" (WSL {linux_build.configured_distro(self._lab_paths())})"
            self.query_one("#row-build-target", KvRow).set_value(target, target_note)
            cost_text = (
                "First build: about 5 min"
                if (self._cost_note or "first build") == "first build"
                else "Recompile: about 5 min"
            )
            self.query_one("#engine-cost", Static).update(cost_text)
        except Exception:  # noqa: BLE001 - the bar never breaks the page
            return

    def _wrong_lane(self, build: catalog.BuildInfo) -> bool:
        """True when the installed binary was built for another card."""
        built = str(build.lane or "").strip()
        card_lane = plan._lane_from_cc(self._host().gpu_cc)
        built_lane = plan._lane_from_cc(built) or "".join(
            char for char in built if char.isdigit()
        )
        if not build.exists or not build.engine_exists or not built_lane or not card_lane:
            return False
        return built_lane != card_lane

    def lane_banner(self, host: plan.Host, build: catalog.BuildInfo) -> str:
        """E02: one visible sentence when the binary lane is not this card."""
        built = str(build.lane or "").strip()
        card_lane = plan._lane_from_cc(host.gpu_cc)
        built_lane = plan._lane_from_cc(built) or "".join(
            char for char in built if char.isdigit()
        )
        if not build.exists or not built_lane or not card_lane:
            return ""
        if built_lane == card_lane:
            return ""
        card = (host.gpu_name or "this card")
        for prefix in ("NVIDIA GeForce ", "NVIDIA "):
            if card.startswith(prefix):
                card = card[len(prefix):]
                break
        return (
            f"Lane mismatch: {card} sm_{card_lane}; binary sm_{built_lane}. "
            "Rebuild for this card."
        )

    def build_state_line(self, build: catalog.BuildInfo) -> tuple[str, bool]:
        """The durable build state and the key that answers it.

        Returns ``(sentence, is_problem)``.  The line is the first thing on
        the page, so it also names the next step when the engine is ready.
        """
        if self._build_state == "failed":
            reason = self._build_failure or "the build did not report a reason"
            return (f"BUILD FAILED: {reason}  -  Enter rebuilds.", True)
        if self._build_state == "running":
            return (
                "BUILDING now; the log is on the Build screen (Esc closes it, "
                "the build keeps running).",
                False,
            )
        if self._build_state == "cancelled":
            return (
                "Build cancelled; the installed engine is unchanged  -  "
                "Enter rebuilds.",
                False,
            )
        if not build.exists and not build.engine_exists:
            return ("Engine not built yet  -  Enter builds for this PC.", False)
        if build.exists and not build.engine_exists:
            return (
                f"Built but not installed: no engine file at "
                f"{build.engine_path}  -  Enter rebuilds; U installs a file.",
                True,
            )
        if self._wrong_lane(build):
            return ("Wrong lane for this card  -  Enter rebuilds for it.", True)
        lane = catalog.lane_text(build.lane).strip()
        version = str(getattr(build, "version", "") or "").strip()
        what = " ".join(part for part in (version, lane) if part) or "the installed engine"
        return (f"Engine ready: {what}  -  S starts the model.", False)

    def _set_build_state_line(self, build: catalog.BuildInfo) -> None:
        try:
            widget = self.query_one("#engine-build-state", Static)
        except Exception:  # noqa: BLE001 - first frame may precede the widget
            return
        text, problem = self.build_state_line(build)
        theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
        prompt = Text("❯ ", style=f"bold {palette.colour(theme, 'accent')}")
        prompt.append(
            text,
            style=palette.colour(theme, "error" if problem else "text"),
        )
        widget.update(prompt)
        widget.set_class(problem, "-bad")
        widget.display = bool(text)
        # The masthead answers "what am I?" in the same breath as the title.
        if "FAILED" in text:
            word = "BUILD FAILED"
        elif "not installed" in text.lower():
            word = "NOT INSTALLED"
        elif "Wrong lane" in text:
            word = "WRONG LANE"
        elif "cancelled" in text.lower():
            word = "CANCELLED"
        elif "ready" in text.lower():
            version = str(getattr(build, "version", "") or "").strip()
            word = f"READY · {version}" if version else "READY"
        elif "Enter builds" in text:
            word = "NO ENGINE"
        else:
            word = "BUILDING"
        self.masthead.set_detail(word)

    def note_build_started(self) -> None:
        """A build just left the UI thread: the page says so until it ends."""
        self._build_state = "running"
        self._build_failure = ""
        self.build_running = True
        self.build_started = time.monotonic()
        self.reload()

    def note_build_ended(self) -> None:
        """The worker is gone, whatever the outcome was."""
        self.build_running = False
        self.build_started = None

    def note_build_failed(self, message: str) -> None:
        """Keep a failure on the page after the toast has faded."""
        self._build_state = "failed"
        self._build_failure = _sentence(message)
        self.build_running = False
        self.build_started = None
        self._finish_build_screen(False, self._build_failure)
        self._set_note(message)
        self.reload()

    def note_build_cancelled(self) -> None:
        """The user stopped the build; the installed engine did not change."""
        self._build_state = "cancelled"
        self._build_failure = ""
        self.build_running = False
        self.build_started = None
        self._finish_build_screen(False, "cancelled", cancelled=True)
        self._set_note("Build cancelled; the installed engine is unchanged.")
        self.reload()

    def cancel_build(self) -> bool:
        """Stop the step that is running now.  True when one was running."""
        if not self.build_running:
            return False
        cancel = getattr(self.runner, "cancel", None)
        if cancel is None:
            return False
        cancel()
        return True

    def _finish_build_screen(
        self, ok: bool, detail: str = "", *, cancelled: bool = False
    ) -> None:
        """Paint the end on whichever Build screen is open now.

        The worker is bound to the screen that started it.  A user who left
        that screen and came back saw a full build stuck at "build pictures"
        with the clock still running, because only the old object was told.
        """
        screen = self._build_screen
        if screen is None or not getattr(screen, "is_mounted", False):
            return
        try:
            screen.progress.finish(ok, detail, cancelled=cancelled)
            screen.building = False
        except Exception:  # noqa: BLE001 - the screen may already be gone
            pass

    def note_build_finished(self) -> None:
        self._build_state = "ready"
        self._build_failure = ""
        self.build_running = False
        self.build_started = None
        self._finish_build_screen(True)
        self.reload()

    def _set_lane_banner(self, host: plan.Host, build: catalog.BuildInfo) -> None:
        try:
            banner = self.query_one("#engine-lane-banner", Static)
        except Exception:  # noqa: BLE001 - first frame may precede the banner
            return
        text = self.lane_banner(host, build)
        banner.update(text)
        banner.display = bool(text)

    def apply_settings(
        self, settings: build_config.BuildSettings, *, reload: bool = True
    ) -> None:
        self.settings = settings
        build_config.save(self._lab_paths(), settings)
        if reload:
            self.reload()

    # --- server ---------------------------------------------------------
    def _server_alive(self) -> bool:
        try:
            return bool(self.server.is_alive())
        except Exception:  # noqa: BLE001 - a probe must never stop the page
            return False

    def _use_page_lab(self) -> None:
        try:
            self.server.update_paths(self._lab_paths())
        except Exception:  # noqa: BLE001 - the service keeps its own lab
            pass

    # --- actions --------------------------------------------------------
    def action_build(self) -> None:
        self._note_task()
        self._ask_build()

    def action_start(self) -> None:
        self._note_task()
        self._ask_start()

    def _note_task(self) -> None:
        note = getattr(self.app, "note_task", None)
        if callable(note):
            note("engine")

    def engine_block(self) -> str:
        """The one sentence when this PC cannot build or run the engine, else empty.

        The engine is CUDA only.  A Mac runs the lab but has no engine, so
        every engine action asks this first instead of failing later.
        """
        _ok, sentence = platform.engine_build(platform.host_os())
        return sentence

    def _engine_refusal(self) -> ActionResult | None:
        """A refused engine action with the one sentence, or None when allowed."""
        sentence = self.engine_block()
        if not sentence:
            return None
        message = _sentence(sentence)
        self._set_note(message)
        return ActionResult(False, message)

    def _refuse_engine_action(self) -> bool:
        return self._engine_refusal() is not None

    def action_update(self) -> None:
        self.ask_update()

    def action_source_build(self) -> None:
        self.ask_source_build()

    def action_versions(self) -> None:
        self.open_versions()

    def action_migrate(self) -> None:
        self.ask_migrate()

    def action_restart(self) -> None:
        self._ask_restart()

    # --- the build choices the rows name (K, G, J, E, P, C, f, v) --------
    def _settings(self) -> build_config.BuildSettings:
        if self.settings is None:
            self.reload()
        return self.settings or build_config.defaults(self._host().cores)

    def _save_choice(self, settings: build_config.BuildSettings, note: str) -> None:
        self.apply_settings(settings)
        self._set_note(note)

    def action_tuned(self) -> None:
        """The old lab's Enter and O: this card, native, and this PC's jobs."""
        current = build.tuned_settings(self._settings(), self._host())
        self.apply_settings(current)
        self._ask_build()

    def action_toolkit(self) -> None:
        """K: cycle auto, then each installed toolkit, as the old lab did."""
        settings = self._settings()
        options = [item.version for item in self._host().toolkits if item.version]
        updated = build_config.next_toolkit(settings, options)
        if updated.toolkit == "auto":
            note = "CUDA toolkit auto: the newest one that can build the arch."
        else:
            note = f"CUDA toolkit {updated.toolkit}."
        if len(options) <= 1 and updated.toolkit != "auto":
            note = (
                f"CUDA toolkit {updated.toolkit}; only auto and {updated.toolkit} "
                f"are installed."
            )
        self._save_choice(updated, note)

    def action_generator(self) -> None:
        """G: cycle auto, Visual Studio, Ninja."""
        settings = self._settings()
        updated = build_config.next_generator(settings)
        resolved = self._plan(updated)
        if resolved.blockers:
            note = resolved.blockers[0]
        elif updated.generator == "auto":
            note = f"Generator auto; it resolves to {resolved.generator}."
        else:
            note = f"Generator {updated.generator}."
        self._save_choice(updated, _sentence(note))

    def _begin_edit(self, label: str, value: str, then) -> None:
        """Edit one value in place: Enter saves, Backspace/Esc cancels."""
        editor = self._editor()
        if editor is None:
            self._ask_value(label, label, value, "Enter accepts. Esc cancels.", then)
            return
        editor.begin(label, value, then, lambda: self._set_note(f"{label} unchanged."))
        editor.owner = self
        self.call_after_refresh(editor.scroll_visible, animate=False)

    def action_jobs(self) -> None:
        """J: the parallel job count."""
        settings = self._settings()
        self._begin_edit("Jobs", str(settings.jobs), self._jobs_answer)

    def _jobs_answer(self, value: str | None) -> None:
        if value is None:
            return
        text = str(value).strip()
        if not text.isdigit() or int(text) < 1:
            self._set_note(_sentence(f"Jobs must be a whole number, not '{text}'"))
            return
        self._save_choice(
            replace(self._settings(), jobs=text), f"Jobs set to {text}."
        )

    def action_extra(self) -> None:
        """E: free CMake arguments; a lone ``-`` clears them."""
        settings = self._settings()
        self._begin_edit("Extra arguments", str(settings.extra), self._extra_answer)

    def _extra_answer(self, value: str | None) -> None:
        if value is None:
            return
        text = "" if str(value).strip() == "-" else str(value).strip()
        self._save_choice(
            replace(self._settings(), extra=text),
            "Extra arguments cleared." if not text else f"Extra arguments: {text}",
        )

    def action_folder(self) -> None:
        """f: the build folder name the plan uses."""
        settings = self._settings()
        self._begin_edit("Build folder", str(settings.dir), self._folder_answer)

    def _folder_answer(self, value: str | None) -> None:
        if value is None:
            return
        text = str(value).strip()
        updated = replace(self._settings(), dir=text)
        problems = build_config.validate(updated, self._validation_host(updated))
        if problems:
            self._set_note(_sentence(problems[0]))
            return
        self._save_choice(updated, f"Build folder {text}.")

    def action_cuda_arch(self) -> None:
        """c and C: the CUDA architecture, as text the plan parses."""
        settings = self._settings()
        self._ask_value(
            "CUDA arch",
            "Values such as 86-real, 89-real or 86;89. auto follows this card.",
            str(settings.arch_text),
            "Enter accepts. Esc cancels.",
            self._arch_answer,
        )

    def _arch_answer(self, value: str | None) -> None:
        if value is None:
            return
        text = str(value).strip()
        if not text:
            self._set_note("A CUDA arch such as 86-real is needed.")
            return
        updated = replace(self._settings(), lanes=tuple(plan.arch_bases(text)))
        problems = build_config.validate(updated, self._validation_host(updated))
        if problems:
            self._set_note(_sentence(problems[0]))
            return
        resolved = self._plan(updated)
        if resolved.blockers:
            self._set_note(_sentence(resolved.blockers[0]))
            return
        self._save_choice(updated, f"CUDA arch {updated.arch_text}.")

    def action_pictures(self) -> None:
        """v: pictures are part of every engine build; nothing to switch."""
        if plan._host_os(self._host()) != "windows":
            self._set_note(
                "The picture encoder is Windows only; the engine builds without it."
            )
            return
        self._set_note(
            "Pictures are always on for an engine build on Windows; "
            "there is no off switch."
        )

    def action_target(self) -> None:
        """Enter cycles the real target choices for this host."""
        settings = self._settings()
        choices = build_config.target_choices(settings, self._host())
        values = [value for _label, value, _note in choices]
        current = build_config.target_value(settings)
        index = values.index(current) if current in values else 0
        value = values[(index + 1) % len(values)]
        label, note = next(
            ((label, note) for label, item, note in choices if item == value),
            (value, ""),
        )
        updated = replace(settings, target=value)
        self._save_choice(updated, f"Build target {label}: {note}.")

    def action_focus_lanes(self) -> None:
        """Enter on gpu opens the lane picker; the list is not printed inline."""
        self.open_lane_picker()

    def _target_picked(self, values: list[str] | None) -> None:
        if values is None:
            return
        value = values[0] if values else "auto"
        updated = replace(self._settings(), target=value)
        self._save_choice(
            updated,
            f"Build target {build_config.target_label(updated, self._host())}.",
        )

    # --- the two pickers (P and I) --------------------------------------
    def _ask_value(self, title, question, value, hint, then) -> None:
        self.app.push_screen(
            AskScreen(title, question, value=str(value), hint=hint), then
        )

    def open_lane_picker(self) -> None:
        rows = []
        for label, lane, note, is_auto in LANE_ROWS:
            if is_auto:
                continue
            bases = plan.arch_bases(lane)
            if bases:
                rows.append((label, str(bases[0]), note))
        selected = [str(lane) for lane in self._settings().lanes]
        self.app.push_screen(
            MultiPick("GPU lanes", rows, selected), self._lanes_picked
        )

    def action_pick_lanes(self) -> None:
        self.open_lane_picker()

    def _lanes_picked(self, values: list[str] | None) -> None:
        if values is None:
            return
        settings = build_config.with_lanes(self._settings(), values)
        self._save_choice(
            settings,
            f"GPU lanes: {settings.arch_text if settings.lanes else 'auto'}.",
        )

    def open_isa_picker(self) -> None:
        rows = []
        selected: list[str] = []
        floor = str(self._settings().floor or "auto")
        picked = [piece.strip().lower() for piece in floor.split(";") if piece.strip()]
        for name, value, _desc, is_auto in ISA_ROWS:
            rows.append((name, value, "native on this CPU" if is_auto else _desc))
            if is_auto and (not picked or "auto" in picked):
                selected.append(value)
            elif not is_auto and value in picked:
                selected.append(value)
        self.app.push_screen(
            MultiPick(
                "CPU instruction set", rows, selected, exclusive=True
            ),
            self._isa_picked,
        )

    def action_pick_cpu(self) -> None:
        self.open_isa_picker()

    def _isa_picked(self, values: list[str] | None) -> None:
        if values is None:
            return
        settings = build_config.with_floors(self._settings(), values)
        self._save_choice(
            settings,
            "CPU floor auto: native for this CPU."
            if settings.floor == "auto"
            else f"CPU floor {settings.floor}.",
        )

    def open_build(self, *, start: bool = False) -> BuildScreen:
        if self._build_screen is not None and self._build_screen.is_mounted:
            return self._build_screen
        screen = BuildScreen(self, start=start)
        self._build_screen = screen
        self.app.push_screen(screen, self._build_screen_closed)
        return screen

    def _build_screen_closed(self, result=None) -> None:
        self._build_screen = None

    def open_versions(self) -> VersionsScreen:
        screen = VersionsScreen(self._lab_paths())
        self._versions_screen = screen
        self.app.push_screen(screen)
        return screen

    # --- start, stop, restart ------------------------------------------
    def _ask_build(self) -> None:
        if self._refuse_engine_action():
            return
        current = self.current_plan
        if current is None:
            self.reload()
            current = self.current_plan
        settings = self.settings
        if current is None or settings is None:
            self._set_note("The build plan is not ready.")
            return
        problems = build_config.validate(settings, self._validation_host(settings))
        if problems:
            self._set_note(_sentence(problems[0]))
            return
        if current.blockers:
            # The blocker is the whole answer: never ask a question the plan
            # cannot honour.
            self._set_note(_sentence("Build blocked: " + current.blockers[0]))
            return
        chosen = build.plan_sentence(current, settings)
        where = f"{self.source_root or 'the engine source'}"
        self._set_note(f"Building {chosen} in {current.build_dir} from {where}.")
        self.open_build(start=True)

    def _ask_start(self) -> None:
        if self._refuse_engine_action():
            return
        body = (
            "Build the tokenizer pack if it is missing, then start "
            "serve/server.py --engine hyper on this engine? "
            "The model loads at context 131072."
        )
        self.app.push_screen(
            Dialog("Start the model?", body, confirm="Start", cancel="Cancel"),
            self._start_answer,
        )

    def _start_answer(self, answer: bool | None) -> None:
        if not answer:
            return
        result = self.start(confirm=True, background=True)
        if not result.ok:
            self._set_note(_sentence(result.message))

    def _ask_restart(self) -> None:
        if not self._server_alive():
            self._set_note("No model is running; start one from the Server page.")
            return
        model = self.server.model_name or "the running model"
        self.app.push_screen(
            Dialog(
                "Restart the model?",
                f"Stop {model}, wait for the port, then start the same run "
                f"config again on the installed engine?",
                confirm="Restart",
                cancel="Cancel",
            ),
            self._restart_answer,
        )

    def _restart_answer(self, answer: bool | None) -> None:
        if not answer:
            return
        # Stop, the port wait and start are blocking: run them off the UI
        # thread so the page keeps painting while the model restarts.
        self._set_note("restarting the model ...")
        try:
            self.run_worker(
                self._restart_work,
                thread=True,
                exclusive=True,
                name="engine-restart",
            )
        except Exception:  # noqa: BLE001 - no running app: do it here
            self._restart_now()

    def _restart_work(self) -> None:
        try:
            result = self.restart(confirm=True)
        except Exception as exc:  # noqa: BLE001 - report, never raise into a key
            self._ui(self._set_note, _sentence(f"the restart failed: {exc}"))
            return
        if not result.ok:
            self._ui(self._set_note, _sentence(result.message))

    def _restart_now(self) -> None:
        result = self.restart(confirm=True)
        if not result.ok:
            self._set_note(_sentence(result.message))

    def build(self, confirm: bool = False, background: bool = False) -> ActionResult:
        refused = self._engine_refusal()
        if refused is not None:
            return refused
        if not confirm:
            return ActionResult(False, "Build was not started; it needs confirmation.")
        if self.current_plan is None:
            self.reload()
        current = self.current_plan
        assert current is not None
        if self.settings is not None and not str(self.settings.jobs).strip().isdigit():
            return ActionResult(False, _sentence("Jobs must be a whole number"))
        if current.blockers:
            return ActionResult(
                False, _sentence("Build blocked: " + current.blockers[0])
            )
        if background:
            self._set_note(
                f"Build started: {build.plan_sentence(current, self.settings)}."
            )
            self.run_worker(self._build_job, thread=True, exclusive=True, name="build")
            return ActionResult(True, "Build started.", data=current)
        return self._build_job()

    def start(self, confirm: bool = False, background: bool = False) -> ActionResult:
        """Start the product: tokenizer stage, then serve/server.py.

        ``background`` runs that path on a worker so the page keeps painting.
        """
        refused = self._engine_refusal()
        if refused is not None:
            return refused
        if not confirm:
            return ActionResult(False, "Start needs confirmation.")
        if not background:
            return self._start_now()
        # The tokenizer stage is a real subprocess: run it off the UI thread.
        self._set_note("starting the model ...")
        try:
            self.run_worker(
                self._start_work, thread=True, exclusive=True, name="engine-start"
            )
        except Exception:  # noqa: BLE001 - no running app: do it here
            return self._start_now()
        return ActionResult(True, "starting the model ...")

    def _start_now(self) -> ActionResult:
        self._use_page_lab()
        if self._server_alive():
            message = "a server is already running; stop it first"
            self._set_note(_sentence(message))
            return ActionResult(False, message)
        result = self.server.start(on_line=self._log_line)
        if result.ok:
            self._set_note(result.message)
            self._ui(self.reload)
        else:
            self._set_note(_sentence(result.message))
        return result

    def _start_work(self) -> None:
        try:
            self._start_now()
        except Exception as exc:  # noqa: BLE001 - report, never raise into a key
            self._ui(self._set_note, _sentence(f"the start failed: {exc}"))

    def stop(self) -> ActionResult:
        if not self._server_alive():
            self._set_note("No model is running.")
            return ActionResult(False, "No model is running.")
        result = self.server.stop()
        self._set_note(result.message if result.ok else _sentence(result.message))
        self.reload()
        return result

    def restart(self, confirm: bool = False) -> ActionResult:
        """Stop the tree, wait for the port, start the same run config again."""
        if not confirm:
            return ActionResult(False, "Restart needs confirmation.")
        if not self._server_alive():
            return ActionResult(False, "No model is running; start one first.")
        model_id = self.server.running_model_id()
        model = self.server.select_model(model_id) if model_id else self.server.select_model()
        if model is None:
            return ActionResult(
                False,
                "the running server is not in the model list; stop it, then start it again",
            )
        port = self.server.port
        stopped = self.server.stop()
        if not stopped.ok:
            return stopped
        if not self._wait_for_port(port):
            return ActionResult(
                False,
                _sentence(f"port {port} is still open; the model did not restart"),
            )
        result = self.server.start(model, on_line=self._log_line)
        self._ui(
            self._set_note,
            result.message if result.ok else _sentence(result.message),
        )
        self._ui(self.reload)
        return result

    def _wait_for_port(self, port: int) -> bool:
        if self.port_waiter is not None:
            return bool(self.port_waiter(port))
        deadline = time.monotonic() + RESTART_PORT_WAIT_S
        while time.monotonic() < deadline:
            if not port_is_open(port):
                return True
            time.sleep(0.1)
        return not port_is_open(port)

    # --- engine update --------------------------------------------------
    def ask_update(self) -> None:
        if self._refuse_engine_action():
            return
        self.app.push_screen(
            AskScreen(
                "Update the engine",
                "Paste an engine file, a source folder or a .zip.",
                hint=(
                    "Drag a path here (the terminal pastes the file's path) or "
                    "type it. A code zip installs a ready engine at once, or "
                    "replaces the source in place and rebuilds. Enter accepts. "
                    "Esc cancels."
                ),
            ),
            self._update_answer,
        )

    def _update_answer(self, value: str | None) -> None:
        if value:
            self.update_from(value)

    def resolve_update(
        self, path: str | Path
    ) -> tuple[str, Path | None, str, str]:
        """Find what the path holds: file, source tree, zip or none."""
        lab = self._lab_paths()
        text = _clean_path(str(path))
        if not text:
            return "none", None, "", "no engine path was given"
        source = Path(text).expanduser()
        if not source.exists():
            return "none", None, "", f"that path does not exist: {source}"
        origin = source
        if source.is_file() and source.suffix.lower() == ".zip":
            extracted, reason = engines.extract_zip(lab, source)
            if extracted is None:
                return "none", None, "", reason
            kind, target, note = engines.find_target(extracted)
            return kind, target, source.name, note
        kind, target, note = engines.find_target(source)
        return kind, target, origin.name, note

    # --- source intake --------------------------------------------------
    def running_version(self) -> str:
        """The version of the engine on disk, as the build record knows it."""
        info = self._build_info
        if info is None:
            info = catalog.load_build(self._lab_paths())
            self._build_info = info
        return str(getattr(info, "version", "") or "").strip()

    def source_target(self) -> Path:
        """A fresh folder under the lab's update area.  Nothing is created."""
        base = Path(self._lab_paths().lab_home) / "updates"
        stamp = time.strftime("%Y%m%d-%H%M%S")
        target = base / stamp
        counter = 2
        while target.exists():
            target = base / f"{stamp}-{counter}"
            counter += 1
        return target

    def source_facts(self, info: update_source.SourceInfo) -> str:
        """What the service found, in the one line the screen can show."""
        version = info.version or "unknown"
        kind = info.kind or "unknown"
        return (
            f"Source {kind}: version {version}, {info.files} files, "
            f"{_size_text(info.bytes)}."
        )

    def intake_source(self, path: str | Path) -> ActionResult:
        """Inspect, then ask; write nothing until the user answers yes.

        A file dragged into the terminal arrives as pasted text in the
        AskScreen input, so the path here is always the one that was pasted.
        """
        text = _clean_path(str(path))
        if not text:
            message = "no source path was given"
            self._set_note(message)
            return ActionResult(False, message)
        info = update_source.inspect(text)
        facts = self.source_facts(info)
        if not info.usable:
            message = info.reason or "the source cannot be used"
            self._set_note(f"{facts} {message}")
            return ActionResult(False, message, data=info)
        try:
            plan = update_source.plan_update(self.running_version(), info.path)
        except update_source.SourceError as exc:
            message = str(exc)
            self._set_note(f"{facts} {message}")
            return ActionResult(False, message, data=info)
        self._pending_source = (info.path, plan)
        body = f"{facts} {plan.label}"
        self._set_note(body)
        try:
            self.app.push_screen(
                Dialog(
                    "Build a new engine?",
                    body,
                    confirm="Build",
                    cancel="Cancel",
                ),
                self._source_confirm_answer,
            )
        except Exception:  # noqa: BLE001 - no screen in a headless call
            return ActionResult(True, body, data=plan)
        return ActionResult(True, body, data=plan)

    def _source_confirm_answer(self, answer: bool | None) -> None:
        pending = getattr(self, "_pending_source", None)
        self._pending_source = None
        if not answer or pending is None:
            self._set_note("No source was built; nothing was written.")
            return
        source, _plan = pending
        self.build_source(source)

    def build_source(self, source: str | Path) -> ActionResult:
        """Unpack into a fresh lab folder, then use the page's source build.

        ``prepare_source_build`` is the one entry point a source build has;
        this hands it the root the service resolved and changes nothing about
        how the build is started.
        """
        target = self.source_target()
        try:
            root = update_source.extract(source, target)
        except update_source.SourceError as exc:
            message = str(exc)
            self._set_note(message)
            return ActionResult(False, message)
        return self.prepare_source_build(root)

    def update_from(self, path: str | Path) -> ActionResult:
        """Inspect the path, then ask before anything is written or built."""
        refused = self._engine_refusal()
        if refused is not None:
            return refused
        if self._server_alive():
            message = "the engine is running; stop the server before an update"
            self._set_note(message)
            return ActionResult(False, _sentence(message))
        text = _clean_path(str(path))
        candidate = Path(text).expanduser() if text else None
        if (
            candidate is not None
            and candidate.is_file()
            and candidate.suffix.lower() == ".zip"
        ):
            return self.import_update(candidate)
        info = update_source.inspect(text) if text else None
        if info is not None and info.usable:
            return self.intake_source(text)
        kind, target, label, note = self.resolve_update(path)
        if kind == "source" and target is not None:
            # The service decides a source, not the older finder: it reads the
            # version and refuses a tree it cannot build.
            return self.intake_source(target)
        if kind != "file" or target is None:
            if info is not None and info.reason:
                message = info.reason
            else:
                message = _sentence(
                    note or "that path holds no engine file or source tree"
                )
            self._set_note(message)
            return ActionResult(False, message, data=info)
        identity = engines.file_identity(target)
        where = f" from {label}" if label and label != target.name else ""
        body = (
            f"Install {target.name} ({identity['size'] / (1024 * 1024):.1f} MB, "
            f"sha {identity['short'] or 'unreadable'}){where} over "
            f"{self._lab_paths().engine_file}? The present engine is saved to "
            f"backup first; models, settings and packs stay."
        )
        if note:
            body = f"{body} {note}"
        self._pending_install = target
        try:
            self.app.push_screen(
                Dialog("Install this engine?", body, confirm="Install", cancel="Cancel"),
                self._install_answer,
            )
        except Exception:  # noqa: BLE001 - no screen in a headless call
            return ActionResult(False, "the install needs a confirm", data=target)
        return ActionResult(True, "the install needs a confirm", data=target)

    def import_update(self, archive: str | Path) -> ActionResult:
        """A code zip: a ready engine installs at once, source is replaced then built.

        The shape is decided by :mod:`hyperlab.services.zip_update`: an engine
        inside the zip goes through the existing install entry and nothing is
        compiled; a source zip overwrites the code paths in place and then runs
        the page's own build, so a configured folder takes the incremental path.
        """
        refused = self._engine_refusal()
        if refused is not None:
            return refused
        if self._server_alive():
            message = "the engine is running; stop the server before an update"
            self._set_note(message)
            return ActionResult(False, _sentence(message))
        plan_row = zip_update.inspect(archive)
        if not plan_row.ok:
            message = _sentence(plan_row.reason)
            self._set_note(message)
            return ActionResult(False, message)
        lab = self._lab_paths()
        if plan_row.kind == "engine":
            target, reason = zip_update.extract_engine(lab, archive, plan_row)
            if target is None:
                message = _sentence(reason)
                self._set_note(message)
                return ActionResult(False, message)
            self._set_note(f"the zip holds {plan_row.label}; installing it, no build.")
            return self.install(target, confirm=True)
        written, reason = zip_update.apply_source(lab, archive, plan_row)
        return self._finish_source_update(written, reason)

    def _finish_source_update(self, written: int, reason: str) -> ActionResult:
        """After an in-place source update: refresh, then the one build path."""
        if written <= 0:
            message = _sentence(reason or "the update held no code files for this lab")
            self._set_note(message)
            return ActionResult(False, message)
        # An in-place update builds this repository, never a folder picked by
        # an earlier "build from folder" action.
        self.source_root = None
        self.reload()
        built = self.build(confirm=True, background=True)
        if not built.ok:
            return built
        return ActionResult(
            True,
            f"replaced {written} code file(s) in place; the incremental rebuild started",
            data=built.data,
        )

    def action_build_folder(self) -> None:
        self.ask_build_folder()

    def ask_build_folder(self) -> None:
        """h: pick a source folder and build it where it sits, out of tree."""
        if self._refuse_engine_action():
            return
        self.app.push_screen(
            AskScreen(
                "Build from a folder",
                "Paste a source folder anywhere: it is built in its own "
                "build-hyper folder and the current code tree is untouched.",
                hint="Enter accepts. Esc cancels.",
            ),
            self._build_folder_answer,
        )

    def _build_folder_answer(self, value: str | None) -> None:
        if value:
            self.build_from_folder(value)

    def build_from_folder(self, path: str | Path) -> ActionResult:
        """A folder update: a ready engine installs, source builds in its own tree."""
        refused = self._engine_refusal()
        if refused is not None:
            return refused
        folder = Path(_clean_path(str(path))).expanduser()
        plan_row = zip_update.inspect_folder(folder)
        if not plan_row.ok:
            message = _sentence(plan_row.reason)
            self._set_note(message)
            return ActionResult(False, message)
        if plan_row.kind == "engine":
            target, reason = zip_update.engine_in(folder, plan_row)
            if target is None:
                message = _sentence(reason)
                self._set_note(message)
                return ActionResult(False, message)
            self._set_note(f"the folder holds {plan_row.label}; installing it, no build.")
            return self.install(target, confirm=True)
        applied = self.prepare_source_build(folder)
        if not applied.ok:
            return applied
        built = self.build(confirm=True, background=True)
        if not built.ok:
            return built
        return ActionResult(
            True,
            f"building from {folder} in {folder.name}/build-hyper; the present "
            "engine is saved first",
            data=built.data,
        )

    def action_update_folder(self) -> None:
        self.ask_update_folder()

    def ask_update_folder(self) -> None:
        """H: replace the current code from a folder, then rebuild incrementally."""
        if self._refuse_engine_action():
            return
        self.app.push_screen(
            AskScreen(
                "Update the code from a folder",
                "Paste the folder holding the new code. The code directories "
                "are replaced in place, preferences stay, and the engine rebuilds.",
                hint="Enter accepts. Esc cancels.",
            ),
            self._update_folder_answer,
        )

    def _update_folder_answer(self, value: str | None) -> None:
        if value:
            self.update_from_folder(value)

    def update_from_folder(self, path: str | Path) -> ActionResult:
        """Replace this repository's code paths from a folder, then rebuild."""
        refused = self._engine_refusal()
        if refused is not None:
            return refused
        if self._server_alive():
            message = "the engine is running; stop the server before an update"
            self._set_note(message)
            return ActionResult(False, _sentence(message))
        folder = Path(_clean_path(str(path))).expanduser()
        if not (
            (folder / "CMakeLists.txt").is_file()
            or (folder / "launcher").is_dir()
        ):
            message = _sentence(
                f"{folder} is not a HyperStrata code update: it has no "
                "CMakeLists.txt or launcher/ at its root"
            )
            self._set_note(message)
            return ActionResult(False, message)
        written, reason = zip_update.apply_source_folder(self._lab_paths(), folder)
        return self._finish_source_update(written, reason)

    def _install_answer(self, answer: bool | None) -> None:
        if not answer:
            return
        target = getattr(self, "_pending_install", None)
        if target is not None:
            self.install(target, confirm=True)

    def install(self, source: str | Path, confirm: bool = False) -> ActionResult:
        if not confirm:
            return ActionResult(False, "Install needs a confirm.")
        if self._server_alive():
            return ActionResult(False, "the engine is running; stop the server first")
        ok, message, backup = engines.install_engine(self._lab_paths(), source)
        if ok:
            # The engine resolves its own lane at load.  Say the lab's verdict
            # beside the install, so a bundle picked by hand for the wrong
            # toolkit family is named now, not at the first start.
            host = self._host()
            note = bundle.install_note(
                host.gpu_cc, plan._host_os(host), Path(str(source)).name
            )
            if note:
                message = f"{message}; {note}"
        self._set_note(message if ok else _sentence(message))
        if ok:
            self.reload()
        return ActionResult(ok, message, data=backup)

    # --- restore --------------------------------------------------------
    def restore(self, index: int = 1, confirm: bool = False) -> ActionResult:
        rows = engines.backup_rows(self._lab_paths())
        if not rows:
            return ActionResult(False, "there is no engine backup to restore")
        if index < 1 or index > len(rows):
            return ActionResult(
                False, f"backup {index} does not exist; {len(rows)} are saved"
            )
        row = rows[index - 1]
        if not confirm:
            body = (
                f"Restore backup {index}: {row['name']}, built "
                f"{str(row.get('built') or 'date unknown')[:16]}, "
                f"{int(row.get('size') or 0) / (1024 * 1024):.0f} MB, "
                f"version {row.get('version') or 'unknown'}"
                f"{' (this is the active engine)' if row.get('active') else ''}? "
                f"The present engine is saved first."
            )
            try:
                self.app.push_screen(
                    Dialog("Restore this engine?", body, confirm="Restore", cancel="Cancel"),
                    lambda answer: self.restore(index, confirm=True) if answer else None,
                )
            except Exception:  # noqa: BLE001 - no screen in a headless call
                return ActionResult(False, "the restore needs a confirm")
            return ActionResult(False, "the restore needs a confirm")
        if self._server_alive():
            return ActionResult(False, "the engine is running; stop the server first")
        ok, message, _path = engines.restore_backup(self._lab_paths(), index)
        self._set_note(message if ok else _sentence(message))
        if ok:
            self.reload()
        return ActionResult(ok, message)

    # --- source folder and migrate --------------------------------------
    def ask_source_build(self) -> None:
        self.app.push_screen(
            AskScreen(
                "Build from a source folder",
                "Paste the engine source folder. It needs CMakeLists.txt and src.",
                hint="Enter accepts. Esc cancels.",
            ),
            self._source_answer,
        )

    def _source_answer(self, value: str | None) -> None:
        if value:
            self.prepare_source_build(value)

    def prepare_source_build(self, path: str | Path) -> ActionResult:
        folder = Path(_clean_path(str(path))).expanduser()
        if not folder.is_dir():
            message = f"that folder does not exist: {folder}"
            self._set_note(_sentence(message))
            return ActionResult(False, _sentence(message))
        if not (folder / "CMakeLists.txt").is_file():
            message = f"{folder} has no CMakeLists.txt: pick an engine source"
            self._set_note(_sentence(message))
            return ActionResult(False, _sentence(message))
        if not (folder / "src").is_dir():
            message = f"{folder} has no src tree: pick the engine source root"
            self._set_note(_sentence(message))
            return ActionResult(False, _sentence(message))
        self.source_root = folder.resolve()
        self.reload()
        opens_screen = self.source_root == Path(self._lab_paths().dev_root).resolve()
        if opens_screen:
            self.open_build()
        self._set_note(
            f"Source folder {folder.name} applied; B builds it and the present "
            f"engine is saved first."
        )
        return ActionResult(True, f"source folder {folder.name} applied", data=folder)

    def ask_migrate(self) -> None:
        if self._refuse_engine_action():
            return
        self.app.push_screen(
            AskScreen(
                "Migrate an old lab",
                "Paste the old lab folder that holds models.json or packs.",
                hint="Enter accepts. Esc cancels.",
            ),
            self._migrate_answer,
        )

    def _migrate_answer(self, value: str | None) -> None:
        if value:
            self.migrate_from(value)

    def migrate_from(self, path: str | Path) -> ActionResult:
        refused = self._engine_refusal()
        if refused is not None:
            return refused
        old = find_old_lab(_clean_path(str(path)))
        if old is None:
            message = "no models.json or packs found in that folder"
            self._set_note(_sentence(message))
            return ActionResult(False, _sentence(message))
        current = plan_migration(old, self._lab_paths())
        self.app.push_screen(MigrateScreen(current, self._lab_paths()))
        message = (
            f"{len(current['copy'])} file(s) to copy, "
            f"{len(current['skip'])} to skip from {old}"
        )
        self._set_note(message)
        return ActionResult(True, message, data=current)

    # --- lab folder -----------------------------------------------------
    def open_lab_folder(self) -> ActionResult:
        folder = self._lab_paths().lab_home
        try:
            opened = bool(self.folder_opener(folder))
        except Exception:  # noqa: BLE001 - the folder manager is not fatal
            opened = False
        if not opened:
            return ActionResult(False, _sentence("the lab folder did not open"))
        self._set_note(f"Opened {folder}")
        return ActionResult(True, f"opened {folder}", data=folder)

    # --- the build itself ----------------------------------------------
    def _build_linux(self, current: plan.Plan, lab) -> ActionResult:
        """The Linux target: a real toolchain inside WSL, then a copy back."""
        distro = linux_build.configured_distro(lab)
        result = linux_build.LinuxBuilder(
            lab,
            self.settings,
            current,
            distro=distro,
            log=self._log_line,
        ).run_build()
        if not result.ok:
            message = _sentence(result.message)
            self._ui(self._finish_failed, message)
            return ActionResult(False, message)
        build_config.save(lab, self.settings)
        message = (
            f"Build finished: {build.plan_sentence(current, self.settings)} "
            f"({linux_build.UI_WORD}); copied "
            f"{build.shown_path(result.artifact, lab)}."
        )
        self._ui(self._finish_ok, _sentence(message))
        return ActionResult(True, message, data=current)

    def _build_job(self) -> ActionResult:
        current = self.current_plan
        if current is None:
            return ActionResult(False, "The build plan is not ready.")
        lab = self._lab_paths()
        if self.settings is None:
            self.settings = build_config.load(lab, self._host().cores)
        self._clear_log()
        if (
            build_config.resolved_target(self.settings, self._host()) == "linux"
            and plan._host_os(self._host()) == "windows"
        ):
            return self._build_linux(current, lab)
        try:
            for part in (current.bundle or (current,)):
                # The exact argv lives in the build log: the page no longer
                # prints a command dump, and this is where a build is read.
                self._log_line("[configure] " + _command_text(part.command))
                code = self.runner.run(
                    part.command,
                    self._log_line,
                    cwd=str(lab.dev_root),
                    env=self._env(),
                )
                if code != 0:
                    return self._build_failed("Configure", code)
                self._log_line("Configure finished with exit code 0.")
                self._log_line("[build] " + _command_text(part.build))
                code = self.runner.run(
                    part.build,
                    self._log_line,
                    cwd=str(lab.dev_root),
                    env=self._env(),
                )
                if code != 0:
                    return self._build_failed("Build", code)
                self._log_line("Build finished with exit code 0.")
            install = (
                build.install_bundle(lab, current, self._log_line)
                if current.bundle
                else build.install_built_engine(lab, current, self._log_line)
            )
            if not install.ok:
                message = _sentence(install.message)
                self._ui(self._finish_failed, message)
                return ActionResult(False, message)
            build_config.record_success(lab, self.settings, current)
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            message = _sentence(f"The build could not run: {exc}")
            self._ui(self._finish_failed, message)
            return ActionResult(False, message)
        message = (
            f"Build finished: {build.plan_sentence(current, self.settings)}; "
            f"installed {build.shown_path(install.path, lab)}."
            if install.found
            else _sentence(install.message)
        )
        self._ui(self._finish_ok, _sentence(message))
        return ActionResult(True, message, data=current)

    def _build_failed(self, stage: str, code: int) -> ActionResult:
        message = _sentence(f"{stage} failed with exit code {code}")
        self._ui(self._finish_failed, message)
        return ActionResult(False, message, data=code)

    def _finish_ok(self, message: str) -> None:
        self.reload()
        self._set_note(message)

    def _finish_failed(self, message: str) -> None:
        self.note_build_failed(message)

    @staticmethod
    def _env() -> dict[str, str]:
        env = dict(os.environ)
        env.pop("CL", None)
        return env

    # --- small UI bridges ----------------------------------------------
    def _page_log(self) -> BuildLogPanel:
        return self.query_one(BuildLogPanel)

    def _append_log(self, line: str) -> None:
        self.build_lines.append(line)
        if len(self.build_lines) > 500:
            self.build_lines = self.build_lines[-500:]
        try:
            self._page_log().append(line)
        except Exception:  # noqa: BLE001 - page may not be mounted yet
            pass
        if self._build_screen is not None and self._build_screen.is_mounted:
            self._build_screen.append_log(line)

    def _clear_log_now(self) -> None:
        self.build_lines.clear()
        try:
            self._page_log().clear()
        except Exception:  # noqa: BLE001
            pass
        if self._build_screen is not None and self._build_screen.is_mounted:
            self._build_screen.clear_log()

    def _log_line(self, line: str) -> None:
        self._ui(self._append_log, line)

    def _clear_log(self) -> None:
        self._ui(self._clear_log_now)

    def _apply_note(self, text: str) -> None:
        self.last_message = text
        try:
            show = getattr(self.app, "show_toast", None)
        except Exception:  # noqa: BLE001 - a page outside a mounted app
            show = None
        if callable(show):
            try:
                show(text)
            except Exception:  # noqa: BLE001 - a toast never stops a note
                pass

    def _set_note(self, text: str) -> None:
        self._ui(self._apply_note, text)

    def _sync_chip(self) -> None:
        try:
            update = getattr(self.app, "_update_chip", None)
        except Exception:  # noqa: BLE001 - the page may not be mounted yet
            return
        if callable(update):
            update()

    def _ui(self, func, *args) -> None:
        """Call a widget method on the UI thread, from either thread."""
        if threading.current_thread() is threading.main_thread():
            func(*args)
        else:
            self.app.call_from_thread(func, *args)


__all__ = ["EnginePage", "open_folder"]
