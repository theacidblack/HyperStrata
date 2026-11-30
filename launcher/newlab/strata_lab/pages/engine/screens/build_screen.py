"""Build setup screen: settings, exact commands and the live build log.

The Engine page stays small.  Everything that needs room lives here, inside a
vertical scroll, so the page never overflows the terminal.
"""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Static

from ..panels.build_log.panel import BuildLogPanel
from ..panels.build_settings.panel import BuildSettingsPanel
from ..panels.commands.panel import CommandsPanel


class BuildScreen(Screen[None]):
    DEFAULT_CSS = """
    BuildScreen {
        background: $surface;
        color: $on-surface;
    }
    BuildScreen #build-screen-body {
        height: 1fr;
        padding: 0 $space-2;
    }
    BuildScreen .page-head {
        height: 1;
        margin: 0 $space-2 $space-1 $space-2;
    }
    """

    BINDINGS = [
        Binding("escape", "close", "Close"),
        Binding("b", "build", "Build"),
    ]

    def __init__(self, page: Any) -> None:
        super().__init__()
        self.page = page
        self.settings_panel = BuildSettingsPanel()
        self.commands_panel = CommandsPanel()
        self.log_panel = BuildLogPanel("build-log-screen")

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Build", classes="title")
            yield Static(
                "Settings, commands and log. Esc closes.", classes="subtitle"
            )
        with VerticalScroll(id="build-screen-body"):
            yield self.settings_panel
            yield self.commands_panel
            yield self.log_panel

    def on_mount(self) -> None:
        self.refresh_from_page()
        for line in self.page.build_lines:
            self.log_panel.append(line)

    def refresh_from_page(self) -> None:
        settings = self.page.settings
        host = self.page.host
        current = self.page.current_plan
        if settings is not None and host is not None:
            self.settings_panel.set_settings(settings, host)
        if current is not None:
            self.commands_panel.set_plan(current)

    def append_log(self, line: str) -> None:
        self.log_panel.append(line)

    def clear_log(self) -> None:
        self.log_panel.clear()

    def on_build_settings_panel_changed(
        self, message: BuildSettingsPanel.Changed
    ) -> None:
        self.page.apply_settings(message.settings)
        self.refresh_from_page()

    def action_build(self) -> None:
        self.page.action_build()

    def action_close(self) -> None:
        self.dismiss(None)


__all__ = ["BuildScreen"]
