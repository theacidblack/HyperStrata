"""The build choices, read-only, for the Build screen.

Editing lives on the Engine page, in one place: this panel only repeats what
will be built, with real values, so the build screen never shows a second,
half-filled copy of the same form.  One source of truth, two views.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.message import Message
from textual.widgets import Static

from hyperlab import plan
from hyperlab.components import KvRow, Panel
from hyperlab.services import build_config

ROWS = (
    ("lanes", "build-lanes"),
    ("toolkit", "build-toolkit"),
    ("floor", "build-floor"),
    ("generator", "build-generator"),
    ("pascal", "build-sm60"),
    ("pictures", "build-vision"),
    ("folder", "build-dir"),
    ("jobs", "build-jobs"),
    ("extra", "build-extra"),
    ("resolves", "build-generator-note"),
)


class BuildSettingsPanel(Panel):
    """What this build will use, named with its real values."""

    class Changed(Message):
        """Kept for callers that used the old form; no value is edited here."""

        def __init__(self, settings: build_config.BuildSettings) -> None:
            self.settings = settings
            super().__init__()

    def __init__(self) -> None:
        super().__init__(
            "Build settings",
            "What this build uses. Edit them on the Engine page; this list follows.",
        )
        self.settings = build_config.BuildSettings()
        self.host: plan.Host | None = None
        self.plan: plan.Plan | None = None

    def compose(self) -> ComposeResult:
        yield from self.header()
        for label, row_id in ROWS:
            yield KvRow(label, "--", value_id=row_id)
        yield Static("", id="build-settings-note", classes="caption")

    def set_settings(
        self,
        settings: build_config.BuildSettings,
        host: plan.Host,
        current: plan.Plan | None = None,
    ) -> None:
        self.settings = settings
        self.host = host
        if current is not None:
            self.plan = current
        self.reload()

    def set_plan(self, current: plan.Plan) -> None:
        self.plan = current
        self.reload()

    def reload(self) -> None:
        settings = self.settings
        host = self.host
        if host is None:
            return
        lanes = ", ".join(str(lane) for lane in settings.lanes) or "auto"
        floor_value, floor_note = build_config.floor_display(settings, host)
        os_name = plan._host_os(host)
        values = {
            "build-lanes": lanes,
            "build-toolkit": settings.toolkit or "auto",
            "build-floor": (
                f"auto ({floor_value})" if settings.floor == "auto" else floor_value
            ),
            "build-generator": settings.generator or "auto",
            "build-sm60": settings.sm60 or "auto",
            "build-vision": "on" if os_name == "windows" else "Windows only",
            "build-dir": settings.dir or "build-hyper",
            "build-jobs": settings.jobs or "auto",
            "build-extra": settings.extra or "(none)",
            "build-generator-note": (
                f"Resolves to {self.plan.generator}." if self.plan is not None else "--"
            ),
        }
        for row_id, value in values.items():
            try:
                self.query_one(f"#{row_id}", Static).update(value)
            except Exception:  # noqa: BLE001 - first frame before mount
                continue
        note = floor_note
        messages = build_config.validate(settings, host)
        if messages:
            note = messages[0]
        # A plan that cannot start says why here first: the read-only summary
        # must not look ready while the build is blocked.
        blockers = list(getattr(self.plan, "blockers", ()) or ())
        if blockers:
            note = f"blocked: {blockers[0]}"
        try:
            self.query_one("#build-settings-note", Static).update(note)
        except Exception:  # noqa: BLE001 - first frame before mount
            pass


__all__ = ["BuildSettingsPanel"]
