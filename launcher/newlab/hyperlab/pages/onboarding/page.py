"""The first-run screen (X02): three steps, one key each, shown once."""

from __future__ import annotations

import json
from pathlib import Path

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import Screen
from textual.widgets import Static

from hyperlab import brand, catalog
from .steps import OnboardStep, onboard_steps

MARKER_NAME = "onboarded.json"
_DIGITS = tuple(str(number) for number in range(1, 10))
_NEXT = ("tab", "d", "right")
_PREVIOUS = ("shift+tab", "a", "left")


def marker_path(lab: catalog.LabPaths | None = None) -> Path:
    lab = lab or catalog.paths()
    return Path(lab.lab_home) / MARKER_NAME


def seen(lab: catalog.LabPaths | None = None) -> bool:
    return marker_path(lab).is_file()


def mark_seen(lab: catalog.LabPaths | None = None) -> bool:
    path = marker_path(lab)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"shown": True}) + "\n", encoding="utf-8")
        return True
    except OSError:
        return False


def ready_model_count(lab: catalog.LabPaths | None = None) -> int:
    lab = lab or catalog.paths()
    try:
        from ..services import models as model_service

        loaded = model_service.load_rows(lab)
        return sum(
            1 for row in loaded.rows if model_service.model_state(row).word == "ready"
        )
    except Exception:  # noqa: BLE001 - a missing catalog means no ready model
        return 0


def should_show(lab: catalog.LabPaths | None = None) -> bool:
    """Once, and only while no model is ready."""
    lab = lab or catalog.paths()
    if seen(lab):
        return False
    return ready_model_count(lab) == 0


class OnboardingScreen(Screen[None]):
    """A checklist that never blocks the tab bar."""

    SCREEN_KEY = "onboarding"
    DEFAULT_CSS = """
    OnboardingScreen {
        background: transparent;
        padding: $space-3;
    }
    OnboardingScreen .onboard-box {
        width: 1fr;
        height: auto;
        max-height: 100%;
        padding: $space-2 $space-3;
        /* A card over the live page needs its own fill, or its text collides
           with the page underneath. */
        background: $surface-container-high;
    }
    OnboardingScreen .onboard-title {
        height: 1;
        color: $on-surface;
        text-style: bold;
    }
    OnboardingScreen .onboard-subtitle {
        height: 1;
        color: $on-surface-variant;
    }
    OnboardingScreen .onboard-step {
        height: 1;
        color: $on-surface;
    }
    OnboardingScreen .onboard-note {
        height: 1;
        color: $on-surface-variant;
    }
    """

    def __init__(
        self,
        lab: catalog.LabPaths | None = None,
        steps: list[OnboardStep] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.lab = lab or catalog.paths()
        self.steps = steps if steps is not None else onboard_steps(self.lab)

    # --- view -----------------------------------------------------------
    @property
    def title_text(self) -> str:
        return f"Welcome to {brand.FAMILY}"

    @property
    def keys_text(self) -> str:
        """The keys that really work here, named in one plain line."""
        return (
            "Keys: 1-9 open a tab   e engine   o setup   B build now   "
            "t Python   esc close"
        )

    @property
    def first_action_text(self) -> str:
        """The one thing to do first, not a list of keys."""
        for step in self.steps:
            if not step.done:
                return f"Start here: press {step.fix_key} to {step.fix}."
        if ready_model_count(self.lab) == 0:
            # Setup is complete but nothing can run yet.  Do not claim ready
            # and do not promise a reason: point at the list and the folder key.
            return (
                "Setup is done, but no model can run yet: press 2 to check the "
                "list, or press o to open Setup and add a folder."
            )
        return "A model is ready: press 2 to open Models, then run it from Launchers."

    def compose(self) -> ComposeResult:
        with Vertical(classes="onboard-box"):
            yield Static(self.title_text, classes="onboard-title")
            for step in self.steps:
                yield Static("", id=f"onboard-{step.key}", classes="onboard-step")
            # The steps already say what is done; one first act, then the keys
            # that really work here.  No sentence claims a check per start.
            yield Static(self.first_action_text, classes="onboard-note")
            yield Static(self.keys_text, id="onboard-keys", classes="onboard-note")

    def on_mount(self) -> None:
        self._shell = self.app
        mark_seen(self.lab)
        self.paint()

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        self.paint()

    def width(self) -> int:
        try:
            return max(20, int(self.size.width) - 8)
        except Exception:  # noqa: BLE001 - before the first frame
            return 72

    def paint(self) -> None:
        for step in self.steps:
            try:
                self.query_one(f"#onboard-{step.key}", Static).update(
                    step.line(self.width())
                )
            except Exception:  # noqa: BLE001 - not mounted yet
                pass

    # --- keys -----------------------------------------------------------
    def _later(self, name: str, *args) -> None:
        """Run a shell action after this screen has actually gone."""
        try:
            self.app.call_after_refresh(getattr(self.app, name), *args)
        except Exception:  # noqa: BLE001 - a fix key never fails the app
            pass

    async def on_key(self, event) -> None:  # noqa: ANN001 - Textual key event
        key = event.key
        event.stop()
        # Only a key this card names may close it.  A stray letter used to
        # dismiss the whole checklist with no effect and no way back.
        handled = (
            key in _DIGITS
            or key in _NEXT
            or key in _PREVIOUS
            or key in ("o", "s", "e", "B", "t", "escape", "backspace")
        )
        if not handled:
            return
        if not getattr(self, "_closed", False):
            self._closed = True
            self.dismiss(None)
        if key in _DIGITS:
            self._later("action_show_index", int(key))
            return
        if key in _NEXT:
            self._later("action_next_tab")
            return
        if key in _PREVIOUS:
            self._later("action_previous_tab")
            return
        if key in ("o", "s"):
            # "o" is the named Setup key; "s" is the key the Models step
            # prints.  Both must open Setup or the card teaches a dead key.
            self._later("open_setup")
            return
        if key == "e":
            self._later("action_show_page", "engine")
            return
        if key == "B":
            self._later("action_show_page", "engine")
            self._later("_onboarding_build")
            return
        if key == "t":
            self._later("open_private_python")
            return


__all__ = [
    "MARKER_NAME",
    "OnboardingScreen",
    "mark_seen",
    "marker_path",
    "ready_model_count",
    "seen",
    "should_show",
]
