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

# One table for the keys the card honours and the text it prints: a key that
# is handled is named on the card, and a named key is handled.
_KEY_GROUPS = (
    (_DIGITS, "open a tab", "1-9"),
    (_NEXT, "next tab", "tab/d/right"),
    (_PREVIOUS, "previous tab", "shift+tab/a/left"),
)
# key -> (label, app calls after the card closes)
_KEY_ACTIONS: dict[str, tuple[str, tuple[tuple[str, tuple], ...]]] = {
    "e": ("engine", (("action_show_page", ("engine",)),)),
    "o": ("setup", (("open_setup", ()),)),
    "s": ("setup", (("open_setup", ()),)),
    "B": (
        "build now",
        (("action_show_page", ("engine",)), ("_onboarding_build", ())),
    ),
    "t": ("Python", (("open_private_python", ()),)),
    "escape": ("close", ()),
    "backspace": ("close", ()),
}


def _keys_text() -> str:
    """The card's key line, built from the same tables the handler reads."""
    parts = [f"{name} {what}" for _keys, what, name in _KEY_GROUPS]
    by_label: dict[str, list[str]] = {}
    for key, (label, _calls) in _KEY_ACTIONS.items():
        by_label.setdefault(label, []).append(key)
    for label, keys in by_label.items():
        parts.append(f"{'/'.join(keys)} {label}")
    return "Keys: " + "   ".join(parts)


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
        return _keys_text()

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
        # Esc is the named way out and is answered first: the card closes and
        # nothing below it has to guess what Esc meant.
        if key in ("escape", "backspace"):
            event.stop()
            if not getattr(self, "_closed", False):
                self._closed = True
                self.dismiss(None)
            return
        # Only a key this card names may close it.  A stray letter used to
        # dismiss the whole checklist with no effect and no way back.
        handled = (
            key in _DIGITS
            or key in _NEXT
            or key in _PREVIOUS
            or key in _KEY_ACTIONS
        )
        if not handled:
            # Never swallow a key the card does not name: Tab, a digit and a
            # global binding keep working exactly as they do everywhere else.
            return
        # A handled key is consumed here, as the tab bar consumes it: stop it
        # and keep the focus system from also acting on Tab or a digit.
        event.stop()
        event.prevent_default()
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
        for method, args in _KEY_ACTIONS[key][1]:
            self._later(method, *args)


__all__ = [
    "MARKER_NAME",
    "OnboardingScreen",
    "mark_seen",
    "marker_path",
    "ready_model_count",
    "seen",
    "should_show",
]
