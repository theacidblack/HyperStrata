"""Build facts: fixed label column, shortened values, no shared key rows."""

from __future__ import annotations

from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Static

from strata_lab import catalog, plan
from strata_lab.components import Panel
from strata_lab.services import build_config

LABEL_WIDTH = 16


class FactRow(Horizontal):
    DEFAULT_CSS = """
    FactRow {
        height: auto;
    }
    FactRow .fact-label {
        width: 16;
        color: $on-surface-variant;
    }
    FactRow .fact-value {
        width: 1fr;
        color: $on-surface;
    }
    """

    def __init__(self, label: str, value_id: str) -> None:
        super().__init__()
        self.label = label
        self.value_id = value_id
        self.add_class("-fact-row")

    def compose(self) -> ComposeResult:
        yield Static(self.label, classes="fact-label")
        yield Static("--", classes="fact-value", id=self.value_id)


def fit_value(text: str, width: int) -> str:
    """Shorten the middle with an ellipsis; keep both ends intact."""
    value = str(text)
    if width <= 0 or len(value) <= width:
        return value
    if width <= 3:
        return value[:width]
    return catalog.shorten_middle(value, width)


class FactsPanel(Panel):
    ROWS = (
        ("GPU", "fact-gpu"),
        ("Compute", "fact-compute"),
        ("CPU", "fact-cpu"),
        ("Cores", "fact-cores"),
        ("Lane", "fact-lane"),
        ("Toolkit / Floor", "fact-toolkit"),
        ("Blocker", "fact-blocker"),
    )

    def __init__(self) -> None:
        super().__init__("Build facts", "This PC and the plan.")
        self.full_values: dict[str, str] = {}
        self.rendered_values: dict[str, str] = {}
        self._state = None

    def compose(self) -> ComposeResult:
        yield from self.header()
        for label, row_id in self.ROWS:
            yield FactRow(label, row_id)

    def on_resize(self, event: events.Resize) -> None:
        self._render_values()

    def _width(self) -> int:
        width = self.content_size.width or self.size.width
        if width <= 0:
            width = 41
        return max(1, width - LABEL_WIDTH)

    def _row(self, row_id: str) -> Static:
        return self.query_one(f"#{row_id}", Static)

    def set_view(
        self,
        host: plan.Host,
        settings: build_config.BuildSettings,
        current: plan.Plan,
        build: catalog.BuildInfo,
        cost: str,
    ) -> None:
        self._state = (host, settings, current, build, cost)
        self._render_values()

    def _render_values(self) -> None:
        if self._state is None:
            return
        host, settings, current, build, cost = self._state
        lane = plan._lane_from_cc(host.gpu_cc)
        compute = host.gpu_cc or "--"
        if lane:
            compute = f"{compute} (sm_{lane})"
        cores = host.cores or 0
        threads = host.threads or 0
        ram = f"{round(host.ram_gib)} GiB" if host.ram_gib else "--"
        chosen = ", ".join(f"sm_{item}" for item in settings.lanes) or "auto"
        toolkit = current.toolkit or "none"
        toolkit_text = f"CUDA {toolkit}" if toolkit != "auto" else "CUDA auto"
        floor_text, _floor_note = build_config.floor_display(settings, host)
        blocker = current.blockers[0] if current.blockers else ""
        if not blocker:
            blocker = self._mismatch(host, build, lane)
        if current.blockers and len(current.blockers) > 1:
            blocker = f"{blocker} (+{len(current.blockers) - 1} more)"

        values = {
            "fact-gpu": host.gpu_name or "not detected",
            "fact-compute": compute,
            "fact-cpu": host.cpu_name or "not detected",
            "fact-cores": (
                f"{cores} cores / {threads} threads | {ram}"
                if cores or threads
                else ram
            ),
            "fact-lane": f"{chosen} -> {current.arch or 'none'} | {cost}",
            "fact-toolkit": f"{toolkit_text} | {floor_text}",
            "fact-blocker": blocker or "none",
        }
        self.full_values = dict(values)
        width = self._width()
        self.rendered_values = {}
        for row_id, value in values.items():
            shown = fit_value(value, width)
            self.rendered_values[row_id] = shown
            try:
                self._row(row_id).update(shown)
            except Exception:  # noqa: BLE001 - first frame may precede the row
                pass

    @staticmethod
    def _mismatch(host: plan.Host, build: catalog.BuildInfo, lane: str) -> str:
        built = str(build.lane or "").strip()
        if not build.exists or not built or not lane:
            return ""
        built_lane = plan._lane_from_cc(built) or "".join(
            char for char in built if char.isdigit()
        )
        if built_lane and built_lane != lane:
            return (
                f"This engine was built for sm_{built_lane}; this card is "
                f"sm_{lane}. Rebuild for this card before starting the engine."
            )
        return ""


__all__ = ["FACTS_LABELS", "FactRow", "FactsPanel", "fit_value"]
FACTS_LABELS = tuple(label for label, _row in FactsPanel.ROWS)
