"""THIS PC: the card, the CPU, and whether the tools are there.

A blocker is a ``STOP`` line in red, as the old page prints it.  A missing value
is left blank; no ``--`` appears on this page.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static

from hyperlab import plan
from hyperlab.components import KvRow, Section
from hyperlab.services import build_config, profiles
from hyperlab.tokens import palette

LABEL_WIDTH = 12
LINUX_SENTENCE = (
    "builds with the Linux toolkit inside WSL; the binary is Linux, "
    "not a converted Windows binary"
)
NATIVE_LINUX_SENTENCE = (
    "builds with the Linux toolkit on this PC; the binary is Linux, "
    "not a converted Windows binary"
)


def target_sentence(host: plan.Host, target: str) -> str:
    """The note under the target row: native Linux, WSL, or nothing.

    The WSL sentence belongs to a Windows host that builds a Linux binary.
    A Linux host builds with its own toolkit, so it gets the native sentence.
    """
    if str(target or "").strip().lower() != "linux":
        return ""
    if plan._host_os(host) == "windows":
        return LINUX_SENTENCE
    return NATIVE_LINUX_SENTENCE


def fit_value(text: str, width: int) -> str:
    """The whole value.  Wrapping replaces shortening, so nothing is cut."""
    return str(text)


def hardware_note(host: plan.Host) -> str:
    """One line under the GPU: compute capability, then the driver ceiling."""
    parts: list[str] = []
    if host.gpu_cc:
        parts.append(f"compute {host.gpu_cc}")
    if host.driver_cuda:
        parts.append(f"driver CUDA {host.driver_cuda}")
    return "   ".join(parts)


def tools_sentence(host: plan.Host, current: plan.Plan) -> str:
    """The tools the build needs, each found or missing.  No guessed 'ready'."""
    parts = ["cmake found" if host.has_cmake else "cmake missing"]
    parts.append("ninja found" if host.has_ninja else "ninja missing")
    if plan._host_os(host) == "windows":
        parts.append("vcvars found" if host.has_vcvars else "vcvars missing")
    versions = [toolkit.version for toolkit in host.toolkits if toolkit.version]
    if versions:
        parts.append("nvcc " + ", ".join(versions))
    elif current.toolkit:
        parts.append(f"nvcc {current.toolkit}")
    else:
        parts.append("nvcc missing")
    return ", ".join(parts)


class FactsPanel(Section):
    ROWS = (
        ("profile", "fact-profile"),
        ("GPU", "fact-gpu"),
        ("CPU", "fact-cpu"),
        ("target", "fact-target"),
        ("tools", "fact-toolkit"),
    )

    def __init__(self) -> None:
        super().__init__("This PC")
        self.full_values: dict[str, str] = {}
        self.rendered_values: dict[str, str] = {}
        self._rows: dict[str, KvRow] = {}
        self._state = None

    def compose(self) -> ComposeResult:
        yield self.header()
        for label, row_id in self.ROWS:
            row = KvRow(label, "", value_id=row_id, id=f"row-{row_id}", classes="sel-row")
            self._rows[row_id] = row
            yield row
        hidden = KvRow("blocker", "", value_id="fact-blocker")
        hidden.display = False
        self._rows["fact-blocker"] = hidden
        yield hidden
        yield Static("", id="fact-stops")

    def set_view(self, host: plan.Host, settings, current: plan.Plan, build, cost: str) -> None:
        self._state = (host, settings, current, build, cost)
        self._render_values()

    def _render_values(self) -> None:
        if self._state is None:
            return
        host, settings, current, build, cost = self._state
        cores = host.cores or 0
        threads = host.threads or 0
        ram = f"{round(host.ram_gib)} GB" if host.ram_gib else ""
        hardware = ""
        if cores or threads:
            hardware = f"{cores} cores / {threads} threads"
        if ram:
            hardware = f"{hardware}   {ram}" if hardware else ram
        profile = profiles.current(host, current)
        values = {
            "fact-profile": profile.name,
            "fact-gpu": host.gpu_name or "not detected",
            "fact-cpu": host.cpu_name or "not detected",
            "fact-target": str(getattr(current, "target_word", "") or "")
            or build_config.target_label(settings, host),
            "fact-toolkit": tools_sentence(host, current),
            "fact-blocker": current.blockers[0] if current.blockers else "",
        }
        notes = {
            "fact-profile": f"{profile.verdict}: {profile.sentence}",
            "fact-gpu": hardware_note(host),
            "fact-cpu": hardware,
            "fact-target": target_sentence(
                host, str(getattr(current, "target", "") or "")
            ),
            "fact-toolkit": "",
            "fact-blocker": "",
        }
        self.full_values = dict(values)
        self.rendered_values = dict(values)
        for row_id, row in self._rows.items():
            row.set_value(self.rendered_values[row_id], notes[row_id])
        try:
            theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
            bad = palette.colour(theme, "error")
            from rich.text import Text

            stops = [Text(f"STOP  {item}", style=bad) for item in current.blockers]
            stop_line = self.query_one("#fact-stops", Static)
            stop_line.update(Text("\n").join(stops) if stops else "")
            stop_line.display = bool(stops)
            self._rows["fact-toolkit"].display = not current.blockers
        except Exception:  # noqa: BLE001 - first frame may precede the widgets
            pass


__all__ = [
    "FACTS_LABELS",
    "FactRow",
    "FactsPanel",
    "LINUX_SENTENCE",
    "NATIVE_LINUX_SENTENCE",
    "fit_value",
    "target_sentence",
]

FactRow = KvRow
FACTS_LABELS = ("profile", "GPU", "CPU", "target", "tools")
