"""Gauge panel: GPU busy, VRAM, power, temperature; CPU and RAM.

A value the OS cannot give reads n/a and one reason line says why.  Nothing is
substituted and no row is drawn as zero when it is unknown.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

from strata_lab.components import FormRow, Meter, Panel
from strata_lab.services.sensors import HeatSampler, HeatSnapshot

ROWS = (
    ("VRAM", "heat-vram"),
    ("TEMP", "heat-temp"),
    ("POWER", "heat-power"),
    ("RAM", "heat-ram"),
    ("CPU TEMP", "heat-cpu-temp"),
    ("CORES", "heat-cores"),
)


class GaugesPanel(Panel):
    def __init__(self, sampler: HeatSampler) -> None:
        super().__init__("Utilisation", "nvidia-smi for the card, OS counters for the CPU.")
        self.sampler = sampler

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield Static("", id="heat-card", classes="caption")
        yield Meter("GPU busy", id="heat-meter-gpu")
        yield Meter("VRAM", id="heat-meter-vram")
        yield Meter("Power", id="heat-meter-power")
        yield Meter("CPU", id="heat-meter-cpu")
        yield Meter("RAM", id="heat-meter-ram")
        with Vertical(classes="form"):
            for label, row_id in ROWS:
                yield FormRow(label, "n/a", value_id=row_id)
        yield Static("", id="heat-reason", classes="caption")

    def reload(self) -> None:
        self.render_snapshot(self.sampler.snapshot)

    def render_snapshot(self, snap: HeatSnapshot) -> None:
        gpu = snap.gpu
        cpu = snap.cpu
        card = gpu.name or "no card"
        driver = f"   driver {gpu.driver}" if gpu.driver else ""
        self.query_one("#heat-card", Static).update(f"{card}{driver}")
        self.query_one("#heat-meter-gpu", Meter).set_value(gpu.busy)
        self.query_one("#heat-meter-vram", Meter).set_value(gpu.vram_percent)
        self.query_one("#heat-meter-power", Meter).set_value(gpu.power_percent)
        self.query_one("#heat-meter-cpu", Meter).set_value(cpu.percent)
        self.query_one("#heat-meter-ram", Meter).set_value(cpu.ram_percent)
        values = {
            "heat-vram": gpu.vram_text(),
            "heat-temp": f"{gpu.temp_c:.0f} C" if gpu.temp_c is not None else "n/a",
            "heat-power": gpu.power_text(),
            "heat-ram": cpu.ram_text(),
            "heat-cpu-temp": f"n/a - {cpu.temp_reason}" if cpu.temp_reason else "n/a",
            "heat-cores": cpu.cores_text() if not cpu.cores_reason else f"n/a - {cpu.cores_reason}",
        }
        for row_id, value in values.items():
            self.query_one(f"#{row_id}", Static).update(value)
        reasons = [reason for reason in (gpu.reason, cpu.cores_reason, cpu.ram_reason) if reason]
        self.query_one("#heat-reason", Static).update("; ".join(reasons))
