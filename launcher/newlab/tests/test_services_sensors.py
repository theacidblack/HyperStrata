"""Sensor parsing, missing sensors and the one-minute history. No hardware."""

from __future__ import annotations

import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services import sensors  # noqa: E402

ROW = "NVIDIA RTX 3060, 566.03, 52, 9600, 12288, 118.0, 170.0, 61\n"


def test_missing_nvidia_smi_reads_na_with_a_reason() -> None:
    info = sensors.read_gpu(run=lambda argv, t: (-1, "", "missing"), which=lambda name: None)
    assert info.busy is None and info.temp_c is None and info.vram_used_mib is None
    assert "not on PATH" in info.reason
    assert info.vram_text() == "n/a"
    assert info.power_text() == "n/a"


def test_nvidia_smi_row_is_parsed() -> None:
    info = sensors.read_gpu(run=lambda argv, t: (0, ROW, ""), which=lambda name: "nvidia-smi")
    assert info.name == "NVIDIA RTX 3060"
    assert info.driver == "566.03"
    assert info.busy == 52
    assert info.vram_used_mib == 9600 and info.vram_total_mib == 12288
    assert round(info.vram_percent or 0) == 78
    assert info.power_text() == "118 / 170 W"
    assert info.temp_c == 61
    assert info.reason == ""


def test_nvidia_smi_timeout_and_empty_output_have_reasons() -> None:
    slow = sensors.read_gpu(
        run=lambda argv, t: (-1, "", "timeout"), which=lambda name: "nvidia-smi"
    )
    assert "did not answer" in slow.reason
    empty = sensors.read_gpu(
        run=lambda argv, t: (0, "", ""), which=lambda name: "nvidia-smi"
    )
    assert "no card" in empty.reason


def test_cpu_and_ram_come_from_injected_readers() -> None:
    cpu = sensors.read_cpu_ram(
        cpu_reader=lambda: (46.0, ""),
        mem_reader=lambda: (26.1, 32.0, ""),
        counts=lambda: (12, 24),
    )
    assert cpu.percent == 46.0
    assert cpu.ram_text() == "26.1 / 32.0 GB"
    assert round(cpu.ram_percent or 0) == 82
    assert cpu.cores_text() == "12 cores, 24 threads"
    assert cpu.temp_c is None
    assert "not available" in cpu.temp_reason
    assert "OS counters" not in cpu.temp_reason


def test_missing_cpu_counters_keep_cpu_rows_na_with_reasons() -> None:
    cpu = sensors.read_cpu_ram(
        cpu_reader=lambda: (None, "no counter"),
        mem_reader=lambda: (None, None, "no memory"),
        counts=lambda: (None, None),
    )
    assert cpu.percent is None and cpu.ram_text() == "n/a"
    assert cpu.cores_reason == "no counter"
    assert cpu.ram_reason == "no memory"


def test_sampler_keeps_one_minute_and_peaks() -> None:
    tick = {"now": 0.0}

    def clock() -> float:
        tick["now"] += 1.0
        return tick["now"]

    sampler = sensors.HeatSampler(
        run=lambda argv, t: (0, ROW, ""),
        which=lambda name: "nvidia-smi",
        cpu_reader=lambda: (46.0, ""),
        mem_reader=lambda: (26.1, 32.0, ""),
        counts=lambda: (12, 24),
        clock=clock,
    )
    for _ in range(70):
        sampler.sample()
    history = sampler.history()
    assert len(history) == sensors.HISTORY_LEN == 60
    assert history[-1][0] == 52
    peak_busy, peak_temp, low_temp = sensors.peaks(history)
    assert (peak_busy, peak_temp, low_temp) == (52, 61, 61)
    line = sensors.sparkline([None, 0, 50, 100], width=4)
    assert len(line) == 4 and line[0] == " " and line[-1] == "@"
    sampler.reset_history()
    assert sampler.history() == ()


def test_snapshot_says_why_when_every_sensor_is_missing() -> None:
    sampler = sensors.HeatSampler(
        run=lambda argv, t: (-1, "", "x"),
        which=lambda name: None,
        cpu_reader=lambda: (None, "no counter"),
        mem_reader=lambda: (None, None, "no memory"),
        counts=lambda: (None, None),
    )
    snap = sampler.sample()
    assert "nvidia-smi is not on PATH" in snap.reason
    assert snap.gpu.busy is None and snap.cpu.percent is None
