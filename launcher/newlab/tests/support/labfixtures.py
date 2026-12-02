"""Temp labs, fake hosts and a headless walk over every page.

Every path here is under pytest's ``tmp_path``.  No process is started, no
network call is made, no browser or clipboard is touched.  The probes the live
lab would run (nvidia-smi, engine version, CPU topology, the server) are
replaced at their module boundary.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Iterable

from textual.widgets import ContentSwitcher

from hyperlab import catalog, plan
from hyperlab.app import HyperLab
from hyperlab.components import StatusChip
from hyperlab.services import cpu_topology, engines, server

PAGES = ("engine", "models", "server", "heat", "logs", "settings")
KEYS = {"engine": "1", "models": "2", "server": "3", "heat": "4", "logs": "5", "settings": "6"}
SIZES = ((120, 36), (80, 24))

TOOLKIT = plan.Toolkit(
    "13.3", "/cuda/13.3", "/cuda/13.3/bin/nvcc", plan.LANES
)


def make_lab(tmp_path: Path, *, dirs: bool = True) -> catalog.LabPaths:
    """One LAB_HOME plus a dev tree, all under ``tmp_path``."""
    dev = tmp_path / "dev"
    dev.mkdir(parents=True, exist_ok=True)
    home = tmp_path / "lab"
    home.mkdir(parents=True, exist_ok=True)
    if dirs:
        for name in ("logs", "run", "backup"):
            (home / name).mkdir(parents=True, exist_ok=True)
    return catalog.LabPaths(
        dev_root=dev,
        lab_home=home,
        models_file=home / "repo-models.json",
        runtime_models_file=home / "models.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=dev / "build" / "hyper.exe",
        engines_file=home / "engines.json",
        gpu_lanes_file=dev / "docs" / "GPU_LANES.md",
        logs_dir=home / "logs",
        run_dir=home / "run",
        packs_dir=home / "packs",
        presets_file=home / "presets.json",
        user_presets_file=home / "presets.json",
        backup_dir=home / "backup",
    )


def fake_host(**overrides) -> plan.Host:
    """A complete Windows host with one CUDA 13.3 toolkit."""
    values = dict(
        os="windows",
        arch="AMD64",
        cpu_isa="avx2",
        cpu_name="Fake CPU 8c/16t",
        gpu_cc="8.6",
        gpu_name="NVIDIA GeForce RTX 3090",
        driver_cuda="13.3",
        toolkits=(TOOLKIT,),
        vs_cuda_targets=("13.3",),
        has_ninja=True,
        has_vcvars=True,
        has_cmake=True,
        ninja="ninja",
        vcvars="vcvars64.bat",
        cores=8,
        threads=16,
        ram_gib=31.9,
    )
    values.update(overrides)
    return plan.Host(**values)


def bare_host(**overrides) -> plan.Host:
    """No cmake, no nvcc, no vswhere, no ninja, no card details."""
    values = dict(
        os="windows",
        arch="AMD64",
        cpu_isa="avx2",
        cpu_name="",
        gpu_cc="",
        gpu_name="",
        driver_cuda="",
        toolkits=(),
        vs_cuda_targets=(),
        has_ninja=False,
        has_vcvars=False,
        has_cmake=False,
        ninja="",
        vcvars="",
        cores=8,
        threads=16,
        ram_gib=31.9,
    )
    values.update(overrides)
    return plan.Host(**values)


def fake_topology() -> cpu_topology.Topology:
    return cpu_topology.Topology(
        cores=tuple(
            cpu_topology.CoreInfo(index, 0, (index * 2, index * 2 + 1), "P")
            for index in range(4)
        ),
        logical=8,
        groups=1,
        source="test",
        pinning_available=True,
        pinning_reason=cpu_topology.PINNED_WORD,
    )


def fake_probe(path, timeout: float = engines.PROBE_TIMEOUT, runner=None) -> engines.VersionInfo:
    if not Path(str(path or "")).is_file():
        return engines.VersionInfo(error="the file does not exist")
    return engines.VersionInfo("0.2.0", ("86",))


def fake_service(lab: catalog.LabPaths) -> server.ServerService:
    class Dead:
        pid = 4242
        code = None

        def poll(self):
            return self.code

        def terminate(self):
            self.code = 0

        def wait(self, timeout=None):
            return self.code

        def kill(self):
            self.code = 1

    def factory(argv, cwd, log):
        return Dead()

    return server.ServerService(
        lab,
        process_factory=factory,
        http=lambda url, timeout: (503, "not running"),
        probe=lambda port: False,
        holder=lambda port: None,
        stage_runner=lambda argv, on_line, cwd: 0,
        clock=lambda: 1000.0,
        python="python",
    )


def install_world(monkeypatch, lab: catalog.LabPaths, host: plan.Host | None = None) -> server.ServerService:
    """Point every global probe at fakes; return the installed service."""
    service = fake_service(lab)
    monkeypatch.setattr(catalog, "paths", lambda: lab)
    monkeypatch.setattr(plan, "detect_host", lambda: host or fake_host())
    monkeypatch.setattr(engines, "probe_version", fake_probe)
    monkeypatch.setattr(cpu_topology, "read_topology", lambda: fake_topology())
    monkeypatch.setattr(server, "_SERVICE", service)
    return service


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def model_row(gguf: str = "", **overrides) -> dict:
    row = {
        "id": "qwen-test",
        "name": "Qwen test",
        "title": "Qwen test",
        "family": "qwen36",
        "arch": "qwen35moe",
        "gguf": gguf,
        "port": 8099,
        "ctx": "131072",
        "kv": "q4_0",
        "threads": "6",
        "batch": "1024",
        "draft": False,
    }
    row.update(overrides)
    return row


# --------------------------------------------------------------------------
# Screen checks
# --------------------------------------------------------------------------
def render_lines(app: HyperLab) -> list[str]:
    return [strip.text.rstrip() for strip in app.screen._compositor.render_strips()]


def render_strips(app: HyperLab) -> list:
    return list(app.screen._compositor.render_strips())


def strips_text(strips) -> str:
    return "\n".join(strip.text.rstrip() for strip in strips)


def screen_text(app: HyperLab) -> str:
    return strips_text(render_strips(app))


def _inside_scroll(widget) -> bool:
    parent = widget.parent
    while parent is not None:
        styles = getattr(parent, "styles", None)
        if styles is not None and str(styles.overflow_y) in ("auto", "scroll"):
            return True
        parent = parent.parent
    return False


def assert_fits(app: HyperLab, width: int, height: int, strips=None) -> None:
    """No widget leaves the screen; scroll content may run below the fold."""
    for widget in app.screen.walk_children():
        if not widget.display:
            continue
        region = widget.region
        if region.width == 0 and region.height == 0:
            continue
        assert region.right <= width, (type(widget).__name__, region)
        if not _inside_scroll(widget):
            assert region.bottom <= height, (type(widget).__name__, region)
    for strip in strips if strips is not None else render_strips(app):
        assert strip.cell_length <= width, strip.text


def chip_text(app: HyperLab) -> str:
    chip = None
    try:
        chip = app.query_one("#build-chip", StatusChip)
    except Exception:  # noqa: BLE001 - the shell may not name the chip
        found = app.query(StatusChip)
        chip = found.first() if found else None
    return "" if chip is None else str(chip.render()).strip()


def assert_clean(app: HyperLab, width: int, height: int, strips=None, text: str | None = None) -> None:
    assert app._exception is None, app._exception
    assert chip_text(app), "the status chip is empty"
    strips = strips if strips is not None else render_strips(app)
    assert_fits(app, width, height, strips)
    body = text if text is not None else strips_text(strips)
    assert "Traceback (most recent call last)" not in body
    assert "PermissionError" not in body


async def visit(app: HyperLab, pilot, width: int, height: int) -> dict[str, str]:
    """Show every visible page and check the frame after each one."""
    seen: dict[str, str] = {}
    for page in app.visible_pages():
        await show_page(app, page)
        assert app.current_page == page
        assert app.query_one("#page-host", ContentSwitcher).current == f"page-{page}"
        strips = render_strips(app)
        body = strips_text(strips)
        assert_clean(app, width, height, strips, body)
        seen[page] = body
    return seen


def resize_app(app: HyperLab, width: int, height: int) -> None:
    """Post the same Resize event the Pilot would, without its full pause."""
    from textual.events import Resize
    from textual.geometry import Size

    size = Size(width, height)
    driver = getattr(app, "_driver", None)
    if driver is not None and hasattr(driver, "_size"):
        driver._size = size
    app.post_message(Resize(size, size))


async def show_page(app: HyperLab, page: str) -> None:
    """Switch to one page and wait until that page is the displayed child."""
    app.action_show_page(page)
    for _ in range(100):
        if app.current_page == page:
            try:
                if app.query_one(f"#page-{page}").display:
                    break
            except Exception:  # noqa: BLE001 - the host is not ready yet
                break
        await asyncio.sleep(0.01)
    # A slow machine can take a frame longer than the switch; let the page
    # paint its reloaded text before a test reads the screen.
    await asyncio.sleep(0.1)


def case_walk(app: HyperLab, prepare=None) -> dict[tuple[int, int, str], str]:
    """Mount once, run ``prepare(pilot)``, then visit every page at both sizes."""

    async def check() -> dict[tuple[int, int, str], str]:
        seen: dict[tuple[int, int, str], str] = {}
        async with app.run_test(size=SIZES[0]) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            if prepare is not None:
                await prepare(pilot)
            for index, (width, height) in enumerate(SIZES):
                if index:
                    resize_app(app, width, height)
                    await asyncio.sleep(0.22)
                pages = await visit(app, pilot, width, height)
                for page, text in pages.items():
                    seen[(width, height, page)] = text
            if app._layout_timer is not None:
                app._layout_timer.stop()
                app._layout_timer = None
            await asyncio.sleep(0.1)
        return seen

    return asyncio.run(check())


def assert_readable(seen: dict[tuple[int, int, str], str]) -> None:
    for (width, height, page), text in seen.items():
        assert text.strip(), f"{page} at {width}x{height} rendered nothing"
        assert "Traceback (most recent call last)" not in text, page


def text_at(seen: dict[tuple[int, int, str], str], page: str, width: int = 120, height: int = 36) -> str:
    return seen[(width, height, page)]


# --------------------------------------------------------------------------
# Save-path probe: a read-only LAB_HOME
# --------------------------------------------------------------------------
def read_only_write(monkeypatch, target=None, mode: str = "write"):
    """Make writes fail the way a read-only folder does.

    Windows has no useful chmod on a folder: the read-only bit is a file
    attribute and a new file can still be created beside it.  So the write call
    itself is patched to raise ``PermissionError``; the rest of the path is the
    real one.  ``target`` may narrow the failure to one file or folder name.

    ``mode="write"`` fails every write-mode ``Path.open`` (and therefore
    ``write_text``/``write_bytes``) plus ``os.replace``.  ``mode="replace"``
    lets the temporary file be written and fails only the rename, which proves
    the temporary file is cleaned up.
    """
    import os as _os
    from pathlib import Path as _Path

    def selected(path: _Path) -> bool:
        return target is None or path.name == target or path.parent.name == target

    original_open = _Path.open
    original_replace = _os.replace

    def guarded_open(self, *args, **kwargs):
        text = kwargs.get("mode", args[0] if args else "r")
        writing = any(char in str(text) for char in "wax+")
        if writing and selected(self):
            raise PermissionError(f"read-only folder: {self.parent}")
        return original_open(self, *args, **kwargs)

    def guarded_replace(source, destination, *args, **kwargs):
        if selected(_Path(destination)):
            raise PermissionError(f"read-only folder: {_Path(destination).parent}")
        return original_replace(source, destination, *args, **kwargs)

    if mode == "replace":
        monkeypatch.setattr(_os, "replace", guarded_replace)
    else:
        monkeypatch.setattr(_Path, "open", guarded_open)
        monkeypatch.setattr(_os, "replace", guarded_replace)
