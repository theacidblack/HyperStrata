"""ENGINE: the build folder, the installed binary, pictures and the install note.

The old page prints these four rows.  ``engine-version`` and ``engine-file``
stay as hidden compatibility rows for the probe tests; they are not shown.
"""

from __future__ import annotations

from pathlib import Path

from textual.app import ComposeResult
from textual.widgets import Static

from hyperlab import catalog, platform
from hyperlab.components import KvRow, Section
from hyperlab.services import engines


def _rel(path: str, root: str) -> str:
    try:
        relative = Path(path).resolve().relative_to(Path(root).resolve())
        return platform.display_path(relative)
    except Exception:  # noqa: BLE001 - not under the tree: show it whole
        return platform.display_path(path)


class BinaryPanel(Section):
    ROWS = (
        ("dir", "engine-dir"),
        ("installed", "engine-installed"),
        ("install", "engine-install"),
        ("pictures", "engine-pictures"),
    )

    def __init__(self, **kwargs) -> None:
        super().__init__("Engine", **kwargs)
        self.full_values: dict[str, str] = {}
        self.rendered_values: dict[str, str] = {}
        self._rows: dict[str, KvRow] = {}
        self._build: catalog.BuildInfo | None = None
        self._view = None

    def compose(self) -> ComposeResult:
        yield self.header()
        for label, row_id in self.ROWS:
            row = KvRow(label, "", value_id=row_id, id=f"row-{row_id}")
            self._rows[row_id] = row
            yield row
        for label, row_id in (("version", "engine-version"), ("file", "engine-file")):
            hidden = KvRow(label, "", value_id=row_id)
            hidden.display = False
            self._rows[row_id] = hidden
            yield hidden

    def set_view(self, host, settings, current, build, cost: str) -> None:
        self._view = (host, settings, current, build, cost)
        self.reload()

    def reload(self) -> None:
        lab = getattr(self.app, "lab_paths", None) or catalog.paths()
        self._build = catalog.load_build(lab)
        self._render_values(lab)

    def _probe(self):
        build = self._build
        if build is None or not build.engine_exists:
            return None, None
        row = engines.active(self._lab())
        probe = engines.probe_version(build.engine_path)
        return row, probe

    def _lab(self):
        return getattr(self.app, "lab_paths", None) or catalog.paths()

    def _install_target(self, lab, dev_root: str) -> str:
        """Where a build lands: ``build/<engine>`` under the engine tree."""
        engine = str(getattr(lab, "engine_file", "") or "")
        if engine:
            return _rel(engine, dev_root)
        return platform.display_path(platform.engine_path("."))

    def _pictures_text(self, vision_on: bool, host) -> str:
        """The old page's words: off, builds with the engine, ready, Windows only."""
        from hyperlab import plan
        from hyperlab.services import build

        if host is not None and plan._host_os(host) != "windows":
            return "Windows only"
        if not vision_on:
            return "off"
        os_name = plan._host_os(host) if host is not None else None
        # The encoder is installed beside the engine; the old build-vision
        # folder is only a leftover from an earlier build and is read second.
        lab = self._lab()
        real = build.vision_path(lab, os_name)
        if real.is_file():
            return "ready"
        root = Path(str(getattr(lab, "dev_root", "") or "."))
        for relative in (
            "build-vision/bin/Release/hyper-vision.exe",
            "build-vision/bin/hyper-vision.exe",
        ):
            if (root / relative).is_file():
                return "ready"
        return "builds with the engine"

    def _render_values(self, lab=None) -> None:
        build = self._build
        if build is None:
            return
        lab = lab or self._lab()
        dev_root = str(getattr(lab, "dev_root", "") or ".")
        state = self._view
        host = state[0] if state else None
        current = state[2] if state else None
        settings = state[1] if state else None
        row, probe = self._probe() if build.exists else (None, None)
        version = (probe.version if probe is not None else "") or str(
            (row or {}).get("version") or ""
        )
        dir_name = Path(build.build_dir).name if build.build_dir else ""
        dir_note = "configured" if (Path(dev_root) / (build.build_dir or "") / "CMakeCache.txt").is_file() else ""
        if build.build_dir and state is not None:
            cost = state[4]
            dir_note = "configured" if cost == "recompile" else "new folder"
        # The engine serial: the commit the binary was built from, probed from the
        # binary's own build stamp (older binaries unstamped: the file name carries
        # it, hyper_<commit>.exe).  Always asked first when a result is reported.
        serial = ""
        if probe is not None and probe.build:
            serial = probe.build
        elif row is not None and row.get("build"):
            serial = str(row.get("build"))
        if not serial and build.engine_path:
            stem = Path(build.engine_path).stem
            if stem.startswith("hyper_") and len(stem) > len("hyper_"):
                serial = stem[len("hyper_"):]
        serial_short = serial.rsplit("+", 1)[-1] if "+" in serial else serial
        values = {
            "engine-dir": dir_name,
            "engine-installed": "",
            "engine-pictures": "",
            "engine-install": "",
            "engine-version": (f"{version} [{serial_short}]" if serial_short else version),
            "engine-file": build.engine_path or "",
        }
        notes = {
            "engine-dir": dir_note,
            "engine-installed": "",
            "engine-pictures": "",
            "engine-install": "",
            "engine-version": "",
            "engine-file": "",
        }
        if build.engine_exists:
            rel = _rel(build.engine_path, dev_root)
            size = ""
            try:
                size = f"{Path(build.engine_path).stat().st_size / (1024 * 1024):.1f} MB"
            except OSError:
                size = ""
            when = ""
            if build.engine_mtime:
                from datetime import datetime

                try:
                    when = datetime.strptime(build.engine_mtime, "%Y-%m-%d %H:%M").strftime("%d %b %H:%M")
                except ValueError:
                    when = build.engine_mtime
            note = "   ".join(
                item for item in (size, f"built {when}" if when else "",
                                  f"serial {serial_short}" if serial_short else "")
                if item)
            values["engine-installed"] = rel
            notes["engine-installed"] = note
        else:
            values["engine-installed"] = "not built yet"
        vision_on = str(getattr(settings, "vision", "") or "").strip() == "1"
        values["engine-pictures"] = self._pictures_text(vision_on, host)
        if current is not None:
            arch = current.arch.split(";")[0] if current.arch else ""
            arch = arch.replace("-real", "").replace("-virtual", "")
            install = self._install_target(lab, dev_root)
            values["engine-install"] = (
                f"this build installs to {install} for arch {arch}".strip()
            )
        self.full_values = dict(values)
        self.rendered_values = dict(values)
        for row_id, row in self._rows.items():
            row.set_value(values[row_id], notes[row_id])
        # The build folder has its own row under Build settings, and the
        # install sentence repeats the installed path two rows above.  Both
        # stay computed for the callers that read them, and neither paints.
        self._rows["engine-dir"].display = False
        self._rows["engine-install"].display = False
        if not build.engine_exists:
            self._rows["engine-file"].set_value("NO BUILD")


__all__ = ["BinaryPanel"]
