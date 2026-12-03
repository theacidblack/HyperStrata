"""X04: private venv task, every line streamed, exact failing line."""

from __future__ import annotations

import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog  # noqa: E402
from hyperlab.services import venv_task  # noqa: E402


def make_lab(tmp: Path) -> catalog.LabPaths:
    home = tmp / "lab"
    dev = tmp / "dev"
    for path in (home, dev):
        path.mkdir(parents=True, exist_ok=True)
    return catalog.LabPaths(
        dev_root=dev,
        lab_home=home,
        models_file=tmp / "repo-models.json",
        runtime_models_file=home / "models.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=dev / "build" / "hyper.exe",
        engines_file=home / "engines.json",
        gpu_lanes_file=dev / "docs" / "GPU_LANES.md",
        logs_dir=home / "logs",
        run_dir=home / "run",
        packs_dir=home / "packs",
        presets_file=tmp / "presets.json",
        user_presets_file=home / "presets.json",
        backup_dir=home / "backup",
    )


def tree(tmp: Path) -> Path:
    root = tmp / "newlab"
    root.mkdir(parents=True, exist_ok=True)
    (root / "requirements.txt").write_text(
        "textual==8.2.8\nrich==15.0.0\n", encoding="utf-8"
    )
    return root


class RecordingRunner:
    def __init__(self, codes: dict[str, int], lines: dict[str, list[str]]) -> None:
        self.codes = codes
        self.lines = lines
        self.calls: list[tuple[str, ...]] = []

    @staticmethod
    def stage(command) -> str:  # noqa: ANN001 - argv
        if "-m" in command:
            tail = command[command.index("-m") + 1 :]
            if tail and tail[0] == "venv":
                return "venv"
        if "-c" in command:
            return "imports"
        if "-r" in command:
            return "requirements"
        if "pip" in command:
            return "pip"
        return "unknown"

    def run(self, command, on_line=None, cwd=None, env=None) -> int:
        self.calls.append(tuple(command))
        name = self.stage(command)
        for line in self.lines.get(name, []):
            if on_line is not None:
                on_line(line)
        return self.codes.get(name, 0)


def test_stages_run_in_order_and_every_line_is_streamed(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    root = tree(tmp_path)
    lines = {
        "venv": ["creating the venv"],
        "pip": ["upgraded pip"],
        "requirements": ["Collecting textual", "Installing collected packages"],
        "imports": ["imports ok"],
    }
    runner = RecordingRunner({}, lines)
    seen: list[str] = []
    task = venv_task.VenvTask(lab, root, runner=runner, system_python="python", windows=True, venv=tmp_path / "venv")
    result = task.run(on_line=seen.append)
    assert result.ok and result.ran
    assert [step.name for step in result.steps] == list(venv_task.STAGE_NAMES)
    assert [runner.stage(call) for call in runner.calls] == list(venv_task.STAGE_NAMES)
    assert seen == [
        "creating the venv",
        "upgraded pip",
        "Collecting textual",
        "Installing collected packages",
        "imports ok",
    ]
    assert task.paths.stamp.read_text(encoding="ascii") == venv_task.requirements_hash(
        root / "requirements.txt"
    )


def test_a_failed_requirements_install_reports_the_exact_line(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    root = tree(tmp_path)
    error = "ERROR: Could not find a version that satisfies the requirement rich==15.0.0"
    runner = RecordingRunner(
        {"requirements": 1},
        {"requirements": ["Collecting rich", error, "Try a newer pip"]},
    )
    task = venv_task.VenvTask(lab, root, runner=runner, system_python="python", windows=True, venv=tmp_path / "venv")
    result = task.run()
    assert not result.ok
    assert result.failing_line == error
    assert "requirements" in result.reason
    assert [step.name for step in result.steps][-1] == "requirements"
    assert not task.paths.stamp.exists()


def test_import_check_names_the_missing_module(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    root = tree(tmp_path)
    error = "ModuleNotFoundError: No module named 'textual'"
    runner = RecordingRunner({"imports": 1}, {"imports": [error]})
    task = venv_task.VenvTask(lab, root, runner=runner, system_python="python", windows=True, venv=tmp_path / "venv")
    result = task.run()
    assert not result.ok
    assert result.failing_line == error
    imports = [step for step in result.steps if step.name == "imports"][0]
    assert "textual" in imports.command[-1] and "rich" in imports.command[-1]


def test_a_current_venv_does_not_run_at_all(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    root = tree(tmp_path)
    task = venv_task.VenvTask(lab, root, system_python="python", windows=True, venv=tmp_path / "venv")
    task.paths.python.parent.mkdir(parents=True, exist_ok=True)
    task.paths.python.write_bytes(b"")
    task.paths.stamp.write_text(
        venv_task.requirements_hash(root / "requirements.txt"), encoding="ascii"
    )

    class Refuse:
        def run(self, *args, **kwargs):  # noqa: ANN002, ANN003
            raise AssertionError("a current venv must not start a command")

    task._runner = Refuse()
    result = task.run()
    assert result.ok and not result.ran
    assert "already current" in result.reason


def test_a_missing_requirements_file_is_a_sentence_not_a_command(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    root = tmp_path / "newlab"
    root.mkdir(parents=True, exist_ok=True)

    class Refuse:
        def run(self, *args, **kwargs):  # noqa: ANN002, ANN003
            raise AssertionError("nothing may start")

    task = venv_task.VenvTask(lab, root, runner=Refuse(), system_python="python", windows=True, venv=tmp_path / "venv")
    result = task.run()
    assert not result.ok and not result.ran
    assert "requirements.txt is missing" in result.reason
