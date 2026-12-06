"""The run config the server is started with, plus the run log rotate.

Ported from ``legacy/lab/runconfig.ps1``.  The model's args map is the whole
launcher configuration; it is already in registry order.  ``--threads`` is the
worker count and keeps its own value.  A custom launcher pin is a logical
processor mask, resolved at write time and written as ``--cpu-threads``.  An
auto launcher gives no pin flag, so the engine keeps the mask the system or
Process Lasso already set.  ``--cpu-cores`` is never written.  ``--phase-swap``
is written from its two fields as one ``P,D`` argument.

The writer keeps the field names the server reads: ``exe``, ``launcher_id``,
``args``, ``cwd``, ``tokenizer``, ``model_name``, ``display_name``, ``log``,
``port``, ``open_browser``, ``sampling``, ``arch``, ``env``, optionally
``preserve_thinking`` and ``vision``.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from . import archs, args, catalog_store, gates, pin_selection
from . import flags as flag_service
from .. import platform

PROBE_TIMEOUT_SECONDS = 5
IMAGE_FLAGS = ("--mmproj", "--images", "--image-pad")
_IMAGE_REASON = "this engine has no vision encoder"
_FALLBACK_REASON = "the engine did not answer --help, so an unknown flag is not sent"
_PROBE_CACHE: dict[tuple[str, int, int], frozenset[str] | None] = {}


def _engine_key(engine: Path) -> tuple[str, int, int]:
    stat = engine.stat()
    return (str(engine), int(stat.st_size), int(stat.st_mtime_ns))


def probe_engine_options(engine: str | Path) -> frozenset[str] | None:
    """The options one engine file lists in ``--help``; None when it cannot run.

    Cached by path, size and mtime, so a rebuilt engine is probed once again.
    A timeout or a missing file never raises.
    """
    target = Path(str(engine or ""))
    try:
        key = _engine_key(target)
    except OSError:
        return None
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]
    result: frozenset[str] | None
    try:
        done = subprocess.run(
            [str(target), "--help"],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_SECONDS,
            check=False,
        )
        text = (done.stdout or "") + "\n" + (done.stderr or "")
        options = frozenset(
            token.rstrip(",;:") for token in text.split() if token.startswith("--")
        )
        result = options or None
    except (OSError, subprocess.SubprocessError, ValueError):
        result = None
    _PROBE_CACHE[key] = result
    return result


def engine_supports(engine: str | Path, flag: str) -> bool | None:
    """True/False for one flag, None when the help probe could not run."""
    options = probe_engine_options(engine)
    if options is None:
        return None
    return flag in options


def _filter_engine_args(
    engine_args: list[str],
    allowed: frozenset[str] | None,
    notes: list[str],
) -> list[str]:
    """Drop every flag the engine does not list, with one sentence each.

    With no probe result the current flag set is kept, except the image flags:
    a missing flag is safer than one the engine may not know.
    """
    kept: list[str] = []
    index = 0
    total = len(engine_args)
    while index < total:
        token = engine_args[index]
        if not token.startswith("--"):
            kept.append(token)
            index += 1
            continue
        takes_value = index + 1 < total and not engine_args[index + 1].startswith("--")
        unsupported = allowed is not None and token not in allowed
        unproven_image = allowed is None and token in IMAGE_FLAGS
        if unsupported or unproven_image:
            if token in IMAGE_FLAGS:
                why = _IMAGE_REASON
            elif unsupported:
                why = "this engine does not list it"
            else:
                why = _FALLBACK_REASON
            notes.append(f"dropped {token}: {why}")
            index += 2 if takes_value else 1
            continue
        kept.append(token)
        index += 1
    return kept


def _lab(lab: Any = None) -> Any:
    if lab is not None:
        return lab
    from hyperlab import catalog

    return catalog.paths()


def _settings(base: Any) -> dict[str, Any]:
    path = getattr(base, "settings_file", None)
    if not path:
        return {}
    state = catalog_store.read_json_state(path)
    return state.json if state.ok and isinstance(state.json, dict) else {}


def _number(value: Any, default: float) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return default


def _whole(value: Any, default: int) -> int:
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return default


def tick_seconds(lab: Any = None) -> int:
    """The Settings tick (1 to 5 s) the server should use between live lines."""
    return max(1, min(5, _whole(_settings(_lab(lab)).get("tick"), 1)))


def _pin(base: Any, row: dict[str, Any] | None = None) -> tuple[list[int], bool]:
    """The logical mask a custom launcher runs with; empty means no flag.

    ``auto`` does nothing to affinity: the engine keeps the processor mask the
    system or Process Lasso already set, so the run gets no pin flag at all.  A
    custom launcher keeps its own mask; a custom launcher with no mask uses the
    Settings mask.  Both are resolved here, at write time.

    The second value stays in the tuple because the editor shows the flag this
    way; it is always True: ``--cpu-threads`` is the only pin flag now.
    """
    settings = _settings(base)
    if settings.get("available") is False:
        return [], True
    launcher_choice = pin_selection.selection_from_json(
        (row or {}).get("pin") if isinstance(row, dict) else None
    )
    if launcher_choice.kind == pin_selection.KIND_AUTO:
        return [], True
    settings_choice = pin_selection.selection_from_json(settings.get("pin"))
    return list(pin_selection.resolve(launcher_choice, settings_choice)), True


def _without_pin_flags(engine_args: list[str]) -> list[str]:
    """Drop any old ``--cpu-cores`` or ``--cpu-threads`` pair from the argv."""
    kept: list[str] = []
    index = 0
    total = len(engine_args)
    while index < total:
        token = engine_args[index]
        if token in ("--cpu-cores", "--cpu-threads"):
            index += 1
            if index < total and not engine_args[index].startswith("--"):
                index += 1
            continue
        kept.append(token)
        index += 1
    return kept


def model_stem(row: Any) -> str:
    """One file name for a model: lowercase ASCII, hyphen separated.

    The run config, the server log and the engine log all use this stem.  A
    catalog imported from an older lab may hold an id with spaces, capitals or
    a colon; Windows refuses ``:`` in a file name and its file system ignores
    case, so an id that runs on Linux would write a different file or fail.
    """
    if isinstance(row, dict):
        name = str(row.get("id") or "model")
    else:
        name = str(row or "model")
    ident = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return ident or "model"


def run_config_path(lab: Any, row: dict[str, Any]) -> Path:
    """``run/<stem>.json`` under the lab home."""
    base = _lab(lab)
    return Path(base.run_dir) / f"{model_stem(row)}.json"


def build_run_config(
    row: dict[str, Any],
    lab: Any = None,
    preset: str = "",
    build_facts: dict[str, Any] | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    """The config dict for one row; no file is written."""
    base = _lab(lab)
    # The row's own fields are the truth a user just edited; copy them into
    # the map before the argv is built, exactly as a save does.
    args.sync_fields_to_args(row)
    mapping = args.convert_args_to_map(row) or {}

    pin, _threads_mode = _pin(base, row)
    # ``--threads`` is the worker count, never a copy of the pin count.
    threads = str(mapping.get("--threads") or row.get("threads") or "")
    if not threads:
        threads = "auto"

    engine_args = _without_pin_flags(args.model_engine_args(row))
    replaced = False
    for index in range(len(engine_args) - 1):
        if engine_args[index] == "--threads":
            engine_args[index + 1] = threads
            replaced = True
            break
    if not replaced:
        engine_args.extend(["--threads", threads])
    if pin:
        engine_args.extend(["--cpu-threads", pin_selection.format_mask(pin)])

    profile = gates.expert_profile_path(base, row)
    for index in range(len(engine_args) - 1):
        if engine_args[index] == "--expert-profile":
            engine_args[index + 1] = str(profile)
            break
    else:
        engine_args.extend(["--expert-profile", str(profile)])

    argv = ["--model", str(row.get("gguf") or "")] + engine_args
    ident = str(row.get("id") or "")
    stem = model_stem(row)
    engine = Path(str(getattr(base, "engine_file", "") or ""))
    allowed = probe_engine_options(engine) if str(engine) and engine.is_file() else None
    dropped: list[str] = []
    filtered = _filter_engine_args(engine_args, allowed, dropped)
    if dropped:
        argv = ["--model", str(row.get("gguf") or "")] + filtered

    sampling = {
        "temperature": _number(mapping.get("--temperature") or row.get("temp"), 0.0),
        "top_p": _number(mapping.get("--top-p") or row.get("top_p"), 1.0),
        "top_k": _whole(mapping.get("--top-k") or row.get("top_k"), 0),
        "min_p": _number(mapping.get("--min-p") or row.get("min_p"), 0.0),
        "presence_penalty": _number(row.get("presence"), 0.0),
    }

    cfg: dict[str, Any] = {
        "launcher_id": ident,
        "args": argv,
        "cwd": str(base.dev_root),
        "tokenizer": str(gates.tokenizer_path(base, row)),
        "model_name": str(row.get("name") or ""),
        "display_name": str(row.get("title") or row.get("name") or ""),
        "log": str(Path(base.logs_dir) / f"{stem}.engine.log"),
        "port": _whole(row.get("port"), 8080),
        "open_browser": False,
        # The Settings tick is the interval between live lines: without it the
        # server falls back to its own default and the setting would not work.
        "tick": tick_seconds(base),
        "sampling": sampling,
    }
    arch = str(row.get("arch") or "")
    if arch:
        cfg["arch"] = arch
    if str(engine) and engine.is_file():
        cfg["exe"] = str(engine)
    if dropped:
        cfg["engine_notes"] = list(dropped)
        cfg["engine_probed"] = allowed is not None
    if build_facts:
        for key, value in build_facts.items():
            if value not in (None, ""):
                cfg[key] = value
    if preset:
        cfg["preset"] = preset
    family = archs.arch_row(str(row.get("family") or "")) or archs.arch_row(arch)
    env: dict[str, str] = {}
    if family is not None and family.gdn_mma:
        env["STRATA_GDN_MMA"] = "1"
    if family is not None and family.family == "qwen4":
        # The prediction channels (layer, context, partner) and the staging budget that spends them.  Measured
        # 2026-12-05 at an 11,430-token prompt: they lift the expert-cache hit rate from 46-48% to 52-60% and
        # take about 1,000 CPU serves off a request.  They change placement only, never routing or results.
        env["STRATA_EXPERT_CACHE"] = "v2"
    # The Qwen4 diagnostic pair (STRATA_POLICY_STATS, STRATA_HOLD_TRACE) was an owner test on 2026-12-04.  It has no
    # speed flag in it and the numbers it measured are in docs/memory/runs.md, so a normal Qwen4 run no longer sets
    # it: the lab keeps its own switch for both.
    # Per-launcher arch environment rows: a value the family's own group set.
    # They never reach the engine command line, so the argv stays flat and valid.
    for env_row in flag_service.env_registry():
        if not env_row.row_set:
            continue
        if not flag_service.test_flag_arch(env_row, arch):
            continue
        value = str(mapping.get(env_row.name, "") or "").strip()
        if not value or value == "-":
            continue
        if env_row.kind == "switch":
            env[env_row.name] = "1" if value == "on" else "0"
        else:
            env[env_row.name] = value
    if env:
        cfg["env"] = env
    if family is not None and family.preserve_thinking and args.row_on(row.get("preserve_thinking")):
        cfg["preserve_thinking"] = True
    # Any reasoning model can repeat one passage until the output budget ends (seen on Qwen4 and
    # Qwen3.6, 2026-12-06).  The server detects that and resumes with the low-effort instruction;
    # a model whose effort line is not the long sentence is handled by focused_recovery_prompt,
    # and one with no effort line at all simply skips recovery.  Off is the server default.
    cfg["reasoning_loop_recovery"] = "recover"
    mmproj = str(row.get("mmproj") or "")
    vision_exe = (
        Path(str(base.dev_root)) / "build" / platform.vision_name()
    )
    # Pictures: one engine when it lists --mmproj (the normal case now), the
    # separate CPU encoder only for an older engine that does not.  Never both.
    if args.row_on(row.get("vision")) and mmproj and archs.test_vision(arch):
        if engine_supports(engine, "--mmproj") is True:
            argv_ready = list(cfg["args"])
            if "--mmproj" not in argv_ready:
                argv_ready.extend(["--mmproj", mmproj])
            cfg["args"] = argv_ready
            cfg["vision_in_engine"] = True
        elif vision_exe.is_file():
            cfg["vision"] = {
                "exe": str(vision_exe),
                "mmproj": mmproj,
                "model": str(row.get("gguf") or ""),
                "elastic": True,
            }
    if dropped:
        cfg["engine_notes"] = list(dropped)
        cfg["engine_probed"] = allowed is not None
    if notes is not None:
        notes.extend(dropped)
    return cfg


def write_run_config(
    lab: Any,
    row: dict[str, Any],
    preset: str = "",
    build_facts: dict[str, Any] | None = None,
    notes: list[str] | None = None,
) -> Path | catalog_store.WriteFailure:
    """Write ``run/<id>.json`` and return its path, or a refused-write result."""
    base = _lab(lab)
    # C13: a note the engine wrote after refusing a flag is applied before the
    # next config is written, so the same flag is never sent twice.
    rows = catalog_store.load_catalog(base).rows
    gates.apply_gate_results(base, rows=rows)
    ident = str(row.get("id") or "")
    for item in rows:
        if str(item.get("id") or "") == ident:
            row = item
            break
    path = run_config_path(base, row)
    profile = gates.expert_profile_path(base, row)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            profile.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        cfg = build_run_config(
            row, base, preset=preset, build_facts=build_facts, notes=notes
        )
        catalog_store.atomic_write(path, json.dumps(cfg, indent=2) + "\n")
    except OSError as exc:
        return catalog_store.write_failure(path, "the run config", exc)
    return path


def rotate_run_log(log: str | Path) -> Path | None:
    """Keep the run before this one as ``<id>.previous.log``."""
    if not log:
        return None
    path = Path(log)
    if not path.is_file():
        return None
    previous = path.with_name(path.stem + ".previous.log")
    try:
        os.replace(path, previous)
    except OSError:
        return None
    return previous


__all__ = [
    "build_run_config",
    "model_stem",
    "rotate_run_log",
    "run_config_path",
    "write_run_config",
]
