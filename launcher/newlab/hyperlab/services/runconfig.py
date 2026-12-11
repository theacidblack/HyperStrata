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

from . import archs, args, catalog_store, gates, pin_selection, update
from . import flags as flag_service
from .. import platform

PROBE_TIMEOUT_SECONDS = 5
IMAGE_FLAGS = ("--mmproj", "--images", "--image-pad")
_IMAGE_REASON = "this engine has no vision encoder"
_FALLBACK_REASON = "the engine did not answer --help, so an unknown flag is not sent"
_PROBE_CACHE: dict[tuple[str, int, int], frozenset[str] | None] = {}
_ENV_NAME_RE = re.compile(r"\bHYPER_[A-Z0-9_]+")
#: The cache has not answered for this engine yet.  A cached failure is None.
_UNPROBED = object()


def _engine_key(engine: Path) -> tuple[str, int, int]:
    stat = engine.stat()
    return (str(engine), int(stat.st_size), int(stat.st_mtime_ns))


def cached_engine_options(
    engine: str | Path,
) -> frozenset[str] | None | object:
    """The help options already known for this engine, or ``_UNPROBED``."""
    target = Path(str(engine or ""))
    try:
        key = _engine_key(target)
    except OSError:
        return _UNPROBED
    return _PROBE_CACHE.get(key, _UNPROBED)


def engine_probe_ready(engine: str | Path) -> bool:
    """True when a probe of this engine is already cached (no subprocess)."""
    return cached_engine_options(engine) is not _UNPROBED


def probe_engine_options(engine: str | Path) -> frozenset[str] | None:
    """The options one engine file lists in ``--help``; None when it cannot run.

    The set carries the ``--`` flags and the ``HYPER_`` env names the help
    text names.  Cached by path, size and mtime, so a rebuilt engine is probed
    once again.  A timeout or a missing file never raises.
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
        # Env names are collected into this same probed set, so a new env arm
        # is discoverable beside the flags.  They do not merge into
        # flag_service.env_registry(): that tuple is static Flag rows, and the
        # env write loop in build_run_config needs each row's kind, arches,
        # row_set and default (a switch becomes 1/0) -- none of which a --help
        # token carries, so a synthesised row would write unknown values
        # verbatim.  A name with a Flag row in flags.ENV_REGISTRY flows
        # through that loop (see the widening there); a name with no row
        # stays collected only and is never written.
        options = frozenset(
            token.rstrip(",;:")
            for token in text.split()
            if token.startswith("--")
        ) | frozenset(
            name
            for token in text.split()
            if not token.startswith("--")
            for name in _ENV_NAME_RE.findall(token.rstrip(",.;:"))
        )
        result = options or None
    except (OSError, subprocess.SubprocessError, ValueError):
        result = None
    _PROBE_CACHE[key] = result
    return result


#: Flag renames an engine update declares: old token -> new token.  An empty
#: table means no rename is declared; a saved config resolves by drop+log.
FLAG_RENAMES: dict[str, str] = {}

#: What an engine update may reset, and what it must never touch (owner
#: order 2026-12-11).  A saved launcher resolves against the new binary in
#: three classes:
#:
#: * USER PREFERENCES - preserved byte-for-byte, always: the model file and
#:   its tokenizer, ``--max-context``, ``--threads``/``--cpu-threads``,
#:   runner count (``--parallel``/``--concurrency``/``--batch``), vision
#:   (``--mmproj``/``--images``), VRAM reserve, sampling, port, display
#:   name, thinking preservation.  The user set these for their machine;
#:   no engine release may second-guess them.
#: * USER TUNING - kept exactly as saved, even when the new engine's
#:   default differs: window, tail-skip, expert swaps/stage/policy, prompt
#:   batch, KV slab, phase swap, and the speed-arm env rows below.  The
#:   user may know what they are doing; a flag they set may be giving a
#:   real boost on their rig, and silently changing it would be fatal.
#:   Engine defaults for these reach a launcher only two ways: a NEW
#:   launcher (the shipped standard preset) or a flag the saved launcher
#:   does not carry at all (added at the engine default, logged).
#: * Everything else the new engine lists is kept as saved; everything it
#:   does not list is dropped and logged by name.
USER_PREFERENCE_FLAGS = frozenset({
    "--model", "--max-context", "--threads", "--cpu-threads",
    "--parallel", "--concurrency", "--batch", "--mmproj", "--images",
    "--image-pad", "--vram-reserve-mib", "--expert-profile",
})
ENGINE_OWNED_FLAGS = frozenset({
    "--window", "--tail-skip", "--expert-swaps", "--prompt-batch",
    "--kv-slab-mib", "--phase-swap", "--expert-policy", "--expert-admit",
    "--expert-stage-mib", "--expert-stage-min-share", "--expert-half-min",
    "--expert-half-max", "--expert-half-step", "--expert-adapt-every",
    "--expert-admit-margin", "--expert-margin", "--expert-hit-target",
})
#: Env arms that are engine tuning.  Named here so the shipped preset and
#: the missing-flag fill below share one list; a SAVED value is still kept
#: exactly (user tuning, above).  A user margin (HYPER_RAM_MARGIN_MIB) is a
#: preference and stays.
ENGINE_OWNED_ENV_PREFIXES = ("HYPER_QWEN4_", "HYPER_EXPERT_", "HYPER_SCHEDULE")
ENGINE_OWNED_ENV_EXACT = frozenset({"HYPER_BRAIN", "HYPER_AUTOTUNE_EXPERTS"})


def _env_is_engine_owned(name: str) -> bool:
    return name in ENGINE_OWNED_ENV_EXACT or name.startswith(
        ENGINE_OWNED_ENV_PREFIXES
    )


#: Core preset flags a saved launcher gains at the new engine's default
#: when it does not carry them at all.  Only these: the shipped preset's
#: load-bearing knobs.  Everything else the engine defaults simply applies
#: by absence, exactly as a hand run with no flag would behave.
CORE_PRESET_FLAGS = (
    "--window", "--tail-skip", "--expert-swaps",
    "--prompt-batch", "--kv", "--kv-rotate",
)

_DEFAULTS_CACHE: dict[tuple[str, int, int], dict[str, str] | None] = {}


def probe_engine_defaults(
    engine: str | Path, arch: str = ""
) -> dict[str, str] | None:
    """The preset defaults one engine binary prints for ``--defaults``.

    The engine is the source of truth for its preset: one ``name=value`` row
    a line (meaning after ``#``).  One binary carries four engines, so an
    ``arch`` asks that engine specifically (``--arch <name> --defaults``);
    without one the binary answers for itself.  Cached by path, size, mtime
    and arch like the help probe.  None when it cannot run or prints no rows.
    """
    target = Path(str(engine or ""))
    try:
        base_key = _engine_key(target)
    except OSError:
        return None
    key = (*base_key, arch)
    if key in _DEFAULTS_CACHE:
        return _DEFAULTS_CACHE[key]
    result: dict[str, str] | None = None
    argv = [str(target), "--defaults"]
    if arch:
        argv = [str(target), "--arch", arch, "--defaults"]
    try:
        done = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_SECONDS,
            check=False,
        )
        text = (done.stdout or "") + "\n" + (done.stderr or "")
        rows: dict[str, str] = {}
        for line in text.splitlines():
            token = line.split("#", 1)[0].strip()
            if "=" in token:
                name, _, value = token.partition("=")
                name = name.strip()
                if name:
                    rows[name] = value.strip()
        result = rows or None
    except (OSError, subprocess.SubprocessError, ValueError):
        result = None
    if result is None and arch:
        # A single-arch binary may not understand --arch; ask it plainly.
        result = probe_engine_defaults(target)
    _DEFAULTS_CACHE[key] = result
    return result


def engine_preset_defaults(engine: str | Path, arch: str = "") -> dict[str, str]:
    """The engine's own preset defaults, or {} when it does not answer."""
    return probe_engine_defaults(engine, arch) or {}


def resolve_saved_config(
    config: dict[str, Any], engine: str | Path | None = None
) -> tuple[dict[str, Any], list[str]]:
    """Re-resolve one saved run config against its engine's current flags.

    An old launcher saved under a previous engine binary must never start
    corrupt under the new one: argv flags the new ``--help`` does not list
    are dropped (or renamed through :data:`FLAG_RENAMES`) with one note
    each, and env names the new engine does not list are dropped the same
    way.  Everything else -- model, context, KV, threads, sampling, port --
    is the user's saved preference and passes through untouched.  With no
    probe answer the config is returned unchanged (never guess a drop).
    """
    resolved = dict(config)
    notes: list[str] = []
    target = Path(str(engine or resolved.get("exe") or ""))
    allowed = probe_engine_options(target) if str(target) else None
    if allowed is None:
        return resolved, notes
    defaults = probe_engine_defaults(target) or {}
    args_in = resolved.get("args")
    if isinstance(args_in, list) and args_in:
        renamed = [
            FLAG_RENAMES.get(str(token), str(token)) for token in args_in
        ]
        for old, new in zip(args_in, renamed):
            if str(old) != new:
                notes.append(f"renamed {old} to {new} by the new engine")
        # Safest resolution (owner order 2026-12-11): never change a flag
        # the user set - it may be giving them a real boost.  Only drop
        # flags the new engine no longer lists, and add core preset flags
        # the saved launcher does not carry at all, at the new default.
        filtered = _filter_engine_args(renamed, allowed, notes)
        present = {str(t) for t in filtered if str(t).startswith("--")}
        for flag in CORE_PRESET_FLAGS:
            row = flag.lstrip("-")
            if flag not in present and flag in allowed and row in defaults:
                filtered += [flag, defaults[row]]
                notes.append(f"added {flag} {defaults[row]} (new engine default)")
        resolved["args"] = filtered
    env_in = resolved.get("env")
    if isinstance(env_in, dict) and env_in:
        kept_env: dict[str, str] = {}
        for name, value in env_in.items():
            # A saved env value is user tuning: kept exactly, owned or not.
            if str(name) in allowed:
                kept_env[str(name)] = str(value)
            else:
                notes.append(
                    f"dropped env {name}: this engine does not list it"
                )
        if kept_env:
            resolved["env"] = kept_env
        else:
            resolved.pop("env", None)
    if notes:
        resolved["engine_notes"] = [
            *resolved.get("engine_notes", []),
            *notes,
        ]
    return resolved, notes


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
    keep_unproven: bool = False,
) -> list[str]:
    """Drop every flag the engine does not list, with one sentence each.

    With no probe result the current flag set is kept, except the image flags:
    a missing flag is safer than one the engine may not know.  ``keep_unproven``
    is the save-first path: the config is written now and the probe rewrites it
    when it answers, so nothing is dropped before the answer exists.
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
        unproven_image = (
            allowed is None and not keep_unproven and token in IMAGE_FLAGS
        )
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


#: Run-config keys whose value is a path this lab owns.  A config copied from
#: another machine points them at a root this lab does not have; the model file
#: is the user's own and is deliberately not checked.
_ROOT_KEYS: tuple[str, ...] = ("cwd", "exe", "tokenizer", "log")
_ROOT_ARG_KEYS: tuple[str, ...] = ("--expert-profile",)
_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")


def _absolute_text(text: str) -> bool:
    """True for an absolute path written by either system.

    On Windows a POSIX path is rooted but not ``is_absolute`` (it has no
    drive), and on Linux a Windows path is not absolute either.  A run config
    from the other system must still be recognised.
    """
    if not text:
        return False
    if Path(text).is_absolute():
        return True
    return text.startswith(("/", "\\")) or bool(_DRIVE_RE.match(text))


def _under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def foreign_roots(config: Any, lab: Any = None) -> list[tuple[str, str]]:
    """Every lab-owned absolute path in a run config that is outside this lab.

    Returns ``(key, path)`` pairs in reading order.  A relative path is fine
    (it is read from the run's own folder), and so is a path under this lab's
    ``dev_root`` or ``lab_home``.
    """
    if not isinstance(config, dict):
        return []
    base = _lab(lab)
    roots = [
        Path(str(value))
        for value in (
            getattr(base, "dev_root", ""),
            getattr(base, "lab_home", ""),
        )
        if value
    ]
    found: list[tuple[str, str]] = []

    def check(key: str, value: Any) -> None:
        text = str(value or "").strip()
        if not _absolute_text(text):
            return
        path = Path(text)
        if any(_under(path, root) for root in roots):
            return
        found.append((key, text))

    for key in _ROOT_KEYS:
        check(key, config.get(key))
    args = config.get("args")
    if isinstance(args, list):
        for index, item in enumerate(args):
            if str(item) in _ROOT_ARG_KEYS and index + 1 < len(args):
                check(str(item), args[index + 1])
    return found


def foreign_root_sentence(config: Any, lab: Any = None) -> str:
    """One plain sentence naming the first foreign path, or "" when all local."""
    found = foreign_roots(config, lab)
    if not found:
        return ""
    key, path = found[0]
    return (
        f"this run config was written on another PC: its {key} is {path}, "
        f"which is outside this lab; pick or write a config for this PC"
    )


def load_run_config(path: str | Path) -> dict[str, Any]:
    """Read one run config JSON, or {} when it cannot be read."""
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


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


def _store_engine(base: Any) -> Path | None:
    """The binary the kept-engine store marks current, when it is usable."""
    home = str(getattr(base, "lab_home", "") or "")
    if not home:
        return None
    try:
        entry = update.EngineStore(home).current()
    except (update.UpdateError, OSError):
        return None
    if entry is None:
        return None
    binary = Path(entry.path) / platform.engine_name()
    return binary if binary.is_file() else None


def resolve_engine(base: Any) -> Path:
    """The engine to launch: the store's current build, else the flat file."""
    stored = _store_engine(base)
    if stored is not None:
        return stored
    return Path(str(getattr(base, "engine_file", "") or ""))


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


def sequences_for(row: dict[str, Any] | None) -> int:
    """The concurrency ladder value; anything else is one answer at a time."""
    value = _whole((row or {}).get("sequences"), archs.SEQUENCE_DEFAULT)
    return value if value in archs.SEQUENCE_CHOICES else archs.SEQUENCE_DEFAULT


def kv_slab_for(row: dict[str, Any] | None) -> int:
    """The VRAM KV slab one runner gets, in MiB; anything else is the shipped default."""
    value = _whole((row or {}).get("kv_slab"), archs.KV_SLAB_DEFAULT)
    return value if value in archs.KV_SLAB_CHOICES else archs.KV_SLAB_DEFAULT


def ram_margin_for(row: dict[str, Any] | None) -> int:
    """The expert-pool buffer in MiB; anything else is the shipped default."""
    value = _whole((row or {}).get("ram_margin"), archs.RAM_MARGIN_DEFAULT)
    return value if value in archs.RAM_MARGIN_CHOICES else archs.RAM_MARGIN_DEFAULT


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
    probe: bool = True,
) -> dict[str, Any]:
    """The config dict for one row; no file is written.

    ``probe=False`` is the save-first path: it uses the cached help answer when
    there is one and never starts the engine on the caller's thread.  The
    caller probes on a worker and rewrites the config when it answers.
    """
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

    # The concurrency ladder (1, 2, 3, 4, 6, 8) is answers served at once.  The engine flag is
    # ``--concurrency N`` and it is the worker count itself; one writes nothing and the default
    # run is unchanged.  A preset written before the flag existed may still carry ``--batch``,
    # which the engine reads as the extra sequences, so it is replaced rather than left behind.
    #
    # Qwen4 names the runner count as ``--parallel`` and args.model_engine_args writes it there
    # (mirrors args._explicit_runner_flag, args.py:745: one writer owns the count).  When the argv
    # already carries ``--parallel``, that launcher owns the runner count and this block must not
    # add ``--concurrency`` on top of it.  Only Qwen4 has a ``--parallel`` parser (flint
    # main.cpp:2359, inkling2:2363, qwen35:2354 do not), so other arches keep this emission.
    arch_name = str(row.get("arch") or flag_service.arch_for_row(row))
    parallel_named = (
        (archs.arch_flag_name(arch_name) or arch_name) == "qwen4exp"
        and "--parallel" in engine_args
    )
    sequences = sequences_for(row)
    if sequences > 1 and not parallel_named:
        workers = str(sequences)
        for index in range(len(engine_args) - 1):
            if engine_args[index] in ("--batch", "--slots", "--concurrency"):
                engine_args[index] = "--concurrency"
                engine_args[index + 1] = workers
                break
        else:
            engine_args.extend(["--concurrency", workers])

    # The KV slab per runner is the second Concurrency field: 256 MiB is the engine's own
    # default and writes no flag, so the default run is unchanged.  A preset may still carry
    # a stale pair, so any existing ``--kv-slab-mib`` is dropped and the row's value written
    # once; at the default nothing is written.
    kv_slab = kv_slab_for(row)
    slab_args: list[str] = []
    index = 0
    total_args = len(engine_args)
    while index < total_args:
        if engine_args[index] == "--kv-slab-mib":
            index += 1
            if index < total_args and not engine_args[index].startswith("--"):
                index += 1
            continue
        slab_args.append(engine_args[index])
        index += 1
    if kv_slab != archs.KV_SLAB_DEFAULT:
        slab_args.extend(["--kv-slab-mib", str(kv_slab)])
    engine_args = slab_args

    # The expert RAM pool is not capped: an empty ram_experts writes no
    # ``--ram-experts-mib``, so the engine sizes it from free RAM itself.  The buffer is the
    # engine's own env var (HYPER_RAM_MARGIN_MIB): there is no --ram-margin-mib parser in the
    # engine, so a flag here would be rejected as an unknown option.  It is written only when
    # it differs from the engine default of 1024 MiB.
    ram_margin = ram_margin_for(row)

    argv = ["--model", str(row.get("gguf") or "")] + engine_args
    ident = str(row.get("id") or "")
    stem = model_stem(row)
    engine = resolve_engine(base)
    has_engine = bool(str(engine)) and engine.is_file()
    keep_unproven = False
    if probe:
        allowed = probe_engine_options(engine) if has_engine else None
    else:
        known = cached_engine_options(engine) if has_engine else _UNPROBED
        keep_unproven = known is _UNPROBED
        allowed = None if keep_unproven else known
    dropped: list[str] = []
    filtered = _filter_engine_args(
        engine_args, allowed, dropped, keep_unproven=keep_unproven
    )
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
        # The caller's notes are what the UI shows at start: surface every
        # resolution (dropped/added flag) there, not only in the file.
        if notes is not None:
            notes.extend(dropped)
    if build_facts:
        for key, value in build_facts.items():
            if value not in (None, ""):
                cfg[key] = value
    if preset:
        cfg["preset"] = preset
    family = archs.arch_row(str(row.get("family") or "")) or archs.arch_row(arch)
    env: dict[str, str] = {}
    if family is not None and family.gdn_mma:
        env["HYPER_GDN_MMA"] = "1"
    # The cache generation and the heat-map cadence follow the engine's own
    # defaults: v1 and unload-only.  A run that wants v2 or in-run heat writes
    # sets HYPER_EXPERT_CACHE / HYPER_HEATMAP_EVERY through their registry rows
    # below, so the binary's --defaults and the launcher never disagree.

    # The RAM buffer: the engine reads HYPER_RAM_MARGIN_MIB (no flag parser exists for it), and the
    # shipped 512 MiB is below the engine default of 1024, so the row's value is written here.
    if ram_margin != archs.RAM_MARGIN_ENGINE_DEFAULT:
        env["HYPER_RAM_MARGIN_MIB"] = str(ram_margin)
    # The Qwen4 diagnostic pair (HYPER_POLICY_STATS, HYPER_HOLD_TRACE) was an owner test on 2026-12-04.  It has no
    # speed flag in it and the numbers it measured are in docs/memory/runs.md, so a normal Qwen4 run no longer sets
    # it: the lab keeps its own switch for both.
    # Per-launcher arch environment rows: a value the family's own group set.
    # They never reach the engine command line, so the argv stays flat and valid.
    # Probe widening (proof): ``allowed`` above is this engine's probed help
    # set, or None when unprobed.  A registry row the probe names joins the
    # row_set rows here, so probed-intersect-registry rows flow through this
    # same loop with their own kind conversion and arch gate below; the loop
    # still iterates env_registry() only, so a probed name with no row stays
    # collected only (see cached_engine_options) and is never written, and
    # no row is synthesised for it.  Unprobed keeps the row_set set alone.
    for env_row in flag_service.env_registry():
        if not env_row.row_set and not (
            allowed is not None and env_row.name in allowed
        ):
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
        # The caller's notes are what the UI shows at start: surface every
        # resolution (dropped/added flag) there, not only in the file.
        if notes is not None:
            notes.extend(dropped)
    if notes is not None:
        notes.extend(dropped)
    return cfg


def write_run_config(
    lab: Any,
    row: dict[str, Any],
    preset: str = "",
    build_facts: dict[str, Any] | None = None,
    notes: list[str] | None = None,
    probe: bool = True,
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
            row,
            base,
            preset=preset,
            build_facts=build_facts,
            notes=notes,
            probe=probe,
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
    "cached_engine_options",
    "engine_probe_ready",
    "foreign_root_sentence",
    "foreign_roots",
    "load_run_config",
    "model_stem",
    "rotate_run_log",
    "run_config_path",
    "kv_slab_for",
    "ram_margin_for",
    "resolve_engine",
    "sequences_for",
    "write_run_config",
]
