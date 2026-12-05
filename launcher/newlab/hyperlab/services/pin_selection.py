"""One logical-processor mask for the whole lab, set once in Settings.

The pin is a list of logical processor numbers, not a list of physical cores.
A run config writes it as ``--cpu-threads`` and never as ``--cpu-cores``.

Every launcher ships ``auto``.  ``auto`` leaves the processor mask the system or
Process Lasso already set alone: a run gives the engine no affinity flag.  A
launcher MAY carry a custom mask, and that mask narrows the run.  A mask is
parsed from the text form the engine takes (``4,6,8,10,12,14``, ranges such as
``4-12`` allowed) and written back in the same comma form.

The shipped default is one thread on each of the six highest-numbered physical
cores, using the first allowed logical processor of each core.  On the owner's
Ryzen 7 6800H that is ``4,6,8,10,12,14``: it never takes both SMT siblings.

Pure Python, no Textual import, so a test can call every helper.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

KIND_AUTO = "auto"
KIND_CUSTOM = "custom"
KINDS = (KIND_AUTO, KIND_CUSTOM)
DEFAULT_CORE_COUNT = 6
_AUTO_WORDS = ("auto", "off", "-", "none", "default")
_CUSTOM_WORDS = ("custom", "manual", "mask", "explicit", "fixed")


@dataclass(frozen=True)
class PinSelection:
    """A kind (auto or custom) and the logical processors that kind names."""

    kind: str = KIND_AUTO
    logical: tuple[int, ...] = ()

    @property
    def is_auto(self) -> bool:
        return self.kind == KIND_AUTO

    @property
    def is_custom(self) -> bool:
        return self.kind == KIND_CUSTOM

    @property
    def text(self) -> str:
        return format_mask(self.logical)

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "logical": list(self.logical)}


def normalize_kind(value: Any) -> str:
    """``auto`` for anything that is not clearly a custom mask."""
    text = str(value or "").strip().lower()
    return KIND_CUSTOM if text in _CUSTOM_WORDS else KIND_AUTO


def _clean(values: Iterable[Any]) -> tuple[int, ...]:
    out: set[int] = set()
    for value in values:
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number >= 0:
            out.add(number)
    return tuple(sorted(out))


def parse_mask(value: Any) -> tuple[int, ...]:
    """Parse a logical mask from text, a list or a tuple.

    Text is comma separated; one item may be a range such as ``4-10``.  Empty
    text, ``auto`` and ``off`` parse to no processors.  A bad item is skipped.
    """
    if value is None:
        return ()
    if isinstance(value, str):
        text = value.strip().lower()
        if not text or text in _AUTO_WORDS:
            return ()
        parts: Sequence[str] = text.split(",")
    elif isinstance(value, (list, tuple, set)):
        parts = [str(item).strip() for item in value]
    else:
        parts = [str(value).strip()]
    out: list[int] = []
    for part in parts:
        if not part:
            continue
        if "-" in part:
            left, _, right = part.partition("-")
            try:
                start, end = int(left), int(right)
            except ValueError:
                continue
            if start > end:
                start, end = end, start
            out.extend(range(max(0, start), max(0, end) + 1))
            continue
        try:
            number = int(part)
        except ValueError:
            continue
        if number >= 0:
            out.append(number)
    return _clean(out)


def format_mask(logical: Iterable[Any]) -> str:
    """The engine's comma form of a mask; an empty mask is empty text."""
    return ",".join(str(number) for number in _clean(logical))


def selection(kind: Any = KIND_AUTO, logical: Any = ()) -> PinSelection:
    """Build a valid selection and keep its logical list sorted."""
    chosen_kind = normalize_kind(kind)
    return PinSelection(kind=chosen_kind, logical=parse_mask(logical))


def selection_from_json(value: Any) -> PinSelection:
    """Read the saved shape: a dict, a plain string, a list or nothing.

    ``{"kind": "custom", "logical": [4, 6]}`` is the saved form.  ``"auto"``,
    ``"4,6,8"`` and ``[4, 6, 8]`` are accepted too, for a preset or a hand
    edited file.  A missing or damaged value means auto.
    """
    if value is None:
        return PinSelection()
    if isinstance(value, PinSelection):
        return value
    if isinstance(value, dict):
        kind = value.get("kind", value.get("mode"))
        logical = value.get("logical", value.get("mask", value.get("threads")))
        return selection(kind, logical)
    if isinstance(value, str):
        text = value.strip().lower()
        if not text or text in _AUTO_WORDS:
            return PinSelection()
        return PinSelection(kind=KIND_CUSTOM, logical=parse_mask(text))
    if isinstance(value, (list, tuple, set)):
        return PinSelection(kind=KIND_CUSTOM, logical=parse_mask(value))
    return PinSelection()


def default_mask(topology: Any) -> tuple[int, ...]:
    """One thread on each of the six highest-numbered physical cores.

    The first allowed logical processor of each core is used, so both SMT
    siblings are never taken.  Fewer than six cores gives every core.
    """
    cores = tuple(getattr(topology, "cores", ()) or ())
    if not cores:
        return ()
    chosen = cores[-DEFAULT_CORE_COUNT:]
    primaries = [int(getattr(core, "primary", -1)) for core in chosen]
    return _clean(thread for thread in primaries if thread >= 0)


def default_selection(topology: Any) -> PinSelection:
    """The shipped Settings value: auto, carrying this PC's default mask."""
    return PinSelection(kind=KIND_AUTO, logical=default_mask(topology))


def _mask_of(value: Any) -> tuple[int, ...]:
    if isinstance(value, PinSelection):
        return _clean(value.logical)
    return parse_mask(value)


def resolve(selection_value: PinSelection, settings: Any) -> tuple[int, ...]:
    """The logical mask a launcher runs with.

    ``auto`` returns no processors: the engine keeps the mask the system or
    Process Lasso already set.  A custom selection keeps its own mask; a custom
    selection with no processors falls back to the mask from Settings.  When
    neither names a processor the run stays unpinned.
    """
    chosen = selection_from_json(selection_value)
    if chosen.kind == KIND_AUTO:
        return ()
    if chosen.logical:
        return chosen.logical
    return _mask_of(settings)


def resolve_settings(settings: Any, topology: Any = None) -> tuple[int, ...]:
    """The Settings mask, with the shipped default when it names none."""
    saved = _mask_of(selection_from_json(settings))
    if saved:
        return saved
    return default_mask(topology)


__all__ = [
    "DEFAULT_CORE_COUNT",
    "KIND_AUTO",
    "KIND_CUSTOM",
    "KINDS",
    "PinSelection",
    "default_mask",
    "default_selection",
    "format_mask",
    "normalize_kind",
    "parse_mask",
    "resolve",
    "resolve_settings",
    "selection",
    "selection_from_json",
]
