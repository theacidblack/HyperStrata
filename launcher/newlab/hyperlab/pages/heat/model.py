"""Read the expert profiles and answer what one feed says (read-only).

Every value here comes from ``services/heat_profile.py``: the saved profile,
the live feed, its age and the same stale rule the legacy lab used.  Nothing is
invented; a missing feed stays missing and says so.
"""

from __future__ import annotations

import time
from pathlib import Path

from hyperlab import catalog
from hyperlab.services import heat_profile as hp

GLYPHS = ".:-=+*#@"


def mtime(path: str | Path) -> float:
    try:
        return float(Path(path).stat().st_mtime)
    except OSError:
        return 0.0


def refs_for(lab: catalog.LabPaths) -> tuple[hp.ProfileRef, ...]:
    """Every model pack's profile, through the catalog and the packs folder."""
    try:
        loaded, _status = catalog.load_models(lab)
    except Exception:  # noqa: BLE001 - a page paints without a catalog
        loaded = []
    return hp.discover(lab.packs_dir, loaded)


def feed_for(ref: hp.ProfileRef, now: float | None = None) -> hp.Feed:
    """The live feed while it is fresh, else the saved profile, with its reason."""
    clock = now if now is not None else time.time()
    live_file = hp.live_path(ref.path)
    live_mtime = mtime(live_file)
    profile_mtime = mtime(ref.path)
    stale = False
    note = ""
    if live_mtime > 0:
        age = max(0.0, clock - live_mtime)
        if hp.continuous(live_mtime, profile_mtime) and age < hp.LIVE_STALE_SECONDS:
            profile = hp.parse_live(live_file)
            if profile is not None:
                return hp.Feed(
                    profile=profile,
                    key=ref.key,
                    title=ref.title,
                    source="live",
                    note=hp.feed_age_text(age),
                    live_age=age,
                )
        if age >= hp.LIVE_STALE_SECONDS:
            stale = True
            note = (
                f"live feed is stale ({hp.age_text(age)} old); "
                "showing the last saved profile"
            )
        else:
            note = "live feed is older than the saved profile; showing the saved profile"

    profile = hp.parse_profile(ref.path)
    if not note:
        note = profile.error or "saved profile"
    return hp.Feed(
        profile=profile,
        key=ref.key,
        title=ref.title,
        source="saved" if profile.exists else "none",
        note=note,
        stale=stale,
    )


def busiest_layer(profile: hp.ExpertProfile) -> int:
    """The layer that carries the most work; L0 is often empty."""
    if not profile.has_data:
        return 0
    best = 0
    for index, value in enumerate(profile.row_sum):
        if value > profile.row_sum[best]:
            best = index
    return best


def top_expert(profile: hp.ExpertProfile, layer: int) -> int:
    if not profile.has_data or layer < 0 or layer >= profile.layers:
        return 0
    row = profile.hot[layer]
    if not row:
        return 0
    best = 0
    for index, value in enumerate(row):
        if value > row[best]:
            best = index
    return best


def top_experts(
    profile: hp.ExpertProfile, layer: int, count: int
) -> list[tuple[int, int]]:
    """The busiest experts of one layer, highest first, at most ``count``."""
    if not profile.has_data or layer < 0 or layer >= profile.layers or count < 1:
        return []
    row = profile.hot[layer]
    ranked = sorted(
        ((index, int(value)) for index, value in enumerate(row) if value > 0),
        key=lambda pair: (-pair[1], pair[0]),
    )
    return ranked[:count]


__all__ = [
    "GLYPHS",
    "busiest_layer",
    "feed_for",
    "mtime",
    "refs_for",
    "top_expert",
    "top_experts",
]
