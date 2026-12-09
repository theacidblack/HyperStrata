"""Release check for the running engine, and nothing else.

The user presses ``check for update``; this module then reads the newest
published release from the public repository, compares its version against the
running engine's version, and answers with a :class:`CheckResult` a screen can
print.  There is no auto check, no polling and no background work: importing the
module performs no I/O, and every network read happens inside an explicit call.

The public repository is the source of truth for what has been released.  Its
owner and name live in one module constant so no second copy can drift.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# The public repository is the source of truth for published releases.
REPOSITORY_API = "https://api.github.com/repos/theacidblack/HyperStrata"

USER_AGENT = "HyperStrata-Lab"
TIMEOUT_SECONDS = 8.0

_VERSION_PATTERN = r"[vV]?([0-9]+)\.([0-9]+)\.([0-9]+)"
_LANE_PATTERN = r"(cu[0-9]+)"
_ASSET_SUFFIXES = (".zip", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".7z")

Fetch = Callable[[str], "tuple[int, str]"]
FetchBytes = Callable[[str], bytes]


class ReleaseError(Exception):
    """One sentence a screen can print; never a bare OSError."""


@dataclass(frozen=True)
class Release:
    """One published release, as far as the engine archive is concerned."""

    version: str
    lane: str
    notes: str
    asset_url: str
    asset_name: str
    published_at: str


@dataclass(frozen=True)
class CheckResult:
    """What a screen prints after the button was pressed exactly once."""

    state: str
    release: Release | None
    current_version: str
    message: str


def _parse_version(text: Any) -> tuple[int, int, int] | None:
    """A numeric version tuple, or None when the text is not one."""
    match = re.fullmatch(
        _VERSION_PATTERN, str(text if text is not None else "").strip()
    )
    if match is None:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _version_text(parts: tuple[int, int, int]) -> str:
    return ".".join(str(part) for part in parts)


def _one_line(text: Any) -> str:
    return " ".join(str(text if text is not None else "").split())


def _pick_asset(assets: Any) -> dict[str, Any] | None:
    """The first asset whose name is an engine archive."""
    if not isinstance(assets, list):
        return None
    for asset in assets:
        if not isinstance(asset, dict):
            continue
        name = str(asset.get("name") or "").strip()
        lowered = name.lower()
        if "hyper" not in lowered:
            continue
        if not lowered.endswith(_ASSET_SUFFIXES):
            continue
        return asset
    return None


def _lane_from(name: str) -> str:
    match = re.search(_LANE_PATTERN, name, re.IGNORECASE)
    return match.group(1).lower() if match is not None else ""


def parse_release(payload: dict) -> Release | None:
    """Parse one GitHub release object; None when it is not a usable release."""
    if not isinstance(payload, dict):
        return None
    tag = payload.get("tag_name")
    if not isinstance(tag, str):
        return None
    parts = _parse_version(tag)
    if parts is None:
        return None
    asset = _pick_asset(payload.get("assets"))
    if asset is None:
        return None
    name = str(asset.get("name") or "").strip()
    url = str(
        asset.get("browser_download_url") or asset.get("url") or ""
    ).strip()
    if not name or not url:
        return None
    body = payload.get("body")
    notes = body if isinstance(body, str) else ""
    published = payload.get("published_at")
    published_at = published if isinstance(published, str) else ""
    return Release(
        version=_version_text(parts),
        lane=_lane_from(name),
        notes=notes,
        asset_url=url,
        asset_name=name,
        published_at=published_at,
    )


def _default_fetch(url: str) -> tuple[int, str]:
    """A short real GET; only ever reached from an explicit check."""
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/vnd.github+json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            status = int(response.status)
            text = response.read().decode("utf-8", errors="replace")
            return status, text
    except urllib.error.HTTPError as exc:
        return int(exc.code), ""


def _default_fetch_bytes(url: str) -> bytes:
    """A short real GET of an asset, only after the user said yes."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return response.read()


def _unavailable(current_version: str, reason: str) -> CheckResult:
    return CheckResult(
        state="unavailable",
        release=None,
        current_version=current_version,
        message=f"update check unavailable: {_one_line(reason)}",
    )


def check(current_version: str, fetch: Fetch | None = None) -> CheckResult:
    """Compare the newest published release with ``current_version``.

    Any network error, non-200 answer or unparsable payload becomes
    ``unavailable`` with the reason; this function never raises for the UI.
    """
    current_text = str(current_version if current_version is not None else "").strip()
    current_parts = _parse_version(current_text)
    if current_parts is None:
        return _unavailable(current_text, "the running version is not a version")

    getter = fetch if fetch is not None else _default_fetch
    url = REPOSITORY_API + "/releases/latest"
    try:
        status, text = getter(url)
    except Exception as exc:  # noqa: BLE001 - the reason is the message
        return _unavailable(current_text, f"network error: {exc}")

    if int(status) != 200:
        return _unavailable(current_text, f"the server answered {int(status)}")

    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return _unavailable(current_text, "the answer was not JSON")

    release = parse_release(payload)
    if release is None:
        return _unavailable(current_text, "the answer was not a release")

    current_by_text = _version_text(current_parts)
    released_parts = _parse_version(release.version)
    if released_parts is not None and released_parts > current_parts:
        return CheckResult(
            state="newer",
            release=release,
            current_version=current_by_text,
            message=f"new version {release.version}, download and update",
        )
    message = f"engine {current_by_text} is up to date"
    if released_parts is not None and released_parts < current_parts:
        message += f" (newest published is {release.version})"
    return CheckResult(
        state="current",
        release=release,
        current_version=current_by_text,
        message=message,
    )


def download(
    release: Release,
    target_dir: Any,
    fetch_bytes: FetchBytes | None = None,
) -> Path:
    """Fetch one release asset into ``target_dir``; refuse an existing path."""
    if not isinstance(release, Release):
        raise ReleaseError("no release was given")
    if not release.asset_url or not release.asset_name:
        raise ReleaseError("the release has no engine archive")
    target = Path(str(target_dir)) / Path(release.asset_name).name
    if target.exists():
        raise ReleaseError(f"{target} already exists; nothing was downloaded")

    getter = fetch_bytes if fetch_bytes is not None else _default_fetch_bytes
    try:
        data = getter(release.asset_url)
    except Exception as exc:  # noqa: BLE001 - the reason is the message
        raise ReleaseError(f"the download failed: {exc}") from exc
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    except OSError as exc:
        raise ReleaseError(f"{target} could not be written: {exc}") from exc
    return target


__all__ = [
    "CheckResult",
    "REPOSITORY_API",
    "Release",
    "ReleaseError",
    "TIMEOUT_SECONDS",
    "USER_AGENT",
    "check",
    "download",
    "parse_release",
]
