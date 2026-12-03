"""The build compatibility profile the Build page shows.

A profile is the human answer to "what will this build be and will it run
here?".  It is not a second command writer: ``plan.plan()`` still owns the
configure command, the blockers and the notes.  This module names the result
and gives one verdict sentence, so the owner never has to read compiler flags.

The profile is derived, not edited: this PC, the resolved lanes, the chosen
toolkit, the generator and the CPU floor.  That keeps one source of truth and
means a saved profile cannot drift from the build it describes.
"""

from __future__ import annotations

from dataclasses import dataclass

from hyperlab import plan


@dataclass(frozen=True)
class Profile:
    """One resolved build, named and judged for this PC."""

    key: str
    name: str
    target_os: str
    lanes: tuple[int, ...]
    toolkit: str
    generator: str
    cpu_floor: str
    artifact: str
    verdict: str
    sentence: str


def _host_lane(host: plan.Host) -> int | None:
    text = plan._lane_from_cc(host.gpu_cc)
    try:
        return int(text) if text else None
    except ValueError:
        return None


def _lane_words(lanes: tuple[int, ...]) -> str:
    if not lanes:
        return "no lane"
    return ", ".join(f"sm_{lane}" for lane in lanes)


def compatibility(host: plan.Host, current: plan.Plan) -> tuple[str, str]:
    """The verdict word and one sentence for a resolved plan."""
    here = _host_lane(host)
    if here is None:
        return (
            "no card",
            "no NVIDIA card was detected, so this build was not checked against one",
        )
    if current.blockers:
        return "refused", current.blockers[0]
    lanes = tuple(plan.arch_bases(current.arch))
    if here in lanes:
        return (
            "runs here",
            f"this build is for {_lane_words(lanes)}, and this PC's card is sm_{here}",
        )
    return (
        "other card",
        f"this build is for {_lane_words(lanes)}; this PC's card is sm_{here}, "
        "so this binary is for another PC",
    )


def current(host: plan.Host, current_plan: plan.Plan) -> Profile:
    """Name the resolved build and judge it for this PC."""
    lanes = tuple(plan.arch_bases(current_plan.arch))
    target_os = plan._host_os(host)
    toolkit = current_plan.toolkit or "auto"
    floor = current_plan.floor or "native"
    verdict, sentence = compatibility(host, current_plan)
    name = f"{_lane_words(lanes)}, CUDA {toolkit}, {floor}"
    if current_plan.bundle:
        name = f"bundle: {_lane_words(lanes)}, {floor}"
    if current_plan.target and current_plan.target != target_os:
        name = f"{current_plan.target} {name}"
    key = f"{target_os}-{'+'.join(str(lane) for lane in lanes) or 'none'}"
    return Profile(
        key=key,
        name=name,
        target_os=str(current_plan.target or target_os),
        lanes=lanes,
        toolkit=toolkit,
        generator=current_plan.generator,
        cpu_floor=floor,
        artifact=current_plan.exe_path,
        verdict=verdict,
        sentence=sentence,
    )


__all__ = ["Profile", "compatibility", "current"]
