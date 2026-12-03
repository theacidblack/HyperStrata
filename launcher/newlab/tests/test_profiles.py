"""The compatibility profile: a name and one verdict for the resolved build."""

from __future__ import annotations

import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import plan  # noqa: E402
from hyperlab.services import profiles  # noqa: E402


def _host(cc: str = "8.6") -> plan.Host:
    return plan.Host(
        os="windows",
        gpu_cc=cc,
        cpu_isa="avx2",
        driver_cuda="13.4",
        toolkits=(plan.Toolkit("13.3", "C:/cuda", "nvcc.exe", (86, 89, 90, 100, 120)),),
    )


def test_the_profile_names_the_lane_the_toolkit_and_the_cpu() -> None:
    host = _host()
    resolved = plan.plan(plan.BuildRequest(arch="auto"), host)
    profile = profiles.current(host, resolved)
    assert profile.name == "sm_86, CUDA 13.3, native"
    assert profile.lanes == (86,)
    assert profile.verdict == "runs here"
    assert "sm_86" in profile.sentence
    assert profile.key == "windows-86"


def test_a_build_for_another_card_is_named_as_such() -> None:
    host = _host()
    resolved = plan.plan(plan.BuildRequest(arch="89"), host)
    profiles_ = profiles.current(host, resolved)
    assert profiles_.verdict == "other card"
    assert "sm_89" in profiles_.sentence
    assert "sm_86" in profiles_.sentence


def test_a_refused_plan_is_named_refused_with_its_first_reason() -> None:
    host = _host()
    resolved = plan.plan(plan.BuildRequest(arch="120", toolkit="12.4"), host)
    assert resolved.blockers
    profile = profiles.current(host, resolved)
    assert profile.verdict == "refused"
    assert profile.sentence == resolved.blockers[0]


def test_a_bundle_is_named_as_a_bundle() -> None:
    host = plan.Host(
        os="windows",
        gpu_cc="8.6",
        driver_cuda="13.4",
        toolkits=(
            plan.Toolkit("13.3", "C:/cuda13", "nvcc.exe", (86, 120)),
            plan.Toolkit("12.9", "C:/cuda12", "nvcc.exe", (60, 86)),
        ),
    )
    resolved = plan.plan(plan.BuildRequest(arch="60;120", bundle=True), host)
    profile = profiles.current(host, resolved)
    assert profile.name.startswith("bundle: ")
    assert "sm_60, sm_120" in profile.name


def test_a_pc_with_no_card_says_so() -> None:
    host = plan.Host(os="windows", gpu_cc="", toolkits=())
    resolved = plan.plan(plan.BuildRequest(arch="86"), host)
    word, sentence = profiles.compatibility(host, resolved)
    assert word == "no card"
    assert "no NVIDIA card" in sentence
