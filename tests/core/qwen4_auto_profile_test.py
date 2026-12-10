"""tests/core/qwen4_auto_profile_test.py - the bundled expert profile auto-load arm.

HYPER_QWEN4_AUTO_EXPERT_PROFILE (on by default; the exact word 0 is the cold
start) auto-loads the bundled profiles/qwen4exp-40x256.prof (executable
directory first, then the working directory) through the existing v1
read_profile(), only when no explicit --expert-profile was given and the shape
is 40 or 41 layers with 256 experts.  Unset or any other word leaves it on.
The bundled path stays a local: opt_.profile is never assigned it, so
save_profile() cannot overwrite the bundle and heat_path_ cannot derive from it.

Fails when the arm stops being on-except-exact-0, when the shape gate loosens,
when the search order flips, when read_profile() stops being reused, when the
bundled path is assigned to opt_.profile, when explicit-wins ordering moves,
or when the --defaults / --help rows go away.

Source-shape only: no card, no model, no .prof file, no build.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_auto_profile")
    load = (SRC / "runtime/engine/load.cpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    # The auto-load segment: after the explicit-profile block, before the heat read.
    start = load.index("// Bundled expert profile, on by default")
    seg = load[start:load.index("// The heat map, read before", start)]
    explicit_at = load.rfind("if (!opt_.profile.empty()) {", 0, start)
    heat_at = load.index("load_heat_map(heat_path_", start)

    # --- the arm: one name, on unless the exact word "0", which is the cold start.
    s.eq(seg.count('std::getenv("HYPER_QWEN4_AUTO_EXPERT_PROFILE")'), 1,
         "the loader reads the arm's name exactly once, in the auto-load block")
    s.has(seg, "const bool auto_on = !(auto_arm != nullptr && auto_arm[0] == '0' && auto_arm[1] == '\\0');",
          "unset or any other word leaves it on; only the exact word 0 keeps the cold start")
    s.lacks(seg, "auto_arm[0] == '1'",
            "the retired exact-1 arming word is gone: it would leave an unset variable cold")
    s.has(defaults, "inline constexpr bool kEnvAutoExpertProfileDefault = true;",
          "the compiled default is on, so a run with the variable unset auto-loads")
    d_at = defaults.index("inline std::string default_auto_expert_profile")
    d_fn = defaults[d_at:defaults.index("\n}\n", d_at)]
    s.has(d_fn, "static_assert(kEnvAutoExpertProfileDefault,",
          "the --defaults reader pins the on default beside the constant")
    s.has(d_fn, "return default_on_off(kEnvAutoExpertProfileDefault);",
          "the printed default is the constant's own answer, not a shell read")
    s.lacks(d_fn, "getenv", "the --defaults reader never reads the live environment")

    # --- explicit wins, and the shape gate is the file's own name.
    s.check(0 <= explicit_at < start < heat_at,
            "the auto-load sits after the explicit-profile block and before the heat read")
    s.has(seg, "if (opt_.profile.empty()) {",
          "the auto-load runs only when no explicit profile was given")
    s.has(seg, "((int) layers_.size() == 40 || (int) layers_.size() == 41) && n_expert_ == 256;",
          "the shape gate is 40 or 41 layers with 256 experts")
    s.has(seg, "if (auto_on && shape_ok) {",
          "the arm and the shape gate both hold before any file is touched")

    # --- search order: executable dir profiles/ first, working directory second.
    s.has(seg, "GetModuleFileNameW(nullptr, exe_buf, MAX_PATH)",
          "Windows resolves the executable directory through the module path")
    s.has(seg, 'readlink("/proc/self/exe"',
          "Linux resolves the executable directory through /proc/self/exe")
    s.has(seg, 'const char* bundled_name = "qwen4exp-40x256.prof";',
          "the bundled file's name is the 40x256 profile")
    exe_cand = seg.index('(std::filesystem::path(exe_dir) / "profiles" / bundled_name).string();')
    guard_at = seg.index("if (bundled_profile.empty()) {", exe_cand)
    cwd_cand = seg.index('(cwd / "profiles" / bundled_name).string();')
    s.check(exe_cand < guard_at < cwd_cand,
            "the executable directory wins; the working directory is only tried when it found nothing")
    s.has(seg, "std::filesystem::current_path(cwd_ec)",
          "the working-directory candidate is the current path, taken without throwing")
    s.eq(seg.count("if (readable(cand)) bundled_profile = cand;"), 2,
         "first readable file wins, in both search places")

    # --- reuse: the existing v1 reader, the existing any>0 state rule, one line.
    s.has(seg, "read_profile(bundled_profile, (int) layers_.size(), n_expert_, prior_);",
          "the bundled file is read by the explicit path's own read_profile, into prior_")
    s.lacks(seg, "read_profile2", "the bundled v1 file never takes the identity-keyed v2 path")
    s.has(seg, "profile_state_ = any ? 1 : 3;",
          "an all-zero bundled file seeds nothing, exactly as an explicit v1 file does")
    s.has(seg, "auto-loaded built-in expert profile",
          "the load line names the bundle as the source, not a user file")

    # --- the write-back trap: the bundled path is a local, never opt_.profile.
    s.has(seg, "std::string bundled_profile;",
          "the bundled path lives in a local only")
    s.lacks(seg, "opt_.profile =",
            "opt_.profile is never assigned the bundled path (save_profile would overwrite it)")
    s.lacks(seg, "heat_path_ =",
            "heat_path_ is never derived from the bundled path")

    # --- mismatch or unreadable is a silent cold start, never a refusal.
    s.lacks(seg, "std::exit", "a missing or unreadable bundle never exits the load")
    s.lacks(seg, "throw", "a missing or unreadable bundle never throws out of the load")

    # --- registered where every arm must be.
    s.has(defaults, '{"auto-expert-profile", default_auto_expert_profile,',
          "the arm has a --defaults row")
    s.has(defaults, "HYPER_QWEN4_AUTO_EXPERT_PROFILE=0", "the --defaults row names the off word")
    s.has(defaults, "qwen4exp-40x256.prof", "the --defaults row names the bundled file")
    s.has(main_cpp, "HYPER_QWEN4_AUTO_EXPERT_PROFILE", "the arm has a --help line")
    s.has(main_cpp, "auto-loads the bundled profiles/qwen4exp-40x256.prof",
          "the --help line says the on default loads it")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
