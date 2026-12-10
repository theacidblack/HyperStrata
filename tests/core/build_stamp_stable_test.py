"""The build stamp must not carry clock time, or every configure forces a relink.

Fails on revert: with "%H:%M:%S" in the TIMESTAMP format, configure_file rewrites
hyper_build_stamp.hpp on every configure, so even a no-change build press recompiles
the version files and relinks the whole engine (2026-12-10).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]


def main() -> int:
    s = Suite("build_stamp_stable")
    cmake = (DEV / "CMakeLists.txt").read_text(encoding="utf-8")
    s.check('string(TIMESTAMP HYPER_BUILD_STAMP_UTC "%Y-%m-%d" UTC)' in cmake,
            "stamp timestamp is date-only")
    s.check("%H:%M:%S" not in cmake, "no clock time in the stamp format")
    s.check("configure_file(${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/build_stamp.hpp.in" in cmake,
            "stamp still reaches code through the generated header")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
