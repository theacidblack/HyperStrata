#!/usr/bin/env bash
# tests/run/precommit.sh - the hook entry point on Linux and macOS.
#   tests/run/precommit.sh           the whole fast suite plus repository checks
#   tests/run/precommit.sh --quick   python tests only, for a tree that is not built yet
set -u
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${1:-}" = "--quick" ]; then
    exec "$here/hyper-tests.sh" -p
fi
exec "$here/hyper-tests.sh" -p
