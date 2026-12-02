#!/bin/sh
# HyperStrata lab for Linux. Hands over to launcher/newlab.sh, the Python lab.
# One lab, one entry per OS.
#
# Env: LAB_HOME points the lab data folder (default: hyper-lab beside dev/).

set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

# Linux pins the experts it holds in RAM. Without the limit they stay in the
# file cache and get slower, but the run still works. The lab and the engine
# inherit it. macOS has no locked-memory limit like this, so it is not asked
# and no failure line is printed there.
case "$(uname -s 2>/dev/null || echo unknown)" in
    Darwin) ;;
    *)
        ulimit -l unlimited 2>/dev/null ||
            printf 'hyper_lab: could not raise the locked memory limit, experts stay in the file cache\n' >&2
        ;;
esac

exec bash "$here/launcher/newlab.sh" "$@"
