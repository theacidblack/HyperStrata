#!/bin/sh
# HyperStrata lab for Linux. The same TUI as hyper_lab.bat, started through
# PowerShell 7. One lab code, one launcher per OS.
#
# Needs PowerShell 7: https://learn.microsoft.com/powershell/scripting/install/installing-powershell-on-linux
# Env: LAB_HOME points the lab's data folder (default: the folder next to dev/).

set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$here"

if ! command -v pwsh >/dev/null 2>&1; then
    printf 'hyper_lab: PowerShell 7 is required.\n' >&2
    printf 'hyper_lab: https://learn.microsoft.com/powershell/scripting/install/installing-powershell-on-linux\n' >&2
    exit 1
fi

# Linux pins the experts it holds in RAM. Without the limit they stay in the file
# cache and get slower, but the run still works. The lab and the engine inherit it.
ulimit -l unlimited 2>/dev/null ||
    printf 'hyper_lab: could not raise the locked memory limit, experts stay in the file cache\n' >&2

exec pwsh -NoProfile -File "$here/launcher/legacy/hyper_lab.ps1" "$@"
