#!/bin/bash
# HyperStrata lab for macOS. Double-click this file in Finder.
# Hands over to launcher/newlab.command, then newlab.sh: one code path.

set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

exec bash "$here/launcher/newlab.command" "$@"
