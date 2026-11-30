#!/bin/bash
# macOS double-click form. One code path: hand over to newlab.sh.
set -eu
cd "$(dirname "$0")"
exec ./newlab.sh "$@"
