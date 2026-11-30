# tests/run/precommit.ps1 - the hook entry point.  Runs the whole fast suite plus the repository
# checks, and exits non-zero on the first thing that would let slop through.
#
#   git config core.hooksPath .githooks        (once, if the repository uses the hook)
#   .\tests\run\precommit.ps1
#
# `-Quick` skips the compiled tests, for a machine that has not built the tree yet.
param([switch]$Quick)

$here = Split-Path -Parent $PSCommandPath
$panel = Join-Path $here "hyper-tests.ps1"

if ($Quick) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File $panel -Precommit -Quiet
    exit $LASTEXITCODE
}
& powershell -NoProfile -ExecutionPolicy Bypass -File $panel -Precommit
exit $LASTEXITCODE
