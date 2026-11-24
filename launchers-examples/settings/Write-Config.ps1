# Writes a run config for one example launcher.
#
# The template keeps placeholders instead of paths, so this folder holds no absolute path and
# works from any install location.  The launcher passes the paths it found at run time.
# A non-vision launcher drops the template's vision section.

param(
    [Parameter(Mandatory = $true)][string]$Template,
    [Parameter(Mandatory = $true)][string]$Out,
    [Parameter(Mandatory = $true)][string]$Engine,
    [Parameter(Mandatory = $true)][string]$Root,
    [Parameter(Mandatory = $true)][string]$Model,
    [Parameter(Mandatory = $true)][string]$Tokenizer,
    [Parameter(Mandatory = $true)][string]$Name,
    [Parameter(Mandatory = $true)][string]$Title,
    [string]$Ctx = "131072",
    [string]$Batch = "2048",
    [string]$Window = "8",
    [switch]$Vision,
    [string]$VisionExe = "",
    [string]$Mmproj = ""
)

$ErrorActionPreference = "Stop"

$cfg = Get-Content -Raw -LiteralPath $Template | ConvertFrom-Json
$values = @{
    "@MODEL@" = $Model
    "@CTX@"   = $Ctx
    "@BATCH@" = $Batch
    "@WINDOW@" = $Window
    "@ENGINE@" = $Engine
    "@ROOT@" = $Root
    "@TOKENIZER@" = $Tokenizer
}
$cfg.args = @($cfg.args | ForEach-Object { if ($values.ContainsKey($_)) { $values[$_] } else { $_ } })
$cfg.exe = $Engine
$cfg.cwd = $Root
$cfg.tokenizer = $Tokenizer
$cfg.model_name = $Name
$cfg.display_name = $Title

if ($Vision) {
    if (-not (Test-Path -LiteralPath $Mmproj)) { throw "missing mmproj file: $Mmproj" }
    $cfg.vision.exe = $VisionExe
    $cfg.vision.mmproj = $Mmproj
    $cfg.vision.model = $Model
} else {
    $cfg.PSObject.Properties.Remove("vision")
}

$cfg | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $Out -Encoding UTF8
