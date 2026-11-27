param(
    [Parameter(Mandatory = $true)][string]$Frame,
    [Parameter(Mandatory = $true)][string]$Out,
    [int]$FontSize = 13,
    [string]$Title = "HyperStrata lab",
    [switch]$Full,
    [string]$Font = "",
    [string]$RedactFrom = "",
    [string]$RedactTo = "",
    [string]$Background = "12;12;12",
    [string]$TitleBackground = "24;24;24"
)
# Turn one lab frame (the text hyper_lab.ps1 -Snapshot writes, with ANSI colour)
# into a PNG for the docs. No terminal is involved: every cell is drawn at the
# same pixel size, so the picture is the real grid of the screen.
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing
Add-Type -AssemblyName System.Windows.Forms

function Convert-Rgb([string]$spec, [int]$fallback) {
    if (-not $spec) { return $fallback }
    $p = $spec.Split(";")
    if ($p.Count -lt 3) { return $fallback }
    return ([int]$p[0] -shl 16) -bor ([int]$p[1] -shl 8) -bor [int]$p[2]
}

function Get-Visible([string]$s) {
    return [regex]::Replace($s, "$([char]27)\[[0-9;]*m", "")
}

$lines = @(Get-Content -LiteralPath $Frame -Encoding UTF8)
if ($lines.Count -eq 0) { throw "the frame file is empty" }
if ($RedactFrom) {
    $lines = @($lines | ForEach-Object { $_.Replace($RedactFrom, $RedactTo) })
}

$cols = 0
foreach ($l in $lines) { $v = (Get-Visible $l); if ($v.Length -gt $cols) { $cols = $v.Length } }

if (-not $Font) {
    $installed = @((New-Object System.Drawing.Text.InstalledFontCollection).Families | ForEach-Object { $_.Name })
    $Font = "Consolas"
    foreach ($want in @("Cascadia Mono", "Cascadia Code")) {
        if ($installed -contains $want) { $Font = $want; break }
    }
}
$style = [System.Drawing.FontStyle]::Regular
$fontObj = New-Object System.Drawing.Font($Font, $FontSize, $style, [System.Drawing.GraphicsUnit]::Pixel)

$probe = New-Object System.Drawing.Bitmap(8, 8)
$pg = [System.Drawing.Graphics]::FromImage($probe)
$cellW = [Math]::Ceiling($pg.MeasureString(("M" * 20), $fontObj).Width / 20)
$cellH = [Math]::Ceiling($fontObj.GetHeight($pg) * 1.06)
$pg.Dispose(); $probe.Dispose()

$padX = 18
$padY = 14
$titleH = 30
if ($Full) { $padX = 8; $padY = 8; $titleH = 0 }
$w = [int]($cols * $cellW + 2 * $padX)
$h = [int]($lines.Count * $cellH + 2 * $padY + $titleH)

$bmp = New-Object System.Drawing.Bitmap($w, $h)
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::ClearTypeGridFit
$g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::None

$bg = [System.Drawing.Color]::FromArgb((Convert-Rgb $Background 0x0C0C0C))
$bgBrush = New-Object System.Drawing.SolidBrush($bg)
$g.FillRectangle($bgBrush, 0, 0, $w, $h)

$tb = [System.Drawing.Color]::FromArgb((Convert-Rgb $TitleBackground 0x181818))
$tbBrush = New-Object System.Drawing.SolidBrush($tb)
$g.FillRectangle($tbBrush, 0, 0, $w, $titleH)

# Three window dots, then the title, so the picture reads as a window.
if (-not $Full) {
$dotY = [int]($titleH / 2 - 5)
foreach ($i in 0..2) {
    $col = @([System.Drawing.Color]::FromArgb(90, 90, 90), [System.Drawing.Color]::FromArgb(70, 70, 70), [System.Drawing.Color]::FromArgb(56, 56, 56))[$i]
    $db = New-Object System.Drawing.SolidBrush($col)
    $g.FillEllipse($db, (12 + $i * 16), $dotY, 10, 10)
    $db.Dispose()
}
$titleFont = New-Object System.Drawing.Font($Font, ([Math]::Max(10, $FontSize - 1)), $style, [System.Drawing.GraphicsUnit]::Pixel)
$titleBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(150, 150, 150))
$g.DrawString($Title, $titleFont, $titleBrush, 66, [int](($titleH - $titleFont.GetHeight($g)) / 2))
}

$defFg = [System.Drawing.Color]::FromArgb(226, 226, 226)
$fgBrush = New-Object System.Drawing.SolidBrush($defFg)
$bgCell = $null

$sgr = [regex]"$([char]27)\[([0-9;]*)m"
$row = 0
foreach ($line in $lines) {
    $y = [int]($padY + $titleH + $row * $cellH)
    $col = 0
    $pos = 0
    $fg = $defFg
    $bgr = $null
    $bold = $false
    $m = $sgr.Match($line, 0)
    while ($true) {
        $end = $line.Length
        if ($m.Success) { $end = $m.Index }
        if ($end -gt $pos) {
            $text = $line.Substring($pos, $end - $pos)
            $px = [int]($padX + $col * $cellW)
            if ($bgr) {
                $bb = New-Object System.Drawing.SolidBrush($bgr)
                $g.FillRectangle($bb, $px, $y, [int]($text.Length * $cellW), [int]$cellH)
                $bb.Dispose()
            }
            $useFont = $fontObj
            if ($bold) { $useFont = New-Object System.Drawing.Font($Font, $FontSize, [System.Drawing.FontStyle]::Bold, [System.Drawing.GraphicsUnit]::Pixel) }
            [System.Windows.Forms.TextRenderer]::DrawText($g, $text, $useFont,
                (New-Object System.Drawing.Point([int]$px, [int]$y)), $fg,
                ([System.Windows.Forms.TextFormatFlags]::NoPadding -bor [System.Windows.Forms.TextFormatFlags]::NoPrefix))
            if ($bold) { $useFont.Dispose() }
            $col += $text.Length
            $pos = $end
        }
        if (-not $m.Success) { break }
        $codes = @($m.Groups[1].Value.Split(";") | Where-Object { $_ -ne "" })
        $i = 0
        while ($i -lt $codes.Count) {
            $c = "$($codes[$i])"
            if ($c -eq "0") { $fg = $defFg; $bgr = $null; $bold = $false }
            elseif ($c -eq "1") { $bold = $true }
            elseif ($c -eq "22") { $bold = $false }
            elseif ($c -eq "39") { $fg = $defFg }
            elseif ($c -eq "49") { $bgr = $null }
            elseif ($c -eq "38" -and $i + 4 -lt $codes.Count -and "$($codes[$i+1])" -eq "2") {
                $fg = [System.Drawing.Color]::FromArgb([int]$codes[$i+2], [int]$codes[$i+3], [int]$codes[$i+4]); $i += 4
            }
            elseif ($c -eq "48" -and $i + 4 -lt $codes.Count -and "$($codes[$i+1])" -eq "2") {
                $bgr = [System.Drawing.Color]::FromArgb([int]$codes[$i+2], [int]$codes[$i+3], [int]$codes[$i+4]); $i += 4
            }
            $i++
        }
        $pos = $m.Index + $m.Length
        $m = $sgr.Match($line, $pos)
    }
    $row++
}

$dir = Split-Path -Parent $Out
if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
$bmp.Save($Out, [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose(); $bmp.Dispose()
Write-Output ("shot: " + $Out + " " + $w + "x" + $h)

