# HyperStrata lab - theme, palette and text helpers.
# Low-key black field, orange and amber, thin edges, no noise.

$script:Accent  = "224;164;88"
$script:Accent2 = "146;138;128"
$script:Ok      = "106;190;140"
$script:Warn    = "230;180;90"
$script:Bad     = "216;120;120"
$script:Text    = "232;226;216"
$script:Log     = "196;186;172"
$script:Muted   = "146;138;128"
$script:Dim     = "78;70;60"
$script:SelBg   = "40;36;32"

function C([string]$rgb, [string]$text) {
    if (-not $script:Ansi) { return "$text" }
    return "$script:E[38;2;${rgb}m$text$script:E[0m"
}
function CB([string]$rgb, [string]$text) {
    if (-not $script:Ansi) { return "$text" }
    return "$script:E[1m$script:E[38;2;${rgb}m$text$script:E[0m"
}
function BG([string]$bg, [string]$text, [string]$fg) {
    if (-not $script:Ansi) { return "$text" }
    return "$script:E[48;2;${bg}m$script:E[38;2;${fg}m$text$script:E[0m"
}
function Vis([string]$s) { return [regex]::Replace($s, "$([char]27)\[[0-9;]*m", "") }

# Pad or trim to exactly $n visible characters. Escape sequences are preserved.
function Fit([string]$s, [int]$n) {
    if ($null -eq $s) { $s = "" }
    $vis = Vis $s
    if ($vis.Length -eq $n) { return $s }
    if ($vis.Length -lt $n) { return $s + (" " * ($n - $vis.Length)) }
    $sb = New-Object System.Text.StringBuilder
    $count = 0; $i = 0
    while ($i -lt $s.Length -and $count -lt $n) {
        if ($s[$i] -eq $script:E) {
            $j = $i
            while ($j -lt $s.Length -and $s[$j] -ne "m") { [void]$sb.Append($s[$j]); $j++ }
            if ($j -lt $s.Length) { [void]$sb.Append("m"); $j++ }
            $i = $j
        } else {
            [void]$sb.Append($s[$i]); $count++; $i++
        }
    }
    [void]$sb.Append("$script:E[0m")
    return $sb.ToString()
}

function PadT([string]$s, [int]$n) {
    if ($null -eq $s) { $s = "" }
    if ($s.Length -ge $n) { return $s.Substring(0, $n) }
    return $s + (" " * ($n - $s.Length))
}

function Row-Sel([string]$plain, [int]$width) {
    if (-not $script:Ansi) { return (PadT $plain $width) }
    return "$script:E[48;2;$($script:SelBg)m$script:E[38;2;$($script:Text)m" + (PadT $plain $width) + "$script:E[0m"
}

function Mute([string]$text) { return (C $script:Muted $text) }
function KC([string]$key) { return (CB $script:Accent2 $key) }
function Hints($pairs) {
    $s = ""
    foreach ($p in $pairs) { $s += (KC $p[0]) + (Mute (" " + $p[1] + "  ")) }
    return $s
}

function Hsl([double]$h, [double]$s, [double]$l) {
    $c = (1 - [Math]::Abs(2 * $l - 1)) * $s
    $hp = $h / 60.0
    $x = $c * (1 - [Math]::Abs(($hp % 2) - 1))
    $r = 0.0; $g = 0.0; $b = 0.0
    if ($hp -lt 1) { $r = $c; $g = $x }
    elseif ($hp -lt 2) { $r = $x; $g = $c }
    elseif ($hp -lt 3) { $g = $c; $b = $x }
    elseif ($hp -lt 4) { $g = $x; $b = $c }
    elseif ($hp -lt 5) { $r = $x; $b = $c }
    else { $r = $c; $b = $x }
    $m = $l - $c / 2
    $ri = [int][Math]::Round(($r + $m) * 255)
    $gi = [int][Math]::Round(($g + $m) * 255)
    $bi = [int][Math]::Round(($b + $m) * 255)
    if ($ri -lt 0) { $ri = 0 }; if ($ri -gt 255) { $ri = 255 }
    if ($gi -lt 0) { $gi = 0 }; if ($gi -gt 255) { $gi = 255 }
    if ($bi -lt 0) { $bi = 0 }; if ($bi -gt 255) { $bi = 255 }
    return "$ri;$gi;$bi"
}

# Border gradient: deep orange to amber. One table per process.
$script:Pal = @()
for ($i = 0; $i -lt 64; $i++) {
    $t = $i / 63.0
    $g = [int](46 + 54 * $t)
    $script:Pal += ("$g;" + [int]($g * 0.92) + ";" + [int]($g * 0.82))
}
