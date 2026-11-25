# HyperStrata lab - theme, palette and text helpers.
# Six tokens on a canvas we own. Amber marks the current thing and nothing else.

$script:Bg      = "24;22;20"
$script:Accent  = "224;164;88"
$script:Accent2 = "150;142;130"
$script:Ok      = "236;231;222"
$script:Warn    = "236;231;222"
$script:Bad     = "214;122;110"
$script:Text    = "236;231;222"
$script:Log     = "198;190;178"
$script:Muted   = "150;142;130"
$script:Dim     = "108;98;86"
$script:SelBg   = "66;59;51"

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
function KC([string]$key) { return (CB $script:Text $key) }
function Hints($pairs) {
    $s = ""
    foreach ($p in $pairs) { $s += (KC $p[0]) + (Mute (" " + $p[1] + "  ")) }
    return $s
}

# Wrap one styled hint line into at most two, at a space, without breaking an
# escape sequence. The caller fits and pads each line to the window width.
function Split-Hint([string]$s, [int]$w) {
    if (-not $s) { return @("") }
    if ((Vis $s).Length -le $w) { return @($s) }
    $i = 0; $count = 0; $last = -1
    while ($i -lt $s.Length -and $count -lt $w) {
        if ($s[$i] -eq $script:E) {
            $j = $i
            while ($j -lt $s.Length -and $s[$j] -ne "m") { $j++ }
            $i = [Math]::Min($j + 1, $s.Length)
            continue
        }
        if ($s[$i] -eq " ") { $last = $i }
        $i++; $count++
    }
    if ($last -lt 1) { return @($s) }
    return @($s.Substring(0, $last), ("  " + $s.Substring($last + 1)))
}

# Paint the canvas behind one finished line: every reset re-arms the background
# so fits, truncations and trailing cells all sit on the same field.
function OnCanvas([string]$line) {
    if (-not $script:Ansi) { return $line }
    $bg = "$script:E[48;2;$($script:Bg)m"
    $rst = "$script:E[0m"
    return $bg + ($line -replace [regex]::Escape($rst), ($rst + $bg)) + $rst
}

# Middle ellipsis at a separator, for paths: keeps the drive and the last two
# segments.
function Trunc-Path([string]$p, [int]$n) {
    if (-not $p) { return "" }
    if ($p.Length -le $n) { return $p }
    $parts = @($p -split '[\\/]' | Where-Object { $_ -ne "" })
    if ($parts.Count -ge 3) {
        $tail = $parts[$parts.Count - 2] + "\" + $parts[$parts.Count - 1]
        $head = $parts[0] + "\...\"
        $cand = $head + $tail
        if ($cand.Length -le $n) { return $cand }
    }
    if ($n -lt 8) { return $p.Substring(0, $n) }
    return $p.Substring(0, 4) + "\..." + $p.Substring($p.Length - ($n - 8))
}

# Tail ellipsis on a word boundary when one is close, for names and labels.
function Trunc-End([string]$s, [int]$n) {
    if (-not $s) { return "" }
    if ($s.Length -le $n) { return $s }
    if ($n -lt 4) { return $s.Substring(0, $n) }
    $cut = $n - 3
    $sp = $s.LastIndexOf(" ", [Math]::Min($cut, $s.Length - 1))
    if ($sp -ge ($cut - 6) -and $sp -gt 0) { $cut = $sp }
    return $s.Substring(0, $cut).TrimEnd() + " ..."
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
