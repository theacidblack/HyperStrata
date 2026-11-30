# HyperStrata lab - theme, palette and text helpers.
#
# The lab paints text only. It never fills the screen with an opaque colour, so
# the terminal keeps its own background: a theme colour, a picture, acrylic or
# transparency all show through. The one exception is a selected row and an
# active tab, which need a filled bar to be legible on any background.
#
# Seven tokens. Amber marks the current thing and nothing else. Everything else
# is a neutral grey that reads on a dark terminal. There is no green: a state
# word carries the meaning, and a positive state is simply brighter text.

$script:Bg      = "0;0;0"
$script:Accent  = "226;171;90"
$script:Accent2 = "150;158;166"
$script:Ok      = "198;198;198"
$script:Warn    = "224;196;120"
$script:Bad     = "214;120;110"
$script:Text    = "226;226;226"
$script:Log     = "180;184;190"
$script:Muted   = "138;138;138"
# Chrome text a user reads (clock, chevrons, counts) is 4.9:1 on black. The
# old 92 was 3.14:1, below the 4.5:1 floor. Rules keep the quieter tone.
$script:Dim     = "122;122;122"
$script:RuleLine = "92;92;92"
$script:SelBg   = "46;40;32"

function C([string]$rgb, [string]$text) {
    if (-not $script:Ansi) { return "$text" }
    return "$script:E[38;2;${rgb}m$text$script:E[39m"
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
# A trimmed line ends in three dots so a hard cut never looks like a bug.
function Fit([string]$s, [int]$n) {
    if ($n -lt 0) { $n = 0 }
    if ($null -eq $s) { $s = "" }
    $vis = Vis $s
    if ($vis.Length -eq $n) { return $s }
    if ($vis.Length -lt $n) { return $s + (" " * ($n - $vis.Length)) }
    $take = $n
    $tail = ""
    if ($n -ge 4) { $take = $n - 3; $tail = "..." }
    $sb = New-Object System.Text.StringBuilder
    $count = 0; $i = 0
    while ($i -lt $s.Length -and $count -lt $take) {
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
    [void]$sb.Append($tail)
    return $sb.ToString()
}

function PadT([string]$s, [int]$n) {
    if ($null -eq $s) { $s = "" }
    if ($s.Length -ge $n) { return $s.Substring(0, $n) }
    return $s + (" " * ($n - $s.Length))
}

# Right-align plain text inside $n cells. Longer text is cut from the left.
function PadL([string]$s, [int]$n) {
    if ($null -eq $s) { $s = "" }
    if ($s.Length -ge $n) { return $s.Substring($s.Length - $n) }
    return (" " * ($n - $s.Length)) + $s
}

# A selected row is the only filled row, so it never relies on colour alone.
# The fill is explicit because a selection must show on every terminal
# background.
#
# The bar takes the cells it is given, and only those cells:
#   - a full-width row (the caller passes the layout inner width) is inset one
#     cell from each frame edge, so its left and right margins are both 1;
#   - a row inside a column keeps that one-cell inset on both sides, so at
#     least one empty cell sits between the bar and the divider after it.
# Get-Layout publishes the inner width, so no caller has to change.
function Row-Sel([string]$plain, [int]$width) {
    $fill = $width
    if ($script:RowInner -gt 0 -and $width -lt $script:RowInner) { $fill = [Math]::Max(1, $width - 2) }
    if (-not $script:Ansi) { return (" " + (PadT $plain $fill)) }
    return " $script:E[48;2;$($script:SelBg)m$script:E[38;2;$($script:Text)m" + (PadT $plain $fill) + "$script:E[0m"
}

function Mute([string]$text) { return (C $script:Muted $text) }
function KC([string]$key) { return (CB $script:Text $key) }

# One left margin and one label column for every screen. A section title, a
# label and a list row all start at the same cell, so the eye can run straight
# down the page instead of hunting for each block. The label column is 12 cells
# and a value follows two spaces later, at cell 16: a 10-cell label no longer
# runs into its value, and a 12-cell label is not cut.
$script:Gutter = 2
$script:LabelW = 12

function Pad([string]$text) { return (" " * $script:Gutter) + $text }

function Section([string]$title, [string]$right = "") {
    $s = (" " * $script:Gutter) + (CB $script:Text $title)
    if ($right) { $s += (" " * 2) + (Mute $right) }
    return $s
}

function Field([string]$label, [string]$value) {
    return (" " * $script:Gutter) + (Mute (PadT $label ($script:LabelW + 2))) + $value
}

# The cells left for a Field value on a row of $inner cells.
function Field-Room([int]$inner) {
    return [Math]::Max(8, $inner - $script:Gutter - $script:LabelW - 2)
}

# One log line as screen rows, coloured by kind. The Server tail and the Logs
# page use the same rule, so one line never looks different in two places.
function Get-LogLineCol([string]$line) {
    # The server's own lines carry a tag in the ten cells after the margin, so the tag, not a
    # sentence, says what the line is.
    if ("$line" -match '(?i)\bfatal\b|\berror\b|\bfailed\b|out of memory|cannot ') { return $script:Bad }
    if ("$line" -match '^\s*err\s') { return $script:Bad }
    if ("$line" -match '^\s*\[WARN\]|^\s*warn\s') { return $script:Warn }
    if ("$line" -match '^\s*note\s') { return $script:Muted }
    if ("$line" -match '^\s*\[stage\]|^\s*(load|info|ready|done)\s') { return $script:Text }
    return $script:Log
}

# A log line keeps its own colour on the words and gives every number the accent, so a value
# never hides inside a grey sentence. The rule is the server's: a number, not a digit inside a
# word or an address (q4_0, v1 and 127.0.0.1 stay plain).
#
# The tag, when the line has one, is steel: it is the one word that says what the line is, and
# it sits at the same cell on every line, so the eye can run down the column.
function Style-LogText([string]$text, [string]$rgb) {
    if (-not $script:Ansi -or -not "$text") { return "$text" }
    $lead = ""
    if ($text.Length -gt 9 -and $text.StartsWith("  ") -and $text.Substring(2, 6) -match '^[a-z]+ *$') {
        $lead = C $script:Accent2 $text.Substring(2, 6)
        $text = $text.Substring(8)
    }
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append($lead)
    $last = 0
    foreach ($m in [regex]::Matches("$text", '(?<![\w.:/-])\d[\d,]*(?:\.\d+)?%?(?![\w.:/-])')) {
        if ($m.Index -gt $last) { [void]$sb.Append((C $rgb $text.Substring($last, $m.Index - $last))) }
        [void]$sb.Append((C $script:Accent $m.Value))
        $last = $m.Index + $m.Length
    }
    if ($last -lt $text.Length) { [void]$sb.Append((C $rgb $text.Substring($last))) }
    return $sb.ToString()
}

# Break one log line into rows at word boundaries. A continuation starts at the
# same cell, so a wrapped line reads as one line, not as two. A word longer than
# the pane is cut, which is the only safe option for a path.
function Split-LogText([string]$s, [int]$w) {
    if ($w -lt 4) { $w = 4 }
    $t = "$s".Replace("`t", "    ").TrimEnd()
    if ($t.Length -le $w) { return @($t) }
    $out = New-Object System.Collections.ArrayList
    $rest = $t
    while ($rest.Length -gt $w) {
        $cut = $rest.LastIndexOf(" ", [Math]::Min($w, $rest.Length - 1))
        if ($cut -lt 1) { $cut = $w }
        [void]$out.Add($rest.Substring(0, $cut).TrimEnd())
        $rest = $rest.Substring($cut).TrimStart()
    }
    [void]$out.Add($rest)
    return @($out)
}

# A key hint line. Pairs that do not fit are dropped, so a narrow window shows
# a shorter list instead of a cut glyph. The caller pads the row.
function Hints($pairs, [int]$width = 0) {
    $s = ""
    foreach ($p in $pairs) {
        $key = (KC $p[0])
        if ($p.Count -ge 3 -and "$($p[2])") { $key = (C $p[2] $p[0]) }
        $piece = $key + (Mute (" " + $p[1]))
        $try = $s
        if ($try) { $try += (Mute "   ") }
        $try += $piece
        if ($width -gt 0 -and (Vis $try).Length -gt $width) {
            if (-not $s) { return (Fit $piece $width) }
            return $s
        }
        $s = $try
    }
    return $s
}

# Wrap one styled hint line into at most two, at a space, without breaking an
# escape sequence. Kept for callers that cannot pass a width.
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

# Every finished line is written as-is: no background is injected, so the
# terminal background shows through. A reset ends each colour run.
function OnCanvas([string]$line) {
    return $line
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
# The result never exceeds $n cells.
function Trunc-End([string]$s, [int]$n) {
    if (-not $s) { return "" }
    if ($s.Length -le $n) { return $s }
    if ($n -lt 4) { return $s.Substring(0, $n) }
    $cut = $n - 4
    $sp = $s.LastIndexOf(" ", [Math]::Min($cut, $s.Length - 1))
    if ($sp -ge ($cut - 6) -and $sp -gt 0) { $cut = $sp }
    return $s.Substring(0, $cut).TrimEnd() + " ..."
}

# Border gradient: deep orange to amber. One table per process.
# The builder is a function on purpose: a top-level loop variable would land in
# the dot-source scope and could overwrite a lab global (an unscoped variable
# once replaced the $script:B glyph table, so every separator drew blank).
function New-PalTable {
    $out = @()
    for ($i = 0; $i -lt 64; $i++) {
        $t = $i / 63.0
        $g = [int](46 + 54 * $t)
        $out += ("$g;" + [int]($g * 0.92) + ";" + [int]($g * 0.82))
    }
    return $out
}
$script:Pal = @(New-PalTable)

# A quiet horizontal rule inside the body, so sections read without heavy bars.
function Rule([int]$width, [int]$indent = 2) {
    $n = [Math]::Max(0, $width - $indent)
    if ($n -le 0) { return "" }
    return (" " * $indent) + (C $script:RuleLine ([string]$script:B.H * $n))
}

# Scroll window math shared by every list: keep the selected item visible and
# report the visible slice so the page can print "5-24 of 60" when it scrolls.
function Win-Start([int]$sel, [int]$room, [int]$total) {
    if ($room -lt 1) { return 0 }
    if ($sel -lt $room) { return 0 }
    $first = $sel - $room + 1
    $max = [Math]::Max(0, $total - $room)
    if ($first -gt $max) { $first = $max }
    return $first
}

function Win-Label([int]$first, [int]$room, [int]$total) {
    if ($total -le $room) { return "" }
    $last = [Math]::Min($total, $first + $room)
    return (" " + ($first + 1) + "-" + $last + " of " + $total + " ")
}

# The same window, with the selection in the middle once it passes it: a long
# list scrolls under a cursor the eye can follow, instead of pinning it to the
# last row. Used by the editor's two panes.
function Win-Start-Mid([int]$sel, [int]$room, [int]$total) {
    if ($room -lt 1) { return 0 }
    if ($total -le $room) { return 0 }
    $first = $sel - [int][Math]::Floor($room / 2)
    $max = $total - $room
    if ($first -lt 0) { $first = 0 }
    if ($first -gt $max) { $first = $max }
    return $first
}

# A page whose body is longer than the window scrolls with one clamped offset.
# When it overflows, the last window row carries the visible slice, so the page
# says where it is without spending a second row on a title.
function Get-ScrolledBody($rows, [int]$height, [ref]$offset) {
    $list = @($rows)
    $total = $list.Count
    $room = $height
    if ($total -gt $height -and $height -gt 1) { $room = $height - 1 }
    $off = [int]$offset.Value
    $max = [Math]::Max(0, $total - $room)
    if ($off -gt $max) { $off = $max }
    if ($off -lt 0) { $off = 0 }
    $offset.Value = $off
    $out = New-Object System.Collections.ArrayList
    for ($i = $off; $i -lt ($off + $room) -and $i -lt $total; $i++) { [void]$out.Add($list[$i]) }
    if ($total -gt $height) { [void]$out.Add((Pad (Mute (Win-Label $off $room $total)))) }
    while ($out.Count -lt $height) { [void]$out.Add("") }
    return @($out)
}

# A row marker column keeps the cursor visible without colour.
function Marker([bool]$on) {
    if ($on) { return (C $script:Accent "  > ") }
    return "    "
}

function Cell([string]$text, [int]$w, [string]$col = "") {
    $t = PadT $text $w
    if ($col) { return (C $col $t) }
    return $t
}
