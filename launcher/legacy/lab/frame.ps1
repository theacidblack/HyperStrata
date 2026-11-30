# HyperStrata lab - terminal size, frame assembly, header and diff paint.
#
# Frame shape (H rows):
#   0        header: product, page, status pill
#   1        tab bar, with the settings tab pinned to the far right
#   2        thin rule
#   3..H-3   page body
#   H-2      key hints for this page
#   H-1      status line: the newest toast, or the lab clock
#
# No row is filled with a background colour, so the terminal's own background
# shows through the whole frame.

$script:TermW = 0
$script:TermH = 0
$script:TermError = $false

function Get-Term {
    if ($script:ForceW -gt 0 -and $script:ForceH -gt 0) {
        return @{ W = [int]$script:ForceW; H = [int]$script:ForceH }
    }
    # Keep the last size that read cleanly. A resize can make WindowWidth or
    # WindowHeight throw for a moment; falling back to 100x44 then would paint
    # the wrong grid and wrap. The last good size is the only safe fallback.
    $w = [int]$script:TermW
    $h = [int]$script:TermH
    if ($w -lt 1) { $w = 100 }
    if ($h -lt 1) { $h = 44 }
    if (-not [Console]::IsOutputRedirected) {
        try {
            $nw = [Console]::WindowWidth
            $nh = [Console]::WindowHeight
            if ($nw -ge 1) { $w = $nw }
            if ($nh -ge 1) { $h = $nh }
        } catch {
            $script:TermError = $true
        }
    }
    if ($w -lt 1) { $w = 100 }
    if ($h -lt 1) { $h = 44 }
    $script:TermW = $w
    $script:TermH = $h
    return @{ W = $w; H = $h }
}

# The one writer for the interactive frame. A test swaps TestCapture in and
# reads exactly the bytes Paint would have sent.
function Write-LabRaw([string]$s) {
    if ($null -ne $script:TestCapture) {
        [void]$script:TestCapture.Append($s)
        return
    }
    [Console]::Out.Write($s)
    [Console]::Out.Flush()
}

# A call that runs longer than a second must not look like a hang. The event
# loop's timed steps set a work item; one background timer redraws the status
# row with "working: <call> <n> s" until the call returns. It is muted text on
# the terminal's own background, the clock stays on the right, and a fresh
# toast still wins because the timer is never armed while one is showing.
$script:StatusTimer = $false
$script:WorkStatus = $null

function Start-LabStatusTimer {
    if ($script:StatusTimer) { return }
    try {
        if (-not ("Lab32.StatusTimer" -as [type])) {
            Add-Type -Namespace Lab32 -Name StatusTimer -MemberDefinition @"
private static System.Threading.Timer _t;
private static volatile bool _active;
private static string _name = "";
private static long _start;
private static int _w = 80;
private static int _h = 24;
private static string _muted = "";
private static string _reset = "";
private static object _gate = new object();
public static void Start() {
    if (_t == null) { _t = new System.Threading.Timer(Tick, null, 150, 150); }
}
public static void Begin(string name, long startTicks, int w, int h) {
    lock (_gate) {
        _name = name; _start = startTicks; _w = w; _h = h; _active = true;
    }
}
public static void End() {
    lock (_gate) { _active = false; }
}
private static void Tick(object s) {
    try {
        string name; long start; int w; int h;
        lock (_gate) {
            if (!_active) { return; }
            name = _name; start = _start; w = _w; h = _h;
        }
        long ms = (System.Diagnostics.Stopwatch.GetTimestamp() - start) * 1000L / System.Diagnostics.Stopwatch.Frequency;
        if (ms < 1000L) { return; }
        string text = "  working: " + name + " " + (ms / 1000L) + " s";
        int room = w - 8;
        if (room < 8) { return; }
        if (text.Length > room) { text = text.Substring(0, room); }
        string clock = System.DateTime.Now.ToString("HH:mm");
        System.Text.StringBuilder b = new System.Text.StringBuilder();
        b.Append((char)27); b.Append('['); b.Append(h); b.Append(";1H"); b.Append((char)27); b.Append("[2K");
        b.Append(_muted); b.Append(text); b.Append(_reset);
        int gap = w - text.Length - clock.Length - 1;
        if (gap > 0) { b.Append(' ', gap); }
        b.Append(clock).Append(' ');
        System.Console.Out.Write(b.ToString());
        System.Console.Out.Flush();
    } catch { }
}
"@ -ErrorAction Stop
        }
        [Lab32.StatusTimer]::Start()
        $script:StatusTimer = $true
    } catch { $script:StatusTimer = $false }
}

# One status row written before a modal Windows dialog opens. It uses the same
# shape as Paint's last row, so the dialog never sits on an apparently dead
# screen. The next Paint sees the row differ from Prev and repaints it.
function Show-StatusNow([string]$text) {
    if ($null -ne $script:TestCapture) { return }
    if (-not $script:Ansi -or -not $script:Lay) { return }
    try {
        $lay = $script:Lay
        $w = [int]$lay.W
        $h = [int]$lay.H
        if ($w -lt 20 -or $h -lt 5) { return }
        $t = "  " + (Mute (One-Readable $text ([Math]::Max(16, $w - 12))))
        $clock = (Get-Date).ToString("HH:mm")
        $right = (C $script:Dim $clock) + " "
        $gap = $w - (Vis $t).Length - (Vis $right).Length
        if ($gap -lt 1) { $line = (Fit $t $w) } else { $line = $t + (" " * $gap) + $right }
        Write-LabRaw ("$script:E[" + $h + ";1H" + (OnCanvas $line) + "$script:E[K")
    } catch { }
}

# A dialog took the screen; the next frame must be built from scratch.
function Reset-LabPaint {
    $script:Prev = @()
    $script:PrevW = 0
    $script:PrevH = 0
}

function Get-Layout {
    $t = Get-Term
    $lay = @{
        W = $t.W; H = $t.H; Inner = [Math]::Max(1, $t.W - 2)
        Body = [Math]::Max(1, $t.H - 6)
        TooSmall = (($t.W -lt 54) -or ($t.H -lt 14))
    }
    $lay.Wide = ($t.W -ge 96)
    $lay.Medium = ($t.W -ge 80)
    $lay.Compact = ($t.W -lt 80)
    $lay.NarrowBar = ($t.W -lt 94)
    # Row-Sel reads this: a bar given the inner width is a full-width row and
    # keeps one cell inside each frame edge; a narrower bar is a column row and
    # keeps one cell inside each edge of its column.
    $script:RowInner = $lay.Inner
    return $lay
}

# Windows error text arrives with newlines and long spacing. One-Line keeps a
# toast in one row; One-Readable also stops at a sentence end or a word, so a
# long message reads as one sentence instead of a raw cut.
function One-Line([string]$text) {
    if ($null -eq $text) { return "" }
    $t = "$text"
    $t = $t.Replace("`r", " ").Replace("`n", " ").Replace("`t", " ")
    $t = [regex]::Replace($t, "\s+", " ")
    return $t.Trim()
}

function One-Readable([string]$text, [int]$max) {
    $t = One-Line $text
    if ($max -lt 16) { return $t }
    if ($t.Length -le $max) { return $t }
    $cut = $t.Substring(0, $max)
    $stop = $cut.LastIndexOf(". ")
    if ($stop -ge [int]($max / 2)) { return $cut.Substring(0, $stop + 1) }
    $sp = $cut.LastIndexOf(" ")
    if ($sp -ge 8) { return $cut.Substring(0, $sp).TrimEnd() + " ..." }
    return $cut.TrimEnd() + " ..."
}

# Break one sentence at spaces to a width. No word is ever cut or dropped.
function Wrap-Words([string]$text, [int]$width) {
    $out = New-Object System.Collections.ArrayList
    $t = One-Line $text
    if ($width -lt 8) { $width = 8 }
    while ($t.Length -gt $width) {
        $cut = $t.LastIndexOf(" ", $width)
        if ($cut -lt 1) {
            [void]$out.Add($t.Substring(0, $width))
            $t = $t.Substring($width).TrimStart()
        } else {
            [void]$out.Add($t.Substring(0, $cut).TrimEnd())
            $t = $t.Substring($cut + 1).TrimStart()
        }
    }
    [void]$out.Add($t)
    return @($out)
}

# The run bar is the one place that always answers "what is the model doing".
# One state word, the model, the seconds, and the address or a toast. It reads
# Get-RunStatus, exactly like the Server page, so the two cannot disagree.
function Get-RunBar($lay) {
    $r = Get-RunStatus
    $dot = Get-RunDot $r
    if ($r.Kind -eq "off") {
        $how = "Enter on Launchers loads the selected model"
        if ($script:Tab -eq "Launchers") { $how = "Enter loads the selected model" }
        return (C $script:Dim $dot) + " " + (Mute ("no model   " + $how))
    }
    $left = (C $r.Col $dot) + " " + (C $r.Col $r.Word)
    if ($r.Model) {
        $room = [Math]::Max(10, [int]($lay.Inner * 0.46))
        $left += (Mute "   ") + (CB $script:Text (Trunc-End $r.Model $room))
    }
    $secs = Get-RunSeconds $r
    if ($secs -ge 1 -and $r.Kind -in @("starting", "loading", "stopping", "busy")) {
        $left += (Mute ("   " + $secs + " s"))
    }
    # The right side: a fresh toast wins, then the address, then nothing.
    $right = ""
    if ((Toast-Fresh) -and $script:Toast) {
        $txt = One-Readable "$($script:Toast.Text)" ([Math]::Max(12, [int]($lay.Inner * 0.45)))
        $right = (C $script:Text ("! " + $txt))
    } elseif ("$($r.Detail)") {
        $right = (Mute $r.Detail)
    }
    if (-not $right) { return $left }
    $room = $lay.Inner - (Vis $left).Length - (Vis $right).Length - 2
    if ($room -lt 8) { return $left }
    return $left + "  " + $right
}

# The header and the tab bar change only when the page, the width or the active
# tab changes. Both are rebuilt only then: a repaint on a key that leaves them
# alone reuses the finished row.
$script:HeaderKey = $null
$script:HeaderLine = ""
$script:TabBarKey = $null
$script:TabBarLine = ""

function Get-Header($lay, [string]$title) {
    $clock = (Get-Date).ToString("ddd dd MMM   HH:mm", [Globalization.CultureInfo]::InvariantCulture)
    $key = "$($lay.Inner)|$($lay.Medium)|$title|$($script:Ansi)|$clock"
    if ($script:HeaderKey -eq $key) { return $script:HeaderLine }
    $left = (CB $script:Text "HYPERSTRATA")
    if ($lay.Medium) { $left += (C $script:Dim "  /  ") + (C $script:Muted $title) }
    $right = (C $script:Dim $clock)
    $gap = $lay.Inner - (Vis $left).Length - (Vis $right).Length
    $line = $left
    if ($gap -ge 2) { $line = $left + (" " * $gap) + $right }
    $script:HeaderKey = $key
    $script:HeaderLine = (Fit $line $lay.Inner)
    return $script:HeaderLine
}

# The tab bar. Main tabs read left to right; the settings tab is pinned to the
# far right and separated, so it never moves when a tab is added before it.
function Get-TabBar($lay) {
    $e = $script:E
    $active = $script:Tab
    $logOn = (Test-RunLogsOn)
    $tabs = @(Get-VisibleTabs)
    $shorts = @(Get-VisibleTabShort)
    $key = "$($lay.W)|$($lay.Inner)|$($lay.NarrowBar)|$active|$($script:Ansi)|$logOn"
    if ($script:TabBarKey -eq $key) { return $script:TabBarLine }
    if ($lay.NarrowBar) {
        # Same tab names at every width, shortened only. A/D and Tab move this
        # list, so a narrow window never changes the language of the bar.
        $short = ""
        for ($i = 0; $i -lt $tabs.Count; $i++) {
            $n = "$($tabs[$i])"
            if ($i -lt $shorts.Count) { $n = "$($shorts[$i])" }
            $piece = " " + $n + " "
            if ($tabs[$i] -eq $active) { $short += (BG $script:SelBg $piece $script:Accent) }
            else { $short += (C $script:Muted $piece) }
        }
        $right = " Settings "
        if ($active -eq "Settings") { $right = (BG $script:SelBg $right $script:Accent) }
        else { $right = (C $script:Muted $right) }
        $gap = $lay.Inner - 2 - (Vis $short).Length - (Vis $right).Length
        if ($gap -ge 1) {
            $script:TabBarKey = $key
            $script:TabBarLine = " " + $short + (" " * $gap) + $right + " "
            return $script:TabBarLine
        }
        # Too tight for every name: one name and its place in the list.
        $name = "$active"
        $at = [Array]::IndexOf($tabs, $active)
        if ($at -lt 0) { $at = [Array]::IndexOf($script:TabsRight, $active); if ($at -ge 0) { $name = "$active"; $at = $tabs.Count } }
        if ($at -ge 0 -and $at -lt $shorts.Count) { $name = $shorts[$at] }
        if ($at -lt 0) { $at = 0 }
        $left = (BG $script:SelBg (" " + $name + " ") $script:Accent)
        $left += (C $script:Muted ("   " + ($at + 1) + "/" + (@($tabs).Count + @($script:TabsRight).Count)))
        $script:TabBarKey = $key
        $script:TabBarLine = (Fit (" " + $left) $lay.Inner)
        return $script:TabBarLine
    }

    # The numbered form puts a number before each tab. One space leads the bar
    # so the first number sits on the page gutter (cell 2), the same cell the
    # first tab holds when the numbers are off. The bar is exactly the inner
    # width and ends with the last tab's padding space, so the two frame cells
    # after it are the right margin: 2/2 at every width.
    $parts = ""
    if ($lay.W -ge 112) { $parts = " " }
    $pad = 0
    for ($i = 0; $i -lt $tabs.Count; $i++) {
        $t = $tabs[$i]
        $num = ""
        if ($lay.W -ge 112) { $num = (C $script:Dim ([string]($i + 1))) + " " }
        if ($t -eq $active) {
            $parts += $num + (BG $script:SelBg (" " + $t + " ") $script:Accent)
        } else {
            $parts += $num + (C $script:Muted (" " + $t + " "))
        }
        if ($i -lt $tabs.Count - 1) { $parts += " " }
        $pad = $i
    }
    $right = ""
    foreach ($t in $script:TabsRight) {
        if ($right) { $right += " " }
        if ($t -eq $active) {
            $right += (BG $script:SelBg (" " + $t + " ") $script:Accent)
        } else {
            $right += (C $script:Muted (" " + $t + " "))
        }
    }
    $gap = $lay.Inner - (Vis $parts).Length - (Vis $right).Length
    if ($gap -lt 2) {
        # Too tight for the right group: keep the main bar and drop it.
        $script:TabBarKey = $key
        $script:TabBarLine = (Fit $parts $lay.Inner)
        return $script:TabBarLine
    }
    $script:TabBarKey = $key
    $script:TabBarLine = $parts + (" " * $gap) + $right
    return $script:TabBarLine
}

function Build-Lines($lay, $view) {
    if ($lay.TooSmall) {
        # Two short rows instead of one that the layout cuts mid-word at 40x12.
        $need = "need 54x14, now " + $lay.W + "x" + $lay.H
        $hint = "enlarge the window"
        $lines = @()
        $mid = [int]($lay.H / 2)
        for ($i = 0; $i -lt $lay.H; $i++) {
            if ($i -eq $mid) {
                $lead = [int][Math]::Floor([Math]::Max(0, $lay.W - $need.Length) / 2)
                $lines += (Fit ((" " * $lead) + (C $script:Warn $need)) $lay.W)
            } elseif ($i -eq ($mid + 1)) {
                $lead = [int][Math]::Floor([Math]::Max(0, $lay.W - $hint.Length) / 2)
                $lines += (Fit ((" " * $lead) + (Mute $hint)) $lay.W)
            } else { $lines += (" " * $lay.W) }
        }
        return $lines
    }

    $lines = New-Object System.Collections.ArrayList
    $title = $view.Title
    if (-not $title) { $title = $script:Tab }
    [void]$lines.Add((Fit (Get-Header $lay $title) $lay.W))
    # The tab bar is the page's own row: one cell of breathing space on each
    # side, so it does not sit flush against the left edge with a 3-cell gap on
    # the right.
    [void]$lines.Add(((Fit (" " + (Get-TabBar $lay)) ($lay.W - 1)) + " "))
    [void]$lines.Add((Fit (Get-RunBar $lay) $lay.W))
    # One hairline between the run state and the page. It is the only full-width
    # rule, so the eye reads three bands: identity, state, content.
    [void]$lines.Add((Fit (Rule $lay.W 1) $lay.W))

    $body = @($view.Body)
    # A confirm owns its rows above the hint. The body shrinks to make room, so
    # no question word is ever cut by the frame.
    $conf = @()
    if ($view.Confirm) { $conf = @($view.Confirm) }
    $room = $lay.Body - $conf.Count
    if ($room -lt 0) { $room = 0 }
    if ($room -le 0) { $body = @() }
    elseif ($body.Count -gt $room) { $body = @($body[0..($room - 1)]) }
    while ($body.Count -lt $room) { $body += "" }
    foreach ($line in $body) { [void]$lines.Add((Fit $line $lay.W)) }
    foreach ($line in $conf) { [void]$lines.Add((Fit $line $lay.W)) }

    $hint = "$($view.Hint)"
    [void]$lines.Add((Fit $hint $lay.W))

    # The status row carries a toast or a slow step. The clock lives in the
    # header, so it is not printed twice.
    $status = ""
    if ((Toast-Fresh) -and $script:Toast) {
        $t = One-Readable "$($script:Toast.Text)" ([Math]::Max(16, $lay.W - 8))
        $status = "  " + (C $script:Muted "! ") + (C $script:Text $t)
    } elseif ($script:WorkStatus) {
        $el = ((Get-Date) - $script:WorkStatus.At).TotalSeconds
        if ($el -ge 1) {
            $nm = One-Readable "$($script:WorkStatus.Name)" ([Math]::Max(8, $lay.W - 24))
            $status = "  " + (Mute ("working: " + $nm + " " + [int][Math]::Floor($el) + " s"))
        }
    }
    [void]$lines.Add((Fit $status $lay.W))
    while ($lines.Count -lt $lay.H) { [void]$lines.Add((" " * $lay.W)) }
    if ($lines.Count -gt $lay.H) { $lines.RemoveRange($lay.H, $lines.Count - $lay.H) }
    return @($lines)
}

function Paint($lay, $view) {
    # The status toast clears on the next key press. The dispatcher is loaded
    # after state.ps1, so the hook is attached on the first frame, before any
    # key can arrive.
    try { Enable-ToastKeyClear } catch { }
    $lines = @(Build-Lines $lay $view)
    # No row may be wider than the layout or the terminal wraps and leaves a
    # stale frame behind. Pad or trim every row to exactly the layout width, and
    # make the count match the layout height.
    if ($lines.Count -ne $lay.H) {
        $fixed = New-Object System.Collections.ArrayList
        for ($i = 0; $i -lt $lay.H; $i++) {
            if ($i -lt $lines.Count) { [void]$fixed.Add($lines[$i]) }
            else { [void]$fixed.Add((" " * $lay.W)) }
        }
        $lines = @($fixed)
    }
    if (-not $script:Ansi) {
        for ($i = 0; $i -lt $lines.Count; $i++) {
            if ((Vis $lines[$i]).Length -ne $lay.W) { $lines[$i] = Fit $lines[$i] $lay.W }
        }
        foreach ($l in $lines) { Write-Output $l }
        return
    }
    $e = $script:E
    $sb = New-Object System.Text.StringBuilder
    $force = ($script:Prev.Count -ne $lines.Count -or $script:Prev.Count -eq 0 -or $script:PrevW -ne $lay.W -or $script:PrevH -ne $lay.H)
    if ($force) {
        [void]$sb.Append("$e[0m$e[2J")
    }
    # One pass decides what changed, checks the width of those rows only, and
    # queues them. A row already on screen was checked when it first painted, so
    # an unchanged row is never measured again.
    $changed = $false
    for ($i = 0; $i -lt $lines.Count; $i++) {
        $line = $lines[$i]
        if (-not $force -and $i -lt $script:Prev.Count -and $script:Prev[$i] -eq $line) { continue }
        if ((Vis $line).Length -ne $lay.W) {
            $line = (Fit $line $lay.W)
            $lines[$i] = $line
        }
        [void]$sb.Append("$e[" + ($i + 1) + ";1H")
        [void]$sb.Append((OnCanvas $line))
        [void]$sb.Append("$e[K")
        $changed = $true
    }
    if ($force) { [void]$sb.Append("$e[J") }
    if ($changed) {
        try {
            Write-LabRaw $sb.ToString()
        } catch {
            # A resize race can drop the write. Forget the old frame so the next
            # paint is full; never let it end the loop.
            $script:Prev = @()
            $script:PrevW = 0
            $script:PrevH = 0
            return
        }
    }
    $script:PaintCount = 1 + [int]$script:PaintCount
    $script:Prev = $lines
    $script:PrevW = $lay.W
    $script:PrevH = $lay.H
}

# The last resort when a page throws while it is being built: one readable row
# on a frame the loop can keep using.
function Paint-ErrorFrame($lay, $err) {
    $msg = "The screen had a problem: " + (One-Line "$($err.Exception.Message)")
    $view = @{ Title = "Lab"; Body = @($msg); Hint = "q quits, ? shows every key" }
    Paint $lay $view
}
