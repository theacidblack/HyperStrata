# HyperStrata lab - Server tab: the live engine log and rolling rates.
# Samples are taken at most once a second; the windows are computed from them,
# never from a single request.

$script:ServerOff = 0

function Add-RateSample {
    $tok = $null
    if ($script:Live) { $tok = Val $script:Live "live.tok_s" $null }
    $pre = $null
    $lines = @($script:RunTail.Lines)
    if ($lines.Count -gt 0) {
        $st = Get-RunState $lines
        if ($st.PrefillRate) { $pre = $st.PrefillRate }
    }
    if ($null -eq $tok -and $null -eq $pre) { return }
    $v = 0.0
    $p = 0.0
    if ($null -ne $tok) { try { $v = [double]$tok } catch { } }
    if ($null -ne $pre) { try { $p = [double]$pre } catch { } }
    $script:RateSamples += @{ T = (Get-Date); Tok = $v; Pre = $p }
    $cut = (Get-Date).AddSeconds(-12)
    $script:RateSamples = @($script:RateSamples | Where-Object { $_.T -ge $cut })
}

function Get-WindowAvg([double]$seconds, [string]$field) {
    $cut = (Get-Date).AddSeconds(-$seconds)
    $xs = @($script:RateSamples | Where-Object { $_.T -ge $cut })
    if ($xs.Count -eq 0) { return $null }
    $sum = 0.0
    $n = 0
    foreach ($x in $xs) {
        $v = [double]$x[$field]
        if ($v -gt 0) { $sum += $v; $n++ }
    }
    if ($n -eq 0) { return $null }
    return ($sum / $n)
}

function Convert-LogLine($raw) {
    # One engine line, shaped for reading. Colours stay in the six tokens.
    $s = "$raw".TrimEnd()
    $s = $s -replace '^\[hyper\]\s+\d{4}-\d{2}-\d{2}\s+(\d{2}:\d{2}:\d{2})\s+', '$1 '
    if ($s -match '^(.*?)strata serve: prompt\s+(\d+)\s+tokens\s+=.*?(\d+)\s+read in\s+(\d+)\s+ms\s+\(([\d.]+)\s+tok/s\)[,;]\s+(\d+)\s+generated in\s+(\d+)\s+ms\s+\(([\d.]+)\s+tok/s\)(?:,\s+drafts accepted\s+(\d+)\s+of\s+(\d+))?') {
        $t = "$($Matches[1])"
        $pre = ""
        if ($t -match '^(\d{2}:\d{2}:\d{2})') { $pre = $Matches[1] + " " }
        $dr = ""
        if ($Matches[9]) { $dr = ("   drafts " + $Matches[9] + "/" + $Matches[10]) }
        $text = ("{0}req   prompt {1} ({2} t/s)   out {3} ({4} t/s){5}" -f $pre, $Matches[2], [Math]::Round([double]$Matches[5]), $Matches[6], [Math]::Round([double]$Matches[8]), $dr)
        return @{ Text = $text; Col = $script:Text }
    }
    if ($s -match '^(\d{2}:\d{2}:\d{2})\s+engine started:\s*(.+)$') {
        $ts = $Matches[1]
        $cmd = $Matches[2]
        $exePart = $cmd
        $cutAt = $cmd.IndexOf(' --')
        if ($cutAt -gt 0) { $exePart = $cmd.Substring(0, $cutAt) }
        $exe = [IO.Path]::GetFileName($exePart.Trim().Trim('"'))
        $model = ""
        if ($cmd -match '--model\s+"?([^"\s]+)"?') { $model = [IO.Path]::GetFileName($Matches[1]) }
        $text = $ts + "  engine started   " + $exe
        if ($model) { $text += "   " + $model }
        return @{ Text = $text; Col = $script:Muted }
    }
    if ($s -match '(?i)\b(error|failed|cannot|fatal|out of memory)\b') {
        return @{ Text = $s; Col = $script:Bad }
    }
    if ($s.StartsWith("hyper: ")) {
        $rest = $s.Substring(7)
        if ($rest -match '^loaded in ([\d.]+) s;\s*(\d+) of (\d+) routed experts in VRAM \(([^)]+)\)') {
            return @{ Text = ("loaded in " + $Matches[1] + " s   " + $Matches[2] + "/" + $Matches[3] + " experts in VRAM (" + $Matches[4] + ")"); Col = $script:Text }
        }
        return @{ Text = $rest; Col = $script:Muted }
    }
    return @{ Text = $s; Col = $script:Log }
}

function Split-LogText([string]$t, [int]$w) {
    # Break at spaces. A single token wider than the row is cut, nothing else.
    $out = @()
    $s = "$t"
    while ($s.Length -gt $w) {
        $cut = $s.LastIndexOf(' ', [Math]::Min($w, $s.Length - 1))
        if ($cut -lt [int]($w / 2)) { $cut = $w }
        $out += $s.Substring(0, $cut).TrimEnd()
        $s = $s.Substring($cut).TrimStart()
    }
    if ($s.Length -gt 0) { $out += $s }
    return @($out)
}

function Screen-Server($lay) {
    $body = New-Object System.Collections.ArrayList
    $si = Get-ServerInfoCached
    [void]$body.Add("")
    $state = (Mute "stopped")
    if ($si.Running) { $state = (C $script:Text "running") }
    $head = "  " + (CB $script:Text "SERVER") + "   " + $state
    if ($si.Running) { $head += (Mute ("   " + $si.Model + "   :" + $si.Port)) }
    [void]$body.Add($head)

    $d3 = Get-WindowAvg 3 "Tok"
    $d6 = Get-WindowAvg 6 "Tok"
    $p3 = Get-WindowAvg 3 "Pre"
    $p6 = Get-WindowAvg 6 "Pre"
    $fmt = { param($v) if ($null -eq $v) { "-" } else { [string][Math]::Round($v, 1) } }
    [void]$body.Add("")
    [void]$body.Add("  " + (Mute "DECODE   ") + (C $script:Text (& $fmt $d3)) + (Mute " t/s  3 s   ") + (C $script:Text (& $fmt $d6)) + (Mute " t/s  6 s"))
    [void]$body.Add("  " + (Mute "PREFILL  ") + (C $script:Text (& $fmt $p3)) + (Mute " t/s  3 s   ") + (C $script:Text (& $fmt $p6)) + (Mute " t/s  6 s"))
    $nowRate = $null
    if ($script:Live) { try { $nowRate = [double]$script:Live.live.tok_s } catch { } }
    $nowText = "-"
    if ($null -ne $nowRate -and $nowRate -gt 0) { $nowText = [string][Math]::Round($nowRate, 1) }
    [void]$body.Add("  " + (Mute "NOW      ") + (C $script:Accent $nowText) + (Mute " t/s  this second"))
    if (-not $si.Running) {
        if ($lay.Body - $body.Count - 4 -ge 1) {
            [void]$body.Add("  " + (Mute "no model is running: start one from Launchers"))
        }
    } elseif (@($script:RateSamples).Count -eq 0) {
        if ($lay.Body - $body.Count - 4 -ge 1) {
            [void]$body.Add("  " + (Mute "ready: the windows fill as soon as a request runs"))
        }
    } elseif ($lay.Body - $body.Count - 4 -ge 1) {
        [void]$body.Add("  " + (Mute ("samples " + @($script:RateSamples).Count + " over the last 12 s")))
    }

    $room = $lay.Body - $body.Count - 3
    if ($room -lt 1) {
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        return @{ Body = @($body); Hint = (Hints @(@("a/d", "tab"))); Title = "Server" }
    }
    [void]$body.Add("")
    $lines = @($script:RunTail.Lines)
    [void]$body.Add("  " + (CB $script:Text "LOG") + (Mute ("   " + $lines.Count + " lines")))
    $room = [Math]::Max(1, $lay.Body - $body.Count - 2)
    $maxOff = [Math]::Max(0, $lines.Count - $room)
    if ($script:ServerOff -gt $maxOff) { $script:ServerOff = $maxOff }
    if ($script:ServerOff -lt 0) { $script:ServerOff = 0 }
    if ($lines.Count -eq 0) {
        [void]$body.Add("   " + (Mute "no engine output yet. Start a launcher and it appears here."))
    } else {
        # Walk the shaped log from the end, keeping whole entries, then paint in
        # order. A wrapped line keeps a five-cell gutter so it reads as one entry.
        $avail = [Math]::Max(12, $lay.W - 6)
        $ready = New-Object System.Collections.ArrayList
        $end = $lines.Count - $script:ServerOff
        $i = $end - 1
        while ($i -ge 0 -and $ready.Count -lt $room) {
            $f = Convert-LogLine "$($lines[$i])"
            $pieces = @(Split-LogText $f.Text $avail)
            if (($ready.Count + $pieces.Count) -gt $room) { break }
            $block = @()
            foreach ($pc in $pieces) { $block += @{ Text = $pc; Col = $f.Col } }
            [void]$ready.Insert(0, [object]$block)
            $i--
        }
        foreach ($entry in $ready) {
            $first = $true
            foreach ($pc in $entry) {
                if ($first) { [void]$body.Add("   " + (C $pc.Col $pc.Text)); $first = $false }
                else { [void]$body.Add("     " + (C $pc.Col $pc.Text)) }
            }
        }
    }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = (Hints @(@("w/s", "scroll"), @("home", "top"), @("end", "follow"), @("enter", "full log"), @("x", "stop")))
    return @{ Body = @($body); Hint = $hint; Title = "Server" }
}

function Handle-ServerKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $lines = @($script:RunTail.Lines)
    $room = [Math]::Max(1, $script:Lay.Body - 12)
    if ($kn -eq "UpArrow" -or $kc -eq "W") { $script:ServerOff++; return $true }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($script:ServerOff -gt 0) { $script:ServerOff-- }; return $true }
    if ($kn -eq "Home") { $script:ServerOff = [Math]::Max(0, $lines.Count - $room); return $true }
    if ($kn -eq "End") { $script:ServerOff = 0; return $true }
    if ($kn -eq "Enter") {
        $file = ""
        $si = Get-ServerInfoCached
        if ($si.Running -and $si.LogFile) { $file = $si.LogFile }
        if (-not $file) {
            $files = @(Get-LogFiles)
            if ($files.Count -gt 0) { $file = $files[0].FullName }
        }
        if ($file -and (Test-Path -LiteralPath $file)) {
            $script:LogView = @{ File = $file; Lines = @(Get-Content $file -ErrorAction SilentlyContinue); Off = 0 }
            $view = [Math]::Max(3, $script:Lay.Body - 2)
            $script:LogView.Off = [Math]::Max(0, $script:LogView.Lines.Count - $view)
            $script:Mode = "logview"
        } else { Toast "no log yet" }
        return $true
    }
    if ($kc -eq "X") { Request-Stop; return $true }
    return $false
}
