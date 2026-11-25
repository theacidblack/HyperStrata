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
    if (@($script:RateSamples).Count -eq 0) {
        if ($lay.Body - $body.Count - 4 -ge 1) {
            [void]$body.Add("  " + (Mute "collecting: start a model and the windows fill in a few seconds"))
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
        $end = $lines.Count - $script:ServerOff
        $start = [Math]::Max(0, $end - $room)
        $avail = [Math]::Max(10, $lay.W - 6)
        for ($i = $start; $i -lt $end; $i++) {
            $ln = "$($lines[$i])"
            $first = $true
            while ($ln.Length -gt 0 -and $body.Count -lt $lay.Body) {
                $take = [Math]::Min($avail, $ln.Length)
                $piece = $ln.Substring(0, $take)
                $ln = $ln.Substring($take)
                if ($first) { [void]$body.Add("   " + (C $script:Log $piece)); $first = $false }
                else { [void]$body.Add("     " + (C $script:Log $piece)) }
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
