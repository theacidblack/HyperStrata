# HyperStrata lab - one /metrics poll per second. No GPU calls from the lab.

function Update-Live {
    $now = Get-Date
    if (($now - $script:LiveAt).TotalSeconds -lt 1) { return }
    $script:LiveAt = $now
    $info = Get-ServerInfoCached
    if (-not $info.Running) { $script:Live = $null; return }
    try {
        $mt = Invoke-RestMethod -Uri ("http://127.0.0.1:" + $info.Port + "/metrics") -TimeoutSec 1
        $script:Live = $mt
        $tok = 0.0
        try { $tok = [double]$mt.live.tok_s } catch { }
        if ($tok -gt 0) {
            $script:HistTok += $tok
            if ($script:HistTok.Count -gt 60) { $script:HistTok = @($script:HistTok | Select-Object -Last 60) }
        }
        $gpu = 0.0
        try { $gpu = [double]$mt.hardware.gpu_util } catch { }
        $script:HistGpu += $gpu
        if ($script:HistGpu.Count -gt 60) { $script:HistGpu = @($script:HistGpu | Select-Object -Last 60) }
    } catch {
        $script:Live = $null
    }
}
