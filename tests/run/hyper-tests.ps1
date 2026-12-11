# tests/run/hyper-tests.ps1 - the control panel for tests/.
#
#   .\tests\run\hyper-tests.ps1                 run the fast suite, one line a test
#   .\tests\run\hyper-tests.ps1 -List           show the catalogue
#   .\tests\run\hyper-tests.ps1 -Filter gpu     run one folder or one name
#   .\tests\run\hyper-tests.ps1 -Precommit      fast suite plus the repository checks
#   .\tests\run\hyper-tests.ps1 -Menu           pick a folder from a menu
#   .\tests\run\hyper-tests.ps1 -Full           include the compiled suite even if it needs a build
#
# Exit code: 0 when every test passed, 1 when one failed, 2 on a usage error.  No test needs a GPU,
# a model file, a network or a running server, so this is safe on any machine that has the tree.
param(
    [string]$Filter = "",
    [switch]$List,
    [switch]$Fast,
    [switch]$Full,
    [switch]$Precommit,
    [switch]$Menu,
    [switch]$Quiet
)

$ErrorActionPreference = "Stop"
$testsRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
$devRoot = Split-Path -Parent $testsRoot
$folders = @("core", "gpu", "isa", "arch", "quality", "speed", "overload", "edge", "prod")

# The compiled tests, by the name CMake gives them.  They are found in the usual build folders so a
# developer who built in a different one only has to pass -Full or copy the exe.
$compiled = @(
    "qwen4_cpu_q5k_test", "qwen4_cpu_silu_test", "qwen4_cpu_quant_test", "moe_fused_iq_test", "moe_persistent_test", "hc_gr_fused_test", "hc_plan72_test",
    "attend_two_cells_test", "gdn_wide64_test", "prefill_mmq_down_test", "fat_build_lanes_test",
    "qsa_select_radix_test", "qwen4_seq_state_test", "hc_merge1_test",
    "qwen4_ple_ahead_test", "qwen4_mapped_tier_test", "qwen4_video_frames_test",
    "gpu_lane_test", "cuda_arch_test", "lane_occupancy_test", "kv_footprint_test",
    "quant_roundtrip_test", "numerics_test", "capacity_guard_test", "tdr_budget_test",
    "hold_quota_test", "qwen4_profile_test", "vision_registry_test", "qwen4_geometry_test", "qwen4_gdn_math_test",
    "qwen4_shexp_test", "cpu_pin_list_test", "workers_pipeline_test", "qwen4_replay_test",
    "qwen4_activation_matrix_test", "qwen4_layer_complete_test", "qwen4_dense_chunk_test", "disk_page_io_test",
    "probe_test",
    "qwen4_ple_split_test", "doorbell_test", "qwen4_lane_tier_test", "head_subset_test",
    "cache_decay_test", "latency_census_test", "sel_doorbell_test", "ple_latency_test", "output_lin_draft_test",
    "mtp_gear_test", "keepwarm_test", "launcher_defaults_test", "phase_warm_test",
    "kv_append_ring_test", "portability_hygiene_test", "stage_chunk_plan_test",
    "kv_ring_guard_test", "prefill_room_test", "cpu_pipe_test", "cpu_down_test", "step_drain_test", "attn_fast_plan_test", "capture_miss_test", "miss_promote_test", "cpu_spin_placement_test", "layer_graph_test", "cpu_pool_budget_test", "cpu_run_tile_test", "cpu_path_layout_test", "host_path_test", "policy_v3_test", "device_route_test", "mmvq_slots_wide_stride_test", "tier_plan_test", "netload_executor_test", "expert_predictor_test", "mixed_route_test",
    "qwen4_raw_store_test",
    "qwen4_low_residency_rules_test", "qwen4_steps_guesses_gate_test", "qwen4_qsa_window_test",
    "qwen4_cpu_share_test", "mixed_tail_test", "arms_defaults_test", "cpu_join_map_test",
    "cache_plan_bind_test", "ple_row_dispatch_test", "qwen4_ple_row_ring_test",
    "autotune_test",
    "fit_test",
    "disk_tier_test",
    "balancer_test",
    "arbiter_test",
    "traffic_test",
    "kv_park_store_test",
    "qwen4_idx_tier_test",
    "qwen4_block_batch_test", "stage_plan_test", "dev_log_test", "dev_env_test", "halves_policy_test", "dev_steps_test", "qwen4_prefill_rules_test", "read_policy_test", "cache_policy_test", "env_policy_test", "net_load_classes_test", "net_load_report_test", "heat_map_test", "expert_tiers_test", "draft_prefetch_test", "kv_page_table_test", "kv_prefix_test", "kv_lru_test", "kv_draft_ring_test", "kv_arena_test", "net_load_schedule_test", "qwen4_moe_count_parity_test", "activation_test"
)
$exeNames = @("$compiled.exe", $compiled)
$searchDirs = @(
    (Join-Path $devRoot "build-check\Release"), (Join-Path $devRoot "build-check"),
    (Join-Path $devRoot "build\Release"), (Join-Path $devRoot "build"),
    (Join-Path $devRoot "build-hyper\Release"), (Join-Path $devRoot "build-hyper")
)

function Find-Compiled([string]$name) {
    $file = $name
    if ($IsWindows -or $env:OS -eq "Windows_NT") { $file = "$name.exe" }
    foreach ($dir in $searchDirs) {
        $p = Join-Path $dir $file
        if (Test-Path -LiteralPath $p -PathType Leaf) { return $p }
    }
    return ""
}

function Get-Tests {
    $out = New-Object System.Collections.ArrayList
    foreach ($folder in $folders) {
        $dir = Join-Path $testsRoot $folder
        if (-not (Test-Path -LiteralPath $dir)) { continue }
        foreach ($f in @(Get-ChildItem -LiteralPath $dir -File -ErrorAction SilentlyContinue)) {
            if ($f.Name -like "*_test.py") {
                [void]$out.Add([pscustomobject]@{ Name = "$folder/$($f.Name)"; Kind = "py"; Path = $f.FullName })
            } elseif ($f.Name -like "*_test.ps1") {
                [void]$out.Add([pscustomobject]@{ Name = "$folder/$($f.Name)"; Kind = "ps1"; Path = $f.FullName })
            }
        }
    }
    foreach ($name in $compiled) {
        # A compiled test belongs to the folder its source is in, so the catalogue reads
        # quality/quant_roundtrip_test rather than a second list called "compiled".
        $folderHome = "compiled"
        foreach ($folder in $folders) {
            if (Test-Path -LiteralPath (Join-Path $testsRoot "$folder/$name.cpp")) { $folderHome = $folder; break }
        }
        $p = Find-Compiled $name
        if ($p) {
            [void]$out.Add([pscustomobject]@{ Name = "$folderHome/$name"; Kind = "exe"; Path = $p })
        } else {
            [void]$out.Add([pscustomobject]@{ Name = "$folderHome/$name"; Kind = "missing"; Path = "" })
        }
    }
    return $out
}

function Show-Catalog($tests) {
    Write-Host ""
    Write-Host "tests/ catalogue" -ForegroundColor Cyan
    $last = ""
    foreach ($t in $tests) {
        $folder = ($t.Name -split "/")[0]
        if ($folder -ne $last) { Write-Host ""; Write-Host ("  [" + $folder + "]") -ForegroundColor DarkGray; $last = $folder }
        $tag = ""
        if ($t.Kind -eq "missing") { $tag = "   (not built)" }
        Write-Host ("   " + $t.Name + $tag)
    }
    Write-Host ""
}

function Get-OutputTail([string]$text) {
    $lines = @($text -split "`r?`n" | Where-Object { $_ -ne "" })
    if ($lines.Count -eq 0) { return "" }
    return $lines[$lines.Count - 1].Trim()
}

function Invoke-One($t) {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $out = ""
    $code = 0
    switch ($t.Kind) {
        "py" {
            $out = & python $t.Path 2>&1 | Out-String
            $code = $LASTEXITCODE
        }
        "ps1" {
            $out = & powershell -NoProfile -ExecutionPolicy Bypass -File $t.Path 2>&1 | Out-String
            $code = $LASTEXITCODE
        }
        "exe" {
            $out = & $t.Path 2>&1 | Out-String
            $code = $LASTEXITCODE
        }
        default {
            $code = 127
            $out = "not built"
        }
    }
    $sw.Stop()
    return [pscustomobject]@{
        Name = $t.Name; Kind = $t.Kind; Code = $code; Seconds = [math]::Round($sw.Elapsed.TotalSeconds, 2)
        Tail = (Get-OutputTail $out); Output = $out
    }
}

function Invoke-Suite($tests, [bool]$quiet) {
    $ran = 0; $failed = 0; $skipped = 0
    $failures = New-Object System.Collections.ArrayList
    $rows = New-Object System.Collections.ArrayList
    foreach ($t in $tests) {
        if ($t.Kind -eq "missing") {
            $skipped++
            [void]$rows.Add([pscustomobject]@{ Name = $t.Name; State = "SKIP"; Seconds = 0; Tail = "not built" })
            continue
        }
        $r = Invoke-One $t
        $ran++
        if ($r.Code -ne 0) {
            $failed++
            [void]$failures.Add($r)
            [void]$rows.Add([pscustomobject]@{ Name = $r.Name; State = "FAIL"; Seconds = $r.Seconds; Tail = $r.Tail })
        } else {
            [void]$rows.Add([pscustomobject]@{ Name = $r.Name; State = "ok"; Seconds = $r.Seconds; Tail = $r.Tail })
        }
    }
    if (-not $quiet) {
        foreach ($row in $rows) {
            $colour = "Green"
            if ($row.State -eq "FAIL") { $colour = "Red" }
            elseif ($row.State -eq "SKIP") { $colour = "DarkGray" }
            Write-Host ("  {0,-5} {1,6:N2}s  {2,-46} {3}" -f $row.State, $row.Seconds, $row.Name, $row.Tail) -ForegroundColor $colour
        }
    }
    if ($failed -gt 0) {
        Write-Host ""
        Write-Host "FAILED:" -ForegroundColor Red
        foreach ($f in $failures) {
            Write-Host ("  " + $f.Name) -ForegroundColor Red
            foreach ($line in @($f.Output -split "`r?`n" | Where-Object { $_ -match "FAIL|Traceback|error" } | Select-Object -First 8)) {
                Write-Host ("    " + $line.Trim()) -ForegroundColor DarkRed
            }
        }
    }
    $total = 0.0
    foreach ($row in $rows) { $total += $row.Seconds }
    Write-Host ""
    Write-Host ("{0} ran, {1} failed, {2} skipped, {3:N2}s" -f $ran, $failed, $skipped, $total) -ForegroundColor $(if ($failed) { "Red" } else { "Cyan" })
    if ($failed -gt 0) { return 1 }
    return 0
}

function Invoke-Precommit($tests) {
    $code = Invoke-Suite $tests $false
    Write-Host ""
    Write-Host "repository checks" -ForegroundColor Cyan
    $before = $code

    # A patch with trailing whitespace or a conflict marker is rejected before it is staged.
    $diff = & git -C $devRoot -c core.whitespace=cr-at-eol diff --check 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  FAIL  git diff --check" -ForegroundColor Red
        Write-Host ($diff.Trim()) -ForegroundColor DarkRed
        $code = 1
    } else {
        Write-Host "  ok    git diff --check"
    }

    # No build output or model file is ever staged.
    $staged = & git -C $devRoot diff --cached --name-only 2>&1
    $bad = @($staged | Where-Object { $_ -match '(^|/)(build[^/]*)/' -or $_ -match '\.(gguf|exe|dll|so|dylib|o|obj|lib)$' })
    if ($bad.Count -gt 0) {
        Write-Host "  FAIL  build output or a binary is staged:" -ForegroundColor Red
        $bad | ForEach-Object { Write-Host ("        " + $_) -ForegroundColor DarkRed }
        $code = 1
    } else {
        Write-Host "  ok    no build output staged"
    }

    # The new suite folders are not empty and their names match the panel.
    foreach ($folder in $folders) {
        $dir = Join-Path $testsRoot $folder
        $n = @(Get-ChildItem -LiteralPath $dir -File -ErrorAction SilentlyContinue | Where-Object { $_.Name -like "*_test.*" }).Count
        if ($n -eq 0) {
            Write-Host ("  FAIL  tests/$folder has no test") -ForegroundColor Red
            $code = 1
        }
    }
    Write-Host ""
    if ($code -eq 0) { Write-Host "precommit: clean" -ForegroundColor Green }
    else { Write-Host "precommit: blocked" -ForegroundColor Red }
    if ($before -ne 0) { $code = 1 }
    return $code
}

$tests = @(Get-Tests)

if ($List) {
    Show-Catalog $tests
    exit 0
}

if ($Filter) {
    $tests = @($tests | Where-Object { $_.Name -like "*$Filter*" })
    if ($tests.Count -eq 0) {
        Write-Host ("no test matches '" + $Filter + "'")
        exit 2
    }
}

if ($Menu) {
    while ($true) {
        Write-Host ""
        Write-Host "  HyperStrata tests" -ForegroundColor Cyan
        Write-Host "  a  all tests"
        $i = 0
        foreach ($folder in $folders) {
            $i++
            Write-Host ("  {0}  {1}" -f $i, $folder)
        }
        Write-Host "  l  list    q  quit"
        $pick = Read-Host "  choice"
        if ($pick -eq "q") { exit 0 }
        if ($pick -eq "l") { Show-Catalog $tests; continue }
        if ($pick -eq "a") { exit (Invoke-Suite $tests $false) }
        $n = 0
        if ([int]::TryParse($pick, [ref]$n) -and $n -ge 1 -and $n -le $folders.Count) {
            $folder = $folders[$n - 1]
            exit (Invoke-Suite @($tests | Where-Object { $_.Name -like "$folder/*" }) $false)
        }
    }
}

if ($Precommit) {
    exit (Invoke-Precommit $tests)
}

if ($Full) {
    $missing = @($tests | Where-Object { $_.Kind -eq "missing" })
    if ($missing.Count -gt 0) {
        Write-Host ("building " + $missing.Count + " compiled test(s)") -ForegroundColor DarkGray
        $targets = @($missing | ForEach-Object { ($_.Name -split "/")[1] })
        & cmake --build (Join-Path $devRoot "build-check") --target @targets --config Release --parallel 6 | Out-Null
        $tests = @(Get-Tests)
    }
}

exit (Invoke-Suite $tests $Quiet.IsPresent)
