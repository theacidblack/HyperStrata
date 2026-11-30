# launcher/lab/draftflow.ps1 - the separate-draft flow test.
#
# Every case runs on a temp tree. A drafter is a small GGUF near the model whose
# name carries a draft marker; the gate rejects the model itself, a second quant
# of the same model, and a file of another family. One family drafts only from
# its own MTP block, one from a dflash file, one from nothing.

function New-DraftFile($dir, [string]$name, [string]$arch, [long]$size) {
    if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    return (New-TestGguf (Join-Path $dir $name) $arch $size)
}

# One layout.  Returns Model, Expect (the file that must pair, or "") and the
# candidate files a picker should see.
function New-DraftScenario($root, [int]$id, [string]$fam) {
    $L = Join-Path $root ("d" + $id.ToString("00") + "-" + $fam + "/case")
    New-Item -ItemType Directory -Path $L -Force | Out-Null
    $m = ""
    $e = ""
    $draftArch = $fam
    if ($fam -eq "inkling2") { $draftArch = "dflash" }
    $small = 200KB
    switch ($id) {
        1 {  # the drafter sits in the model's folder
            $m = New-DraftFile $L ("Tiel-$fam.gguf") $fam 8MB
            $e = New-DraftFile $L "Tiel-draft.gguf" $draftArch $small
        }
        2 {  # the drafter sits in a subfolder of the model's folder
            $m = New-DraftFile $L ("Tiel-$fam.gguf") $fam 8MB
            $e = New-DraftFile (Join-Path $L "drafter") "draft-$fam.gguf" $draftArch $small
        }
        3 {  # the Unsloth layout: the drafter sits beside the model folder
            $m = New-DraftFile (Join-Path $L "Tiel") ("Tiel-$fam.gguf") $fam 8MB
            $e = New-DraftFile $L "draft-$fam.gguf" $draftArch $small
        }
        4 {  # a nearby folder under the same holder
            $m = New-DraftFile (Join-Path $L "A") ("Tiel-$fam.gguf") $fam 8MB
            $e = New-DraftFile (Join-Path $L "B") "draft-$fam.gguf" $draftArch $small
        }
        5 {  # two drafters: the name that matches the model wins
            $m = New-DraftFile $L ("Tiel-$fam.gguf") $fam 8MB
            [void](New-DraftFile $L "draft-other.gguf" $draftArch $small)
            $e = New-DraftFile $L "Tiel-draft.gguf" $draftArch $small
        }
        6 {  # the model's own file is named like a drafter: it can never pair with itself
            $m = New-DraftFile $L ("Tiel-MTP-$fam.gguf") $fam 8MB
        }
        7 {  # a second quant of the same model is not a drafter
            $m = New-DraftFile $L ("Tiel-$fam.gguf") $fam 8MB
            [void](New-DraftFile $L "Tiel-draft-Q8_0.gguf" $draftArch 8MB)
        }
        8 {  # the drafter is another family: listed, but refused
            $m = New-DraftFile $L ("Tiel-$fam.gguf") $fam 8MB
            [void](New-DraftFile $L "Tiel-draft.gguf" "flint" $small)
        }
        9 {  # exactly 25% of the model is allowed, 26% is not
            $m = New-DraftFile $L ("Tiel-$fam.gguf") $fam 8MB
            $e = New-DraftFile $L "Tiel-draft.gguf" $draftArch 2MB
            [void](New-DraftFile $L "Tiel-draft-big.gguf" $draftArch 2100KB)
        }
        10 { # a drafter far away, with no model folder near it
            $m = New-DraftFile $L ("Tiel-$fam.gguf") $fam 8MB
            [void](New-DraftFile (Join-Path $root "elsewhere") "draft-$fam.gguf" $draftArch $small)
        }
    }
    # A family with no separate drafter never pairs, whatever sits beside it.
    if (-not (Test-ArchDraftFile $fam)) { $e = "" }
    return @{ Model = $m; Expect = $e }
}

function Show-DraftFlowCheck {
    $root = Join-Path (Get-LabTemp) ("draftflow-" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $root -Force | Out-Null
    $script:DfChecks = 0
    $script:DfBad = 0
    $say = {
        param([bool]$ok, [string]$what)
        $script:DfChecks++
        if ($ok) { return }
        $script:DfBad++
        Write-Host ("  FAIL " + $what)
    }
    $fams = @("qwen35moe", "flint", "inkling2")
    $fileFams = @("qwen35moe", "inkling2")
    try {
        foreach ($id in 1..10) {
            foreach ($fam in $fams) {
                $sc = New-DraftScenario $root $id $fam
                $name = ("D" + $id.ToString("00") + "/" + $fam)
                $want = "$($sc.Expect)"
                $got = "$(Find-Draft "$($sc.Model)")"
                & $say ($got -eq $want) ($name + ": pairing got '" + $got + "', want '" + $want + "'")

                $cho = @(Get-DraftChoices "$($sc.Model)")
                $rows = @(Get-DraftRows @{ arch = $fam; gguf = "$($sc.Model)"; draft_model = ""; family = "$(Get-ArchFamily $fam)" })
                & $say (($rows.Count - 1) -eq $cho.Count) ($name + ": picker has the candidates plus the dialog row")
                & $say ("$($rows[$rows.Count - 1].Label)" -eq "Browse for another file...") ($name + ": the dialog row is last")
                if ($cho.Count -gt 0) {
                    & $say ("$($cho[0].Label)" -match '/') ($name + ": the label names the folder and the file")
                }

                # A refused candidate is never the default, but it is still listed.
                if ($id -eq 8 -and ($fileFams -contains $fam)) {
                    & $say ($cho.Count -ge 1) ($name + ": a wrong-family drafter is still listed")
                    & $say ("$($cho[0].Why)" -ne "") ($name + ": the wrong-family drafter carries a reason")
                    & $say ($got -eq "") ($name + ": the wrong-family drafter is not the default")
                }
                if ($id -eq 7) {
                    & $say ($got -eq "") ($name + ": a full-size second quant is not a drafter")
                }
                if ($id -eq 10) {
                    & $say ($got -eq "") ($name + ": a drafter outside the scope is not taken")
                }
            }
        }

        # The family gate: two families take a file, one takes nothing.
        foreach ($fam in $fams) {
            $why = Get-ArchDraftWhy $fam
            $wantOk = ($fileFams -contains $fam)
            & $say (([bool]$why) -ne $wantOk) ($fam + ": the family gate answers for a file")
        }

        # Applying a file: stored, window raised, no-draft cleared; refusals named.
        $tmp = Join-Path $root "apply"
        $q = New-DraftFile $tmp "Tiel-qwen.gguf" "qwen35moe" 8MB
        $qd = New-DraftFile $tmp "Tiel-draft.gguf" "qwen35moe" 200KB
        $row = @{ arch = "qwen35moe"; gguf = $q; draft_model = ""; window = 1; lookup = 0; kv = "q4_0"; family = "qwen36" }
        $r = Set-ModelDraftFields $row $qd
        & $say ([bool]$r.Ok) ("qwen: a same-family drafter is accepted (" + $r.Why + ")")
        & $say ("$(Get-RowField $row "draft_model")" -eq $qd) "qwen: the file is stored on the row"
        & $say ([int]"$(Get-RowField $row "window")" -ge 2) "qwen: the draft window is raised above one"
        & $say ([int]"$(Get-RowField $row "lookup")" -ge 1) "qwen: the lookup is raised above zero"

        $f = New-DraftFile $tmp "f.gguf" "flint" 8MB
        $fd = New-DraftFile $tmp "f-draft.gguf" "flint" 200KB
        $fr = @{ arch = "flint"; gguf = $f; draft_model = ""; window = 1; lookup = 0; kv = "q4_0"; family = "flint" }
        $r = Set-ModelDraftFields $fr $fd
        & $say (-not $r.Ok) "flint: a drafter is refused"
        & $say ("$($r.Why)" -match 'no draft') "flint: the refusal says the family has no draft"

        $i = New-DraftFile $tmp "i.gguf" "inkling2" 8MB
        $idf = New-DraftFile $tmp "i-dflash.gguf" "dflash" 200KB
        $ir = @{ arch = "inkling2"; gguf = $i; draft_model = ""; window = 1; lookup = 0; kv = "q8_0"; family = "inkling2" }
        $r = Set-ModelDraftFields $ir $idf
        & $say (-not $r.Ok) "inkling: a drafter is refused while the cache is q8_0"
        Set-RowField $ir "kv" "q4_0"
        $r = Set-ModelDraftFields $ir $idf
        & $say ([bool]$r.Ok) ("inkling: a dflash drafter is accepted with q4_0 (" + $r.Why + ")")

        # The stored path must survive a normalization pass, which used to wipe it.
        $map = [ordered]@{ "--draft-model" = $qd; "--no-draft" = "off" }
        [void](Apply-ModelCaps $row $map)
        & $say ("$($map["--draft-model"])" -eq $qd) "qwen: normalization keeps the draft file"
        $fmap = [ordered]@{ "--draft-model" = $fd }
        [void](Apply-ModelCaps $fr $fmap)
        & $say ("$($fmap["--draft-model"])" -eq "") "flint: normalization clears a draft file"
    } finally {
        Remove-Item -LiteralPath $root -Recurse -Force -ErrorAction SilentlyContinue
    }
    Write-Host ("draft flow: 10 layouts x 3 families, " + $script:DfChecks + " checks, " + $script:DfBad + " failed")
    return ($script:DfBad -eq 0)
}
