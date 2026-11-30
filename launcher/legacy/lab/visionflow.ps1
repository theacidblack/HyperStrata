# launcher/lab/visionflow.ps1 - 100 cases of the pictures flow, run by -VisionTest.
#
# The pictures decision has more states than it looks: a folder can hold several
# quants and one projector, a parent folder can hold the Unsloth projector, a
# sibling model's folder can hold one that must never be adopted, and a row can
# still point at a file that was right before the model was moved.  Every case
# below builds a real tree in a temp folder and checks the three answers the rest
# of the lab depends on: which projector pairs, what the model file can do, and
# whether pictures can be turned on.

function New-VisionFile($dir, [string]$name, [string]$arch) {
    if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    return (New-TestGguf (Join-Path $dir $name) $arch 1MB)
}

# One layout.  Returns the model path and the projector that must pair with it,
# or "" when nothing may pair.
function New-VisionScenario($root, [int]$id, [string]$fam) {
    # Every case gets its own tree root, so one layout's projector can never be a
    # nearby folder of another case. The model's folder is one below that root.
    $L = Join-Path $root ("c" + $id.ToString("00") + "-" + $fam + "/case")
    New-Item -ItemType Directory -Path $L -Force | Out-Null
    $m = ""
    $e = ""
    switch ($id) {
        1 {  # one projector beside the model
            $m = New-VisionFile $L ("Tiel-$fam.gguf") $fam
            $e = New-VisionFile $L "mmproj-F16.gguf" "clip"
        }
        2 {  # the user's case: one folder, several quants, one projector
            $m = New-VisionFile $L ("Tiel-$fam.gguf") $fam
            foreach ($a in @("qwen35moe", "clover_moe", "inkling2")) {
                if ($a -ne $fam) { [void](New-VisionFile $L ("Tiel-$a.gguf") $a) }
            }
            $e = New-VisionFile $L "mmproj-F16.gguf" "clip"
        }
        3 {  # two projectors, the name picks one
            $m = New-VisionFile $L ("Tiel-$fam.gguf") $fam
            [void](New-VisionFile $L "Qwen-mmproj.gguf" "clip")
            $e = New-VisionFile $L "Tiel-mmproj.gguf" "clip"
        }
        4 {  # two projectors, no name clue: the folder still decides, by name order
            $m = New-VisionFile $L ("Tiel-$fam.gguf") $fam
            $e = New-VisionFile $L "mmproj-A.gguf" "clip"
            [void](New-VisionFile $L "mmproj-B.gguf" "clip")
        }
        5 {  # Unsloth: the projector beside the only model folder
            $m = New-VisionFile (Join-Path $L "models/Tiel") ("Tiel-$fam.gguf") $fam
            $e = New-VisionFile (Join-Path $L "models") "mmproj-F16.gguf" "clip"
        }
        6 {  # beside two model folders: the holder still owns the projector
            $m = New-VisionFile (Join-Path $L "models/Tiel") ("Tiel-$fam.gguf") $fam
            $e = New-VisionFile (Join-Path $L "models") "mmproj-F16.gguf" "clip"
            [void](New-VisionFile (Join-Path $L "models/Other") "Other.gguf" "inkling2")
        }
        7 {  # beside the folder, matched by name even with a second folder
            $m = New-VisionFile (Join-Path $L "models/Tiel") ("Tiel-$fam.gguf") $fam
            [void](New-VisionFile (Join-Path $L "models/Other") "Other.gguf" "inkling2")
            $e = New-VisionFile (Join-Path $L "models") "Tiel-mmproj.gguf" "clip"
        }
        8 {  # only a sibling folder has one: it is the best the tree offers
            $m = New-VisionFile (Join-Path $L "Tiel") ("Tiel-$fam.gguf") $fam
            $e = New-VisionFile (Join-Path $L "Qwen") "mmproj-Qwen.gguf" "clip"
        }
        9 {  # projector in a named subfolder under the model's own folder
            $m = New-VisionFile (Join-Path $L "models") ("Tiel-$fam.gguf") $fam
            $e = New-VisionFile (Join-Path $L "models/mmproj-Tiel") "mmproj-Tiel.gguf" "clip"
        }
        10 { # ... and one named after another model is still the only one
            $m = New-VisionFile (Join-Path $L "models") ("Tiel-$fam.gguf") $fam
            $e = New-VisionFile (Join-Path $L "models/mmproj-Qwen") "mmproj-Qwen.gguf" "clip"
        }
        11 { # the quant suffix does not hide the name
            $m = New-VisionFile $L ("Tiel-UD-Q4_K_M-$fam.gguf") $fam
            $e = New-VisionFile $L "mmproj-Tiel.gguf" "clip"
        }
        12 { # case does not matter
            $m = New-VisionFile $L ("CIBERTIEL-Q4-$fam.gguf") $fam
            $e = New-VisionFile $L "MMPROJ-CIBERTIEL.gguf" "clip"
        }
        13 { # a projector with its own quant suffix
            $m = New-VisionFile $L ("Tiel-UD-Q5_K_XL-$fam.gguf") $fam
            $e = New-VisionFile $L "mmproj-Tiel-F16.gguf" "clip"
        }
        14 { # one projector with a generic name still belongs to the folder
            $m = New-VisionFile $L ("Tiel-$fam.gguf") $fam
            $e = New-VisionFile $L "mmproj-F16.gguf" "clip"
        }
        15 { # two generic projectors: the first by name, and the picker shows both
            $m = New-VisionFile $L ("Tiel-$fam.gguf") $fam
            $e = New-VisionFile $L "mmproj-F16.gguf" "clip"
            [void](New-VisionFile $L "mmproj-Q8_0.gguf" "clip")
        }
        16 { # no projector anywhere
            $m = New-VisionFile $L ("Tiel-$fam.gguf") $fam
        }
        17 { # the folder owns the projector, not the parent
            $m = New-VisionFile (Join-Path $L "Tiel") ("Tiel-$fam.gguf") $fam
            $e = New-VisionFile (Join-Path $L "Tiel") "mmproj-own.gguf" "clip"
            [void](New-VisionFile $L "mmproj-parent.gguf" "clip")
        }
        18 { # a model alone in a folder with no projector
            $m = New-VisionFile (Join-Path $L "only") ("Tiel-$fam.gguf") $fam
        }
        19 { # the model name appears inside the projector name
            $m = New-VisionFile $L ("Tiel-Coder-Q4-$fam.gguf") $fam
            $e = New-VisionFile $L "mmproj-Tiel-Coder.gguf" "clip"
        }
        20 { # the model's own folder wins over two beside it
            $m = New-VisionFile (Join-Path $L "Tiel") ("Tiel-$fam.gguf") $fam
            $e = New-VisionFile (Join-Path $L "Tiel") "mmproj-own.gguf" "clip"
            [void](New-VisionFile $L "mmproj-A.gguf" "clip")
            [void](New-VisionFile $L "mmproj-B.gguf" "clip")
        }
        21 { # a sibling folder named after this model is the only candidate
            $m = New-VisionFile (Join-Path $L "A") ("Tiel-$fam.gguf") $fam
            $e = New-VisionFile (Join-Path $L "B") "mmproj-Tiel.gguf" "clip"
        }
        22 { # the name picks one of two, even with a quant in the model name
            $m = New-VisionFile $L ("Tiel-Q8-$fam.gguf") $fam
            [void](New-VisionFile $L "mmproj-F16.gguf" "clip")
            $e = New-VisionFile $L "mmproj-Tiel-Q8.gguf" "clip"
        }
        23 { # two name matches: the first by name is a stable answer
            $m = New-VisionFile $L ("Tiel-$fam.gguf") $fam
            $e = New-VisionFile $L "mmproj-Tiel-F16.gguf" "clip"
            [void](New-VisionFile $L "mmproj-Tiel-Q8.gguf" "clip")
        }
        24 { # depth does not matter; the model's folder does
            $m = New-VisionFile (Join-Path $L "a/b") ("Tiel-$fam.gguf") $fam
            $e = New-VisionFile (Join-Path $L "a/b") "mmproj-F16.gguf" "clip"
        }
        25 { # a projector in a subfolder, matched by name
            $m = New-VisionFile (Join-Path $L "models") ("Tiel-$fam.gguf") $fam
            $e = New-VisionFile (Join-Path $L "models/extra") "mmproj-Tiel.gguf" "clip"
        }
        default { throw ("no vision scenario " + $id) }
    }
    return @{ Model = $m; Expect = $e }
}

function Show-VisionFlowCheck {
    $root = Join-Path (Get-LabTemp) ("visionflow-" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $root -Force | Out-Null
    $cases = 0
    $fams = @("qwen35moe", "clover_moe", "flint", "inkling2")
    $visionFams = @("qwen35moe", "inkling2")
    $say = {
        param([bool]$ok, [string]$what)
        $script:VfChecks++
        if ($ok) { return }
        $script:VfBad++
        Write-Host ("  FAIL " + $what)
    }
    $script:VfChecks = 0
    $script:VfBad = 0
    try {
        foreach ($id in 1..25) {
            foreach ($fam in $fams) {
                $sc = New-VisionScenario $root $id $fam
                $name = ("L" + $id.ToString("00") + "/" + $fam)
                $want = "$($sc.Expect)"

                # 1. the pairing
                $got = "$(Find-Mmproj "$($sc.Model)")"
                & $say ($got -eq $want) ($name + ": pairing got '" + $got + "', want '" + $want + "'")

                # 2. what the file can do
                $row = @{ arch = $fam; gguf = "$($sc.Model)"; mmproj = ""; vision = $false; family = "$(Get-ArchFamily $fam)" }
                $caps = Get-ModelCaps $row
                $wantMm = ($want -ne "")
                & $say (("$($caps.Mmproj)" -ne "") -eq $wantMm) ($name + ": caps mmproj")
                & $say ([bool]$caps.VisionArch -eq ($visionFams -contains $fam)) ($name + ": caps vision arch")

                # 3. pictures on, which needs both a picture path and a file
                $v = Set-ModelVision $row $true
                $wantOk = ($wantMm -and ($visionFams -contains $fam))
                & $say ([bool]$v.Ok -eq $wantOk) ($name + ": vision toggle")
                if ($wantOk) { & $say ([bool]$row.vision) ($name + ": vision flag set") }

                $cases++
            }
        }

        # A dozen cases that are not a layout: the picker and the apply step.
        & $say ("" -eq (Find-Mmproj "")) "no path, no pairing"
        & $say (@(Get-MmprojChoices "").Count -eq 0) "no path, no choices"

        $one = New-VisionScenario (Join-Path $root "extra") 1 "qwen35moe"
        $rows = @(Get-MmprojChoices "$($one.Model)")
        & $say ($rows.Count -eq 1) "the picker lists the folder projector"
        & $say ("$($rows[0].Path)" -eq "$($one.Expect)") "the folder's projector comes first"
        & $say ("$($rows[0].Label)" -like "*/mmproj-F16.gguf") "the row shows folder/file.gguf"
        & $say (@("same folder", "beside the model", "in a subfolder", "in a nearby folder") -contains "$($rows[0].Where)") "the row says where it sits"
        $ui = @(Get-MmprojRows @{ gguf = "$($one.Model)" })
        & $say ($ui.Count -eq 2 -and "$($ui[$ui.Count - 1].Path)" -eq "") "the picker ends with a file dialog row"

        $flint = @{ arch = "flint"; gguf = "$($one.Model)"; mmproj = ""; vision = $false }
        $r = Set-ModelMmprojFields $flint "$($one.Expect)"
        & $say ((-not $r.Ok) -and ("$($r.Why)" -match "text only")) "Flint is refused a projector"
        & $say ("" -eq "$($flint.mmproj)") "Flint keeps no projector"

        $qwen = @{ arch = "qwen35moe"; gguf = "$($one.Model)"; mmproj = ""; vision = $false }
        $r = Set-ModelMmprojFields $qwen (Join-Path $root "gone-mmproj.gguf")
        & $say ((-not $r.Ok) -and ("$($r.Why)" -match "gone")) "a vanished file is named"
        & $say ("" -eq "$($qwen.mmproj)") "a vanished file is not stored"

        $r = Set-ModelMmprojFields $qwen ""
        & $say (-not $r.Ok) "an empty pick is refused"

        $r = Set-ModelMmprojFields $qwen "$($one.Expect)"
        & $say ($r.Ok -and [bool]$qwen.vision -and "$($qwen.mmproj)" -eq "$($one.Expect)") "a good pick turns pictures on"

        # A stored projector from another folder is kept, not silently swapped:
        # the user's choice survives a rescan.
        $foreign = New-VisionFile (Join-Path $root "foreign") "mmproj-foreign.gguf" "clip"
        $keep = @{ arch = "qwen35moe"; gguf = "$($one.Model)"; mmproj = "$foreign"; vision = $true }
        $kc = Get-ModelCaps $keep
        & $say ("$($kc.Mmproj)" -eq "$foreign") "a stored projector is kept"
    } finally {
        Remove-Item -LiteralPath $root -Recurse -Force -ErrorAction SilentlyContinue
    }
    if ($script:VfBad -eq 0) {
        Write-Host ("vision flow: " + $cases + " cases, " + $script:VfChecks + " checks, 0 failed")
        return $true
    }
    Write-Host ("vision flow: " + $cases + " cases, " + $script:VfChecks + " checks, " + $script:VfBad + " failed")
    return $false
}
