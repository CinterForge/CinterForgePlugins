# cinterforge_build_all_dlc.ps1
#
# Runs:
#   1) download_cinterforge_models_v4.py
#   2) prepare_cinter_sources.py (when building all DLCs or Cinter)
#   3) cinter_adapter.py tensor-test (when Cinter is in scope)
#   4) build_cinter_adapter_corpus.py (ensure approved training corpus when Cinter is in scope)
#   5) cinter_adapter.py cache (precompute frozen Pleias/VAE features)
#   6) cinter_adapter.py train-cached (train/resume paired-semantic Cinter adapter)
#   7) generate_onnx_bake_plan.py
#   8) bake_onnx_from_plan.py
#
# This PowerShell wrapper intentionally accepts the same GNU-style arguments
# as cinterforge_build_all_dlc.sh, for cross-platform copy/paste parity.

$ErrorActionPreference = "Stop"

function Show-Usage {
    Write-Host @"
Usage:
  .\cinterforge_build_all_dlc.ps1 [options]

Options:
  --device VALUE        auto, cpu, cuda, or mps. Used by Cinter tensor/cache/train and bake. Default: auto
  --limit N            Max bake jobs. Passed only to bake step. Default: 0/all
  --limit-sd15 N       Max SD1.5 LoRA jobs in bake plan. Passed only to plan step. Default: 2
  --limit-sdxl N       Max SDXL LoRA jobs in bake plan. Passed only to plan step. Default: 2
  --lora-scale VALUE   LoRA scale. Passed only to bake step. Default: 1.0
  --input-family PATH          CSV input family. Passed only to download step.
  --root PATH          Model root. Passed to all steps where relevant. Default: Builds/Models
  --dry-run            Download dry-run + bake dry-run. Plan step still runs from report.
  --overwrite          Redownload/rebuild existing outputs.
  --only-dlc NAME      Only download/update/build one exact DLC folder.
  --force-dlc NAME     Delete and rebuild one exact DLC folder.
  --skip-download      Skip step 1.
  --skip-plan          Skip step 2.
  --skip-bake          Skip step 3.
  --skip-cinter-construction  Skip Cinter source validation, corpus, cache, and adapter training steps.
  --manifest-only      Step 3 writes model/template manifests only; no ONNX baking.
  -h, --help           Show help.
"@
}

function Fail-Usage([string]$Message) {
    Write-Error $Message
    Show-Usage
    exit 2
}

function Get-RequiredValue([object[]]$ArgList, [int]$Index, [string]$Name) {
    if (($Index + 1) -ge $ArgList.Count) {
        Fail-Usage "Missing value for $Name"
    }

    $Value = [string]$ArgList[$Index + 1]
    if ($Value.StartsWith("--")) {
        Fail-Usage "Missing value for $Name"
    }

    return $Value
}

function Resolve-FromRepo([string]$RepoRoot, [string]$PathValue) {
    $Expanded = [Environment]::ExpandEnvironmentVariables($PathValue)

    if ([System.IO.Path]::IsPathRooted($Expanded)) {
        return $Expanded
    }

    return (Join-Path $RepoRoot $Expanded)
}

$Device = "auto"
$Limit = "0"
$LimitSd15 = "2"
$LimitSdxl = "2"
$LoraScale = "1.0"
$Root = "Builds/Models"
$InputFamily = "CinterForge DLCs"
$DryRun = $false
$Overwrite = $false
$OnlyDlc = ""
$ForceDlc = ""
$SkipDownload = $false
$SkipPlan = $false
$SkipBake = $false
$ManifestOnly = $false
$SkipCinterConstruction = $false

$i = 0
while ($i -lt $args.Count) {
    $Arg = [string]$args[$i]

    switch ($Arg) {
        "--device" {
            $Device = Get-RequiredValue $args $i "--device"
            $i += 2
            continue
        }
        "--limit" {
            $Limit = Get-RequiredValue $args $i "--limit"
            $i += 2
            continue
        }
        "--limit-sd15" {
            $LimitSd15 = Get-RequiredValue $args $i "--limit-sd15"
            $i += 2
            continue
        }
        "--limit-sdxl" {
            $LimitSdxl = Get-RequiredValue $args $i "--limit-sdxl"
            $i += 2
            continue
        }
        "--lora-scale" {
            $LoraScale = Get-RequiredValue $args $i "--lora-scale"
            $i += 2
            continue
        }
        "--input-family" {
            $InputFamily = Get-RequiredValue $args $i "--input-family"
            $i += 2
            continue
        }
        "--root" {
            $Root = Get-RequiredValue $args $i "--root"
            $i += 2
            continue
        }
        "--dry-run" {
            $DryRun = $true
            $i += 1
            continue
        }
        "--overwrite" {
            $Overwrite = $true
            $i += 1
            continue
        }
        "--only-dlc" {
            $OnlyDlc = Get-RequiredValue $args $i "--only-dlc"
            $i += 2
            continue
        }
        "--force-dlc" {
            $ForceDlc = Get-RequiredValue $args $i "--force-dlc"
            $i += 2
            continue
        }
        "--skip-download" {
            $SkipDownload = $true
            $i += 1
            continue
        }
        "--skip-plan" {
            $SkipPlan = $true
            $i += 1
            continue
        }
        "--skip-bake" {
            $SkipBake = $true
            $i += 1
            continue
        }
        "--skip-cinter-construction" {
            $SkipCinterConstruction = $true
            $i += 1
            continue
        }
        "--manifest-only" {
            $ManifestOnly = $true
            $i += 1
            continue
        }
        "-h" {
            Show-Usage
            exit 0
        }
        "--help" {
            Show-Usage
            exit 0
        }
        default {
            Fail-Usage "Unknown argument: $Arg"
        }
    }
}

if (@("auto", "cpu", "cuda", "mps") -notcontains $Device) {
    Fail-Usage "Unsupported --device value: $Device. Use auto, cpu, cuda, or mps."
}

foreach ($NumberPair in @(@("--limit", $Limit), @("--limit-sd15", $LimitSd15), @("--limit-sdxl", $LimitSdxl))) {
    $Parsed = 0
    if (![int]::TryParse([string]$NumberPair[1], [ref]$Parsed)) {
        Fail-Usage "Invalid $($NumberPair[0]) value: $($NumberPair[1])"
    }
}

$ParsedLoraScale = 0.0
if (![double]::TryParse([string]$LoraScale, [System.Globalization.NumberStyles]::Float, [System.Globalization.CultureInfo]::InvariantCulture, [ref]$ParsedLoraScale)) {
    Fail-Usage "Invalid --lora-scale value: $LoraScale"
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = $ScriptDir

while ($RepoRoot -and !(Test-Path (Join-Path $RepoRoot "CinterForgeServer"))) {
    $Parent = Split-Path -Parent $RepoRoot
    if ($Parent -eq $RepoRoot) {
        break
    }
    $RepoRoot = $Parent
}

if (!(Test-Path (Join-Path $RepoRoot "CinterForgeServer"))) {
    Write-Error "Could not find repo root containing CinterForgeServer."
    exit 1
}

Set-Location $RepoRoot

$PythonCandidates = @(
    (Join-Path $RepoRoot "Builds/cinterenv/Scripts/python.exe"),
    (Join-Path $RepoRoot "Builds/cinterenv/Scripts/python.exe")
)

$Python = $PythonCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (!$Python) {
    Write-Error "Missing venv Python. Checked: $($PythonCandidates -join ', '). Run: .\Cinter setup"
    exit 1
}

$DownloadScript = Join-Path $RepoRoot "CinterForgePlugins/pipeline/setup/models/download_cinterforge_models_v4.py"
$CinterPrepScript = Join-Path $RepoRoot "CinterForgeServer/cf/build_cinterforge/dlc/prepare_cinter_sources.py"
$CinterAdapterScript = Join-Path $RepoRoot "CinterForgeServer/cf/build_cinterforge/dlc/cinter_adapter.py"
$CinterDistillScript = Join-Path $RepoRoot "CinterForgeServer/cf/build_cinterforge/dlc/cinter_adapter_distill.py"
$CinterCorpusScript = Join-Path $RepoRoot "CinterForgeServer/cf/build_cinterforge/dlc/build_cinter_adapter_corpus.py"
$GenerateScript = Join-Path $RepoRoot "CinterForgeServer/cf/build_cinterforge/dlc/generate_onnx_bake_plan.py"
$BakeScript = Join-Path $RepoRoot "CinterForgeServer/cf/build_cinterforge/dlc/bake_onnx_from_plan.py"

foreach ($Required in @($DownloadScript, $CinterPrepScript, $CinterAdapterScript, $CinterDistillScript, $CinterCorpusScript, $GenerateScript, $BakeScript)) {
    if (!(Test-Path $Required)) {
        Write-Error "Missing pipeline script: $Required"
        exit 1
    }
}

$Root = Resolve-FromRepo $RepoRoot $Root

$Report = Join-Path $Root "_download_report.json"
$Plan = Join-Path $Root "_onnx_bake_plan.json"
$Results = Join-Path $Root "_onnx_bake_results.json"
$DlcRoot = $Root

if ((Split-Path -Leaf $Root).ToLowerInvariant() -eq "dlc") {
    Write-Error "--root must point at the Models folder, not a nested DLC folder: $Root"
    exit 2
}

Write-Host "Repo root: $RepoRoot"
Write-Host "Python: $Python"
Write-Host "Model root: $Root"
Write-Host "CSV input family: $InputFamily"
Write-Host "Device: $Device"
Write-Host "Dry run: $DryRun"
Write-Host "Overwrite: $Overwrite"
if ($OnlyDlc) { Write-Host "Only DLC: $OnlyDlc" }
if ($ForceDlc) { Write-Host "Force DLC: $ForceDlc" }

if (!$SkipDownload) {
    Write-Host ""
    Write-Host "================================================================================"
    Write-Host "STEP 1/8: DOWNLOAD / CLONE MODELS"
    Write-Host "================================================================================"

    $DownloadArgs = @($DownloadScript, "--input-family", $InputFamily, "--root", $Root, "--report", $Report)

    if ($DryRun) { $DownloadArgs += "--dry-run" }
    if ($Overwrite) { $DownloadArgs += "--overwrite" }
    if ($OnlyDlc) { $DownloadArgs += @("--only-dlc", $OnlyDlc) }
    if ($ForceDlc) { $DownloadArgs += @("--force-dlc", $ForceDlc) }

    & $Python @DownloadArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
else {
    Write-Host ""
    Write-Host "STEP 1/8: SKIPPED DOWNLOAD"
}

# Cinter source validation is a construction gate, not an ONNX bake job.
if ($SkipCinterConstruction) {
    Write-Host ""
    Write-Host "STEPS 2-6/8: SKIPPED CINTER CONSTRUCTION (--skip-cinter-construction)"
}
elseif (!$OnlyDlc -or $OnlyDlc -eq "Cinter") {
    Write-Host ""
    Write-Host "================================================================================"
    Write-Host "STEP 2/8: VALIDATE CINTER SOURCES / FREEZE CONDITIONING INTERFACE"
    Write-Host "================================================================================"
    $CinterPrepArgs = @($CinterPrepScript, "--root", $Root)
    if ($DryRun) { $CinterPrepArgs += "--dry-run" }
    & $Python @CinterPrepArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    if (!$DryRun) {
        Write-Host ""
        Write-Host "================================================================================"
        Write-Host "STEP 3/8: VERIFY REAL PLEIAS -> ADAPTER -> MITSUA TENSOR PATH"
        Write-Host "================================================================================"
        & $Python $CinterAdapterScript "--root" $Root "--device" $Device "tensor-test"
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } else {
        Write-Host "STEP 3/8: SKIPPED CINTER TENSOR TEST (dry-run)"
    }

    Write-Host ""
    Write-Host "================================================================================"
    Write-Host "STEP 4/8: ENSURE APPROVED CINTER ADAPTER TRAINING CORPUS"
    Write-Host "================================================================================"
    if ($DryRun) {
        & $Python $CinterCorpusScript "--check-only" *> $null
        if ($LASTEXITCODE -eq 0) {
            Write-Host "Cinter adapter corpus: already current"
        } else {
            Write-Host "Cinter adapter corpus: not present/current; normal setup will download it"
        }
        Write-Host "STEP 5/8: SKIPPED CINTER FEATURE CACHE (dry-run)"
        Write-Host "STEP 6/8: SKIPPED CINTER ADAPTER TEACHER DISTILLATION (dry-run)"
    } else {
        & $Python $CinterCorpusScript
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        Write-Host ""
        Write-Host "================================================================================"
        Write-Host "STEP 5/8: CACHE FROZEN PLEIAS + MITSUA VAE TRAINING FEATURES"
        Write-Host "================================================================================"
        & $Python $CinterAdapterScript "--root" $Root "--device" $Device "cache"
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        Write-Host ""
        Write-Host "================================================================================"
        Write-Host "STEP 6/8: DISTILL MITSUA CONDITIONING INTO CINTER ADAPTER"
        Write-Host "================================================================================"
        $DistilledAdapter = Join-Path $Root "Cinter/_construction/adapter_distilled"
        & $Python $CinterDistillScript "--root" $Root "--output" $DistilledAdapter "--prepare-teacher"
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $Python $CinterDistillScript "--root" $Root "--device" $Device "--output" $DistilledAdapter
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        Write-Host ""
        Write-Host "================================================================================"
        Write-Host "STEP 6B/8: PASS 16 V4-ANCHORED RESIDUAL SEMANTIC CONNECTOR + MANIFOLD GUARD"
        Write-Host "================================================================================"
        $DistilledWeights = Join-Path $DistilledAdapter "adapter.pt"
        $JointAdapter = Join-Path $Root "Cinter/_construction/adapter"
        & $Python $CinterAdapterScript "--root" $Root "--device" $Device "train-cached" "--output" $JointAdapter "--initial-adapter" $DistilledWeights
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

if (!$SkipPlan) {
    Write-Host ""
    Write-Host "================================================================================"
    Write-Host "STEP 7/8: GENERATE ONNX BAKE PLAN"
    Write-Host "================================================================================"

    $GenerateArgs = @(
        $GenerateScript,
        "--root", $Root,
        "--report", $Report,
        "--out", $Plan,
        "--limit-sd15", $LimitSd15,
        "--limit-sdxl", $LimitSdxl
    )

    if ($OnlyDlc) { $GenerateArgs += @("--only-dlc", $OnlyDlc) }
    if ($ForceDlc) { $GenerateArgs += @("--force-dlc", $ForceDlc) }

    & $Python @GenerateArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
else {
    Write-Host ""
    Write-Host "STEP 7/8: SKIPPED PLAN GENERATION"
}

if (!$SkipBake) {
    Write-Host ""
    Write-Host "================================================================================"
    if ($ManifestOnly) {
        Write-Host "STEP 8/8: WRITE MODEL/TEMPLATE MANIFESTS"
    } else {
        Write-Host "STEP 8/8: BAKE / EXPORT ONNX MODELS"
    }
    Write-Host "================================================================================"

    $BakeArgs = @(
        $BakeScript,
        "--plan", $Plan,
        "--results", $Results,
        "--dlc-root", $DlcRoot,
        "--device", $Device,
        "--lora-scale", $LoraScale
    )

    if ($ManifestOnly) { $BakeArgs += "--manifest-only" }

    if ([int]$Limit -gt 0) { $BakeArgs += @("--limit", $Limit) }
    if ($DryRun) { $BakeArgs += "--dry-run" }
    if ($Overwrite) { $BakeArgs += "--overwrite" }
    if ($OnlyDlc) { $BakeArgs += @("--only-dlc", $OnlyDlc) }
    if ($ForceDlc) { $BakeArgs += @("--force-dlc", $ForceDlc) }

    & $Python @BakeArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
else {
    Write-Host ""
    Write-Host "STEP 8/8: SKIPPED BAKE"
}

Write-Host ""
Write-Host "================================================================================"
Write-Host "DONE"
Write-Host "================================================================================"
