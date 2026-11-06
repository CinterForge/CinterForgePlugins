# Relocated PowerShell producer functions; phase integration pending.

function Update-CinterForgeDlcs {
  if (-not $GenerateDlcs) {
    Write-Host "[setup] DLC/model update skipped. Use .\Cinter setup --update-dlcs to download, plan, and bake DLC model inputs."
    return
  }

  $Pipeline = Join-Path $ScriptDir "dlc\cinterforge_build_all_dlc.ps1"
  if (-not (Test-Path -LiteralPath $Pipeline)) { throw "[setup] DLC build pipeline not found: $Pipeline" }

  $StateTool = Join-Path $ScriptDir "setup\models\compute_dlc_state.py"
  $StateDir = Join-Path $BuildsRoot "Intermediates\Dirty\DLC"
  $CurrentStatePath = Join-Path $StateDir "current_inputs.json"
  $AppliedStatePath = Join-Path $StateDir "applied_inputs.json"
  $CurrentDigest = ""
  $AppliedDigest = ""
  $OutputsComplete = (Test-Path -LiteralPath (Join-Path $BuildsRoot "Models\cinterforge_dlcs.json")) -and
                     (Test-Path -LiteralPath (Join-Path $BuildsRoot "SteamPipe\PlugIns\generative_models.json"))

  if (Test-Path -LiteralPath $StateTool) {
    & $VenvPython $StateTool --repo-root $RepoRoot --output $CurrentStatePath
    if ($LASTEXITCODE -ne 0) { throw "[setup] failed to compute current DLC input state." }
    $CurrentDigest = [string]((Get-Content -Raw -LiteralPath $CurrentStatePath | ConvertFrom-Json).digest)
    if (Test-Path -LiteralPath $AppliedStatePath) {
      $AppliedDigest = [string]((Get-Content -Raw -LiteralPath $AppliedStatePath | ConvertFrom-Json).digest)
    }
  }

  if ($UpdateData -and $CurrentDigest -and ($CurrentDigest -eq $AppliedDigest) -and $OutputsComplete) {
    Write-Host "[setup] DLC inputs unchanged and required manifests are complete; skipped DLC acquisition and ONNX pipeline."
    return
  }

  Write-Host "[setup] DLC/model update enabled by --generate-dlcs/--update-dlcs."
  Write-Host "[setup] Running download, ONNX bake-plan generation, and bake/export pipeline..."
  & powershell -ExecutionPolicy Bypass -File $Pipeline --skip-cinter-construction
  if ($LASTEXITCODE -ne 0) { throw "[setup] DLC/model update failed with exit code $LASTEXITCODE." }

  if (Test-Path -LiteralPath $StateTool) {
    & $VenvPython $StateTool --repo-root $RepoRoot --output $CurrentStatePath
    if ($LASTEXITCODE -ne 0) { throw "[setup] failed to record current DLC state." }
    New-Item -ItemType Directory -Force -Path $StateDir | Out-Null
    Copy-Item -Force -LiteralPath $CurrentStatePath -Destination $AppliedStatePath
    Write-Host "[setup] Recorded successful DLC producer input state: $AppliedStatePath"
  }
}

function Refresh-InternalCinterCard {
  if (-not $UpdateCinter) { return }
  $Generator = Join-Path $ScriptDir "assets/generate_build_assets.py"
  if (-not (Test-Path -LiteralPath $Generator)) { throw "[setup] generate_build_assets.py not found: $Generator" }
  Write-Host "[setup] Repacking only CONV-CINTER from the freshly forced Cinter RAG."
  Write-Host "[setup] This does not touch Packs, MODs, runtime PlugIns, or consumer downloads."
  $CinterRoot = Split-Path $RepoRoot -Parent
  & $VenvPython $Generator --repo-root $RepoRoot --cinter-root $CinterRoot --skip-examples --skip-dlc-update --skip-rags --skip-mods --skip-packs --only-template CONV-CINTER --force-template CONV-CINTER
  if ($LASTEXITCODE -ne 0) { throw "[setup] CONV-CINTER refresh failed with exit code $LASTEXITCODE" }
  Write-Host "[setup] CONV-CINTER refreshed in Builds\Templates\CONV-CINTER.jpg."
  Write-Host "[setup] A running Debug app will read the replacement card on its next Cinter RAG status/chat request."
}

function Test-AssetInputDirty {
  if (-not $GenerateBuildAssets -or -not $AssetDirtyCheck -or $ForceAssetRefresh) { return }
  $StateTool = Join-Path $ScriptDir "assets/compute_asset_input_state.py"
  if (-not (Test-Path -LiteralPath $StateTool)) { throw "[setup] asset input state tool not found: $StateTool" }
  & $VenvPython $StateTool --repo-root $RepoRoot --output $AssetInputStateFile
  if ($LASTEXITCODE -ne 0) { throw "[setup] failed to compute asset input state." }
  $CurrentState = Get-Content -Raw -LiteralPath $AssetInputStateFile | ConvertFrom-Json
  $AppliedDigest = ""
  if (Test-Path -LiteralPath $AssetAppliedStateFile) {
    $AppliedState = Get-Content -Raw -LiteralPath $AssetAppliedStateFile | ConvertFrom-Json
    $AppliedDigest = [string]$AppliedState.digest
  }
  if (-not $UpdateAssets -and $AppliedDigest -and ([string]$CurrentState.digest -eq $AppliedDigest)) {
    $script:GenerateBuildAssets = $false
    $script:AutoAssetRefresh = $false
    Write-Host "[setup] Registry, DLC, RAG, and template inputs match the last successful asset build; nothing is dirty."
  } else {
    $Selector = Join-Path $ScriptDir "assets/select_dirty_asset_targets.py"
    $Selection = Join-Path $BuildsRoot "Intermediates\Dirty\Assets\dirty_targets.json"
    if (-not (Test-Path -LiteralPath $Selector)) { throw "[setup] asset target selector not found: $Selector" }
    $SelectorArgs = @("--repo-root", $RepoRoot, "--current", $AssetInputStateFile, "--applied", $AssetAppliedStateFile, "--output", $Selection)
    if ($RepackAllAssets) {
      $SelectorArgs += "--force-all"
      Write-Host "[setup] Explicit payload migration: selecting all generated templates, MODs, and Packs."
    }
    & $VenvPython $Selector @SelectorArgs | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "[setup] failed to resolve dirty asset targets." }
    $script:AssetDirtySelectionFile = $Selection
    $Dirty = Get-Content -Raw -LiteralPath $Selection | ConvertFrom-Json
    $DirtyTemplateCount = @($Dirty.dirty_templates).Count
    $DirtyModCount = @($Dirty.selected_mod_stems).Count
    $DirtyPackCount = @($Dirty.selected_pack_stems).Count
    Write-Host "[setup] Dirty asset targets: templates=$DirtyTemplateCount mods=$DirtyModCount packs=$DirtyPackCount."
    if ($DirtyTemplateCount -eq 0 -and $DirtyModCount -eq 0 -and $DirtyPackCount -eq 0) {
      $script:GenerateBuildAssets = $false
      $script:AutoAssetRefresh = $false
      if (-not $UpdateAssets) {
        $AppliedParent = Split-Path -Parent $AssetAppliedStateFile
        New-Item -ItemType Directory -Force -Path $AppliedParent | Out-Null
        Copy-Item -Force -LiteralPath $AssetInputStateFile -Destination $AssetAppliedStateFile
        Write-Host "[setup] No semantic asset targets are dirty; migrated the applied asset state and skipped generation."
      } else {
        Write-Host "[setup] No semantic asset targets are dirty."
      }
    } else {
      Write-Host "[setup] Rebuilding only those templates and their owning MOD/Pack payloads."
    }
  }
}

function Save-AppliedAssetState {
  if (-not $GenerateBuildAssets) { return }
  $StateTool = Join-Path $ScriptDir "assets/compute_asset_input_state.py"
  if (-not (Test-Path -LiteralPath $StateTool)) {
    throw "[setup] asset input state tool not found after generation: $StateTool"
  }
  # Generation can legitimately rewrite watched template/DLC outputs. Record
  # the post-generation state, not the pre-generation snapshot used to decide
  # what was dirty, or the next run will falsely see the generator's own work
  # as new input changes.
  & $VenvPython $StateTool --repo-root $RepoRoot --output $AssetInputStateFile
  if ($LASTEXITCODE -ne 0) { throw "[setup] failed to compute post-generation asset input state." }
  $Parent = Split-Path -Parent $AssetAppliedStateFile
  New-Item -ItemType Directory -Force -Path $Parent | Out-Null
  Copy-Item -Force -LiteralPath $AssetInputStateFile -Destination $AssetAppliedStateFile
  Write-Host "[setup] Recorded successful post-generation asset input state: $AssetAppliedStateFile"
}
