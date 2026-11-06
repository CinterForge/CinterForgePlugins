# Relocated PowerShell producer functions; phase integration pending.

function Ensure-GenerativeModelsManifest {
  param([string] $Reason)

  $RuntimeManifest = Join-Path $BuildsRoot "Templates\generative_models.json"
  $SourceManifest = Join-Path $RepoRoot "CinterForgeWebApp\data\generative_models.json"
  $DlcPipeline = Join-Path $ScriptDir "dlc\cinterforge_build_all_dlc.ps1"

  Write-Host "[setup] Ensuring app model inventory ($Reason)..."
  New-Item -ItemType Directory -Force -Path (Split-Path -Parent $RuntimeManifest) | Out-Null

  if (Test-Path -LiteralPath $SourceManifest) {
    Copy-Item -LiteralPath $SourceManifest -Destination $RuntimeManifest -Force
    Write-Host "[setup] Staged model inventory: $SourceManifest -> $RuntimeManifest"
    return
  }

  if ($SkipModels) {
    Write-Host "[setup] WARNING: model inventory missing and model sync is skipped: $RuntimeManifest"
    return
  }

  if (Test-Path -LiteralPath $DlcPipeline) {
    Write-Host "[setup] Source model inventory not found; generating via DLC manifest pipeline..."
    & powershell -ExecutionPolicy Bypass -File $DlcPipeline --manifest-only
    if ($LASTEXITCODE -ne 0) { Write-Host "[setup] WARNING: DLC/model manifest generation failed with exit code $LASTEXITCODE." }
  } else {
    Write-Host "[setup] WARNING: DLC pipeline script not found: $DlcPipeline"
  }

  if (-not (Test-Path -LiteralPath $RuntimeManifest)) {
    throw "[setup] missing runtime model inventory after setup: $RuntimeManifest. Run the model/DLC manifest step or restore CinterForgeWebApp\data\generative_models.json, then rerun setup."
  }

  Write-Host "[setup] Runtime model inventory ready: $RuntimeManifest"
}
