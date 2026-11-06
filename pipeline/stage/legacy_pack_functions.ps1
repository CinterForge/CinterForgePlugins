# Relocated PowerShell producer functions; phase integration pending.

function Invoke-CinterForgePackCloudflareSync {
  param([string] $Mode)

  if ($SkipPackSync) {
    Write-Host "[setup] Optional Pack/MOD Cloudflare sync skipped. Use --sync-packs to refresh published Pack cards."
    return
  }

  $SyncScript = Join-Path $ScriptDir "publishing/cloudflare_r2_sync.py"
  $Provider = if ($env:CINTERFORGE_PACKS_CLOUDFLARE_PROVIDER) { $env:CINTERFORGE_PACKS_CLOUDFLARE_PROVIDER } else { "cloudflare_r2_usdz" }
  $Prefix = if ($env:CINTERFORGE_PACKS_CLOUDFLARE_PREFIX) { $env:CINTERFORGE_PACKS_CLOUDFLARE_PREFIX } else { "packs" }
  $Config = if ($env:CINTERFORGE_CLOUDFLARE_CONFIG) { $env:CINTERFORGE_CLOUDFLARE_CONFIG } else { Join-Path $HOME "dev\config.json" }
  $PacksDir = Join-Path $BuildsRoot "SteamPipe\Packs"

  if (-not (Test-Path -LiteralPath $SyncScript)) {
    Write-Host "[setup] WARNING: Cloudflare sync script not found: $SyncScript"
    return
  }
  if ($Mode -eq "upload-sync") {
    Write-Host "[setup] WARNING: Pack Cloudflare upload requested but refused; setup is download-only."
    return
  }

  New-Item -ItemType Directory -Force -Path $PacksDir | Out-Null
  Write-Host "[setup] Cloudflare $Mode Packs: provider=$Provider prefix=$Prefix local=$PacksDir"
  $OldPythonPath = $env:PYTHONPATH
  try {
    $env:PYTHONPATH = "$ServerDir;$RepoRoot;$OldPythonPath"
    $SyncArgs = @($SyncScript, $Mode, "--config", $Config, "--provider", $Provider, "--prefix", $Prefix, "--local", $PacksDir, "--extension", ".jpg")
    if ($Mode -eq "upload-sync") { $SyncArgs += "--no-delete" }
    & $VenvPython @SyncArgs
    if ($LASTEXITCODE -ne 0) { Write-Host "[setup] WARNING: Pack Cloudflare $Mode failed; keeping local Packs folder as-is." }
  } finally {
    $env:PYTHONPATH = $OldPythonPath
    $global:LASTEXITCODE = 0
  }
}
