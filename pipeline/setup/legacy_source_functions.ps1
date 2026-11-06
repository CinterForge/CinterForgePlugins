# Relocated PowerShell producer functions; phase integration pending.

function Get-PublishedAssetInputsForUpdate {
  if (-not $AssetDirtyCheck) { return }

  # Maintainer --update-data is the producer. Do not download the previously
  # published source-template/RAG outputs back into transient intermediates.
  # Refresh only genuine external authoring sources before dirty evaluation.
  if ($UpdateData) {
    Write-Host "[setup] Maintainer update-data: published source-template/RAG download skipped; refreshing external authoring sources only."
    $externalAssistantSync = Join-Path $ScriptDir "external/external_assistant_sources.py"
    if (-not (Test-Path -LiteralPath $externalAssistantSync -PathType Leaf)) {
      throw "[setup] update-data requires the external Assistant source synchronizer: $externalAssistantSync"
    }
    $externalTemplateSync = Join-Path $ScriptDir "external/external_template_sources.py"
    if (-not (Test-Path -LiteralPath $externalTemplateSync -PathType Leaf)) {
      throw "[setup] update-data requires the external template source synchronizer: $externalTemplateSync"
    }
    & $VenvPython -u $externalAssistantSync --repo-root $RepoRoot
    if ($LASTEXITCODE -ne 0) { throw "[setup] external Assistant project sync failed with exit code $LASTEXITCODE" }
    & $VenvPython -u $externalTemplateSync --repo-root $RepoRoot
    if ($LASTEXITCODE -ne 0) { throw "[setup] external Assistant template sync failed with exit code $LASTEXITCODE" }
    return
  }

  # --update-assets consumes local producer outputs and local template edits.
  # Never replace them with previously published RAG/template archives.
  if ($UpdateAssets) {
    $externalTemplateSync = Join-Path $ScriptDir "external/external_template_sources.py"
    if (-not (Test-Path -LiteralPath $externalTemplateSync -PathType Leaf)) {
      throw "[setup] update-assets requires the external template source synchronizer: $externalTemplateSync"
    }
    Write-Host "[setup] Asset-only mode: refreshing external template mirrors; published input download skipped."
    & $VenvPython -u $externalTemplateSync --repo-root $RepoRoot
    if ($LASTEXITCODE -ne 0) { throw "[setup] external Assistant template sync failed with exit code $LASTEXITCODE" }
    return
  }

  $syncScript = Join-Path $ScriptDir "orchestration/product_asset_sync.py"
  $configPath = $env:CINTERFORGE_CONFIG_JSON
  if (-not $configPath) { $configPath = Join-Path $HOME "dev\config.json" }
  if (-not (Test-Path -LiteralPath $configPath)) {
    $fallback = Join-Path $HOME "cfdev\config.json"
    if (Test-Path -LiteralPath $fallback) { $configPath = $fallback }
  }
  if (-not (Test-Path -LiteralPath $syncScript)) {
    throw "[setup] Published asset-input sync tool is missing: $syncScript"
  }
  if (-not (Test-Path -LiteralPath $configPath)) {
    throw "[setup] --update-assets requires the internal product config to retrieve published source templates and RAGs: $configPath"
  }

  $externalAssistantSync = Join-Path $ScriptDir "external/external_assistant_sources.py"
  if (-not (Test-Path -LiteralPath $externalAssistantSync -PathType Leaf)) {
    throw "[setup] external Assistant project sync tool is missing: $externalAssistantSync"
  }
  Write-Host "[setup] Resolving externally-authored Assistant projects before published asset staging."
  & $VenvPython -u $externalAssistantSync --repo-root $RepoRoot
  if ($LASTEXITCODE -ne 0) {
    throw "[setup] external Assistant project sync failed with exit code $LASTEXITCODE"
  }

  Write-Host "[setup] Retrieving and staging the latest published source templates and generated RAGs before asset evaluation."
  & $VenvPython $syncScript download --repo-root $RepoRoot --config $configPath --only-asset-inputs --skip-pack-payloads
  if ($LASTEXITCODE -ne 0) {
    throw "[setup] Published source template/RAG retrieval/staging failed with exit code $LASTEXITCODE"
  }

  $externalTemplateSync = Join-Path $ScriptDir "external/external_template_sources.py"
  if (-not (Test-Path -LiteralPath $externalTemplateSync -PathType Leaf)) {
    throw "[setup] external Assistant template sync tool is missing: $externalTemplateSync"
  }
  Write-Host "[setup] Resolving externally-authored Assistant templates before dirty evaluation."
  & $VenvPython -u $externalTemplateSync --repo-root $RepoRoot
  if ($LASTEXITCODE -ne 0) {
    throw "[setup] external Assistant template sync failed with exit code $LASTEXITCODE"
  }

  Write-Host "[setup] Published and external source templates plus generated RAGs verified and staged before dirty evaluation; Cinter RAG and authoritative CraftMaster RAG source folders were left untouched."
}

function Build-AssistantCatalog {
  $AssistantRoot = Join-Path $RepoRoot "CinterForgePlugins\Assistants"
  $Builder = Join-Path $RepoRoot "CinterForgePlugins\Tools\build_assistant.py"
  $Catalog = Join-Path $BuildsRoot "Assistants\assistant_catalog.json"

  if (-not (Test-Path -LiteralPath $Builder -PathType Leaf)) {
    throw "[setup] Assistant catalog builder not found: $Builder"
  }
  if (-not (Test-Path -LiteralPath $AssistantRoot -PathType Container)) {
    throw "[setup] Assistant project root not found: $AssistantRoot"
  }

  Write-Host "[setup] Validating and staging all Assistant projects."
  $PreviousPythonPath = $env:PYTHONPATH
  $CommonPythonPath = Join-Path $ScriptDir "common"
  try {
    if ([string]::IsNullOrWhiteSpace($PreviousPythonPath)) {
      $env:PYTHONPATH = $CommonPythonPath
    } else {
      $env:PYTHONPATH = "$CommonPythonPath$([IO.Path]::PathSeparator)$PreviousPythonPath"
    }

    & $VenvPython -u $Builder $AssistantRoot --repo-root $RepoRoot --all --clean
    if ($LASTEXITCODE -ne 0) {
      throw "[setup] Assistant catalog build failed with exit code $LASTEXITCODE"
    }
  } finally {
    $env:PYTHONPATH = $PreviousPythonPath
  }

  if (-not (Test-Path -LiteralPath $Catalog -PathType Leaf)) {
    throw "[setup] Assistant catalog was not generated: $Catalog"
  }

  $CatalogData = Get-Content -Raw -LiteralPath $Catalog | ConvertFrom-Json
  $AssistantCount = if ($null -ne $CatalogData.assistant_count) { [int]$CatalogData.assistant_count } else { @($CatalogData.assistants).Count }
  $PackCount = if ($null -ne $CatalogData.pack_count) { [int]$CatalogData.pack_count } else { 0 }
  $TemplateCount = if ($null -ne $CatalogData.template_count) { [int]$CatalogData.template_count } else { 0 }
  Write-Host "[setup] Assistant catalog current: $Catalog (assistants=$AssistantCount packs=$PackCount templates=$TemplateCount)"
}

function Ensure-RawTemplateAssets {
  $SourceRoot = Join-Path $RepoRoot "CinterForgePlugins\Templates"
  $DestRoot = Join-Path $BuildsRoot "Templates"

  if (-not (Test-Path -LiteralPath $SourceRoot)) {
    Write-Host "[setup] WARNING: template source folder not found; Builds/Templates cannot be refreshed: $SourceRoot"
    return
  }

  New-Item -ItemType Directory -Force -Path $DestRoot | Out-Null
  Write-Host "[setup] Ensuring raw template assets: $SourceRoot -> $DestRoot"

  $SourceFiles = Get-ChildItem -LiteralPath $SourceRoot -Recurse -File -Force -ErrorAction SilentlyContinue
  foreach ($SourceFile in $SourceFiles) {
    $Relative = $SourceFile.FullName.Substring($SourceRoot.Length).TrimStart('\', '/')
    if ($Relative -match '(^|[\\/])\.DS_Store$') { continue }
    if ($Relative -match '(^|[\\/])__pycache__([\\/]|$)') { continue }
    if ($Relative -match '\.(pyc|pyo)$') { continue }

    $Dest = Join-Path $DestRoot $Relative
    $DestParent = Split-Path -Parent $Dest
    New-Item -ItemType Directory -Force -Path $DestParent | Out-Null

    if (-not (Test-Path -LiteralPath $Dest)) {
      Copy-Item -LiteralPath $SourceFile.FullName -Destination $Dest -Force
      $script:TemplateAssetsAdded += 1
      Write-Host "[setup] TEMPLATE added: Builds/Templates/$($Relative -replace '\\','/')"
      continue
    }

    # Setup owns only raw template-source synchronization. It compares bytes so
    # regenerated cards are never touched, while stale PSD/JS/RAG/source assets
    # are refreshed before the app automation renders final card artwork.
    $SourceHash = (Get-FileHash -LiteralPath $SourceFile.FullName -Algorithm SHA256).Hash
    $DestHash = (Get-FileHash -LiteralPath $Dest -Algorithm SHA256).Hash
    if ($SourceHash -ne $DestHash) {
      Copy-Item -LiteralPath $SourceFile.FullName -Destination $Dest -Force
      $script:TemplateAssetsUpdated += 1
      Write-Host "[setup] TEMPLATE updated: Builds/Templates/$($Relative -replace '\\','/')"
    } else {
      $script:TemplateAssetsUnchanged += 1
    }
  }

  Write-Host "[setup] Raw template assets ready: added=$TemplateAssetsAdded updated=$TemplateAssetsUpdated unchanged=$TemplateAssetsUnchanged"
}
