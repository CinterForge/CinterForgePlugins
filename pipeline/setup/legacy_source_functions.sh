#!/usr/bin/env bash
# Relocated original implementation; not yet repaired for new lifecycle paths.

retrieve_published_asset_inputs_for_update() {
  if [[ "$ASSET_DIRTY_CHECK" != "1" ]]; then
    return 0
  fi

  # Maintainer --update-data is the producer. Published source templates and
  # generated RAGs are outputs/reference artifacts, not inputs to download back
  # into an empty intermediate tree. Refresh only genuine external authoring
  # sources; dirty evaluation then compares/rebuilds local producer components.
  if [[ "$UPDATE_DATA" == "1" ]]; then
    local external_assistant_sync="${SCRIPT_DIR}/external/external_assistant_sources.py"
    local external_template_sync="${SCRIPT_DIR}/external/external_template_sources.py"
    echo "[setup] Maintainer update-data: published source-template/RAG download skipped; refreshing external authoring sources only."
    if [[ ! -f "$external_assistant_sync" || ! -f "$external_template_sync" ]]; then
      echo "[setup] ERROR: update-data requires both external Assistant and template source synchronizers." >&2
      echo "[setup] Expected: $external_assistant_sync" >&2
      echo "[setup] Expected: $external_template_sync" >&2
      return 1
    fi
    "$VENV_PYTHON" -u "$external_assistant_sync" --repo-root "$REPO_ROOT"
    "$VENV_PYTHON" -u "$external_template_sync" --repo-root "$REPO_ROOT"
    return 0
  fi

  # --update-assets consumes the local outputs prepared by update-data and local
  # template authoring. It must not replace them with previously published RAGs
  # or source-template archives. Only refresh optional external template mirrors.
  if [[ "$UPDATE_ASSETS" == "1" ]]; then
    local external_template_sync="${SCRIPT_DIR}/external/external_template_sources.py"
    if [[ ! -f "$external_template_sync" ]]; then
      echo "[setup] ERROR: update-assets requires the external template source synchronizer: $external_template_sync" >&2
      return 1
    fi
    echo "[setup] Asset-only mode: refreshing external template mirrors; published input download skipped."
    "$VENV_PYTHON" -u "$external_template_sync" --repo-root "$REPO_ROOT"
    return 0
  fi

  local sync_script="${SCRIPT_DIR}/orchestration/product_asset_sync.py"
  local config_path="${CINTERFORGE_CONFIG_JSON:-$HOME/dev/config.json}"
  if [[ ! -f "$config_path" && -f "$HOME/cfdev/config.json" ]]; then
    config_path="$HOME/cfdev/config.json"
  fi
  if [[ ! -f "$sync_script" ]]; then
    echo "[setup] ERROR: published asset-input sync tool is missing: $sync_script" >&2
    return 1
  fi
  if [[ ! -f "$config_path" ]]; then
    echo "[setup] ERROR: --update-assets requires the internal product config to retrieve published source templates and RAGs: $config_path" >&2
    return 1
  fi

  local external_assistant_sync="${SCRIPT_DIR}/external/external_assistant_sources.py"
  if [[ ! -f "$external_assistant_sync" ]]; then
    echo "[setup] ERROR: external Assistant project sync tool is missing: $external_assistant_sync" >&2
    return 1
  fi
  echo "[setup] Resolving externally-authored Assistant projects before published asset staging."
  "$VENV_PYTHON" -u "$external_assistant_sync" --repo-root "$REPO_ROOT"

  echo "[setup] Retrieving and staging the latest published source templates and generated RAGs before asset evaluation."
  "$VENV_PYTHON" "$sync_script" download \
    --repo-root "$REPO_ROOT" \
    --config "$config_path" \
    --only-asset-inputs \
    --skip-pack-payloads

  local external_template_sync="${SCRIPT_DIR}/external/external_template_sources.py"
  if [[ ! -f "$external_template_sync" ]]; then
    echo "[setup] ERROR: external Assistant template sync tool is missing: $external_template_sync" >&2
    return 1
  fi
  echo "[setup] Resolving externally-authored Assistant templates before dirty evaluation."
  "$VENV_PYTHON" -u "$external_template_sync" --repo-root "$REPO_ROOT"

  echo "[setup] Published and external source templates plus generated RAGs verified and staged before dirty evaluation; Cinter RAG and authoritative CraftMaster RAG source folders were left untouched."
}

build_assistant_catalog() {
  local assistant_root="${REPO_ROOT}/CinterForgePlugins/Assistants"
  local builder="${REPO_ROOT}/CinterForgePlugins/Tools/build_assistant.py"
  local catalog="${BUILDS_ROOT}/Assistants/assistant_catalog.json"

  if [[ ! -f "$builder" ]]; then
    echo "[setup] ERROR: Assistant catalog builder not found: $builder" >&2
    exit 1
  fi
  if [[ ! -d "$assistant_root" ]]; then
    echo "[setup] ERROR: Assistant project root not found: $assistant_root" >&2
    exit 1
  fi

  echo "[setup] Validating and staging all Assistant projects."
  PYTHONPATH="${SCRIPT_DIR}/common${PYTHONPATH:+:${PYTHONPATH}}" \
    "$VENV_PYTHON" -u "$builder" "$assistant_root" --repo-root "$REPO_ROOT" --all --clean

  if [[ ! -f "$catalog" ]]; then
    echo "[setup] ERROR: Assistant catalog was not generated: $catalog" >&2
    exit 1
  fi

  echo "[setup] Assistant catalog current: $catalog"
}

ensure_raw_template_assets() {
  local source_root="${REPO_ROOT}/CinterForgePlugins/Templates"
  local dest_root="${BUILDS_ROOT}/Templates"

  if [[ ! -d "$source_root" ]]; then
    echo "[setup] WARNING: template source folder not found; Builds/Templates cannot be refreshed: $source_root" >&2
    return 0
  fi

  mkdir -p "$dest_root"
  echo "[setup] Ensuring raw template assets: ${source_root} -> ${dest_root}"

  while IFS= read -r -d '' src; do
    local rel="${src#${source_root}/}"
    case "$rel" in
      .DS_Store|*/.DS_Store|__pycache__/*|*/__pycache__/*|*.pyc|*.pyo)
        continue
        ;;
    esac

    local dest="${dest_root}/${rel}"
    mkdir -p "$(dirname "$dest")"

    if [[ ! -f "$dest" ]]; then
      cp -p "$src" "$dest"
      TEMPLATE_ASSETS_ADDED=$((TEMPLATE_ASSETS_ADDED + 1))
      echo "[setup] TEMPLATE added: Builds/Templates/${rel}"
      continue
    fi

    # Setup owns only raw template-source synchronization. It compares bytes so
    # regenerated cards are never touched, while stale PSD/JS/RAG/source assets
    # are refreshed before the app automation renders final card artwork.
    if ! cmp -s "$src" "$dest"; then
      cp -p "$src" "$dest"
      TEMPLATE_ASSETS_UPDATED=$((TEMPLATE_ASSETS_UPDATED + 1))
      echo "[setup] TEMPLATE updated: Builds/Templates/${rel}"
    else
      TEMPLATE_ASSETS_SKIPPED=$((TEMPLATE_ASSETS_SKIPPED + 1))
    fi
  done < <(find "$source_root" -type f -print0)

  echo "[setup] Raw template assets ready: added=${TEMPLATE_ASSETS_ADDED} updated=${TEMPLATE_ASSETS_UPDATED} unchanged=${TEMPLATE_ASSETS_SKIPPED}"
}
