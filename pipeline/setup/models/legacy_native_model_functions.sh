#!/usr/bin/env bash
# Relocated original implementation; not yet repaired for new lifecycle paths.

ensure_generative_models_manifest() {
  local reason="$1"
  local runtime_manifest="${BUILDS_ROOT}/Templates/generative_models.json"
  local source_manifest="${REPO_ROOT}/CinterForgeWebApp/data/generative_models.json"
  local dlc_pipeline="${SCRIPT_DIR}/dlc/cinterforge_build_all_dlc.sh"

  echo "[setup] Ensuring app model inventory (${reason})..."
  mkdir -p "$(dirname "$runtime_manifest")"

  if [[ -f "$source_manifest" ]]; then
    cp "$source_manifest" "$runtime_manifest"
    echo "[setup] Staged model inventory: ${source_manifest} -> ${runtime_manifest}"
    return 0
  fi

  if [[ "$SKIP_MODELS" == "1" ]]; then
    echo "[setup] WARNING: model inventory missing and model sync is skipped: ${runtime_manifest}"
    return 0
  fi

  if [[ -f "$dlc_pipeline" ]]; then
    echo "[setup] Source model inventory not found; generating via DLC manifest pipeline..."
    bash "$dlc_pipeline" --manifest-only || {
      echo "[setup] WARNING: DLC/model manifest generation failed." >&2
    }
  else
    echo "[setup] WARNING: DLC pipeline script not found: ${dlc_pipeline}" >&2
  fi

  if [[ ! -f "$runtime_manifest" ]]; then
    echo "[setup] ERROR: missing runtime model inventory after setup: ${runtime_manifest}" >&2
    echo "[setup] Run the model/DLC manifest step or restore CinterForgeWebApp/data/generative_models.json, then rerun setup." >&2
    exit 1
  fi

  echo "[setup] Runtime model inventory ready: ${runtime_manifest}"
}
