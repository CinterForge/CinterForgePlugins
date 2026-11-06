#!/usr/bin/env bash
# Relocated original implementation; not yet repaired for new lifecycle paths.

cloudflare_sync_packs() {
  local mode="$1"
  local sync_script="${SCRIPT_DIR}/publishing/cloudflare_r2_sync.py"
  local provider="${CINTERFORGE_PACKS_CLOUDFLARE_PROVIDER:-cloudflare_r2_usdz}"
  local prefix="${CINTERFORGE_PACKS_CLOUDFLARE_PREFIX:-packs}"
  local config="${CINTERFORGE_CLOUDFLARE_CONFIG:-${HOME}/dev/config.json}"
  local packs_dir="${BUILDS_ROOT}/SteamPipe/Packs"

  if [[ "$SKIP_PACK_SYNC" == "1" ]]; then
    echo "[setup] Pack Cloudflare sync skipped."
    return 0
  fi
  if [[ ! -f "$sync_script" ]]; then
    echo "[setup] WARNING: Cloudflare sync script not found: $sync_script" >&2
    return 0
  fi
  if [[ "$mode" == "upload-sync" && ! -d "$packs_dir" ]]; then
    echo "[setup] WARNING: Packs folder not found; skipped Cloudflare upload: $packs_dir" >&2
    return 0
  fi

  mkdir -p "$packs_dir"
  echo "[setup] Cloudflare ${mode} Packs: provider=${provider} prefix=${prefix} local=${packs_dir}"
  PYTHONPATH="${SERVER_DIR}:${REPO_ROOT}:${PYTHONPATH:-}" \
    "$VENV_PYTHON" "$sync_script" "$mode" \
      --config "$config" \
      --provider "$provider" \
      --prefix "$prefix" \
      --local "$packs_dir" \
      --extension ".jpg" \
      $([[ "$mode" == "upload-sync" ]] && printf '%s' '--no-delete') || {
        echo "[setup] WARNING: Pack Cloudflare ${mode} failed; keeping local Packs folder as-is." >&2
        return 0
      }
}
