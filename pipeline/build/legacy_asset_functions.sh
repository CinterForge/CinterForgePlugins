#!/usr/bin/env bash
# Relocated original implementation; not yet repaired for new lifecycle paths.

evaluate_asset_input_dirty() {
  if [[ "$GENERATE_BUILD_ASSETS" != "1" || "$ASSET_DIRTY_CHECK" != "1" || "$FORCE_ASSET_REFRESH" == "1" ]]; then
    return 0
  fi
  local state_tool="${SCRIPT_DIR}/assets/compute_asset_input_state.py"
  if [[ ! -f "$state_tool" ]]; then
    echo "[setup] ERROR: asset input state tool not found: $state_tool" >&2
    exit 1
  fi
  "$VENV_PYTHON" "$state_tool" --repo-root "$REPO_ROOT" --output "$ASSET_INPUT_STATE_FILE"
  local current_digest
  current_digest="$($VENV_PYTHON -c 'import json,sys; print(json.load(open(sys.argv[1]))["digest"])' "$ASSET_INPUT_STATE_FILE")"
  local applied_digest=""
  if [[ -f "$ASSET_APPLIED_STATE_FILE" ]]; then
    applied_digest="$($VENV_PYTHON -c 'import json,sys; print(json.load(open(sys.argv[1])).get("digest", ""))' "$ASSET_APPLIED_STATE_FILE")"
  fi
  if [[ "$UPDATE_ASSETS" != "1" && -n "$applied_digest" && "$current_digest" == "$applied_digest" ]]; then
    GENERATE_BUILD_ASSETS=0
    AUTO_ASSET_REFRESH=0
    echo "[setup] Registry, DLC, RAG, and template inputs match the last successful asset build; nothing is dirty."
  else
    local selector="${SCRIPT_DIR}/assets/select_dirty_asset_targets.py"
    local selection="${BUILDS_ROOT}/Intermediates/Dirty/Assets/dirty_targets.json"
    if [[ ! -f "$selector" ]]; then
      echo "[setup] ERROR: asset target selector not found: $selector" >&2
      exit 1
    fi
    local selector_args=(
      --repo-root "$REPO_ROOT"
      --current "$ASSET_INPUT_STATE_FILE"
      --applied "$ASSET_APPLIED_STATE_FILE"
      --output "$selection"
    )
    if [[ "$REPACK_ALL_ASSETS" == "1" ]]; then
      selector_args+=(--force-all)
      echo "[setup] Explicit payload migration: selecting all generated templates, MODs, and Packs."
    fi
    "$VENV_PYTHON" "$selector" "${selector_args[@]}" >/dev/null
    ASSET_DIRTY_SELECTION_FILE="$selection"
    local dirty_templates dirty_mods dirty_packs
    dirty_templates="$($VENV_PYTHON -c 'import json,sys; print(len(json.load(open(sys.argv[1])).get("dirty_templates", [])))' "$selection")"
    dirty_mods="$($VENV_PYTHON -c 'import json,sys; print(len(json.load(open(sys.argv[1])).get("selected_mod_stems", [])))' "$selection")"
    dirty_packs="$($VENV_PYTHON -c 'import json,sys; print(len(json.load(open(sys.argv[1])).get("selected_pack_stems", [])))' "$selection")"
    echo "[setup] Dirty asset targets: templates=${dirty_templates} mods=${dirty_mods} packs=${dirty_packs}."
    if [[ "$dirty_templates" == "0" && "$dirty_mods" == "0" && "$dirty_packs" == "0" ]]; then
      GENERATE_BUILD_ASSETS=0
      AUTO_ASSET_REFRESH=0
      if [[ "$UPDATE_ASSETS" != "1" ]]; then
        mkdir -p "$(dirname "$ASSET_APPLIED_STATE_FILE")"
        cp "$ASSET_INPUT_STATE_FILE" "$ASSET_APPLIED_STATE_FILE"
        echo "[setup] No semantic asset targets are dirty; migrated the applied asset state and skipped generation."
      else
        echo "[setup] No semantic asset targets are dirty."
      fi
    else
      echo "[setup] Rebuilding only those templates and their owning MOD/Pack payloads."
    fi
  fi
}

record_applied_asset_state() {
  if [[ "$GENERATE_BUILD_ASSETS" != "1" ]]; then
    return 0
  fi
  local state_tool="${SCRIPT_DIR}/assets/compute_asset_input_state.py"
  if [[ ! -f "$state_tool" ]]; then
    echo "[setup] ERROR: asset input state tool not found after generation: $state_tool" >&2
    exit 1
  fi
  # Generation can legitimately rewrite watched template/DLC outputs. Record
  # the post-generation state, not the pre-generation snapshot used to decide
  # what was dirty, or the next run will falsely see the generator's own work
  # as new input changes.
  "$VENV_PYTHON" "$state_tool" --repo-root "$REPO_ROOT" --output "$ASSET_INPUT_STATE_FILE"
  mkdir -p "$(dirname "$ASSET_APPLIED_STATE_FILE")"
  cp "$ASSET_INPUT_STATE_FILE" "$ASSET_APPLIED_STATE_FILE"
  echo "[setup] Recorded successful post-generation asset input state: $ASSET_APPLIED_STATE_FILE"
}

refresh_internal_cinter_card() {
  if [[ "$UPDATE_CINTER" != "1" ]]; then
    return 0
  fi

  local generator="${SCRIPT_DIR}/assets/generate_build_assets.py"
  if [[ ! -f "$generator" ]]; then
    echo "[setup] ERROR: generate_build_assets.py not found: $generator" >&2
    exit 1
  fi

  echo "[setup] Repacking only CONV-CINTER from the freshly forced Cinter RAG."
  echo "[setup] This does not touch Packs, MODs, runtime PlugIns, or consumer downloads."
  PYTHONPATH="${SERVER_DIR}:${REPO_ROOT}:${PYTHONPATH:-}" \
    "$VENV_PYTHON" "$generator" \
      --repo-root "$REPO_ROOT" \
      --cinter-root "$(dirname "$REPO_ROOT")" \
      --skip-examples --skip-dlc-update --skip-rags \
      --skip-mods --skip-packs \
      --only-template CONV-CINTER \
      --force-template CONV-CINTER
  echo "[setup] CONV-CINTER refreshed in Builds/Templates/CONV-CINTER.jpg."
  echo "[setup] A running Debug app will read the replacement card on its next Cinter RAG status/chat request."
}

prepare_cinterforge_pack_assets() {
  # Update Data produces Registry/RAG/model inputs. Update Assets alone packages
  # template, MOD, and Pack outputs from those inputs. Do not accidentally run
  # the asset generator because --update-data sets GENERATE_BUILD_ASSETS for
  # dirty-input evaluation earlier in setup.
  if [[ "$UPDATE_DATA" == "1" && "$UPDATE_ASSETS" != "1" ]]; then
    echo "[setup] Update Data producer stage complete; generated Pack/template assets are deferred to --update-assets."
    return 0
  fi
  if [[ "$GENERATE_BUILD_ASSETS" != "1" ]]; then
    echo "[setup] Build asset generation skipped. Using existing/published Templates, MOD cards, Pack thumbnails, and Models payload cards."
    echo "[setup] Maintainers can regenerate with --generate-assets/--update-assets or CINTERFORGE_GENERATE_BUILD_ASSETS=1."
    return 0
  fi

  # Maintainer/source-authoring mode rebuilds Pack masters/archives only.
  # Setup/update-assets must never alter the live Debug install set under
  # Builds/Packs/Built; that directory is CinterSteam's installed-state authority.
  # Publishing/finalization stages Pack payload cards explicitly.
  # Assistant projects are validated/staged earlier in setup. Asset generation
  # then runs the production generator, which performs the final strict PSD/output
  # parity audit against Builds/Manifest/assistant_template_sources.json. That
  # manifest is the common declaration authority for project-owned templates and
  # Pack-owned producers such as Agatha/Interactive Fiction, so one validator sees
  # the exact same declarations that generation consumes.
  local generator="${SCRIPT_DIR}/assets/generate_build_assets.py"
  if [[ ! -f "$generator" ]]; then
    echo "[setup] ERROR: build asset generator not found: $generator" >&2
    exit 1
  fi

  echo "[setup] Build asset generation enabled by --generate-assets/--update-assets/CINTERFORGE_GENERATE_BUILD_ASSETS."
  echo "[setup] Rebuilding dirty/missing assets from validated staged Assistant/template inputs..."
  local tmp_log
  # Keep producer diagnostics beside generated manifests, not in system temp.
  mkdir -p "${BUILDS_ROOT}/Manifest"
  tmp_log="$(mktemp "${BUILDS_ROOT}/Manifest/generate_assets_setup.XXXXXXXX")"
  set +e
  local generator_args=(
    --repo-root "$REPO_ROOT"
    --cinter-root "$(dirname "$REPO_ROOT")"
    --skip-dlc-update
    --mode setup
    --write-pack-archives
    --stage-pack-payload-cards
  )
  # Asset generation is a pure consumer of the already-current inputs. It never
  # performs Registry, RAG, or DLC acquisition itself. Dirty template detection
  # is content-fingerprint based inside generate_build_assets.py.
  generator_args+=(--skip-rags --skip-dlc-update)
  if [[ "$UPDATE_REGISTRY" == "1" && "$GENERATE_DLCS" != "1" ]]; then
    generator_args+=(--skip-mods)
  fi
  if [[ -n "$ASSET_DIRTY_SELECTION_FILE" && -f "$ASSET_DIRTY_SELECTION_FILE" ]]; then
    generator_args+=(--dirty-items-file "$ASSET_DIRTY_SELECTION_FILE")
  elif [[ -n "$RAG_DIRTY_SELECTION_FILE" && -f "$RAG_DIRTY_SELECTION_FILE" ]]; then
    generator_args+=(--dirty-items-file "$RAG_DIRTY_SELECTION_FILE")
  fi
  if [[ "$REPACK_ALL_ASSETS" == "1" ]]; then
    if [[ ! -f "$ASSET_DIRTY_SELECTION_FILE" ]]; then
      echo "[setup] ERROR: full repack requires a resolved dirty target selection." >&2
      exit 1
    fi
    # Process substitution hides the producer's exit status. Resolve the
    # selection first so malformed/missing JSON cannot silently become an empty
    # force-template list and produce a misleading successful repack.
    local forced_templates
    if ! forced_templates="$("$VENV_PYTHON" -c 'import json,sys; data=json.load(open(sys.argv[1])); names=data["dirty_templates"]; assert isinstance(names,list) and all(isinstance(n,str) and n for n in names), "invalid dirty_templates"; print("\n".join(names))' "$ASSET_DIRTY_SELECTION_FILE")"; then
      echo "[setup] ERROR: cannot read forced template selection: $ASSET_DIRTY_SELECTION_FILE" >&2
      exit 1
    fi
    while IFS= read -r template_name; do
      [[ -n "$template_name" ]] && generator_args+=(--force-template "$template_name")
    done <<< "$forced_templates"
    echo "[setup] Forcing regeneration for every selected template."
  fi
  echo "[setup] Asset refresh is consuming current Registry, DLC, RAG, and template inputs; no acquisition will run here."
  PYTHONPATH="${SERVER_DIR}:${REPO_ROOT}:${PYTHONPATH:-}" \
    "$VENV_PYTHON" "$generator" "${generator_args[@]}" 2>&1 | tee "$tmp_log"
  local rc=${PIPESTATUS[0]}
  set -e
  if [[ "$rc" != "0" ]]; then
    echo "[setup] ERROR: base asset priming failed. See: $tmp_log" >&2
    exit "$rc"
  fi

  if grep -E "psd_to_json|removed stale template card|forcing rebuild" "$tmp_log" >/dev/null 2>&1; then
    TEMPLATE_ASSETS_ADDED=$((TEMPLATE_ASSETS_ADDED + 1))
  fi
  # setup/update-assets is not an installer. Preserve the existing Debug
  # install state exactly. If an earlier asset run recreated a payload that is
  # still quarantined by the native uninstall transaction, remove only that
  # exact live folder again. Folder identity is deterministic; no name search
  # or alias matching is used here.
  local deleted_models_root="${BUILDS_ROOT}/Intermediates/DeletedDLCs/Models"
  local live_models_root="${BUILDS_ROOT}/Models"
  if [[ -d "$deleted_models_root" ]]; then
    local deleted_folder live_folder
    while IFS= read -r -d '' deleted_folder; do
      live_folder="${live_models_root}/$(basename "$deleted_folder")"
      if [[ -d "$live_folder" ]]; then
        rm -rf "$live_folder"
        echo "[setup] Restored native uninstall state; removed regenerated live payload: $live_folder"
      fi
    done < <(find "$deleted_models_root" -mindepth 1 -maxdepth 1 -type d -print0)
  fi

  "$VENV_PYTHON" "${PACK_STAGER}" prepare --builds-root "$BUILDS_ROOT"
  if [[ "$UPDATE_ASSETS" == "1" ]]; then
    "$VENV_PYTHON" "${SCRIPT_DIR}/assets/verify_update_assets.py" \
      --builds-root "$BUILDS_ROOT" --repo-root "$REPO_ROOT" --staged-only
  fi
  "$VENV_PYTHON" "${PACK_STAGER}" install --builds-root "$BUILDS_ROOT"
  echo "[setup] Final Pack cards generated and installed into Steam DLC/Packs. Log: $tmp_log"
  record_applied_asset_state
}

update_cinterforge_dlcs() {
  if [[ "$GENERATE_DLCS" != "1" ]]; then
    echo "[setup] DLC/model update skipped. Use ./Cinter setup --update-dlcs to download, plan, and bake DLC model inputs."
    return 0
  fi

  local pipeline="${SCRIPT_DIR}/dlc/cinterforge_build_all_dlc.sh"
  if [[ ! -f "$pipeline" ]]; then
    echo "[setup] ERROR: DLC build pipeline not found: $pipeline" >&2
    exit 1
  fi

  local state_tool="${SCRIPT_DIR}/setup/models/compute_dlc_state.py"
  local state_dir="${BUILDS_ROOT}/Intermediates/Dirty/DLC"
  local current_state="${state_dir}/current_inputs.json"
  local applied_state="${state_dir}/applied_inputs.json"
  local current_digest=""
  local applied_digest=""
  local outputs_complete=0

  if [[ -f "$state_tool" ]]; then
    "$VENV_PYTHON" "$state_tool" --repo-root "$REPO_ROOT" --output "$current_state"
    current_digest="$($VENV_PYTHON -c 'import json,sys; print(json.load(open(sys.argv[1])).get("digest", ""))' "$current_state")"
    if [[ -f "$applied_state" ]]; then
      applied_digest="$($VENV_PYTHON -c 'import json,sys; print(json.load(open(sys.argv[1])).get("digest", ""))' "$applied_state")"
    fi
    if [[ -f "${BUILDS_ROOT}/Models/cinterforge_dlcs.json" && -f "${BUILDS_ROOT}/SteamPipe/PlugIns/generative_models.json" ]]; then
      outputs_complete=1
    fi
  fi

  # --update-data is a dirty-driven composition command.  An explicit
  # --update-dlcs remains the maintainer override that always performs the
  # download/plan/bake pass.
  if [[ "$UPDATE_DATA" == "1" && -n "$current_digest" && "$current_digest" == "$applied_digest" && "$outputs_complete" == "1" ]]; then
    echo "[setup] DLC inputs unchanged and required manifests are complete; skipped DLC acquisition and ONNX pipeline."
    return 0
  fi

  echo "[setup] DLC/model update enabled by --generate-dlcs/--update-dlcs."
  echo "[setup] Running download, ONNX bake-plan generation, and bake/export pipeline..."
  # DLC maintenance must not implicitly launch the multi-million-image Cinter training pipeline.
  # Cinter construction is a separate maintainer operation and can still be run directly via
  # dlc/cinterforge_build_all_dlc.sh without this skip flag.
  bash "$pipeline" --skip-cinter-construction

  if [[ -f "$state_tool" ]]; then
    "$VENV_PYTHON" "$state_tool" --repo-root "$REPO_ROOT" --output "$current_state"
    mkdir -p "$state_dir"
    cp "$current_state" "$applied_state"
    echo "[setup] Recorded successful DLC producer input state: $applied_state"
  fi
}
