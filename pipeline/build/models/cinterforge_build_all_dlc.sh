#!/usr/bin/env bash
set -euo pipefail

# cinterforge_build_all_dlc.sh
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

usage() {
  cat <<'EOF'
Usage:
  ./cinterforge_build_all_dlc.sh [options]

Options:
  --device VALUE        auto, cpu, cuda, or mps. Used by Cinter tensor/cache/train and bake. Default: auto
  --limit N            Max bake jobs. Passed only to bake step. Default: 0/all
  --limit-sd15 N       Max SD1.5 LoRA jobs in bake plan. Passed only to plan step. Default: 2
  --limit-sdxl N       Max SDXL LoRA jobs in bake plan. Passed only to plan step. Default: 2
  --lora-scale VALUE   LoRA scale. Passed only to bake step. Default: 1.0
  --input-family PATH          CSV input family. Passed only to download step.
  --root PATH          Model root. Passed to all steps where relevant. Default: Builds/Packs/Built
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
EOF
}

DEVICE="auto"
LIMIT="0"
LIMIT_SD15="2"
LIMIT_SDXL="2"
LORA_SCALE="1.0"
ROOT="Builds/Packs/Built"
INPUT_FAMILY="CinterForge DLCs"
DRY_RUN="0"
OVERWRITE="0"
ONLY_DLC=""
FORCE_DLC=""
SKIP_DOWNLOAD="0"
SKIP_PLAN="0"
SKIP_BAKE="0"
MANIFEST_ONLY="0"
SKIP_CINTER_CONSTRUCTION="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --device) DEVICE="${2:?Missing value for --device}"; shift 2 ;;
    --limit) LIMIT="${2:?Missing value for --limit}"; shift 2 ;;
    --limit-sd15) LIMIT_SD15="${2:?Missing value for --limit-sd15}"; shift 2 ;;
    --limit-sdxl) LIMIT_SDXL="${2:?Missing value for --limit-sdxl}"; shift 2 ;;
    --lora-scale) LORA_SCALE="${2:?Missing value for --lora-scale}"; shift 2 ;;
    --input-family) INPUT_FAMILY="${2:?Missing value for --input-family}"; shift 2 ;;
    --root) ROOT="${2:?Missing value for --root}"; shift 2 ;;
    --dry-run) DRY_RUN="1"; shift ;;
    --overwrite) OVERWRITE="1"; shift ;;
    --only-dlc) ONLY_DLC="${2:?Missing value for --only-dlc}"; shift 2 ;;
    --force-dlc) FORCE_DLC="${2:?Missing value for --force-dlc}"; shift 2 ;;
    --skip-download) SKIP_DOWNLOAD="1"; shift ;;
    --skip-plan) SKIP_PLAN="1"; shift ;;
    --skip-bake) SKIP_BAKE="1"; shift ;;
    --skip-cinter-construction) SKIP_CINTER_CONSTRUCTION="1"; shift ;;
    --manifest-only) MANIFEST_ONLY="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REPO_ROOT="$SCRIPT_DIR"
while [[ "$REPO_ROOT" != "/" && ! -d "$REPO_ROOT/CinterForgeServer" ]]; do
  REPO_ROOT="$(dirname "$REPO_ROOT")"
done

if [[ ! -d "$REPO_ROOT/CinterForgeServer" ]]; then
  echo "ERROR: Could not find repo root containing CinterForgeServer." >&2
  exit 1
fi

cd "$REPO_ROOT"

VENV_DIR="$REPO_ROOT/Builds/cinterenv"
VENV_ACTIVATE="$VENV_DIR/bin/activate"
VENV_PYTHON="$VENV_DIR/bin/python"
if [[ ! -f "$VENV_ACTIVATE" || ! -x "$VENV_PYTHON" ]]; then
  echo "ERROR: Missing venv Python: $VENV_PYTHON" >&2
  echo "Run: ./Cinter setup" >&2
  exit 1
fi

# Do not rely on PATH/pyenv resolution here. The bake dependencies are installed
# in Builds/cinterenv, so every pipeline stage must use that exact interpreter.
source "$VENV_ACTIVATE"
echo "Python: $VENV_PYTHON"

DOWNLOAD_SCRIPT="$REPO_ROOT/CinterForgePlugins/pipeline/setup/models/download_cinterforge_models_v4.py"
CINTER_PREP_SCRIPT="$REPO_ROOT/CinterForgeServer/cf/build_cinterforge/dlc/prepare_cinter_sources.py"
CINTER_ADAPTER_SCRIPT="$REPO_ROOT/CinterForgeServer/cf/build_cinterforge/dlc/cinter_adapter.py"
CINTER_DISTILL_SCRIPT="$REPO_ROOT/CinterForgeServer/cf/build_cinterforge/dlc/cinter_adapter_distill.py"
CINTER_CORPUS_SCRIPT="$REPO_ROOT/CinterForgeServer/cf/build_cinterforge/dlc/build_cinter_adapter_corpus.py"
GENERATE_SCRIPT="$REPO_ROOT/CinterForgeServer/cf/build_cinterforge/dlc/generate_onnx_bake_plan.py"
BAKE_SCRIPT="$REPO_ROOT/CinterForgeServer/cf/build_cinterforge/dlc/bake_onnx_from_plan.py"

for required in "$DOWNLOAD_SCRIPT" "$CINTER_PREP_SCRIPT" "$CINTER_ADAPTER_SCRIPT" "$CINTER_DISTILL_SCRIPT" "$CINTER_CORPUS_SCRIPT" "$GENERATE_SCRIPT" "$BAKE_SCRIPT"; do
  if [[ ! -f "$required" ]]; then
    echo "ERROR: Missing pipeline script: $required" >&2
    exit 1
  fi
done

REPORT="$ROOT/_download_report.json"
PLAN="$ROOT/_onnx_bake_plan.json"
RESULTS="$ROOT/_onnx_bake_results.json"
DLC_ROOT="$ROOT"

case "$(basename "$ROOT")" in
  DLC|dlc) echo "ERROR: --root must point at the Models folder, not a nested DLC folder: $ROOT" >&2; exit 2 ;;
esac

echo "Repo root: $REPO_ROOT"
echo "Model root: $ROOT"
echo "CSV input family: $INPUT_FAMILY"
echo "Device: $DEVICE"
echo "Dry run: $DRY_RUN"
echo "Overwrite: $OVERWRITE"
if [[ -n "$ONLY_DLC" ]]; then echo "Only DLC: $ONLY_DLC"; fi
if [[ -n "$FORCE_DLC" ]]; then echo "Force DLC: $FORCE_DLC"; fi

if [[ "$SKIP_DOWNLOAD" != "1" ]]; then
  echo
  echo "================================================================================"
  echo "STEP 1/8: DOWNLOAD / CLONE MODELS"
  echo "================================================================================"

  download_args=("--input-family" "$INPUT_FAMILY" "--root" "$ROOT" "--report" "$REPORT")

  if [[ "$DRY_RUN" == "1" ]]; then download_args+=("--dry-run"); fi
  if [[ "$OVERWRITE" == "1" ]]; then download_args+=("--overwrite"); fi
  if [[ -n "$ONLY_DLC" ]]; then download_args+=("--only-dlc" "$ONLY_DLC"); fi
  if [[ -n "$FORCE_DLC" ]]; then download_args+=("--force-dlc" "$FORCE_DLC"); fi

  "$VENV_PYTHON" "$DOWNLOAD_SCRIPT" "${download_args[@]}"
else
  echo
  echo "STEP 1/8: SKIPPED DOWNLOAD"
fi

# Cinter source validation is part of construction, not an ONNX bake job. Run it
# after acquisition whenever Cinter is in scope. Dry-run reports the planned gate
# without requiring multi-GB source payloads to exist locally.
if [[ "$SKIP_CINTER_CONSTRUCTION" == "1" ]]; then
  echo
  echo "STEPS 2-6/8: SKIPPED CINTER CONSTRUCTION (--skip-cinter-construction)"
elif [[ -z "$ONLY_DLC" || "$ONLY_DLC" == "Cinter" ]]; then
  echo
  echo "================================================================================"
  echo "STEP 2/8: VALIDATE CINTER SOURCES / FREEZE CONDITIONING INTERFACE"
  echo "================================================================================"
  cinter_prep_args=("--root" "$ROOT")
  if [[ "$DRY_RUN" == "1" ]]; then cinter_prep_args+=("--dry-run"); fi
  "$VENV_PYTHON" "$CINTER_PREP_SCRIPT" "${cinter_prep_args[@]}"
  if [[ "$DRY_RUN" != "1" ]]; then
    echo
    echo "================================================================================"
    echo "STEP 3/8: VERIFY REAL PLEIAS -> ADAPTER -> MITSUA TENSOR PATH"
    echo "================================================================================"
    "$VENV_PYTHON" "$CINTER_ADAPTER_SCRIPT" --root "$ROOT" --device "$DEVICE" tensor-test
  else
    echo "STEP 3/8: SKIPPED CINTER TENSOR TEST (dry-run)"
  fi

  echo
  echo "================================================================================"
  echo "STEP 4/8: ENSURE APPROVED CINTER ADAPTER TRAINING CORPUS"
  echo "================================================================================"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "SKIP corpus acquisition in dry-run (no network/data mutation)."
    if "$VENV_PYTHON" "$CINTER_CORPUS_SCRIPT" --check-only >/dev/null 2>&1; then
      echo "Cinter adapter corpus: already current"
    else
      echo "Cinter adapter corpus: not present/current; normal setup will download it"
    fi
    echo "STEP 5/8: SKIPPED CINTER FEATURE CACHE (dry-run)"
    echo "STEP 6/8: SKIPPED CINTER ADAPTER TEACHER DISTILLATION (dry-run)"
  else
    "$VENV_PYTHON" "$CINTER_CORPUS_SCRIPT"

    echo
    echo "================================================================================"
    echo "STEP 5/8: CACHE FROZEN PLEIAS + MITSUA VAE TRAINING FEATURES"
    echo "================================================================================"
    "$VENV_PYTHON" "$CINTER_ADAPTER_SCRIPT" --root "$ROOT" --device "$DEVICE" cache

    echo
    echo "================================================================================"
    echo "STEP 6/8: DISTILL MITSUA CONDITIONING INTO CINTER ADAPTER"
    echo "================================================================================"
    DISTILLED_ADAPTER="$ROOT/Cinter/_construction/adapter_distilled"
    "$VENV_PYTHON" "$CINTER_DISTILL_SCRIPT" --root "$ROOT" --output "$DISTILLED_ADAPTER" --prepare-teacher
    "$VENV_PYTHON" "$CINTER_DISTILL_SCRIPT" --root "$ROOT" --device "$DEVICE" --output "$DISTILLED_ADAPTER"

    echo
    echo "================================================================================"
    echo "STEP 6B/8: PASS 16 V4-ANCHORED RESIDUAL SEMANTIC CONNECTOR + MANIFOLD GUARD"
    echo "================================================================================"
    JOINT_ADAPTER="$ROOT/Cinter/_construction/adapter"
    "$VENV_PYTHON" "$CINTER_ADAPTER_SCRIPT" --root "$ROOT" --device "$DEVICE" train-cached \
      --output "$JOINT_ADAPTER" --initial-adapter "$DISTILLED_ADAPTER/adapter.pt"
  fi
fi

if [[ "$SKIP_PLAN" != "1" ]]; then
  echo
  echo "================================================================================"
  echo "STEP 7/8: GENERATE ONNX BAKE PLAN"
  echo "================================================================================"

  generate_args=(
    "--root" "$ROOT"
    "--report" "$REPORT"
    "--out" "$PLAN"
    "--limit-sd15" "$LIMIT_SD15"
    "--limit-sdxl" "$LIMIT_SDXL"
  )

  if [[ -n "$ONLY_DLC" ]]; then generate_args+=("--only-dlc" "$ONLY_DLC"); fi
  if [[ -n "$FORCE_DLC" ]]; then generate_args+=("--force-dlc" "$FORCE_DLC"); fi

  "$VENV_PYTHON" "$GENERATE_SCRIPT" "${generate_args[@]}"
else
  echo
  echo "STEP 7/8: SKIPPED PLAN GENERATION"
fi

if [[ "$SKIP_BAKE" != "1" ]]; then
  echo
  echo "================================================================================"
  if [[ "$MANIFEST_ONLY" == "1" ]]; then
    echo "STEP 8/8: WRITE MODEL/TEMPLATE MANIFESTS"
  else
    echo "STEP 8/8: BAKE / EXPORT ONNX MODELS"
  fi
  echo "================================================================================"

  bake_args=(
    "--plan" "$PLAN"
    "--results" "$RESULTS"
    "--dlc-root" "$DLC_ROOT"
    "--device" "$DEVICE"
    "--lora-scale" "$LORA_SCALE"
  )

  if [[ "$MANIFEST_ONLY" == "1" ]]; then bake_args+=("--manifest-only"); fi

  if [[ "$LIMIT" != "0" ]]; then bake_args+=("--limit" "$LIMIT"); fi
  if [[ "$DRY_RUN" == "1" ]]; then bake_args+=("--dry-run"); fi
  if [[ "$OVERWRITE" == "1" ]]; then bake_args+=("--overwrite"); fi
  if [[ -n "$ONLY_DLC" ]]; then bake_args+=("--only-dlc" "$ONLY_DLC"); fi
  if [[ -n "$FORCE_DLC" ]]; then bake_args+=("--force-dlc" "$FORCE_DLC"); fi

  "$VENV_PYTHON" "$BAKE_SCRIPT" "${bake_args[@]}"
else
  echo
  echo "STEP 8/8: SKIPPED BAKE"
fi

echo
echo "================================================================================"
echo "DONE"
echo "================================================================================"
