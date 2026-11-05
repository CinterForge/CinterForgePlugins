#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

cd "${REPO_ROOT}"

python3 CinterServer/cinter/craftmaster/craftmaster_bedrock_extract.py
python3 CinterServer/cinter/craftmaster/craftmaster_bedrock_build.py
python3 CinterServer/cinter/craftmaster/craftmaster_bedrock_merge.py --sync-bedrock-states "$@"
