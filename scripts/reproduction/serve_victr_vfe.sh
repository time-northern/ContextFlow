#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/vfe_env.sh"
export HF_HUB_OFFLINE=1
exec "$VFE_PYTHON" -u "$VFE_UPSTREAM/scripts/serve_vfe_progress.py" \
    --host 127.0.0.1 --port "${VFE_PORT:-8765}" \
    --checkpoint "$VFE_CHECKPOINT" \
    --data-split-config "$VFE_DATA_SPLIT_CONFIG" \
    --vfe-config "$VFE_CONFIG" "$@"
