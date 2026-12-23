# Source in the terminal used for IC-VFE downloads and the local progress server.
export VFE_UPSTREAM="/root/VICTR-libero100"
export VFE_STORAGE="/context-flow-storage/contextflow"
if [[ ! -d "$VFE_STORAGE" ]] || { ! mountpoint -q "$VFE_STORAGE" && ! mountpoint -q "$(dirname "$VFE_STORAGE")"; }; then
    echo "VFE persistent storage is unavailable: $VFE_STORAGE" >&2
    return 1 2>/dev/null || exit 1
fi
export VFE_WORK="$VFE_STORAGE/assets/victr-libero100"
export VFE_PYTHON="$VFE_STORAGE/runtimes/victr-vfe/venv/bin/python"
export VFE_CHECKPOINT="$VFE_WORK/checkpoints/vfe/checkpoint_step_30000.pt"
export VFE_DATA_SPLIT_CONFIG="$VFE_WORK/runtime/vfe_data_splits.json"
export VFE_TASK_MAP="$VFE_WORK/runtime/task-map.json"
export VFE_BANK_ROOT="$VFE_WORK/retrieval-banks-1s"
export VFE_CONFIG="$VFE_UPSTREAM/libero100/vfe_presets.json"
export VFE_DINO_SNAPSHOT="$VFE_STORAGE/cache/huggingface/hub/models--facebook--dinov2-base/snapshots/f9e44c814b77203eaa57a6bdbbd535f21ede1415"
export HF_HOME="$VFE_STORAGE/cache/huggingface"
export HF_TOKEN_PATH="/root/.cache/huggingface/token"
export TMPDIR="$VFE_STORAGE/runtimes/victr-vfe/tmp"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
