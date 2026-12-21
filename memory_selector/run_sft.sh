#!/usr/bin/env bash
# Launch after downloading Qwen3-Embedding-8B. The two stages share only the cache.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
logs=memory_selector/runfile
ckpts=memory_selector/checkpoint
mkdir -p "$logs" "$ckpts"
exec 9>"$logs/sft.lock"
flock -n 9 || exit 1
exec >>"$logs/sft.log" 2>&1
trap 'echo "$(date -Is) exit=$?"' EXIT
echo "$(date -Is) starting on CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
if [[ -e "$logs/metrics.jsonl" ]] || compgen -G "$ckpts/*.ckpt" >/dev/null; then
    echo 'Existing SFT outputs found. Preserve these before launching a new run.'
    exit 1
fi
python -u -m memory_selector.embed --device cuda --gpu-memory-gib "${EMBED_GPU_GIB:-10}" --batch-size 8
echo "$(date -Is) training selector"
python -u -m memory_selector.train --device cuda --out "$ckpts" --log-dir "$logs"
