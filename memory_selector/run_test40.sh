#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
source runfile/settings.sh
export PYTHONPATH="$PWD/training/tau2_qwen:$PYTHONPATH"
export MEMSEL_MAX_STEPS=100 LOGURU_LEVEL=CRITICAL MEMSEL_AGENT_PORT=18230
export MEMSEL_AGENT_BASES="http://127.0.0.1:$MEMSEL_AGENT_PORT/v1"
export MC_LENGTH="${MC_LENGTH:-40960}"
export EVAL_LOG=memory_selector/runfile/test40_best_validation_loss_steps100.log
export TEST_SELECTOR="${1:-best_validation_loss}"
case "$TEST_SELECTOR" in
    top1) mkdir -p runs; export EVAL_LOG=runs/telecom_glm47_top1_test40_steps100.log ;;
    best_validation_loss) ;;
    *) exit 2 ;;
esac
umask 077
exec 9>>"$EVAL_LOG"
flock -n 9 || exit 1
if grep -q 'TEST40_COMPLETE' "$EVAL_LOG"; then exit 0; fi
if curl -fs --max-time 2 "$MEMSEL_AGENT_BASES/models" >/dev/null; then
    echo "Port $MEMSEL_AGENT_PORT occupied" >&9
    exit 1
fi
echo "$(date -Is) starting GPU $CUDA_VISIBLE_DEVICES $TEST_SELECTOR" >&9
# Only the frozen executor runs in vLLM. Keep a fixed cache on the shared GPU.
python -m vllm.entrypoints.openai.api_server --model "$MODEL" --served-model-name Qwen3-4B-Instruct-2507 \
    --host 127.0.0.1 --port "$MEMSEL_AGENT_PORT" --max-model-len "$MC_LENGTH" \
    --gpu-memory-utilization 0.30 --kv-cache-memory-bytes 6442450944 \
    --max-num-seqs 4 --max-num-batched-tokens 2048 --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser hermes --enforce-eager &
model_pid=$!
cleanup_model() {
    kill -TERM "$model_pid" 2>/dev/null || true
    wait "$model_pid" || true
}
trap cleanup_model EXIT
for i in {1..150}; do
    kill -0 "$model_pid" || { echo "vLLM exited" >&9; exit 1; }
    if curl -fs --max-time 2 "$MEMSEL_AGENT_BASES/models" | grep -q 'Qwen3-4B-Instruct-2507'; then
        python -u -m memory_selector.eval_telecom >&9 2>&1
        exit 0
    fi
    sleep 2
done
echo 'vLLM startup timeout' >&9
exit 1
