#!/usr/bin/env bash
# Same executor and server-side environment as run_test40.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
if [[ $# -eq 0 || "${1:-}" == --help ]]; then
    python -m memory_selector.train_rl --help
    exit 0
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ -f runfile/settings.sh ]]; then source runfile/settings.sh; fi
export PYTHONPATH="$PWD/training/tau2_qwen:$PWD/memcomposer/tau2:$PWD/tau2-bench/src:${PYTHONPATH:-}"
export MEMSEL_MAX_STEPS=100 LOGURU_LEVEL=CRITICAL MEMSEL_AGENT_PORT="${RL_AGENT_PORT:-18231}"
export MEMSEL_AGENT_BASES="http://127.0.0.1:$MEMSEL_AGENT_PORT/v1"
export MC_LENGTH="${MC_LENGTH:-40960}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
[[ -f runfile/.env ]] || { echo 'Missing runfile/.env for GLM-4.7' >&2; exit 1; }
if [[ $1 == test40 ]]; then
    [[ $# -eq 2 && -f "$2" ]] || { echo 'Expected test40 PATH_TO_RL_CHECKPOINT' >&2; exit 2; }
    export TEST_SELECTOR=rl RL_CHECKPOINT="$2"
    RL_SHA256=$(sha256sum "$2" | cut -d' ' -f1)
    export RL_SHA256
    mkdir -p runs/memory_selector
    export EVAL_LOG="runs/memory_selector/test40_rl_${RL_SHA256}_steps100.log"
    echo "Test log: $EVAL_LOG"
    exec 9>>"$EVAL_LOG"
    flock -n 9 || exit 1
    if grep -q TEST40_COMPLETE "$EVAL_LOG"; then tail -1 "$EVAL_LOG"; exit 0; fi
else
    python -c 'from memory_selector.train_rl import arguments; arguments()' "$@"
fi
function run_selector() {
    if [[ $1 == test40 ]]; then
        python -u -m memory_selector.eval_telecom 2>&1 | tee -a "$EVAL_LOG"
    else
        python -u -m memory_selector.train_rl "$@"
    fi
}
function executor_ready() {
    curl -fs --max-time 2 "$MEMSEL_AGENT_BASES/models" | grep -q 'Qwen3-4B-Instruct-2507'
}
if [[ ${RL_REUSE_EXECUTOR:-0} == 1 ]]; then
    executor_ready || { echo 'Expected Qwen executor unavailable' >&2; exit 1; }
    run_selector "$@"
    exit 0
fi
if curl -fs --max-time 2 "$MEMSEL_AGENT_BASES/models" >/dev/null; then
    echo "Port $MEMSEL_AGENT_PORT occupied" >&2
    exit 1
fi
python -m vllm.entrypoints.openai.api_server --model "${MODEL:?Set MODEL to the Qwen executor path}" \
    --served-model-name Qwen3-4B-Instruct-2507 --host 127.0.0.1 --port "$MEMSEL_AGENT_PORT" \
    --max-model-len "$MC_LENGTH" --gpu-memory-utilization 0.30 --kv-cache-memory-bytes 6442450944 \
    --max-num-seqs 4 --max-num-batched-tokens 2048 --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser hermes --enforce-eager &
model_pid=$!
function cleanup_model() {
    kill -TERM "$model_pid" 2>/dev/null || true
    wait "$model_pid" || true
}
trap cleanup_model EXIT
for i in {1..150}; do
    kill -0 "$model_pid" || { echo 'vLLM exited' >&2; exit 1; }
    if executor_ready; then
        run_selector "$@"
        exit 0
    fi
    sleep 2
done
echo 'vLLM startup timeout' >&2
exit 1
