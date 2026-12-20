#!/usr/bin/env bash
# In the memcomposer environment, launch the server and evaluation in separate shells:
# CUDA_VISIBLE_DEVICES=2 bash training/tau2_qwen/local_telecom.sh serve
# bash training/tau2_qwen/local_telecom.sh 1 2 3
# For a separate GLM endpoint (use its advertised model id):
# bash training/tau2_qwen/local_telecom.sh --user-llm openai/GLM-4.7 --user-base-url http://127.0.0.1:8000/v1 1
set -eu
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD:$PWD/memcomposer/tau2:${PYTHONPATH:-}"
export TAU2_ROOT="${TAU2_ROOT:-$PWD/tau2-bench}" MEMSEL_DOMAIN=telecom
export TAU2_DATA_DIR="$TAU2_ROOT/data" MEMCOMPOSER_DATA="$PWD/data"
export HF_HUB_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=True VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false LOGURU_LEVEL=ERROR
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}" no_proxy="127.0.0.1,localhost,${no_proxy:-}"
export MODEL="$PWD/models/Qwen3-4B-Instruct-2507"
export MEMSEL_AGENT_BASES=http://127.0.0.1:${MEMSEL_AGENT_PORT:-18220}/v1
while [[ ${1:-} == --* ]]; do
    case "$1" in
        --user-llm) export MEMSEL_USER_LLM="${2:?expected openai/model-id}" ;;
        --user-base-url) export MEMSEL_USER_BASE_URL="${2:?expected API base URL}" ;;
        *) echo "Unknown option $1" >&2; exit 2 ;;
    esac
    shift 2
done
export MEMSEL_USER_BASE_URL="${MEMSEL_USER_BASE_URL:-$MEMSEL_AGENT_BASES}"
export MEMSEL_USER_LLM="${MEMSEL_USER_LLM:-openai/Qwen3-4B-Instruct-2507}"
unset MEMSEL_SIM_DUMP MEMSEL_LLM_TIMING
mkdir -p runs
if [[ ${1:-} == serve ]]; then
    exec python -m vllm.entrypoints.openai.api_server --model "$MODEL" --served-model-name Qwen3-4B-Instruct-2507 \
        --host 127.0.0.1 --port "${MEMSEL_AGENT_PORT:-18220}" --max-model-len "${MC_LENGTH:-65536}" --cpu-offload-gb "${MC_CPU:-0}" --gpu-memory-utilization "${MC_GPU_FRAC:-0.49}" \
        --max-num-seqs 8 --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes \
        --enforce-eager --enable-lora --max-lora-rank 64 --lora-modules telecom="$PWD/checkpoints/tau2_qwen_telecom"
fi
for stage in "${@:-1}"; do
    [[ "$stage" =~ ^[123]$ ]] || exit 2
    python -u training/tau2_qwen/local_telecom.py "$stage" >"runs/telecom_stage$stage.log" 2>&1
done
