#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source runfile/settings.sh
export MEMSEL_MAX_STEPS=100 LOGURU_LEVEL=CRITICAL MC_GPU_FRAC="${MC_GPU_FRAC:-0.52}"
export MC_LENGTH="${MC_LENGTH:-65536}" MC_CPU="${MC_CPU:-0}"
case "${1:-}" in
    check48) export TELECOM_SELECTOR=Qwen3-4B-Instruct-2507 MEMSEL_AGENT_PORT=18227 EVAL_LOG=runs/telecom_glm47_train48_check_steps100.log ;;
    testcover) export TELECOM_SELECTOR=Qwen3-4B-Instruct-2507 MEMSEL_AGENT_PORT=18229 EVAL_LOG=runs/telecom_glm47_setcover_test40_steps100.log ;;
    setcover) export TELECOM_SELECTOR=Qwen3-4B-Instruct-2507 MEMSEL_AGENT_PORT=18228 EVAL_LOG=runs/telecom_glm47_setcover_train74_steps100.log ;;
    oracle) export TELECOM_SELECTOR=Qwen3-4B-Instruct-2507 MEMSEL_AGENT_PORT=18226 EVAL_LOG=runs/telecom_glm47_vanilla_oracle_train74_steps100.log ;;
    rl) export TELECOM_SELECTOR=telecom MEMSEL_AGENT_PORT=18224 EVAL_LOG=runs/telecom_glm47_train_filtered21_steps100.log ;;
    vanilla) export TELECOM_SELECTOR=Qwen3-4B-Instruct-2507 MEMSEL_AGENT_PORT=18225 EVAL_LOG=runs/telecom_glm47_vanilla_train74_steps100.log ;;
    *) exit 2 ;;
esac
export MEMSEL_AGENT_BASES="http://127.0.0.1:$MEMSEL_AGENT_PORT/v1"
entry=train74.py
if [[ $1 == testcover ]]; then entry=telecom_setcover_eval.py; fi
if [[ $1 == setcover ]]; then entry=train74_setcover.py; fi
if [[ $1 == check48 ]]; then entry=train48_check.py; export CHECK48_DUMP=runs/.train48_check.jsonl; fi
if [[ $1 == oracle ]]; then entry=train74_oracle.py; fi
umask 077
mkdir -p runs
exec 9>>"$EVAL_LOG"
flock -n 9 || exit 1
if grep -Eq 'TRAIN74_COMPLETE|TEST40_COMPLETE' "$EVAL_LOG"; then exit 0; fi
if curl -fs --max-time 2 "$MEMSEL_AGENT_BASES/models" >/dev/null; then
    echo "Port $MEMSEL_AGENT_PORT occupied" >&9
    exit 1
fi
bash training/tau2_qwen/local_telecom.sh serve &
model_pid=$!
cleanup_model() {
    kill -TERM "$model_pid" 2>/dev/null || true
    wait "$model_pid" || true
}
trap cleanup_model EXIT
for i in {1..120}; do
    kill -0 "$model_pid" || { echo "vLLM exited" >&9; exit 1; }
    if curl -fs --max-time 2 "$MEMSEL_AGENT_BASES/models" | grep -q '"telecom"'; then
        python -u "training/tau2_qwen/$entry" >&9 2>&1
        exit 0
    fi
    sleep 2
done
echo 'vLLM startup timeout' >&9
exit 1
