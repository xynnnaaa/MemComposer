#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source runfile/settings.sh
export CUDA_VISIBLE_DEVICES=0 MEMSEL_AGENT_PORT=18221 MEMSEL_MAX_STEPS=100 LOGURU_LEVEL=CRITICAL
export MEMSEL_AGENT_BASES="http://127.0.0.1:$MEMSEL_AGENT_PORT/v1"
export ORACLE_LOG=runs/telecom_glm47_oracle_steps100.log
entry=coverage_oracle.py
if [[ ${1:-} == --task38 ]]; then
    export ORACLE_LOG=runs/telecom_glm47_task38_swaps_steps100.log
    entry=task38_swaps.py
elif (( $# )); then
    exit 2
fi
umask 077
mkdir -p runs
exec 9>>"$ORACLE_LOG"
flock -n 9 || exit 1
if grep -q 'ORACLE_COMPLETE' "$ORACLE_LOG"; then exit 0; fi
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
