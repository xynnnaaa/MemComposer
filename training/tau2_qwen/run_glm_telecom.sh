#!/usr/bin/env bash
# Usage: bash training/tau2_qwen/run_glm_telecom.sh [--vanilla|--train-eval] [restart_index]
# Without a task index, resume the existing log or start if there is no log.
set -euo pipefail
cd "$(dirname "$0")/../.."
source runfile/settings.sh
umask 077
mkdir -p runs
export MEMSEL_MAX_STEPS="${MEMSEL_MAX_STEPS:-50}"
[[ "$MEMSEL_MAX_STEPS" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid MEMSEL_MAX_STEPS" >&2; exit 2; }
# Keep the existing 100-step evaluation separate from runs at other limits.
log="runs/telecom_glm47_steps${MEMSEL_MAX_STEPS}.log"
if [[ "$MEMSEL_MAX_STEPS" == 100 ]]; then log=runs/telecom_glm47.log; fi
export TELECOM_SELECTOR=telecom TELECOM_SPLIT=test
last=39
if [[ ${1:-} == --vanilla ]]; then
    shift
    export TELECOM_SELECTOR=Qwen3-4B-Instruct-2507 MEMSEL_MAX_STEPS=100
    log=runs/telecom_glm47_vanilla_steps100.log
elif [[ ${1:-} == --train-eval ]]; then
    shift
    export TELECOM_SPLIT=train MEMSEL_MAX_STEPS=100
    log=runs/telecom_glm47_train_steps100.log
    last=52
fi
exec 9>>"$log"
flock -n 9 || { echo "Another Telecom evaluation is running." >&2; exit 1; }
[[ -r runfile/.env ]] || { echo "Missing runfile/.env" >&2; exit 1; }
unset MEMSEL_RESUME_LOG MEMSEL_RESTART_TASK
if [[ -s "$log" ]]; then export MEMSEL_RESUME_LOG="$log"; fi
if (( $# )); then
    [[ $# == 1 && $1 =~ ^([0-9]|[1-5][0-9])$ && $1 -le $last && -s "$log" ]] || {
        echo "Pass a task index from 0 to $last only when resuming a log." >&2; exit 2;
    }
    export MEMSEL_RESTART_TASK="$1"
fi
if curl -fs --max-time 2 "$MEMSEL_AGENT_BASES/models" >/dev/null; then
    echo "Port 18220 is already serving a model." >&2
    exit 1
fi
export LOGURU_LEVEL=CRITICAL
bash training/tau2_qwen/local_telecom.sh serve &
model_pid=$!
cleanup_model() {
    kill -TERM "$model_pid" 2>/dev/null || true
    wait "$model_pid" || true
}
trap cleanup_model EXIT
for i in {1..120}; do
    kill -0 "$model_pid" || exit 1
    if curl -fs --max-time 2 "$MEMSEL_AGENT_BASES/models" | grep -q '"telecom"'; then
        python -u training/tau2_qwen/glm_telecom.py >&9 2>&1
        exit 0
    fi
    sleep 2
done
echo "Timed out waiting for vLLM." >&2
exit 1
