#!/bin/bash
# Runs inside the container: every line of an experiment file, one after another, on the one GPU.
# Finished runs (summary.json present) are skipped and interrupted ones resume, so rerunning is safe.
set -u
EXP_FILE=${1:-hpc/experiments.txt}
DATA=${DATA:-/data}
RUNS=${RUNS:-/runs}
CPUS=$(nproc)
WORKERS=${WORKERS:-$(( CPUS > 18 ? 16 : (CPUS > 3 ? CPUS - 2 : 1) ))}
QUEUE_LOG=logs/queue_$(basename "$EXP_FILE" .txt).log
mkdir -p logs

log() { echo "$(date '+%F %T') $*" | tee -a "$QUEUE_LOG"; }
log "queue $EXP_FILE on $(nvidia-smi --query-gpu=name --format=csv,noheader), $CPUS CPUs, $WORKERS loader workers"

grep -vE '^\s*(#|$)' "$EXP_FILE" | while read -r NAME ARGS; do
    if [ -f "$RUNS/$NAME/summary.json" ]; then log "skip  $NAME (already done)"; continue; fi
    log "start $NAME"
    # shellcheck disable=SC2086  # ARGS must split into separate flags
    if python -u train.py --root "$DATA" --out "$RUNS/$NAME" --workers "$WORKERS" --resume $ARGS \
            > "logs/$NAME.log" 2>&1 < /dev/null; then
        log "done  $NAME"
    else
        log "FAILED $NAME (see logs/$NAME.log)"
    fi
done
log "queue finished"
