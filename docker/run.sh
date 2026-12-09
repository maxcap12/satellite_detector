#!/bin/bash
# Start an experiment file in the background on the workstation's GPU (run from the repo root):
#   DATA=~/spark2024/data bash docker/run.sh hpc/smoke.txt
#   DATA=~/spark2024/data bash docker/run.sh hpc/experiments.txt
# DATA must contain stream-1-train-val/ as a real folder (a symlink pointing outside DATA breaks in Docker).
set -euo pipefail
EXP_FILE=${1:-hpc/experiments.txt}
IMAGE=${IMAGE:-spark-seg}
DATA=${DATA:?set DATA to the folder that contains stream-1-train-val/}
RUNS=${RUNS:-$PWD/runs}
CACHE=${CACHE:-$HOME/.cache/spark-seg}          # ImageNet weights, downloaded once
NAME=spark-$(basename "$EXP_FILE" .txt)

[ -d "$DATA/stream-1-train-val/images" ] || { echo "no $DATA/stream-1-train-val/images"; exit 1; }
mkdir -p "$RUNS" "$CACHE" logs
docker run -d --rm --name "$NAME" \
    --gpus all --shm-size=16g \
    --user "$(id -u):$(id -g)" \
    -v "$PWD":/workspace \
    -v "$(realpath "$DATA")":/data:ro \
    -v "$(realpath "$RUNS")":/runs \
    -v "$(realpath "$CACHE")":/cache \
    "$IMAGE" bash docker/run_experiments.sh "$EXP_FILE"
echo "started container $NAME"
echo "  progress:  bash hpc/status.sh $RUNS      queue log: tail -f logs/queue_$(basename "$EXP_FILE" .txt).log"
echo "  stop:      docker stop $NAME             (rerunning resumes from last.pt)"
