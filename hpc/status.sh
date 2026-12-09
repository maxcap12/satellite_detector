#!/bin/bash
# Progress of every run, from its history.csv. No Python needed (works on the Iris login node).
#   bash hpc/status.sh            # all runs in $SCRATCH/spark_runs (Iris)
#   bash hpc/status.sh runs       # workstation: runs/ in the repo
#   bash hpc/status.sh <runs_dir>
RUNS=${1:-${RUNS:-$SCRATCH/spark_runs}}

if command -v squeue >/dev/null; then
    echo "== Slurm queue"; squeue -u "$USER" -o "%.16i %.10j %.9T %.10M %.10L %R"; echo
fi
if command -v docker >/dev/null; then
    docker ps --filter name=spark- --format "container {{.Names}}: {{.Status}}" 2>/dev/null; echo
fi
printf "%-26s %7s %9s %9s %9s %8s %7s  %s\n" run epoch last_spark best_spark best_fgIoU min/ep ETA_h status
for dir in "$RUNS"/*/; do
    name=$(basename "$dir")
    total=$(grep -o '"epochs": [0-9]*' "$dir/config.json" 2>/dev/null | grep -o '[0-9]*$')
    if [ ! -f "$dir/history.csv" ]; then
        printf "%-26s %7s %9s %9s %9s %8s %7s  %s\n" "$name" "0/${total:-?}" - - - - - "starting"
        continue
    fi
    status="training"
    [ -f "$dir/summary.json" ] && status="done"
    grep -q '"test"' "$dir/summary.json" 2>/dev/null && status="done (+test)"
    awk -F, -v name="$name" -v total="${total:-0}" -v status="$status" '
        NR == 1 { for (i = 1; i <= NF; i++) col[$i] = i; next }
        {
            ep = $col["epoch"]; last = $col["spark_score"]
            if (last > best) best = last
            if ($col["iou_fg_mean"] > bestiou) bestiou = $col["iou_fg_mean"]
            sec += $col["train_time_s"] + $col["val_time_s"]; n++
        }
        END {
            per = n ? sec / n / 60 : 0
            eta = (status == "training") ? sprintf("%.1f", (total - ep) * per / 60) : "-"
            printf "%-26s %7s %9.4f %9.4f %9.4f %8.1f %7s  %s\n",
                   name, ep "/" total, last, best, bestiou, per, eta, status
        }' "$dir/history.csv"
done
