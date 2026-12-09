#!/bin/bash -l
# One experiment per array task; the task id picks a line of the experiment file.
#   sbatch --array=0-10%4 hpc/train_array.sbatch hpc/experiments.txt
#SBATCH --job-name=spark-seg
#SBATCH --partition=gpu
#SBATCH --qos=normal              # account default is 'low' (10x lower QOS priority)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:1
#SBATCH --time=3:00:00             # short limits get backfilled much sooner; --resume covers overruns
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --requeue
set -eo pipefail   # no -u: module/activate scripts use unset variables

EXP_FILE=${1:-hpc/experiments.txt}
DATA=${DATA:-$HOME/spark2024/data}          # must contain stream-1-train-val/ (images/ mask/ train.csv val.csv)
RUNS=${RUNS:-$SCRATCH/spark_runs}
export HF_HUB_OFFLINE=1   # encoder weights are cached in ~/.cache/huggingface by setup_env.sh
export TORCH_HOME=${TORCH_HOME:-$SCRATCH/.cache/torch}   # ImageNet weights cached by setup_env.sh

module purge
module load lang/Python
source "$HOME/venvs/spark/bin/activate"
cd "$SLURM_SUBMIT_DIR"

# Non-comment lines are "<run-name> <train.py args...>"
LINE=$(grep -vE '^\s*(#|$)' "$EXP_FILE" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
[ -n "$LINE" ] || { echo "no line $SLURM_ARRAY_TASK_ID in $EXP_FILE"; exit 1; }
NAME=${LINE%% *}
ARGS=${LINE#* }

echo "job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID on $(hostname): $NAME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# --resume: if the job hits the time limit or is requeued, it continues from last.pt
python -u train.py --root "$DATA" --out "$RUNS/$NAME" \
    --workers $((SLURM_CPUS_PER_TASK - 1)) --resume $ARGS
