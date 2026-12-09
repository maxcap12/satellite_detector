#!/usr/bin/env bash
# Final model (results.ipynb §9): U-Net ResNet-50, native 512 crops, CE + Dice,
# small-object sampler, all 60k training images.
# Same protocol as the 10% ablations: best epoch chosen on 10% of val (2,000 images,
# same subset_seed), scores reported on the other 18,000 val images (--test).
#
# Run from the host (foreground, with progress bars):   bash docker/train_final.sh
# Run it inside tmux/screen so closing the terminal doesn't stop the training.
# Resume after a stop: run the same command again (--resume picks up last.pt).
# Extra args are passed to train.py, e.g. bash docker/train_final.sh --batch-size 8
set -euo pipefail
CONTAINER=maxime-cv-train
OUT=runs/final_unet_r50

cd "$(dirname "$0")/.."
mkdir -p "$OUT"
docker start "$CONTAINER" >/dev/null

# -it gives train.py a terminal, so tqdm shows live progress bars.
# Per-epoch metrics are saved in $OUT/history.csv either way.
exec docker exec -it "$CONTAINER" python train.py \
    --encoder resnet50 --input-mode crop --size 512 --loss ce_dice \
    --small-object-sampler \
    --train-frac 1.0 --val-frac 0.1 --test \
    --epochs 30 --batch-size 16 --lr 3e-4 --seed 0 --subset-seed 0 \
    --workers 12 --out "$OUT" --resume "$@"
