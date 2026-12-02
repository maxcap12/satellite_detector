Possible approaches:
-   U-Net with ResNet34 encoder
-   SegFormer-B2 (can try other sizes)
-   ConvNext encoder with UPerNet decoder
-   maybe a detect then segment crop pipeline if time

 python train.py --limit 64 --epochs 15 --workers 0 --out runs/smoke
 python train.py --epochs 30 --batch-size 16
The model learns. Loss fell from 1.48 to about 0.60, and body IoU rose from 0.08 to 0.74. Those scores are on 16 val images it never trained on, so it's learning patterns that carry over to new images, not just memorising its 64 training images. For 64 images and 15 CPU epochs, that's a good result.
Larger objects score higher, as the data analysis predicted. Body IoU is 0.81 for objects over 5% of the image vs 0.61 under 1%, and panel IoU is 0.62 vs 0.30 for the 1–5% bucket.
Panels are harder than the body (0.49 vs 0.74), which is expected with the imbalance and thin structures.
The dip at epochs 4–6 (body IoU fell from 0.36 to 0.06, then recovered) is normal with 4 steps per epoch: the learning rate peaks just as the model starts learning. It shouldn't appear with 60k images. If it does in the full run, lower --lr.
## Training on the Uni.lu HPC (Iris)

```bash
# 1. from your laptop: code + data to the cluster ($SCRATCH = /scratch/users/<login>)
rsync -avz -e "ssh -p 8022" --exclude data --exclude runs ./ <login>@access-iris.uni.lu:~/satellite_detector/
rsync -avP -e "ssh -p 8022" data/ <login>@access-iris.uni.lu:/scratch/users/<login>/spark2024/data/

# 2. on the cluster, once: build the venv + cache ImageNet weights (on a GPU node)
srun -p gpu --gres=gpu:1 -c 7 --time=01:00:00 --pty bash -i
bash hpc/setup_env.sh && exit

# 3. smoke test on the cluster, then the ablation grid (11 runs, max 4 GPUs at once)
cd ~/satellite_detector && mkdir -p logs
sbatch --array=0-2 --time=0:30:00 hpc/train_array.sbatch hpc/smoke.txt   # check logs/ first
sbatch --array=0-10%4 hpc/train_array.sbatch hpc/experiments.txt
squeue -u $USER ; tail -f logs/spark-seg_<jobid>_0.out
sacct -j <jobid> --format=JobID,JobName,Elapsed,State,MaxRSS ; seff <jobid>_0

# 4. back on the laptop: results (skip last.pt, it is only for resuming)
rsync -avz -e "ssh -p 8022" --exclude 'last.pt' --exclude '*.tmp' \
    <login>@access-iris.uni.lu:/scratch/users/<login>/spark_runs/ runs/
rsync -avz -e "ssh -p 8022" <login>@access-iris.uni.lu:~/satellite_detector/logs/ logs/
python collect_results.py runs/ --out results/

# 5. final model on all data, with the winning flags copied into hpc/final.txt
sbatch --array=0 --time=2-00:00:00 hpc/train_array.sbatch hpc/final.txt
```

Each run folder: `config.json` (args, GPU, git commit, job id), `history.csv` (per-epoch loss,
IoU, lr, train/val time, img/s, GPU memory), `best.pt` (weights), `summary.json` (best epoch,
val + full test IoU with per-spacecraft and per-size breakdown, total hours, latency).

## Possible improvements

Ordered from cheapest to most work. The SPARK score averages IoU thresholds up to 0.95, so
precise boundaries and the absence of small errors matter most.

**No retraining (evaluate on `best.pt`)**
- Test-time augmentation: average predictions over flips / 90° rotations (same as training augmentations).
- Post-processing: keep the largest body component, remove small blobs, drop panels not attached to the body.

**Training changes (screen with 10% runs first, ~20-25 min each on the RTX 5090)**
- Stronger encoder (the only ablation that clearly helped): ConvNeXt-T/S, EfficientNet-B4, SegFormer-B2.
- Short low-LR fine-tune with CE + Lovász (optimises IoU directly; unlike the class-weighted losses that hurt).
- EMA of the weights.
- Longer schedule (40-50 epochs) if the score is still rising at epoch 30.
- Larger crops (768) for more context.

**Bigger changes**
- Detect-then-segment: crop around the spacecraft and resize, so small objects (the weakest case) get more pixels.
- Ensemble of 2-3 models (different encoders or seeds).
- Final submission only: train on train + val once the config is frozen (no held-out score left).

Start with an error analysis of the worst images (Smart1 and VenusExpress are the hardest) to see
whether failures are boundaries, thin panels or stray blobs.
