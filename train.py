"""U-Net baseline for SPARK stream-1 segmentation (background / body / solar_panel).

Adaptations from the data analysis:
  - train on native-resolution 512 crops (mostly object-centred), validate on full 1024 images
  - CE + Dice loss against the ~80:1 background/panel imbalance
  - dataset-level (micro) IoU per class, broken down by spacecraft and object size
  - optional sampler that oversamples small objects (uses mask_stats.csv)

Ablation switches (for the report):
  --input-mode crop|resize|full   how training images reach the network
  --arch unet|segformer           decoder (segformer with --encoder mit_b0..mit_b5)
  --loss ce_dice|ce|dice|focal_dice
  --train-frac / --val-frac       stratified, seed-fixed subsets (same subset for every run)

Every run writes to --out:
  config.json   arguments + environment (GPU, git commit, Slurm job id)
  history.csv   per-epoch train loss, val IoU, lr, timings, throughput, GPU memory
  best.pt       weights only (best val fg mean IoU)  <- the file to keep
  last.pt       full training state, used by --resume
  summary.json  best epoch, val + test metrics with breakdowns, total time, latency

Usage:
    python train.py                                   # full training
    python train.py --limit 64 --epochs 1 --workers 0 # quick smoke test (CPU ok)
    python train.py --train-frac 0.1 --val-frac 0.1 --test --input-mode resize --loss ce
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler, get_worker_info
from tqdm import tqdm

from dataloader import (CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, NUM_SEG_CLASSES,
                        SEG_CLASSES, SparkDataset)

SIZE_BINS = [0, 0.01, 0.05, 1.0]          # share of the image covered by the spacecraft
SIZE_LABELS = ["<1%", "1-5%", ">5%"]
TQDM_OFF = not sys.stderr.isatty()        # no progress bars in Slurm log files


def _augment():
    """Augmentations shared by every input mode, so only the mode itself differs."""
    return [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(scale=(0.9, 1.3), translate_percent=(-0.05, 0.05), rotate=(-30, 30),
                 border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.GaussNoise(p=0.2),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]


def train_transform(mode="crop", size=512, object_crop_p=0.75):
    if mode == "crop":
        # native-resolution crops: no Resize, so object pixel size matches test time
        first = [A.OneOf([
            A.CropNonEmptyMaskIfExists(size, size, p=object_crop_p),   # contains the object
            A.RandomCrop(size, size, p=1 - object_crop_p),            # teaches "empty space"
        ], p=1.0)]
    elif mode == "resize":
        # whole image downscaled: full context, but objects shrink by 1024/size
        first = [A.Resize(size, size, interpolation=cv2.INTER_LINEAR,
                          mask_interpolation=cv2.INTER_NEAREST)]
    elif mode == "full":
        first = []                                                    # full 1024x1024 image
    else:
        raise ValueError(mode)
    return A.Compose(first + _augment())


def eval_transform():
    """Full 1024x1024 image, no resize: the same conditions as test-time prediction.
    In resize mode the downscaling happens on the GPU in predict(), and the logits are
    upsampled back, so every mode is scored against the same native-resolution masks."""
    return A.Compose([A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])


def predict(model, image, infer_size=None):
    h, w = image.shape[-2:]
    if infer_size and (h, w) != (infer_size, infer_size):
        x = F.interpolate(image, size=(infer_size, infer_size), mode="bilinear",
                          align_corners=False, antialias=True)
        return F.interpolate(model(x).float(), size=(h, w), mode="bilinear",
                             align_corners=False)
    return model(image)


def stratified_subset(ds, frac, seed, pool=None):
    """Same fraction of every spacecraft class; fixed seed -> identical subset across runs.
    `pool` restricts the choice to these indices (default: the whole dataset)."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(ds.labels)
    pool = np.arange(len(labels)) if pool is None else np.asarray(pool)
    idx = []
    for c in np.unique(labels[pool]):
        members = pool[labels[pool] == c]
        k = max(1, round(frac * len(members)))
        idx.append(rng.choice(members, k, replace=False))
    return np.sort(np.concatenate(idx))


def small_object_weights(ds, stats_csv):
    """Weight each training sample by 1/sqrt(foreground share)."""
    stats = pd.read_csv(stats_csv)
    # filenames repeat across spacecraft classes, so key on (class, filename)
    stats = stats[stats["split"] == "train"].set_index(["cls", "mask"])["fg_frac"]
    keys = pd.MultiIndex.from_tuples(
        [(CLASS_NAMES[c], Path(p).name) for c, p in zip(ds.labels, ds.mask_paths)])
    fg = stats.reindex(keys).to_numpy()
    if np.isnan(fg).any():
        raise ValueError(f"{np.isnan(fg).sum()} train masks missing from {stats_csv}")
    return torch.as_tensor(1.0 / np.sqrt(np.clip(fg, 1e-4, None)), dtype=torch.double)


def worker_init(_):
    """Distinct augmentation streams per worker (albumentations keeps its own RNG)."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
    ds = get_worker_info().dataset
    base = ds.dataset if isinstance(ds, Subset) else ds
    if hasattr(base.transform, "set_random_seed"):
        base.transform.set_random_seed(seed)


def build_loaders(args):
    train_ds = SparkDataset(args.root, "train",
                            transform=train_transform(args.input_mode, args.size))
    val_ds = SparkDataset(args.root, "val", transform=eval_transform())

    if args.limit:   # deterministic subsets for smoke tests
        rng = np.random.default_rng(args.subset_seed)
        train_idx = np.sort(rng.choice(len(train_ds), args.limit, replace=False))
        val_idx = np.sort(rng.choice(len(val_ds), max(args.limit // 4, 2), replace=False))
    else:
        train_idx = (stratified_subset(train_ds, args.train_frac, args.subset_seed)
                     if args.train_frac < 1 else np.arange(len(train_ds)))
        val_idx = (stratified_subset(val_ds, args.val_frac, args.subset_seed)
                   if args.val_frac < 1 else np.arange(len(val_ds)))

    sampler = None
    if args.small_object_sampler:
        weights = small_object_weights(train_ds, args.stats_csv)[train_idx]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights))

    train_ds, val_ds = Subset(train_ds, train_idx), Subset(val_ds, val_idx)
    common = dict(num_workers=args.workers, pin_memory=torch.cuda.is_available(),
                  persistent_workers=args.workers > 0,
                  worker_init_fn=worker_init if args.workers > 0 else None)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=sampler is None,
                          sampler=sampler, drop_last=True, **common)
    val_dl = DataLoader(val_ds, batch_size=args.val_batch_size, shuffle=False, **common)
    return train_dl, val_dl, val_idx


def build_test_loader(args, val_idx):
    """Held-out test set. Default: the val images NOT used for epoch selection (the official
    test masks are hidden), so the numbers are never seen by training or model choice."""
    if args.test_split == "val_holdout":
        test_ds = SparkDataset(args.root, "val", transform=eval_transform())
        pool = np.setdiff1d(np.arange(len(test_ds)), val_idx)
        if len(pool) == 0:
            raise SystemExit("--test-split val_holdout needs --val-frac < 1 (no images left)")
    else:
        test_ds = SparkDataset(args.root, "test", transform=eval_transform())
        pool = np.arange(len(test_ds))
    if args.test_frac < 1:
        pool = stratified_subset(test_ds, args.test_frac, args.subset_seed, pool)
    test_ds = Subset(test_ds, pool)
    return DataLoader(test_ds, batch_size=args.val_batch_size, shuffle=False,
                      num_workers=args.workers, pin_memory=torch.cuda.is_available())


ARCHS = {"unet": smp.Unet, "segformer": smp.Segformer}


def build_model(arch="unet", encoder="resnet34", encoder_weights="imagenet"):
    """unet: U-Net decoder on a CNN encoder (resnet34, resnet50, ...);
    segformer: SegFormer all-MLP decoder, use a Mix Transformer encoder (mit_b0 ... mit_b5)."""
    return ARCHS[arch](encoder, encoder_weights=encoder_weights, classes=NUM_SEG_CLASSES)


class CombinedLoss(torch.nn.Module):
    """Pixel term (CE / focal / none) + optional Dice term."""

    def __init__(self, kind="ce_dice", class_weights=None, dice_weight=1.0):
        super().__init__()
        w = torch.tensor(class_weights, dtype=torch.float) if class_weights else None
        if kind in ("ce", "ce_dice"):
            self.pixel = torch.nn.CrossEntropyLoss(weight=w)
        elif kind == "focal_dice":
            self.pixel = smp.losses.FocalLoss(mode="multiclass", gamma=2.0)
        elif kind == "dice":
            self.pixel = None
        else:
            raise ValueError(kind)
        # DiceLoss ignores classes absent from the batch target (images without panels)
        self.dice = (smp.losses.DiceLoss(mode="multiclass", from_logits=True)
                     if kind.endswith("dice") else None)
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        logits = logits.float()
        loss = 0.0
        if self.pixel is not None:
            loss = loss + self.pixel(logits, target)
        if self.dice is not None:
            loss = loss + self.dice_weight * self.dice(logits, target)
        return loss


@torch.no_grad()
def evaluate(model, loader, device, amp, infer_size=None, desc="val"):
    """Micro IoU: sum TP/FP/FN over the whole set, then divide once per class."""
    model.eval()
    tps, fps, fns, cls, fg = [], [], [], [], []
    for batch in tqdm(loader, desc=desc, leave=False, disable=TQDM_OFF):
        image = batch["image"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp):
            pred = predict(model, image, infer_size).argmax(1)
        tp, fp, fn, _ = smp.metrics.get_stats(pred, mask, mode="multiclass",
                                              num_classes=NUM_SEG_CLASSES)
        tps.append(tp.cpu()); fps.append(fp.cpu()); fns.append(fn.cpu())
        cls.append(batch["label"])
        fg.append((mask > 0).float().mean((1, 2)).cpu())

    tp, fp, fn = torch.cat(tps), torch.cat(fps), torch.cat(fns)   # (N, C) per image
    cls, fg = torch.cat(cls).numpy(), torch.cat(fg).numpy()

    def iou(idx):
        t, f_p, f_n = tp[idx].sum(0), fp[idx].sum(0), fn[idx].sum(0)
        union = (t + f_p + f_n).double()
        # NaN when the class is absent in both target and prediction (e.g. no panels)
        return torch.where(union > 0, t / union.clamp(min=1), torch.nan).tolist()

    all_idx = np.arange(len(tp))
    overall = iou(all_idx)
    result = {f"iou_{c}": overall[i] for i, c in enumerate(SEG_CLASSES)}
    result["iou_fg_mean"] = float(np.nanmean(overall[1:]))  # body + panel, no background
    result.update(spark_score(tp, fp, fn))

    groups = {}
    for i, name in enumerate(CLASS_NAMES):
        idx = all_idx[cls == i]
        if len(idx):
            groups[name] = (len(idx), iou(idx))
    size_bin = np.digitize(fg, SIZE_BINS[1:-1])
    for b, name in enumerate(SIZE_LABELS):
        idx = all_idx[size_bin == b]
        if len(idx):
            groups[f"size {name}"] = (len(idx), iou(idx))
    return result, groups


SPARK_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)   # round: arange gives 0.7000000000000002


def spark_score(tp, fp, fn):
    """Competition metric: per-image IoU, share of images with IoU >= t averaged over
    t = 0.50..0.95, for body and for panels, then the mean of the two. Panels only count
    on images where GT panel pixels are >= 5% of GT body pixels."""
    tp, fp, fn = tp.double().numpy(), fp.double().numpy(), fn.double().numpy()
    per_img_iou = tp / np.maximum(tp + fp + fn, 1)
    gt = tp + fn
    out = {}
    for c, name, eligible in [(1, "body", gt[:, 1] > 0),
                              (2, "panel", (gt[:, 2] > 0) & (gt[:, 2] >= 0.05 * gt[:, 1]))]:
        ious = per_img_iou[eligible, c]
        out[f"spark_{name}"] = (float(np.mean([(ious >= t).mean() for t in SPARK_THRESHOLDS]))
                                if len(ious) else float("nan"))
    out["spark_score"] = float(np.nanmean([out["spark_body"], out["spark_panel"]]))
    return out


def groups_to_json(groups):
    clean = lambda v: None if np.isnan(v) else v
    return {name: {"n": n, **{f"iou_{c}": clean(v) for c, v in zip(SEG_CLASSES, ious)}}
            for name, (n, ious) in groups.items()}


def print_breakdown(groups):
    fmt = lambda v: f"{'n/a':>7s}" if np.isnan(v) else f"{v:7.3f}"
    print(f"  {'group':18s} {'n':>6s} {'body':>7s} {'panel':>7s}   (n/a = no panels in GT or prediction)")
    for name, (n, ious) in groups.items():
        print(f"  {name:18s} {n:6d} {fmt(ious[1])} {fmt(ious[2])}")


def atomic_save(obj, path):
    """Write to a temp file then rename, so a job killed mid-save never corrupts a checkpoint."""
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def benchmark_latency(model, device, amp, infer_size=None, image_size=1024, iters=50):
    """Forward time for one full image (batch 1), excluding data loading."""
    model.eval()
    x = torch.randn(1, 3, image_size, image_size, device=device)
    iters = iters if device.type == "cuda" else 3
    for _ in range(5):
        with torch.autocast(device.type, enabled=amp):
            predict(model, x, infer_size)
    sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.autocast(device.type, enabled=amp):
            predict(model, x, infer_size)
    sync(device)
    return 1000 * (time.perf_counter() - t0) / iters


def train_one_epoch(model, loader, loss_fn, optimizer, scheduler, scaler, device, amp):
    model.train()
    total, n = 0.0, 0
    pbar = tqdm(loader, desc="train", leave=False, disable=TQDM_OFF)
    for batch in pbar:
        image = batch["image"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=amp):
            loss = loss_fn(model(image), mask)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total += loss.item() * image.size(0)
        n += image.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    return total / max(n, 1), n


def environment_info(device):
    info = {"slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "hostname": os.uname().nodename,
            "torch": torch.__version__, "smp": smp.__version__}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True,
            stderr=subprocess.DEVNULL, cwd=Path(__file__).parent).strip()
    except Exception:
        info["git_commit"] = None
    return info


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data")
    p.add_argument("--out", default="runs/unet_r34")
    p.add_argument("--arch", choices=list(ARCHS), default="unet",
                   help="decoder: unet, or segformer (with --encoder mit_b2 etc.)")
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--input-mode", choices=["crop", "resize", "full"], default="crop",
                   help="crop: native-res random crops; resize: whole image downscaled to "
                        "--size; full: whole 1024 image")
    p.add_argument("--size", "--crop", type=int, default=512,
                   help="crop size (crop mode) or network input size (resize mode)")
    p.add_argument("--loss", choices=["ce_dice", "ce", "dice", "focal_dice"],
                   default="ce_dice")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--val-batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--class-weights", type=float, nargs=3, default=None,
                   help="CE weights for bg body panel, e.g. 0.5 1 2")
    p.add_argument("--small-object-sampler", action="store_true")
    p.add_argument("--stats-csv", default="mask_stats.csv")
    p.add_argument("--train-frac", type=float, default=1.0)
    p.add_argument("--val-frac", type=float, default=1.0)
    p.add_argument("--test", action="store_true", help="evaluate best.pt on a held-out set")
    p.add_argument("--test-split", choices=["val_holdout", "test"], default="val_holdout",
                   help="val_holdout: val images not in the --val-frac selection subset; "
                        "test: labelled stream-1/test.csv (only if you have its masks)")
    p.add_argument("--select", choices=["spark_score", "iou_fg_mean"], default="spark_score",
                   help="val metric used to keep best.pt")
    p.add_argument("--test-frac", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0, help="model init / shuffling / augmentation")
    p.add_argument("--subset-seed", type=int, default=0,
                   help="which images form the subsets; keep fixed across runs")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="subset size for smoke tests")
    p.add_argument("--resume", action="store_true", help="continue from <out>/last.pt if present")
    p.add_argument("--no-amp", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    infer_size = args.size if args.input_mode == "resize" else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = environment_info(device)
    (out / "config.json").write_text(json.dumps({**vars(args), "env": env}, indent=2))

    train_dl, val_dl, val_idx = build_loaders(args)
    model = build_model(args.arch, args.encoder).to(device)
    loss_fn = CombinedLoss(args.loss, args.class_weights).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_dl), pct_start=0.05)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    start, best, best_epoch, history, train_time = 1, -1.0, 0, [], 0.0
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        if ck["scheduler"]["total_steps"] != args.epochs * len(train_dl):
            raise SystemExit("--resume needs the same --epochs/--batch-size/data as the "
                             "interrupted run (the OneCycle schedule length is fixed)")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start, best, best_epoch = ck["epoch"] + 1, ck["best"], ck["best_epoch"]
        history, train_time = ck["history"], ck["train_time"]
        print(f"resumed from epoch {ck['epoch']} (best {best:.4f} @ {best_epoch})")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} {env.get('gpu', '')} amp={amp} mode={args.input_mode} "
          f"loss={args.loss} params={n_params / 1e6:.1f}M train_images={len(train_dl.dataset)} "
          f"train_batches={len(train_dl)} val_images={len(val_dl.dataset)}", flush=True)

    for epoch in range(start, args.epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        sync(device); t0 = time.time()
        train_loss, n_seen = train_one_epoch(model, train_dl, loss_fn, optimizer, scheduler,
                                             scaler, device, amp)
        sync(device); t1 = time.time()
        metrics, groups = evaluate(model, val_dl, device, amp, infer_size)
        t2 = time.time()
        train_time += t2 - t0
        metrics.update(
            epoch=epoch, train_loss=train_loss, lr=scheduler.get_last_lr()[0],
            train_time_s=round(t1 - t0, 1), val_time_s=round(t2 - t1, 1),
            train_img_per_s=round(n_seen / (t1 - t0), 1),
            peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2)
            if device.type == "cuda" else None)
        history.append(metrics)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)

        print(f"epoch {epoch:3d} loss {train_loss:.4f} | IoU body {metrics['iou_body']:.4f} "
              f"panel {metrics['iou_solar_panel']:.4f} fg_mean {metrics['iou_fg_mean']:.4f} "
              f"| SPARK {metrics['spark_score']:.4f} | train {t1 - t0:.0f}s val {t2 - t1:.0f}s", flush=True)
        if metrics[args.select] > best:
            best, best_epoch = metrics[args.select], epoch
            atomic_save(model.state_dict(), out / "best.pt")
            (out / "val_breakdown_best.json").write_text(
                json.dumps(groups_to_json(groups), indent=2))
            print_breakdown(groups)
        atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best": best, "best_epoch": best_epoch,
                    "history": history, "train_time": train_time}, out / "last.pt")

    summary = {
        "run": out.name, "config": vars(args), "env": env, "params_m": n_params / 1e6,
        "train_images": len(train_dl.dataset), "val_images": len(val_dl.dataset),
        "epochs": args.epochs, "best_epoch": best_epoch,
        "total_train_time_h": round(train_time / 3600, 3),
        "mean_epoch_train_s": float(np.mean([h["train_time_s"] for h in history])),
        "peak_mem_gb": max((h["peak_mem_gb"] or 0) for h in history),
        "val_best": next(h for h in history if h["epoch"] == best_epoch),
    }

    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    summary["latency_ms_per_image"] = round(benchmark_latency(model, device, amp, infer_size), 2)
    if args.test:
        test_dl = build_test_loader(args, val_idx)
        t0 = time.time()
        test_metrics, test_groups = evaluate(model, test_dl, device, amp, infer_size, "test")
        summary["test"] = {**test_metrics, "n": len(test_dl.dataset),
                           "time_s": round(time.time() - t0, 1)}
        summary["test_breakdown"] = groups_to_json(test_groups)
        print(f"TEST  IoU body {test_metrics['iou_body']:.4f} "
              f"panel {test_metrics['iou_solar_panel']:.4f} "
              f"fg_mean {test_metrics['iou_fg_mean']:.4f} SPARK {test_metrics['spark_score']:.4f} "
              f"(n={len(test_dl.dataset)}, {args.test_split})")
        print_breakdown(test_groups)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"best val {args.select} {best:.4f} @ epoch {best_epoch}, "
          f"{summary['total_train_time_h']:.2f} h, results in {out}")


if __name__ == "__main__":
    main()
