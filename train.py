"""U-Net baseline for SPARK stream-1 segmentation (background / body / solar_panel).

Adaptations from the data analysis:
  - train on native-resolution 512 crops (mostly object-centred), validate on full 1024 images
  - CE + Dice loss against the ~80:1 background/panel imbalance
  - dataset-level (micro) IoU per class, broken down by spacecraft and object size
  - optional sampler that oversamples small objects (uses mask_stats.csv)

Usage:
    python train.py                                   # full training
    python train.py --limit 64 --epochs 1 --workers 0 # quick smoke test (CPU ok)
    python train.py --small-object-sampler            # oversample small objects
"""
import argparse
import json
import time
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from tqdm import tqdm

from dataloader import (CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, NUM_SEG_CLASSES,
                        SEG_CLASSES, SparkDataset)

SIZE_BINS = [0, 0.01, 0.05, 1.0]          # share of the image covered by the spacecraft
SIZE_LABELS = ["<1%", "1-5%", ">5%"]


def train_transform(crop=512, object_crop_p=0.75):
    """Native-resolution crops: no Resize, so object pixel size matches test time."""
    return A.Compose([
        A.OneOf([
            A.CropNonEmptyMaskIfExists(crop, crop, p=object_crop_p),   # contains the object
            A.RandomCrop(crop, crop, p=1 - object_crop_p),            # teaches "empty space"
        ], p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(scale=(0.9, 1.3), translate_percent=(-0.05, 0.05), rotate=(-30, 30),
                 border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.GaussNoise(p=0.2),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def eval_transform():
    """Full 1024x1024 image, no resize: the same conditions as test-time prediction."""
    return A.Compose([A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])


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


def build_loaders(args):
    train_ds = SparkDataset(args.root, "train", transform=train_transform(args.crop))
    val_ds = SparkDataset(args.root, "val", transform=eval_transform())

    sampler = None
    if args.small_object_sampler:
        weights = small_object_weights(train_ds, args.stats_csv)
        sampler = WeightedRandomSampler(weights, num_samples=len(weights))

    if args.limit:   # deterministic subsets for smoke tests
        rng = np.random.default_rng(0)
        train_ds = Subset(train_ds, rng.choice(len(train_ds), args.limit, replace=False))
        val_ds = Subset(val_ds, rng.choice(len(val_ds), max(args.limit // 4, 2), replace=False))
        sampler = None

    common = dict(num_workers=args.workers, pin_memory=torch.cuda.is_available(),
                  persistent_workers=args.workers > 0)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=sampler is None,
                          sampler=sampler, drop_last=True, **common)
    val_dl = DataLoader(val_ds, batch_size=args.val_batch_size, shuffle=False, **common)
    return train_dl, val_dl


class CEDiceLoss(torch.nn.Module):
    def __init__(self, class_weights=None, dice_weight=1.0):
        super().__init__()
        w = torch.tensor(class_weights, dtype=torch.float) if class_weights else None
        self.ce = torch.nn.CrossEntropyLoss(weight=w)
        # DiceLoss ignores classes absent from the batch target (images without panels)
        self.dice = smp.losses.DiceLoss(mode="multiclass", from_logits=True)
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        return self.ce(logits, target) + self.dice_weight * self.dice(logits, target)


@torch.no_grad()
def evaluate(model, loader, device, amp):
    """Micro IoU: sum TP/FP/FN over the whole set, then divide once per class."""
    model.eval()
    tps, fps, fns, cls, fg = [], [], [], [], []
    for batch in tqdm(loader, desc="val", leave=False):
        image = batch["image"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp):
            pred = model(image).argmax(1)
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


def print_breakdown(groups):
    fmt = lambda v: f"{'n/a':>7s}" if np.isnan(v) else f"{v:7.3f}"
    print(f"  {'group':18s} {'n':>6s} {'body':>7s} {'panel':>7s}   (n/a = no panels in GT or prediction)")
    for name, (n, ious) in groups.items():
        print(f"  {name:18s} {n:6d} {fmt(ious[1])} {fmt(ious[2])}")


def train_one_epoch(model, loader, loss_fn, optimizer, scheduler, scaler, device, amp):
    model.train()
    total, n = 0.0, 0
    pbar = tqdm(loader, desc="train", leave=False)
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
    return total / max(n, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data")
    p.add_argument("--out", default="runs/unet_r34")
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--val-batch-size", type=int, default=4)
    p.add_argument("--crop", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--class-weights", type=float, nargs=3, default=None,
                   help="CE weights for bg body panel, e.g. 0.5 1 2")
    p.add_argument("--small-object-sampler", action="store_true")
    p.add_argument("--stats-csv", default="mask_stats.csv")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="subset size for smoke tests")
    p.add_argument("--no-amp", action="store_true")
    args = p.parse_args()

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    train_dl, val_dl = build_loaders(args)
    model = smp.Unet(args.encoder, encoder_weights="imagenet",
                     classes=NUM_SEG_CLASSES).to(device)
    loss_fn = CEDiceLoss(args.class_weights).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_dl), pct_start=0.05)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    print(f"device={device} amp={amp} train_batches={len(train_dl)} val_images={len(val_dl.dataset)}")
    best, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_dl, loss_fn, optimizer, scheduler,
                                     scaler, device, amp)
        metrics, groups = evaluate(model, val_dl, device, amp)
        metrics.update(epoch=epoch, train_loss=train_loss, time_s=round(time.time() - t0))
        history.append(metrics)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)

        print(f"epoch {epoch:3d} loss {train_loss:.4f} | IoU body {metrics['iou_body']:.4f} "
              f"panel {metrics['iou_solar_panel']:.4f} fg_mean {metrics['iou_fg_mean']:.4f} "
              f"| {metrics['time_s']}s")
        torch.save(model.state_dict(), out / "last.pt")
        if metrics["iou_fg_mean"] > best:
            best = metrics["iou_fg_mean"]
            torch.save(model.state_dict(), out / "best.pt")
            print_breakdown(groups)
    print(f"best fg mean IoU {best:.4f}, checkpoints in {out}")


if __name__ == "__main__":
    main()
