"""Test-time augmentation (TTA) + post-processing for a trained run, without retraining.

TTA: the model runs once per transform of the D4 group (flips and 90-degree rotations), the
softmax is mapped back to the original orientation and averaged. The views are nested, so
one pass gives every level: 1 (none), 2 (+ horizontal flip), 4 (all flips), 8 (+ rotations).

Post-processing works on the connected components of the predicted foreground
(body + panel, 8-connectivity); removed components become background:
  none          prediction as is
  largest       keep only the largest component
  drop<1%       drop components smaller than 1% of the largest
  drop<10%      drop components smaller than 10% of the largest
  no_body       drop components without any body pixel (panels detached from the body)

Same protocol as training: choose the config on the selection images (the val subset used to
pick the best epoch), report it on the held-out val images. Every config is scored on both.

Outputs:
  <out>.csv          one row per split x TTA level x post-processing rule
  <out>_groups.csv   held-out IoU / SPARK per spacecraft and object size, every config
  <run>/tta_pp_conf.npz  per-image confusion matrices (for further analysis)

    python evaluate.py --run runs/final_unet_r50 --out results/tta_pp
    python evaluate.py --run runs/final_unet_r50 --limit 16 --out /tmp/tta_smoke   # smoke test
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from dataloader import CLASS_NAMES, NUM_SEG_CLASSES, SparkDataset
from train import (SIZE_BINS, SIZE_LABELS, build_model, eval_transform, spark_score,
                   stratified_subset, sync)

# (name, forward, inverse) on NCHW tensors; ordered so that the first 1/2/4/8 form the levels
D4 = [
    ("id",   lambda x: x,                          lambda x: x),
    ("h",    lambda x: x.flip(3),                  lambda x: x.flip(3)),
    ("v",    lambda x: x.flip(2),                  lambda x: x.flip(2)),
    ("hv",   lambda x: x.flip(2, 3),               lambda x: x.flip(2, 3)),
    ("r90",  lambda x: x.rot90(1, (2, 3)),         lambda x: x.rot90(-1, (2, 3))),
    ("r270", lambda x: x.rot90(3, (2, 3)),         lambda x: x.rot90(-3, (2, 3))),
    ("t",    lambda x: x.transpose(2, 3),          lambda x: x.transpose(2, 3)),
    ("at",   lambda x: x.transpose(2, 3).flip(2, 3), lambda x: x.transpose(2, 3).flip(2, 3)),
]
TTA_LEVELS = {1: "none", 2: "hflip", 4: "flips", 8: "flips+rot90"}
PP_RULES = ["none", "largest", "drop<1%", "drop<10%", "no_body"]


def removed_components(area, has_body):
    """Boolean mask of components to delete, one per rule."""
    big = area.max()
    keep_largest = np.zeros_like(has_body); keep_largest[area.argmax()] = True
    return {"none": np.zeros_like(has_body), "largest": ~keep_largest,
            "drop<1%": area < 0.01 * big, "drop<10%": area < 0.10 * big,
            "no_body": ~has_body}


def post_process(pred, gt, conf):
    """Confusion matrix (gt x pred, 3x3) of one image after each rule.
    Only the foreground pixels are visited: removed components move from pred c to pred 0."""
    out = np.repeat(conf[None], len(PP_RULES), 0)
    fg = (pred > 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n <= 2:                       # 0 or 1 component: no rule changes anything
        return out
    idx = np.flatnonzero(fg)
    code = lab.ravel()[idx].astype(np.int64) * 9 + gt.ravel()[idx] * 3 + pred.ravel()[idx]
    comp = np.bincount(code, minlength=n * 9).reshape(n, 3, 3)[1:]   # per component gt x pred
    area = stats[1:, cv2.CC_STAT_AREA]
    has_body = comp[:, :, 1].sum(1) > 0
    for r, rule in enumerate(PP_RULES):
        rm = removed_components(area, has_body)[rule]
        if rm.any():
            R = comp[rm].sum(0)
            out[r][:, 0] += R[:, 1] + R[:, 2]
            out[r][:, 1:] -= R[:, 1:]
    return out


@torch.no_grad()
def run_split(model, loader, device, pool, desc):
    """Per-image confusion matrices, shape (levels, rules, N, 3, 3), plus labels and fg share."""
    model.eval()
    confs, labels, fgs = [], [], []
    t0, n_done = time.time(), 0
    for b, batch in enumerate(loader):
        x = batch["image"].to(device, non_blocking=True)
        gt_dev = batch["mask"].to(device, non_blocking=True).long()
        gt = batch["mask"].numpy().astype(np.uint8)
        B = x.shape[0]
        prob_sum = torch.zeros(B, NUM_SEG_CLASSES, *x.shape[-2:], device=device)
        level_confs = []
        for k, (_, fwd, inv) in enumerate(D4):
            with torch.autocast(device.type):
                logits = model(fwd(x))
            prob_sum += inv(logits.float().softmax(1))
            if k + 1 in TTA_LEVELS:
                pred_dev = prob_sum.argmax(1)
                code = (torch.arange(B, device=device)[:, None, None] * 9
                        + gt_dev * 3 + pred_dev).flatten()
                base = torch.bincount(code, minlength=B * 9).view(B, 3, 3).cpu().numpy()
                pred = pred_dev.to(torch.uint8).cpu().numpy()
                level_confs.append(pool.map(post_process, pred, gt, base))
        # (levels, B, rules, 3, 3) -> (levels, rules, B, 3, 3)
        confs.append(np.stack([np.stack(list(lc)) for lc in level_confs]).transpose(0, 2, 1, 3, 4))
        labels.append(batch["label"].numpy())
        fgs.append((gt > 0).mean((1, 2)))
        n_done += B
        if b % 250 == 0 or n_done == len(loader.dataset):
            el = time.time() - t0
            print(f"  {desc}: {n_done}/{len(loader.dataset)} images, {el / 60:.1f} min", flush=True)
    return np.concatenate(confs, 2), np.concatenate(labels), np.concatenate(fgs)


def metrics(conf):
    """conf (N, 3, 3) gt x pred -> micro IoU per class + SPARK (same definitions as train.py)."""
    tp = np.diagonal(conf, axis1=1, axis2=2)
    fp, fn = conf.sum(1) - tp, conf.sum(2) - tp
    t, f_p, f_n = (torch.from_numpy(a.copy()) for a in (tp, fp, fn))
    union = (tp + fp + fn).sum(0)
    iou = np.where(union > 0, tp.sum(0) / np.maximum(union, 1), np.nan)
    return {"iou_body": iou[1], "iou_panel": iou[2], "iou_fg_mean": np.nanmean(iou[1:]),
            **spark_score(t, f_p, f_n)}


@torch.no_grad()
def tta_latency(model, device, iters=30):
    """ms per 1024x1024 image (batch 1, AMP) for each TTA level, model only."""
    x = torch.randn(1, 3, 1024, 1024, device=device)
    out = {}
    for level in TTA_LEVELS:
        for i in range(iters + 5):
            if i == 5:
                sync(device); t0 = time.perf_counter()
            p = 0
            for _, fwd, inv in D4[:level]:
                with torch.autocast(device.type):
                    p = p + inv(model(fwd(x)).float().softmax(1))
            p.argmax(1)
        sync(device)
        out[level] = 1000 * (time.perf_counter() - t0) / iters
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/final_unet_r50")
    p.add_argument("--root", default="data")
    p.add_argument("--out", default="results/tta_pp")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--limit", type=int, default=None, help="images per split (smoke test)")
    args = p.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    device = torch.device("cuda")
    model = build_model(cfg.get("arch", "unet"), cfg["encoder"], encoder_weights=None).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True))
    model.eval()   # before the latency benchmark: train-mode BatchNorm would update its stats

    ds = SparkDataset(args.root, "val", transform=eval_transform())
    sel = stratified_subset(ds, cfg["val_frac"], cfg["subset_seed"])
    splits = {"selection": sel, "holdout": np.setdiff1d(np.arange(len(ds)), sel)}
    if args.limit:
        splits = {k: v[:: max(1, len(v) // args.limit)][: args.limit] for k, v in splits.items()}

    rows, group_rows, saved = [], [], {}
    lat = tta_latency(model, device)
    with ThreadPoolExecutor(args.workers) as pool:
        for split, idx in splits.items():
            dl = DataLoader(Subset(ds, idx), batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True)
            t0 = time.time()
            conf, labels, fg = run_split(model, dl, device, pool, split)
            print(f"{split}: {len(idx)} images in {(time.time() - t0) / 60:.1f} min", flush=True)
            saved.update({f"{split}_conf": conf, f"{split}_labels": labels, f"{split}_fg": fg})
            size_bin = np.digitize(fg, SIZE_BINS[1:-1])
            for li, (level, tta) in enumerate(TTA_LEVELS.items()):
                for ri, rule in enumerate(PP_RULES):
                    c = conf[li, ri]
                    changed = (c != conf[li, 0]).any((1, 2)).mean()
                    rows.append({"split": split, "tta": tta, "tta_views": level, "pp": rule,
                                 "n": len(c), **metrics(c), "images_changed_by_pp": changed,
                                 "latency_ms": lat[level]})
                    if split != "holdout":
                        continue
                    groups = [(CLASS_NAMES[i], labels == i) for i in np.unique(labels)]
                    groups += [(f"size {s}", size_bin == b) for b, s in enumerate(SIZE_LABELS)]
                    for name, m in groups:
                        if m.any():
                            group_rows.append({"tta": tta, "pp": rule, "group": name,
                                               "n": int(m.sum()), **metrics(c[m])})

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(f"{out}.csv", index=False)
    pd.DataFrame(group_rows).to_csv(f"{out}_groups.csv", index=False)
    if not args.limit:
        np.savez_compressed(run / "tta_pp_conf.npz", tta=list(TTA_LEVELS.values()),
                            pp=PP_RULES, **saved)

    sel_res = res[res.split == "selection"].set_index(["tta", "pp"])
    best = sel_res.spark_score.idxmax()
    hold = res[res.split == "holdout"].set_index(["tta", "pp"])
    print(f"\nchosen on selection: TTA={best[0]}, pp={best[1]}")
    print(f"held-out SPARK: baseline {hold.loc[('none', 'none'), 'spark_score']:.4f} -> "
          f"{hold.loc[best, 'spark_score']:.4f}")
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(res.drop(columns=["n"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
