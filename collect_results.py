"""Gather every run's summary.json + history.csv into tables and plots for the report.

    python collect_results.py runs/ --out results/

Writes:
  results.csv / results.md   one row per run: config, val/test IoU, size buckets, time, memory
  by_variant.csv / .md       mean ± std over seeds (runs named <variant>_s<seed>)
  curves_*.png               val fg mean IoU and train loss per epoch
  test_by_size.png           test IoU per object-size bucket
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd


def load_runs(runs_dir):
    rows, histories = [], {}
    for summary_path in sorted(Path(runs_dir).glob("*/summary.json")):
        s = json.loads(summary_path.read_text())
        c, test = s["config"], s.get("test", {})
        bd = s.get("test_breakdown", {})
        row = {
            "run": s["run"],
            "variant": re.sub(r"_s\d+$", "", s["run"]),
            "seed": c["seed"],
            "input_mode": c["input_mode"], "loss": c["loss"], "encoder": c["encoder"],
            "sampler": c["small_object_sampler"], "class_weights": c["class_weights"],
            "train_images": s["train_images"], "best_epoch": s["best_epoch"],
            "val_fg_mean": s["val_best"]["iou_fg_mean"],
            "val_spark": s["val_best"].get("spark_score"),
            "test_spark": test.get("spark_score"),
            "test_spark_body": test.get("spark_body"), "test_spark_panel": test.get("spark_panel"),
            "test_body": test.get("iou_body"), "test_panel": test.get("iou_solar_panel"),
            "test_fg_mean": test.get("iou_fg_mean"),
        }
        for size in ("<1%", "1-5%", ">5%"):
            g = bd.get(f"size {size}", {})
            row[f"test_body_{size}"] = g.get("iou_body")
            row[f"test_panel_{size}"] = g.get("iou_solar_panel")
        row.update(train_h=s["total_train_time_h"], s_per_epoch=s["mean_epoch_train_s"],
                   latency_ms=s["latency_ms_per_image"], peak_mem_gb=s["peak_mem_gb"],
                   params_m=round(s["params_m"], 1), gpu=s["env"].get("gpu"))
        rows.append(row)
        histories[s["run"]] = pd.read_csv(summary_path.parent / "history.csv")
    return pd.DataFrame(rows), histories


def by_variant(df):
    metrics = ["val_spark", "test_spark", "val_fg_mean", "test_body", "test_panel", "test_fg_mean",
               "test_panel_<1%", "train_h", "latency_ms"]
    g = df.groupby("variant")[metrics]
    out = g.mean().round(4).astype(str) + " ± " + g.std().round(4).fillna(0).astype(str)
    out.insert(0, "n_seeds", g.size())
    return out.reset_index()


def plot(df, histories, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plots")
        return
    groups = {
        "input_mode": df[(df.loss == "ce_dice") & ~df.sampler & (df.encoder == "resnet34")
                         & (df.seed == 0)],
        "loss": df[(df.input_mode == "crop") & ~df.sampler & (df.encoder == "resnet34")
                   & (df.seed == 0)],
        "seeds": df[df.variant == "crop_cedice"],
    }
    for name, sub in groups.items():
        if sub.empty:
            continue
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
        for run in sub.run:
            h = histories[run]
            a1.plot(h.epoch, h.spark_score if "spark_score" in h else h.iou_fg_mean, label=run)
            a2.plot(h.epoch, h.train_loss, label=run)
        a1.set(xlabel="epoch", ylabel="val SPARK score", title=f"{name}: validation")
        a2.set(xlabel="epoch", ylabel="train loss", title="train loss (not comparable across losses)")
        a1.legend(fontsize=8); a1.grid(alpha=.3); a2.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(out / f"curves_{name}.png", dpi=150); plt.close(fig)

    cols = [c for c in df.columns if c.startswith("test_panel_") or c.startswith("test_body_")]
    if df[cols].notna().any().any():
        ax = df.set_index("run")[cols].plot.bar(figsize=(12, 4.5), width=0.8)
        ax.set(ylabel="test IoU", title="test IoU by object size (share of image)")
        ax.legend(fontsize=7, ncol=2); ax.grid(axis="y", alpha=.3)
        plt.tight_layout(); plt.savefig(out / "test_by_size.png", dpi=150); plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="?", default="runs")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df, histories = load_runs(args.runs)
    if df.empty:
        raise SystemExit(f"no */summary.json under {args.runs}")
    df.to_csv(out / "results.csv", index=False)
    (out / "results.md").write_text(df.round(4).to_markdown(index=False))
    bv = by_variant(df)
    bv.to_csv(out / "by_variant.csv", index=False)
    (out / "by_variant.md").write_text(bv.to_markdown(index=False))
    plot(df, histories, out)
    with pd.option_context("display.width", 200, "display.max_columns", 12):
        print(df[["run", "val_spark", "test_spark", "val_fg_mean", "test_body", "test_panel", "test_fg_mean",
                  "train_h", "latency_ms", "peak_mem_gb"]].round(4).to_string(index=False))
    print(f"\nwritten to {out}/")


if __name__ == "__main__":
    main()
