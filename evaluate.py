"""
Evaluation and Failure Analysis Engine (one command reproduces every test-set number).

    python src/evaluate.py

Performs, on the held-out test set only (used once, with the frozen configs/*.json):
1. Per-image metrics for both baselines and Pipelines A, B, C
   -> experiments/test_per_image_metrics.csv
   -> experiments/test_set_summary.csv (mean, std, best and worst image per pipeline)
2. Measurement / decision table for every test image (Pipeline C)
   -> experiments/test_measurements_pipeline_c.csv
3. Robustness of Pipeline C at 3 Gaussian noise levels x 3 seeds (mean +- std)
   -> experiments/robustness_study.csv
4. Failure analysis of the 20 worst test images: measured error type, failure category,
   responsible stage, proposed fix, and a panel with the image after every stage
   -> experiments/failure_analysis.csv, experiments/failures/*.png
5. Figures used in the report -> experiments/figures/
"""

import os
import sys
import glob
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.data import load_dataset, train_test_split, add_gaussian_noise  # noqa: E402
from src.metrics import (  # noqa: E402
    iou, dice_coefficient, precision_recall_metrics, crack_area_percentage
)
from src.morphology import measure_and_classify_damage  # noqa: E402
from src.metrics import run_length_encode, compute_compression_ratio  # noqa: E402
from src.pipeline import (  # noqa: E402
    load_config,
    run_trivial_baseline,
    run_simple_baseline,
    run_pipeline_a,
    run_pipeline_b,
    run_pipeline_c
)

DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
EXP_DIR = os.path.join(BASE_DIR, "experiments")
FAILURES_DIR = os.path.join(EXP_DIR, "failures")
FIG_DIR = os.path.join(EXP_DIR, "figures")

PIPELINES = [
    ("Trivial Baseline", run_trivial_baseline),
    ("Simple Baseline (Otsu+Open)", run_simple_baseline),
    ("Pipeline A (Spatial+Otsu)", run_pipeline_a),
    ("Pipeline B (Freq+Adaptive)", run_pipeline_b),
    ("Pipeline C (Final)", run_pipeline_c),
]

# Failure-category rules (descriptive, applied after the single test run; nothing is tuned).
RECALL_MISS = 0.35        # below this the image is dominated by missed crack pixels (FN)
ILLUM_RANGE_SHADOW = 35.0  # p95 - p5 of a sigma=25 blur: large-scale shading in gray levels

CATEGORIES = {
    "FN": {
        "category": "A. Missed low-contrast cracks (false negatives)",
        "stage": "Stage 2 (Butterworth low-pass) + Stage 3 (adaptive offset C)",
        "root_cause": ("Crack is only a few gray levels darker than its neighbourhood; "
                       "low-pass smoothing reduces that contrast below the offset C=4, "
                       "so the adaptive threshold does not fire."),
        "proposed_fix": ("Line-shaped (directional / Hessian ridge) detector, or a smaller "
                         "offset C applied only to elongated components."),
    },
    "SHADOW": {
        "category": "B. Uneven illumination and coarse texture (false positives)",
        "stage": "Stage 3 (adaptive threshold window 17x17)",
        "root_cause": ("Large-scale shading and coarse aggregate create dark blobs larger "
                       "than the 17x17 window; they are thresholded as cracks."),
        "proposed_fix": ("Background flattening (large-kernel subtraction or homomorphic "
                         "filtering) before thresholding."),
    },
    "TEXTURE": {
        "category": "C. Pores and aggregate texture (false positives)",
        "stage": "Stage 3 (adaptive threshold) + Stage 4 (area filter keeps pore clusters)",
        "root_cause": ("Dark pores and grains pass the adaptive threshold, and closing merges "
                       "neighbouring pores into blobs above the 20-pixel area limit."),
        "proposed_fix": ("Shape filter: keep only elongated components (ratio of principal "
                         "axes >= 3), since cracks are thin lines and pores are compact."),
    },
}


def evaluate_pipeline_on_dataset(pipeline_fn, dataset: List[Dict],
                                 pipeline_name: str) -> Tuple[pd.DataFrame, Dict]:
    """Evaluates a single pipeline across an entire dataset split (per-image metrics)."""
    records = []
    for sample in dataset:
        res = pipeline_fn(sample["image"])
        gt_mask, pred_mask = sample["mask"], res["pred_mask"]
        pr = precision_recall_metrics(gt_mask, pred_mask)
        true_area_pct = crack_area_percentage(gt_mask)
        pred_area_pct = crack_area_percentage(pred_mask)
        records.append({
            "name": sample["name"],
            "pipeline": pipeline_name,
            "iou": iou(gt_mask, pred_mask),
            "dice": dice_coefficient(gt_mask, pred_mask),
            "precision": pr["precision"],
            "recall": pr["recall"],
            "true_area_pct": true_area_pct,
            "pred_area_pct": pred_area_pct,
            "area_abs_error": abs(true_area_pct - pred_area_pct),
            "time_ms": res["total_time_ms"],
        })

    df = pd.DataFrame(records)
    best = df.loc[df["iou"].idxmax()]
    worst = df.loc[df["iou"].idxmin()]
    summary = {
        "pipeline": pipeline_name,
        "mean_iou": float(df["iou"].mean()),
        "std_iou": float(df["iou"].std()),
        "best_image": best["name"],
        "best_iou": float(best["iou"]),
        "worst_image": worst["name"],
        "worst_iou": float(worst["iou"]),
        "mean_dice": float(df["dice"].mean()),
        "mean_precision": float(df["precision"].mean()),
        "mean_recall": float(df["recall"].mean()),
        "mean_area_error": float(df["area_abs_error"].mean()),
        "mean_time_ms": float(df["time_ms"].mean()),
        "num_images": len(df),
    }
    return df, summary


def illumination_range(gray: np.ndarray) -> float:
    """Large-scale shading: p95 - p5 of a heavily blurred copy (sigma = 25 px)."""
    bg = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 25)
    return float(np.percentile(bg, 95) - np.percentile(bg, 5))


def categorize_failure(recall: float, illum: float) -> str:
    """Rule used for every one of the 20 worst images (see CATEGORIES)."""
    if recall < RECALL_MISS:
        return "FN"
    if illum >= ILLUM_RANGE_SHADOW:
        return "SHADOW"
    return "TEXTURE"


def _label(img_rgb: np.ndarray, text: str) -> np.ndarray:
    out = img_rgb.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    return out


def stage_panel(raw: np.ndarray, gt: np.ndarray, res: Dict, title: str) -> np.ndarray:
    """2x4 RGB panel with the image after every stage of Pipeline C."""
    st = res["intermediate_images"]
    g2rgb = lambda x: cv2.cvtColor(x, cv2.COLOR_GRAY2RGB)  # noqa: E731
    tiles = [
        _label(g2rgb(raw), f"{title}: input"),
        _label(g2rgb(st["enhanced"]), "1 gamma"),
        _label(g2rgb(st["restored"]), "2 Butterworth LPF"),
        _label(g2rgb(st["raw_segmented"]), "3 adaptive thr"),
        _label(g2rgb(st["bridged"]), "4a closing"),
        _label(g2rgb(st["final_mask"]), "4b area filter"),
        _label(g2rgb(gt), "ground truth"),
        _label(res["overlay"], "overlay (red)"),
    ]
    return np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])


def save_rgb(path: str, img_rgb: np.ndarray) -> None:
    """cv2.imwrite expects BGR, so RGB images are converted first."""
    cv2.imwrite(path, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))


def make_figures(summary_df: pd.DataFrame, rob_df: pd.DataFrame,
                 per_image: pd.DataFrame) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    short = ["Trivial\nT=127", "Simple\nOtsu+open", "Pipe A", "Pipe B", "Pipe C"]
    colors = ["#8a8f98", "#8a8f98", "#5b7fb5", "#3b63a3", "#1f3b6e"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    vals = summary_df["mean_iou"].values
    errs = summary_df["std_iou"].values
    axes[0].bar(short, vals, yerr=errs, color=colors, capsize=3)
    for i, v in enumerate(vals):
        axes[0].text(i, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_ylabel("Test mean IoU (± std)")
    axes[0].set_title("(a) Mean IoU on the 36 test images")
    data = [per_image[per_image["pipeline"] == p]["iou"].values for p, _ in PIPELINES]
    axes[1].boxplot(data)
    axes[1].set_xticks(range(1, 6), short)
    axes[1].set_ylabel("IoU per test image")
    axes[1].set_title("(b) Per-image IoU distribution")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "test_iou.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.2))
    clean = float(summary_df.iloc[-1]["mean_iou"])
    xs = [0.0] + list(rob_df["sigma"].values)
    ys = [clean] + list(rob_df["mean_iou"].values)
    es = [0.0] + list(rob_df["std_iou"].values)
    ax.errorbar(xs, ys, yerr=es, marker="s", capsize=3, color="#1f3b6e", label="Pipeline C")
    ax.axhline(float(summary_df.iloc[0]["mean_iou"]), ls="--", color="#b03a2e",
               label="Trivial baseline (clean)")
    for x, y in zip(xs, ys):
        ax.text(x, y + 0.01, f"{y:.3f}", ha="center", fontsize=8)
    ax.set_xlabel("Gaussian noise sigma (gray levels)")
    ax.set_ylabel("Test mean IoU")
    ax.set_title("Pipeline C under noise (mean ± std over 3 seeds)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "robustness.png"), dpi=150)
    plt.close(fig)


def run_full_evaluation(random_seed: int = 42):
    """Executes full evaluation on the held-out test set."""
    os.makedirs(EXP_DIR, exist_ok=True)
    os.makedirs(FAILURES_DIR, exist_ok=True)
    for old in glob.glob(os.path.join(FAILURES_DIR, "*.png")):
        os.remove(old)  # never mix panels from older runs

    print("Loading benchmark dataset...")
    dataset = load_dataset(os.path.join(DATA_DIR, "images"), os.path.join(DATA_DIR, "masks"))
    print(f"Total dataset size: {len(dataset)} paired images.")
    _, test_set = train_test_split(dataset, split_ratio=0.70, random_seed=random_seed)
    print(f"Held-out test samples: {len(test_set)}")

    # 1. Per-image metrics on the test set
    print("\n--- Evaluation on the held-out test set ---")
    summaries, frames = [], []
    for name, fn in PIPELINES:
        df, summary = evaluate_pipeline_on_dataset(fn, test_set, name)
        summaries.append(summary)
        frames.append(df)
        print(f"{name:<30} IoU {summary['mean_iou']:.4f} +- {summary['std_iou']:.4f} "
              f"| best {summary['best_image']} ({summary['best_iou']:.3f}) "
              f"| worst {summary['worst_image']} ({summary['worst_iou']:.3f}) "
              f"| {summary['mean_time_ms']:.1f} ms")
    summary_df = pd.DataFrame(summaries)
    per_image = pd.concat(frames, ignore_index=True)
    summary_df.to_csv(os.path.join(EXP_DIR, "test_set_summary.csv"), index=False)
    per_image.to_csv(os.path.join(EXP_DIR, "test_per_image_metrics.csv"), index=False)

    # 2. Measurement and decision table for every test image (Pipeline C)
    cfg = load_config("pipeline_c")
    meas, timing = [], []
    for s in test_set:
        res = run_pipeline_c(s["image"])
        h = res["structural_health"]
        comp = compute_compression_ratio(res["pred_mask"], run_length_encode(res["pred_mask"]))
        timing.append({"name": s["name"], **res["stage_timings_ms"],
                       "total_ms": res["total_time_ms"],
                       "rle_original_bytes": comp["original_bytes"],
                       "rle_compressed_bytes": comp["compressed_bytes"],
                       "rle_ratio": comp["compression_ratio"]})
        ref = measure_and_classify_damage(
            s["mask"], cfg["safe_thresh_pct"], cfg["critical_thresh_pct"],
            cfg["max_crack_length_limit"])
        comps = sorted(h["components"], key=lambda c: c["area"], reverse=True)
        bbox = comps[0]["bbox"] if comps else (0, 0, 0, 0)
        meas.append({
            "name": s["name"],
            "crack_count": h["num_crack_components"],
            "crack_area_pct": h["crack_area_percentage"],
            "largest_bbox_xywh": f"{bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}",
            "max_length_px": h["max_crack_length_px"],
            "decision": h["decision"],
            "gt_crack_count": ref["num_crack_components"],
            "gt_crack_area_pct": ref["crack_area_percentage"],
            "gt_decision": ref["decision"],
            "decision_correct": h["decision"] == ref["decision"],
        })
    meas_df = pd.DataFrame(meas)
    meas_df.to_csv(os.path.join(EXP_DIR, "test_measurements_pipeline_c.csv"), index=False)
    timing_df = pd.DataFrame(timing)
    timing_df.to_csv(os.path.join(EXP_DIR, "test_timing_compression_pipeline_c.csv"),
                     index=False)
    print("\nPipeline C mean time per stage (ms): " + ", ".join(
        f"{c} {timing_df[c].mean():.1f}" for c in timing_df.columns[1:7]))
    r = timing_df["rle_ratio"]
    print(f"Lossless RLE of the final masks: mean ratio {r.mean():.1f}x "
          f"(min {r.min():.1f}x, max {r.max():.1f}x)")
    acc = meas_df["decision_correct"].mean()
    print(f"\nPipeline C decision agrees with the decision on the ground-truth mask: "
          f"{acc * 100:.1f}% ({int(meas_df['decision_correct'].sum())}/{len(meas_df)})")

    # 3. Robustness: final Pipeline C across 3 noise levels & 3 seeds
    print("\n--- Noise robustness (Pipeline C) ---")
    robustness_records = []
    for sigma in [10.0, 25.0, 50.0]:
        seed_ious = []
        for seed in [101, 202, 303]:
            noisy = [{"name": s["name"], "mask": s["mask"],
                      "image": add_gaussian_noise(s["image"], 0.0, sigma, seed=seed)}
                     for s in test_set]
            df_noisy, _ = evaluate_pipeline_on_dataset(run_pipeline_c, noisy, "C")
            seed_ious.append(float(df_noisy["iou"].mean()))
        robustness_records.append({
            "noise_type": "Gaussian", "sigma": sigma,
            "mean_iou": float(np.mean(seed_ious)), "std_iou": float(np.std(seed_ious)),
            "seed_results": seed_ious,
        })
        print(f"sigma {sigma:4.1f} -> IoU {np.mean(seed_ious):.4f} +- {np.std(seed_ious):.4f}")
    rob_df = pd.DataFrame(robustness_records)
    rob_df.to_csv(os.path.join(EXP_DIR, "robustness_study.csv"), index=False)

    # 4. Failure analysis: the 20 worst test images of Pipeline C
    print("\n--- Failure analysis (20 worst test images, Pipeline C) ---")
    final_df = per_image[per_image["pipeline"] == "Pipeline C (Final)"]
    worst = final_df.sort_values(by="iou").head(20)
    lookup = {s["name"]: s for s in test_set}
    records = []
    for rank, (_, row) in enumerate(worst.iterrows(), start=1):
        sample = lookup[row["name"]]
        res = run_pipeline_c(sample["image"])
        illum = illumination_range(sample["image"])
        key = categorize_failure(row["recall"], illum)
        info = CATEGORIES[key]
        records.append({
            "rank": rank, "name": row["name"], "iou": row["iou"],
            "precision": row["precision"], "recall": row["recall"],
            "true_area_pct": row["true_area_pct"], "pred_area_pct": row["pred_area_pct"],
            "gray_std": float(np.std(sample["image"])), "illumination_range": illum,
            "error_type": "FN-dominated" if key == "FN" else "FP-dominated",
            "category": info["category"], "stage": info["stage"],
            "root_cause": info["root_cause"], "proposed_fix": info["proposed_fix"],
        })
        panel = stage_panel(sample["image"], sample["mask"], res,
                            f"#{rank} {row['name']} IoU={row['iou']:.2f}")
        save_rgb(os.path.join(FAILURES_DIR, f"worst_{rank:02d}_{row['name']}.png"), panel)
    fail_df = pd.DataFrame(records)
    fail_df.to_csv(os.path.join(EXP_DIR, "failure_analysis.csv"), index=False)
    counts = fail_df["category"].value_counts()
    for cat, n in counts.items():
        print(f"  {n:2d} x {cat}")
    print(f"Most common failure: {counts.index[0]}")

    make_figures(summary_df, rob_df, per_image)
    print(f"\nAll results written to {EXP_DIR}")
    return summary_df, rob_df, fail_df


if __name__ == "__main__":
    run_full_evaluation()
