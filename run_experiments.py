"""
Experiment Tracking, One-Factor-at-a-Time Tuning and Ablation Studies (development set only).

    python experiments/run_experiments.py

Every IoU run starts from ONE fixed reference configuration (configs/pipeline_c.json) and
changes exactly one factor. The test set is never loaded here. Every run is appended to
experiments/experiment_log.csv with run ID, date, author (work-package owner), pipeline,
stage, method, parameters, seed, processing time and the development-set metric.

Part 1  OFAT tuning: gamma, smoothing kernel size, cutoff D0 (x 3 filter types),
        threshold method, adaptive offset C, block size, structuring-element size x shape,
        minimum object area.
Part 2  Ablations: enhancement method, spatial vs frequency smoothing, edge detectors,
        with / without morphology, hole filling, order of morphological operations,
        shape filter proposed by the failure analysis.
Part 3  Restoration study: MSE / PSNR per noise type, noise level and filter.
Part 4  Figures for the report (experiments/figures/).
"""

import os
import sys
import time
import datetime
from typing import Dict, List, Callable
import numpy as np
import pandas as pd
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.data import (  # noqa: E402
    load_dataset, train_test_split, add_gaussian_noise, add_salt_and_pepper_noise,
    add_speckle_noise
)
from src.metrics import iou, psnr, mse  # noqa: E402
from src.enhancement import (  # noqa: E402
    image_negative, log_transform, power_law_transform, contrast_stretching,
    histogram_equalization_numpy, gaussian_filter_numpy, laplacian_sharpening_numpy
)
from src.frequency import (  # noqa: E402
    compute_dft_spectrum, butterworth_filter_numpy, ideal_filter_numpy,
    gaussian_frequency_filter_numpy, apply_frequency_filter
)
from src.restoration import (  # noqa: E402
    arithmetic_mean_filter, geometric_mean_filter, median_filter_numpy, min_filter_numpy,
    max_filter_numpy, midpoint_filter_numpy, alpha_trimmed_mean_filter_numpy
)
from src.segmentation import (  # noqa: E402
    sobel_magnitude_cv2, roberts_cross_numpy, prewitt_gradient_numpy,
    laplacian_of_gaussian_numpy, otsu_threshold_numpy
)
from src.morphology import (  # noqa: E402
    get_structuring_element, remove_small_objects_numpy, remove_compact_objects_numpy
)
from src.pipeline import load_config, run_pipeline_c, _enhance, _smooth  # noqa: E402

DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
EXP_DIR = os.path.join(BASE_DIR, "experiments")
FIG_DIR = os.path.join(EXP_DIR, "figures")
LOG_PATH = os.path.join(EXP_DIR, "experiment_log.csv")
SEED = 42

# Work-package owners (see the contribution table in the report)
OWNER = {
    "lead": "Youssef Sameh (Baselines & Evaluation)",
    "enh": "Mostafa Khateb (Enhancement)",
    "rest": "Saher Rasmy (Restoration & Frequency)",
    "seg": "Amin Elsayed (Segmentation)",
    "morph": "Ahmed Genedy (Morphology, Data & Pipeline)",
}


class ExperimentTracker:
    """Collects one row per run and writes the experiment log."""

    def __init__(self, log_path: str = LOG_PATH):
        self.log_path = log_path
        self.records: List[Dict] = []

    def log_run(self, author, pipeline, stage, method, params, metric_name, metric_val,
                processing_time_ms, seed=SEED):
        self.records.append({
            "run_id": f"RUN_{len(self.records) + 1:04d}",
            "date": datetime.date.today().isoformat(),
            "author": author,
            "pipeline": pipeline,
            "stage": stage,
            "method": method,
            "parameters": str(params),
            "random_seed": seed,
            "processing_time_ms": round(processing_time_ms, 2),
            "metric_name": metric_name,
            "metric_value": round(float(metric_val), 4),
        })

    def save(self) -> pd.DataFrame:
        df = pd.DataFrame(self.records)
        df.to_csv(self.log_path, index=False)
        print(f"Logged {len(df)} runs to {self.log_path}")
        return df


def dev_iou_of_config(dev_set: List[Dict], overrides: Dict):
    """Mean dev IoU and mean time per image of Pipeline C with `overrides` applied."""
    t0 = time.perf_counter()
    ious = [iou(s["mask"], run_pipeline_c(s["image"], config=overrides)["pred_mask"])
            for s in dev_set]
    return float(np.mean(ious)), (time.perf_counter() - t0) * 1000.0 / len(dev_set)


def dev_iou_of_fn(dev_set: List[Dict], fn: Callable):
    """Mean dev IoU of an arbitrary image -> mask function."""
    t0 = time.perf_counter()
    ious = [iou(s["mask"], fn(s["image"])) for s in dev_set]
    return float(np.mean(ious)), (time.perf_counter() - t0) * 1000.0 / len(dev_set)


def ofat(tracker, dev_set, author, stage, method, key, values, extra=None):
    """One-factor-at-a-time sweep of `key` around the reference configuration."""
    out = {}
    for v in values:
        overrides = dict(extra or {})
        overrides[key] = v
        m, t = dev_iou_of_config(dev_set, overrides)
        tracker.log_run(author, "Pipeline C", stage, method, overrides, "Dev Mean IoU", m, t)
        out[v] = m
        print(f"  {stage:<24} {key}={v!s:<18} dev IoU {m:.4f}")
    return out


# -------------------------------------------------------------------------
# Edge-detector segmentation (ablation): magnitude -> Otsu -> reference morphology
# -------------------------------------------------------------------------

def edge_segmentation(detector: str, ref: Dict):
    se = get_structuring_element(ref["closing_shape"], ref["closing_ksize"])

    def fn(gray):
        g = _enhance(gray, ref)
        smooth, _ = _smooth(g, ref)
        if detector == "Roberts":
            mag = roberts_cross_numpy(smooth)
        elif detector == "Prewitt":
            mag = prewitt_gradient_numpy(smooth)
        elif detector == "Sobel":
            mag = sobel_magnitude_cv2(smooth)  # equal to sobel_magnitude_numpy (tests/)
        elif detector == "Laplacian":
            lap = cv2.Laplacian(smooth.astype(np.float64), cv2.CV_64F, ksize=1)
            mag = np.clip(lap, 0, 255).astype(np.uint8)  # dark line -> positive response
        else:  # LoG
            log = laplacian_of_gaussian_numpy(gray, ksize=9, sigma=1.5)
            mag = np.clip(log * 4.0, 0, 255).astype(np.uint8)
        _, binary = otsu_threshold_numpy(mag, invert=False)
        bridged = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, se)
        return remove_small_objects_numpy(bridged, min_size=ref["min_object_area"])
    return fn


def run_restoration_study(tracker, dev_set, n_images=6) -> pd.DataFrame:
    """MSE / PSNR for every filter under 3 noise models x 2 levels (fixed seed)."""
    noises = [
        ("Gaussian", "sigma=15", lambda im: add_gaussian_noise(im, 0, 15, seed=SEED)),
        ("Gaussian", "sigma=30", lambda im: add_gaussian_noise(im, 0, 30, seed=SEED)),
        ("Salt-and-pepper", "p=2%", lambda im: add_salt_and_pepper_noise(im, .01, .01, SEED)),
        ("Salt-and-pepper", "p=10%", lambda im: add_salt_and_pepper_noise(im, .05, .05, SEED)),
        ("Speckle", "var=0.02", lambda im: add_speckle_noise(im, 0.02, seed=SEED)),
        ("Speckle", "var=0.08", lambda im: add_speckle_noise(im, 0.08, seed=SEED)),
    ]
    filters = [
        ("Unprocessed", lambda im: im),
        ("Arithmetic mean 3x3", lambda im: arithmetic_mean_filter(im, 3)),
        ("Geometric mean 3x3", lambda im: geometric_mean_filter(im, 3)),
        ("Gaussian 5x5 s=1", lambda im: gaussian_filter_numpy(im, 5, 1.0)),
        ("Median 3x3", lambda im: median_filter_numpy(im, 3)),
        ("Min 3x3", lambda im: min_filter_numpy(im, 3)),
        ("Max 3x3", lambda im: max_filter_numpy(im, 3)),
        ("Midpoint 3x3", lambda im: midpoint_filter_numpy(im, 3)),
        ("Alpha-trimmed 3x3 d=2", lambda im: alpha_trimmed_mean_filter_numpy(im, 3, d=2)),
        ("Butterworth LPF D0=40", lambda im: apply_frequency_filter(
            im, butterworth_filter_numpy(im.shape, 40.0, 2, "low"))[0]),
    ]
    rows = []
    subset = dev_set[:n_images]
    for noise, level, add in noises:
        noisy_set = [(s["image"], add(s["image"])) for s in subset]
        for fname, f in filters:
            t0 = time.perf_counter()
            mses, psnrs = [], []
            for clean, noisy in noisy_set:
                out = f(noisy)
                mses.append(mse(clean, out))
                psnrs.append(psnr(clean, out))
            t = (time.perf_counter() - t0) * 1000.0 / len(subset)
            params = {"noise": noise, "level": level, "filter": fname, "images": n_images}
            tracker.log_run(OWNER["rest"], "Restoration study", "Restoration", fname,
                            params, "Dev PSNR (dB)", np.mean(psnrs), t)
            rows.append({"noise": noise, "level": level, "filter": fname,
                         "mse": float(np.mean(mses)), "psnr": float(np.mean(psnrs))})
        print(f"  restoration: {noise} {level} done")
    return pd.DataFrame(rows)


# -------------------------------------------------------------------------
# Figures
# -------------------------------------------------------------------------

def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, name), dpi=150)
    plt.close(fig)


def figure_histograms(sample: np.ndarray):
    ops = [
        ("Original", sample),
        ("Negative", image_negative(sample)),
        ("Log", log_transform(sample)),
        ("Gamma 0.8", power_law_transform(sample, 0.8)),
        ("Contrast stretch", contrast_stretching(sample, *np.percentile(sample, [2, 98]))),
        ("Hist. equalization", histogram_equalization_numpy(sample)[0]),
        ("Laplacian sharpen", laplacian_sharpening_numpy(sample, 1.0)),
    ]
    fig, axes = plt.subplots(2, len(ops), figsize=(17, 4.6))
    for i, (name, im) in enumerate(ops):
        axes[0, i].imshow(im, cmap="gray", vmin=0, vmax=255)
        axes[0, i].set_title(name, fontsize=9)
        axes[0, i].axis("off")
        axes[1, i].hist(im.ravel(), bins=64, range=(0, 255), color="#1f3b6e")
        axes[1, i].set_yticks([])
        axes[1, i].set_xlim(0, 255)
    _save(fig, "enhancement_histograms.png")


def figure_spectrum(sample: np.ndarray):
    g = power_law_transform(sample, 0.8)
    _, spec_in = compute_dft_spectrum(g)
    tiles = [("Input (gamma 0.8)", g), ("Spectrum before", spec_in)]
    for name, H in [
        ("Ideal D0=40", ideal_filter_numpy(g.shape, 40.0, "low")),
        ("Butterworth D0=40 n=2", butterworth_filter_numpy(g.shape, 40.0, 2, "low")),
        ("Gaussian D0=40", gaussian_frequency_filter_numpy(g.shape, 40.0, "low")),
    ]:
        out, spec = apply_frequency_filter(g, H)
        tiles.append((name, out))
        tiles.append((f"{name.split()[0]} spectrum after", spec))
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.4))
    for ax, (name, im) in zip(axes.ravel(), tiles):
        ax.imshow(im, cmap="gray")
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    _save(fig, "frequency_spectra.png")

    # Ringing: one row profile across the image after each filter
    row = g.shape[0] // 2
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(g[row, 150:330], color="#bbbbbb", label="input")
    for name, H, c in [
        ("ideal", ideal_filter_numpy(g.shape, 40.0, "low"), "#b03a2e"),
        ("Butterworth n=2", butterworth_filter_numpy(g.shape, 40.0, 2, "low"), "#1f3b6e"),
        ("Gaussian", gaussian_frequency_filter_numpy(g.shape, 40.0, "low"), "#2e8b57"),
    ]:
        ax.plot(apply_frequency_filter(g, H)[0][row, 150:330].astype(float), c, label=name)
    ax.set_title("Row profile after low-pass filtering at D0=40 (ringing of the ideal filter)")
    ax.set_xlabel("column")
    ax.set_ylabel("gray level")
    ax.legend(fontsize=8)
    _save(fig, "frequency_ringing.png")


def figure_stages(sample: Dict, filename: str = "dev_stages.png"):
    res = run_pipeline_c(sample["image"])
    st = res["intermediate_images"]
    tiles = [("Input", st["input"]), ("1. Gamma 0.8", st["enhanced"]),
             ("2. Butterworth LPF", st["restored"]), ("Filtered spectrum", st["spectrum"]),
             ("3. Adaptive threshold", st["raw_segmented"]),
             ("4a. Ellipse closing", st["bridged"]),
             ("4b. Area filter (final)", st["final_mask"]), ("Ground truth", sample["mask"])]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.4))
    for ax, (name, im) in zip(axes.ravel(), tiles):
        ax.imshow(im, cmap="gray")
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    fig.suptitle(f"Dev image {sample['name']}: Pipeline C after every stage "
                 f"(IoU {iou(sample['mask'], res['pred_mask']):.3f})", fontsize=10)
    _save(fig, filename)


def figure_tuning(d0_res: Dict, se_res: Dict, abl: Dict, ref_iou: float):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for name, c in [("butterworth", "#1f3b6e"), ("ideal", "#b03a2e"),
                    ("gaussian_freq", "#2e8b57")]:
        xs = sorted(d0_res[name])
        axes[0].plot(xs, [d0_res[name][x] for x in xs], marker="o", color=c, label=name)
    axes[0].set_xlabel("Cutoff D0 (px)")
    axes[0].set_ylabel("Dev mean IoU")
    axes[0].set_title("(a) Cutoff frequency and filter type")
    axes[0].legend(fontsize=8)
    sizes = [3, 5, 7]
    w = 0.27
    for i, (shape, c) in enumerate([("rect", "#8a8f98"), ("ellipse", "#1f3b6e"),
                                    ("cross", "#5b7fb5")]):
        vals = [se_res[(shape, k)] for k in sizes]
        axes[1].bar(np.arange(3) + (i - 1) * w, vals, w, color=c, label=shape)
    axes[1].set_xticks(range(3), [f"{k}x{k}" for k in sizes])
    axes[1].set_ylim(min(se_res.values()) * 0.9, max(se_res.values()) * 1.05)
    axes[1].set_title("(b) Closing structuring element")
    axes[1].legend(fontsize=8)
    _save(fig, "dev_tuning.png")

    fig, ax = plt.subplots(figsize=(11, 3.8))
    names = list(abl.keys())
    vals = [abl[n] for n in names]
    ax.barh(names, vals, color=["#1f3b6e" if "(final)" in n else "#8a8f98" for n in names])
    ax.axvline(ref_iou, color="#b03a2e", ls="--", lw=1)
    for i, v in enumerate(vals):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Dev mean IoU (dashed line = final configuration)")
    ax.tick_params(axis="y", labelsize=7)
    _save(fig, "dev_ablations.png")


def figure_restoration(rest: pd.DataFrame):
    table = rest.pivot_table(index="filter", columns=["noise", "level"], values="psnr")
    table = table.reindex(rest["filter"].unique())
    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = ax.imshow(table.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(table.shape[1]), [f"{a}\n{b}" for a, b in table.columns], fontsize=8)
    ax.set_yticks(range(table.shape[0]), table.index, fontsize=8)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if v > np.nanmean(table.values) else "black")
    fig.colorbar(im, ax=ax, label="PSNR (dB)")
    ax.set_title("Restoration study on 6 dev images: PSNR per noise type, level and filter")
    _save(fig, "restoration_psnr.png")


def run_tuning_and_ablations():
    os.makedirs(FIG_DIR, exist_ok=True)
    tracker = ExperimentTracker()
    ref = load_config("pipeline_c")

    dataset = load_dataset(os.path.join(DATA_DIR, "images"), os.path.join(DATA_DIR, "masks"))
    dev_set, _ = train_test_split(dataset, split_ratio=0.70, random_seed=SEED)
    print(f"Development images: {len(dev_set)} (test set not used here)")

    ref_iou, t = dev_iou_of_config(dev_set, {})
    tracker.log_run(OWNER["lead"], "Pipeline C", "Reference", "Final configuration",
                    {"config": "configs/pipeline_c.json"}, "Dev Mean IoU", ref_iou, t)
    print(f"Reference (final) configuration: dev IoU {ref_iou:.4f}")

    # ---------------- Part 1: OFAT tuning ----------------
    print("\n--- Part 1: one-factor-at-a-time tuning ---")
    ofat(tracker, dev_set, OWNER["enh"], "Enhancement", "Power-law gamma", "gamma",
         [0.6, 0.8, 1.0])
    ofat(tracker, dev_set, OWNER["enh"], "Smoothing kernel size", "Spatial Gaussian",
         "spatial_ksize", [3, 5, 7], {"smoothing": "spatial_gaussian", "spatial_sigma": 1.5})
    d0_res = {}
    for filt in ["butterworth", "ideal", "gaussian_freq"]:
        d0_res[filt] = ofat(tracker, dev_set, OWNER["rest"], "Frequency cutoff",
                            f"{filt} low-pass", "d0", [25.0, 40.0, 65.0], {"smoothing": filt})
    ofat(tracker, dev_set, OWNER["rest"], "Butterworth order", "Butterworth low-pass",
         "order", [1, 2, 4])
    thr_res = ofat(tracker, dev_set, OWNER["seg"], "Threshold method", "Threshold",
                   "threshold", ["global", "otsu", "adaptive_gaussian"])
    ofat(tracker, dev_set, OWNER["seg"], "Adaptive offset", "Adaptive Gaussian", "c",
         [2.0, 4.0, 6.0])
    ofat(tracker, dev_set, OWNER["seg"], "Adaptive window", "Adaptive Gaussian", "block_size",
         [11, 17, 25])
    se_res = {}
    for shape in ["rect", "ellipse", "cross"]:
        r = ofat(tracker, dev_set, OWNER["morph"], "Closing SE", f"Closing {shape}",
                 "closing_ksize", [3, 5, 7], {"closing_shape": shape})
        for k, v in r.items():
            se_res[(shape, k)] = v
    ofat(tracker, dev_set, OWNER["morph"], "Minimum object area", "Area filter",
         "min_object_area", [10, 20, 40])

    # ---------------- Part 2: ablations ----------------
    print("\n--- Part 2: ablation studies ---")
    abl = {}

    def ablate(author, study, method, overrides):
        m, t = dev_iou_of_config(dev_set, overrides)
        tracker.log_run(author, study, "Ablation", method, overrides, "Dev Mean IoU", m, t)
        abl[f"{study}: {method}"] = m
        print(f"  {study:<32} {method:<34} dev IoU {m:.4f}")

    a1 = "A1 Enhancement"
    ablate(OWNER["enh"], a1, "none", {"enhancement": "none"})
    ablate(OWNER["enh"], a1, "gamma 0.8 (final)", {})
    ablate(OWNER["enh"], a1, "gamma + 2-98% stretch", {"enhancement": "gamma_stretch"})
    ablate(OWNER["enh"], a1, "histogram equalization", {"enhancement": "hist_eq"})
    ablate(OWNER["enh"], a1, "log transform", {"enhancement": "log"})

    a2 = "A2 Spatial vs frequency smoothing"
    ablate(OWNER["rest"], a2, "no smoothing", {"smoothing": "none"})
    for m in ["spatial_mean", "spatial_gaussian", "spatial_median"]:
        ablate(OWNER["rest"], a2, f"{m} 5x5",
               {"smoothing": m, "spatial_ksize": 5, "spatial_sigma": 1.5})
    ablate(OWNER["rest"], a2, "Butterworth D0=40 (final)", {})
    ablate(OWNER["rest"], a2, "Gaussian freq D0=40", {"smoothing": "gaussian_freq"})

    a3 = "A3 Edge detector vs threshold"
    for det in ["Roberts", "Prewitt", "Sobel", "Laplacian", "LoG"]:
        m, t = dev_iou_of_fn(dev_set, edge_segmentation(det, ref))
        tracker.log_run(OWNER["seg"], a3, "Ablation", f"{det} magnitude + Otsu",
                        {"detector": det, "threshold": "otsu"}, "Dev Mean IoU", m, t)
        abl[f"{a3}: {det} + Otsu"] = m
        print(f"  {a3:<32} {det:<34} dev IoU {m:.4f}")
    abl[f"{a3}: adaptive threshold (final)"] = thr_res["adaptive_gaussian"]

    a4 = "A4 Morphology"
    ablate(OWNER["morph"], a4, "without morphology", {"morphology": False})
    ablate(OWNER["morph"], a4, "closing + area filter (final)", {})
    ablate(OWNER["morph"], a4, "+ hole filling", {"hole_filling": True})

    a5 = "A5 Order of operations"
    ablate(OWNER["morph"], a5, "area filter then closing", {"morph_order": "area_then_close"})
    ablate(OWNER["morph"], a5, "open then close", {"morph_order": "open_then_close"})
    ablate(OWNER["morph"], a5, "close then open", {"morph_order": "close_then_open"})

    a6 = "A6 Failure fix: shape filter"
    for ratio in [2.0, 3.0, 4.0]:
        def shape_fn(gray, r=ratio):
            mask = run_pipeline_c(gray)["pred_mask"]
            return remove_compact_objects_numpy(mask, min_elongation=r,
                                                min_size=ref["min_object_area"])
        m, t = dev_iou_of_fn(dev_set, shape_fn)
        tracker.log_run(OWNER["morph"], a6, "Ablation", "Final + elongation filter",
                        {"min_elongation": ratio}, "Dev Mean IoU", m, t)
        abl[f"{a6}: elongation >= {ratio:g}"] = m
        print(f"  {a6:<32} elongation >= {ratio:<21g} dev IoU {m:.4f}")

    # ---------------- Part 3: restoration ----------------
    print("\n--- Part 3: restoration study (MSE / PSNR) ---")
    rest = run_restoration_study(tracker, dev_set)
    rest.to_csv(os.path.join(EXP_DIR, "restoration_study.csv"), index=False)

    log_df = tracker.save()

    # ---------------- Part 4: figures ----------------
    print("\n--- Part 4: figures ---")
    figure_histograms(dev_set[0]["image"])
    figure_spectrum(dev_set[0]["image"])
    dev_ious = [iou(s["mask"], run_pipeline_c(s["image"])["pred_mask"]) for s in dev_set]
    order = np.argsort(dev_ious)
    figure_stages(dev_set[int(order[len(order) // 2])], "dev_stages.png")  # typical image
    figure_stages(dev_set[int(order[0])], "dev_stages_failure.png")        # worst dev image
    figure_tuning(d0_res, se_res, abl, ref_iou)
    figure_restoration(rest)
    print(f"Figures written to {FIG_DIR}")
    return log_df


if __name__ == "__main__":
    run_tuning_and_ablations()
