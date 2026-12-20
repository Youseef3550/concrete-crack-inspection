"""
Pipelines Architecture and Execution Engine.

Implements:
1. Trivial Baseline: Fixed global threshold at 127.
2. Simple Baseline: Otsu thresholding + 3x3 morphological opening.
3. Pipeline A: Spatial Enhancement (Gamma + Contrast Stretching) + Otsu Thresholding.
4. Pipeline B: Frequency/Restoration (Butterworth Lowpass) + Adaptive Gaussian Thresholding.
5. Pipeline C: Spatial Enhancement, Frequency Filtering, Adaptive Segmentation,
   Morphological Closing, Small-Object Removal, Measurement and Decision Rule.

Every pipeline reads its parameters from one JSON file in configs/ (see load_config).
The same files are used by evaluate.py, run_pipeline.py and the Streamlit demo, so the
numbers in the report always come from the configuration stored in the repository.

Pipeline C also accepts optional "variant" keys (smoothing, threshold, morphology order,
hole filling, ...). They are used only by experiments/run_experiments.py to change one
factor at a time from the reference configuration. The defaults reproduce the final
pipeline exactly.
"""

import os
import json
import time
from typing import Dict, Any, Optional
import numpy as np
import cv2

from src.enhancement import (
    power_law_transform,
    contrast_stretching,
    histogram_equalization_numpy,
    log_transform,
    gaussian_filter_numpy,
    mean_filter_numpy,
)
from src.frequency import (
    butterworth_filter_numpy,
    ideal_filter_numpy,
    gaussian_frequency_filter_numpy,
    apply_frequency_filter,
)
from src.segmentation import (
    global_threshold,
    otsu_threshold_numpy,
    adaptive_threshold_gaussian_numpy,
)
from src.morphology import (
    opening_numpy,
    hole_filling_numpy,
    remove_small_objects_numpy,
    get_structuring_element,
    measure_and_classify_damage,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(BASE_DIR, "configs")


def load_config(name: str) -> Dict[str, Any]:
    """
    Loads a pipeline configuration from configs/<name>.json (or from a full path).
    Keys "name" and "description" are documentation only.
    """
    path = name if name.endswith(".json") else os.path.join(CONFIG_DIR, f"{name}.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _with_defaults(name: str, config: Optional[Dict]) -> Dict[str, Any]:
    """Merges user overrides on top of the stored configuration file."""
    merged = load_config(name)
    if config:
        merged.update(config)
    return merged


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Images arrive as RGB from src.data.load_image; convert once to grayscale."""
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return image.copy()


# =========================================================================
# Baselines
# =========================================================================

def run_trivial_baseline(image: np.ndarray, config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Trivial Baseline:
    Applies fixed global threshold of 127 on raw grayscale input.
    """
    cfg = _with_defaults("baseline_trivial", config)
    t0 = time.perf_counter()
    gray = _to_gray(image)

    # Dark crack pixels (< 127) become foreground 255
    pred_mask = global_threshold(gray, thresh=cfg["thresh"], invert=cfg["invert"])
    elapsed = time.perf_counter() - t0

    return {
        "pipeline_name": "Trivial Baseline (Global Thresh 127)",
        "pred_mask": pred_mask,
        "total_time_ms": elapsed * 1000.0,
        "stage_timings_ms": {"threshold": elapsed * 1000.0},
        "intermediate_images": {
            "input": gray,
            "threshold": pred_mask
        }
    }


def run_simple_baseline(image: np.ndarray, config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Simple Baseline:
    Otsu thresholding followed by one 3x3 opening.
    """
    cfg = _with_defaults("baseline_simple", config)
    t0 = time.perf_counter()
    gray = _to_gray(image)

    t_thresh = time.perf_counter()
    _, raw_binary = otsu_threshold_numpy(gray, invert=cfg["invert"])
    time_thresh = time.perf_counter() - t_thresh

    t_morph = time.perf_counter()
    se = get_structuring_element(cfg["opening_shape"], ksize=cfg["opening_ksize"])
    opened = opening_numpy(raw_binary, se)
    time_morph = time.perf_counter() - t_morph

    total_time = time.perf_counter() - t0

    return {
        "pipeline_name": "Simple Baseline (Otsu + 3x3 Opening)",
        "pred_mask": opened,
        "total_time_ms": total_time * 1000.0,
        "stage_timings_ms": {
            "otsu_threshold": time_thresh * 1000.0,
            "opening_3x3": time_morph * 1000.0
        },
        "intermediate_images": {
            "input": gray,
            "otsu_binary": raw_binary,
            "opened": opened
        }
    }


# =========================================================================
# Pipelines A, B, C
# =========================================================================

def run_pipeline_a(image: np.ndarray, config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Pipeline A:
    1. Spatial Contrast Enhancement (Gamma Correction + Contrast Stretching).
    2. Global Otsu Thresholding.
    """
    cfg = _with_defaults("pipeline_a", config)
    t0 = time.perf_counter()
    gray = _to_gray(image)

    # Stage 1: Spatial Enhancement
    t_enh = time.perf_counter()
    gamma_img = power_law_transform(gray, gamma=cfg["gamma"])
    enhanced = contrast_stretching(gamma_img, r_min=cfg["r_min"], r_max=cfg["r_max"])
    time_enh = time.perf_counter() - t_enh

    # Stage 2: Segmentation
    t_seg = time.perf_counter()
    _, binary = otsu_threshold_numpy(enhanced, invert=True)
    time_seg = time.perf_counter() - t_seg

    total_time = time.perf_counter() - t0

    return {
        "pipeline_name": "Pipeline A (Spatial Enh + Otsu)",
        "pred_mask": binary,
        "total_time_ms": total_time * 1000.0,
        "stage_timings_ms": {
            "enhancement": time_enh * 1000.0,
            "segmentation": time_seg * 1000.0
        },
        "intermediate_images": {
            "input": gray,
            "enhanced": enhanced,
            "binary": binary
        }
    }


def run_pipeline_b(image: np.ndarray, config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Pipeline B:
    1. Spatial Enhancement (gamma).
    2. Frequency-domain Butterworth Low-Pass filter (smooth granular texture).
    3. Local Adaptive Gaussian Thresholding.
    """
    cfg = _with_defaults("pipeline_b", config)
    t0 = time.perf_counter()
    gray = _to_gray(image)

    # Stage 1: Spatial Enhancement
    t_enh = time.perf_counter()
    enhanced = power_law_transform(gray, gamma=cfg["gamma"])
    time_enh = time.perf_counter() - t_enh

    # Stage 2: Frequency Restoration
    t_freq = time.perf_counter()
    H_bw = butterworth_filter_numpy(
        gray.shape, d0=cfg["d0"], order=cfg["order"], filter_type="low"
    )
    restored, spectrum = apply_frequency_filter(enhanced, H_bw)
    time_freq = time.perf_counter() - t_freq

    # Stage 3: Adaptive Segmentation
    t_seg = time.perf_counter()
    binary = adaptive_threshold_gaussian_numpy(
        restored, block_size=cfg["block_size"], c=cfg["c"], invert=True
    )
    time_seg = time.perf_counter() - t_seg

    total_time = time.perf_counter() - t0

    return {
        "pipeline_name": "Pipeline B (Frequency Filter + Adaptive Thresh)",
        "pred_mask": binary,
        "total_time_ms": total_time * 1000.0,
        "stage_timings_ms": {
            "enhancement": time_enh * 1000.0,
            "frequency_filter": time_freq * 1000.0,
            "adaptive_thresh": time_seg * 1000.0
        },
        "intermediate_images": {
            "input": gray,
            "enhanced": enhanced,
            "spectrum": spectrum,
            "restored": restored,
            "binary": binary
        }
    }


# -------------------------------------------------------------------------
# Pipeline C stage helpers (each one is a switch used by the ablation studies)
# -------------------------------------------------------------------------

def _enhance(gray: np.ndarray, cfg: Dict) -> np.ndarray:
    method = cfg.get("enhancement", "gamma")
    if method == "none":
        return gray.copy()
    if method == "gamma":
        return power_law_transform(gray, gamma=cfg["gamma"])
    if method == "gamma_stretch":
        g = power_law_transform(gray, gamma=cfg["gamma"])
        lo, hi = np.percentile(g, [2.0, 98.0])
        return contrast_stretching(g, r_min=lo, r_max=hi)
    if method == "hist_eq":
        return histogram_equalization_numpy(gray)[0]
    if method == "log":
        return log_transform(gray)
    raise ValueError(f"Unknown enhancement method: {method}")


def _smooth(img: np.ndarray, cfg: Dict):
    """Returns (smoothed image, log spectrum or None)."""
    method = cfg.get("smoothing", "butterworth")
    d0, order = cfg["d0"], cfg["order"]
    if method == "butterworth":
        H = butterworth_filter_numpy(img.shape, d0=d0, order=order, filter_type="low")
    elif method == "ideal":
        H = ideal_filter_numpy(img.shape, d0=d0, filter_type="low")
    elif method == "gaussian_freq":
        H = gaussian_frequency_filter_numpy(img.shape, d0=d0, filter_type="low")
    elif method == "spatial_gaussian":
        k = cfg.get("spatial_ksize", 5)
        sigma = cfg.get("spatial_sigma", 1.0)
        return gaussian_filter_numpy(img, kernel_size=k, sigma=sigma), None
    elif method == "spatial_mean":
        return mean_filter_numpy(img, kernel_size=cfg.get("spatial_ksize", 5)), None
    elif method == "spatial_median":
        # cv2.medianBlur is used for speed; tests/ check it against median_filter_numpy.
        return cv2.medianBlur(img, cfg.get("spatial_ksize", 5)), None
    elif method == "none":
        return img.copy(), None
    else:
        raise ValueError(f"Unknown smoothing method: {method}")
    return apply_frequency_filter(img, H)


def _threshold(img: np.ndarray, cfg: Dict) -> np.ndarray:
    method = cfg.get("threshold", "adaptive_gaussian")
    if method == "adaptive_gaussian":
        return adaptive_threshold_gaussian_numpy(
            img, block_size=cfg["block_size"], c=cfg["c"], invert=True
        )
    if method == "otsu":
        return otsu_threshold_numpy(img, invert=True)[1]
    if method == "global":
        return global_threshold(img, thresh=cfg.get("global_thresh", 127), invert=True)
    raise ValueError(f"Unknown threshold method: {method}")


def _morphology(binary: np.ndarray, cfg: Dict):
    """Returns (bridged, cleaned) masks. Order of operations is configurable."""
    if not cfg.get("morphology", True):
        return binary, binary
    se_close = get_structuring_element(cfg["closing_shape"], ksize=cfg["closing_ksize"])
    order = cfg.get("morph_order", "close_then_area")
    if order == "close_then_area":
        bridged = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, se_close)
        cleaned = remove_small_objects_numpy(bridged, min_size=cfg["min_object_area"])
    elif order == "area_then_close":
        cleaned_first = remove_small_objects_numpy(binary, min_size=cfg["min_object_area"])
        bridged = cv2.morphologyEx(cleaned_first, cv2.MORPH_CLOSE, se_close)
        cleaned = bridged
    elif order in ("open_then_close", "close_then_open"):
        se_open = get_structuring_element("rect", 3)
        first, second = (cv2.MORPH_OPEN, cv2.MORPH_CLOSE)
        if order == "close_then_open":
            first, second = second, first
        se_first = se_open if first == cv2.MORPH_OPEN else se_close
        se_second = se_close if second == cv2.MORPH_CLOSE else se_open
        bridged = cv2.morphologyEx(binary, first, se_first)
        bridged = cv2.morphologyEx(bridged, second, se_second)
        cleaned = remove_small_objects_numpy(bridged, min_size=cfg["min_object_area"])
    else:
        raise ValueError(f"Unknown morph_order: {order}")
    if cfg.get("hole_filling", False):
        cleaned = hole_filling_numpy(cleaned, max_iter=cfg.get("hole_filling_max_iter", 200))
    return bridged, cleaned


def run_pipeline_c(image: np.ndarray, config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Pipeline C (Final Pipeline), parameters in configs/pipeline_c.json:
    1. Spatial Enhancement: power-law gamma (gamma < 1 lifts dark crack interiors).
    2. Frequency Restoration: centred 2D Butterworth low-pass (suppresses aggregate texture).
    3. Segmentation: local adaptive Gaussian threshold (handles uneven illumination).
    4. Morphology: elliptical closing (bridges 1-2 px gaps) + small-object removal (pores).
    5. Measurement & Decision: connected components, crack area %, max length,
       PASS / MONITOR / FAIL rule.
    """
    cfg = _with_defaults("pipeline_c", config)

    t0 = time.perf_counter()
    gray = _to_gray(image)

    # Stage 1: Spatial Enhancement
    t1 = time.perf_counter()
    enhanced = _enhance(gray, cfg)
    time_enh = (time.perf_counter() - t1) * 1000.0

    # Stage 2: Noise Restoration (Butterworth low-pass by default)
    t2 = time.perf_counter()
    restored, spectrum = _smooth(enhanced, cfg)
    time_rest = (time.perf_counter() - t2) * 1000.0

    # Stage 3: Segmentation (local adaptive Gaussian by default)
    t3 = time.perf_counter()
    segmented_raw = _threshold(restored, cfg)
    time_seg = (time.perf_counter() - t3) * 1000.0

    # Stage 4: Morphological Refinement
    t4 = time.perf_counter()
    bridged, cleaned = _morphology(segmented_raw, cfg)
    final_mask = cleaned
    time_morph = (time.perf_counter() - t4) * 1000.0

    # Stage 5: Structural Measurement & Decision Rule
    t5 = time.perf_counter()
    health_assessment = measure_and_classify_damage(
        final_mask,
        safe_thresh_pct=cfg["safe_thresh_pct"],
        critical_thresh_pct=cfg["critical_thresh_pct"],
        max_length_limit=cfg.get("max_crack_length_limit", 200),
    )
    time_meas = (time.perf_counter() - t5) * 1000.0

    total_time = (time.perf_counter() - t0) * 1000.0

    # Overlay visualisation (RGB order: red cracks on grayscale concrete).
    # Convert with cv2.COLOR_RGB2BGR before cv2.imwrite.
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    overlay[final_mask > 0] = [255, 0, 0]

    if spectrum is None:
        spectrum = np.zeros_like(gray)

    return {
        "pipeline_name": "Pipeline C (Final Pipeline)",
        "pred_mask": final_mask,
        "overlay": overlay,
        "structural_health": health_assessment,
        "total_time_ms": total_time,
        "stage_timings_ms": {
            "spatial_enhancement": time_enh,
            "restoration_frequency": time_rest,
            "segmentation": time_seg,
            "morphology_refinement": time_morph,
            "measurement_decision": time_meas
        },
        "intermediate_images": {
            "input": gray,
            "enhanced": enhanced,
            "spectrum": spectrum,
            "restored": restored,
            "raw_segmented": segmented_raw,
            "bridged": bridged,
            "cleaned": cleaned,
            "final_mask": final_mask,
            "overlay": overlay
        }
    }
