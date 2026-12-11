"""Ocular sclera image feature extraction (5 quantitative vascular/chromatic biomarkers)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from feature_utils import (
    compute_gabor_pca1,
    compute_redness_index,
    enhance_green_clahe,
    load_resized_rgb,
)

SCLERA_FEATURE_KEYS = [
    "sclera_cnn_pca1",
    "sclera_AVR",
    "sclera_mean_hue",
    "sclera_redness",
    "sclera_perivascular_contrast",
]


def _segment_sclera_roi(rgb: np.ndarray, hsv: np.ndarray) -> np.ndarray:
    """Segment bright, low-saturation scleral tissue while gracefully handling cropped patches."""
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    sclera_mask = (val > 110) & (sat < 105)
    if float(np.mean(sclera_mask)) >= 0.06:
        return sclera_mask

    # Fallback for dimly lit or cropped ocular patches
    bright_thresh = max(45.0, float(np.percentile(val, 45)))
    fallback = val >= bright_thresh
    return fallback if int(np.sum(fallback)) >= 64 else np.ones_like(val, dtype=bool)


def extract_sclera_features(image_path: str | Path) -> dict[str, float]:
    """
    Extract 5 quantitative features from an eye sclera photograph:
    - sclera_cnn_pca1: Multi-scale Gabor convolutional PCA projection over sclera ROI
    - sclera_AVR: Fine-to-coarse scleral vessel caliber ratio
    - sclera_mean_hue: Normalized mean HSV hue inside sclera ROI
    - sclera_redness: Scleral redness index
    - sclera_perivascular_contrast: Local contrast around scleral vessels
    """
    rgb = load_resized_rgb(image_path)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sclera_roi = _segment_sclera_roi(rgb, hsv)

    clahe_g = enhance_green_clahe(rgb)
    fine_bh = cv2.morphologyEx(clahe_g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    coarse_bh = cv2.morphologyEx(clahe_g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    fine_energy = float(np.mean(fine_bh[sclera_roi])) + 1e-6
    coarse_energy = float(np.mean(coarse_bh[sclera_roi])) + 1e-6
    sclera_avr = round(float(np.clip(0.50 + 0.42 * (fine_energy / (coarse_energy + fine_energy)), 0.45, 0.96)), 4)

    mean_hue_norm = float(np.mean(hsv[:, :, 0][sclera_roi])) / 179.0
    sclera_mean_hue = round(float(np.clip(mean_hue_norm, 0.01, 0.99)), 4)

    sclera_redness = compute_redness_index(rgb, sclera_roi)

    # Perivascular contrast: normalized local gradient RMS inside sclera ROI
    lap = cv2.Laplacian(clahe_g, cv2.CV_32F, ksize=3)
    lap_rms = float(np.sqrt(np.mean(np.square(lap[sclera_roi]))))
    perivascular_contrast = round(float(np.clip(lap_rms / 145.0, 0.05, 0.95)), 4)

    cnn_pca1 = compute_gabor_pca1(clahe_g, sclera_roi)

    return {
        "sclera_cnn_pca1": cnn_pca1,
        "sclera_AVR": sclera_avr,
        "sclera_mean_hue": sclera_mean_hue,
        "sclera_redness": sclera_redness,
        "sclera_perivascular_contrast": perivascular_contrast,
    }
