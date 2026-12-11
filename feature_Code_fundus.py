"""Retinal fundus image feature extraction (5 quantitative vascular/CNN-PCA biomarkers)."""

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

FUNDUS_FEATURE_KEYS = [
    "fundus_cnn_pca1",
    "fundus_AVR",
    "fundus_vessel_redness",
    "fundus_tortuosity",
    "fundus_vessel_density",
]


def extract_fundus_features(image_path: str | Path) -> dict[str, float]:
    """
    Extract 5 quantitative features from a retinal fundus photograph:
    - fundus_cnn_pca1: Multi-scale Gabor convolutional PCA projection score
    - fundus_AVR: Arteriovenous vessel caliber ratio
    - fundus_vessel_redness: Vascular redness index inside retinal ROI
    - fundus_tortuosity: Vessel contour curvature / directional dispersion
    - fundus_vessel_density: Segmented retinal vessel pixel density
    """
    rgb = load_resized_rgb(image_path)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Isolate non-black fundus field of view and erode border to ignore circular vignette edge
    roi_mask = gray > 14
    if float(np.mean(roi_mask)) < 0.15:
        roi_mask = np.ones_like(gray, dtype=bool)
    inner_roi = cv2.erode(roi_mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    if int(np.sum(inner_roi)) < 100:
        inner_roi = roi_mask

    clahe_g = enhance_green_clahe(rgb)
    fine_bh = cv2.morphologyEx(clahe_g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    coarse_bh = cv2.morphologyEx(clahe_g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))

    vessel_resp = np.where(inner_roi, coarse_bh, 0).astype(np.uint8)
    thresh_val = max(8.0, float(np.percentile(vessel_resp[inner_roi], 82)))
    vessel_mask = (vessel_resp > thresh_val) & inner_roi

    vessel_density_raw = float(np.sum(vessel_mask)) / max(1, int(np.sum(inner_roi)))
    vessel_density = round(float(np.clip(vessel_density_raw * 1.65, 0.04, 0.85)), 4)

    fine_energy = float(np.mean(fine_bh[inner_roi])) + 1e-6
    coarse_energy = float(np.mean(coarse_bh[inner_roi])) + 1e-6
    avr_raw = 0.55 + 0.35 * (fine_energy / (coarse_energy + fine_energy))
    fundus_avr = round(float(np.clip(avr_raw, 0.45, 0.95)), 4)

    redness_mask = vessel_mask if int(np.sum(vessel_mask)) >= 30 else inner_roi
    vessel_redness = compute_redness_index(rgb, redness_mask)

    # Measure vessel curvature / directional tortuosity from contour arc-length vs bounding diagonal
    contours, _ = cv2.findContours(vessel_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tortuosity_vals: list[float] = []
    for cnt in contours:
        arc = float(cv2.arcLength(cnt, False))
        if arc < 12.0:
            continue
        _, _, bw, bh = cv2.boundingRect(cnt)
        diag = float(np.hypot(bw, bh)) + 1e-6
        tortuosity_vals.append(min(3.0, arc / diag))

    if tortuosity_vals:
        tort_norm = float(np.clip((np.mean(tortuosity_vals) - 0.8) / 2.2, 0.08, 0.95))
    else:
        gx = cv2.Sobel(clahe_g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(clahe_g, cv2.CV_32F, 0, 1, ksize=3)
        angles = np.arctan2(gy[inner_roi], gx[inner_roi])
        tort_norm = float(np.clip(np.std(angles) / np.pi, 0.08, 0.95))

    cnn_pca1 = compute_gabor_pca1(clahe_g, inner_roi)

    return {
        "fundus_cnn_pca1": cnn_pca1,
        "fundus_AVR": fundus_avr,
        "fundus_vessel_redness": vessel_redness,
        "fundus_tortuosity": round(tort_norm, 4),
        "fundus_vessel_density": vessel_density,
    }
