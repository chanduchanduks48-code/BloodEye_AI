"""Shared OpenCV image loading, vessel enhancement, and Gabor-PCA projection helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

TARGET_SIZE = (224, 224)

# Fixed unit-norm principal component direction across 16 Gabor energy stats (8 orientations x 2 scales)
_PCA_WEIGHTS = np.array(
    [
        0.31, -0.24, 0.28, -0.19, 0.34, -0.22, 0.27, -0.18,
        0.25, 0.30, -0.21, 0.29, -0.17, 0.26, -0.20, 0.23,
    ],
    dtype=np.float64,
)
_PCA_WEIGHTS /= np.linalg.norm(_PCA_WEIGHTS)


def load_resized_rgb(image_path: str | Path, size: tuple[int, int] = TARGET_SIZE) -> np.ndarray:
    """Load an eye image safely and return a resized uint8 RGB array (H, W, 3)."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Eye image not found: {path}")
    with Image.open(path) as img:
        rgb = img.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        return np.asarray(rgb, dtype=np.uint8)


def compute_gabor_pca1(gray: np.ndarray, roi_mask: np.ndarray) -> float:
    """Compute a deterministic multi-scale Gabor convolutional PCA1 score within the ROI."""
    gray_f = gray.astype(np.float32) / 255.0
    means: list[float] = []
    stds: list[float] = []
    for ksize, sigma, lambd in ((9, 2.5, 5.0), (15, 4.0, 9.0)):
        for idx in range(4):
            theta = idx * (np.pi / 4.0)
            kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, 0.5, 0.0, ktype=cv2.CV_32F)
            filtered = cv2.filter2D(gray_f, cv2.CV_32F, kernel)
            roi_vals = filtered[roi_mask]
            means.append(float(np.mean(np.abs(roi_vals))))
            stds.append(float(np.std(roi_vals)))

    mean_vec = np.asarray(means, dtype=np.float64)
    std_vec = np.asarray(stds, dtype=np.float64)
    norm_means = (mean_vec - np.mean(mean_vec)) / (np.std(mean_vec) + 1e-6)
    norm_stds = (std_vec - np.mean(std_vec)) / (np.std(std_vec) + 1e-6)
    combined = np.concatenate([norm_means, norm_stds])
    score = float(np.dot(combined, _PCA_WEIGHTS))
    return round(float(np.clip(score, -2.5, 2.5)), 4)


def enhance_green_clahe(rgb: np.ndarray) -> np.ndarray:
    """Enhance green channel with CLAHE for vascular contrast."""
    green = rgb[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(green)


def compute_redness_index(rgb: np.ndarray, mask: np.ndarray) -> float:
    """Compute normalized vascular redness index (R - 0.5*(G+B)) inside a boolean mask."""
    pixels = rgb[mask].astype(np.float32)
    if pixels.size == 0:
        return 0.0
    raw = (pixels[:, 0] - 0.5 * (pixels[:, 1] + pixels[:, 2])) / 255.0
    normalized = float(np.clip((np.mean(raw) + 0.15) / 0.85, 0.05, 0.98))
    return round(normalized, 4)
