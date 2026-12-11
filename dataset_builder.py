"""Synthetic ocular dataset & held-out test image generator for all 8 ABO/Rh blood groups."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

BLOOD_GROUPS = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]

# Distinct synthetic morphological & chromatic profiles per blood group for benchmark testing.
# NOTE: These are synthetic demonstration profiles, NOT biological/clinical diagnostic signatures.
CLASS_PROFILES: dict[str, dict[str, Any]] = {
    "A+": {
        "fundus_bg": (188, 72, 46),
        "vessel_color": (128, 22, 18),
        "vessel_count": 14,
        "fine_count": 18,
        "tortuosity_amp": 5.5,
        "sclera_bg": (244, 232, 232),
        "sclera_cap_color": (215, 70, 75),
        "sclera_vessels": 14,
        "sclera_blur": 1,
    },
    "A-": {
        "fundus_bg": (155, 86, 62),
        "vessel_color": (92, 34, 28),
        "vessel_count": 10,
        "fine_count": 10,
        "tortuosity_amp": 3.0,
        "sclera_bg": (236, 238, 245),
        "sclera_cap_color": (188, 95, 102),
        "sclera_vessels": 8,
        "sclera_blur": 3,
    },
    "B+": {
        "fundus_bg": (205, 102, 54),
        "vessel_color": (136, 40, 20),
        "vessel_count": 16,
        "fine_count": 8,
        "tortuosity_amp": 1.8,
        "sclera_bg": (232, 244, 235),
        "sclera_cap_color": (210, 62, 68),
        "sclera_vessels": 16,
        "sclera_blur": 1,
    },
    "B-": {
        "fundus_bg": (176, 58, 38),
        "vessel_color": (118, 16, 14),
        "vessel_count": 18,
        "fine_count": 24,
        "tortuosity_amp": 10.5,
        "sclera_bg": (228, 242, 244),
        "sclera_cap_color": (228, 45, 55),
        "sclera_vessels": 24,
        "sclera_blur": 0,
    },
    "AB+": {
        "fundus_bg": (142, 92, 74),
        "vessel_color": (85, 44, 38),
        "vessel_count": 7,
        "fine_count": 6,
        "tortuosity_amp": 2.4,
        "sclera_bg": (246, 244, 238),
        "sclera_cap_color": (172, 118, 120),
        "sclera_vessels": 5,
        "sclera_blur": 5,
    },
    "AB-": {
        "fundus_bg": (196, 66, 48),
        "vessel_color": (142, 24, 22),
        "vessel_count": 11,
        "fine_count": 22,
        "tortuosity_amp": 8.0,
        "sclera_bg": (242, 228, 236),
        "sclera_cap_color": (196, 74, 88),
        "sclera_vessels": 12,
        "sclera_blur": 3,
    },
    "O+": {
        "fundus_bg": (214, 84, 42),
        "vessel_color": (146, 28, 14),
        "vessel_count": 22,
        "fine_count": 28,
        "tortuosity_amp": 6.5,
        "sclera_bg": (248, 236, 224),
        "sclera_cap_color": (224, 58, 52),
        "sclera_vessels": 20,
        "sclera_blur": 1,
    },
    "O-": {
        "fundus_bg": (166, 78, 58),
        "vessel_color": (106, 28, 26),
        "vessel_count": 15,
        "fine_count": 14,
        "tortuosity_amp": 4.2,
        "sclera_bg": (235, 240, 242),
        "sclera_cap_color": (198, 84, 84),
        "sclera_vessels": 11,
        "sclera_blur": 2,
    },
}


def render_fundus_sample(profile: dict[str, Any], seed: int, size: int = 256) -> np.ndarray:
    """Render a synthetic retinal fundus RGB photograph with optic disc, macula, and branching vessels."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.uint8)

    yy, xx = np.ogrid[:size, :size]
    cx, cy = size // 2, size // 2
    radius = int(size * 0.44)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    fov = dist <= radius

    bg = np.array(profile["fundus_bg"], dtype=np.float32)
    # Natural radial illumination falloff toward fundus edge
    falloff = np.clip(1.05 - 0.38 * (dist / radius) ** 2, 0.55, 1.05)
    for c in range(3):
        channel = bg[c] * falloff + rng.normal(0, 3.5, (size, size))
        img[:, :, c] = np.where(fov, np.clip(channel, 10, 250), 0).astype(np.uint8)

    # Optic disc positioned left or right depending on seed parity
    disc_x = int(size * (0.28 if seed % 2 == 0 else 0.72)) + int(rng.integers(-6, 7))
    disc_y = int(size * 0.50) + int(rng.integers(-8, 9))
    cv2.circle(img, (disc_x, disc_y), 18, (242, 188, 128), -1)
    cv2.circle(img, (disc_x, disc_y), 10, (252, 224, 178), -1)

    # Subtle macula spot
    mac_x = size - disc_x
    mac_y = disc_y + int(rng.integers(-5, 6))
    cv2.circle(img, (mac_x, mac_y), 14, tuple(int(max(10, v * 0.72)) for v in bg), -1)

    # Branching primary and fine retinal vessels emanating from optic disc
    v_color = tuple(int(c) for c in profile["vessel_color"])
    amp = float(profile["tortuosity_amp"])
    total_branches = int(profile["vessel_count"]) + int(profile["fine_count"])

    for b in range(total_branches):
        is_fine = b >= int(profile["vessel_count"])
        angle = (2.0 * np.pi * b / max(1, total_branches)) + float(rng.uniform(-0.18, 0.18))
        length = float(rng.uniform(size * 0.28, size * 0.52))
        freq = float(rng.uniform(2.0, 4.5))
        phase = float(rng.uniform(0, 2 * np.pi))

        pts = []
        steps = 22
        for s in range(steps):
            t = s / (steps - 1)
            wave = amp * np.sin(freq * np.pi * t + phase) * (0.4 if is_fine else 1.0)
            px = disc_x + np.cos(angle) * length * t - np.sin(angle) * wave
            py = disc_y + np.sin(angle) * length * t + np.cos(angle) * wave
            pts.append([int(round(px)), int(round(py))])

        arr_pts = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        thickness = 1 if is_fine else 2
        shade = tuple(min(255, int(c + (18 if is_fine else 0))) for c in v_color)
        cv2.polylines(img, [arr_pts], False, shade, thickness, lineType=cv2.LINE_AA)

    # Mask outside circular FOV cleanly to black
    img[~fov] = 0
    return img


def render_sclera_sample(profile: dict[str, Any], seed: int, size: int = 256) -> np.ndarray:
    """Render a synthetic ocular sclera RGB photograph with iris, pupil, and scleral capillaries."""
    rng = np.random.default_rng(seed + 10000)
    base = np.array(profile["sclera_bg"], dtype=np.float32)
    noise = rng.normal(0, 2.5, (size, size, 3))
    img = np.clip(base[None, None, :] + noise, 0, 255).astype(np.uint8)

    # Draw branching scleral capillaries on left & right white regions
    cap_color = tuple(int(c) for c in profile["sclera_cap_color"])
    n_vessels = int(profile["sclera_vessels"])
    for idx in range(n_vessels):
        from_left = idx % 2 == 0
        start_x = 4 if from_left else size - 5
        end_x = int(size * (0.38 if from_left else 0.62))
        y0 = int(rng.integers(int(size * 0.20), int(size * 0.80)))
        pts = []
        for s in range(12):
            t = s / 11.0
            px = int(round(start_x + (end_x - start_x) * t))
            py = int(round(y0 + rng.uniform(-7, 7) + 8 * np.sin(t * np.pi * 2.0 + idx)))
            pts.append([px, py])
        arr_pts = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        thickness = 1 if idx % 3 != 0 else 2
        cv2.polylines(img, [arr_pts], False, cap_color, thickness, lineType=cv2.LINE_AA)

    blur_k = int(profile.get("sclera_blur", 0))
    if blur_k >= 3 and blur_k % 2 == 1:
        img = cv2.GaussianBlur(img, (blur_k, blur_k), 0)

    # Central iris + pupil (kept dark/saturated so sclera ROI segments the white peripheral field)
    cx, cy = size // 2, size // 2
    iris_r = int(size * 0.22)
    pupil_r = int(size * 0.09)
    cv2.circle(img, (cx, cy), iris_r, (92, 54, 30), -1)
    cv2.circle(img, (cx, cy), iris_r - 4, (118, 72, 40), 2)
    cv2.circle(img, (cx, cy), pupil_r, (14, 14, 18), -1)
    cv2.circle(img, (cx - 10, cy - 10), 4, (245, 248, 255), -1)

    return img


def populate_image_folders(
    base_dir: Path,
    train_pairs_per_class: int = 20,
    test_pairs_per_class: int = 2,
) -> dict[str, Any]:
    """
    Create organized 8-class image folders:
    - dataset_blood_group/{A+, A-, B+, B-, AB+, AB-, O+, O-}/ (training samples)
    - Test Images/{A+, A-, B+, B-, AB+, AB-, O+, O-}/ (independent held-out test samples)
    """
    dataset_root = base_dir / "dataset_blood_group"
    test_root = base_dir / "Test Images"

    train_pairs: list[tuple[str, Path, Path]] = []
    test_pairs: list[tuple[str, Path, Path]] = []

    for cls_idx, bg in enumerate(BLOOD_GROUPS):
        profile = CLASS_PROFILES[bg]
        ds_cls_dir = dataset_root / bg
        ts_cls_dir = test_root / bg
        ds_cls_dir.mkdir(parents=True, exist_ok=True)
        ts_cls_dir.mkdir(parents=True, exist_ok=True)

        # Clean existing generated images inside class folder before writing fresh batch
        for existing in list(ds_cls_dir.glob("*.png")) + list(ts_cls_dir.glob("*.png")):
            existing.unlink(missing_ok=True)

        for i in range(train_pairs_per_class):
            seed = cls_idx * 1000 + i + 1
            f_path = ds_cls_dir / f"fundus_{bg}_{i + 1:02d}.png"
            s_path = ds_cls_dir / f"sclera_{bg}_{i + 1:02d}.png"
            Image.fromarray(render_fundus_sample(profile, seed=seed)).save(f_path)
            Image.fromarray(render_sclera_sample(profile, seed=seed)).save(s_path)
            train_pairs.append((bg, f_path, s_path))

        for j in range(test_pairs_per_class):
            seed = cls_idx * 1000 + 500 + j + 1
            f_path = ts_cls_dir / f"test_fundus_{bg}_{j + 1}.png"
            s_path = ts_cls_dir / f"test_sclera_{bg}_{j + 1}.png"
            Image.fromarray(render_fundus_sample(profile, seed=seed)).save(f_path)
            Image.fromarray(render_sclera_sample(profile, seed=seed)).save(s_path)
            test_pairs.append((bg, f_path, s_path))

    return {
        "dataset_dir": str(dataset_root),
        "test_dir": str(test_root),
        "train_pairs": train_pairs,
        "test_pairs": test_pairs,
    }
