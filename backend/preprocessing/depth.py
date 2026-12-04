"""Depth and surface-normal structural edge extraction for silhouette-preserving PBN."""

import cv2
import numpy as np


def extract_depth_edges(depth: np.ndarray) -> np.ndarray:
    """
    Extract scale-invariant occlusion silhouettes from a [H, W] float32 depth map in [0, 1].

    Combines linear and log-compressed Scharr gradients with an absolute ramp noise floor
    so smooth tilted surfaces (floors, walls) stay 0.0 while true occlusion jumps reach 1.0.
    """
    d = np.clip(np.asarray(depth, dtype=np.float32), 0.0, 1.0)
    d_smooth = cv2.GaussianBlur(d, (3, 3), 0.6)

    # Scharr positive weights sum to 16; divide by 32 for exact per-pixel derivative |dD/dx|
    gx = cv2.Scharr(d_smooth, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(d_smooth, cv2.CV_32F, 0, 1)
    raw_step = np.hypot(gx, gy) / 32.0

    # Log-compressed depth keeps midground jumps visible alongside near-camera jumps
    d_log = np.log1p(d_smooth * 4.0) / np.float32(np.log(5.0))
    gx_l = cv2.Scharr(d_log, cv2.CV_32F, 1, 0)
    gy_l = cv2.Scharr(d_log, cv2.CV_32F, 0, 1)
    log_step = np.hypot(gx_l, gy_l) / 32.0

    step = 0.5 * raw_step + 0.5 * log_step

    floor = 0.02
    active = step[step > floor]
    if active.size == 0:
        return np.zeros_like(d, dtype=np.float32)

    p95 = float(np.percentile(active, 95))
    scale = max(0.08, p95 - floor)
    return np.clip((step - floor) / scale, 0.0, 1.0).astype(np.float32)


def _angular_discontinuity(normals: np.ndarray, floor: float) -> np.ndarray:
    """Compute max 4-neighbor angular discontinuity (1 - dot(n, n_nb)) normalized to [0, 1]."""
    h, w = normals.shape[:2]
    diff = np.zeros((h, w), dtype=np.float32)
    if w > 1:
        hd = 1.0 - np.sum(normals[:, :-1] * normals[:, 1:], axis=2)
        diff[:, :-1] = np.maximum(diff[:, :-1], hd)
        diff[:, 1:] = np.maximum(diff[:, 1:], hd)
    if h > 1:
        vd = 1.0 - np.sum(normals[:-1, :] * normals[1:, :], axis=2)
        diff[:-1, :] = np.maximum(diff[:-1, :], vd)
        diff[1:, :] = np.maximum(diff[1:, :], vd)

    active = diff[diff > floor]
    if active.size == 0:
        return np.zeros((h, w), dtype=np.float32)
    p95 = float(np.percentile(active, 95))
    scale = max(0.15, p95 - floor)
    return np.clip((diff - floor) / scale, 0.0, 1.0).astype(np.float32)


def extract_depth_creases(depth: np.ndarray) -> np.ndarray:
    """
    Extract geometric crease edges (folds, corners) from continuous depth via pseudo-normals.
    """
    d = np.clip(np.asarray(depth, dtype=np.float32), 0.0, 1.0)
    d_smooth = cv2.GaussianBlur(d, (5, 5), 1.0)
    gx = cv2.Scharr(d_smooth, cv2.CV_32F, 1, 0) / 32.0
    gy = cv2.Scharr(d_smooth, cv2.CV_32F, 0, 1) / 32.0
    nz = np.full_like(d_smooth, 0.03)
    norm = np.sqrt(gx * gx + gy * gy + nz * nz) + 1e-6
    pseudo_n = np.stack([-gx / norm, -gy / norm, nz / norm], axis=2)
    return _angular_discontinuity(pseudo_n, floor=0.06)


def extract_normal_edges(normals_rgb: np.ndarray) -> np.ndarray:
    """
    Extract geometric crease edges from a [H, W, 3] float32 [0, 1] tangent-space normal map.
    """
    n = np.asarray(normals_rgb, dtype=np.float32) * 2.0 - 1.0
    mag = np.linalg.norm(n, axis=2, keepdims=True)
    n = n / np.maximum(mag, 1e-6)
    return _angular_discontinuity(n, floor=0.04)
