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
