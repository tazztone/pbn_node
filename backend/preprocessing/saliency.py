"""
Fast pure-NumPy/OpenCV visual saliency estimation combining
Frequency-Tuned LAB contrast (Achanta et al.) and Spectral Residual (Hou & Zhang).
"""

import cv2
import numpy as np


def compute_spectral_residual_saliency(image_bgr: np.ndarray, target_size: int = 128) -> np.ndarray:
    """
    Compute a smooth [H, W] float32 saliency map in [0.0, 1.0] without opencv-contrib.
    """
    h, w = image_bgr.shape[:2]
    resized_bgr = cv2.resize(image_bgr, (target_size, target_size), interpolation=cv2.INTER_AREA)

    # 1. Frequency-tuned LAB color contrast saliency
    lab = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_blur = cv2.GaussianBlur(lab, (5, 5), 0)
    mean_lab = np.mean(lab, axis=(0, 1), keepdims=True)
    ft_sal = np.sum((lab_blur - mean_lab) ** 2, axis=2)
    ft_sal = cv2.GaussianBlur(ft_sal.astype(np.float32), (9, 9), 3.0)
    ft_p98 = float(np.percentile(ft_sal, 98.0))
    ft_norm = np.clip(ft_sal / ft_p98, 0.0, 1.0) if ft_p98 > 1e-6 else np.zeros_like(ft_sal)

    # 2. Spectral residual saliency (clamped to avoid sinc-zero log spikes)
    gray = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fft = np.fft.fftshift(np.fft.fft2(gray))
    log_amp = np.log(np.abs(fft) + 1.0).astype(np.float32)
    phase = np.angle(fft)
    sr = np.clip(log_amp - cv2.blur(log_amp, (3, 3)), -2.0, 2.0)
    sr_sal = np.abs(np.fft.ifft2(np.fft.ifftshift(np.exp(sr + 1j * phase)))) ** 2
    sr_sal = cv2.GaussianBlur(sr_sal.astype(np.float32), (9, 9), 3.0)
    sr_p98 = float(np.percentile(sr_sal, 98.0))
    sr_norm = np.clip(sr_sal / sr_p98, 0.0, 1.0) if sr_p98 > 1e-6 else np.zeros_like(sr_sal)

    sal = (0.65 * ft_norm + 0.35 * sr_norm).astype(np.float32)
    s_p98 = float(np.percentile(sal, 98.0))
    if s_p98 <= 1e-6:
        return np.zeros((h, w), dtype=np.float32)

    sal_norm = np.clip(sal / s_p98, 0.0, 1.0).astype(np.float32)
    if (h, w) != (target_size, target_size):
        sal_norm = cv2.resize(sal_norm, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(sal_norm, 0.0, 1.0).astype(np.float32)
