"""Edge-preserving guided filters and structural boundary extraction utilities."""

import cv2
import numpy as np


def _box_mean(arr: np.ndarray, ksize: tuple[int, int]) -> np.ndarray:
    """Fast O(N) box mean filter using OpenCV."""
    return cv2.boxFilter(arr, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)


def guided_filter_gray(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """
    Single-channel Guided Image Filter (He et al., 2010) in O(N) time.

    Args:
        guide: [H, W] float32 guidance image (typically in [0, 1])
        src: [H, W] float32 input image to filter
        radius: Box window radius (window size = 2*radius + 1)
        eps: Regularization epsilon controlling edge preservation

    Returns:
        Filtered [H, W] float32 array
    """
    g = np.asarray(guide, dtype=np.float32)
    p = np.asarray(src, dtype=np.float32)
    ksize = (2 * radius + 1, 2 * radius + 1)

    mean_i = _box_mean(g, ksize)
    mean_p = _box_mean(p, ksize)
    mean_ip = _box_mean(g * p, ksize)
    cov_ip = mean_ip - mean_i * mean_p

    mean_ii = _box_mean(g * g, ksize)
    var_i = np.maximum(mean_ii - mean_i * mean_i, 0.0)

    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = _box_mean(a, ksize)
    mean_b = _box_mean(b, ksize)
    return (mean_a * g + mean_b).astype(np.float32, copy=False)


class GuidedFilterGuide:
    """
    Precomputed 1-channel or 2-channel Joint Guided Filter.

    Precomputes guide statistics once so filtering K one-hot color masks
    in Stage 4 avoids redundant boxFilter calls.
    """

    def __init__(
        self,
        guide1: np.ndarray,
        radius: int,
        eps1: float,
        guide2: np.ndarray | None = None,
        eps2: float | None = None,
    ):
        self.ksize = (2 * radius + 1, 2 * radius + 1)
        self.i1 = np.asarray(guide1, dtype=np.float32)
        self.m1 = _box_mean(self.i1, self.ksize)
        v11 = np.maximum(_box_mean(self.i1 * self.i1, self.ksize) - self.m1 * self.m1, 0.0) + float(eps1)

        if guide2 is None:
            self._two_channel = False
            self._inv_v11 = 1.0 / v11
        else:
            self._two_channel = True
            self.i2 = np.asarray(guide2, dtype=np.float32)
            self.m2 = _box_mean(self.i2, self.ksize)
            e2 = float(eps2 if eps2 is not None else eps1)
            v22 = np.maximum(_box_mean(self.i2 * self.i2, self.ksize) - self.m2 * self.m2, 0.0) + e2
            v12 = _box_mean(self.i1 * self.i2, self.ksize) - self.m1 * self.m2
            det = np.maximum(v11 * v22 - v12 * v12, 1e-12)
            self._inv11 = v22 / det
            self._inv22 = v11 / det
            self._inv12 = -v12 / det

    def filter(self, src: np.ndarray) -> np.ndarray:
        """Filter a [H, W] float32 array using the precomputed guide."""
        p = np.asarray(src, dtype=np.float32)
        mp = _box_mean(p, self.ksize)
        c1 = _box_mean(self.i1 * p, self.ksize) - self.m1 * mp

        if not self._two_channel:
            a = c1 * self._inv_v11
            b = mp - a * self.m1
            return (_box_mean(a, self.ksize) * self.i1 + _box_mean(b, self.ksize)).astype(np.float32, copy=False)

        c2 = _box_mean(self.i2 * p, self.ksize) - self.m2 * mp
        a1 = self._inv11 * c1 + self._inv12 * c2
        a2 = self._inv12 * c1 + self._inv22 * c2
        b = mp - a1 * self.m1 - a2 * self.m2
        return (
            _box_mean(a1, self.ksize) * self.i1
            + _box_mean(a2, self.ksize) * self.i2
            + _box_mean(b, self.ksize)
        ).astype(np.float32, copy=False)


def extract_segmentation_boundaries(seg_mask: np.ndarray) -> np.ndarray:
    """
    Extract 4-connected boundary mask from an integer segmentation map.

    Marks both sides of any adjacent pixel pair with differing segment IDs as 1.0.
    """
    h, w = seg_mask.shape[:2]
    boundaries = np.zeros((h, w), dtype=np.float32)
    if w > 1:
        h_diff = seg_mask[:, :-1] != seg_mask[:, 1:]
        boundaries[:, :-1] = np.where(h_diff, 1.0, boundaries[:, :-1])
        boundaries[:, 1:] = np.where(h_diff, 1.0, boundaries[:, 1:])
    if h > 1:
        v_diff = seg_mask[:-1, :] != seg_mask[1:, :]
        boundaries[:-1, :] = np.where(v_diff, 1.0, boundaries[:-1, :])
        boundaries[1:, :] = np.where(v_diff, 1.0, boundaries[1:, :])
    return boundaries
