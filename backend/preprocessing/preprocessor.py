"""
Image preprocessing module implementing bilateral filtering and histogram equalization.
"""

import cv2
import numpy as np

from ..utils.filters import guided_filter_gray
from .depth import extract_depth_edges


class Preprocessor:
    """
    Implements image preprocessing operations including edge-preserving blur
    and contrast enhancement.
    """

    def __init__(self):
        """Initialize preprocessor with default parameters."""
        # Median + Bilateral filter parameters - strengthened for PBN
        self.median_ksize = 3
        self.bilateral_d = 15
        self.bilateral_sigma_color = 100
        self.bilateral_sigma_space = 100

        # CLAHE parameters
        self.clahe_clip_limit = 2.0
        self.clahe_tile_grid_size = (8, 8)

    def bilateral_filter(self, image: np.ndarray, use_median: bool = True) -> np.ndarray:
        """
        Apply rank-order speckle removal followed by edge-preserving bilateral filter.

        Args:
            image: Input image (BGR or RGB format)
            use_median: Whether to apply rank-order median pre-filtering

        Returns:
            Filtered image with preserved edges
        """
        if use_median:
            min_dim = min(image.shape[:2])
            if min_dim >= self.median_ksize:
                denoised = cv2.medianBlur(image, self.median_ksize)
            elif min_dim >= 3:
                denoised = cv2.medianBlur(image, 3)
            else:
                denoised = image
        else:
            denoised = image
        return cv2.bilateralFilter(
            denoised,
            d=self.bilateral_d,
            sigmaColor=self.bilateral_sigma_color,
            sigmaSpace=self.bilateral_sigma_space,
        )

    def histogram_equalization(self, image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).

        Args:
            image: Input image (BGR or RGB format)

        Returns:
            Image with enhanced contrast
        """
        # Convert to LAB color space for better results
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=self.clahe_clip_limit, tileGridSize=self.clahe_tile_grid_size)
        l_channel_equalized = clahe.apply(l_channel)

        # Merge channels back
        lab_equalized = cv2.merge([l_channel_equalized, a_channel, b_channel])

        # Convert back to BGR
        return cv2.cvtColor(lab_equalized, cv2.COLOR_LAB2BGR)

    @staticmethod
    def estimate_flatness(image: np.ndarray) -> float:
        """
        Estimate how flat / pre-stylized an image is in [0.0, 1.0].
        Measures 4x4 tile-median interior 5x5 LAB std (excluding step edges) at <= 1024 px.
        Flat illustrations / AI gouache score ~0.62+; photos score ~0.0-0.45.
        """
        h, w = image.shape[:2]
        max_dim = max(h, w)
        if max_dim > 1024:
            scale = 1024.0 / max_dim
            new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
            im = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
        else:
            im = image
        if im.shape[0] < 5 or im.shape[1] < 5:
            return 1.0

        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
        dx = np.max(np.abs(lab[:, 1:] - lab[:, :-1]), axis=2)
        dy = np.max(np.abs(lab[1:, :] - lab[:-1, :]), axis=2)
        d_max = np.maximum(dx[:-1, :], dy[:, :-1])
        edge = (d_max >= 12.0).astype(np.uint8)
        interior = cv2.dilate(edge, np.ones((3, 3), np.uint8)) == 0

        stds = []
        for c in range(3):
            ch = lab[:-1, :-1, c]
            m1 = cv2.boxFilter(ch, cv2.CV_32F, (5, 5))
            m2 = cv2.boxFilter(ch * ch, cv2.CV_32F, (5, 5))
            stds.append(np.sqrt(np.maximum(0.0, m2 - m1 * m1)))
        max_std5 = np.maximum(stds[0], np.maximum(stds[1], stds[2]))

        gh, gw = max_std5.shape
        if gh < 64 or gw < 64:
            return float(np.mean(max_std5[interior] < 1.2)) if np.any(interior) else 0.0

        tile_scores: list[float] = []
        for r in range(4):
            for c in range(4):
                sub_int = interior[r * gh // 4 : (r + 1) * gh // 4, c * gw // 4 : (c + 1) * gw // 4]
                sub_std = max_std5[r * gh // 4 : (r + 1) * gh // 4, c * gw // 4 : (c + 1) * gw // 4]
                if int(np.sum(sub_int)) >= 25:
                    tile_scores.append(float(np.mean(sub_std[sub_int] < 1.2)))
        if not tile_scores:
            return 0.0
        return float(np.median(tile_scores)) if len(tile_scores) >= 4 else float(np.mean(tile_scores))

    def preprocess(
        self,
        image: np.ndarray,
        use_clahe: bool = False,
        depth: np.ndarray | None = None,
        depth_strength: float = 0.0,
        detail_mask: np.ndarray | None = None,
        detail_strength: float = 0.0,
        auto_preprocess: bool = False,
        use_bilateral: bool = True,
        preserve_edges: bool = False,
    ) -> np.ndarray:
        """
        Complete preprocessing pipeline.

        Args:
            image: Input image
            use_clahe: Whether to apply contrast enhancement (usually bad for PBN)
            depth: Optional [H, W] float32 depth map in [0, 1]
            depth_strength: Strength of depth-guided silhouette preservation [0, 1]
            detail_mask: Optional [H, W] float32 spatial detail mask in [0, 1]
            detail_strength: Strength of detail_mask blur attenuation [0, 1]
            auto_preprocess: Automatically adapt bilateral blur strength to image flatness

        Returns:
            Preprocessed image (BGR format)
        """
        if not use_bilateral:
            filtered = image.copy()
            if use_clahe:
                filtered = self.histogram_equalization(filtered)
            return filtered

        # Apply bilateral filter (optionally adapted to image flatness)
        if auto_preprocess:
            flatness = self.estimate_flatness(image)
            if flatness >= 0.60:
                filtered = cv2.bilateralFilter(image, d=5, sigmaColor=25, sigmaSpace=25)
            elif flatness >= 0.42:
                filtered = cv2.bilateralFilter(image, d=9, sigmaColor=55, sigmaSpace=55)
            else:
                filtered = self.bilateral_filter(image, use_median=not preserve_edges)
        else:
            filtered = self.bilateral_filter(image, use_median=not preserve_edges)

        h, w = image.shape[:2]
        d_resized: np.ndarray | None = None
        if depth is not None and depth_strength > 0.0:
            d_resized = depth.astype(np.float32, copy=False)
            if d_resized.shape[:2] != (h, w):
                d_resized = cv2.resize(d_resized, (w, h), interpolation=cv2.INTER_LINEAR)

        dm_resized: np.ndarray | None = None
        if detail_mask is not None and detail_strength > 0.0:
            dm_resized = detail_mask.astype(np.float32, copy=False)
            if dm_resized.shape[:2] != (h, w):
                dm_resized = cv2.resize(dm_resized, (w, h), interpolation=cv2.INTER_LINEAR)

        # Strengthen smoothing on far/low-detail background before silhouette and focal sharpening
        bg_weight: np.ndarray | None = None
        if d_resized is not None:
            bg_weight = np.clip((1.0 - d_resized) * float(depth_strength) * 0.75, 0.0, 0.75)
        if dm_resized is not None:
            dm_bg = np.clip((1.0 - dm_resized) * float(detail_strength) * 0.5, 0.0, 0.5)
            bg_weight = dm_bg if bg_weight is None else np.maximum(bg_weight, dm_bg)
        if bg_weight is not None and float(np.max(bg_weight)) > 0.1:
            strong = cv2.bilateralFilter(filtered, d=15, sigmaColor=120, sigmaSpace=120)
            bg_alpha = bg_weight[..., np.newaxis]
            filtered = np.clip(
                filtered.astype(np.float32) * (1.0 - bg_alpha) + strong.astype(np.float32) * bg_alpha,
                0.0,
                255.0,
            ).astype(np.uint8)

        # Depth-guided silhouette sharpening: only within a band around depth jumps,
        # replace bilateral-smeared pixels with depth-guided filtering of the original
        # so foreground and background colors never bleed across occlusion silhouettes.
        if d_resized is not None:
            depth_edges = extract_depth_edges(d_resized)
            if float(np.max(depth_edges)) > 1e-4:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                dilated = cv2.dilate(depth_edges, kernel, iterations=1)
                band = cv2.GaussianBlur(dilated, (7, 7), 1.5)
                alpha = np.clip(band * float(depth_strength), 0.0, 1.0)[..., np.newaxis]

                img_f = image.astype(np.float32)
                dg_channels = [guided_filter_gray(d_resized, img_f[:, :, c], radius=6, eps=1e-4) for c in range(3)]
                dg = np.stack(dg_channels, axis=2)
                filtered = np.clip(filtered.astype(np.float32) * (1.0 - alpha) + dg * alpha, 0.0, 255.0).astype(
                    np.uint8
                )

        # Attenuate bilateral blur inside high-priority detail_mask so small features stay sharp
        if dm_resized is not None:
            alpha = np.clip(dm_resized * float(detail_strength) * 0.85, 0.0, 0.85)[..., np.newaxis]
            filtered = np.clip(
                filtered.astype(np.float32) * (1.0 - alpha) + image.astype(np.float32) * alpha, 0.0, 255.0
            ).astype(np.uint8)

        # Apply histogram equalization only if requested
        if use_clahe:
            filtered = self.histogram_equalization(filtered)

        return filtered
