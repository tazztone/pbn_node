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
        # Bilateral filter parameters - strengthened for PBN
        self.bilateral_d = 15
        self.bilateral_sigma_color = 100
        self.bilateral_sigma_space = 100

        # CLAHE parameters
        self.clahe_clip_limit = 2.0
        self.clahe_tile_grid_size = (8, 8)

    def bilateral_filter(self, image: np.ndarray) -> np.ndarray:
        """
        Apply edge-preserving bilateral filter.

        Args:
            image: Input image (BGR or RGB format)

        Returns:
            Filtered image with preserved edges
        """
        return cv2.bilateralFilter(
            image,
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
        Flat illustrations / AI gouache score ~0.7+; raw photos score ~0.1-0.4.
        """
        h, w = image.shape[:2]
        max_dim = max(h, w)
        if max_dim > 512:
            scale = 512.0 / max_dim
            small = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        else:
            small = image

        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        max_grad = np.zeros(lab.shape[:2], dtype=np.float32)
        for c in range(3):
            gx = cv2.Sobel(lab[:, :, c], cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(lab[:, :, c], cv2.CV_32F, 0, 1, ksize=3)
            mag = np.sqrt(gx * gx + gy * gy)
            max_grad = np.maximum(max_grad, mag)
        return float(np.mean(max_grad < 12.0))

    def preprocess(
        self,
        image: np.ndarray,
        use_clahe: bool = False,
        depth: np.ndarray | None = None,
        depth_strength: float = 0.0,
        detail_mask: np.ndarray | None = None,
        detail_strength: float = 0.0,
        auto_preprocess: bool = False,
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
        # Apply bilateral filter (optionally adapted to image flatness)
        if auto_preprocess:
            flatness = self.estimate_flatness(image)
            if flatness >= 0.72:
                filtered = cv2.bilateralFilter(image, d=5, sigmaColor=25, sigmaSpace=25)
            elif flatness >= 0.50:
                filtered = cv2.bilateralFilter(image, d=9, sigmaColor=55, sigmaSpace=55)
            else:
                filtered = self.bilateral_filter(image)
        else:
            filtered = self.bilateral_filter(image)

        # Depth-guided silhouette sharpening: only within a band around depth jumps,
        # replace bilateral-smeared pixels with depth-guided filtering of the original
        # so foreground and background colors never bleed across occlusion silhouettes.
        if depth is not None and depth_strength > 0.0:
            h, w = image.shape[:2]
            d = depth.astype(np.float32, copy=False)
            if d.shape[:2] != (h, w):
                d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
            depth_edges = extract_depth_edges(d)
            if float(np.max(depth_edges)) > 1e-4:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                dilated = cv2.dilate(depth_edges, kernel, iterations=1)
                band = cv2.GaussianBlur(dilated, (7, 7), 1.5)
                alpha = np.clip(band * float(depth_strength), 0.0, 1.0)[..., np.newaxis]

                img_f = image.astype(np.float32)
                dg_channels = [guided_filter_gray(d, img_f[:, :, c], radius=6, eps=1e-4) for c in range(3)]
                dg = np.stack(dg_channels, axis=2)
                filtered = np.clip(filtered.astype(np.float32) * (1.0 - alpha) + dg * alpha, 0.0, 255.0).astype(
                    np.uint8
                )

        # Attenuate bilateral blur inside high-priority detail_mask so small features stay sharp
        if detail_mask is not None and detail_strength > 0.0:
            h, w = image.shape[:2]
            dm = detail_mask.astype(np.float32, copy=False)
            if dm.shape[:2] != (h, w):
                dm = cv2.resize(dm, (w, h), interpolation=cv2.INTER_LINEAR)
            alpha = np.clip(dm * float(detail_strength) * 0.85, 0.0, 0.85)[..., np.newaxis]
            filtered = np.clip(
                filtered.astype(np.float32) * (1.0 - alpha) + image.astype(np.float32) * alpha, 0.0, 255.0
            ).astype(np.uint8)

        # Apply histogram equalization only if requested
        if use_clahe:
            filtered = self.histogram_equalization(filtered)

        return filtered
