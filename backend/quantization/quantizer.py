"""
Color quantization module implementing K-means clustering in LAB color space.
"""

import cv2
import numpy as np
import skimage.color
from kneed import KneeLocator
from sklearn.cluster import KMeans

from ..models import ColorPalette, PerceptionInputs
from ..utils.color import cv_to_std_lab, std_to_cv_lab


class ColorQuantizer:
    """
    Implements color quantization using K-means clustering in perceptually
    accurate LAB color space with automatic k selection.
    """

    def __init__(
        self,
        use_palette_merge: bool = True,
        ciede2000_merge_thresh: float = 10.0,
        use_ciede2000: bool = True,
        chroma_weight: float = 1.25,
        shadow_lift: float = 0.25,
    ):
        """Initialize quantizer with default parameters."""
        self.min_k = 2
        self.max_k = 48
        self.k_cap = 20
        self.max_iterations = 100
        self.monochrome_variance_threshold = 0.0002  # OpenCV LAB a,b std ~3.6/255
        self.monochrome_k = 3
        self.use_palette_merge = use_palette_merge
        self.ciede2000_merge_thresh = ciede2000_merge_thresh
        self.use_ciede2000 = use_ciede2000
        self.chroma_weight = chroma_weight
        self.shadow_lift = shadow_lift
        self.max_fit_pixels = 50_000
        self.last_color_id_matrix: np.ndarray | None = None

    @staticmethod
    def _lift_shadows_std_lab(std_lab: np.ndarray, shadow_lift: float) -> np.ndarray:
        """Apply smooth gamma toe-lift to standard LAB L* channel [0..100] for dark-tone separation."""
        if shadow_lift <= 0.0:
            return std_lab
        out = std_lab.copy()
        t = np.clip(out[:, 0] / 100.0, 0.0, 1.0)
        gamma = 1.0 / (1.0 + 0.8 * float(shadow_lift))
        out[:, 0] = (np.power(t, gamma) * 100.0).astype(np.float32)
        return out

    def _blend_with_albedo(self, lab_image: np.ndarray, albedo: np.ndarray, material_weight: float) -> np.ndarray:
        """Helper to blend LAB pixels with albedo pixels."""
        h, w = lab_image.shape[:2]
        if albedo.shape[:2] != (h, w):
            albedo = cv2.resize(albedo, (w, h), interpolation=cv2.INTER_LINEAR)
        albedo_lab = cv2.cvtColor(albedo, cv2.COLOR_BGR2LAB).astype(np.float32)
        albedo_pixels = albedo_lab.reshape(-1, 3)
        pixels = lab_image.reshape(-1, 3)
        return material_weight * albedo_pixels + (1.0 - material_weight) * pixels

    def _centers_to_palette(self, centers_lab: np.ndarray) -> ColorPalette:
        """Helper to convert LAB centers to ColorPalette object."""
        centers_lab_uint8 = centers_lab.astype(np.uint8).reshape(1, -1, 3)
        centers_bgr = cv2.cvtColor(centers_lab_uint8, cv2.COLOR_LAB2BGR)
        centers_rgb = cv2.cvtColor(centers_bgr, cv2.COLOR_BGR2RGB)
        hex_colors = [f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}" for rgb in centers_rgb[0]]
        return ColorPalette(colors=centers_lab, hex_colors=hex_colors, color_count=len(centers_lab))

    @staticmethod
    def _pack_lab(lab_pixels: np.ndarray) -> np.ndarray:
        """Pack LAB float/uint8 (N, 3) into 1D int32 keys in [0, 255]^3."""
        q = np.clip(np.rint(lab_pixels), 0, 255).astype(np.int32)
        return (q[:, 0] << 16) | (q[:, 1] << 8) | q[:, 2]

    def _assign_pixel_labels(self, fit_pixels: np.ndarray, centers_lab: np.ndarray) -> np.ndarray:
        """
        Assign each pixel to its nearest palette center using a unique-LAB LUT.
        Bit-exact for uint8 LAB images and ~8-10x faster for CIEDE2000.
        """
        packed = self._pack_lab(fit_pixels)
        uniq_packed, inv = np.unique(packed, return_inverse=True)
        uniq_lab = np.column_stack([(uniq_packed >> 16) & 255, (uniq_packed >> 8) & 255, uniq_packed & 255]).astype(
            np.float32
        )

        k_total = centers_lab.shape[0]
        if self.use_ciede2000:
            std_uniq = cv_to_std_lab(uniq_lab)
            std_colors = cv_to_std_lab(centers_lab)
            dists = np.zeros((uniq_lab.shape[0], k_total), dtype=np.float32)
            for ki in range(k_total):
                dists[:, ki] = skimage.color.deltaE_ciede2000(std_uniq, std_colors[[ki]])
        else:
            diffs = uniq_lab[:, np.newaxis, :] - centers_lab[np.newaxis, :, :]
            dists = np.sum(diffs**2, axis=2)

        uniq_labels = np.argmin(dists, axis=1)
        return uniq_labels[inv]

    def _kmeans_lab_with_labels(
        self,
        image: np.ndarray,
        k: int,
        albedo: np.ndarray | None = None,
        material_weight: float = 0.5,
        depth: np.ndarray | None = None,
        depth_priority: float = 0.0,
        detail_mask: np.ndarray | None = None,
        detail_strength: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Perform K-means clustering in LAB color space with optional albedo blending
        and foreground depth weighting.
        Returns (quantized_bgr, centers_lab, labels_1d).
        """
        # Convert BGR to LAB
        lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
        h, w = lab_image.shape[:2]
        pixels = lab_image.reshape(-1, 3)

        if albedo is not None:
            fit_pixels = self._blend_with_albedo(lab_image, albedo, material_weight)
        else:
            fit_pixels = pixels

        # Convert OpenCV LAB to standard CIELAB so L* [0..100] is not 2.55x overweighted vs a*, b*
        std_pixels = cv_to_std_lab(fit_pixels)
        chroma = np.hypot(std_pixels[:, 1], std_pixels[:, 2])

        # Base weight floor keeps dark low-chroma pixels from being starved while boosting accents
        weights = chroma + 15.0

        # Boost foreground weights when depth map is supplied
        if depth is not None and depth_priority > 0.0:
            d = depth.astype(np.float32, copy=False)
            if d.shape[:2] != (h, w):
                d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
            weights = weights * (1.0 + float(depth_priority) * np.clip(d.reshape(-1), 0.0, 1.0))

        # Boost sample weights inside spatial detail_mask so small focal accents get palette slots
        if detail_mask is not None and detail_strength > 0.0:
            dm = detail_mask.astype(np.float32, copy=False)
            if dm.shape[:2] != (h, w):
                dm = cv2.resize(dm, (w, h), interpolation=cv2.INTER_LINEAR)
            weights = weights * (1.0 + 4.0 * float(detail_strength) * np.clip(dm.reshape(-1), 0.0, 1.0))

        # Build clustering feature space with optional non-destructive shadow toe-lift and chroma scaling
        clust_pixels = self._lift_shadows_std_lab(std_pixels, self.shadow_lift).copy()
        cw = float(self.chroma_weight)
        if cw != 1.0:
            clust_pixels[:, 1] *= cw
            clust_pixels[:, 2] *= cw

        # Deterministic subsampling for fast K-means fitting on large images
        if len(fit_pixels) > self.max_fit_pixels:
            rng = np.random.default_rng(42)
            sample_idx = rng.choice(len(fit_pixels), self.max_fit_pixels, replace=False)
            train_clust = clust_pixels[sample_idx]
            train_fit = fit_pixels[sample_idx]
            train_weights = weights[sample_idx]
        else:
            train_clust = clust_pixels
            train_fit = fit_pixels
            train_weights = weights

        # Clamp effective_k to available distinct colors to avoid sklearn ConvergenceWarning
        num_unique = int(len(np.unique(self._pack_lab(train_fit))))
        effective_k = max(1, min(k, len(train_clust), num_unique))
        kmeans = KMeans(
            n_clusters=effective_k,
            init="k-means++",
            max_iter=self.max_iterations,
            n_init=10,
            random_state=42,
        )
        kmeans.fit(train_clust, sample_weight=train_weights)

        # Predict labels for all pixels in clustering space
        labels = kmeans.predict(clust_pixels)

        # Recover true unlifted OpenCV LAB centers from assigned pixels so blacks stay faithful
        counts = np.bincount(labels, minlength=effective_k)
        raw_centers_std = kmeans.cluster_centers_.astype(np.float32).copy()
        if cw != 1.0:
            raw_centers_std[:, 1] /= cw
            raw_centers_std[:, 2] /= cw
        if self.shadow_lift > 0.0:
            inv_gamma = 1.0 + 0.8 * float(self.shadow_lift)
            t_c = np.clip(raw_centers_std[:, 0] / 100.0, 0.0, 1.0)
            raw_centers_std[:, 0] = (np.power(t_c, inv_gamma) * 100.0).astype(np.float32)
        fallback_cv = std_to_cv_lab(raw_centers_std)

        centers = np.empty((effective_k, 3), dtype=np.float32)
        for ci in range(effective_k):
            if counts[ci] > 0:
                centers[ci] = np.mean(fit_pixels[labels == ci], axis=0)
            else:
                centers[ci] = fallback_cv[ci]

        # Create quantized image
        quantized_pixels = centers[labels]
        quantized_lab = quantized_pixels.reshape(h, w, 3).astype(np.uint8)
        quantized_bgr = cv2.cvtColor(quantized_lab, cv2.COLOR_LAB2BGR)

        return quantized_bgr, centers, labels

    def kmeans_lab(
        self,
        image: np.ndarray,
        k: int,
        albedo: np.ndarray | None = None,
        material_weight: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Perform K-means clustering in LAB color space with optional albedo blending.
        """
        quantized_bgr, centers, _ = self._kmeans_lab_with_labels(
            image, k, albedo=albedo, material_weight=material_weight
        )
        return quantized_bgr, centers

    def quantize_with_budget(
        self,
        image: np.ndarray,
        num_colors: int,
        segmentation_mask: np.ndarray,
        background_ids: list[int] | None = None,
        subject_priority: float = 2.0,
        albedo: np.ndarray | None = None,
        material_weight: float = 0.5,
    ) -> tuple[np.ndarray, ColorPalette]:
        """
        Perform quantization with semantic budget allocation.
        """

        if background_ids is None:
            background_ids = [0]

        h, w = image.shape[:2]

        if segmentation_mask.shape[:2] != (h, w):
            segmentation_mask = cv2.resize(segmentation_mask, (w, h), interpolation=cv2.INTER_NEAREST)

        if albedo is not None and albedo.shape[:2] != (h, w):
            albedo = cv2.resize(albedo, (w, h), interpolation=cv2.INTER_LINEAR)

        unique_labels, counts = np.unique(segmentation_mask, return_counts=True)
        total_pixels = h * w
        valid_indices = counts > (total_pixels * 0.005)
        labels = unique_labels[valid_indices]
        areas = counts[valid_indices]

        if len(labels) <= 1:
            fallback_perception = (
                PerceptionInputs(albedo=albedo, material_weight=material_weight) if albedo is not None else None
            )
            return self.quantize(image, num_colors, perception=fallback_perception)

        weights = np.array([1.0 if label in background_ids else subject_priority for label in labels])

        effective_areas = areas * weights
        # Cap active segments to num_colors so allocated budget never exceeds num_colors
        if len(labels) > num_colors:
            top_idx = np.argsort(effective_areas)[::-1][:num_colors]
            labels = labels[top_idx]
            areas = areas[top_idx]
            weights = weights[top_idx]
            effective_areas = effective_areas[top_idx]

        proportions = effective_areas / np.sum(effective_areas)

        k_total = num_colors
        k_allocated = np.maximum(2, np.round(proportions * k_total)).astype(int)

        # Adjust to match k_total exactly
        for _ in range(k_total * 2):
            current_sum = np.sum(k_allocated)
            if current_sum == k_total:
                break

            if current_sum > k_total:
                idx = np.argmax(k_allocated / proportions)
                if k_allocated[idx] > 1:
                    k_allocated[idx] -= 1
                else:
                    reducible = np.where(k_allocated > 1)[0]
                    if len(reducible) == 0:
                        break
                    idx_in_reducible = np.argmax(k_allocated[reducible] / proportions[reducible])
                    k_allocated[reducible[idx_in_reducible]] -= 1
            else:
                idx = np.argmin(k_allocated / proportions)
                k_allocated[idx] += 1

        all_centers = []
        for i, label in enumerate(labels):
            seg_mask = segmentation_mask == label
            seg_pixels_bgr = image[seg_mask].reshape(-1, 1, 3)

            seg_albedo = None
            if albedo is not None:
                seg_albedo = albedo[seg_mask].reshape(-1, 1, 3)

            seg_k = max(1, min(int(k_allocated[i]), len(seg_pixels_bgr)))
            _, seg_centers = self.kmeans_lab(seg_pixels_bgr, seg_k, albedo=seg_albedo, material_weight=material_weight)
            all_centers.append(seg_centers)

        merged_centers_lab = np.vstack(all_centers)

        # Re-quantize the entire image
        lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
        pixels = lab_image.reshape(-1, 3)

        fit_pixels = self._blend_with_albedo(lab_image, albedo, material_weight) if albedo is not None else pixels

        labels_final = self._assign_pixel_labels(fit_pixels, merged_centers_lab)
        self.last_color_id_matrix = (labels_final.reshape(h, w) + 1).astype(np.int32)
        quantized_pixels = merged_centers_lab[labels_final]
        quantized_lab = quantized_pixels.reshape(h, w, 3).astype(np.uint8)
        quantized_image = cv2.cvtColor(quantized_lab, cv2.COLOR_LAB2BGR)

        palette = self._centers_to_palette(merged_centers_lab)

        return quantized_image, palette

    def auto_select_k(self, image: np.ndarray) -> int:
        """
        Automatically select optimal k using KneeLocator algorithm.
        """
        if self.detect_monochrome(image):
            return self.monochrome_k

        lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        pixels = lab_image.reshape(-1, 3).astype(np.float32)

        if len(pixels) > 10000:
            # Deterministic sampling
            rng = np.random.default_rng(42)
            indices = rng.choice(len(pixels), 10000, replace=False)
            pixels = pixels[indices]

        num_unique = int(len(np.unique(self._pack_lab(pixels))))
        upper_k = min(self.k_cap, num_unique)
        if upper_k <= self.min_k:
            return max(self.min_k, upper_k)

        std_pixels = cv_to_std_lab(pixels)
        k_range = range(self.min_k, upper_k + 1)
        inertias = []

        for k in k_range:
            kmeans = KMeans(
                n_clusters=k,
                init="k-means++",
                max_iter=self.max_iterations,
                n_init=3,
                random_state=42,
            )
            kmeans.fit(std_pixels)
            inertias.append(kmeans.inertia_)

        try:
            kneedle = KneeLocator(list(k_range), inertias, curve="convex", direction="decreasing", online=True)
            optimal_k = kneedle.elbow if kneedle.elbow else min(self.min_k + 5, upper_k)
        except Exception:
            optimal_k = (self.min_k + self.max_k) // 2

        return min(optimal_k, self.k_cap)

    def detect_monochrome(self, image: np.ndarray) -> bool:
        """Detect if image is monochrome (variance < 5%)."""
        lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        a_variance = np.var(lab_image[:, :, 1]) / (255**2)
        b_variance = np.var(lab_image[:, :, 2]) / (255**2)
        color_variance = (a_variance + b_variance) / 2
        return bool(color_variance < self.monochrome_variance_threshold)

    def _prepare_input_image(self, image: np.ndarray, perception: PerceptionInputs | None) -> np.ndarray:
        """Blend image toward albedo/median near lineart edges when edge_influence > 0."""
        if perception and perception.lineart is not None and perception.edge_influence > 0:
            blend = perception.edge_influence
            h, w = image.shape[:2]

            if perception.albedo is not None:
                p_albedo = perception.albedo
                if p_albedo.shape[:2] != (h, w):
                    p_albedo = cv2.resize(p_albedo, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                p_albedo = cv2.medianBlur(image, 9)

            lineart = perception.lineart
            if lineart.shape[:2] != (h, w):
                lineart = cv2.resize(lineart, (w, h), interpolation=cv2.INTER_LINEAR)
            weight_map = lineart[..., np.newaxis] * blend
            input_image = image.astype(np.float32) * (1 - weight_map) + p_albedo.astype(np.float32) * weight_map
            return np.clip(input_image, 0, 255).astype(np.uint8)
        return image

    def quantize_to_fixed_palette(
        self,
        image: np.ndarray,
        centers_lab: np.ndarray,
        hex_colors: list[str],
        names: list[str | None] | None = None,
        max_colors: int | None = None,
        perception: PerceptionInputs | None = None,
    ) -> tuple[np.ndarray, ColorPalette]:
        """
        Snap image pixels directly to a fixed physical paint palette via CIEDE2000
        (or squared LAB distance when use_ciede2000=False).
        """
        input_image = self._prepare_input_image(image, perception)
        h, w = input_image.shape[:2]
        albedo = perception.albedo if perception else None
        material_weight = perception.material_weight if perception else 0.5
        detail_mask = perception.detail_mask if (perception is not None and perception.detail_strength > 0.0) else None
        detail_strength = perception.detail_strength if (perception is not None and detail_mask is not None) else 0.0

        lab_image = cv2.cvtColor(input_image, cv2.COLOR_BGR2LAB).astype(np.float32)
        pixels = lab_image.reshape(-1, 3)
        fit_pixels = self._blend_with_albedo(lab_image, albedo, material_weight) if albedo is not None else pixels

        sel_lab = np.asarray(centers_lab, dtype=np.float32)
        sel_hex = list(hex_colors)
        sel_names = list(names) if names is not None else None

        labels = self._assign_pixel_labels(fit_pixels, sel_lab)

        if max_colors is not None and len(sel_lab) > max(self.min_k, max_colors):
            keep_k = max(self.min_k, max_colors)
            if detail_mask is not None and detail_strength > 0.0:
                dm = detail_mask.astype(np.float32, copy=False)
                if dm.shape[:2] != (h, w):
                    dm = cv2.resize(dm, (w, h), interpolation=cv2.INTER_LINEAR)
                pix_weights = 1.0 + 4.0 * float(detail_strength) * np.clip(dm.reshape(-1), 0.0, 1.0)
                scores = np.bincount(labels, weights=pix_weights, minlength=len(sel_lab))
            else:
                scores = np.bincount(labels, minlength=len(sel_lab)).astype(np.float64)

            nonzero = np.flatnonzero(scores > 0)
            if len(nonzero) > keep_k:
                top_order = nonzero[np.argsort(scores[nonzero])[::-1][:keep_k]]
                keep_idx = sorted(int(i) for i in top_order)
                sel_lab = sel_lab[keep_idx]
                sel_hex = [sel_hex[i] for i in keep_idx]
                if sel_names is not None:
                    sel_names = [sel_names[i] for i in keep_idx]
                labels = self._assign_pixel_labels(fit_pixels, sel_lab)

        bgr_lut = np.array(
            [[int(hx[5:7], 16), int(hx[3:5], 16), int(hx[1:3], 16)] for hx in sel_hex],
            dtype=np.uint8,
        )
        quantized_image = bgr_lut[labels].reshape(h, w, 3)
        self.last_color_id_matrix = (labels.reshape(h, w) + 1).astype(np.int32)
        palette = ColorPalette(
            colors=sel_lab,
            hex_colors=sel_hex,
            color_count=len(sel_hex),
            names=sel_names,
        )
        return quantized_image, palette

    def quantize(
        self,
        image: np.ndarray,
        num_colors: int | None = None,
        perception: PerceptionInputs | None = None,
    ) -> tuple[np.ndarray, ColorPalette]:
        """
        Complete quantization pipeline with optional perception-stack inputs.
        """
        input_image = self._prepare_input_image(image, perception)

        if num_colors is not None:
            k = max(self.min_k, num_colors)
        else:
            k = self.auto_select_k(input_image)

        seg_mask = perception.segmentation_mask if perception else None

        if seg_mask is not None and k >= 4:
            return self.quantize_with_budget(
                input_image,
                k,
                seg_mask,
                background_ids=perception.background_ids if perception else [0],
                subject_priority=perception.subject_priority if perception else 2.0,
                albedo=perception.albedo if perception else None,
                material_weight=perception.material_weight if perception else 0.5,
            )

        albedo = perception.albedo if perception else None
        material_weight = perception.material_weight if perception else 0.5
        depth = perception.depth if (perception and perception.depth_strength > 0.0) else None
        depth_priority = (
            max(0.0, perception.subject_priority - 1.0) * 0.5 * perception.depth_strength
            if (perception is not None and depth is not None)
            else 0.0
        )
        detail_mask = perception.detail_mask if (perception is not None and perception.detail_strength > 0.0) else None
        detail_strength = perception.detail_strength if (perception is not None and detail_mask is not None) else 0.0

        k_fit = min(k + max(2, k // 4), self.max_k) if (self.use_palette_merge and k >= 6) else k
        quantized_image, centers_lab, labels = self._kmeans_lab_with_labels(
            input_image,
            k_fit,
            albedo=albedo,
            material_weight=material_weight,
            depth=depth,
            depth_priority=depth_priority,
            detail_mask=detail_mask,
            detail_strength=detail_strength,
        )

        # Perceptual palette merge: merge pairs closer than scaled ciede2000_merge_thresh
        merged = False
        if self.use_palette_merge and len(centers_lab) > self.min_k:
            current_thresh = self.ciede2000_merge_thresh * min(1.0, (16.0 / float(k)) ** 0.5)
            n_init_c = len(centers_lab)
            counts_c = np.bincount(labels, minlength=n_init_c).astype(np.float64)
            cluster_imp: np.ndarray | None = None
            if detail_mask is not None and detail_strength > 0.0:
                h_in, w_in = input_image.shape[:2]
                dm = detail_mask.astype(np.float32, copy=False)
                if dm.shape[:2] != (h_in, w_in):
                    dm = cv2.resize(dm, (w_in, h_in), interpolation=cv2.INTER_LINEAR)
                dm_flat = np.clip(dm.reshape(-1), 0.0, 1.0)
                imp_sums = np.bincount(labels, weights=dm_flat, minlength=n_init_c).astype(np.float32)
                cluster_imp = np.where(counts_c > 0, imp_sums / np.maximum(counts_c, 1.0), 0.0)

            while len(centers_lab) > self.min_k:
                std_centers = cv_to_std_lab(centers_lab)
                n = len(std_centers)

                dists = skimage.color.deltaE_ciede2000(std_centers[:, np.newaxis, :], std_centers[np.newaxis, :, :])
                idx = np.tril_indices(n)
                dists[idx] = np.inf

                if cluster_imp is not None:
                    pair_imp = np.maximum(cluster_imp[:, np.newaxis], cluster_imp[np.newaxis, :])
                    pair_thresh = current_thresh * (1.0 - 0.55 * detail_strength * pair_imp)
                    dists = np.where(dists <= pair_thresh, dists, np.inf)

                min_idx = int(np.argmin(dists))
                i, j = divmod(min_idx, n)
                best_dist = float(dists[i, j])

                if best_dist > current_thresh or not np.isfinite(best_dist):
                    break

                w_i, w_j = float(counts_c[i]), float(counts_c[j])
                w_tot = w_i + w_j
                if w_tot > 0.0:
                    new_center = ((centers_lab[i] * w_i + centers_lab[j] * w_j) / w_tot).astype(np.float32)
                else:
                    new_center = np.mean(centers_lab[[i, j]], axis=0)
                mask = np.ones(n, dtype=bool)
                mask[[i, j]] = False
                centers_lab = np.vstack([centers_lab[mask], new_center[np.newaxis, :]])
                counts_c = np.append(counts_c[mask], w_tot)
                if cluster_imp is not None:
                    new_imp = max(float(cluster_imp[i]), float(cluster_imp[j]))
                    cluster_imp = np.append(cluster_imp[mask], new_imp)
                merged = True

            # If over-clustering left more than k distinct colors, merge closest CIEDE2000 pairs down to k
            while len(centers_lab) > k:
                std_centers = cv_to_std_lab(centers_lab)
                n = len(std_centers)
                dists = skimage.color.deltaE_ciede2000(std_centers[:, np.newaxis, :], std_centers[np.newaxis, :, :])
                dists[np.tril_indices(n)] = np.inf
                min_idx = int(np.argmin(dists))
                i, j = divmod(min_idx, n)
                w_i, w_j = float(counts_c[i]), float(counts_c[j])
                w_tot = w_i + w_j
                if w_tot > 0.0:
                    new_center = ((centers_lab[i] * w_i + centers_lab[j] * w_j) / w_tot).astype(np.float32)
                else:
                    new_center = np.mean(centers_lab[[i, j]], axis=0)
                mask = np.ones(n, dtype=bool)
                mask[[i, j]] = False
                centers_lab = np.vstack([centers_lab[mask], new_center[np.newaxis, :]])
                counts_c = np.append(counts_c[mask], w_tot)
                merged = True

        h, w = input_image.shape[:2]
        # Re-assign pixels if palette changed or CIEDE2000 assignment is enabled
        if merged or self.use_ciede2000:
            lab_image = cv2.cvtColor(input_image, cv2.COLOR_BGR2LAB).astype(np.float32)
            pixels = lab_image.reshape(-1, 3)
            fit_pixels = self._blend_with_albedo(lab_image, albedo, material_weight) if albedo is not None else pixels

            labels = self._assign_pixel_labels(fit_pixels, centers_lab)
            quantized_lab = centers_lab[labels].reshape(h, w, 3).astype(np.uint8)
            quantized_image = cv2.cvtColor(quantized_lab, cv2.COLOR_LAB2BGR)

        self.last_color_id_matrix = (labels.reshape(h, w) + 1).astype(np.int32)
        palette = self._centers_to_palette(centers_lab)
        return quantized_image, palette
