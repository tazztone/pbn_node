"""
Region segmentation module implementing direct color segmentation and shared border segmentation.
"""

import heapq
import math

import cv2
import networkx as nx
import numpy as np
from scipy import ndimage
from shapely.geometry import LineString, Polygon
from skimage.color import deltaE_ciede2000

from ..models import RegionData
from ..preprocessing.depth import extract_depth_edges
from ..utils.color import cv_to_std_lab
from ..utils.filters import GuidedFilterGuide


class RegionSegmenter:
    """
    Implements region segmentation using watershed transform and the novel
    Shared Border Segmentation algorithm to eliminate gaps between regions.
    """

    def __init__(
        self,
        use_ciede2000: bool = True,
        use_thin_cleanup: bool = True,
        min_region_width: int = 5,
        edge_weight_map: np.ndarray | None = None,
        lineart_strength: float = 0.0,
        smoothing_kernel_size: int = 9,
        min_region_size: int | None = None,
        guide_map: np.ndarray | None = None,
        segmentation_mask: np.ndarray | None = None,
        depth_map: np.ndarray | None = None,
        depth_strength: float = 0.0,
        detail_mask: np.ndarray | None = None,
        detail_strength: float = 0.0,
        max_regions: int | None = None,
        contrast_merge_thresh: float = 0.0,
    ):
        """
        Initialize segmenter with configuration options.

        Args:
            lineart_strength: How much to trust the edge map [0, 1]
        """
        self.min_distance = 10  # Minimum distance for peak detection
        self.use_ciede2000 = use_ciede2000
        self.use_thin_cleanup = use_thin_cleanup
        self.min_region_width = min_region_width
        self.edge_weight_map = edge_weight_map
        self.lineart_strength = lineart_strength
        self.smoothing_kernel_size = smoothing_kernel_size
        self.min_region_size = min_region_size
        self.guide_map = guide_map
        self.segmentation_mask = segmentation_mask
        self.depth_map = depth_map
        self.depth_strength = depth_strength
        self.detail_mask = detail_mask
        self.detail_strength = detail_strength
        self.max_regions = max_regions
        self.contrast_merge_thresh = contrast_merge_thresh

    def _compute_color_distance_matrix(self, colors: np.ndarray) -> np.ndarray:
        """Precompute (K+1, K+1) pairwise color distance matrix for 1-indexed color IDs."""
        k = len(colors)
        dist_mat = np.zeros((k + 1, k + 1), dtype=np.float32)
        if k <= 1:
            return dist_mat
        if self.use_ciede2000:
            std = cv_to_std_lab(colors.astype(np.float32))
            d = deltaE_ciede2000(std[:, np.newaxis, :], std[np.newaxis, :, :]).astype(np.float32)
        else:
            c = colors.astype(np.float32)
            diff = c[:, np.newaxis, :] - c[np.newaxis, :, :]
            d = np.sqrt(np.sum(diff**2, axis=2)).astype(np.float32)
        dist_mat[1:, 1:] = d
        return dist_mat

    def _thin_region_cleanup(
        self, mat: np.ndarray, min_width: int, color_dist_matrix: np.ndarray | None = None
    ) -> np.ndarray:
        """
        Horizontal and vertical scanline pass to merge ribbon regions
        below min_width with their perceptually closest neighbor.
        """
        h, w = mat.shape
        cleaned = mat.copy()
        veto_threshold = max(0.1, 0.8 - (self.lineart_strength * 0.7))
        n_c = color_dist_matrix.shape[0] if color_dist_matrix is not None else 0

        # Horizontal scanline
        if w > 1:
            for y in range(h):
                row = cleaned[y, :]
                changes = np.flatnonzero(row[1:] != row[:-1])
                if changes.size == 0:
                    continue
                starts = np.empty(changes.size + 1, dtype=np.intp)
                ends = np.empty(changes.size + 1, dtype=np.intp)
                starts[0] = 0
                starts[1:] = changes + 1
                ends[:-1] = changes
                ends[-1] = w - 1

                for start, end in zip(starts, ends, strict=True):
                    run_len = end - start + 1
                    if run_len < min_width:
                        if self.detail_mask is not None and self.detail_strength > 0.0:
                            imp = float(np.mean(self.detail_mask[y, start : end + 1])) * self.detail_strength
                            eff_min_w = max(2, int(round(min_width * (1.0 - 0.65 * imp))))
                            if run_len >= eff_min_w:
                                continue
                        if self.edge_weight_map is not None:
                            if np.max(self.edge_weight_map[y, start : end + 1]) > veto_threshold:
                                continue
                        if self.contrast_merge_thresh > 0.0 and run_len >= 2 and color_dist_matrix is not None:
                            c_run = int(row[start])
                            de_cands: list[float] = []
                            if start > 0:
                                c_l = int(row[start - 1])
                                if 0 <= c_run < n_c and 0 <= c_l < n_c:
                                    de_cands.append(float(color_dist_matrix[c_run, c_l]))
                            if end < w - 1:
                                c_r = int(row[end + 1])
                                if 0 <= c_run < n_c and 0 <= c_r < n_c:
                                    de_cands.append(float(color_dist_matrix[c_run, c_r]))
                            if de_cands and min(de_cands) >= self.contrast_merge_thresh:
                                continue
                        if start > 0 and end < w - 1 and color_dist_matrix is not None:
                            c_run = int(row[start])
                            c_l = int(row[start - 1])
                            c_r = int(row[end + 1])
                            cost_l = (
                                float(color_dist_matrix[c_run, c_l]) if (0 <= c_run < n_c and 0 <= c_l < n_c) else 0.0
                            )
                            cost_r = (
                                float(color_dist_matrix[c_run, c_r]) if (0 <= c_run < n_c and 0 <= c_r < n_c) else 0.0
                            )
                            if self.edge_weight_map is not None:
                                cost_l += 40.0 * float(self.edge_weight_map[y, start - 1])
                                cost_r += 40.0 * float(self.edge_weight_map[y, end + 1])
                            row[start : end + 1] = c_l if cost_l <= cost_r else c_r
                        elif start > 0:
                            row[start : end + 1] = row[start - 1]
                        elif end < w - 1:
                            row[start : end + 1] = row[end + 1]

        # Vertical scanline
        if h > 1:
            for x in range(w):
                col = cleaned[:, x]
                changes = np.flatnonzero(col[1:] != col[:-1])
                if changes.size == 0:
                    continue
                starts = np.empty(changes.size + 1, dtype=np.intp)
                ends = np.empty(changes.size + 1, dtype=np.intp)
                starts[0] = 0
                starts[1:] = changes + 1
                ends[:-1] = changes
                ends[-1] = h - 1

                for start, end in zip(starts, ends, strict=True):
                    run_len = end - start + 1
                    if run_len < min_width:
                        if self.detail_mask is not None and self.detail_strength > 0.0:
                            imp = float(np.mean(self.detail_mask[start : end + 1, x])) * self.detail_strength
                            eff_min_w = max(2, int(round(min_width * (1.0 - 0.65 * imp))))
                            if run_len >= eff_min_w:
                                continue
                        if self.edge_weight_map is not None:
                            if np.max(self.edge_weight_map[start : end + 1, x]) > veto_threshold:
                                continue
                        if self.contrast_merge_thresh > 0.0 and run_len >= 2 and color_dist_matrix is not None:
                            c_run = int(col[start])
                            de_cands_v: list[float] = []
                            if start > 0:
                                c_t = int(col[start - 1])
                                if 0 <= c_run < n_c and 0 <= c_t < n_c:
                                    de_cands_v.append(float(color_dist_matrix[c_run, c_t]))
                            if end < h - 1:
                                c_b = int(col[end + 1])
                                if 0 <= c_run < n_c and 0 <= c_b < n_c:
                                    de_cands_v.append(float(color_dist_matrix[c_run, c_b]))
                            if de_cands_v and min(de_cands_v) >= self.contrast_merge_thresh:
                                continue
                        if start > 0 and end < h - 1 and color_dist_matrix is not None:
                            c_run = int(col[start])
                            c_t = int(col[start - 1])
                            c_b = int(col[end + 1])
                            cost_t = (
                                float(color_dist_matrix[c_run, c_t]) if (0 <= c_run < n_c and 0 <= c_t < n_c) else 0.0
                            )
                            cost_b = (
                                float(color_dist_matrix[c_run, c_b]) if (0 <= c_run < n_c and 0 <= c_b < n_c) else 0.0
                            )
                            if self.edge_weight_map is not None:
                                cost_t += 40.0 * float(self.edge_weight_map[start - 1, x])
                                cost_b += 40.0 * float(self.edge_weight_map[end + 1, x])
                            col[start : end + 1] = c_t if cost_t <= cost_b else c_b
                        elif start > 0:
                            col[start : end + 1] = col[start - 1]
                        elif end < h - 1:
                            col[start : end + 1] = col[end + 1]

        if min_width >= 3:
            cleaned = self._thin_diagonal_cleanup(cleaned, min_width, color_dist_matrix=color_dist_matrix)

        return cleaned

    def _thin_diagonal_cleanup(
        self, mat: np.ndarray, min_width: int, color_dist_matrix: np.ndarray | None = None
    ) -> np.ndarray:
        """
        Distance-transform pass to merge thin diagonal/curved components whose
        inscribed width is below min_width (complementing H/V scanlines).
        """
        h, w = mat.shape
        if h < 3 or w < 3:
            return mat

        cleaned = mat.copy()
        veto_threshold = max(0.1, 0.8 - (self.lineart_strength * 0.7))
        n_c = color_dist_matrix.shape[0] if color_dist_matrix is not None else 0
        max_comp_area = (h * w) // 4
        cross_kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)

        for color_id in np.unique(cleaned):
            cid = int(color_id)
            if cid <= 0:
                continue
            color_mask = (cleaned == cid).astype(np.uint8)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(color_mask, connectivity=4)
            if num_labels <= 1:
                continue

            for comp_id in range(1, num_labels):
                area = int(stats[comp_id, cv2.CC_STAT_AREA])
                if area == 0 or area > max_comp_area:
                    continue

                x0 = int(stats[comp_id, cv2.CC_STAT_LEFT])
                y0 = int(stats[comp_id, cv2.CC_STAT_TOP])
                bw = int(stats[comp_id, cv2.CC_STAT_WIDTH])
                bh = int(stats[comp_id, cv2.CC_STAT_HEIGHT])

                comp_local = (labels[y0 : y0 + bh, x0 : x0 + bw] == comp_id).astype(np.uint8)
                padded = np.zeros((bh + 2, bw + 2), dtype=np.uint8)
                padded[1:-1, 1:-1] = comp_local
                dt = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
                max_r = float(dt.max())
                est_width = 2.0 * max_r - 1.0

                eff_min_w = float(min_width)
                if self.detail_mask is not None and self.detail_strength > 0.0:
                    sub_dm = self.detail_mask[y0 : y0 + bh, x0 : x0 + bw]
                    imp = float(np.mean(sub_dm[comp_local > 0])) * self.detail_strength
                    eff_min_w = float(max(2, int(round(min_width * (1.0 - 0.65 * imp)))))

                if est_width >= eff_min_w:
                    continue

                if self.edge_weight_map is not None:
                    sub_edge = self.edge_weight_map[y0 : y0 + bh, x0 : x0 + bw]
                    if float(np.max(sub_edge[comp_local > 0])) > veto_threshold:
                        continue

                # Find 4-connected exterior neighbors inside an image-clamped 1px-padded bbox
                px0 = max(0, x0 - 1)
                py0 = max(0, y0 - 1)
                px1 = min(w, x0 + bw + 1)
                py1 = min(h, y0 + bh + 1)
                sub_comp = (labels[py0:py1, px0:px1] == comp_id).astype(np.uint8)
                ring = (cv2.dilate(sub_comp, cross_kernel, iterations=1) > 0) & (sub_comp == 0)
                if not np.any(ring):
                    continue

                sub_colors = cleaned[py0:py1, px0:px1]
                ring_mask = ring & (sub_colors != cid) & (sub_colors > 0)
                if not np.any(ring_mask):
                    continue

                if self.segmentation_mask is not None:
                    sub_seg = self.segmentation_mask[py0:py1, px0:px1]
                    comp_segs, seg_cnts = np.unique(sub_seg[sub_comp > 0], return_counts=True)
                    if comp_segs.size > 0:
                        maj_seg = comp_segs[int(np.argmax(seg_cnts))]
                        same_seg_ring = ring_mask & (sub_seg == maj_seg)
                        if np.any(same_seg_ring):
                            ring_mask = same_seg_ring

                nb_colors = sub_colors[ring_mask]
                uniq_nb, nb_cnts = np.unique(nb_colors, return_counts=True)
                if uniq_nb.size == 0:
                    continue

                sub_edge_pad = self.edge_weight_map[py0:py1, px0:px1] if self.edge_weight_map is not None else None
                best_nb = int(uniq_nb[0])
                best_cost = float("inf")
                best_d_col = 0.0
                best_cnt = -1
                for nb_val, cnt in zip(uniq_nb.tolist(), nb_cnts.tolist(), strict=True):
                    c_nb = int(nb_val)
                    d_col = (
                        float(color_dist_matrix[cid, c_nb])
                        if (color_dist_matrix is not None and 0 <= cid < n_c and 0 <= c_nb < n_c)
                        else 0.0
                    )
                    edge_pen = (
                        40.0 * float(np.mean(sub_edge_pad[ring_mask & (sub_colors == c_nb)]))
                        if sub_edge_pad is not None
                        else 0.0
                    )
                    cost = d_col + edge_pen
                    if cost < best_cost or (cost == best_cost and cnt > best_cnt):
                        best_cost = cost
                        best_d_col = d_col
                        best_nb = c_nb
                        best_cnt = int(cnt)

                hard_floor = max(6, min(36, (self.min_region_size or 80) // 5))
                if self.contrast_merge_thresh > 0.0 and area >= hard_floor and best_d_col >= self.contrast_merge_thresh:
                    continue

                cleaned[y0 : y0 + bh, x0 : x0 + bw][comp_local > 0] = best_nb

        return cleaned

    def _create_color_id_matrix(self, quantized: np.ndarray, colors: np.ndarray) -> np.ndarray:
        """
        Convert quantized BGR image to color ID matrix.
        """
        h, w = quantized.shape[:2]

        # Convert quantized image to LAB for distance calculation
        quantized_lab = cv2.cvtColor(quantized, cv2.COLOR_BGR2LAB).astype(np.float32)

        # Vectorized distance calculation
        # Reshape image to (H*W, 3)
        pixels = quantized_lab.reshape(-1, 3)
        if self.use_ciede2000:
            std_pixels = cv_to_std_lab(pixels)
            std_colors = cv_to_std_lab(colors)

            # (H*W, 3) and (K, 3) -> we need dists (H*W, K)
            k_total = colors.shape[0]
            dists = np.zeros((pixels.shape[0], k_total), dtype=np.float32)

            for k in range(k_total):
                # ciede2000 takes (..., 3) arrays
                # Ensure the color array has at least 2 dimensions for correct broadcasting
                dists[:, k] = deltaE_ciede2000(std_pixels, std_colors[[k]])
        else:
            # Calculate squared Euclidean distances to each color center
            # (H*W, 1, 3) - (1, K, 3) -> (H*W, K, 3) -> sum -> (H*W, K)
            diffs = pixels[:, np.newaxis, :] - colors[np.newaxis, :, :]
            dists = np.sum(diffs**2, axis=2)

        # Find closest color ID for each pixel
        closest_ids = np.argmin(dists, axis=1) + 1  # 1-indexed

        return closest_ids.reshape(h, w).astype(np.int32)

    def _clean_aa_fringes(
        self,
        mat: np.ndarray,
        color_dist_matrix: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Remove 1px anti-aliasing transition crust along borders between flat regions
        and isolated single-pixel specks, while preserving genuine high-contrast strokes.
        """
        h, w = mat.shape
        if h < 3 or w < 3 or color_dist_matrix is None:
            return mat

        n_c = color_dist_matrix.shape[0]
        if n_c <= 2:
            return mat

        cleaned = mat.copy()
        c = cleaned[1:-1, 1:-1]
        l_nb = cleaned[1:-1, :-2]
        r_nb = cleaned[1:-1, 2:]
        t_nb = cleaned[:-2, 1:-1]
        b_nb = cleaned[2:, 1:-1]

        valid_c = (c > 0) & (c < n_c)
        if self.edge_weight_map is not None and self.lineart_strength > 0.0:
            veto_t = max(0.2, 0.9 - self.lineart_strength * 0.8)
            valid_c = valid_c & (self.edge_weight_map[1:-1, 1:-1] <= veto_t)

        # 1. Isolated 1px salt-and-pepper specks (>= 3 of 4 orthogonal neighbors match)
        lr_eq = (l_nb == r_nb) & (l_nb != c) & (l_nb > 0) & (l_nb < n_c)
        tb_eq = (t_nb == b_nb) & (t_nb != c) & (t_nb > 0) & (t_nb < n_c)
        iso_h = valid_c & lr_eq & ((t_nb == l_nb) | (b_nb == l_nb))
        iso_v = valid_c & tb_eq & ((l_nb == t_nb) | (r_nb == t_nb))
        out_c = c.copy()
        out_c[iso_h] = l_nb[iso_h]
        out_c[iso_v] = t_nb[iso_v]

        # 2. Horizontal 1px AA blend between distinct left and right regions
        c_clip = np.clip(out_c, 0, n_c - 1)
        l_clip = np.clip(l_nb, 0, n_c - 1)
        r_clip = np.clip(r_nb, 0, n_c - 1)
        h_cand = valid_c & (l_nb != out_c) & (r_nb != out_c) & (l_nb != r_nb) & (l_nb > 0) & (r_nb > 0)
        if np.any(h_cand):
            dlc = color_dist_matrix[l_clip[h_cand], c_clip[h_cand]]
            dcr = color_dist_matrix[c_clip[h_cand], r_clip[h_cand]]
            dlr = color_dist_matrix[l_clip[h_cand], r_clip[h_cand]]
            is_blend = (dlc + dcr) <= (1.25 * dlr + 3.0)
            if np.any(is_blend):
                ys, xs = np.where(h_cand)
                ys_b, xs_b = ys[is_blend], xs[is_blend]
                pick_l = dlc[is_blend] <= dcr[is_blend]
                out_c[ys_b, xs_b] = np.where(pick_l, l_nb[ys_b, xs_b], r_nb[ys_b, xs_b])

        # 3. Vertical 1px AA blend between distinct top and bottom regions
        c_clip = np.clip(out_c, 0, n_c - 1)
        t_clip = np.clip(t_nb, 0, n_c - 1)
        b_clip = np.clip(b_nb, 0, n_c - 1)
        v_cand = valid_c & (t_nb != out_c) & (b_nb != out_c) & (t_nb != b_nb) & (t_nb > 0) & (b_nb > 0)
        if np.any(v_cand):
            dtc = color_dist_matrix[t_clip[v_cand], c_clip[v_cand]]
            dcb = color_dist_matrix[c_clip[v_cand], b_clip[v_cand]]
            dtb = color_dist_matrix[t_clip[v_cand], b_clip[v_cand]]
            is_blend = (dtc + dcb) <= (1.25 * dtb + 3.0)
            if np.any(is_blend):
                ys, xs = np.where(v_cand)
                ys_b, xs_b = ys[is_blend], xs[is_blend]
                pick_t = dtc[is_blend] <= dcb[is_blend]
                out_c[ys_b, xs_b] = np.where(pick_t, t_nb[ys_b, xs_b], b_nb[ys_b, xs_b])

        cleaned[1:-1, 1:-1] = out_c
        return cleaned

    def _smooth_plane_block(
        self,
        mat: np.ndarray,
        k_size: int,
        attenuation: np.ndarray | None,
        guide_map: np.ndarray | None,
        valid_mask: np.ndarray | None = None,
        depth_map: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run majority voting (1-ch/2-ch guided or box) on a 2D label block, optionally restricted to valid_mask."""
        h, w = mat.shape
        unique_ids = np.unique(mat[valid_mask]) if valid_mask is not None else np.unique(mat)
        if len(unique_ids) <= 1:
            return mat.copy()

        counts = np.zeros((len(unique_ids), h, w), dtype=np.float32)
        radius = max(1, (k_size - 1) // 2)
        kernel = np.ones((k_size, k_size), dtype=np.float32)

        weight_mask: np.ndarray | None = None
        if valid_mask is not None:
            weight_mask = valid_mask.astype(np.float32)
            if attenuation is not None:
                weight_mask = weight_mask * attenuation
        elif attenuation is not None:
            weight_mask = attenuation

        gf: GuidedFilterGuide | None = None
        if depth_map is not None and self.depth_strength > 0.0:
            g1 = guide_map if guide_map is not None else np.zeros((h, w), dtype=np.float32)
            eps2 = max(1e-4, 0.004 * (1.1 - self.depth_strength))
            gf = GuidedFilterGuide(g1, radius=radius, eps1=0.025, guide2=depth_map, eps2=eps2)
        elif guide_map is not None:
            gf = GuidedFilterGuide(guide_map, radius=radius, eps1=0.025)

        for i, val in enumerate(unique_ids):
            mask = (mat == val).astype(np.float32)
            if weight_mask is not None:
                mask = mask * weight_mask
            if gf is not None:
                counts[i] = gf.filter(mask)
            else:
                counts[i] = cv2.filter2D(mask, -1, kernel, borderType=cv2.BORDER_REFLECT)

        idx = np.argmax(counts, axis=0)
        return unique_ids[idx]

    def _smooth_pbnify_vectorized(self, mat: np.ndarray, color_dist_matrix: np.ndarray | None = None) -> np.ndarray:
        """
        Vectorized majority voting with optional guided edge-stopping and hard segmentation isolation.
        """
        if self.smoothing_kernel_size <= 1:
            return mat
        unique_ids = np.unique(mat)
        if len(unique_ids) <= 1:
            return mat

        k_size = max(3, self.smoothing_kernel_size | 1)

        attenuation = None
        if self.edge_weight_map is not None and self.lineart_strength > 0:
            attenuation = (1.0 - (self.edge_weight_map * self.lineart_strength)).astype(np.float32)

        seg_mask = self.segmentation_mask
        if seg_mask is not None:
            unique_segs = np.unique(seg_mask)
            if 1 < len(unique_segs) <= 128:
                smoothed = mat.copy()
                h, w = mat.shape
                pad = max(1, (k_size - 1) // 2)
                for seg_id in unique_segs:
                    ys, xs = np.where(seg_mask == seg_id)
                    if ys.size == 0:
                        continue
                    y0 = max(0, int(ys.min()) - pad)
                    y1 = min(h, int(ys.max()) + pad + 1)
                    x0 = max(0, int(xs.min()) - pad)
                    x1 = min(w, int(xs.max()) + pad + 1)
                    sub_mat = mat[y0:y1, x0:x1]
                    sub_valid = seg_mask[y0:y1, x0:x1] == seg_id
                    sub_att = attenuation[y0:y1, x0:x1] if attenuation is not None else None
                    sub_guide = self.guide_map[y0:y1, x0:x1] if self.guide_map is not None else None
                    sub_depth = self.depth_map[y0:y1, x0:x1] if self.depth_map is not None else None
                    sub_out = self._smooth_plane_block(
                        sub_mat, k_size, sub_att, sub_guide, valid_mask=sub_valid, depth_map=sub_depth
                    )
                    smoothed[y0:y1, x0:x1][sub_valid] = sub_out[sub_valid]
            else:
                smoothed = self._smooth_plane_block(mat, k_size, attenuation, self.guide_map, depth_map=self.depth_map)
        else:
            smoothed = self._smooth_plane_block(mat, k_size, attenuation, self.guide_map, depth_map=self.depth_map)

        # Coarser background smoothing tier for far depth or low-importance background
        k_bg = min(21, (k_size + 4) | 1)
        if k_bg > k_size:
            bg_active: np.ndarray | None = None
            if self.depth_map is not None and self.depth_strength > 0.0:
                bg_active = ((1.0 - self.depth_map) * self.depth_strength) >= 0.55
            elif self.detail_mask is not None and self.detail_strength > 0.0:
                bg_active = ((1.0 - self.detail_mask) * self.detail_strength) >= 0.65
            if bg_active is not None and np.any(bg_active):
                smoothed_bg = self._smooth_plane_block(mat, k_bg, attenuation, self.guide_map, depth_map=self.depth_map)
                smoothed[bg_active] = smoothed_bg[bg_active]

        # Phase 1 refinement: dual-scale smoothing inside detail_mask
        if self.detail_mask is not None and self.detail_strength > 0.0 and k_size > 3:
            k_detail = max(3, (k_size // 2) | 1)
            if k_detail < k_size:
                detail_active = (self.detail_mask * self.detail_strength) >= 0.35
                if np.any(detail_active):
                    smoothed_detail = self._smooth_plane_block(
                        mat, k_detail, attenuation, self.guide_map, depth_map=self.depth_map
                    )
                    smoothed[detail_active] = smoothed_detail[detail_active]

        # Contrast-preserving guard: restore coherent >= 12px high-contrast features (eyes, brows, glasses)
        if self.contrast_merge_thresh > 0.0 and color_dist_matrix is not None:
            n_c = color_dist_matrix.shape[0]
            if n_c > 1:
                de_map = color_dist_matrix[np.clip(mat, 0, n_c - 1), np.clip(smoothed, 0, n_c - 1)]
                changed_hi = ((mat != smoothed) & (de_map >= self.contrast_merge_thresh)).astype(np.uint8)
                if np.any(changed_hi):
                    num_l, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(changed_hi, connectivity=8)
                    if num_l > 1:
                        keep_lut = np.zeros(num_l, dtype=bool)
                        keep_lut[1:] = cc_stats[1:, cv2.CC_STAT_AREA] >= 12
                        keep_mask = keep_lut[cc_lbl]
                        smoothed[keep_mask] = mat[keep_mask]

        # Phase 1 refinement: preserve original colors at strong edges
        if self.edge_weight_map is not None and self.lineart_strength > 0:
            threshold = 1.0 - (self.lineart_strength * 0.8)
            edge_mask = self.edge_weight_map > threshold
            smoothed[edge_mask] = mat[edge_mask]

        return smoothed

    def _get_regions_pbnify(
        self, mat: np.ndarray, color_dist_matrix: np.ndarray | None = None
    ) -> tuple[np.ndarray, dict[int, int]]:
        """
        Finds connected regions and merges small components (and optional max_regions excess)
        using a color- and importance-weighted Region Adjacency Graph (RAG) priority queue.
        """
        mat = mat.copy()
        h, w = mat.shape
        if self.min_region_size is not None:
            min_region_size = self.min_region_size
        else:
            min_region_size = max(10, (h * w) // 10000)

        veto_threshold = max(0.2, 0.9 - (self.lineart_strength * 0.8))
        seg_mask = self.segmentation_mask
        split_by_seg = seg_mask is not None and len(np.unique(seg_mask)) <= 128
        compute_radius = self.use_thin_cleanup and self.min_region_width >= 3
        max_dt_area = (h * w) // 4
        large_r = float(min(h, w))

        # Pass 1a: Label all initial 4-connected components
        comp_map = np.zeros((h, w), dtype=np.int32)
        comp_color_list: list[int] = [0]
        comp_area_list: list[int] = [0]
        comp_seg_list: list[int] = [0]
        comp_max_r_list: list[float] = [0.0]
        next_c = 1

        def _component_max_r(labels_arr: np.ndarray, stats_arr: np.ndarray, comp_idx: int, area_val: int) -> float:
            if not compute_radius or area_val <= 0:
                return large_r
            if area_val > max_dt_area:
                return large_r
            x0 = int(stats_arr[comp_idx, cv2.CC_STAT_LEFT])
            y0 = int(stats_arr[comp_idx, cv2.CC_STAT_TOP])
            bw = int(stats_arr[comp_idx, cv2.CC_STAT_WIDTH])
            bh = int(stats_arr[comp_idx, cv2.CC_STAT_HEIGHT])
            comp_local = (labels_arr[y0 : y0 + bh, x0 : x0 + bw] == comp_idx).astype(np.uint8)
            padded = np.zeros((bh + 2, bw + 2), dtype=np.uint8)
            padded[1:-1, 1:-1] = comp_local
            dt = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
            return float(dt.max())

        for color_id in np.unique(mat):
            cid = int(color_id)
            if cid == 0:
                continue
            color_mask = mat == cid
            if split_by_seg and seg_mask is not None:
                for seg_id in np.unique(seg_mask[color_mask]):
                    mask = (color_mask & (seg_mask == seg_id)).astype(np.uint8)
                    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
                    for i in range(1, num_l):
                        area_i = int(stats[i, cv2.CC_STAT_AREA])
                        comp_map[labels == i] = next_c
                        comp_color_list.append(cid)
                        comp_area_list.append(area_i)
                        comp_seg_list.append(int(seg_id))
                        comp_max_r_list.append(_component_max_r(labels, stats, i, area_i))
                        next_c += 1
            else:
                mask = color_mask.astype(np.uint8)
                num_l, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
                for i in range(1, num_l):
                    area_i = int(stats[i, cv2.CC_STAT_AREA])
                    comp_map[labels == i] = next_c
                    comp_color_list.append(cid)
                    comp_area_list.append(area_i)
                    comp_seg_list.append(0)
                    comp_max_r_list.append(_component_max_r(labels, stats, i, area_i))
                    next_c += 1

        n_comps = next_c - 1
        if n_comps > 1:
            comp_area = np.array(comp_area_list, dtype=np.int64)
            comp_color = np.array(comp_color_list, dtype=np.int32)
            comp_seg = np.array(comp_seg_list, dtype=np.int32)
            comp_max_r = np.array(comp_max_r_list, dtype=np.float32)

            if self.detail_mask is not None and self.detail_strength > 0.0:
                imp_sums = np.bincount(
                    comp_map.ravel(),
                    weights=(self.detail_mask * self.detail_strength).ravel(),
                    minlength=next_c,
                )
                comp_imp = (imp_sums / np.maximum(comp_area, 1)).astype(np.float32)
            else:
                comp_imp = np.zeros(next_c, dtype=np.float32)

            has_depth = self.depth_map is not None and self.depth_strength > 0.0
            if has_depth and self.depth_map is not None:
                d_sums = np.bincount(comp_map.ravel(), weights=self.depth_map.ravel(), minlength=next_c)
                comp_depth = (d_sums / np.maximum(comp_area, 1)).astype(np.float32)
            else:
                comp_depth = np.zeros(next_c, dtype=np.float32)

            # Build RAG adjacency via vectorized 4-connected boundary scan
            adj: dict[int, dict[int, list[float]]] = {c: {} for c in range(1, next_c)}
            for s1, s2 in (
                ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
            ):
                u_arr = comp_map[s1]
                v_arr = comp_map[s2]
                diff = (u_arr != v_arr) & (u_arr > 0) & (v_arr > 0)
                if not np.any(diff):
                    continue
                us = u_arr[diff]
                vs = v_arr[diff]
                if self.edge_weight_map is not None:
                    es = np.maximum(self.edge_weight_map[s1][diff], self.edge_weight_map[s2][diff]).astype(
                        np.float32, copy=False
                    )
                    for u_val, v_val, e_val in zip(us.tolist(), vs.tolist(), es.tolist(), strict=True):
                        rec = adj[u_val].get(v_val)
                        if rec is None:
                            adj[u_val][v_val] = [1.0, e_val]
                            adj[v_val][u_val] = [1.0, e_val]
                        else:
                            rec[0] += 1.0
                            if e_val < rec[1]:
                                rec[1] = e_val
                            adj[v_val][u_val] = rec
                else:
                    pairs = np.column_stack((np.minimum(us, vs), np.maximum(us, vs)))
                    uniq_pairs, cnts = np.unique(pairs, axis=0, return_counts=True)
                    for (u_val, v_val), cnt in zip(uniq_pairs.tolist(), cnts.tolist(), strict=True):
                        rec = adj[u_val].get(v_val)
                        if rec is None:
                            r_new = [float(cnt), 0.0]
                            adj[u_val][v_val] = r_new
                            adj[v_val][u_val] = r_new
                        else:
                            rec[0] += float(cnt)

            parent = list(range(next_c))
            alive = [False] + [True] * n_comps
            n_c = color_dist_matrix.shape[0] if color_dist_matrix is not None else 0

            def _find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def _eff_min_size(u: int) -> int:
                imp_u = float(comp_imp[u])
                if imp_u > 0.0:
                    return max(4, int(round(min_region_size * (1.0 - 0.75 * imp_u))))
                if has_depth and float(comp_depth[u]) < 0.4:
                    depth_boost = 1.0 + 1.5 * float(self.depth_strength) * (1.0 - float(comp_depth[u]))
                    return int(round(min_region_size * depth_boost))
                return min_region_size

            geom_dim = math.sqrt(float(w) * float(h))
            res_scale = 1.0 if geom_dim < 450.0 else max(0.5, min(3.0, geom_dim / 1024.0))
            eff_tiny_fs = max(4, int(round(5 * res_scale)))
            label_min_r = max(3.5, eff_tiny_fs * 0.65)
            base_min_r = (
                max(
                    0.5 * (float(self.min_region_width) + 2.0),
                    label_min_r + 0.35 if res_scale > 1.0 else label_min_r,
                )
                if compute_radius
                else 0.0
            )

            def _eff_min_radius(u: int) -> float:
                if base_min_r <= 0.0:
                    return 0.0
                imp_u = float(comp_imp[u])
                if imp_u > 0.0:
                    return max(1.0, base_min_r * (1.0 - 0.65 * imp_u))
                return base_min_r

            hard_floor = max(6, min(48, min_region_size // 4))

            def _primary_host(u: int) -> int:
                best_v = 0
                best_len = -1.0
                for v, (b_len, _min_e) in adj[u].items():
                    if alive[v] and b_len > best_len:
                        best_len = b_len
                        best_v = v
                return best_v

            host_color_small_counts: dict[tuple[int, int], int] = {}
            if self.contrast_merge_thresh > 0.0:
                for u in range(1, next_c):
                    area_u = int(comp_area[u])
                    if hard_floor <= area_u < _eff_min_size(u):
                        h_id = _primary_host(u)
                        if h_id > 0:
                            key = (h_id, int(comp_color[u]))
                            host_color_small_counts[key] = host_color_small_counts.get(key, 0) + 1

            def _min_neighbor_delta_e(u: int) -> float:
                if color_dist_matrix is None:
                    return 0.0
                cu = int(comp_color[u])
                if not (0 <= cu < n_c):
                    return 0.0
                min_de = float("inf")
                for v in adj[u]:
                    if not alive[v]:
                        continue
                    cv = int(comp_color[v])
                    if 0 <= cv < n_c:
                        d_val = float(color_dist_matrix[cu, cv])
                        if d_val < min_de:
                            min_de = d_val
                return 0.0 if not np.isfinite(min_de) else min_de

            def _needs_merge(u: int) -> bool:
                area_u = int(comp_area[u])
                if area_u < hard_floor:
                    return True
                eff_sz = _eff_min_size(u)
                below_thresh = area_u < eff_sz or (compute_radius and float(comp_max_r[u]) < _eff_min_radius(u))
                if not below_thresh:
                    return False
                if self.contrast_merge_thresh > 0.0 and _min_neighbor_delta_e(u) >= self.contrast_merge_thresh:
                    h_id = _primary_host(u)
                    rep_count = host_color_small_counts.get((h_id, int(comp_color[u])), 0) if h_id > 0 else 0
                    if rep_count >= 6 and area_u < int(round(0.65 * eff_sz)):
                        return True
                    return False
                return True

            def _merge_cost(u: int, v: int, min_edge: float) -> float:
                cu = int(comp_color[u])
                cv = int(comp_color[v])
                if color_dist_matrix is not None and 0 <= cu < n_c and 0 <= cv < n_c:
                    d_col = float(color_dist_matrix[cu, cv])
                else:
                    d_col = 10.0
                seg_pen = 200.0 if (split_by_seg and comp_seg[u] != comp_seg[v]) else 0.0
                depth_pen = (
                    40.0 * float(self.depth_strength) * abs(float(comp_depth[u]) - float(comp_depth[v]))
                    if has_depth
                    else 0.0
                )
                imp_mult = 1.0 + 4.0 * float(comp_imp[u])
                return float(comp_area[u]) * imp_mult * (d_col + 2.0 + 40.0 * min_edge + seg_pen + depth_pen)

            def _best_neighbor(u: int, allow_vetoed: bool = False) -> tuple[float, int] | None:
                best_cost = float("inf")
                best_v = -1
                best_border = -1.0
                area_u = int(comp_area[u])
                for v, (b_len, min_e) in adj[u].items():
                    if not alive[v]:
                        continue
                    if not allow_vetoed and area_u > 10 and min_e > veto_threshold:
                        continue
                    c = _merge_cost(u, v, min_e)
                    if c < best_cost or (c == best_cost and b_len > best_border):
                        best_cost = c
                        best_v = v
                        best_border = b_len
                if best_v < 0:
                    return None
                return (best_cost, best_v)

            def _absorb(u: int, v: int) -> None:
                alive[u] = False
                parent[u] = v
                a_u = int(comp_area[u])
                a_v = int(comp_area[v])
                tot = a_u + a_v
                comp_imp[v] = (comp_imp[u] * a_u + comp_imp[v] * a_v) / max(tot, 1)
                if has_depth:
                    comp_depth[v] = (comp_depth[u] * a_u + comp_depth[v] * a_v) / max(tot, 1)
                comp_area[v] = tot
                if float(comp_max_r[u]) > float(comp_max_r[v]):
                    comp_max_r[v] = comp_max_r[u]
                adj[v].pop(u, None)
                for nb, rec in adj[u].items():
                    if nb == v or not alive[nb]:
                        continue
                    adj[nb].pop(u, None)
                    existing = adj[v].get(nb)
                    if existing is None:
                        new_rec = [rec[0], rec[1]]
                        adj[v][nb] = new_rec
                        adj[nb][v] = new_rec
                    else:
                        existing[0] += rec[0]
                        if rec[1] < existing[1]:
                            existing[1] = rec[1]
                        adj[nb][v] = existing
                adj[u].clear()

            # Pass 1b: Priority-queue merge of sub-threshold specks & narrow ribbons
            heap: list[tuple[float, int, int]] = []
            for u in range(1, next_c):
                if _needs_merge(u):
                    bn = _best_neighbor(u, allow_vetoed=False)
                    if bn is not None:
                        heapq.heappush(heap, (bn[0], u, bn[1]))

            active_count = n_comps
            while heap:
                _cost, u, v = heapq.heappop(heap)
                if not alive[u] or not _needs_merge(u):
                    continue
                v = _find(v)
                if not alive[v] or u == v:
                    bn = _best_neighbor(u, allow_vetoed=False)
                    if bn is not None:
                        heapq.heappush(heap, (bn[0], u, bn[1]))
                    continue
                _absorb(u, v)
                active_count -= 1
                if _needs_merge(v):
                    bn = _best_neighbor(v, allow_vetoed=False)
                    if bn is not None:
                        heapq.heappush(heap, (bn[0], v, bn[1]))

            # Pass 1c: Optional max_regions cap (merges cheapest low-importance regions first)
            if self.max_regions is not None and self.max_regions > 0 and active_count > self.max_regions:
                for allow_v in (False, True):
                    if active_count <= self.max_regions:
                        break
                    cap_heap: list[tuple[float, int, int]] = []
                    for u in range(1, next_c):
                        if alive[u]:
                            bn = _best_neighbor(u, allow_vetoed=allow_v)
                            if bn is not None:
                                heapq.heappush(cap_heap, (bn[0], u, bn[1]))
                    while cap_heap and active_count > self.max_regions:
                        _cost, u, v = heapq.heappop(cap_heap)
                        if not alive[u]:
                            continue
                        v = _find(v)
                        if not alive[v] or u == v:
                            bn = _best_neighbor(u, allow_vetoed=allow_v)
                            if bn is not None:
                                heapq.heappush(cap_heap, (bn[0], u, bn[1]))
                            continue
                        _absorb(u, v)
                        active_count -= 1
                        if active_count > self.max_regions:
                            bn = _best_neighbor(v, allow_vetoed=allow_v)
                            if bn is not None:
                                heapq.heappush(cap_heap, (bn[0], v, bn[1]))

            # Remap comp_map back to color ID matrix in one vectorized LUT pass
            root_colors = np.zeros(next_c, dtype=np.int32)
            for c in range(1, next_c):
                root_colors[c] = comp_color[_find(c)]
            mat = root_colors[comp_map]

        # Pass 2: Assign unique region IDs using connectedComponents for 100% coverage
        regions_matrix = np.zeros((h, w), dtype=np.int32)
        region_colors = {}
        next_region_id = 1

        seg_mask = self.segmentation_mask
        split_by_seg = seg_mask is not None and len(np.unique(seg_mask)) <= 128

        depth_barrier: np.ndarray | None = None
        if not split_by_seg and self.depth_map is not None and self.depth_strength >= 0.3:
            depth_edges = extract_depth_edges(self.depth_map)
            split_thresh = max(0.35, 0.75 - 0.35 * self.depth_strength)
            if float(np.max(depth_edges)) > split_thresh:
                depth_barrier = depth_edges > split_thresh

        unique_colors = np.unique(mat)
        for color_id in unique_colors:
            if color_id == 0:
                continue
            color_mask = mat == color_id
            if split_by_seg and seg_mask is not None:
                for seg_id in np.unique(seg_mask[color_mask]):
                    mask = (color_mask & (seg_mask == seg_id)).astype(np.uint8)
                    num_labels, labels = cv2.connectedComponents(mask, connectivity=4)
                    for i in range(1, num_labels):
                        regions_matrix[labels == i] = next_region_id
                        region_colors[next_region_id] = int(color_id) - 1
                        next_region_id += 1
            elif depth_barrier is not None and self.depth_map is not None and np.any(color_mask & depth_barrier):
                interior = color_mask & (~depth_barrier)
                num_labels, labels = cv2.connectedComponents(interior.astype(np.uint8), connectivity=4)
                if num_labels > 1:
                    comp_depths = np.zeros(num_labels, dtype=np.float32)
                    for i in range(1, num_labels):
                        comp_depths[i] = float(np.mean(self.depth_map[labels == i]))

                    # Reassign barrier pixels within this color to their depth-closest adjacent component
                    unassigned = color_mask & (labels == 0)
                    for _ in range(4):
                        if not np.any(unassigned):
                            break
                        best_lbl = np.zeros((h, w), dtype=np.int32)
                        best_diff = np.full((h, w), np.inf, dtype=np.float32)
                        for src_s, dst_s in (
                            ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                            ((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
                            ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                            ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                        ):
                            nb_l = labels[dst_s]
                            valid = unassigned[src_s] & (nb_l > 0)
                            if not np.any(valid):
                                continue
                            diff = np.abs(self.depth_map[src_s][valid] - comp_depths[nb_l[valid]])
                            cur_best = best_diff[src_s][valid]
                            improve = diff < cur_best
                            if np.any(improve):
                                ys_v, xs_v = np.where(valid)
                                ys_i, xs_i = ys_v[improve], xs_v[improve]
                                best_diff[src_s][ys_i, xs_i] = diff[improve]
                                best_lbl[src_s][ys_i, xs_i] = nb_l[ys_i, xs_i]
                        newly = unassigned & (best_lbl > 0)
                        if not np.any(newly):
                            break
                        labels[newly] = best_lbl[newly]
                        unassigned = color_mask & (labels == 0)

                    for i in range(1, num_labels):
                        comp_px = labels == i
                        if np.any(comp_px):
                            regions_matrix[comp_px] = next_region_id
                            region_colors[next_region_id] = int(color_id) - 1
                            next_region_id += 1

                    # Fallback for any completely isolated barrier-only pixels (guarantees 100% coverage)
                    if np.any(unassigned):
                        rem_num, rem_labels = cv2.connectedComponents(unassigned.astype(np.uint8), connectivity=4)
                        for i in range(1, rem_num):
                            regions_matrix[rem_labels == i] = next_region_id
                            region_colors[next_region_id] = int(color_id) - 1
                            next_region_id += 1
                else:
                    mask = color_mask.astype(np.uint8)
                    num_labels, labels = cv2.connectedComponents(mask, connectivity=4)
                    for i in range(1, num_labels):
                        regions_matrix[labels == i] = next_region_id
                        region_colors[next_region_id] = int(color_id) - 1
                        next_region_id += 1
            else:
                mask = color_mask.astype(np.uint8)
                num_labels, labels = cv2.connectedComponents(mask, connectivity=4)
                for i in range(1, num_labels):
                    regions_matrix[labels == i] = next_region_id
                    region_colors[next_region_id] = int(color_id) - 1
                    next_region_id += 1

        return regions_matrix, region_colors

    def build_adjacency_graph(self, regions: np.ndarray) -> nx.Graph:
        """
        Build adjacency graph of regions using vectorized shifts.
        """
        graph = nx.Graph()
        region_ids = np.unique(regions)
        region_ids = region_ids[region_ids > 0]
        for region_id in region_ids:
            graph.add_node(int(region_id))

        # Horizontal adjacency
        h_adj = (regions[:, :-1] != regions[:, 1:]) & (regions[:, :-1] > 0) & (regions[:, 1:] > 0)
        if np.any(h_adj):
            pairs = np.column_stack((regions[:, :-1][h_adj], regions[:, 1:][h_adj]))
            # Unique pairs to reduce graph add_edge calls
            unique_pairs = np.unique(np.sort(pairs, axis=1), axis=0)
            for u, v in unique_pairs:
                graph.add_edge(int(u), int(v))

        # Vertical adjacency
        v_adj = (regions[:-1, :] != regions[1:, :]) & (regions[:-1, :] > 0) & (regions[1:, :] > 0)
        if np.any(v_adj):
            pairs = np.column_stack((regions[:-1, :][v_adj], regions[1:, :][v_adj]))
            unique_pairs = np.unique(np.sort(pairs, axis=1), axis=0)
            for u, v in unique_pairs:
                graph.add_edge(int(u), int(v))

        return graph

    def shared_border_segmentation(self, regions: np.ndarray) -> dict[int, list[LineString]]:
        """
        Implement Shared Border Segmentation using a 4-connected pixel-corner crack graph.
        Each adjacency between two regions produces exact pixel-corner crack segments
        in doubled integer coordinates, avoiding 8-connected corner triangles.
        """
        h, w = regions.shape
        shared_borders: dict[int, list[LineString]] = {}
        region_ids = np.unique(regions)
        region_ids = region_ids[region_ids > 0]
        for region_id in region_ids:
            shared_borders[int(region_id)] = []

        # (region1, region2) -> adjacency dict in doubled integer corner coordinates
        pair_adj: dict[tuple[int, int], dict[tuple[int, int], list[tuple[int, int]]]] = {}

        def _add_crack_edge(r1: int, r2: int, u: tuple[int, int], v: tuple[int, int]) -> None:
            pair = (r1, r2) if r1 < r2 else (r2, r1)
            adj = pair_adj.get(pair)
            if adj is None:
                adj = {}
                pair_adj[pair] = adj
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)

        # Horizontal pixel adjacency: (x, y) | (x+1, y) -> vertical crack at x+0.5 from y-0.5 to y+0.5
        h_adj = (regions[:, :-1] != regions[:, 1:]) & (regions[:, :-1] > 0) & (regions[:, 1:] > 0)
        if np.any(h_adj):
            y_coords, x_coords = np.where(h_adj)
            left_ids = regions[:, :-1][h_adj]
            right_ids = regions[:, 1:][h_adj]
            for y, x, left_id, right_id in zip(y_coords, x_coords, left_ids, right_ids, strict=True):
                ix = 2 * int(x) + 1
                iy = 2 * int(y)
                _add_crack_edge(int(left_id), int(right_id), (ix, iy - 1), (ix, iy + 1))

        # Vertical pixel adjacency: (x, y) / (x, y+1) -> horizontal crack at y+0.5 from x-0.5 to x+0.5
        v_adj = (regions[:-1, :] != regions[1:, :]) & (regions[:-1, :] > 0) & (regions[1:, :] > 0)
        if np.any(v_adj):
            y_coords, x_coords = np.where(v_adj)
            top_ids = regions[:-1, :][v_adj]
            bottom_ids = regions[1:, :][v_adj]
            for y, x, top_id, bottom_id in zip(y_coords, x_coords, top_ids, bottom_ids, strict=True):
                ix = 2 * int(x)
                iy = 2 * int(y) + 1
                _add_crack_edge(int(top_id), int(bottom_id), (ix - 1, iy), (ix + 1, iy))

        max_x = float(max(0, w - 1))
        max_y = float(max(0, h - 1))

        def _to_clamped_coords(path: list[tuple[int, int]]) -> list[tuple[float, float]]:
            coords: list[tuple[float, float]] = []
            for ix, iy in path:
                pt = (
                    max(0.0, min(max_x, ix * 0.5)),
                    max(0.0, min(max_y, iy * 0.5)),
                )
                if not coords or coords[-1] != pt:
                    coords.append(pt)
            return coords

        for (region1, region2), adj in pair_adj.items():
            visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()

            def _edge_key(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
                return (a, b) if a < b else (b, a)

            def _trace_path(
                start: tuple[int, int],
                first_next: tuple[int, int],
                _adj=adj,
                _visited=visited_edges,
            ) -> list[tuple[int, int]]:
                path = [start, first_next]
                _visited.add(_edge_key(start, first_next))
                curr = first_next
                while len(_adj[curr]) == 2:
                    next_node = None
                    for nb in _adj[curr]:
                        if _edge_key(curr, nb) not in _visited:
                            next_node = nb
                            break
                    if next_node is None:
                        break
                    _visited.add(_edge_key(curr, next_node))
                    path.append(next_node)
                    curr = next_node
                return path

            # 1. Start from endpoints & junction nodes (degree != 2)
            for node, neighbors in adj.items():
                if len(neighbors) != 2:
                    for nb in neighbors:
                        if _edge_key(node, nb) not in visited_edges:
                            ordered = _trace_path(node, nb)
                            coords = _to_clamped_coords(ordered)
                            if len(coords) >= 2:
                                line = LineString(coords)
                                shared_borders[region1].append(line)
                                shared_borders[region2].append(line)

            # 2. Trace remaining pure closed loops (all nodes degree == 2)
            for node, neighbors in adj.items():
                for nb in neighbors:
                    if _edge_key(node, nb) not in visited_edges:
                        ordered = _trace_path(node, nb)
                        coords = _to_clamped_coords(ordered)
                        if len(coords) >= 2:
                            line = LineString(coords)
                            shared_borders[region1].append(line)
                            shared_borders[region2].append(line)

        return shared_borders

    def extract_frame_borders(self, regions: np.ndarray) -> dict[int, list[LineString]]:
        """
        Extract outer image-frame border chains (between region r > 0 and outside 0)
        in the exact same doubled integer corner coordinates and clamping as shared_border_segmentation.
        """
        h, w = regions.shape
        frame_borders: dict[int, list[LineString]] = {}
        if h == 0 or w == 0:
            return frame_borders

        max_x = float(max(0, w - 1))
        max_y = float(max(0, h - 1))
        region_adj: dict[int, dict[tuple[int, int], list[tuple[int, int]]]] = {}

        def _add_edge(rid: int, u: tuple[int, int], v: tuple[int, int]) -> None:
            adj = region_adj.setdefault(rid, {})
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)

        # Top edge (y=0, iy=-1 clamped to 0.0) & bottom edge (y=h-1, iy=2*h-1 clamped to h-1)
        for x in range(w):
            ix = 2 * x
            r_top = int(regions[0, x])
            if r_top > 0:
                _add_edge(r_top, (ix - 1, -1), (ix + 1, -1))
            r_bot = int(regions[h - 1, x])
            if r_bot > 0:
                _add_edge(r_bot, (ix - 1, 2 * h - 1), (ix + 1, 2 * h - 1))

        # Left edge (x=0, ix=-1 clamped to 0.0) & right edge (x=w-1, ix=2*w-1 clamped to w-1)
        for y in range(h):
            iy = 2 * y
            r_left = int(regions[y, 0])
            if r_left > 0:
                _add_edge(r_left, (-1, iy - 1), (-1, iy + 1))
            r_right = int(regions[y, w - 1])
            if r_right > 0:
                _add_edge(r_right, (2 * w - 1, iy - 1), (2 * w - 1, iy + 1))

        def _to_clamped(path: list[tuple[int, int]]) -> list[tuple[float, float]]:
            coords: list[tuple[float, float]] = []
            for ix, iy in path:
                pt = (max(0.0, min(max_x, ix * 0.5)), max(0.0, min(max_y, iy * 0.5)))
                if not coords or coords[-1] != pt:
                    coords.append(pt)
            return coords

        for rid, adj in region_adj.items():
            visited: set[tuple[tuple[int, int], tuple[int, int]]] = set()
            chains: list[LineString] = []

            def _ekey(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
                return (a, b) if a < b else (b, a)

            def _trace(start: tuple[int, int], nxt: tuple[int, int], _adj=adj, _vis=visited) -> list[tuple[int, int]]:
                path = [start, nxt]
                _vis.add(_ekey(start, nxt))
                curr = nxt
                while len(_adj[curr]) == 2:
                    nn = None
                    for nb in _adj[curr]:
                        if _ekey(curr, nb) not in _vis:
                            nn = nb
                            break
                    if nn is None:
                        break
                    _vis.add(_ekey(curr, nn))
                    path.append(nn)
                    curr = nn
                return path

            for node, nbs in adj.items():
                if len(nbs) != 2:
                    for nb in nbs:
                        if _ekey(node, nb) not in visited:
                            coords = _to_clamped(_trace(node, nb))
                            if len(coords) >= 2:
                                chains.append(LineString(coords))
            for node, nbs in adj.items():
                for nb in nbs:
                    if _ekey(node, nb) not in visited:
                        coords = _to_clamped(_trace(node, nb))
                        if len(coords) >= 2:
                            chains.append(LineString(coords))
            if chains:
                frame_borders[rid] = chains

        return frame_borders

    def segment(
        self,
        quantized: np.ndarray,
        colors: np.ndarray,
        color_id_matrix: np.ndarray | None = None,
    ) -> RegionData:
        """
        Complete segmentation pipeline.

        Args:
            quantized: Quantized image (BGR format)
            colors: Color centers in LAB space
            color_id_matrix: Optional precomputed 1-indexed [H, W] int32 color ID matrix from Stage 3

        Returns:
            RegionData with segmented regions, borders, and adjacency graph
        """
        # Centralized resizing of perception maps
        h, w = quantized.shape[:2]
        if self.edge_weight_map is not None and self.edge_weight_map.shape[:2] != (h, w):
            self.edge_weight_map = cv2.resize(self.edge_weight_map, (w, h), interpolation=cv2.INTER_LINEAR)
        if self.guide_map is not None and self.guide_map.shape[:2] != (h, w):
            self.guide_map = cv2.resize(self.guide_map, (w, h), interpolation=cv2.INTER_LINEAR)
        if self.segmentation_mask is not None and self.segmentation_mask.shape[:2] != (h, w):
            self.segmentation_mask = cv2.resize(
                self.segmentation_mask.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST
            )
        if self.depth_map is not None and self.depth_map.shape[:2] != (h, w):
            self.depth_map = cv2.resize(self.depth_map.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        if self.detail_mask is not None and self.detail_mask.shape[:2] != (h, w):
            self.detail_mask = cv2.resize(self.detail_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

        # High-quality PBNify-inspired segmentation
        if color_id_matrix is not None and color_id_matrix.shape == quantized.shape[:2]:
            color_ids = color_id_matrix.astype(np.int32, copy=False)
        else:
            color_ids = self._create_color_id_matrix(quantized, colors)
        color_dist_matrix = self._compute_color_distance_matrix(colors)
        color_ids = self._clean_aa_fringes(color_ids, color_dist_matrix=color_dist_matrix)
        smoothed = self._smooth_pbnify_vectorized(color_ids, color_dist_matrix=color_dist_matrix)
        if self.use_thin_cleanup and self.min_region_width > 1:
            smoothed = self._thin_region_cleanup(smoothed, self.min_region_width, color_dist_matrix=color_dist_matrix)
        segmented, initial_region_colors = self._get_regions_pbnify(smoothed, color_dist_matrix=color_dist_matrix)

        # Extract polygons, splitting disjoint island regions
        regions, region_colors = self._extract_polygons(segmented, initial_region_colors)

        # Rebuild final label matrix from split polygons for accurate border and adjacency scanning
        final_matrix = self._regions_to_matrix(regions, quantized.shape[:2])

        # Build adjacency graph and shared borders using the final, fully-split matrix
        adjacency_graph = self.build_adjacency_graph(final_matrix)
        shared_borders = self.shared_border_segmentation(final_matrix)
        frame_borders = self.extract_frame_borders(final_matrix)

        return RegionData(
            regions=regions,
            region_colors=region_colors,
            shared_borders=shared_borders,
            frame_borders=frame_borders,
            adjacency_graph=adjacency_graph,
            segmented_matrix=final_matrix,
        )

    def _extract_polygons(
        self, segmented: np.ndarray, region_colors: dict[int, int]
    ) -> tuple[dict[int, Polygon], dict[int, int]]:
        """
        Extract polygons from segmented label matrix, splitting multi-contour regions (disjoint islands)
        into their own unique region IDs.
        """
        regions = {}
        updated_region_colors = dict(region_colors)
        region_ids = np.unique(segmented)
        region_ids = region_ids[region_ids > 0]

        h_seg, w_seg = segmented.shape[:2]
        eff_min = self.min_region_size if self.min_region_size is not None else max(10, (h_seg * w_seg) // 10000)
        primary_floor = max(4.0, min(16.0, eff_min * 0.1))
        secondary_floor = max(8.0, min(40.0, eff_min * 0.25))

        # Use a safe counter for new island IDs to avoid collisions
        next_id = int(np.max(region_ids)) + 1 if len(region_ids) > 0 else 1

        # Compute per-region bounding boxes in a single C pass
        bboxes = ndimage.find_objects(segmented)

        for region_id in region_ids:
            rid_int = int(region_id)
            slc = bboxes[rid_int - 1] if rid_int - 1 < len(bboxes) else None
            if slc is None:
                continue
            sy, sx = slc
            # Create cropped mask for this region
            mask = (segmented[sy, sx] == rid_int).astype(np.uint8) * 255

            # Find contours with 2-level hierarchy to preserve interior holes, offset to full-image coords
            contours, hierarchy = cv2.findContours(
                mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE, offset=(sx.start, sy.start)
            )

            if contours and hierarchy is not None:
                hier = hierarchy[0]
                color_idx = updated_region_colors[region_id]

                # Collect top-level outer contours (parent == -1) along with their child holes
                outer_entries = []
                for idx, contour in enumerate(contours):
                    if hier[idx][3] != -1:
                        continue
                    if len(contour) < 3:
                        continue
                    holes = []
                    child_idx = hier[idx][2]
                    while child_idx != -1:
                        hole_contour = contours[child_idx]
                        if len(hole_contour) >= 3:
                            holes.append(hole_contour.reshape(-1, 2))
                        child_idx = hier[child_idx][0]
                    outer_entries.append((cv2.contourArea(contour), contour, holes))

                # Sort by area descending so the largest part keeps the original region_id
                outer_entries.sort(key=lambda item: item[0], reverse=True)

                assigned_primary = False
                for _area, contour, holes in outer_entries:
                    try:
                        poly = Polygon(contour.reshape(-1, 2), holes)
                        if not poly.is_valid:
                            poly = poly.buffer(0)

                        parts = [poly] if poly.geom_type == "Polygon" else list(poly.geoms)

                        for part in parts:
                            if part.geom_type == "Polygon" and part.is_valid:
                                min_part_area = secondary_floor if assigned_primary else primary_floor
                                if part.area >= min_part_area:
                                    if not assigned_primary:
                                        regions[region_id] = part
                                        assigned_primary = True
                                    else:
                                        regions[next_id] = part
                                        updated_region_colors[next_id] = color_idx
                                        next_id += 1
                    except Exception:
                        continue
        return regions, updated_region_colors

    def _regions_to_matrix(self, regions: dict[int, Polygon], shape: tuple[int, int]) -> np.ndarray:
        """
        Rasterize final polygon dict back to an integer matrix.
        Draws largest-to-smallest so enclosed islands are never overwritten.
        """
        matrix = np.zeros(shape, dtype=np.int32)
        for region_id, polygon in sorted(regions.items(), key=lambda item: item[1].area, reverse=True):
            pts = np.array(polygon.exterior.coords, dtype=np.int32)
            cv2.fillPoly(matrix, [pts], int(region_id))
        if np.any(matrix == 0) and np.any(matrix > 0):
            for _ in range(4):
                zeros = matrix == 0
                if not np.any(zeros):
                    break
                filled = matrix.copy()
                for src_s, dst_s in (
                    ((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
                    ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                    ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                    ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                ):
                    avail = (filled[src_s] == 0) & (matrix[dst_s] > 0)
                    if np.any(avail):
                        filled[src_s][avail] = matrix[dst_s][avail]
                matrix = filled
        return matrix
