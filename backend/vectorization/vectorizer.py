"""
Vectorization module implementing contour detection, Visvalingam-Whyatt simplification,
and speckle removal.
"""

import heapq
from typing import cast

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

from ..models import RegionData

_HAS_BEZIER = True


class Vectorizer:
    """
    Implements vectorization operations including contour detection,
    topology-preserving simplification, and speckle removal.
    """

    def __init__(self, use_bezier_smooth: bool = False):
        """Initialize vectorizer with default parameters.

        Args:
            use_bezier_smooth: Whether to fit cubic Bézier curves to simplified contours
        """
        self.speckle_threshold = 0.0005  # 0.05% of total area
        self.use_bezier_smooth = use_bezier_smooth
        self.last_svg_partition: (
            tuple[dict[int, Polygon], dict[int, list[LineString]], set[tuple[float, float]]] | None
        ) = None

    def find_contours(self, region_mask: np.ndarray) -> list[np.ndarray]:
        """
        Find contours using OpenCV.

        Args:
            region_mask: Binary mask for a single region

        Returns:
            List of contours as numpy arrays
        """
        contours, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return cast(list[np.ndarray], contours)

    def visvalingam_whyatt(
        self,
        contour: np.ndarray,
        tolerance: float,
        vertex_weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Apply Visvalingam-Whyatt algorithm for topology-preserving simplification.

        Progressively removes points with the smallest effective area until
        the desired tolerance is reached. Uses a doubly-linked list and
        version-checked min-heap for O(N log N) performance without stale pops.

        Args:
            contour: Input contour as numpy array of shape (N, 1, 2) or (N, 2)
            tolerance: Minimum area threshold for point removal (in pixels²)
            vertex_weights: Optional 1D array in [0, 1] weighting each vertex's importance

        Returns:
            Simplified contour
        """
        is_3d = len(contour.shape) == 3
        points = contour.reshape(-1, 2) if is_3d else contour.copy()
        weights = vertex_weights

        # Strip duplicate closing vertex so vertex 0 and vertex n-1 don't form 0-area triangles
        if len(points) > 1 and np.array_equal(points[0], points[-1]):
            points = points[:-1]
            if weights is not None and len(weights) > len(points):
                weights = weights[:-1]

        # Need at least 3 points for a polygon
        n = len(points)
        if n < 3:
            return contour

        def calculate_area(p1, p2, p3, idx: int) -> float:
            raw = float(abs(0.5 * (p1[0] * (p2[1] - p3[1]) + p2[0] * (p3[1] - p1[1]) + p3[0] * (p1[1] - p2[1]))))
            if weights is not None:
                return raw * (1.0 + 3.0 * float(weights[idx]))
            return raw

        prev_arr = [(i - 1) % n for i in range(n)]
        next_arr = [(i + 1) % n for i in range(n)]
        removed = [False] * n
        versions = [0] * n
        areas = [calculate_area(points[prev_arr[i]], points[i], points[next_arr[i]], i) for i in range(n)]

        heap = [(areas[i], i, 0) for i in range(n)]
        heapq.heapify(heap)

        removed_count = 0
        max_removable = n - 3

        while heap and removed_count < max_removable:
            area, idx, ver = heapq.heappop(heap)

            # Discard already-removed or stale entries
            if removed[idx] or ver != versions[idx]:
                continue

            if area > tolerance:
                break

            removed[idx] = True
            removed_count += 1

            prv = prev_arr[idx]
            nxt = next_arr[idx]
            next_arr[prv] = nxt
            prev_arr[nxt] = prv

            for nb in (prv, nxt):
                if removed[nb]:
                    continue
                new_area = calculate_area(points[prev_arr[nb]], points[nb], points[next_arr[nb]], nb)
                eff_area = max(new_area, area)
                areas[nb] = eff_area
                versions[nb] += 1
                heapq.heappush(heap, (eff_area, nb, versions[nb]))

        simplified_points = [points[i] for i in range(n) if not removed[i]]
        result = np.array(simplified_points)
        if is_3d:
            return result.reshape(-1, 1, 2)
        return result

    def calculate_total_area(self, regions: dict[int, Polygon]) -> float:
        """
        Calculate total area of all regions.

        Args:
            regions: Dictionary of region ID to Polygon

        Returns:
            Total area in square pixels
        """
        return sum(polygon.area for polygon in regions.values())

    @staticmethod
    def _sample_barrier_weights(coords: np.ndarray, barrier_map: np.ndarray | None) -> np.ndarray | None:
        if barrier_map is None or len(coords) == 0:
            return None
        h, w = barrier_map.shape[:2]
        xs = np.clip(np.rint(coords[:, 0]).astype(np.intp), 0, w - 1)
        ys = np.clip(np.rint(coords[:, 1]).astype(np.intp), 0, h - 1)
        return np.clip(barrier_map[ys, xs], 0.0, 1.0).astype(np.float32, copy=False)

    def vectorize(
        self,
        region_data: RegionData,
        simplification: float,
        barrier_map: np.ndarray | None = None,
    ) -> dict[int, Polygon]:
        """
        Complete vectorization pipeline.

        Args:
            region_data: RegionData from segmentation
            simplification: Tolerance for simplification (0.5-2.0 pixels)
            barrier_map: Optional [H, W] float32 [0, 1] structural edge map for adaptive protection

        Returns:
            Dictionary of simplified polygons
        """
        # Validate simplification parameter
        if simplification < 0.0:
            raise ValueError("Simplification must be at least 0.0")

        simplified_regions = {}

        # Scale tolerance for resolution independence.
        # Baseline: simplification=1.0 -> ~1.0-2.0 area units per 1MP
        total_area = self.calculate_total_area(region_data.regions)
        tolerance_area = max(0.1, (simplification**2) * (total_area / 500000.0))

        for region_id, polygon in region_data.regions.items():
            try:
                # Simplify exterior ring
                ext_coords = np.array(polygon.exterior.coords)
                ext_weights = self._sample_barrier_weights(ext_coords, barrier_map)
                simplified_ext = self.visvalingam_whyatt(ext_coords, tolerance_area, vertex_weights=ext_weights)
                if self.use_bezier_smooth and len(simplified_ext) > 3:
                    simplified_ext = self._apply_bezier_smoothing(simplified_ext)

                if len(simplified_ext) < 3:
                    simplified_regions[region_id] = polygon
                    continue

                # Simplify interior hole rings
                simplified_holes = []
                for interior in polygon.interiors:
                    hole_coords = np.array(interior.coords)
                    hole_weights = self._sample_barrier_weights(hole_coords, barrier_map)
                    simp_hole = self.visvalingam_whyatt(hole_coords, tolerance_area, vertex_weights=hole_weights)
                    if self.use_bezier_smooth and len(simp_hole) > 3:
                        simp_hole = self._apply_bezier_smoothing(simp_hole)
                    if len(simp_hole) >= 3:
                        hole_poly = Polygon(simp_hole)
                        if hole_poly.is_valid and hole_poly.area > 0:
                            simplified_holes.append(simp_hole)

                simplified_polygon = Polygon(simplified_ext, simplified_holes)
                if not simplified_polygon.is_valid:
                    fixed = simplified_polygon.buffer(0)
                    if fixed.geom_type == "Polygon" and fixed.is_valid and fixed.area > 0:
                        simplified_polygon = fixed

                if simplified_polygon.is_valid and simplified_polygon.area > 0:
                    simplified_regions[region_id] = simplified_polygon
                else:
                    simplified_regions[region_id] = polygon
            except Exception:
                simplified_regions[region_id] = polygon

        return simplified_regions

    def _apply_bezier_smoothing(self, coords: np.ndarray, num_points_per_curve: int = 5) -> np.ndarray:
        """
        Fits closed Catmull-Rom cubic Bézier curves to the given coordinates using pure NumPy.
        """
        if len(coords.shape) == 3:
            coords = coords.reshape(-1, 2)

        pts = np.asarray(coords, dtype=np.float64)
        if len(pts) > 1 and np.array_equal(pts[0], pts[-1]):
            pts = pts[:-1]

        n = len(pts)
        if n < 4:
            return coords

        t = np.linspace(0.0, 1.0, num_points_per_curve, endpoint=False)[:, np.newaxis]
        t2 = t * t
        t3 = t2 * t
        omt = 1.0 - t
        b0 = omt**3
        b1 = 3.0 * (omt**2) * t
        b2 = 3.0 * omt * t2
        b3 = t3

        p_prev = np.roll(pts, 1, axis=0)
        p_curr = pts
        p_next = np.roll(pts, -1, axis=0)
        p_next2 = np.roll(pts, -2, axis=0)

        c1 = p_curr + (p_next - p_prev) / 6.0
        c2 = p_next - (p_next2 - p_curr) / 6.0

        # Evaluate all N cubic Bézier segments: shape (N, num_points_per_curve, 2)
        curves = (
            b0[np.newaxis, :, :] * p_curr[:, np.newaxis, :]
            + b1[np.newaxis, :, :] * c1[:, np.newaxis, :]
            + b2[np.newaxis, :, :] * c2[:, np.newaxis, :]
            + b3[np.newaxis, :, :] * p_next[:, np.newaxis, :]
        )
        smoothed = curves.reshape(-1, 2)
        return np.vstack([smoothed, smoothed[0:1]])

    @staticmethod
    def _find_sharp_corners(
        pts: np.ndarray,
        closed: bool,
        angle_deg: float = 60.0,
        min_seg_len: float = 3.0,
    ) -> set[int]:
        """Detect indices of genuine sharp corners (turning angle > angle_deg on segments >= min_seg_len)."""
        n = len(pts)
        if n < 3:
            return set()
        cos_thresh = float(np.cos(np.radians(angle_deg)))
        start = 0 if closed else 1
        end = n if closed else n - 1
        corners: set[int] = set()
        for i in range(start, end):
            p_prev = pts[(i - 1) % n]
            p_curr = pts[i]
            p_next = pts[(i + 1) % n]
            v1 = p_curr - p_prev
            v2 = p_next - p_curr
            l1 = float(np.hypot(v1[0], v1[1]))
            l2 = float(np.hypot(v2[0], v2[1]))
            if l1 >= min_seg_len and l2 >= min_seg_len:
                cos_theta = float((v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2))
                if cos_theta < cos_thresh:
                    corners.add(i)
        return corners

    @staticmethod
    def _chaikin_open(pts: np.ndarray, iterations: int) -> np.ndarray:
        if len(pts) < 3:
            return pts
        for _ in range(iterations):
            q = 0.75 * pts[:-1] + 0.25 * pts[1:]
            r = 0.25 * pts[:-1] + 0.75 * pts[1:]
            out = np.empty((len(pts) * 2, 2), dtype=np.float64)
            out[0] = pts[0]
            out[1:-1:2] = q
            out[2:-1:2] = r
            out[-1] = pts[-1]
            pts = out
        return pts

    @staticmethod
    def chaikin_smooth_linestring(
        coords: np.ndarray,
        closed: bool,
        iterations: int = 2,
        pin_indices: set[int] | None = None,
    ) -> np.ndarray:
        """
        Apply Chaikin corner-cutting to a polyline.
        Open paths pin endpoints coords[0] and coords[-1] exactly so junctions never drift.
        Optional pin_indices preserves sharp corners at those vertex indices.
        """
        pts = np.asarray(coords, dtype=np.float64)
        if closed:
            if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
                pts = pts[:-1]
            n = len(pts)
            if n < 3:
                return coords
            pins = sorted(i for i in (pin_indices or set()) if 0 <= i < n)
            if pins:
                p0 = pins[0]
                rot = np.vstack([pts[p0:], pts[:p0]])
                rot_pins = [0] + [idx - p0 for idx in pins[1:]] + [n]
                segs: list[np.ndarray] = []
                for a, b in zip(rot_pins[:-1], rot_pins[1:], strict=True):
                    sub = np.array([rot[k % n] for k in range(a, b + 1)], dtype=np.float64)
                    sm = Vectorizer._chaikin_open(sub, iterations)
                    segs.append(sm[:-1] if segs or b < rot_pins[-1] else sm)
                out = np.vstack(segs) if segs else pts
                return np.vstack([out, out[0:1]])
            for _ in range(iterations):
                nxt = np.roll(pts, -1, axis=0)
                q = 0.75 * pts + 0.25 * nxt
                r = 0.25 * pts + 0.75 * nxt
                out = np.empty((len(pts) * 2, 2), dtype=np.float64)
                out[0::2] = q
                out[1::2] = r
                pts = out
            return np.vstack([pts, pts[0:1]])

        n = len(pts)
        if n < 3:
            return pts
        pins = sorted(i for i in (pin_indices or set()) if 0 < i < n - 1)
        if pins:
            bounds = [0] + pins + [n - 1]
            segs = []
            for idx_b, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
                sm = Vectorizer._chaikin_open(pts[a : b + 1], iterations)
                segs.append(sm if idx_b == 0 else sm[1:])
            return np.vstack(segs)
        return Vectorizer._chaikin_open(pts, iterations)

    @staticmethod
    def _reconstruct_partition(
        borders_by_rid: dict[int, list[LineString]],
        frame_chains_by_rid: dict[int, list[LineString]],
        orig_regions: dict[int, Polygon],
        seg_mat: np.ndarray | None,
        fallback_regions: dict[int, Polygon],
    ) -> dict[int, Polygon]:
        """Reconstruct each region's Polygon from its internal and frame border chains."""
        sh, sw = seg_mat.shape[:2] if seg_mat is not None else (0, 0)
        reconstructed: dict[int, Polygon] = {}

        for rid, orig_poly in orig_regions.items():
            chains: list[LineString] = list(borders_by_rid.get(rid, []))
            chains.extend(frame_chains_by_rid.get(rid, []))

            poly_ok: Polygon | None = None
            if chains:
                try:
                    candidates = list(polygonize(chains))
                    if seg_mat is not None and sh > 0 and sw > 0:
                        matched = []
                        for cand in candidates:
                            if not cand.is_valid or cand.area <= 0:
                                continue
                            rp = cand.representative_point()
                            px = max(0, min(sw - 1, int(round(rp.x))))
                            py = max(0, min(sh - 1, int(round(rp.y))))
                            if int(seg_mat[py, px]) == rid:
                                matched.append(cand)
                        if matched:
                            merged = unary_union(matched) if len(matched) > 1 else matched[0]
                            if merged.geom_type == "Polygon" and merged.is_valid and merged.area > 0:
                                poly_ok = merged
                            elif merged.geom_type == "MultiPolygon":
                                poly_ok = max(merged.geoms, key=lambda g: g.area)
                    elif candidates:
                        poly_ok = max(candidates, key=lambda g: g.area)
                except Exception:
                    poly_ok = None

            if (
                poly_ok is not None
                and poly_ok.is_valid
                and poly_ok.area >= 4.0
                and (orig_poly.area < 25.0 or poly_ok.area >= 0.25 * orig_poly.area)
            ):
                reconstructed[rid] = poly_ok
            else:
                reconstructed[rid] = fallback_regions.get(rid, orig_poly)

        return reconstructed

    def smooth_shared_partition(
        self,
        region_data: RegionData,
        simplification: float,
        barrier_map: np.ndarray | None = None,
        detail_mask: np.ndarray | None = None,
        detail_strength: float = 0.0,
        smooth: bool = True,
    ) -> tuple[dict[int, Polygon], dict[int, list[LineString]]]:
        """
        Smooth every unique internal shared border chain once (pinning junction endpoints),
        then reconstruct each region's Polygon (including holes) from its exact smoothed chains.
        Guarantees zero inter-region gaps while producing organic painterly curves.
        """
        self.last_svg_partition = None
        fallback_regions = self.vectorize(region_data, simplification, barrier_map=barrier_map)
        bh, bw = barrier_map.shape[:2] if barrier_map is not None else (0, 0)

        # 1. Deduplicate & smooth every unique internal shared border once
        smoothed_cache: dict[tuple, LineString] = {}
        control_cache: dict[tuple, LineString] = {}
        smoothed_borders: dict[int, list[LineString]] = {}
        control_borders: dict[int, list[LineString]] = {}
        pinned_vertices: set[tuple[float, float]] = set()

        for rid, borders in region_data.shared_borders.items():
            rid_lines: list[LineString] = []
            ctrl_lines: list[LineString] = []
            for line in borders:
                coords_t = tuple(line.coords)
                rev_t = tuple(reversed(coords_t))
                canonical = coords_t if coords_t <= rev_t else rev_t

                cached = smoothed_cache.get(canonical)
                ctrl_cached = control_cache.get(canonical)
                if cached is None or ctrl_cached is None:
                    pts = np.asarray(coords_t, dtype=np.float64)
                    tol = simplification
                    if barrier_map is not None and bh > 0 and bw > 0:
                        xs = np.clip(np.rint(pts[:, 0]).astype(np.intp), 0, bw - 1)
                        ys = np.clip(np.rint(pts[:, 1]).astype(np.intp), 0, bh - 1)
                        score = float(np.mean(barrier_map[ys, xs]))
                        tol = simplification * (1.35 - 0.85 * float(np.clip(score, 0.0, 1.0)))

                    simp_line = line.simplify(tol, preserve_topology=True)
                    s_pts = np.asarray(
                        simp_line.coords if (not simp_line.is_empty and len(simp_line.coords) >= 2) else coords_t,
                        dtype=np.float64,
                    )
                    is_closed = len(s_pts) >= 4 and bool(np.allclose(s_pts[0], s_pts[-1]))
                    ctrl_cached = LineString(s_pts)

                    if smooth and not is_closed:
                        pinned_vertices.add((round(float(s_pts[0, 0]), 3), round(float(s_pts[0, 1]), 3)))
                        pinned_vertices.add((round(float(s_pts[-1, 0]), 3), round(float(s_pts[-1, 1]), 3)))

                    if smooth and ((is_closed and len(s_pts) >= 4) or (not is_closed and len(s_pts) >= 3)):
                        base_pts = s_pts[:-1] if is_closed else s_pts
                        corner_pins = self._find_sharp_corners(base_pts, closed=is_closed)
                        for ci in corner_pins:
                            pinned_vertices.add((round(float(base_pts[ci, 0]), 3), round(float(base_pts[ci, 1]), 3)))
                        smooth_pts = self.chaikin_smooth_linestring(
                            s_pts, closed=is_closed, iterations=1, pin_indices=corner_pins
                        )
                        cached = LineString(smooth_pts)
                    else:
                        cached = ctrl_cached
                    smoothed_cache[canonical] = cached
                    control_cache[canonical] = ctrl_cached

                rid_lines.append(cached)
                ctrl_lines.append(ctrl_cached)
            smoothed_borders[rid] = rid_lines
            control_borders[rid] = ctrl_lines

        # 2. Simplify frame borders once and record their pinned vertices
        frame_chains: dict[int, list[LineString]] = {}
        for rid, f_list in region_data.frame_borders.items():
            f_out: list[LineString] = []
            for f_line in f_list:
                f_simp = f_line.simplify(0.1, preserve_topology=True)
                chosen = f_simp if (not f_simp.is_empty and len(f_simp.coords) >= 2) else f_line
                f_out.append(chosen)
                if smooth:
                    for fx, fy in chosen.coords:
                        pinned_vertices.add((round(float(fx), 3), round(float(fy), 3)))
            if f_out:
                frame_chains[rid] = f_out

        # 3. Reconstruct smoothed Shapely/raster regions and pre-Chaikin SVG control partition
        seg_mat = region_data.segmented_matrix
        reconstructed = self._reconstruct_partition(
            smoothed_borders, frame_chains, region_data.regions, seg_mat, fallback_regions
        )
        if smooth:
            control_regions = self._reconstruct_partition(
                control_borders, frame_chains, region_data.regions, seg_mat, fallback_regions
            )
            self.last_svg_partition = (control_regions, control_borders, pinned_vertices)

        return reconstructed, smoothed_borders
