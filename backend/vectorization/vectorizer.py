"""
Vectorization module implementing contour detection, Visvalingam-Whyatt simplification,
and speckle removal.
"""

import heapq
from typing import cast

import cv2
import numpy as np
from shapely.geometry import Polygon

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
