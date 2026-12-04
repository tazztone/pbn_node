"""
Label placement module implementing Polylabel algorithm for optimal label positioning.
"""

import time

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import polylabel

from ..models import LabelData


class LabelPlacer:
    """
    Implements smart label placement using Polylabel algorithm with fallbacks
    and font size calculation based on inscribed circle radius.
    """

    def __init__(self, label_mode: str = "polylabel", lineart: np.ndarray | None = None):
        """Initialize label placer with default parameters.

        Args:
            label_mode: "polylabel" or "centroid"
            lineart: Optional edge weight map for label exclusion
        """
        self.initial_precision = 1.0
        self.min_precision = 0.01
        self.timeout_ms = 100
        self.min_region_area = 120  # pixels²
        self.min_font_size = 8
        self.tiny_font_size = 5
        self.max_font_size = 24
        self.font_size_factor = 0.6
        self.label_mode = label_mode
        self.lineart = lineart
        self._exclusion_mask: np.ndarray | None = None

        if lineart is not None:
            self._exclusion_mask = self._build_exclusion_mask(lineart)

    @staticmethod
    def _build_exclusion_mask(lineart: np.ndarray, width: int | None = None, height: int | None = None) -> np.ndarray:
        import cv2

        arr = lineart
        if width is not None and height is not None and arr.shape[:2] != (height, width):
            arr = cv2.resize(arr, (width, height), interpolation=cv2.INTER_LINEAR)
        h, w = arr.shape[:2]
        binary = (arr > 0.3).astype(np.uint8) * 255
        dilation_px = max(3, int(min(h, w) * 0.012))
        kernel = np.ones((dilation_px, dilation_px), dtype=np.uint8)
        return cv2.dilate(binary, kernel, iterations=2)

    def polylabel_placement(self, polygon: Polygon, precision: float = 1.0) -> Point:
        """
        Find visual center using polylabel algorithm.

        Polylabel finds the pole of inaccessibility - the most distant internal
        point from the polygon outline.

        Args:
            polygon: Input polygon
            precision: Precision for polylabel algorithm (higher = more accurate but slower)

        Returns:
            Point representing optimal label position
        """
        # Pre-simplify to bound vertex count; tolerance=1.0px retains visual shape
        # while reducing a 10,000-vertex polygon to ~50 vertices
        working_polygon = polygon.simplify(tolerance=1.0, preserve_topology=True)
        if not working_polygon.is_valid or working_polygon.is_empty:
            working_polygon = polygon  # fall back to original if simplification breaks it

        start_time = time.perf_counter()
        current_precision = precision

        while current_precision >= self.min_precision:
            try:
                # Check timeout
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                if elapsed_ms > self.timeout_ms:
                    # Timeout - fall back to centroid
                    return working_polygon.centroid

                # Try polylabel with current precision
                label_point = polylabel(working_polygon, tolerance=current_precision)
                return label_point

            except Exception:
                # If polylabel fails, halve precision and try again
                current_precision /= 2

                if current_precision < self.min_precision:
                    # All attempts failed - fall back to centroid
                    return working_polygon.centroid

        # Fallback to centroid
        return working_polygon.centroid

    def _find_fallback_position(self, polygon: Polygon) -> Point:
        """
        Find an alternative label position when the initial position is on an exclusion line.
        Tries the centroid first, then a grid search within the bounding box,
        and finally the representative point as a last resort.

        Args:
            polygon: Input polygon

        Returns:
            Point representing a fallback label position
        """
        if self._exclusion_mask is None:
            return polygon.representative_point()

        h, w = self._exclusion_mask.shape[:2]

        # 1. Centroid (only accept if inside polygon and not on an exclusion line)
        label_position = polygon.centroid
        px, py = int(label_position.x), int(label_position.y)
        on_exclusion = 0 <= py < h and 0 <= px < w and self._exclusion_mask[py, px] > 0
        if (not polygon.contains(label_position)) or on_exclusion:
            # 2. Grid search within bounding box for a "clear" interior point
            minx, miny, maxx, maxy = polygon.bounds
            # Sample 10x10 grid with vectorized mask filtering (cheap check first)
            xs, ys = np.linspace(minx, maxx, 10), np.linspace(miny, maxy, 10)
            gx_grid, gy_grid = np.meshgrid(xs, ys, indexing="ij")
            pts = np.stack([gx_grid.ravel(), gy_grid.ravel()], axis=1)

            # Fast NumPy filter: check image bounds and exclusion mask
            ix, iy = pts[:, 0].astype(int), pts[:, 1].astype(int)
            valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            is_clear = np.zeros(len(pts), dtype=bool)
            is_clear[valid] = self._exclusion_mask[iy[valid], ix[valid]] == 0

            found_clear = False
            # Expensive geometric check only on candidates in "clear" zones
            for cand in pts[is_clear]:
                gp = Point(cand[0], cand[1])
                if polygon.contains(gp):
                    label_position = gp
                    found_clear = True
                    break

            if not found_clear:
                # 3. Last resort: force representative_point even if on line
                label_position = polygon.representative_point()

        return label_position

    def calculate_font_size(self, polygon: Polygon) -> int:
        """
        Calculate appropriate font size for region.

        Uses formula: max(8, min(24, inscribed_circle_radius * 0.6))

        Args:
            polygon: Input polygon

        Returns:
            Font size in pixels
        """
        radius = self.inscribed_circle_radius(polygon)
        font_size = int(radius * self.font_size_factor)

        # For tiny regions, allow font size to drop further to tiny_font_size
        if polygon.area < 100:
            font_size = max(self.tiny_font_size, min(self.max_font_size, font_size))
        else:
            # Clamp to standard min/max range
            font_size = max(self.min_font_size, min(self.max_font_size, font_size))

        return font_size

    def should_skip_label(self, polygon: Polygon) -> bool:
        """
        Determine if label should be skipped for small regions.

        Args:
            polygon: Input polygon

        Returns:
            True if region is too small for a label
        """
        if polygon is None or not polygon.is_valid or polygon.is_empty:
            return True

        return bool(polygon.area < self.min_region_area)

    def inscribed_circle_radius(self, polygon: Polygon) -> float:
        """
        Calculate inscribed circle radius.

        Uses polylabel to find the pole of inaccessibility, which gives us
        the center and radius of the largest inscribed circle.

        Args:
            polygon: Input polygon

        Returns:
            Radius of largest inscribed circle in pixels
        """
        # Pre-simplify to bound vertex count for speed
        working_polygon = polygon.simplify(tolerance=1.0, preserve_topology=True)
        if not working_polygon.is_valid or working_polygon.is_empty:
            working_polygon = polygon

        try:
            # Polylabel returns the center of the largest inscribed circle
            center = polylabel(working_polygon, tolerance=1.0)

            # Calculate distance to nearest edge (exterior or interior hole)
            radius = center.distance(working_polygon.boundary)

            return float(radius)
        except Exception:
            # Fallback: estimate from area
            # For a circle: area = π * r²
            # So r = sqrt(area / π)
            estimated_radius = np.sqrt(working_polygon.area / np.pi)
            return float(estimated_radius)

    def place_labels(
        self, regions: dict[int, Polygon], width: int | None = None, height: int | None = None
    ) -> LabelData:
        """
        Complete label placement pipeline.

        Args:
            regions: Dictionary of region ID to Polygon
            width: Optional image width to prevent edge cut-offs
            height: Optional image height to prevent edge cut-offs

        Returns:
            LabelData with positions, font sizes, and skipped regions
        """
        positions = {}
        font_sizes = {}
        skipped_regions = set()
        placed_coords: list[tuple[float, float, int]] = []

        # Ensure exclusion mask matches target image dimensions
        if (
            self.lineart is not None
            and width is not None
            and height is not None
            and (self._exclusion_mask is None or self._exclusion_mask.shape[:2] != (height, width))
        ):
            self._exclusion_mask = self._build_exclusion_mask(self.lineart, width=width, height=height)

        # Prioritize larger regions so small neighboring specks cannot steal their label slot
        sorted_regions = sorted(
            regions.items(),
            key=lambda item: item[1].area if (item[1] is not None and not item[1].is_empty) else -1.0,
            reverse=True,
        )

        for region_id, polygon in sorted_regions:
            # Check if region is too small for standard placement
            is_too_small = self.should_skip_label(polygon)

            # Find optimal label position
            try:
                label_position = None
                polylabel_pt = None

                if not is_too_small:
                    if self.label_mode == "polylabel":
                        polylabel_pt = self.polylabel_placement(polygon, self.initial_precision)
                        label_position = polylabel_pt
                    else:
                        label_position = polygon.centroid
                else:
                    # Fallback for small regions (80-120 px²): use centroid or representative_point
                    # Discard anything under 80 px² entirely
                    if polygon is not None and polygon.is_valid and not polygon.is_empty and polygon.area >= 80:
                        label_position = polygon.centroid
                    else:
                        skipped_regions.add(region_id)
                        continue

                # Verify position is within polygon
                if label_position is None or not polygon.contains(label_position):
                    label_position = polygon.representative_point()

                # Verify position is not on an edge (Phase 2 No-Fly Zone)
                if self._exclusion_mask is not None:
                    px, py = int(label_position.x), int(label_position.y)
                    h, w = self._exclusion_mask.shape[:2]
                    if 0 <= py < h and 0 <= px < w and self._exclusion_mask[py, px] > 0:
                        # Position is on a line! Try fallback chain
                        label_position = self._find_fallback_position(polygon)

                # Calculate font size (reuse polylabel_pt when available to avoid duplicate call)
                if is_too_small:
                    font_size = self.tiny_font_size
                elif polylabel_pt is not None:
                    radius = float(polylabel_pt.distance(polygon.boundary))
                    fs = int(radius * self.font_size_factor)
                    min_fs = self.tiny_font_size if polygon.area < 100 else self.min_font_size
                    font_size = max(min_fs, min(self.max_font_size, fs))
                else:
                    font_size = self.calculate_font_size(polygon)

                # Keep labels away from image edges ONLY if clamping stays inside the polygon
                fpx, fpy = float(label_position.x), float(label_position.y)
                if width is not None and height is not None:
                    margin = max(15, int(font_size * 1.2))
                    if width > 2 * margin and height > 2 * margin:
                        clamped_x = max(margin, min(width - margin, fpx))
                        clamped_y = max(margin, min(height - margin, fpy))
                        clamped_pt = Point(clamped_x, clamped_y)
                        if polygon.contains(clamped_pt):
                            fpx, fpy = clamped_x, clamped_y
                            label_position = clamped_pt

                # Prevent label overlapping/clumping with font-size-proportional spacing
                is_overlapping = False
                for ox, oy, ofs in placed_coords:
                    min_dist = max(10.0, (font_size + ofs) * 0.9)
                    if np.hypot(fpx - ox, fpy - oy) < min_dist:
                        is_overlapping = True
                        break

                if is_overlapping:
                    skipped_regions.add(region_id)
                    continue

                positions[region_id] = label_position
                font_sizes[region_id] = font_size
                placed_coords.append((fpx, fpy, font_size))

            except Exception:
                # Skip this region if placement fails
                skipped_regions.add(region_id)

        return LabelData(positions=positions, font_sizes=font_sizes, skipped_regions=skipped_regions)
