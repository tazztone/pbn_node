"""
Label placement module implementing Polylabel algorithm for optimal label positioning.
"""

import math
import time

import cv2
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import polylabel

from ..models import LabelData


class LabelPlacer:
    """
    Implements smart label placement using Polylabel algorithm with fallbacks
    and font size calculation based on inscribed circle radius.
    """

    def __init__(
        self,
        label_mode: str = "polylabel",
        lineart: np.ndarray | None = None,
        numbers_density: float = 1.0,
        enable_leader_lines: bool = True,
    ):
        """Initialize label placer with default parameters.

        Args:
            label_mode: "polylabel" or "centroid"
            lineart: Optional edge weight map for label exclusion
            numbers_density: Controls repeated labels in large/winding regions (0 = off)
            enable_leader_lines: Place callout/leader labels for small skipped regions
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
        self.numbers_density = float(numbers_density)
        self.enable_leader_lines = enable_leader_lines
        self._exclusion_mask: np.ndarray | None = None

        if lineart is not None:
            self._exclusion_mask = self._build_exclusion_mask(lineart)

    @staticmethod
    def _build_exclusion_mask(lineart: np.ndarray, width: int | None = None, height: int | None = None) -> np.ndarray:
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

    def _compute_local_dt(
        self,
        polygon: Polygon,
        width: int | None = None,
        height: int | None = None,
    ) -> tuple[np.ndarray, float, float, float] | None:
        """
        Rasterize polygon (with holes) into a bounded local grid (<= 256px) and compute
        its Euclidean distance transform in original image pixel units.
        """
        if polygon is None or polygon.is_empty:
            return None
        minx, miny, maxx, maxy = polygon.bounds
        bw = maxx - minx
        bh = maxy - miny
        if bw <= 1e-3 or bh <= 1e-3:
            return None

        scale = min(1.0, 256.0 / max(bw, bh))
        gw = max(2, int(math.ceil(bw * scale)) + 1)
        gh = max(2, int(math.ceil(bh * scale)) + 1)
        # 1px zero border ensures distanceTransform always sees exterior background
        # even when the polygon fills its entire bounding box (e.g. a rectangle).
        mask = np.zeros((gh + 2, gw + 2), dtype=np.uint8)

        ext = np.asarray(polygon.exterior.coords, dtype=np.float64)
        ext_local = (
            np.rint(np.column_stack(((ext[:, 0] - minx) * scale, (ext[:, 1] - miny) * scale))).astype(np.int32) + 1
        )
        cv2.fillPoly(mask, [ext_local], 255)

        for interior in polygon.interiors:
            hole = np.asarray(interior.coords, dtype=np.float64)
            if len(hole) >= 3:
                hole_local = (
                    np.rint(np.column_stack(((hole[:, 0] - minx) * scale, (hole[:, 1] - miny) * scale))).astype(
                        np.int32
                    )
                    + 1
                )
                cv2.fillPoly(mask, [hole_local], 0)

        if not np.any(mask):
            return None

        dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)[1:-1, 1:-1].astype(np.float32) / float(scale)

        if self._exclusion_mask is not None:
            eh, ew = self._exclusion_mask.shape[:2]
            xs = np.clip(np.rint(minx + (np.arange(gw, dtype=np.float32) + 0.5) / scale).astype(np.intp), 0, ew - 1)
            ys = np.clip(np.rint(miny + (np.arange(gh, dtype=np.float32) + 0.5) / scale).astype(np.intp), 0, eh - 1)
            excl = self._exclusion_mask[np.ix_(ys, xs)] > 0
            dt[excl] = 0.0

        return dt, float(minx), float(miny), float(scale)

    @staticmethod
    def _overlap_radii(font_size: int, other_font_size: int) -> tuple[float, float]:
        """Return glyph-proportionate half-extent collision distances (dx, dy)."""
        min_dx = max(7.0, 0.65 * (font_size + other_font_size) + 2.0)
        min_dy = max(6.0, 0.48 * (font_size + other_font_size) + 2.0)
        return min_dx, min_dy

    @staticmethod
    def _is_overlapping(
        px: float,
        py: float,
        font_size: int,
        placed_coords: list[tuple[float, float, int]],
    ) -> bool:
        for ox, oy, ofs in placed_coords:
            min_dx, min_dy = LabelPlacer._overlap_radii(font_size, ofs)
            if abs(px - ox) < min_dx and abs(py - oy) < min_dy:
                return True
        return False

    def _find_non_overlapping_position(
        self,
        polygon: Polygon,
        font_size: int,
        placed_coords: list[tuple[float, float, int]],
        width: int | None = None,
        height: int | None = None,
    ) -> tuple[Point, float] | None:
        """
        Nudge a colliding label along the polygon's distance-transform ridge to the
        deepest interior point clear of all already-placed labels.
        """
        local = self._compute_local_dt(polygon, width=width, height=height)
        if local is None:
            return None
        dt, minx, miny, scale = local
        gh, gw = dt.shape
        maxx = minx + gw / scale
        maxy = miny + gh / scale

        for ox, oy, ofs in placed_coords:
            min_dx, min_dy = self._overlap_radii(font_size, ofs)
            if ox < minx - min_dx or ox > maxx + min_dx or oy < miny - min_dy or oy > maxy + min_dy:
                continue
            lx = int(round((ox - minx) * scale))
            ly = int(round((oy - miny) * scale))
            rx_px = max(1, int(math.ceil(min_dx * scale)))
            ry_px = max(1, int(math.ceil(min_dy * scale)))
            cv2.rectangle(dt, (lx - rx_px, ly - ry_px), (lx + rx_px, ly + ry_px), 0.0, -1)

        max_val = float(dt.max())
        if max_val < max(2.0, font_size * 0.35):
            return None

        ly, lx = np.unravel_index(int(np.argmax(dt)), dt.shape)
        cand = Point(minx + (float(lx) + 0.5) / scale, miny + (float(ly) + 0.5) / scale)
        if not polygon.contains(cand):
            return None
        if self._is_overlapping(cand.x, cand.y, font_size, placed_coords):
            return None
        return cand, max_val

    @staticmethod
    def _resolve_scale(width: int | None, height: int | None) -> float:
        """Compute resolution scale factor relative to a 1024px baseline."""
        if width is None or height is None or width <= 0 or height <= 0:
            return 1.0
        geom_dim = math.sqrt(float(width) * float(height))
        if geom_dim < 450.0:
            return 1.0
        return max(0.5, min(3.0, geom_dim / 1024.0))

    def _place_extra_labels(
        self,
        polygon: Polygon,
        primary_pos: Point,
        placed_coords: list[tuple[float, float, int]],
        width: int | None = None,
        height: int | None = None,
        min_font_size: int | None = None,
        max_font_size: int | None = None,
    ) -> list[tuple[Point, int]]:
        """
        Place well-spaced secondary labels in large or winding regions using
        iterative distance-transform maxima.
        """
        eff_min_fs = min_font_size if min_font_size is not None else self.min_font_size
        eff_max_fs = max_font_size if max_font_size is not None else self.max_font_size
        local = self._compute_local_dt(polygon, width=width, height=height)
        if local is None:
            return []
        dt, minx, miny, scale = local
        gh, gw = dt.shape
        maxx = minx + gw / scale
        maxy = miny + gh / scale

        min_dim = (
            float(min(width, height))
            if (width is not None and height is not None)
            else float(max(maxx - minx, maxy - miny))
        )
        spacing = max(80.0, min_dim * 0.22) / self.numbers_density
        min_peak_radius = max(6.0, (eff_min_fs / self.font_size_factor) * 0.8)
        max_extra = min(8, max(1, int(round(4.0 * self.numbers_density))))

        # Respect image edge margins
        if width is not None and height is not None:
            margin = max(15, int(eff_min_fs * 1.2))
            if width > 2 * margin and height > 2 * margin:
                xs = minx + (np.arange(gw, dtype=np.float32) + 0.5) / scale
                ys = miny + (np.arange(gh, dtype=np.float32) + 0.5) / scale
                dt[:, (xs < margin) | (xs > width - margin)] = 0.0
                dt[(ys < margin) | (ys > height - margin), :] = 0.0

        # Mask out spacing disk around primary label and collision disks around all other placed labels
        px0 = int(round((primary_pos.x - minx) * scale))
        py0 = int(round((primary_pos.y - miny) * scale))
        cv2.circle(dt, (px0, py0), max(1, int(math.ceil(spacing * scale))), 0.0, -1)

        for ox, oy, ofs in placed_coords:
            min_dx, min_dy = self._overlap_radii(eff_max_fs, ofs)
            if ox < minx - min_dx or ox > maxx + min_dx or oy < miny - min_dy or oy > maxy + min_dy:
                continue
            lx = int(round((ox - minx) * scale))
            ly = int(round((oy - miny) * scale))
            rx_px = max(1, int(math.ceil(min_dx * scale)))
            ry_px = max(1, int(math.ceil(min_dy * scale)))
            cv2.rectangle(dt, (lx - rx_px, ly - ry_px), (lx + rx_px, ly + ry_px), 0.0, -1)

        extras: list[tuple[Point, int]] = []
        spacing_px = max(1, int(math.ceil(spacing * scale)))
        for _ in range(max_extra):
            peak = float(dt.max())
            if peak < min_peak_radius:
                break
            ly, lx = np.unravel_index(int(np.argmax(dt)), dt.shape)
            cv2.circle(dt, (int(lx), int(ly)), spacing_px, 0.0, -1)

            cand = Point(minx + (float(lx) + 0.5) / scale, miny + (float(ly) + 0.5) / scale)
            if not polygon.contains(cand):
                continue
            sec_fs = max(eff_min_fs, min(eff_max_fs, int(peak * self.font_size_factor)))
            if self._is_overlapping(cand.x, cand.y, sec_fs, placed_coords):
                continue
            extras.append((cand, sec_fs))
            placed_coords.append((float(cand.x), float(cand.y), sec_fs))

        return extras

    def place_labels(
        self,
        regions: dict[int, Polygon],
        width: int | None = None,
        height: int | None = None,
        region_colors: dict[int, int] | None = None,
    ) -> LabelData:
        """
        Complete label placement pipeline.

        Args:
            regions: Dictionary of region ID to Polygon
            width: Optional image width to prevent edge cut-offs
            height: Optional image height to prevent edge cut-offs
            region_colors: Optional region ID -> 0-based color index map for grouping nearby callouts

        Returns:
            LabelData with positions, font sizes, skipped regions, and extra/leader labels
        """
        positions = {}
        font_sizes = {}
        skipped_regions = set()
        extra_labels: dict[int, list[tuple[Point, int]]] = {}
        placed_coords: list[tuple[float, float, int]] = []

        # Ensure exclusion mask matches target image dimensions
        if (
            self.lineart is not None
            and width is not None
            and height is not None
            and (self._exclusion_mask is None or self._exclusion_mask.shape[:2] != (height, width))
        ):
            self._exclusion_mask = self._build_exclusion_mask(self.lineart, width=width, height=height)

        res_scale = self._resolve_scale(width, height)
        area_scale = res_scale * res_scale
        eff_min_area = self.min_region_area * area_scale
        eff_tiny_area = 80.0 * area_scale
        eff_small_font_area = 100.0 * area_scale
        eff_min_fs = max(4, int(round(self.min_font_size * res_scale)))
        eff_tiny_fs = max(4, int(round(self.tiny_font_size * res_scale)))
        eff_max_fs = max(eff_min_fs, int(round(self.max_font_size * res_scale)))
        min_legible_radius = max(3.5, eff_tiny_fs * 0.65)

        # Prioritize larger regions so small neighboring specks cannot steal their label slot
        sorted_regions = sorted(
            regions.items(),
            key=lambda item: item[1].area if (item[1] is not None and not item[1].is_empty) else -1.0,
            reverse=True,
        )

        for region_id, polygon in sorted_regions:
            # Check if region is too small for standard placement
            is_too_small = polygon is None or not polygon.is_valid or polygon.is_empty or polygon.area < eff_min_area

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
                    # Fallback for small regions (scaled 80-120 px²): use centroid or representative_point
                    # Discard anything under scaled 80 px² entirely
                    if (
                        polygon is not None
                        and polygon.is_valid
                        and not polygon.is_empty
                        and polygon.area >= eff_tiny_area
                    ):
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

                # Check inscribed radius: skip stamping overflowing numbers on ultra-thin features
                radius = (
                    float(polylabel_pt.distance(polygon.boundary))
                    if polylabel_pt is not None
                    else self.inscribed_circle_radius(polygon)
                )
                if radius < min_legible_radius:
                    skipped_regions.add(region_id)
                    continue

                # Calculate font size from inscribed radius
                if is_too_small:
                    font_size = eff_tiny_fs
                else:
                    fs = int(radius * self.font_size_factor)
                    min_fs = eff_tiny_fs if polygon.area < eff_small_font_area else eff_min_fs
                    font_size = max(min_fs, min(eff_max_fs, fs))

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

                # Prevent label overlapping/clumping with glyph-proportionate AABB spacing;
                # nudge along the polygon's distance-transform ridge, then retry with shrunk font
                if self._is_overlapping(fpx, fpy, font_size, placed_coords):
                    nudged = self._find_non_overlapping_position(
                        polygon, font_size, placed_coords, width=width, height=height
                    )
                    if nudged is not None:
                        label_position, _ = nudged
                        fpx, fpy = float(label_position.x), float(label_position.y)
                    elif font_size > eff_tiny_fs:
                        shrunk_fs = eff_tiny_fs
                        if not self._is_overlapping(fpx, fpy, shrunk_fs, placed_coords):
                            font_size = shrunk_fs
                        else:
                            nudged_small = self._find_non_overlapping_position(
                                polygon, shrunk_fs, placed_coords, width=width, height=height
                            )
                            if nudged_small is None:
                                skipped_regions.add(region_id)
                                continue
                            label_position, _ = nudged_small
                            fpx, fpy = float(label_position.x), float(label_position.y)
                            font_size = shrunk_fs
                    else:
                        skipped_regions.add(region_id)
                        continue

                positions[region_id] = label_position
                font_sizes[region_id] = font_size
                placed_coords.append((fpx, fpy, font_size))

                # Place secondary labels inside genuinely large/winding regions
                if self.numbers_density > 0.0 and not is_too_small:
                    try:
                        img_area = float(width * height) if (width is not None and height is not None) else 0.0
                        min_extra_area = max(4000.0 * area_scale, (img_area * 0.015) / self.numbers_density)
                        if polygon.area >= min_extra_area:
                            extras = self._place_extra_labels(
                                polygon,
                                label_position,
                                placed_coords,
                                width=width,
                                height=height,
                                min_font_size=eff_min_fs,
                                max_font_size=eff_max_fs,
                            )
                            if extras:
                                extra_labels[region_id] = extras
                    except Exception:
                        pass

            except Exception:
                # Skip this region if placement fails
                skipped_regions.add(region_id)

        leader_labels: dict[int, tuple[Point, Point, int]] = {}
        if self.enable_leader_lines and skipped_regions:
            min_leader_area = max(48.0, 64.0 * area_scale)
            min_leader_width = 2.2 * res_scale
            host_area_floor = 300.0 * area_scale
            host_polys = [
                (rid, poly, poly.bounds)
                for rid, poly in sorted_regions
                if poly is not None and not poly.is_empty and poly.is_valid and poly.area >= host_area_floor
            ]
            if host_polys:
                margin = max(12, int(eff_tiny_fs * 1.2))
                radii = (18.0 * res_scale, 28.0 * res_scale, 40.0 * res_scale)
                angles = [i * (math.pi / 8.0) for i in range(16)]
                excl_h, excl_w = self._exclusion_mask.shape[:2] if self._exclusion_mask is not None else (0, 0)
                min_b_dist = eff_tiny_fs * 0.7

                # Group nearby same-color callouts onto one shared number (up to 4 spokes)
                color_hubs: dict[int, list[tuple[Point, list[float]]]] = {}
                max_spokes_per_hub = 4
                max_shared_dist = 55.0 * res_scale
                min_shared_dist = eff_tiny_fs * 1.1
                min_spoke_angle_sep = math.radians(22.0)

                skipped_sorted = sorted(
                    skipped_regions,
                    key=lambda rid: (
                        regions[rid].area if (regions.get(rid) is not None and not regions[rid].is_empty) else -1.0
                    ),
                    reverse=True,
                )
                for rid in skipped_sorted:
                    poly = regions.get(rid)
                    if poly is None or not poly.is_valid or poly.is_empty or poly.area < min_leader_area:
                        continue
                    approx_width = 2.0 * poly.area / max(poly.length, 1e-6)
                    if approx_width < min_leader_width:
                        continue
                    try:
                        anchor = poly.representative_point()
                    except Exception:
                        continue

                    c_idx = region_colors.get(rid) if region_colors is not None else None
                    if c_idx is not None and c_idx in color_hubs:
                        best_hub: tuple[Point, list[float], float] | None = None
                        best_hub_dist = float("inf")
                        for hub_pt, spoke_angles in color_hubs[c_idx]:
                            if len(spoke_angles) >= max_spokes_per_hub or poly.contains(hub_pt):
                                continue
                            dist = math.hypot(anchor.x - hub_pt.x, anchor.y - hub_pt.y)
                            if dist < min_shared_dist or dist > max_shared_dist or dist >= best_hub_dist:
                                continue
                            ang = math.atan2(anchor.y - hub_pt.y, anchor.x - hub_pt.x)
                            if any(
                                abs((ang - prev + math.pi) % (2.0 * math.pi) - math.pi) < min_spoke_angle_sep
                                for prev in spoke_angles
                            ):
                                continue
                            best_hub = (hub_pt, spoke_angles, ang)
                            best_hub_dist = dist
                        if best_hub is not None:
                            hub_pt, spoke_angles, ang = best_hub
                            leader_labels[rid] = (anchor, hub_pt, eff_tiny_fs)
                            spoke_angles.append(ang)
                            skipped_regions.discard(rid)
                            continue

                    best_pt: Point | None = None
                    best_score = float("-inf")
                    for r in radii:
                        for ang in angles:
                            tx = float(anchor.x) + r * math.cos(ang)
                            ty = float(anchor.y) + r * math.sin(ang)
                            if width is not None and height is not None:
                                if tx < margin or tx > width - margin or ty < margin or ty > height - margin:
                                    continue
                            if self._exclusion_mask is not None:
                                ix, iy = int(round(tx)), int(round(ty))
                                if 0 <= iy < excl_h and 0 <= ix < excl_w and self._exclusion_mask[iy, ix] > 0:
                                    continue
                            if self._is_overlapping(tx, ty, eff_tiny_fs, placed_coords):
                                continue
                            cand_pt = Point(tx, ty)
                            if poly.contains(cand_pt):
                                continue
                            for h_rid, h_poly, (bx0, by0, bx1, by1) in host_polys:
                                if h_rid == rid or tx < bx0 or tx > bx1 or ty < by0 or ty > by1:
                                    continue
                                if not h_poly.contains(cand_pt):
                                    continue
                                b_dist = float(cand_pt.distance(h_poly.boundary))
                                if b_dist < min_b_dist:
                                    continue
                                score = min(b_dist, 20.0) - 0.15 * r
                                if score > best_score:
                                    best_score = score
                                    best_pt = cand_pt
                                break

                    if best_pt is not None:
                        leader_labels[rid] = (anchor, best_pt, eff_tiny_fs)
                        placed_coords.append((float(best_pt.x), float(best_pt.y), eff_tiny_fs))
                        skipped_regions.discard(rid)
                        if c_idx is not None:
                            ang = math.atan2(anchor.y - best_pt.y, anchor.x - best_pt.x)
                            color_hubs.setdefault(c_idx, []).append((best_pt, [ang]))

        return LabelData(
            positions=positions,
            font_sizes=font_sizes,
            skipped_regions=skipped_regions,
            extra_labels=extra_labels,
            leader_labels=leader_labels,
        )
