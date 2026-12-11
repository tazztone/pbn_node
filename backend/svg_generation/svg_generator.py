"""
SVG generation module for creating optimized paint-by-number templates.
"""

import math
import re

from shapely.geometry import Polygon

from ..models import ColorPalette, LabelData


class SVGGenerator:
    """
    Implements SVG generation with coordinate precision, path grouping,
    color palette embedding, and tight bounding box calculation.
    """

    def __init__(self):
        """Initialize SVG generator with default parameters."""
        self.coordinate_precision = 1  # Decimal places
        self.default_stroke_width = 1
        self.default_stroke_color = "#000000"

    def generate_svg(
        self,
        regions: dict[int, Polygon],
        labels: LabelData,
        colors: ColorPalette,
        region_colors: dict[int, int] | None = None,
        shared_borders: dict[int, list] | None = None,
        use_shared_borders: bool = True,
        print_mode: bool = False,
        stroke_color: str | None = None,
        stroke_width: float | None = None,
        coverages: list[float] | None = None,
        print_width_cm: float = 0.0,
        colored_outline_opacity: float = 0.0,
        use_quadratic_curves: bool = False,
        pinned_vertices: set[tuple[float, float]] | None = None,
    ) -> str:
        """
        Generate complete SVG content.

        Args:
            regions: Dictionary of region ID to Polygon
            labels: LabelData with positions and font sizes
            colors: ColorPalette with color information
            region_colors: Mapping of region ID to color index (0-based)
            shared_borders: Dictionary mapping region IDs to lists of shared LineStrings
            use_shared_borders: Whether to use shared borders for stroke
            print_mode: If True, all fills are white and strokes are black

        Returns:
            Complete SVG as string
        """
        # Calculate viewBox
        min_x, min_y, max_x, max_y = self.calculate_viewbox(regions)
        width = max_x - min_x
        height = max_y - min_y

        # Start SVG
        svg_parts = []
        svg_parts.append('<?xml version="1.0" encoding="UTF-8"?>')
        svg_parts.append('<svg xmlns="http://www.w3.org/2000/svg" ')
        svg_parts.append(f'viewBox="{min_x:.{self.coordinate_precision}f} ')
        svg_parts.append(f"{min_y:.{self.coordinate_precision}f} ")
        svg_parts.append(f"{width:.{self.coordinate_precision}f} ")
        svg_parts.append(f'{height:.{self.coordinate_precision}f}" ')
        if print_width_cm > 0.0 and width > 0:
            w_mm = print_width_cm * 10.0
            h_mm = w_mm * (height / width)
            svg_parts.append(f'width="{w_mm:.1f}mm" ')
            svg_parts.append(f'height="{h_mm:.1f}mm">')
        else:
            svg_parts.append(f'width="{width:.{self.coordinate_precision}f}" ')
            svg_parts.append(f'height="{height:.{self.coordinate_precision}f}">')
        svg_parts.append("\n")

        eff_stroke_color = stroke_color if stroke_color is not None else self.default_stroke_color
        eff_stroke_width = stroke_width if stroke_width is not None else self.default_stroke_width
        sw_str = f"{eff_stroke_width:g}"

        # Embed color palette as comment
        svg_parts.append(self.embed_color_palette(colors, coverages=coverages))
        svg_parts.append("\n")

        # Group paths by color
        grouped_paths = self.group_paths_by_color(regions, colors, region_colors)

        # Generate paths for each color group
        hex_to_index = {hx: idx + 1 for idx, hx in enumerate(colors.hex_colors)}

        for color_hex, region_ids in grouped_paths.items():
            fill_color = "#ffffff" if print_mode else color_hex

            if print_mode:
                fill_stroke = "none" if (use_shared_borders and shared_borders) else eff_stroke_color
            else:
                fill_stroke = color_hex  # Same as fill to prevent anti-aliasing gaps

            group_sw = sw_str if print_mode else self.default_stroke_width
            stroke_width_attr = "" if fill_stroke == "none" else f' stroke-width="{group_sw}"'
            c_idx = hex_to_index.get(color_hex)
            idx_attr = f' data-color-index="{c_idx}"' if c_idx is not None else ""

            svg_parts.append(
                f'  <g fill="{fill_color}" stroke="{fill_stroke}"{stroke_width_attr} fill-rule="evenodd"{idx_attr}>\n'
            )

            for region_id in region_ids:
                if region_id in regions:
                    polygon = regions[region_id]
                    if use_quadratic_curves:
                        path_data = self._polygon_to_quadratic_path(polygon, pinned_vertices)
                    else:
                        path_data = self._polygon_to_path(polygon)
                    svg_parts.append(f'    <path d="{path_data}" />\n')

            svg_parts.append("  </g>\n")

        # Add shared borders if enabled (only in print mode to avoid black lines on colored SVG)
        if use_shared_borders and shared_borders and print_mode:
            svg_parts.append(f'  <g fill="none" stroke="{eff_stroke_color}" ')
            svg_parts.append(f'stroke-width="{sw_str}">\n')

            # Use a set to avoid drawing the same border twice
            drawn_borders = set()

            for region_id, borders in shared_borders.items():
                if region_id not in regions:
                    continue
                for border in borders:
                    # Create a hashable representation of the LineString coordinates
                    coords = tuple(border.coords)
                    # A LineString can be traversed in two directions.
                    # Sorting coordinates lexically scrambles the geometry, which is wrong.
                    # We should check both original and reversed orders.
                    rev = tuple(reversed(coords))
                    canonical_coords = coords if coords <= rev else rev

                    if canonical_coords not in drawn_borders:
                        drawn_borders.add(canonical_coords)
                        if use_quadratic_curves:
                            path_data = self._linestring_to_quadratic_path(border, pinned_vertices)
                        else:
                            path_data = self._linestring_to_path(border)
                        if path_data:
                            svg_parts.append(f'    <path d="{path_data}" />\n')

            if regions:
                prec = self.coordinate_precision
                orig_min_x = min_x + 2.0
                orig_min_y = min_y + 2.0
                orig_w = max(0.0, (max_x - 2.0) - orig_min_x)
                orig_h = max(0.0, (max_y - 2.0) - orig_min_y)
                svg_parts.append(
                    f'    <rect x="{orig_min_x:.{prec}f}" y="{orig_min_y:.{prec}f}" '
                    f'width="{orig_w:.{prec}f}" height="{orig_h:.{prec}f}" />\n'
                )

            svg_parts.append("  </g>\n")

        # Subtle region outlines in colored mode so similar adjacent tones remain distinct
        if not print_mode and colored_outline_opacity > 0.0:
            if use_shared_borders and shared_borders:
                svg_parts.append(
                    f'  <g fill="none" stroke="#000000" stroke-opacity="{colored_outline_opacity:.2f}" '
                    'stroke-width="0.8">\n'
                )
                drawn_colored: set[tuple] = set()
                for region_id, borders in shared_borders.items():
                    if region_id not in regions:
                        continue
                    for border in borders:
                        coords = tuple(border.coords)
                        rev = tuple(reversed(coords))
                        canonical = coords if coords <= rev else rev
                        if canonical not in drawn_colored:
                            drawn_colored.add(canonical)
                            if use_quadratic_curves:
                                path_data = self._linestring_to_quadratic_path(border, pinned_vertices)
                            else:
                                path_data = self._linestring_to_path(border)
                            if path_data:
                                svg_parts.append(f'    <path d="{path_data}" />\n')
                svg_parts.append("  </g>\n")
            elif regions:
                half_op = colored_outline_opacity * 0.5
                svg_parts.append(
                    f'  <g fill="none" stroke="#000000" stroke-opacity="{half_op:.2f}" stroke-width="0.8">\n'
                )
                for polygon in regions.values():
                    if use_quadratic_curves:
                        path_data = self._polygon_to_quadratic_path(polygon, pinned_vertices)
                    else:
                        path_data = self._polygon_to_path(polygon)
                    if path_data:
                        svg_parts.append(f'    <path d="{path_data}" />\n')
                svg_parts.append("  </g>\n")

        # Precompute text colors for colored mode to avoid redundant calculations per region
        color_idx_to_text_color: dict[int, str] = {}
        if not print_mode and region_colors:
            for color_idx, hex_color in enumerate(colors.hex_colors):
                h = hex_color.lstrip("#")
                rgb = [int(h[i : i + 2], 16) for i in (0, 2, 4)]
                # Relative luminance: 0.299R + 0.587G + 0.114B
                luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                color_idx_to_text_color[color_idx] = "#ffffff" if luminance < 128 else "#000000"

        # Add leader/callout lines before labels so text renders cleanly on top
        prec = self.coordinate_precision
        if labels.leader_labels:
            leader_stroke = eff_stroke_color if print_mode else "#000000"
            opacity_attr = "" if print_mode else ' stroke-opacity="0.80"'
            region_bounds = (
                [(rid, poly, poly.bounds) for rid, poly in regions.items() if poly is not None and not poly.is_empty]
                if not print_mode and region_colors
                else []
            )
            svg_parts.append(f'  <g fill="none" stroke="{leader_stroke}"{opacity_attr} stroke-width="0.6">\n')
            for region_id, anchor, text_pt, font_size in labels.iter_leader_labels():
                idx_attr = (
                    f' data-color-index="{region_colors[region_id] + 1}"'
                    if (region_colors and region_id in region_colors)
                    else ""
                )
                ax, ay = float(anchor.x), float(anchor.y)
                tx, ty = float(text_pt.x), float(text_pt.y)
                spoke_col = leader_stroke
                dot_col = leader_stroke
                if not print_mode and region_colors:
                    if region_id in region_colors:
                        dot_col = color_idx_to_text_color.get(region_colors[region_id], "#000000")
                    for h_rid, h_poly, (bx0, by0, bx1, by1) in region_bounds:
                        if bx0 <= tx <= bx1 and by0 <= ty <= by1 and h_poly.contains(text_pt):
                            if h_rid in region_colors:
                                spoke_col = color_idx_to_text_color.get(region_colors[h_rid], "#000000")
                            break
                stroke_attr = f' stroke="{spoke_col}"' if spoke_col != leader_stroke else ""
                dx, dy = tx - ax, ty - ay
                dist = math.hypot(dx, dy)
                trim = float(font_size) * 0.65
                if dist > trim + 1.0:
                    ex = tx - (dx / dist) * trim
                    ey = ty - (dy / dist) * trim
                    svg_parts.append(
                        f'    <line{idx_attr} x1="{ax:.{prec}f}" y1="{ay:.{prec}f}" '
                        f'x2="{ex:.{prec}f}" y2="{ey:.{prec}f}"{stroke_attr} />\n'
                    )
                svg_parts.append(
                    f'    <circle{idx_attr} cx="{ax:.{prec}f}" cy="{ay:.{prec}f}" r="1.0" '
                    f'fill="{dot_col}" stroke="none" />\n'
                )
            svg_parts.append("  </g>\n")

        # Add labels
        svg_parts.append('  <g font-family="Arial, sans-serif" text-anchor="middle" ')
        svg_parts.append('dominant-baseline="middle">\n')

        for region_id, position, font_size in labels.iter_all_labels():
            x = position.x
            y = position.y

            # Use color index + 1 as the label text
            label_text = str(region_id)
            text_color = eff_stroke_color if print_mode else self.default_stroke_color
            text_idx_attr = ""

            if region_colors and region_id in region_colors:
                color_idx = region_colors[region_id]
                label_text = str(color_idx + 1)
                text_idx_attr = f' data-color-index="{color_idx + 1}"'

                # For colored mode, ensure text is readable against the background
                if not print_mode:
                    text_color = color_idx_to_text_color.get(color_idx, self.default_stroke_color)

            svg_parts.append(f'    <text{text_idx_attr} x="{x:.{prec}f}" ')
            svg_parts.append(f'y="{y:.{prec}f}" ')
            svg_parts.append(f'fill="{text_color}" ')
            svg_parts.append(f'font-size="{font_size}">{label_text}</text>\n')

        seen_leader_texts: set[tuple[float, float, str]] = set()
        for region_id, _anchor, text_pt, font_size in labels.iter_leader_labels():
            x, y = float(text_pt.x), float(text_pt.y)
            label_text = str(region_id)
            text_idx_attr = ""
            if region_colors and region_id in region_colors:
                color_idx = region_colors[region_id]
                label_text = str(color_idx + 1)
                text_idx_attr = f' data-color-index="{color_idx + 1}"'

            dedup_key = (round(x, 1), round(y, 1), label_text)
            if dedup_key in seen_leader_texts:
                continue
            seen_leader_texts.add(dedup_key)

            if print_mode:
                svg_parts.append(
                    f'    <text{text_idx_attr} x="{x:.{prec}f}" y="{y:.{prec}f}" '
                    f'fill="{eff_stroke_color}" font-size="{font_size}">{label_text}</text>\n'
                )
            else:
                svg_parts.append(
                    f'    <text{text_idx_attr} x="{x:.{prec}f}" y="{y:.{prec}f}" '
                    f'fill="#000000" stroke="#ffffff" stroke-width="1.5" paint-order="stroke" '
                    f'font-size="{font_size}">{label_text}</text>\n'
                )

        svg_parts.append("  </g>\n")

        # Close SVG
        svg_parts.append("</svg>")

        return "".join(svg_parts)

    def group_paths_by_color(
        self,
        regions: dict[int, Polygon],
        colors: ColorPalette,
        region_colors: dict[int, int] | None = None,
    ) -> dict[str, list[int]]:
        """
        Group regions by color for optimization.
        """
        grouped: dict[str, list[int]] = {}
        num_colors = len(colors.hex_colors)
        if num_colors == 0:
            return grouped

        for region_id in regions:
            # Map region ID to color
            if region_colors and region_id in region_colors:
                color_idx = region_colors[region_id] % num_colors
            else:
                # Fallback to sequential modulo if no mapping exists
                color_idx = (region_id - 1) % num_colors

            color_hex = colors.hex_colors[color_idx]

            if color_hex not in grouped:
                grouped[color_hex] = []

            grouped[color_hex].append(region_id)

        return grouped

    def embed_color_palette(
        self,
        colors: ColorPalette,
        coverages: list[float] | None = None,
    ) -> str:
        """
        Generate color palette as SVG comment.

        Args:
            colors: ColorPalette with color information
            coverages: Optional list of area percentages [0.0..100.0] per color index

        Returns:
            SVG comment string with color palette
        """
        comment_parts = ["  <!-- Color Palette:\n"]

        for i, hex_color in enumerate(colors.hex_colors, 1):
            name = colors.names[i - 1] if (colors.names is not None and (i - 1) < len(colors.names)) else None
            safe_name = re.sub(r"-{2,}", "-", name) if name else None
            name_suffix = f" - {safe_name}" if safe_name else ""
            cov_suffix = f" ({coverages[i - 1]:.1f}%)" if (coverages is not None and (i - 1) < len(coverages)) else ""
            comment_parts.append(f"    {i}: {hex_color}{name_suffix}{cov_suffix}\n")

        comment_parts.append("  -->")

        return "".join(comment_parts)

    def calculate_viewbox(self, regions: dict[int, Polygon]) -> tuple[float, float, float, float]:
        """
        Calculate tight bounding box for viewBox.

        Args:
            regions: Dictionary of region ID to Polygon

        Returns:
            Tuple of (min_x, min_y, max_x, max_y)
        """
        if not regions:
            return (0.0, 0.0, 100.0, 100.0)

        min_x = float("inf")
        min_y = float("inf")
        max_x = float("-inf")
        max_y = float("-inf")

        for polygon in regions.values():
            bounds = polygon.bounds  # (minx, miny, maxx, maxy)
            min_x = min(min_x, bounds[0])
            min_y = min(min_y, bounds[1])
            max_x = max(max_x, bounds[2])
            max_y = max(max_y, bounds[3])

        # Add small padding
        padding = 2.0
        min_x -= padding
        min_y -= padding
        max_x += padding
        max_y += padding

        return (min_x, min_y, max_x, max_y)

    def _polygon_to_path(self, polygon: Polygon) -> str:
        """
        Convert Shapely polygon to SVG path data.

        Args:
            polygon: Input polygon

        Returns:
            SVG path data string
        """
        if polygon.is_empty:
            return ""

        coords = list(polygon.exterior.coords)
        if not coords:
            return ""

        prec = self.coordinate_precision

        def ring_to_path(ring_coords) -> str:
            x0, y0 = ring_coords[0][0], ring_coords[0][1]
            parts = [f"M {x0:.{prec}f},{y0:.{prec}f}"]
            for x, y in ring_coords[1:]:
                parts.append(f" L {x:.{prec}f},{y:.{prec}f}")
            parts.append(" Z")
            return "".join(parts)

        subpaths = [ring_to_path(coords)]
        for interior in polygon.interiors:
            hole_coords = list(interior.coords)
            if hole_coords:
                subpaths.append(ring_to_path(hole_coords))

        return " ".join(subpaths)

    def _linestring_to_path(self, line) -> str:
        """
        Convert Shapely LineString to SVG path data.
        """
        coords = list(line.coords)
        if not coords:
            return ""

        prec = self.coordinate_precision

        x0, y0 = coords[0][0], coords[0][1]
        path_parts = [f"M {x0:.{prec}f},{y0:.{prec}f}"]

        for x, y in coords[1:]:
            path_parts.append(f" L {x:.{prec}f},{y:.{prec}f}")

        return "".join(path_parts)

    def _open_chain_quadratic_commands(self, pts: list[tuple[float, float]], include_move: bool = True) -> str:
        """Emit exact Chaikin-limit quadratic B-spline SVG commands for an open polyline."""
        prec = self.coordinate_precision
        m = len(pts)
        if m < 2:
            return ""
        parts: list[str] = []
        if include_move:
            parts.append(f"M {pts[0][0]:.{prec}f},{pts[0][1]:.{prec}f}")
        if m == 2:
            parts.append(f" L {pts[1][0]:.{prec}f},{pts[1][1]:.{prec}f}")
            return "".join(parts)

        mx0 = 0.5 * (pts[0][0] + pts[1][0])
        my0 = 0.5 * (pts[0][1] + pts[1][1])
        parts.append(f" L {mx0:.{prec}f},{my0:.{prec}f}")
        for i in range(1, m - 1):
            cx, cy = pts[i]
            mx = 0.5 * (pts[i][0] + pts[i + 1][0])
            my = 0.5 * (pts[i][1] + pts[i + 1][1])
            parts.append(f" Q {cx:.{prec}f},{cy:.{prec}f} {mx:.{prec}f},{my:.{prec}f}")
        parts.append(f" L {pts[-1][0]:.{prec}f},{pts[-1][1]:.{prec}f}")
        return "".join(parts)

    def _closed_loop_quadratic_commands(self, pts: list[tuple[float, float]]) -> str:
        """Emit exact closed quadratic B-spline SVG commands for a closed vertex loop."""
        prec = self.coordinate_precision
        n = len(pts)
        if n < 3:
            return ""
        sx = 0.5 * (pts[-1][0] + pts[0][0])
        sy = 0.5 * (pts[-1][1] + pts[0][1])
        parts = [f"M {sx:.{prec}f},{sy:.{prec}f}"]
        for i in range(n):
            cx, cy = pts[i]
            nxt = pts[(i + 1) % n]
            mx = 0.5 * (cx + nxt[0])
            my = 0.5 * (cy + nxt[1])
            parts.append(f" Q {cx:.{prec}f},{cy:.{prec}f} {mx:.{prec}f},{my:.{prec}f}")
        parts.append(" Z")
        return "".join(parts)

    def _linestring_to_quadratic_path(
        self,
        line,
        pinned_vertices: set[tuple[float, float]] | None = None,
    ) -> str:
        """Convert Shapely LineString to an exact quadratic B-spline SVG path, respecting pinned corners."""
        raw = [(float(c[0]), float(c[1])) for c in line.coords]
        if len(raw) < 3:
            return self._linestring_to_path(line)
        is_closed = (
            len(raw) >= 4
            and math.isclose(raw[0][0], raw[-1][0], abs_tol=1e-6)
            and math.isclose(raw[0][1], raw[-1][1], abs_tol=1e-6)
        )
        pinned = pinned_vertices or set()
        if is_closed:
            pts = raw[:-1]
            pinned_idx = [i for i, p in enumerate(pts) if (round(p[0], 3), round(p[1], 3)) in pinned]
            if not pinned_idx:
                return self._closed_loop_quadratic_commands(pts)
            prec = self.coordinate_precision
            p0 = pinned_idx[0]
            rot = pts[p0:] + pts[:p0]
            n = len(pts)
            rot_pinned = [0] + [idx - p0 for idx in pinned_idx[1:]] + [n]
            parts = [f"M {rot[0][0]:.{prec}f},{rot[0][1]:.{prec}f}"]
            for a, b in zip(rot_pinned[:-1], rot_pinned[1:], strict=True):
                sub = [rot[k % n] for k in range(a, b + 1)]
                parts.append(self._open_chain_quadratic_commands(sub, include_move=False))
            parts.append(" Z")
            return "".join(parts)

        interior_pins = [i for i in range(1, len(raw) - 1) if (round(raw[i][0], 3), round(raw[i][1], 3)) in pinned]
        if not interior_pins:
            return self._open_chain_quadratic_commands(raw, include_move=True)
        bounds = [0] + interior_pins + [len(raw) - 1]
        parts = []
        for idx_b, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
            parts.append(self._open_chain_quadratic_commands(raw[a : b + 1], include_move=(idx_b == 0)))
        return "".join(parts)

    def _ring_to_quadratic_path(
        self,
        ring_coords,
        pinned_vertices: set[tuple[float, float]] | None,
    ) -> str:
        """Convert a closed polygon ring into a junction-pinned quadratic B-spline SVG subpath."""
        raw = [(float(c[0]), float(c[1])) for c in ring_coords]
        if (
            len(raw) > 1
            and math.isclose(raw[0][0], raw[-1][0], abs_tol=1e-6)
            and math.isclose(raw[0][1], raw[-1][1], abs_tol=1e-6)
        ):
            pts = raw[:-1]
        else:
            pts = raw
        n = len(pts)
        if n < 3:
            return ""

        pinned = pinned_vertices or set()
        pinned_idx = [i for i, p in enumerate(pts) if (round(p[0], 3), round(p[1], 3)) in pinned]
        if not pinned_idx:
            return self._closed_loop_quadratic_commands(pts)

        prec = self.coordinate_precision
        p0 = pinned_idx[0]
        rot = pts[p0:] + pts[:p0]
        rot_pinned = [0] + [idx - p0 for idx in pinned_idx[1:]] + [n]
        parts = [f"M {rot[0][0]:.{prec}f},{rot[0][1]:.{prec}f}"]
        for a, b in zip(rot_pinned[:-1], rot_pinned[1:], strict=True):
            sub = [rot[k % n] for k in range(a, b + 1)]
            parts.append(self._open_chain_quadratic_commands(sub, include_move=False))
        parts.append(" Z")
        return "".join(parts)

    def _polygon_to_quadratic_path(
        self,
        polygon: Polygon,
        pinned_vertices: set[tuple[float, float]] | None = None,
    ) -> str:
        """Convert Shapely Polygon to junction-pinned quadratic B-spline SVG path data."""
        if polygon.is_empty:
            return ""
        ext_coords = list(polygon.exterior.coords)
        if not ext_coords:
            return ""
        subpaths = [self._ring_to_quadratic_path(ext_coords, pinned_vertices)]
        for interior in polygon.interiors:
            hole_coords = list(interior.coords)
            if hole_coords:
                hole_path = self._ring_to_quadratic_path(hole_coords, pinned_vertices)
                if hole_path:
                    subpaths.append(hole_path)
        return " ".join(s for s in subpaths if s)
