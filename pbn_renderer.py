"""
Raster renderer for Paint-by-Numbers results.
"""

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon

from .backend.models import ColorPalette, LabelData


class PBNRenderer:
    """
    Renders PBN regions and labels to a raster image.
    """

    def render(
        self,
        regions: dict[int, Polygon],
        labels: LabelData,
        palette: ColorPalette,
        width: int,
        height: int,
        mode: str = "colored",
        region_colors: dict[int, int] | None = None,
        shared_borders: dict[int, list[LineString]] | None = None,
        use_shared_borders: bool = True,
        draw_labels: bool = True,
        print_line_color: str = "#000000",
        print_stroke_width: float = 1.0,
    ) -> np.ndarray:
        """
        Render PBN to numpy array.

        Args:
            regions: Region ID to Polygon
            labels: Label data
            palette: Color palette
            width: Image width
            height: Image height
            mode: "colored" | "outline" | "print_svg"
            region_colors: Optional mapping of region ID to color index (0-based)
            draw_labels: Whether to draw region number labels on top of regions

        Returns:
            Rendered image in BGR format
        """
        is_colored = mode == "colored"
        is_outline_mode = mode in ("outline", "print_svg")

        # Create blank image
        if is_colored:
            canvas = np.zeros((height, width, 3), dtype=np.uint8)
        else:
            # Both "outline" and "print_svg" have white backgrounds
            canvas = np.ones((height, width, 3), dtype=np.uint8) * 255

        pr, pg, pb = self._hex_to_rgb(print_line_color)
        line_bgr = (pb, pg, pr)
        line_thickness = max(1, int(round(print_stroke_width)))

        self._fill_regions(
            canvas,
            regions,
            palette,
            is_colored,
            is_outline_mode,
            mode,
            region_colors,
            shared_borders,
            use_shared_borders,
            line_bgr=line_bgr,
            line_thickness=line_thickness,
        )

        if draw_labels:
            self._draw_labels(canvas, labels, palette, is_colored, region_colors, line_bgr=line_bgr)

        return canvas

    def _fill_regions(
        self,
        canvas: np.ndarray,
        regions: dict[int, Polygon],
        palette: ColorPalette,
        is_colored: bool,
        is_outline_mode: bool,
        mode: str,
        region_colors: dict[int, int] | None,
        shared_borders: dict[int, list[LineString]] | None,
        use_shared_borders: bool,
        line_bgr: tuple[int, int, int] = (0, 0, 0),
        line_thickness: int = 1,
    ) -> None:
        """Fill regions and draw borders on the canvas."""
        num_colors = len(palette.hex_colors)
        use_print_shared = mode == "print_svg" and use_shared_borders and bool(shared_borders)

        # Sort largest-to-smallest so enclosed islands are always drawn on top of enclosing regions
        sorted_regions = sorted(regions.items(), key=lambda item: item[1].area, reverse=True)

        # 1. Fill regions
        for region_id, polygon in sorted_regions:
            if polygon.is_empty:
                continue

            if is_colored:
                if num_colors == 0:
                    color = (0, 0, 0)
                else:
                    color_idx = (
                        region_colors[region_id] if (region_colors and region_id in region_colors) else (region_id - 1)
                    ) % num_colors
                    hex_color = palette.hex_colors[color_idx]
                    rgb = self._hex_to_rgb(hex_color)
                    color = (rgb[2], rgb[1], rgb[0])  # BGR
            else:
                color = (255, 255, 255)  # White

            # Convert polygon exterior to contour
            points = np.array(polygon.exterior.coords, dtype=np.int32)
            cv2.fillPoly(canvas, [points], color)

            # 2. Draw outlines or shared borders
            if mode == "outline" or (mode == "print_svg" and not use_print_shared):
                cv2.polylines(canvas, [points], True, line_bgr, line_thickness)
                for interior in polygon.interiors:
                    hole_pts = np.array(interior.coords, dtype=np.int32)
                    cv2.polylines(canvas, [hole_pts], True, line_bgr, line_thickness)
            elif is_colored:
                cv2.polylines(canvas, [points], True, color, 1)
                if use_shared_borders and shared_borders and region_id in shared_borders:
                    # Draw shared borders with the region color to fill raster gaps
                    for border in shared_borders[region_id]:
                        border_pts = np.array(border.coords, dtype=np.int32)
                        cv2.polylines(canvas, [border_pts], False, color, 2)

        # 2b. Draw deduplicated shared borders + outer frame as black lines in print_svg mode
        if use_print_shared and shared_borders:
            drawn_borders: set[tuple] = set()
            for borders in shared_borders.values():
                for border in borders:
                    coords = tuple(border.coords)
                    rev = tuple(reversed(coords))
                    canonical = coords if coords <= rev else rev
                    if canonical not in drawn_borders:
                        drawn_borders.add(canonical)
                        border_pts = np.array(border.coords, dtype=np.int32)
                        cv2.polylines(canvas, [border_pts], False, line_bgr, line_thickness)
            h, w = canvas.shape[:2]
            cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), line_bgr, line_thickness)

    def _draw_labels(
        self,
        canvas: np.ndarray,
        labels: LabelData,
        palette: ColorPalette,
        is_colored: bool,
        region_colors: dict[int, int] | None,
        line_bgr: tuple[int, int, int] = (0, 0, 0),
    ) -> None:
        """Draw text labels centered on their target positions."""
        for region_id, point in labels.positions.items():
            if region_id in labels.font_sizes:
                font_size = labels.font_sizes[region_id]
                x, y = int(point.x), int(point.y)

                # fontScale is roughly font_size / 24.0
                font_scale = font_size / 24.0
                text_color = (0, 0, 0) if is_colored else line_bgr

                # Determine the paint number for this region
                if region_colors and region_id in region_colors:
                    color_idx = region_colors[region_id] % len(palette.hex_colors)
                    label_text = str(region_colors[region_id] + 1)
                else:
                    # Fallback only if mapping is missing
                    color_idx = 0
                    label_text = "?"

                # Ensure visibility in colored mode
                if is_colored and palette.hex_colors:
                    hex_color = palette.hex_colors[color_idx]
                    rgb = self._hex_to_rgb(hex_color)
                    # Relative luminance: 0.299R + 0.587G + 0.114B
                    luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                    if luminance < 128:
                        text_color = (255, 255, 255)

                (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                org = (x - tw // 2, y + th // 2)

                cv2.putText(
                    canvas,
                    label_text,
                    org,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    text_color,
                    1,
                    cv2.LINE_AA,
                )

    @staticmethod
    def _hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
        """Convert #RRGGBB hex string to (R, G, B) tuple."""
        h = hex_str.lstrip("#")
        vals = [int(h[i : i + 2], 16) for i in (0, 2, 4)]
        return (vals[0], vals[1], vals[2])
