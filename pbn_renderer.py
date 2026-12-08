"""
Raster renderer for Paint-by-Numbers results.
"""

import math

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
        source_width: int | None = None,
        source_height: int | None = None,
        colored_outline_opacity: float = 0.0,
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
        ss = 2 if (is_colored and max(width, height) <= 2048) else 1
        if is_colored:
            fill_canvas = np.zeros((height * ss, width * ss, 3), dtype=np.uint8)
        else:
            # Both "outline" and "print_svg" have white backgrounds
            fill_canvas = np.ones((height, width, 3), dtype=np.uint8) * 255

        scale_x = width / float(source_width) if (source_width is not None and source_width > 0) else 1.0
        scale_y = height / float(source_height) if (source_height is not None and source_height > 0) else 1.0
        scale_avg = 0.5 * (scale_x + scale_y)

        pr, pg, pb = self._hex_to_rgb(print_line_color)
        line_bgr = (pb, pg, pr)
        line_thickness = max(1, int(round(print_stroke_width * scale_avg)))
        shared_border_thickness = max(2, int(round(2.0 * scale_avg)))

        self._fill_regions(
            fill_canvas,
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
            scale_x=scale_x * ss,
            scale_y=scale_y * ss,
            shared_border_thickness=shared_border_thickness,
            colored_outline_opacity=0.0,
        )

        if ss > 1:
            canvas = cv2.resize(fill_canvas, (width, height), interpolation=cv2.INTER_AREA)
        else:
            canvas = fill_canvas

        if is_colored and colored_outline_opacity > 0.0:
            self._draw_colored_outlines(
                canvas,
                regions,
                shared_borders,
                use_shared_borders,
                scale_x=scale_x,
                scale_y=scale_y,
                colored_outline_opacity=colored_outline_opacity,
            )

        if draw_labels:
            self._draw_labels(
                canvas,
                labels,
                palette,
                is_colored,
                region_colors,
                line_bgr=line_bgr,
                scale_x=scale_x,
                scale_y=scale_y,
            )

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
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        shared_border_thickness: int = 2,
        colored_outline_opacity: float = 0.0,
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
            points = self._coords_to_int(polygon.exterior.coords, scale_x, scale_y)
            cv2.fillPoly(canvas, [points], color)

            # 2. Draw outlines or shared borders
            if mode == "outline" or (mode == "print_svg" and not use_print_shared):
                cv2.polylines(canvas, [points], True, line_bgr, line_thickness)
                for interior in polygon.interiors:
                    hole_pts = self._coords_to_int(interior.coords, scale_x, scale_y)
                    cv2.polylines(canvas, [hole_pts], True, line_bgr, line_thickness)
            elif is_colored:
                cv2.polylines(canvas, [points], True, color, 1)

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
                        border_pts = self._coords_to_int(border.coords, scale_x, scale_y)
                        cv2.polylines(canvas, [border_pts], False, line_bgr, line_thickness)
            h, w = canvas.shape[:2]
            cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), line_bgr, line_thickness)

        # 2c. Optional subtle region outlines in colored mode
        if is_colored and colored_outline_opacity > 0.0:
            self._draw_colored_outlines(
                canvas,
                regions,
                shared_borders,
                use_shared_borders,
                scale_x=scale_x,
                scale_y=scale_y,
                colored_outline_opacity=colored_outline_opacity,
            )

    def _draw_colored_outlines(
        self,
        canvas: np.ndarray,
        regions: dict[int, Polygon],
        shared_borders: dict[int, list[LineString]] | None,
        use_shared_borders: bool,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        colored_outline_opacity: float = 0.0,
    ) -> None:
        """Draw subtle semi-transparent region outlines in colored mode."""
        sorted_regions = sorted(regions.items(), key=lambda item: item[1].area, reverse=True)
        overlay = canvas.copy()
        outline_thickness = max(1, int(round(0.5 * (scale_x + scale_y))))
        if use_shared_borders and shared_borders:
            alpha = float(colored_outline_opacity)
            drawn_colored: set[tuple] = set()
            for borders in shared_borders.values():
                for border in borders:
                    coords = tuple(border.coords)
                    rev = tuple(reversed(coords))
                    canonical = coords if coords <= rev else rev
                    if canonical not in drawn_colored:
                        drawn_colored.add(canonical)
                        border_pts = self._coords_to_int(border.coords, scale_x, scale_y)
                        cv2.polylines(overlay, [border_pts], False, (0, 0, 0), outline_thickness, cv2.LINE_AA)
        else:
            alpha = float(colored_outline_opacity) * 0.5
            for _rid, polygon in sorted_regions:
                if polygon.is_empty:
                    continue
                pts = self._coords_to_int(polygon.exterior.coords, scale_x, scale_y)
                cv2.polylines(overlay, [pts], True, (0, 0, 0), outline_thickness, cv2.LINE_AA)
                for interior in polygon.interiors:
                    hole_pts = self._coords_to_int(interior.coords, scale_x, scale_y)
                    cv2.polylines(overlay, [hole_pts], True, (0, 0, 0), outline_thickness, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, dst=canvas)

    def _draw_labels(
        self,
        canvas: np.ndarray,
        labels: LabelData,
        palette: ColorPalette,
        is_colored: bool,
        region_colors: dict[int, int] | None,
        line_bgr: tuple[int, int, int] = (0, 0, 0),
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ) -> None:
        """Draw text labels centered on their target positions."""
        scale_avg = 0.5 * (scale_x + scale_y)
        text_thickness = max(1, int(round(scale_avg)))
        for region_id, point, font_size in labels.iter_all_labels():
            x, y = round(point.x * scale_x), round(point.y * scale_y)

            # fontScale is roughly font_size / 24.0
            font_scale = (font_size * scale_avg) / 24.0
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

            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness)
            org = (x - tw // 2, y + th // 2)

            cv2.putText(
                canvas,
                label_text,
                org,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                text_color,
                text_thickness,
                cv2.LINE_AA,
            )

        # Draw leader/callout spokes first, then deduplicated hub numbers
        h_c, w_c = canvas.shape[:2]
        leader_color = (0, 0, 0) if is_colored else line_bgr
        leader_lw = max(1, int(round(0.6 * scale_avg)))
        dot_r = max(1, int(round(1.5 * scale_avg)))
        leader_texts: dict[tuple[int, int, str], int] = {}
        for region_id, anchor, text_pt, font_size in labels.iter_leader_labels():
            ax, ay = round(anchor.x * scale_x), round(anchor.y * scale_y)
            tx, ty = round(text_pt.x * scale_x), round(text_pt.y * scale_y)
            dx, dy = float(tx - ax), float(ty - ay)
            dist = math.hypot(dx, dy)
            trim = font_size * 0.65 * scale_avg
            if dist > trim + 1.0:
                ex = round(tx - (dx / dist) * trim)
                ey = round(ty - (dy / dist) * trim)
                cv2.line(canvas, (ax, ay), (ex, ey), leader_color, leader_lw, cv2.LINE_AA)
            cv2.circle(canvas, (ax, ay), dot_r, leader_color, -1, cv2.LINE_AA)

            if region_colors and region_id in region_colors and palette.hex_colors:
                label_text = str(region_colors[region_id] + 1)
            else:
                label_text = "?"
            leader_texts.setdefault((tx, ty, label_text), font_size)

        for (tx, ty, label_text), font_size in leader_texts.items():
            if is_colored and 0 <= ty < h_c and 0 <= tx < w_c:
                b, g, r = [int(v) for v in canvas[ty, tx]]
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                t_color = (255, 255, 255) if lum < 128 else (0, 0, 0)
            else:
                t_color = leader_color

            font_scale = (font_size * scale_avg) / 24.0
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness)
            org = (tx - tw // 2, ty + th // 2)
            cv2.putText(
                canvas,
                label_text,
                org,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                t_color,
                text_thickness,
                cv2.LINE_AA,
            )

    @staticmethod
    def _coords_to_int(coords, scale_x: float = 1.0, scale_y: float = 1.0) -> np.ndarray:
        """Scale and round floating-point geometry coordinates to nearest integer pixels."""
        arr = np.asarray(coords, dtype=np.float64)
        if scale_x != 1.0 or scale_y != 1.0:
            arr = arr.copy()
            arr[:, 0] *= scale_x
            arr[:, 1] *= scale_y
        return np.rint(arr).astype(np.int32)

    @staticmethod
    def _hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
        """Convert #RRGGBB hex string to (R, G, B) tuple."""
        h = hex_str.lstrip("#")
        vals = [int(h[i : i + 2], 16) for i in (0, 2, 4)]
        return (vals[0], vals[1], vals[2])
