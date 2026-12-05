"""
Printable palette chart renderer for Paint-by-Numbers templates.
"""

import cv2
import numpy as np
from shapely.geometry import Polygon

from .models import ColorPalette


def compute_color_coverage(
    regions: dict[int, Polygon],
    region_colors: dict[int, int] | None,
    color_count: int,
) -> list[float]:
    """Compute area percentage [0.0..100.0] for each palette color index."""
    if color_count <= 0:
        return []
    areas = [0.0] * color_count
    if not regions or not region_colors:
        return areas
    total_area = 0.0
    for rid, poly in regions.items():
        if poly is None or poly.is_empty:
            continue
        area = float(poly.area)
        if area <= 0.0:
            continue
        cid = region_colors.get(rid)
        if cid is not None and 0 <= cid < color_count:
            areas[cid] += area
            total_area += area
    if total_area <= 0.0:
        return [0.0] * color_count
    return [(a / total_area) * 100.0 for a in areas]


def _hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    """Convert #RRGGBB hex string to (R, G, B) tuple."""
    h = hex_str.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def render_palette_chart(
    palette: ColorPalette,
    width: int = 512,
    coverages: list[float] | None = None,
) -> np.ndarray:
    """
    Render a clean, printable BGR palette key image showing each paint pot's
    number, color swatch, hex code, RGB values, and optional area coverage %.

    Args:
        palette: ColorPalette with hex_colors and color_count
        width: Fixed chart width in pixels (default 512)
        coverages: Optional list of area percentages [0.0..100.0] per color index

    Returns:
        BGR uint8 numpy array of shape (height, width, 3)
    """
    width = max(256, int(width))
    colors = palette.hex_colors
    count = len(colors)

    if count == 0:
        canvas = np.full((64, width, 3), 255, dtype=np.uint8)
        cv2.putText(
            canvas,
            "Paint Palette (0 colors)",
            (16, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (80, 80, 80),
            1,
            cv2.LINE_AA,
        )
        return canvas

    header_h = 48
    row_h = 40
    bottom_pad = 16
    height = header_h + count * row_h + bottom_pad
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    # Header title + divider line
    title = f"Paint Palette ({count} colors)"
    cv2.putText(
        canvas,
        title,
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )
    cv2.line(canvas, (16, header_h - 4), (width - 16, header_h - 4), (200, 200, 200), 1)

    swatch_x0 = 64
    swatch_w = 60
    swatch_h = 26

    for idx, hex_color in enumerate(colors, start=1):
        y_top = header_h + (idx - 1) * row_h
        y_mid = y_top + row_h // 2

        r, g, b = _hex_to_rgb(hex_color)
        bgr = (b, g, r)

        # Paint pot number
        num_text = f"#{idx}"
        cv2.putText(
            canvas,
            num_text,
            (16, y_mid + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )

        # Color swatch with 1px dark border
        sy0 = y_mid - swatch_h // 2
        sy1 = sy0 + swatch_h
        cv2.rectangle(canvas, (swatch_x0, sy0), (swatch_x0 + swatch_w, sy1), bgr, -1)
        cv2.rectangle(canvas, (swatch_x0, sy0), (swatch_x0 + swatch_w, sy1), (51, 51, 51), 1)

        # Paint name + Hex, or Hex + RGB label
        paint_name = (
            palette.names[idx - 1]
            if (palette.names is not None and (idx - 1) < len(palette.names) and palette.names[idx - 1])
            else None
        )
        if paint_name:
            disp_name = paint_name if len(paint_name) <= 22 else f"{paint_name[:20]}.."
            info_text = f"{disp_name}  {hex_color.upper()}"
        else:
            info_text = f"{hex_color.upper()}   RGB({r}, {g}, {b})"
        cv2.putText(
            canvas,
            info_text,
            (swatch_x0 + swatch_w + 18, y_mid + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (40, 40, 40),
            1,
            cv2.LINE_AA,
        )

        # Optional right-aligned area coverage %
        if coverages is not None and (idx - 1) < len(coverages):
            pct_text = f"{coverages[idx - 1]:.1f}%"
            (tw, _), _ = cv2.getTextSize(pct_text, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            cv2.putText(
                canvas,
                pct_text,
                (max(swatch_x0 + swatch_w + 18, width - 16 - tw), y_mid + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (70, 70, 70),
                1,
                cv2.LINE_AA,
            )

        # Subtle row separator
        if idx < count:
            cv2.line(canvas, (16, y_top + row_h - 1), (width - 16, y_top + row_h - 1), (235, 235, 235), 1)

    return canvas
