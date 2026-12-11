"""
Diagnostic overlay renderer for Paint-by-Number evaluation.
Produces focused visual overlays: summary, color_error, paintability, gaps_and_edges.
"""

import math
from typing import Literal

import cv2
import numpy as np
from shapely.geometry import Polygon
from skimage.color import deltaE_ciede2000

from ..models import SVGResult
from ..utils.color import cv_to_std_lab
from .advisor import EvaluationReport
from .metrics import LINEART_EDGE_THRESHOLD, _rasterize_colored_regions, _rasterize_fill_mask, _resolve_working_size

OverlayMode = Literal["summary", "color_error", "paintability", "gaps_and_edges"]


def _resolve_render_dims(result: SVGResult, max_edge: int = 1280) -> tuple[int, int, float, float]:
    """Return (out_w, out_h, scale_x, scale_y) capped at max_edge for crisp, fast overlays."""
    if result.working_size is not None and result.working_size[0] > 0 and result.working_size[1] > 0:
        ww, wh = int(result.working_size[0]), int(result.working_size[1])
    elif result.quantized is not None and result.quantized.size > 0:
        wh, ww = result.quantized.shape[:2]
    else:
        ww, wh = 512, 512

    scale = min(1.0, float(max_edge) / float(max(ww, wh, 1)))
    ow = max(64, int(round(ww * scale)))
    oh = max(64, int(round(wh * scale)))
    return ow, oh, ow / float(max(ww, 1)), oh / float(max(wh, 1))


def _scaled_coords(coords, sx: float, sy: float) -> np.ndarray:
    arr = np.asarray(coords, dtype=np.float64)
    arr[:, 0] *= sx
    arr[:, 1] *= sy
    return np.rint(arr).astype(np.int32)


def _scaled_fill_mask(result: SVGResult, ow: int, oh: int) -> np.ndarray:
    """Hole-aware fill mask at (oh, ow), preserving interior gaps even when downscaled."""
    work_w, work_h = _resolve_working_size(result, (oh, ow))
    raw_fill = _rasterize_fill_mask(result.cleaned_regions, work_w, work_h)
    if (ow, oh) != (work_w, work_h):
        return cv2.resize(raw_fill, (ow, oh), interpolation=cv2.INTER_NEAREST)
    return raw_fill


def _unlabeled_flag_floors(work_w: int, work_h: int) -> tuple[float, float]:
    """Return (min_area, min_approx_width) matching LabelPlacer's selective leader-line floor."""
    geom_dim = math.sqrt(float(max(work_w, 1)) * float(max(work_h, 1)))
    res_scale = 1.0 if geom_dim < 450.0 else max(0.5, min(3.0, geom_dim / 1024.0))
    area_scale = res_scale * res_scale
    return max(48.0, 64.0 * area_scale), 2.2 * res_scale


def _is_flag_worthy_unlabeled(poly: Polygon, min_area: float, min_width: float) -> bool:
    if poly.area < min_area:
        return False
    approx_width = 2.0 * float(poly.area) / max(float(poly.length), 1e-6)
    return approx_width >= min_width


def _add_header_bar(canvas: np.ndarray, report: EvaluationReport, mode: str) -> np.ndarray:
    h, w = canvas.shape[:2]
    bar_h = 44
    bar = np.zeros((bar_h, w, 3), dtype=np.uint8)
    bar[:] = (28, 28, 32)

    verdict_colors = {
        "PASS": (80, 200, 110),
        "WARN": (40, 190, 240),
        "FAIL": (70, 70, 235),
    }
    v_col = verdict_colors.get(report.verdict, (200, 200, 200))
    m = report.metrics
    title = (
        f"{report.verdict} {report.score}/100 [{mode}] | "
        f"Reg:{m.total_regions} Lbl:{m.label_coverage:.0%} "
        f"Fill:{m.fill_coverage:.1%} Micro:{m.micro_region_ratio:.0%} Sliv:{m.thin_sliver_ratio:.0%}"
    )
    if m.mean_delta_e is not None:
        title += f" dE:{m.mean_delta_e:.1f}"
    if m.source_detail_loss is not None:
        title += f" DetLoss:{m.source_detail_loss:.0%}"

    cv2.rectangle(bar, (8, 8), (20, bar_h - 8), v_col, -1)
    font_scale = max(0.4, min(0.65, w / 1600.0))
    cv2.putText(bar, title, (30, 28), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack((bar, canvas))


def _render_summary(result: SVGResult, report: EvaluationReport, ow: int, oh: int, sx: float, sy: float) -> np.ndarray:
    base = _rasterize_colored_regions(result, ow, oh)
    canvas = (base.astype(np.float32) * 0.45).astype(np.uint8)

    # Geometric gaps in red (hole-aware even when downscaled > 1280px)
    fill_mask = _scaled_fill_mask(result, ow, oh)
    canvas[fill_mask == 0] = (0, 0, 255)

    # Unlabeled regions above the tiny-speck/hairline floor in amber, thin slivers in magenta
    skipped = result.label_data.skipped_regions
    thin_ids = report.metrics.thin_region_ids
    min_flag_area, min_flag_width = _unlabeled_flag_floors(report.metrics.working_width, report.metrics.working_height)
    for rid, poly in result.cleaned_regions.items():
        if poly is None or poly.is_empty:
            continue
        pts = _scaled_coords(poly.exterior.coords, sx, sy)
        if rid in thin_ids:
            cv2.fillPoly(canvas, [pts], (220, 40, 220))
        elif rid in skipped and _is_flag_worthy_unlabeled(poly, min_flag_area, min_flag_width):
            cv2.fillPoly(canvas, [pts], (0, 180, 255))

    return canvas


def _render_color_error(
    result: SVGResult,
    source_thumb_bgr: np.ndarray | None,
    ow: int,
    oh: int,
) -> np.ndarray:
    if source_thumb_bgr is None or source_thumb_bgr.size == 0:
        canvas = np.full((oh, ow, 3), 36, dtype=np.uint8)
        cv2.putText(
            canvas,
            "Source thumbnail unavailable for color_error mode",
            (24, oh // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
        return canvas

    src_resized = cv2.resize(source_thumb_bgr, (ow, oh), interpolation=cv2.INTER_AREA)
    out_rendered = _rasterize_colored_regions(result, ow, oh)
    src_lab = cv_to_std_lab(cv2.cvtColor(src_resized, cv2.COLOR_BGR2LAB).astype(np.float32))
    out_lab = cv_to_std_lab(cv2.cvtColor(out_rendered, cv2.COLOR_BGR2LAB).astype(np.float32))
    de = deltaE_ciede2000(src_lab, out_lab)
    norm = np.clip((de / 30.0) * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)


def _render_paintability(
    result: SVGResult,
    report: EvaluationReport,
    ow: int,
    oh: int,
    sx: float,
    sy: float,
) -> np.ndarray:
    canvas = np.full((oh, ow, 3), 24, dtype=np.uint8)
    skipped = result.label_data.skipped_regions
    micro_ids = report.metrics.micro_region_ids
    thin_ids = report.metrics.thin_region_ids
    min_flag_area, min_flag_width = _unlabeled_flag_floors(report.metrics.working_width, report.metrics.working_height)

    sorted_regions = sorted(result.cleaned_regions.items(), key=lambda item: item[1].area, reverse=True)
    for rid, poly in sorted_regions:
        if poly is None or poly.is_empty:
            continue
        pts = _scaled_coords(poly.exterior.coords, sx, sy)
        if (rid in skipped and _is_flag_worthy_unlabeled(poly, min_flag_area, min_flag_width)) or rid in thin_ids:
            col = (55, 65, 225)  # Red: unlabeled paintable region or thin sliver
        elif rid in micro_ids:
            col = (40, 200, 235)  # Yellow: micro region
        else:
            col = (70, 175, 80)  # Green: comfortable
        cv2.fillPoly(canvas, [pts], col)
        cv2.polylines(canvas, [pts], True, (20, 20, 20), 1)
    return canvas


def _render_gaps_and_edges(
    result: SVGResult,
    barrier_map: np.ndarray | None,
    ow: int,
    oh: int,
    sx: float,
    sy: float,
) -> np.ndarray:
    base = _rasterize_colored_regions(result, ow, oh)
    canvas = (base.astype(np.float32) * 0.30).astype(np.uint8)

    fill_mask = _scaled_fill_mask(result, ow, oh)
    boundary_mask = np.zeros((oh, ow), dtype=np.uint8)
    for _rid, poly in result.cleaned_regions.items():
        if poly is None or poly.is_empty:
            continue
        pts = _scaled_coords(poly.exterior.coords, sx, sy)
        cv2.polylines(boundary_mask, [pts], True, 255, 1)
        for interior in poly.interiors:
            hole_pts = _scaled_coords(interior.coords, sx, sy)
            cv2.polylines(boundary_mask, [hole_pts], True, 255, 1)

    canvas[fill_mask == 0] = (0, 0, 255)  # Red gaps

    if barrier_map is not None and barrier_map.size > 0:
        b_resized = cv2.resize(barrier_map.astype(np.float32), (ow, oh), interpolation=cv2.INTER_LINEAR)
        strong = b_resized > LINEART_EDGE_THRESHOLD
        dilated_bounds = cv2.dilate(boundary_mask, np.ones((3, 3), np.uint8), iterations=1) > 0
        respected = strong & dilated_bounds
        violated = strong & ~dilated_bounds
        canvas[respected] = (80, 220, 80)  # Green respected barriers
        canvas[violated] = (255, 220, 40)  # Cyan missed barriers
    else:
        canvas[boundary_mask > 0] = (80, 220, 80)

    return canvas


def render_diagnostic_overlay(
    result: SVGResult,
    report: EvaluationReport,
    source_thumb_bgr: np.ndarray | None = None,
    barrier_map: np.ndarray | None = None,
    overlay_mode: str = "summary",
) -> np.ndarray:
    """Render a BGR uint8 diagnostic image for the requested overlay_mode."""
    ow, oh, sx, sy = _resolve_render_dims(result)

    if overlay_mode == "color_error":
        body = _render_color_error(result, source_thumb_bgr, ow, oh)
    elif overlay_mode == "paintability":
        body = _render_paintability(result, report, ow, oh, sx, sy)
    elif overlay_mode == "gaps_and_edges":
        body = _render_gaps_and_edges(result, barrier_map, ow, oh, sx, sy)
    else:
        overlay_mode = "summary"
        body = _render_summary(result, report, ow, oh, sx, sy)

    return _add_header_bar(body, report, overlay_mode)
