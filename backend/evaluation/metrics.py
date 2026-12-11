"""
Evaluation metrics module for Paint-by-Number templates.
Computes geometric, paintability, palette, color-fidelity, and edge metrics.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np
from shapely.geometry import Polygon
from skimage.color import deltaE_ciede2000

from ..models import ProcessingParameters, SVGResult
from ..palette_chart import compute_color_coverage
from ..preprocessing.preprocessor import Preprocessor
from ..utils.color import cv_to_std_lab

LINEART_EDGE_THRESHOLD = 0.5


@dataclass
class EvaluationMetrics:
    """Comprehensive quality metrics for a single PBN frame."""

    # === Working dimensions ===
    working_width: int
    working_height: int

    # === Region health & paintability ===
    total_regions: int
    speck_count: int  # Legacy adaptive threshold count
    speck_ratio: float
    micro_region_count: int  # Regions < max(100, area/10000) or < 2 mm^2 in print mode
    micro_region_ratio: float
    thin_sliver_count: int  # Regions with inscribed diameter < min_region_width (or < 1.5 mm)
    thin_sliver_ratio: float
    largest_region_ratio: float

    # === Label coverage ===
    labeled_count: int
    unlabeled_count: int
    label_coverage: float

    # === Coverage & topology ===
    fill_coverage: float
    render_coverage: float
    renderer_delta: float

    # === Color palette ===
    actual_color_count: int
    requested_color_count: int | None
    color_efficiency: float
    min_palette_delta_e: float | None = None
    near_duplicate_pairs: int = 0
    tiny_pot_count: int = 0

    # === Color fidelity vs source ===
    mean_delta_e: float | None = None
    p95_delta_e: float | None = None
    chromatic_p95_delta_e: float | None = None
    dark_p95_delta_e: float | None = None
    source_detail_loss: float | None = None

    # === Print physical metrics (when print_width_cm > 0) ===
    print_tiny_area_count: int = 0
    median_font_mm: float | None = None

    # === Structure & input style ===
    edge_violation_ratio: float | None = None
    input_flatness: float | None = None

    # === Diagnostic region sets (used by overlay renderer) ===
    micro_region_ids: set[int] = field(default_factory=set, repr=False)
    thin_region_ids: set[int] = field(default_factory=set, repr=False)
    prior_warnings: list[str] = field(default_factory=list)


def _resolve_working_size(result: SVGResult, image_shape: tuple[int, ...] | None) -> tuple[int, int]:
    """Return (work_w, work_h) matching result.cleaned_regions coordinate space."""
    if result.working_size is not None and result.working_size[0] > 0 and result.working_size[1] > 0:
        return int(result.working_size[0]), int(result.working_size[1])
    if result.quantized is not None and result.quantized.size > 0:
        qh, qw = result.quantized.shape[:2]
        return int(qw), int(qh)
    if image_shape is not None and len(image_shape) >= 2:
        return int(image_shape[1]), int(image_shape[0])
    return 1, 1


def _hex_to_bgr(hex_str: str) -> tuple[int, int, int]:
    h = hex_str.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def _rasterize_fill_mask(regions: dict[int, Polygon], width: int, height: int) -> np.ndarray:
    """Rasterize cleaned_regions with hole awareness onto a (height, width) uint8 mask."""
    fill_mask = np.zeros((height, width), dtype=np.uint8)
    for _rid, poly in regions.items():
        if poly is None or poly.is_empty:
            continue
        ext_pts = np.rint(np.asarray(poly.exterior.coords, dtype=np.float64)).astype(np.int32)
        if not poly.interiors:
            cv2.fillPoly(fill_mask, [ext_pts], 255)
            continue

        minx, miny, maxx, maxy = poly.bounds
        x0 = max(0, int(np.floor(minx)) - 1)
        y0 = max(0, int(np.floor(miny)) - 1)
        x1 = min(width, int(np.ceil(maxx)) + 2)
        y1 = min(height, int(np.ceil(maxy)) + 2)
        if x1 <= x0 or y1 <= y0:
            continue

        crop_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        offset = np.array([x0, y0], dtype=np.int32)
        cv2.fillPoly(crop_mask, [ext_pts - offset], 255)
        for interior in poly.interiors:
            hole_pts = np.rint(np.asarray(interior.coords, dtype=np.float64)).astype(np.int32) - offset
            cv2.fillPoly(crop_mask, [hole_pts], 0)
        fill_mask[y0:y1, x0:x1] |= crop_mask
    return fill_mask


def _rasterize_colored_regions(result: SVGResult, width: int, height: int) -> np.ndarray:
    """Supersampled antialiased rasterization of final regions at (width, height) for color-fidelity comparison."""
    work_w, work_h = _resolve_working_size(result, (height, width))
    palette = result.color_palette
    num_colors = len(palette.hex_colors)
    if num_colors == 0 or not result.cleaned_regions:
        if result.quantized is not None and result.quantized.size > 0:
            return cv2.resize(result.quantized, (width, height), interpolation=cv2.INTER_AREA)
        return np.zeros((height, width, 3), dtype=np.uint8)

    if max(work_w, work_h) <= max(width, height) * 2:
        rw, rh = work_w, work_h
    else:
        rw, rh = width * 2, height * 2

    sx = rw / float(max(work_w, 1))
    sy = rh / float(max(work_h, 1))
    canvas = np.zeros((rh, rw, 3), dtype=np.uint8)

    sorted_regions = sorted(result.cleaned_regions.items(), key=lambda item: item[1].area, reverse=True)
    for rid, poly in sorted_regions:
        if poly is None or poly.is_empty:
            continue
        cid = result.region_colors.get(rid, rid - 1) % num_colors
        bgr = _hex_to_bgr(palette.hex_colors[cid])
        ext = np.asarray(poly.exterior.coords, dtype=np.float64)
        ext[:, 0] *= sx
        ext[:, 1] *= sy
        pts = np.rint(ext).astype(np.int32)
        cv2.fillPoly(canvas, [pts], bgr)
        cv2.polylines(canvas, [pts], True, bgr, 1)

    if (rw, rh) != (width, height):
        return cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA)
    return canvas


def _is_thin_sliver(poly: Polygon, area: float, min_diam: float, max_area: float) -> bool:
    """Check whether a narrow candidate polygon has inscribed diameter < min_diam."""
    if area <= 0.0 or area > max_area:
        return False
    perim = float(poly.length)
    hydraulic_diam = (4.0 * area) / max(perim, 1e-6)
    if hydraulic_diam >= min_diam * 1.5:
        return False

    minx, miny, maxx, maxy = poly.bounds
    x0 = int(np.floor(minx)) - 1
    y0 = int(np.floor(miny)) - 1
    x1 = int(np.ceil(maxx)) + 2
    y1 = int(np.ceil(maxy)) + 2
    cw = x1 - x0
    ch = y1 - y0
    if cw <= 0 or ch <= 0 or cw > 2048 or ch > 2048:
        return False

    mask = np.zeros((ch, cw), dtype=np.uint8)
    offset = np.array([x0, y0], dtype=np.int32)
    ext_pts = np.rint(np.asarray(poly.exterior.coords, dtype=np.float64)).astype(np.int32) - offset
    cv2.fillPoly(mask, [ext_pts], 255)
    for interior in poly.interiors:
        hole_pts = np.rint(np.asarray(interior.coords, dtype=np.float64)).astype(np.int32) - offset
        cv2.fillPoly(mask, [hole_pts], 0)

    if not np.any(mask):
        return True
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    return float(np.max(dt)) * 2.0 < min_diam


def _compute_palette_stats(result: SVGResult) -> tuple[float | None, int, int]:
    """Compute (min_palette_delta_e, near_duplicate_pairs, tiny_pot_count)."""
    palette = result.color_palette
    k = palette.color_count
    min_de: float | None = None
    dup_pairs = 0

    if k >= 2 and palette.colors is not None and len(palette.colors) >= 2:
        std_lab = cv_to_std_lab(palette.colors.astype(np.float32))
        dmat = deltaE_ciede2000(std_lab[:, np.newaxis, :], std_lab[np.newaxis, :, :])
        iu = np.triu_indices(len(std_lab), k=1)
        pair_dists = dmat[iu]
        if pair_dists.size > 0:
            min_de = float(np.min(pair_dists))
            dup_pairs = int(np.sum(pair_dists < 4.0))

    coverages = compute_color_coverage(result.cleaned_regions, result.region_colors, k)
    tiny_pots = sum(1 for c in coverages if c < 0.3)
    return min_de, dup_pairs, tiny_pots


def _compute_color_fidelity(
    result: SVGResult,
    source_thumb_bgr: np.ndarray,
) -> tuple[float, float, float | None, float | None, float | None]:
    """Compute (mean_de, p95_de, chromatic_p95_de, dark_p95_de, source_detail_loss) vs source thumbnail."""
    th, tw = source_thumb_bgr.shape[:2]
    rendered = _rasterize_colored_regions(result, tw, th)

    src_lab = cv_to_std_lab(cv2.cvtColor(source_thumb_bgr, cv2.COLOR_BGR2LAB).astype(np.float32))
    out_lab = cv_to_std_lab(cv2.cvtColor(rendered, cv2.COLOR_BGR2LAB).astype(np.float32))

    de = deltaE_ciede2000(src_lab, out_lab)
    mean_de = float(np.mean(de))
    p95_de = float(np.percentile(de, 95))

    chroma = np.hypot(src_lab[..., 1], src_lab[..., 2])
    chrom_mask = chroma > 35.0
    chrom_p95 = float(np.percentile(de[chrom_mask], 95)) if int(np.sum(chrom_mask)) >= 50 else None

    dark_mask = src_lab[..., 0] < 30.0
    dark_p95 = float(np.percentile(de[dark_mask], 95)) if int(np.sum(dark_mask)) >= 50 else None

    gx_s = np.stack([cv2.Sobel(src_lab[:, :, c], cv2.CV_32F, 1, 0, ksize=3) for c in range(3)], axis=-1)
    gy_s = np.stack([cv2.Sobel(src_lab[:, :, c], cv2.CV_32F, 0, 1, ksize=3) for c in range(3)], axis=-1)
    grad_src = np.sqrt(np.sum(gx_s * gx_s + gy_s * gy_s, axis=-1))
    det_mask = grad_src > max(18.0, float(np.percentile(grad_src, 88)))
    source_detail_loss: float | None = None
    if int(np.sum(det_mask)) >= 50:
        gx_o = np.stack([cv2.Sobel(out_lab[:, :, c], cv2.CV_32F, 1, 0, ksize=3) for c in range(3)], axis=-1)
        gy_o = np.stack([cv2.Sobel(out_lab[:, :, c], cv2.CV_32F, 0, 1, ksize=3) for c in range(3)], axis=-1)
        grad_out = np.sqrt(np.sum(gx_o * gx_o + gy_o * gy_o, axis=-1))
        source_detail_loss = float(np.mean((grad_out[det_mask] < 0.30 * grad_src[det_mask]) & (de[det_mask] > 12.0)))

    return mean_de, p95_de, chrom_p95, dark_p95, source_detail_loss


def _compute_edge_violation(
    result: SVGResult,
    edge_source: np.ndarray,
    work_w: int,
    work_h: int,
) -> float:
    """Compute fraction of strong edges in edge_source missing from output boundaries."""
    resized = cv2.resize(edge_source, (work_w, work_h))
    if resized.ndim == 3:
        resized = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    strong_edges = (resized > LINEART_EDGE_THRESHOLD).astype(np.uint8)
    total_strong = int(np.sum(strong_edges))
    if total_strong == 0:
        return 0.0

    preview = result.quantized
    if preview is not None and preview.size > 0:
        if preview.shape[:2] != (work_h, work_w):
            preview = cv2.resize(preview, (work_w, work_h), interpolation=cv2.INTER_NEAREST)
        gray_preview = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
        output_edges = (cv2.Canny(gray_preview, 50, 150) > 0).astype(np.uint8)
    else:
        output_edges = np.zeros((work_h, work_w), dtype=np.uint8)

    kernel = np.ones((3, 3), np.uint8)
    dilated_out = cv2.dilate(output_edges, kernel, iterations=1)
    violations = strong_edges & (1 - dilated_out)
    return float(np.sum(violations) / total_strong)


def analyze_result(
    result: SVGResult,
    params: ProcessingParameters | None = None,
    *,
    image_shape: tuple[int, ...] | None = None,
    requested_colors: int | None = None,
    source_thumb_bgr: np.ndarray | None = None,
    input_flatness: float | None = None,
    barrier_map: np.ndarray | None = None,
    lineart: np.ndarray | None = None,
    prior_warnings: list[str] | None = None,
) -> EvaluationMetrics:
    """
    Analyze a Paint-by-Number SVGResult and compute comprehensive quality metrics.
    """
    work_w, work_h = _resolve_working_size(result, image_shape)
    total_pixels = max(work_h * work_w, 1)

    regions = result.cleaned_regions
    total_regions = len(regions)

    req_k = (
        requested_colors
        if requested_colors is not None
        else (params.num_colors if params is not None else result.color_palette.color_count)
    )
    colors_for_thresh = max(req_k if req_k is not None else result.color_palette.color_count, 2)
    legacy_area_thresh = total_pixels * (0.016 / colors_for_thresh)

    micro_area_thresh = max(100.0, total_pixels / 10000.0)
    print_width_cm = params.print_width_cm if params is not None else 0.0
    mm_per_px = (print_width_cm * 10.0) / work_w if (print_width_cm > 0.0 and work_w > 0) else 0.0

    min_w = float(params.min_region_width) if params is not None else 5.0
    if mm_per_px > 0.0:
        min_w = max(min_w, 1.5 / mm_per_px)
    max_sliver_area = total_pixels * 0.02

    speck_count = 0
    micro_region_ids: set[int] = set()
    thin_region_ids: set[int] = set()
    print_tiny_area_count = 0
    areas: list[float] = []

    for rid, poly in regions.items():
        if poly is None or poly.is_empty:
            continue
        area = float(poly.area)
        areas.append(area)
        if area < legacy_area_thresh:
            speck_count += 1
        is_print_tiny = mm_per_px > 0.0 and (area * mm_per_px * mm_per_px) < 2.0
        if is_print_tiny:
            print_tiny_area_count += 1
        if area < micro_area_thresh or is_print_tiny:
            micro_region_ids.add(rid)
        if _is_thin_sliver(poly, area, min_w, max_sliver_area):
            thin_region_ids.add(rid)

    largest_region_ratio = max(areas) / total_pixels if areas else 0.0
    speck_ratio = speck_count / total_regions if total_regions > 0 else 0.0
    micro_region_count = len(micro_region_ids)
    micro_region_ratio = micro_region_count / total_regions if total_regions > 0 else 0.0
    thin_sliver_count = len(thin_region_ids)
    thin_sliver_ratio = thin_sliver_count / total_regions if total_regions > 0 else 0.0

    labeled_ids = set(result.label_data.positions.keys()) | set(result.label_data.leader_labels.keys())
    labeled_count = len(result.label_data.positions) + len(result.label_data.leader_labels)
    unlabeled_count = len(result.label_data.skipped_regions)
    total_region_area = sum(areas)
    labeled_area = sum(
        float(poly.area)
        for rid, poly in regions.items()
        if rid in labeled_ids and poly is not None and not poly.is_empty
    )
    label_coverage = (labeled_area / total_region_area) if total_region_area > 0.0 else 1.0

    median_font_mm: float | None = None
    if mm_per_px > 0.0 and result.label_data.font_sizes:
        median_font_px = float(np.median(list(result.label_data.font_sizes.values())))
        median_font_mm = median_font_px * mm_per_px

    fill_mask = _rasterize_fill_mask(regions, work_w, work_h)
    fill_coverage = float(np.count_nonzero(fill_mask)) / total_pixels

    render_mask = fill_mask.copy()
    if result.shared_borders:
        for _rid, borders in result.shared_borders.items():
            for border in borders:
                border_pts = np.rint(np.asarray(border.coords, dtype=np.float64)).astype(np.int32)
                cv2.polylines(render_mask, [border_pts], isClosed=False, color=255, thickness=2)

    render_coverage = float(np.count_nonzero(render_mask)) / total_pixels
    renderer_delta = max(0.0, render_coverage - fill_coverage)

    actual_colors = result.color_palette.color_count
    color_efficiency = actual_colors / req_k if (req_k is not None and req_k > 0) else 1.0
    min_pal_de, dup_pairs, tiny_pots = _compute_palette_stats(result)

    mean_de: float | None = None
    p95_de: float | None = None
    chrom_p95_de: float | None = None
    dark_p95_de: float | None = None
    source_detail_loss: float | None = None
    if source_thumb_bgr is not None and source_thumb_bgr.size > 0:
        mean_de, p95_de, chrom_p95_de, dark_p95_de, source_detail_loss = _compute_color_fidelity(
            result, source_thumb_bgr
        )

    flatness = input_flatness
    if flatness is None and source_thumb_bgr is not None and source_thumb_bgr.size > 0:
        flatness = Preprocessor.estimate_flatness(source_thumb_bgr)

    edge_source = lineart if lineart is not None else barrier_map
    edge_violation_ratio: float | None = None
    if edge_source is not None and edge_source.size > 0:
        edge_violation_ratio = _compute_edge_violation(result, edge_source, work_w, work_h)

    return EvaluationMetrics(
        working_width=work_w,
        working_height=work_h,
        total_regions=total_regions,
        speck_count=speck_count,
        speck_ratio=speck_ratio,
        micro_region_count=micro_region_count,
        micro_region_ratio=micro_region_ratio,
        thin_sliver_count=thin_sliver_count,
        thin_sliver_ratio=thin_sliver_ratio,
        largest_region_ratio=largest_region_ratio,
        labeled_count=labeled_count,
        unlabeled_count=unlabeled_count,
        label_coverage=label_coverage,
        fill_coverage=fill_coverage,
        render_coverage=render_coverage,
        renderer_delta=renderer_delta,
        actual_color_count=actual_colors,
        requested_color_count=req_k,
        color_efficiency=color_efficiency,
        min_palette_delta_e=min_pal_de,
        near_duplicate_pairs=dup_pairs,
        tiny_pot_count=tiny_pots,
        mean_delta_e=mean_de,
        p95_delta_e=p95_de,
        chromatic_p95_delta_e=chrom_p95_de,
        dark_p95_delta_e=dark_p95_de,
        source_detail_loss=source_detail_loss,
        print_tiny_area_count=print_tiny_area_count,
        median_font_mm=median_font_mm,
        edge_violation_ratio=edge_violation_ratio,
        input_flatness=flatness,
        micro_region_ids=micro_region_ids,
        thin_region_ids=thin_region_ids,
        prior_warnings=list(prior_warnings) if prior_warnings else [],
    )
