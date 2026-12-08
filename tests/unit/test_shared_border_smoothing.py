"""Unit tests for junction-pinned shared-border curve smoothing and polygon reconstruction."""

import numpy as np
import pytest

from pbn_node.backend.models import ProcessingParameters
from pbn_node.backend.segmentation.segmenter import RegionSegmenter
from pbn_node.backend.vectorization.vectorizer import Vectorizer
from pbn_node.pbn_pipeline import ImageProcessor
from pbn_node.tests.quality.metrics import analyze


@pytest.mark.unit
def test_chaikin_open_pins_endpoints_exactly():
    pts = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [20.0, 10.0]], dtype=np.float64)
    smoothed = Vectorizer.chaikin_smooth_linestring(pts, closed=False, iterations=2)
    assert np.allclose(smoothed[0], pts[0])
    assert np.allclose(smoothed[-1], pts[-1])
    assert len(smoothed) > len(pts)


@pytest.mark.unit
def test_shared_partition_t_junction_and_island_gap_free():
    # 64x64 with 3 regions meeting at a T-junction (x=32, y=32) + 1 closed island inside region 3
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:32, :32] = [220, 40, 40]  # Region 1 (blue)
    img[32:, :32] = [40, 220, 40]  # Region 2 (green)
    img[:, 32:] = [40, 40, 220]  # Region 3 (red)
    img[22:42, 42:56] = [220, 220, 40]  # Closed island (cyan)

    colors = np.array([[100, 150, 90], [150, 80, 150], [120, 180, 170], [200, 100, 120]], dtype=np.float32)
    color_ids = np.ones((64, 64), dtype=np.int32)
    color_ids[32:, :32] = 2
    color_ids[:, 32:] = 3
    color_ids[22:42, 42:56] = 4

    seg = RegionSegmenter(use_ciede2000=False, use_thin_cleanup=False, smoothing_kernel_size=3, min_region_size=10)
    rd = seg.segment(img, colors, color_id_matrix=color_ids)
    assert len(rd.frame_borders) >= 3

    vec = Vectorizer(use_bezier_smooth=True)
    polys, borders = vec.smooth_shared_partition(rd, simplification=1.0)

    assert len(polys) == 4
    for p in polys.values():
        assert p.is_valid and p.area > 50.0
    # Total reconstructed polygon area should cover virtually 100% of the 63x63 clamped canvas
    total_area = sum(p.area for p in polys.values())
    assert total_area >= 63 * 63 * 0.98
    assert all(len(b) > 0 for b in borders.values())


@pytest.mark.unit
def test_pipeline_with_shared_border_smoothing_high_coverage():
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[:, :64] = [200, 80, 30]
    img[:64, 64:] = [40, 190, 60]
    img[64:, 64:] = [40, 60, 210]
    img[30:55, 20:45] = [230, 210, 50]

    proc = ImageProcessor()
    params = ProcessingParameters(
        num_colors=4,
        simplification=1.0,
        use_bezier_smooth=True,
        use_shared_borders=True,
        use_ciede2000=False,
    )
    res = proc.process_array(img, params)
    rep = analyze(res, img.shape, 4)

    assert "<svg" in res.svg_content
    assert rep.fill_coverage >= 0.98
    assert rep.render_coverage >= 0.99


@pytest.mark.unit
def test_shared_partition_unsmoothed_preserves_crisp_corners():
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :32] = [220, 40, 40]
    img[:, 32:] = [40, 220, 40]
    colors = np.array([[100, 150, 90], [150, 80, 150]], dtype=np.float32)
    color_ids = np.ones((64, 64), dtype=np.int32)
    color_ids[:, 32:] = 2

    seg = RegionSegmenter(use_ciede2000=False, use_thin_cleanup=False, smoothing_kernel_size=1, min_region_size=10)
    rd = seg.segment(img, colors, color_id_matrix=color_ids)

    vec = Vectorizer(use_bezier_smooth=False)
    polys, borders = vec.smooth_shared_partition(rd, simplification=1.0, smooth=False)

    assert len(polys) == 2
    assert sum(p.area for p in polys.values()) >= 63 * 63 * 0.98
    # Unsmoothed straight vertical shared border should have just 2 endpoints
    for b_list in borders.values():
        assert len(b_list) == 1
        assert len(b_list[0].coords) == 2


@pytest.mark.unit
def test_pipeline_quadratic_svg_reduces_size_and_preserves_coverage():
    img = np.zeros((160, 160, 3), dtype=np.uint8)
    for y in range(160):
        for x in range(160):
            if (x - 80) ** 2 + (y - 80) ** 2 < 50**2:
                img[y, x] = [40, 200, 60]
            elif x + y > 160:
                img[y, x] = [200, 80, 40]
            else:
                img[y, x] = [40, 60, 210]

    proc = ImageProcessor()
    p_quad = ProcessingParameters(
        num_colors=3,
        simplification=0.8,
        use_bezier_smooth=True,
        use_shared_borders=True,
        use_ciede2000=False,
    )
    res_quad = proc.process_array(img, p_quad)
    rep = analyze(res_quad, img.shape, 3)

    assert " Q " in res_quad.svg_content
    assert rep.fill_coverage >= 0.98
    assert rep.render_coverage >= 0.99

    # Compare against linear SVG of Chaikin-2 smoothed polygons (previous default)
    from shapely.geometry import Polygon as ShapelyPolygon

    from pbn_node.backend.svg_generation.svg_generator import SVGGenerator

    chaikin2_regions = {
        rid: ShapelyPolygon(
            Vectorizer.chaikin_smooth_linestring(np.asarray(poly.exterior.coords), closed=True, iterations=1)
        )
        for rid, poly in res_quad.cleaned_regions.items()
    }
    chaikin2_svg = SVGGenerator().generate_svg(
        chaikin2_regions,
        res_quad.label_data,
        res_quad.color_palette,
        region_colors=res_quad.region_colors,
        shared_borders=res_quad.shared_borders,
        use_shared_borders=True,
        use_quadratic_curves=False,
    )
    assert len(res_quad.svg_content) < len(chaikin2_svg) * 0.80


@pytest.mark.unit
def test_sharp_corner_pinning_preserves_90_deg_corner():
    pts = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]], dtype=np.float64)
    pins = Vectorizer._find_sharp_corners(pts, closed=True, angle_deg=60.0, min_seg_len=3.0)
    assert pins == {0, 1, 2, 3}
    smoothed = Vectorizer.chaikin_smooth_linestring(pts, closed=True, iterations=1, pin_indices=pins)
    # Every 90-degree corner remains in the smoothed closed ring
    for pt in pts:
        assert any(np.allclose(pt, s, atol=1e-6) for s in smoothed)
