import numpy as np

from pbn_node.backend.models import PerceptionInputs
from pbn_node.backend.quantization.quantizer import ColorQuantizer


def test_quantizer_albedo_resize_guard():
    """
    Regression test for Bug 2: Quantizer inline blend missing resize guard.
    Verifies that the quantizer can handle albedo with different dimensions.
    """
    quantizer = ColorQuantizer()

    # Create a 64x64 image
    image = np.zeros((64, 64, 3), dtype=np.uint8)

    # Create a 32x32 albedo map
    albedo = np.ones((32, 32, 3), dtype=np.uint8) * 128

    # Perception inputs with albedo and edge influence
    perception = PerceptionInputs(albedo=albedo, edge_influence=0.5)

    # This should NOT crash now
    quantized, palette = quantizer.quantize(image, num_colors=8, perception=perception)

    assert quantized.shape == (64, 64, 3)
    assert palette.color_count <= 8


def test_quantizer_lineart_resize_guard():
    """
    Regression test for Bug 2: Quantizer inline blend missing resize guard for lineart.
    """
    quantizer = ColorQuantizer()

    # Create a 64x64 image
    image = np.zeros((64, 64, 3), dtype=np.uint8)

    # Create a 32x32 albedo and lineart map
    albedo = np.ones((32, 32, 3), dtype=np.uint8) * 128
    lineart = np.ones((32, 32), dtype=np.float32) * 0.5

    # Perception inputs with albedo and lineart
    perception = PerceptionInputs(albedo=albedo, lineart=lineart, edge_influence=0.5)

    # This should NOT crash now
    quantized, palette = quantizer.quantize(image, num_colors=8, perception=perception)

    assert quantized.shape == (64, 64, 3)


def test_visvalingam_whyatt_preserves_corners_with_stale_heap_and_closed_ring():
    """
    Regression test for Visvalingam-Whyatt stale heap pops & closed-ring duplicate endpoint.
    Corners (0,0), (100,0), (100,100), (0,100) must survive when collinear edge points are removed.
    """
    from pbn_node.backend.vectorization.vectorizer import Vectorizer

    # Square with many collinear points along edges + duplicate closing vertex (as from Shapely)
    pts = (
        [[x, 0] for x in range(0, 101, 5)]
        + [[100, y] for y in range(5, 101, 5)]
        + [[x, 100] for x in range(95, -1, -5)]
        + [[0, y] for y in range(95, -1, -5)]
    )
    contour = np.array(pts, dtype=np.float64)
    assert np.array_equal(contour[0], contour[-1])

    v = Vectorizer()
    simplified = v.visvalingam_whyatt(contour, tolerance=10.0)
    assert len(simplified) == 4
    corners = {(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)}
    assert {tuple(p) for p in simplified} == corners


def test_concentric_squares_preserve_holes_and_corners():
    """
    Regression test: concentric squares in both color orders must preserve all 4 corners,
    interior holes in outer polygons, and never erase enclosed regions in renderer or SVG.
    """
    from pbn_node.backend.models import ProcessingParameters
    from pbn_node.pbn_pipeline import ImageProcessor
    from pbn_node.pbn_renderer import PBNRenderer

    proc = ImageProcessor()
    rend = PBNRenderer()

    for outer, mid, inner in [
        ([200, 50, 50], [50, 50, 220], [50, 220, 220]),
        ([50, 220, 220], [50, 50, 220], [200, 50, 50]),
    ]:
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        img[:, :] = outer
        img[40:160, 40:160] = mid
        img[80:120, 80:120] = inner

        res = proc.process_array(img, ProcessingParameters(num_colors=3, simplification=1.0))
        out = rend.render(
            res.cleaned_regions,
            res.label_data,
            res.color_palette,
            200,
            200,
            mode="colored",
            region_colors=res.region_colors,
            shared_borders=res.shared_borders,
        )

        # All 4 corners must be filled with outer color (not black [0,0,0])
        for cy, cx in [(5, 5), (5, 194), (194, 5), (194, 194)]:
            assert np.linalg.norm(out[cy, cx].astype(float) - np.array(outer, dtype=float)) < 30

        # Middle ring and inner square must not be overwritten
        assert np.linalg.norm(out[50, 50].astype(float) - np.array(mid, dtype=float)) < 30
        assert np.linalg.norm(out[150, 150].astype(float) - np.array(mid, dtype=float)) < 30
        assert np.linalg.norm(out[100, 100].astype(float) - np.array(inner, dtype=float)) < 30

        # Outer polygon must have an interior hole and SVG must use fill-rule="evenodd"
        assert any(len(poly.interiors) > 0 for poly in res.cleaned_regions.values())
        assert 'fill-rule="evenodd"' in res.svg_content


def test_renumber_regions_remaps_shared_borders():
    """Regression test: _renumber_regions must remap shared_borders keys alongside regions."""
    from shapely.geometry import LineString, Polygon

    from pbn_node.pbn_pipeline import ImageProcessor

    proc = ImageProcessor()
    regions = {
        2: Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
        5: Polygon([(10, 0), (20, 0), (20, 10), (10, 10)]),
    }
    colors = {2: 0, 5: 1}
    borders = {
        2: [LineString([(10, 0), (10, 10)])],
        5: [LineString([(10, 0), (10, 10)])],
    }

    r_reg, r_col, r_bor = proc._renumber_regions(regions, colors, borders)
    assert set(r_reg.keys()) == {1, 2}
    assert set(r_col.keys()) == {1, 2}
    assert set(r_bor.keys()) == {1, 2}
