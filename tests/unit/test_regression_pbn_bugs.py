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
        assert np.linalg.norm(out[85, 85].astype(float) - np.array(inner, dtype=float)) < 30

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


def test_detect_monochrome_does_not_misclassify_natural_color_photo():
    """Regression test: realistic natural color variance (~0.003) must not be flagged as monochrome."""
    quantizer = ColorQuantizer()
    # Natural-looking muted sky/ocean image (LAB a,b std ~12 -> color_variance ~0.0022)
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:32, :] = [190, 160, 130]  # soft blue sky (BGR)
    img[32:, :] = [120, 150, 175]  # warm sand/skin tone (BGR)
    assert quantizer.detect_monochrome(img) is False


def test_material_weight_zero_does_not_blend_albedo_without_lineart():
    """Regression test: material_weight=0.0 with lineart=None must not double-blend albedo via edge_influence."""
    rng = np.random.RandomState(42)
    image = rng.randint(0, 60, (48, 48, 3), dtype=np.uint8)
    albedo = np.full((48, 48, 3), [0, 0, 240], dtype=np.uint8)

    q = ColorQuantizer(use_palette_merge=False, use_ciede2000=False)
    _, pal_plain = q.quantize(image, num_colors=3, perception=None)
    _, pal_zero = q.quantize(
        image, num_colors=3, perception=PerceptionInputs(albedo=albedo, material_weight=0.0, edge_influence=0.5)
    )
    assert np.allclose(pal_plain.colors, pal_zero.colors)


def test_palette_merge_merges_near_duplicate_colors_with_fixed_num_colors():
    """Regression test: use_palette_merge=True must merge near-identical clusters even when num_colors is set."""
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :22] = [200, 50, 50]
    img[:, 22:44] = [202, 52, 50]  # Nearly identical to first color (deltaE < 2)
    img[:, 44:] = [50, 200, 50]  # Distinct green

    q = ColorQuantizer(use_palette_merge=True, ciede2000_merge_thresh=10.0)
    _, palette = q.quantize(img, num_colors=3)
    assert palette.color_count == 2


def test_quantize_with_budget_handles_mismatched_albedo_and_many_segments():
    """Regression test: quantize_with_budget must resize albedo and cap segments <= num_colors."""
    rng = np.random.RandomState(7)
    img = rng.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    albedo = rng.randint(0, 255, (32, 32, 3), dtype=np.uint8)

    # 8 distinct segments, but only 4 colors requested
    mask = np.zeros((64, 64), dtype=np.int32)
    for i in range(8):
        mask[i * 8 : (i + 1) * 8, :] = i + 1

    q = ColorQuantizer()
    quantized, palette = q.quantize(
        img,
        num_colors=4,
        perception=PerceptionInputs(segmentation_mask=mask, albedo=albedo),
    )
    assert quantized.shape == (64, 64, 3)
    assert palette.color_count <= 4


def test_label_placer_never_clamps_label_outside_edge_strip_polygon():
    """Regression test: edge-margin clamping must never move a label outside its own polygon."""
    from shapely.geometry import Polygon

    from pbn_node.backend.labeling.label_placer import LabelPlacer

    # Thin strip along top edge y in [0, 10], width 100 (area 1000 >= 120)
    strip = Polygon([(0, 0), (100, 0), (100, 10), (0, 10)])
    placer = LabelPlacer(label_mode="polylabel")
    label_data = placer.place_labels({1: strip}, width=200, height=200)
    assert 1 in label_data.positions
    assert strip.contains(label_data.positions[1])


def test_pixel_crack_shared_borders_l_corner_and_closed_island():
    """Pixel-crack shared borders produce 1 continuous LineString for an L-corner and 1 closed loop for an island."""
    from pbn_node.backend.segmentation.segmenter import RegionSegmenter

    seg = RegionSegmenter()

    # L-corner: region 1 in top-left 4x4, region 2 everywhere else in 8x8
    mat_l = np.full((8, 8), 2, dtype=np.int32)
    mat_l[:4, :4] = 1
    borders_l = seg.shared_border_segmentation(mat_l)
    assert len(borders_l[1]) == 1
    assert len(borders_l[1][0].coords) >= 8

    # Closed island: region 2 in center 4x4 surrounded by region 1 in 10x10
    mat_island = np.full((10, 10), 1, dtype=np.int32)
    mat_island[3:7, 3:7] = 2
    borders_island = seg.shared_border_segmentation(mat_island)
    assert len(borders_island[2]) == 1
    coords = list(borders_island[2][0].coords)
    assert coords[0] == coords[-1]


def test_prune_and_sort_palette_removes_unused_and_sorts_perceptually():
    """Unused palette entries are pruned and remaining colors sorted (achromatics light->dark, then chromatics)."""
    from pbn_node.backend.models import ColorPalette, ProcessingParameters
    from pbn_node.backend.utils.color import prune_and_sort_palette
    from pbn_node.pbn_pipeline import ImageProcessor

    # Direct unit test of prune_and_sort_palette
    # LAB colors: [dark gray, pure red, white, unused green]
    colors_lab = np.array(
        [
            [40.0, 128.0, 128.0],  # dark achromatic
            [135.0, 208.0, 195.0],  # chromatic red
            [240.0, 128.0, 128.0],  # light achromatic
            [180.0, 50.0, 200.0],  # unused green
        ],
        dtype=np.float32,
    )
    pal = ColorPalette(
        colors=colors_lab,
        hex_colors=["#282828", "#ff0000", "#f0f0f0", "#00ff00"],
        color_count=4,
    )
    rcols = {1: 0, 2: 1, 3: 2}
    new_pal, new_rcols = prune_and_sort_palette(pal, rcols)

    assert new_pal.color_count == 3
    assert new_pal.hex_colors == ["#f0f0f0", "#282828", "#ff0000"]
    assert new_rcols == {1: 1, 2: 2, 3: 0}

    # End-to-end test: small accent removed by min_region_size leaves zero unused palette entries
    syn = np.full((128, 128, 3), [200, 100, 50], dtype=np.uint8)
    syn[:64, :64] = [50, 200, 50]
    syn[10:15, 10:15] = [50, 50, 250]
    res = ImageProcessor().process_array(syn, ProcessingParameters(num_colors=3, min_region_size=100))
    assert set(res.region_colors.values()) == set(range(res.color_palette.color_count))


def test_boat_print_svg_size_compact_with_pixel_cracks():
    """Pixel-crack shared borders keep print_svg compact (< 400 KB) on boat.webp."""
    from pathlib import Path

    import cv2

    from pbn_node.backend.models import ProcessingParameters
    from pbn_node.pbn_pipeline import ImageProcessor

    boat_path = Path(__file__).parents[2] / "example_inputs" / "boat.webp"
    if not boat_path.exists():
        return
    img = cv2.imread(str(boat_path))
    res = ImageProcessor().process_array(img, ProcessingParameters(num_colors=16, output_mode="print_svg"))
    assert len(res.svg_content) < 400_000
    unique_borders = {
        tuple(line.coords) if tuple(line.coords) <= tuple(reversed(line.coords)) else tuple(reversed(line.coords))
        for blist in res.shared_borders.values()
        for line in blist
    }
    assert len(unique_borders) < 3000


def test_unique_lab_ciede2000_exact_match_and_auto_k_no_warnings():
    """Unique-LAB LUT CIEDE2000 matches brute-force exactly; auto_select_k emits 0 ConvergenceWarnings."""
    import warnings

    import cv2
    import skimage.color

    from pbn_node.backend.utils.color import cv_to_std_lab

    rng = np.random.default_rng(123)
    img = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
    centers = lab[:6].copy()

    q = ColorQuantizer(use_ciede2000=True)
    lut_labels = q._assign_pixel_labels(lab, centers)

    std_p = cv_to_std_lab(lab)
    std_c = cv_to_std_lab(centers)
    dists = np.column_stack([skimage.color.deltaE_ciede2000(std_p, std_c[[k]]) for k in range(len(centers))])
    brute_labels = np.argmin(dists, axis=1)
    assert np.array_equal(lut_labels, brute_labels)

    # 4-color synthetic image should emit 0 sklearn ConvergenceWarnings
    syn = np.zeros((64, 64, 3), dtype=np.uint8)
    syn[:32, :32] = [255, 0, 0]
    syn[:32, 32:] = [0, 255, 0]
    syn[32:, :32] = [0, 0, 255]
    syn[32:, 32:] = [255, 255, 0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        k = q.auto_select_k(syn)
    conv_warnings = [w for w in caught if "ConvergenceWarning" in w.category.__name__]
    assert len(conv_warnings) == 0
    assert 2 <= k <= 4


def test_segment_color_id_matrix_passthrough_skips_ciede2000():
    """Passing color_id_matrix into segment() skips _create_color_id_matrix and preserves polygons."""
    from unittest.mock import patch

    import cv2

    from pbn_node.backend.segmentation.segmenter import RegionSegmenter

    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :32] = [200, 50, 50]
    img[:, 32:] = [50, 200, 50]
    colors = np.array(
        [
            cv2.cvtColor(np.array([[[200, 50, 50]]], dtype=np.uint8), cv2.COLOR_BGR2LAB)[0, 0],
            cv2.cvtColor(np.array([[[50, 200, 50]]], dtype=np.uint8), cv2.COLOR_BGR2LAB)[0, 0],
        ],
        dtype=np.float32,
    )
    cid = np.ones((64, 64), dtype=np.int32)
    cid[:, 32:] = 2

    seg = RegionSegmenter()
    with patch.object(seg, "_create_color_id_matrix", side_effect=AssertionError("should not be called")):
        rd = seg.segment(img, colors, color_id_matrix=cid)

    assert len(rd.regions) == 2
    assert set(rd.region_colors.values()) == {0, 1}
