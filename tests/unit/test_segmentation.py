from unittest.mock import patch

import cv2
import numpy as np
import pytest
from shapely.geometry import Polygon

from pbn_node.backend.segmentation.segmenter import RegionSegmenter


@pytest.fixture
def quantized_mock():
    """Create a simple 3-color quantized image."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:50, :50] = [255, 0, 0]  # Red
    img[50:, 50:] = [0, 255, 0]  # Green
    img[:50, 50:] = [0, 0, 255]  # Blue

    colors = np.array(
        [
            cv2.cvtColor(np.array([[[255, 0, 0]]], dtype=np.uint8), cv2.COLOR_BGR2LAB)[0, 0],
            cv2.cvtColor(np.array([[[0, 255, 0]]], dtype=np.uint8), cv2.COLOR_BGR2LAB)[0, 0],
            cv2.cvtColor(np.array([[[0, 0, 255]]], dtype=np.uint8), cv2.COLOR_BGR2LAB)[0, 0],
        ],
        dtype=np.float32,
    )

    return img, colors


@pytest.mark.unit
def test_segment_single_color():
    """Test segmentation with a single color image to ensure base case (1 region) is handled."""
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    img[:, :] = [255, 0, 0]  # Red

    # Use standard LAB colors
    colors = np.array(
        [
            cv2.cvtColor(np.array([[[255, 0, 0]]], dtype=np.uint8), cv2.COLOR_BGR2LAB)[0, 0],
        ],
        dtype=np.float32,
    )

    segmenter = RegionSegmenter()
    region_data = segmenter.segment(img, colors)

    assert region_data.segmented_matrix is not None
    assert region_data.segmented_matrix.shape == (10, 10)
    assert isinstance(region_data.region_colors, dict)
    assert np.max(region_data.segmented_matrix) == 1
    assert len(region_data.region_colors) == 1
    assert list(region_data.region_colors.values())[0] == 0


@pytest.mark.unit
def test_build_adjacency_graph():
    # 2x2 image with 2 regions
    regions = np.array([[1, 1], [2, 2]], dtype=np.int32)

    segmenter = RegionSegmenter()
    graph = segmenter.build_adjacency_graph(regions)

    assert graph.has_node(1)
    assert graph.has_node(2)
    assert graph.has_edge(1, 2)


@pytest.mark.unit
def test_build_adjacency_graph_single_region():
    # 2x2 image with a single region
    regions = np.array([[1, 1], [1, 1]], dtype=np.int32)

    segmenter = RegionSegmenter()
    graph = segmenter.build_adjacency_graph(regions)

    assert graph.number_of_nodes() == 1
    assert graph.has_node(1)
    assert graph.number_of_edges() == 0


@pytest.mark.unit
def test_build_adjacency_graph_empty():
    # 2x2 empty region (all 0s, typical for background/invalid)
    regions = np.zeros((2, 2), dtype=np.int32)

    segmenter = RegionSegmenter()
    graph = segmenter.build_adjacency_graph(regions)

    assert graph.number_of_nodes() == 0
    assert graph.number_of_edges() == 0


@pytest.mark.unit
def test_segment_pipeline(quantized_mock):
    img, colors = quantized_mock
    segmenter = RegionSegmenter()
    region_data = segmenter.segment(img, colors)

    assert len(region_data.regions) > 0
    assert len(region_data.shared_borders) > 0
    assert region_data.adjacency_graph.number_of_nodes() > 0


@pytest.mark.unit
@patch("pbn_node.backend.segmentation.segmenter.Polygon")
def test_extract_polygons_exception_handling(mock_polygon):
    """Test that exceptions during Polygon creation are handled gracefully."""
    # Setup simple segmentation with one region
    segmented = np.array([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]], dtype=np.int32)
    region_colors = {1: 0}

    # Make Polygon raise an exception
    mock_polygon.side_effect = Exception("Simulated invalid geometry")

    segmenter = RegionSegmenter()
    regions, updated_colors = segmenter._extract_polygons(segmented, region_colors)

    # Since the contour failed to become a Polygon, we should get no regions
    assert len(regions) == 0
    # updated_colors will still contain the original region_colors setup


@pytest.mark.unit
def test_thin_diagonal_cleanup_removes_thin_sliver_and_preserves_thick_and_vetoed():
    """DT thin-component cleanup removes 45-degree thin slivers while sparing thick bands and strong edges."""
    mat = np.ones((80, 80), dtype=np.int32)
    # Thin 45-degree diagonal stripe of color 2 (thickness 2 -> escapes H/V min_width=5? DT catches it)
    cv2.line(mat, (5, 5), (45, 45), 2, thickness=2)
    # Thick 45-degree diagonal band of color 3 (thickness 9 -> must survive)
    cv2.line(mat, (30, 5), (75, 50), 3, thickness=9)

    seg = RegionSegmenter(min_region_width=5)
    cleaned = seg._thin_region_cleanup(mat, min_width=5)
    assert not np.any(cleaned == 2), "Thin diagonal sliver should be merged into neighbor"
    assert np.any(cleaned == 3), "Thick diagonal band should be preserved"

    # Strong edge barrier vetoes removal of the thin diagonal stripe
    edge_map = np.zeros((80, 80), dtype=np.float32)
    edge_map[mat == 2] = 0.95
    seg_veto = RegionSegmenter(min_region_width=5, edge_weight_map=edge_map, lineart_strength=0.8)
    cleaned_veto = seg_veto._thin_region_cleanup(mat, min_width=5)
    assert np.any(cleaned_veto == 2), "Strong edge barrier should protect thin diagonal feature"


@pytest.mark.unit
def test_regions_to_matrix_fills_seams_and_extract_polygons_filters_tiny_split_crumbs():
    """_regions_to_matrix leaves 0 unfilled seam pixels; _extract_polygons drops tiny secondary crumbs."""
    # Two adjacent polygons with a 2px gap between them -> 4-neighbor propagation fills the gap
    p1 = Polygon([(0, 0), (18, 0), (18, 40), (0, 40)])
    p2 = Polygon([(21, 0), (40, 0), (40, 40), (21, 40)])
    seg = RegionSegmenter(min_region_size=80)
    mat = seg._regions_to_matrix({1: p1, 2: p2}, (40, 40))
    assert not np.any(mat == 0)

    # Bowtie-like mask producing a large primary part and a tiny 2x2 secondary island for the same region ID
    segmented = np.ones((40, 40), dtype=np.int32)
    segmented[5:25, 5:25] = 2
    segmented[30:32, 30:32] = 2  # 4 px² secondary island (< secondary_floor)
    regions, _colors = seg._extract_polygons(segmented, {1: 0, 2: 1})
    # Only the primary region 2 is kept; the 4px² secondary crumb is dropped
    assert 2 in regions
    assert len(regions) == 2


@pytest.mark.unit
def test_clean_aa_fringes_removes_blend_crust_keeps_dark_eyebrow():
    # 3 colors: 1=light skin (L=210), 2=mid blend (L=145), 3=dark eyebrow (L=30)
    colors = np.array([[210, 128, 128], [145, 128, 128], [30, 128, 128]], dtype=np.float32)
    seg = RegionSegmenter(use_ciede2000=True)
    dist_mat = seg._compute_color_distance_matrix(colors)

    mat = np.ones((32, 32), dtype=np.int32)
    # Right half is mid-dark? Let's make left=skin(1), right=dark(3), 1px AA blend(2) at col 16
    mat[:, 17:] = 3
    mat[:, 16] = 2
    # Add a 2px-tall, 8px-wide dark eyebrow (3) inside skin (1) at rows 8:10, cols 4:12
    mat[8:10, 4:12] = 3
    # Add a 1px dark stroke (3) inside skin (1) at row 4, cols 4:12 (high contrast extremum, NOT a blend!)
    mat[4, 4:12] = 3

    cleaned = seg._clean_aa_fringes(mat, color_dist_matrix=dist_mat)
    # 1px AA blend column 16 should be absorbed into left or right
    assert not np.any(cleaned[1:-1, 16] == 2)
    # 2px eyebrow and interior of 1px dark extremum stroke inside skin are NOT blends -> preserved!
    assert np.all(cleaned[8:10, 4:12] == 3)
    assert np.all(cleaned[4, 5:11] == 3)


@pytest.mark.unit
@pytest.mark.parametrize("k_size,thresh", [(9, 28.0), (7, 25.0)])
def test_contrast_preserving_smoothing_keeps_eyebrow_under_balanced_and_portrait(k_size, thresh):
    from pbn_node.backend.preprocessing.preprocessor import Preprocessor

    # 80x80 light skin with a 4x14px dark eyebrow bar
    img = np.full((80, 80, 3), (185, 205, 230), dtype=np.uint8)
    img[38:42, 33:47] = (30, 30, 35)

    prep = Preprocessor()
    filtered = prep.preprocess(img, auto_preprocess=True, use_bilateral=True)
    # 4x14px dark eyebrow survives median(3)+bilateral
    assert int(np.min(filtered[39:41, 35:45])) < 80

    colors = np.array([[210.0, 134.0, 142.0], [32.0, 129.0, 127.0]], dtype=np.float32)
    mat = np.ones((80, 80), dtype=np.int32)
    mat[38:42, 33:47] = 2

    seg = RegionSegmenter(
        use_ciede2000=True,
        use_thin_cleanup=True,
        min_region_width=4,
        smoothing_kernel_size=k_size,
        min_region_size=80,
        contrast_merge_thresh=thresh,
    )
    rd = seg.segment(filtered, colors, color_id_matrix=mat)
    dark_regions = [rid for rid, cidx in rd.region_colors.items() if cidx == 1]
    assert len(dark_regions) == 1
    assert rd.regions[dark_regions[0]].area >= 20.0


@pytest.mark.unit
def test_extract_polygons_drops_degenerate_sub4_polygons():
    seg = RegionSegmenter(min_region_size=80)
    segmented = np.ones((40, 40), dtype=np.int32)
    segmented[10, 10:14] = 2  # 1x4px line -> Shapely Polygon area is 0.0
    regions, _colors = seg._extract_polygons(segmented, {1: 0, 2: 1})
    assert 2 not in regions
    assert all(p.area >= 4.0 for p in regions.values())
