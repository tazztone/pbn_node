"""Tests for guided edge-stopping smoothing, segmentation barriers, depth/normals, and adaptive simplification."""

import cv2
import numpy as np
import pytest
from pbn_node.backend.models import RegionData
from pbn_node.backend.segmentation.segmenter import RegionSegmenter
from pbn_node.backend.utils.filters import GuidedFilterGuide, extract_segmentation_boundaries, guided_filter_gray
from pbn_node.backend.vectorization.vectorizer import Vectorizer
from shapely.geometry import Polygon


@pytest.mark.unit
def test_guided_filter_1ch_and_2ch_preserves_edges():
    """1-ch and 2-ch guided filters smooth interior noise while preserving sharp edges."""
    h, w = 64, 64
    guide = np.zeros((h, w), dtype=np.float32)
    guide[:, 32:] = 1.0

    # Binary signal matching guide step with a small 2x2 speckle inside left half
    src = guide.copy()
    src[10:12, 10:12] = 1.0

    out_1ch = guided_filter_gray(guide, src, radius=4, eps=0.01)
    # Interior speckle is smoothed down strongly
    assert out_1ch[10, 10] < 0.3
    # Sharp step is preserved right up to the boundary (zero bleed across x=32)
    assert out_1ch[32, 31] < 0.15
    assert out_1ch[32, 32] > 0.85

    # 2-channel joint guide: guide1 is flat (0), guide2 has the step
    flat_g1 = np.zeros((h, w), dtype=np.float32)
    gf2 = GuidedFilterGuide(flat_g1, radius=4, eps1=0.025, guide2=guide, eps2=0.002)
    out_2ch = gf2.filter(src)
    assert out_2ch[10, 10] < 0.3
    assert out_2ch[32, 31] < 0.15
    assert out_2ch[32, 32] > 0.85


@pytest.mark.unit
def test_segmentation_mask_blocks_stage4_bleed_and_splits_same_color():
    """Segmentation mask blocks smoothing bleed across boundaries and splits touching same-color objects."""
    h, w = 64, 64
    seg = np.zeros((h, w), dtype=np.int32)
    seg[16:48, 16:48] = 1

    boundaries = extract_segmentation_boundaries(seg)
    assert boundaries[16, 20] == 1.0
    assert boundaries[15, 20] == 1.0
    assert boundaries[0, 0] == 0.0

    # Case 1: Identical quantized color inside and outside segment -> must split into 2 regions with shared border
    img_same = np.full((h, w, 3), [120, 120, 120], dtype=np.uint8)
    lab_color = cv2.cvtColor(np.array([[[120, 120, 120]]], dtype=np.uint8), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    colors = np.array([lab_color], dtype=np.float32)

    seg_inst = RegionSegmenter(
        use_ciede2000=False,
        use_thin_cleanup=False,
        segmentation_mask=seg,
        edge_weight_map=boundaries,
        lineart_strength=0.9,
        min_region_size=10,
    )
    region_data = seg_inst.segment(img_same, colors)
    assert len(region_data.regions) == 2
    assert region_data.segmented_matrix is not None
    assert np.all(region_data.segmented_matrix > 0)
    assert any(len(borders) > 0 for borders in region_data.shared_borders.values())

    # Case 2: Thin 3px foreground bar inside segment 1 surrounded by segment 0 of color 1
    # Without segment isolation, 9x9 smoothing would wipe out a 3px-wide strip; with seg isolation, it survives.
    seg_bar = np.zeros((h, w), dtype=np.int32)
    seg_bar[10:54, 30:33] = 1
    mat = np.ones((h, w), dtype=np.int32)
    mat[10:54, 30:33] = 2

    seg_iso = RegionSegmenter(segmentation_mask=seg_bar, smoothing_kernel_size=9)
    smoothed = seg_iso._smooth_pbnify_vectorized(mat)
    assert np.all(smoothed[10:54, 30:33] == 2)
    assert np.all(smoothed[10:54, 29] == 1)
    assert np.all(smoothed[10:54, 33] == 1)


@pytest.mark.unit
def test_adaptive_simplification_preserves_barrier_contours():
    """Vertices lying on a strong barrier_map=1.0 are preserved more tightly than where barrier_map=0.0."""
    # Construct a slightly jagged circular polygon (60 vertices)
    angles = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    radii = 30.0 + 1.2 * np.sin(angles * 10.0)
    xs = 50.0 + radii * np.cos(angles)
    ys = 50.0 + radii * np.sin(angles)
    poly = Polygon(np.column_stack([xs, ys]))

    region_data = RegionData(regions={1: poly}, region_colors={1: 0})
    vec = Vectorizer()

    zero_barrier = np.zeros((100, 100), dtype=np.float32)
    full_barrier = np.ones((100, 100), dtype=np.float32)

    out_free = vec.vectorize(region_data, simplification=20.0, barrier_map=zero_barrier)
    out_locked = vec.vectorize(region_data, simplification=20.0, barrier_map=full_barrier)

    assert len(out_free[1].exterior.coords) < len(poly.exterior.coords)
    assert len(out_locked[1].exterior.coords) > len(out_free[1].exterior.coords)


@pytest.mark.unit
def test_extract_depth_edges_step_vs_ramp():
    """Sharp depth step yields ~1.0 at boundary; smooth tilted ramp yields 0.0 everywhere."""
    from pbn_node.backend.preprocessing.depth import extract_depth_edges

    h, w = 100, 100
    step = np.full((h, w), 0.2, dtype=np.float32)
    step[:, 50:] = 0.9
    edges_step = extract_depth_edges(step)
    assert float(edges_step[50, 50]) > 0.8
    assert float(edges_step[50, 10]) == 0.0
    assert float(edges_step[50, 90]) == 0.0

    ramp = np.tile(np.linspace(0.0, 1.0, w, dtype=np.float32), (h, 1))
    edges_ramp = extract_depth_edges(ramp)
    assert float(np.max(edges_ramp)) == 0.0


@pytest.mark.unit
def test_depth_prevents_low_contrast_silhouette_bleed():
    """Low-contrast foreground square with a depth jump retains a crisp silhouette."""
    from pbn_node.backend.models import PerceptionInputs, ProcessingParameters
    from pbn_node.pbn_pipeline import ImageProcessor

    h, w = 96, 96
    # Low-contrast square: background BGR (110, 110, 110), foreground BGR (132, 132, 132)
    img = np.full((h, w, 3), 110, dtype=np.uint8)
    img[24:72, 24:72] = 132

    depth = np.full((h, w), 0.15, dtype=np.float32)
    depth[24:72, 24:72] = 0.90

    proc = ImageProcessor()
    params = ProcessingParameters(
        num_colors=2,
        use_ciede2000=False,
        use_palette_merge=False,
        min_region_size=20,
        perception=PerceptionInputs(depth=depth, depth_strength=0.9),
    )
    res = proc.process_array(img, params)
    assert res.region_count >= 2
    # Center and corner must have distinct region colors
    assert res.color_palette.color_count == 2


@pytest.mark.unit
def test_depth_splits_same_color_silhouette_with_full_coverage():
    """Identical-color foreground and background split cleanly along a closed depth silhouette with 0 holes."""
    h, w = 80, 80
    img = np.full((h, w, 3), [140, 140, 140], dtype=np.uint8)
    lab_color = cv2.cvtColor(np.array([[[140, 140, 140]]], dtype=np.uint8), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    colors = np.array([lab_color], dtype=np.float32)

    depth = np.full((h, w), 0.1, dtype=np.float32)
    depth[20:60, 20:60] = 0.95

    seg = RegionSegmenter(
        use_ciede2000=False,
        use_thin_cleanup=False,
        depth_map=depth,
        depth_strength=0.85,
        min_region_size=10,
    )
    region_data = seg.segment(img, colors)
    assert len(region_data.regions) == 2
    assert region_data.segmented_matrix is not None
    assert np.all(region_data.segmented_matrix > 0)
    assert any(len(borders) > 0 for borders in region_data.shared_borders.values())


@pytest.mark.unit
def test_depth_node_batch_broadcasting_and_invert(sample_image_tensor, tmp_path):
    """PaintByNumberNode.execute accepts depth, depth_strength, invert_depth with batch broadcasting."""
    from unittest.mock import patch

    import torch
    from pbn_node.pbn_node import PaintByNumberNode

    batch_img = torch.cat([sample_image_tensor, sample_image_tensor], dim=0)
    single_depth = torch.zeros((1, 128, 128, 3), dtype=torch.float32)
    single_depth[:, 32:96, 32:96, :] = 1.0

    with patch("folder_paths.get_temp_directory", return_value=str(tmp_path)):
        out = PaintByNumberNode.execute(
            image=batch_img,
            depth=single_depth,
            depth_strength=0.8,
            invert_depth=True,
            num_colors=4,
            preset="fast",
        )
    img_out, svg_out, color_count, chart_out = out
    assert img_out.shape == batch_img.shape
    assert isinstance(svg_out, str) and "<svg" in svg_out
    assert isinstance(color_count, int) and color_count >= 1
    assert chart_out.shape[0] == 2
