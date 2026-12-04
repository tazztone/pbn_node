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
