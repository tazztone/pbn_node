"""Unit tests for color-aware thin cleanup and importance-weighted RAG merging."""

import numpy as np
import pytest

from pbn_node.backend.segmentation.segmenter import RegionSegmenter


@pytest.mark.unit
def test_thin_cleanup_merges_into_perceptually_closest_neighbor():
    # Colors in OpenCV LAB: 1=dark hair (20,128,128), 2=skin shadow (175,140,145), 3=light skin (190,138,142)
    colors = np.array(
        [
            [20.0, 128.0, 128.0],
            [175.0, 140.0, 145.0],
            [190.0, 138.0, 142.0],
        ],
        dtype=np.float32,
    )
    # Left half = dark hair (1), thin 3px strip = skin shadow (2), right half = light skin (3)
    mat = np.ones((32, 40), dtype=np.int32)
    mat[:, 15:18] = 2
    mat[:, 18:] = 3

    seg = RegionSegmenter(use_ciede2000=True, use_thin_cleanup=True, min_region_width=5)
    dist_mat = seg._compute_color_distance_matrix(colors)
    cleaned = seg._thin_region_cleanup(mat, min_width=5, color_dist_matrix=dist_mat)

    # Skin shadow strip must merge into light skin (3), NOT left dark hair (1)
    assert np.all(cleaned[:, 15:18] == 3)


@pytest.mark.unit
def test_rag_merge_prefers_color_similar_neighbor_over_longer_border():
    # Colors: 1=black hair (15,128,128), 2=skin speck (175,140,145), 3=cheek skin (190,138,142)
    colors = np.array(
        [
            [15.0, 128.0, 128.0],
            [175.0, 140.0, 145.0],
            [190.0, 138.0, 142.0],
        ],
        dtype=np.float32,
    )
    # Speck (4x4 = 16px < min_region_size=30) touches hair (1) on 3 sides (12px border)
    # and cheek skin (3) on only 1 side (4px border).
    mat = np.ones((40, 40), dtype=np.int32)
    mat[:, 24:] = 3
    mat[18:22, 20:24] = 2

    seg = RegionSegmenter(use_ciede2000=True, min_region_size=30)
    dist_mat = seg._compute_color_distance_matrix(colors)
    segmented, region_colors = seg._get_regions_pbnify(mat, color_dist_matrix=dist_mat)

    # Speck should merge into cheek skin (color_idx 2), NOT hair (color_idx 0)
    speck_rid = int(segmented[19, 21])
    assert region_colors[speck_rid] == 2


@pytest.mark.unit
def test_rag_max_regions_trims_background_before_detail_mask():
    # 6 equal-size 10x10 squares (area=100) on a 64x64 background (color 1).
    # Top row (y=6..16) has detail_mask=1; bottom row (y=40..50) has detail_mask=0.
    colors = np.array(
        [
            [120.0, 128.0, 128.0],
            [200.0, 140.0, 140.0],
            [50.0, 110.0, 150.0],
        ],
        dtype=np.float32,
    )
    mat = np.ones((64, 64), dtype=np.int32)
    for idx, x0 in enumerate((6, 26, 46)):
        mat[6:16, x0 : x0 + 10] = 2 + (idx % 2)
        mat[40:50, x0 : x0 + 10] = 2 + (idx % 2)

    detail_mask = np.zeros((64, 64), dtype=np.float32)
    detail_mask[:24, :] = 1.0

    seg = RegionSegmenter(
        use_ciede2000=False,
        min_region_size=10,
        max_regions=4,  # 1 background + 3 protected top-row squares
        detail_mask=detail_mask,
        detail_strength=1.0,
    )
    dist_mat = seg._compute_color_distance_matrix(colors)
    segmented, region_colors = seg._get_regions_pbnify(mat, color_dist_matrix=dist_mat)

    unique_rids = np.unique(segmented)
    assert len(unique_rids) <= 4
    # All 3 protected top-row squares survive (not merged into background color_idx 0)
    for x0 in (6, 26, 46):
        assert region_colors[int(segmented[10, x0 + 5])] != 0
    # Unprotected bottom-row squares were trimmed into background
    for x0 in (6, 26, 46):
        assert region_colors[int(segmented[45, x0 + 5])] == 0


@pytest.mark.unit
def test_rag_merges_unpaintable_thin_ribbon_by_inscribed_radius():
    # Colors: 1=dark blue (40,128,90), 2=light cyan ribbon (180,120,115), 3=pale sky (195,122,120)
    colors = np.array(
        [
            [40.0, 128.0, 90.0],
            [180.0, 120.0, 115.0],
            [195.0, 122.0, 120.0],
        ],
        dtype=np.float32,
    )
    mat = np.ones((60, 60), dtype=np.int32)
    mat[:, 30:] = 3
    # Long thin 4x40 ribbon (area=160 > min_region_size=40, but max_r=2.0 < min_r=3.5)
    mat[10:50, 26:30] = 2
    # Wide 18x18 block of color 2 on the left (max_r=9.0 -> must survive)
    mat[5:23, 5:23] = 2

    seg = RegionSegmenter(use_ciede2000=True, use_thin_cleanup=True, min_region_width=5, min_region_size=40)
    dist_mat = seg._compute_color_distance_matrix(colors)
    segmented, region_colors = seg._get_regions_pbnify(mat, color_dist_matrix=dist_mat)

    # Thin ribbon merged into closest color neighbor (pale sky, color_idx 2)
    assert region_colors[int(segmented[30, 28])] == 2
    # Wide block survived as color_idx 1
    assert region_colors[int(segmented[14, 14])] == 1


@pytest.mark.unit
def test_contrast_merge_gate_protects_high_contrast_feature_and_cleans_low_contrast():
    # Colors in OpenCV LAB: 1=peach skin (190,140,148), 2=dark eye (25,128,128), 3=slight tan artifact (178,139,146)
    colors = np.array(
        [
            [190.0, 140.0, 148.0],
            [25.0, 128.0, 128.0],
            [178.0, 139.0, 146.0],
        ],
        dtype=np.float32,
    )
    mat = np.ones((64, 64), dtype=np.int32)
    mat[10:15, 10:15] = 2  # 25px high-contrast dark eye (DeltaE >> 22) -> must survive
    mat[10:15, 40:45] = 3  # 25px low-contrast tan artifact (DeltaE < 10) -> must merge
    mat[45:47, 45:47] = 2  # 4px tiny noise dot (< hard_floor=8) -> must merge despite high contrast

    seg = RegionSegmenter(
        use_ciede2000=True,
        use_thin_cleanup=False,
        smoothing_kernel_size=1,
        min_region_size=80,
        contrast_merge_thresh=22.0,
    )
    # smoothing_kernel_size=1 must bypass Stage 4 majority smoothing unchanged
    assert np.array_equal(seg._smooth_pbnify_vectorized(mat), mat)

    dist_mat = seg._compute_color_distance_matrix(colors)
    segmented, region_colors = seg._get_regions_pbnify(mat, color_dist_matrix=dist_mat)

    assert region_colors[int(segmented[12, 12])] == 1  # dark eye preserved
    assert region_colors[int(segmented[12, 42])] == 0  # low-contrast artifact merged into skin
    assert region_colors[int(segmented[45, 45])] == 0  # tiny 4px noise merged into skin


@pytest.mark.unit
def test_repetitive_confetti_damping_merges_dots_keeps_unique_eyes():
    # 1=blue dress, 2=white polka dots, 3=skin, 4=dark eyes
    colors = np.array(
        [
            [80.0, 145.0, 70.0],
            [245.0, 128.0, 128.0],
            [195.0, 140.0, 148.0],
            [25.0, 128.0, 128.0],
        ],
        dtype=np.float32,
    )
    mat = np.ones((120, 240), dtype=np.int32)
    mat[:, 120:] = 3  # Right half = skin

    # Left half: 10 repetitive 5x6 (30px) white polka dots on blue dress (< 0.65 * 100 = 65px)
    for idx in range(10):
        r = 10 + (idx // 5) * 40
        c = 10 + (idx % 5) * 20
        mat[r : r + 5, c : c + 6] = 2

    # Right half: 2 unique 5x6 (30px) dark eyes on skin (rep_count=2 < 6 -> preserved!)
    mat[40:45, 150:156] = 4
    mat[40:45, 180:186] = 4

    seg = RegionSegmenter(
        use_ciede2000=True,
        use_thin_cleanup=False,
        smoothing_kernel_size=1,
        min_region_size=100,
        contrast_merge_thresh=22.0,
    )
    dist_mat = seg._compute_color_distance_matrix(colors)
    segmented, region_colors = seg._get_regions_pbnify(mat, color_dist_matrix=dist_mat)

    # All 10 repetitive white dots merged into blue dress
    assert not any(c == 1 for c in region_colors.values())
    # Both unique dark eyes preserved
    assert region_colors[int(segmented[42, 152])] == 3
    assert region_colors[int(segmented[42, 182])] == 3
