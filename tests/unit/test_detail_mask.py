"""Unit tests for spatial detail_mask and auto_saliency across Stages 1-5."""

from unittest.mock import patch

import numpy as np
import pytest
import torch

from pbn_node.backend.models import PerceptionInputs
from pbn_node.backend.preprocessing.preprocessor import Preprocessor
from pbn_node.backend.preprocessing.saliency import compute_spectral_residual_saliency
from pbn_node.backend.quantization.quantizer import ColorQuantizer
from pbn_node.backend.segmentation.segmenter import RegionSegmenter
from pbn_node.pbn_node import PaintByNumberNode


@pytest.mark.unit
def test_spectral_residual_saliency_highlights_focal_spot():
    img = np.full((128, 128, 3), 40, dtype=np.uint8)
    img[58:70, 58:70] = [245, 245, 245]

    sal = compute_spectral_residual_saliency(img)
    assert sal.shape == (128, 128)
    assert sal.dtype == np.float32
    assert float(sal.min()) >= 0.0
    assert float(sal.max()) <= 1.0
    # Center focal spot should have higher peak & mean saliency than quiet corner
    assert float(np.mean(sal[54:74, 54:74])) > float(np.mean(sal[0:20, 0:20]))


@pytest.mark.unit
def test_stage1_detail_mask_preserves_sharp_feature():
    img = np.full((64, 64, 3), 200, dtype=np.uint8)
    # Two identical medium-contrast 2px stripes (diff=45 < bilateral sigmaColor=100):
    # left (unmasked) gets blurred by bilateral; right (masked) is preserved.
    img[20:44, 15:17] = [155, 155, 155]
    img[20:44, 45:47] = [155, 155, 155]

    detail_mask = np.zeros((64, 64), dtype=np.float32)
    detail_mask[:, 32:] = 1.0

    prep = Preprocessor()
    out = prep.preprocess(img, detail_mask=detail_mask, detail_strength=1.0)

    # Masked stripe stays closer to original [155,155,155] than unmasked bilateral-blurred stripe
    err_unmasked = float(np.mean(np.abs(out[20:44, 15:17].astype(np.float32) - 155.0)))
    err_masked = float(np.mean(np.abs(out[20:44, 45:47].astype(np.float32) - 155.0)))
    assert err_masked < err_unmasked


@pytest.mark.unit
def test_stage3_detail_mask_protects_palette_tones():
    # Background: big blue & green. Detail region: two subtle skin/lip tones within DeltaE ~ 7-8.
    img = np.zeros((80, 80, 3), dtype=np.uint8)
    img[:, :40] = [200, 80, 30]
    img[:40, 40:] = [40, 180, 50]
    img[40:60, 40:] = [140, 165, 220]  # Light skin
    img[60:80, 40:] = [125, 145, 215]  # Slightly darker/rosier skin

    detail_mask = np.zeros((80, 80), dtype=np.float32)
    detail_mask[40:, 40:] = 1.0

    q_base = ColorQuantizer(use_palette_merge=True, ciede2000_merge_thresh=10.0, use_ciede2000=True)
    _, pal_base = q_base.quantize(img, num_colors=4, perception=None)

    q_det = ColorQuantizer(use_palette_merge=True, ciede2000_merge_thresh=10.0, use_ciede2000=True)
    perc = PerceptionInputs(detail_mask=detail_mask, detail_strength=1.0)
    _, pal_det = q_det.quantize(img, num_colors=4, perception=perc)

    assert pal_det.color_count >= pal_base.color_count


@pytest.mark.unit
def test_stage4_detail_mask_preserves_small_feature_while_cleaning_background():
    # Two identical 3x8 dark features (area 24 < min_region_size=40, width 3 < min_region_width=5):
    # Left is at detail_mask=0 (should be erased); right is at detail_mask=1 (should survive).
    mat = np.ones((64, 64), dtype=np.int32)
    mat[28:36, 12:15] = 2  # unmasked 3x8 feature
    mat[28:36, 48:51] = 2  # masked 3x8 feature

    detail_mask = np.zeros((64, 64), dtype=np.float32)
    detail_mask[:, 32:] = 1.0

    seg = RegionSegmenter(
        use_ciede2000=False,
        use_thin_cleanup=True,
        min_region_width=5,
        smoothing_kernel_size=9,
        min_region_size=40,
        detail_mask=detail_mask,
        detail_strength=1.0,
    )
    cleaned = seg._thin_region_cleanup(mat, min_width=5)
    # Left 3px run erased; right 3px run preserved
    assert np.all(cleaned[28:36, 12:15] == 1)
    assert np.all(cleaned[28:36, 48:51] == 2)

    # Small-region pass also preserves masked 24px feature while absorbing unmasked 24px feature
    segmented, region_colors = seg._get_regions_pbnify(mat)
    # Left unmasked region merged into background color (color_id 1 -> color_idx 0)
    left_rid = int(segmented[30, 13])
    right_rid = int(segmented[30, 49])
    assert region_colors[left_rid] == 0
    assert region_colors[right_rid] == 1


@pytest.mark.unit
def test_node_detail_mask_2d_3d_and_auto_saliency(sample_image_tensor, tmp_path):
    batch_img = torch.cat([sample_image_tensor, sample_image_tensor], dim=0)
    mask_2d = torch.zeros((128, 128), dtype=torch.float32)
    mask_2d[32:96, 32:96] = 1.0

    with patch("folder_paths.get_temp_directory", return_value=str(tmp_path)):
        out_2d = PaintByNumberNode.execute(
            image=batch_img,
            detail_mask=mask_2d,
            detail_strength=0.8,
            num_colors=4,
            preset="fast",
        )
        out_auto = PaintByNumberNode.execute(
            image=sample_image_tensor,
            auto_saliency=True,
            detail_strength=0.8,
            num_colors=4,
            preset="fast",
        )

    assert out_2d[0].shape == batch_img.shape
    assert out_2d[4].shape == batch_img.shape
    assert out_auto[0].shape == sample_image_tensor.shape
    assert out_auto[4].shape == sample_image_tensor.shape
