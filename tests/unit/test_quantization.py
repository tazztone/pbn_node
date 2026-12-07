from unittest.mock import patch

import cv2
import numpy as np
import pytest

from pbn_node.backend.quantization.quantizer import ColorQuantizer


@pytest.mark.unit
def test_detect_monochrome():
    quantizer = ColorQuantizer()

    # Clearly monochrome
    img_gray = np.ones((100, 100, 3), dtype=np.uint8) * 128
    assert quantizer.detect_monochrome(img_gray) is True

    # Pure white
    img_white = np.ones((100, 100, 3), dtype=np.uint8) * 255
    assert quantizer.detect_monochrome(img_white) is True

    # Pure black
    img_black = np.zeros((100, 100, 3), dtype=np.uint8)
    assert quantizer.detect_monochrome(img_black) is True

    # Clearly colored
    img_color = np.zeros((100, 100, 3), dtype=np.uint8)
    img_color[:50, :50] = [255, 0, 0]
    img_color[50:, 50:] = [0, 255, 0]
    assert quantizer.detect_monochrome(img_color) is False


@pytest.mark.unit
def test_quantize_fixed_k(sample_image_np):
    quantizer = ColorQuantizer()
    k = 4
    quantized, palette = quantizer.quantize(sample_image_np, num_colors=k)

    assert palette.color_count == k
    assert len(palette.hex_colors) == k
    assert quantized.shape == sample_image_np.shape


@pytest.mark.unit
def test_auto_select_k_exception(sample_image_np):
    quantizer = ColorQuantizer()

    # Bypass monochrome check to reach KneeLocator, and mock KneeLocator to raise an Exception
    with (
        patch.object(quantizer, "detect_monochrome", return_value=False),
        patch("pbn_node.backend.quantization.quantizer.KneeLocator", side_effect=Exception("Test Exception")),
    ):
        k = quantizer.auto_select_k(sample_image_np)

    expected_k = min((quantizer.min_k + quantizer.max_k) // 2, quantizer.k_cap)
    assert k == expected_k


@pytest.mark.unit
def test_quantize_auto_k(sample_image_np):
    quantizer = ColorQuantizer()
    quantized, palette = quantizer.quantize(sample_image_np, num_colors=None)

    assert palette.color_count >= quantizer.min_k
    assert palette.color_count <= quantizer.k_cap


@pytest.mark.unit
def test_standard_lab_chroma_preserves_small_saturated_accent():
    # 98% multi-shade beige/tan bands + ~2% bright yellow accent
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:25, :] = [180, 195, 210]  # Light tan (BGR)
    img[25:50, :] = [145, 165, 185]  # Mid tan
    img[50:75, :] = [110, 130, 155]  # Warm brown
    img[75:, :] = [75, 95, 120]  # Dark brown
    img[42:56, 42:56] = [10, 225, 250]  # ~2% bright yellow accent (BGR)

    quantizer = ColorQuantizer(use_palette_merge=True, ciede2000_merge_thresh=8.0, chroma_weight=1.25)
    quantized, palette = quantizer.quantize(img, num_colors=6)

    # The yellow accent center pixel should stay distinctly yellow (high R & G, low B in BGR)
    accent_bgr = quantized[49, 49].astype(int)
    assert accent_bgr[2] > 180 and accent_bgr[1] > 170 and accent_bgr[0] < 90
    assert palette.color_count <= 6


@pytest.mark.unit
def test_shadow_lift_separates_dark_tones_without_washing_out_blacks():
    # Light sky + two distinct dark tones (dark navy vs dark olive-green)
    img = np.zeros((90, 90, 3), dtype=np.uint8)
    img[:45, :] = [235, 190, 130]  # Bright sky (BGR)
    img[45:, :45] = [65, 30, 22]  # Dark navy (BGR)
    img[45:, 45:] = [25, 55, 28]  # Dark olive-green (BGR)

    quantizer = ColorQuantizer(use_palette_merge=False, shadow_lift=0.35, chroma_weight=1.25)
    quantized, palette = quantizer.quantize(img, num_colors=3)

    assert palette.color_count == 3
    navy_bgr = quantized[65, 20].astype(int)
    olive_bgr = quantized[65, 65].astype(int)
    # Dark navy and dark olive stay distinct and faithfully dark (not washed out)
    assert not np.array_equal(navy_bgr, olive_bgr)
    assert navy_bgr[0] > navy_bgr[1] and int(np.mean(navy_bgr)) < 60
    assert olive_bgr[1] > olive_bgr[0] and int(np.mean(olive_bgr)) < 60


@pytest.mark.unit
def test_weighted_pair_merge_preserves_dominant_color_and_high_k_scaling():
    # Dominant blue block (90%) + tiny slightly-shifted blue (10%), plus 14+ distinct colors at k=24
    # First test weighted centroid merge directly with k=2 where 2 close clusters merge
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:, :90] = [200, 60, 40]  # 90% BGR
    img[:, 90:] = [185, 72, 52]  # 10% close neighbor (dE ~5-7)

    quantizer = ColorQuantizer(use_palette_merge=True, ciede2000_merge_thresh=12.0, use_ciede2000=True)
    quantized, palette = quantizer.quantize(img, num_colors=2)
    assert palette.color_count <= 2
    # Merged dominant color should stay much closer to the 90% block than a 50/50 average
    dom_bgr = quantized[50, 20].astype(float)
    assert np.linalg.norm(dom_bgr - np.array([200.0, 60.0, 40.0])) < 5.0

    # High-k scaling: 24 distinct colors ~9 dE apart should not collapse below k at merge_thresh=10.0
    rng = np.random.default_rng(123)
    grid = np.zeros((120, 120, 3), dtype=np.uint8)
    hues = np.linspace(0, 170, 24, dtype=np.uint8)
    for idx, h_val in enumerate(hues):
        r, c = divmod(idx, 6)
        hsv_patch = np.full((30, 20, 3), [int(h_val), 200, 180 if idx % 2 == 0 else 235], dtype=np.uint8)
        grid[r * 30 : (r + 1) * 30, c * 20 : (c + 1) * 20] = cv2.cvtColor(hsv_patch, cv2.COLOR_HSV2BGR)
    assert rng is not None
    q_hi = ColorQuantizer(use_palette_merge=True, ciede2000_merge_thresh=10.0, use_ciede2000=True)
    _, pal_hi = q_hi.quantize(grid, num_colors=24)
    assert pal_hi.color_count >= 20
