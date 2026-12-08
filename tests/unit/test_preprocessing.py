import cv2
import numpy as np
import pytest

from pbn_node.backend.preprocessing.preprocessor import Preprocessor


@pytest.mark.unit
def test_bilateral_filter(sample_image_np):
    """Test that bilateral_filter returns an array of the same shape and dtype."""
    preprocessor = Preprocessor()
    filtered = preprocessor.bilateral_filter(sample_image_np)

    assert filtered.shape == sample_image_np.shape
    assert filtered.dtype == sample_image_np.dtype


@pytest.mark.unit
def test_preprocess_output_shape(sample_image_np):
    preprocessor = Preprocessor()
    processed = preprocessor.preprocess(sample_image_np)

    assert processed.shape == sample_image_np.shape
    assert processed.dtype == sample_image_np.dtype


@pytest.mark.unit
def test_histogram_equalization_output_shape(sample_image_np):
    """Test that histogram_equalization maintains shape and dtype."""
    preprocessor = Preprocessor()
    processed = preprocessor.histogram_equalization(sample_image_np)

    assert processed.shape == sample_image_np.shape
    assert processed.dtype == sample_image_np.dtype


@pytest.mark.unit
def test_histogram_equalization_invalid_channels():
    """Test that histogram_equalization fails gracefully on single channel images."""
    preprocessor = Preprocessor()
    # Create a 1-channel image instead of 3-channel
    grayscale_img = np.zeros((128, 128), dtype=np.uint8)

    # OpenCV cvtColor should fail since it expects BGR for BGR2LAB conversion
    with pytest.raises(cv2.error):
        preprocessor.histogram_equalization(grayscale_img)


def test_estimate_flatness_distinguishes_flat_art_from_noisy_photo():
    prep = Preprocessor()
    flat = np.full((128, 128, 3), 180, dtype=np.uint8)
    flat[:, 64:] = [60, 120, 220]
    rng = np.random.default_rng(7)
    noisy = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)

    assert prep.estimate_flatness(flat) >= 0.85
    assert prep.estimate_flatness(noisy) <= 0.25


def test_auto_preprocess_preserves_flat_art_detail():
    prep = Preprocessor()
    flat = np.full((64, 64, 3), 200, dtype=np.uint8)
    flat[20:44, 30:32] = [155, 155, 155]  # 2px medium-contrast feature

    out_std = prep.preprocess(flat, auto_preprocess=False)
    out_auto = prep.preprocess(flat, auto_preprocess=True)

    err_std = float(np.mean(np.abs(out_std[20:44, 30:32].astype(np.float32) - 155.0)))
    err_auto = float(np.mean(np.abs(out_auto[20:44, 30:32].astype(np.float32) - 155.0)))
    assert err_auto < err_std


def test_preprocess_use_bilateral_false_bypasses_blur():
    prep = Preprocessor()
    img = np.full((32, 32, 3), 200, dtype=np.uint8)
    img[10:20, 15:17] = [30, 40, 50]
    out = prep.preprocess(img, use_bilateral=False)
    assert np.array_equal(out, img)
    assert out is not img


@pytest.mark.unit
def test_bilateral_filter_suppresses_polka_dot_speckles_keeps_step_edge():
    prep = Preprocessor()
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :32] = [210, 120, 40]
    img[:, 32:] = [40, 180, 220]
    # Isolated 2x2 polka-dot speckle inside left half
    img[20:22, 14:16] = [250, 250, 250]

    filtered = prep.bilateral_filter(img)
    # 2x2 speckle is erased by rank-order median
    assert np.allclose(filtered[20:22, 14:16], [210, 120, 40], atol=5)
    # Sharp step edge stays intact away from boundary
    assert np.allclose(filtered[32, 10], [210, 120, 40], atol=5)
    assert np.allclose(filtered[32, 50], [40, 180, 220], atol=5)


def test_estimate_flatness_separates_flat_art_from_photos():
    import pathlib

    ex_dir = pathlib.Path(__file__).resolve().parents[2] / "example_inputs"
    cake_flat = ex_dir / "cake-flat.png"
    boat = ex_dir / "boat.webp"
    cake_photo = ex_dir / "cake.jpg"
    cake_paint = ex_dir / "cake-painterly.png"
    if not cake_flat.exists():
        pytest.skip("example_inputs not present")

    assert Preprocessor.estimate_flatness(cv2.imread(str(cake_flat))) >= 0.62
    if boat.exists():
        f_boat = Preprocessor.estimate_flatness(cv2.imread(str(boat)))
        assert 0.35 <= f_boat < 0.62
    if cake_photo.exists():
        assert Preprocessor.estimate_flatness(cv2.imread(str(cake_photo))) < 0.35
    if cake_paint.exists():
        assert Preprocessor.estimate_flatness(cv2.imread(str(cake_paint))) < 0.35
