import numpy as np
import pytest

from pbn_node.backend.utils.color import cv_to_std_lab


@pytest.mark.unit
def test_cv_to_std_lab_black():
    # cv LAB black: L=0, a=128, b=128
    lab = np.array([[[0, 128, 128]]], dtype=np.uint8)
    std = cv_to_std_lab(lab)
    assert np.allclose(std, np.array([[[0.0, 0.0, 0.0]]], dtype=np.float32))


@pytest.mark.unit
def test_cv_to_std_lab_white():
    # cv LAB white: L=255, a=128, b=128
    lab = np.array([[[255, 128, 128]]], dtype=np.uint8)
    std = cv_to_std_lab(lab)
    assert np.allclose(std, np.array([[[100.0, 0.0, 0.0]]], dtype=np.float32))


@pytest.mark.unit
def test_cv_to_std_lab_extremes():
    # Extremes for a and b
    # cv LAB 0 -> -128, 255 -> 127
    lab = np.array([[[255, 255, 255]], [[0, 0, 0]]], dtype=np.uint8)
    std = cv_to_std_lab(lab)
    assert np.allclose(std[0], np.array([[100.0, 127.0, 127.0]], dtype=np.float32))
    assert np.allclose(std[1], np.array([[0.0, -128.0, -128.0]], dtype=np.float32))


@pytest.mark.unit
def test_cv_to_std_lab_shape():
    # test larger shape
    lab = np.zeros((10, 10, 3), dtype=np.uint8)
    std = cv_to_std_lab(lab)
    assert std.shape == (10, 10, 3)


@pytest.mark.unit
def test_cv_to_std_lab_type():
    # Output type should be float32
    lab = np.zeros((5, 5, 3), dtype=np.uint8)
    std = cv_to_std_lab(lab)
    assert std.dtype == np.float32


@pytest.mark.unit
def test_cv_to_std_lab_invalid_type():
    with pytest.raises((TypeError, AttributeError)):
        cv_to_std_lab(None)
    with pytest.raises((TypeError, AttributeError)):
        cv_to_std_lab([[[1, 2, 3]]])


@pytest.mark.unit
def test_cv_to_std_lab_missing_channels():
    lab = np.zeros((5, 5, 2), dtype=np.uint8)
    with pytest.raises(IndexError):
        cv_to_std_lab(lab)


@pytest.mark.unit
def test_cv_to_std_lab_empty():
    lab = np.array([], dtype=np.uint8).reshape(0, 0, 3)
    std = cv_to_std_lab(lab)
    assert std.shape == (0, 0, 3)
    assert std.size == 0


@pytest.mark.unit
def test_parse_custom_palette_formats_and_dedup():
    from pbn_node.backend.utils.color import parse_custom_palette

    # Presets
    lab12, hex12, names12 = parse_custom_palette("acrylic_12")
    assert lab12.shape == (12, 3)
    assert len(hex12) == 12
    assert names12[0] == "Titanium White"

    lab24, hex24, names24 = parse_custom_palette("ACRYLIC_24")
    assert lab24.shape == (24, 3)
    assert len(hex24) == 24
    assert all(n is not None for n in names24)

    # JSON list of objects
    _, hx_j, nm_j = parse_custom_palette('[{"hex": "#FF0000", "name": "Red"}, {"color": "#00ff00"}]')
    assert hx_j == ["#ff0000", "#00ff00"]
    assert nm_j == ["Red", None]

    # JSON dict {name: hex}
    _, hx_d, nm_d = parse_custom_palette('{"Cadmium Red": "#D22630", "Mars Black": "#1C1C1E"}')
    assert hx_d == ["#d22630", "#1c1c1e"]
    assert nm_d == ["Cadmium Red", "Mars Black"]

    # Lines with comments, names, and duplicates
    spec = """
    // comment line
    #FF0000, Cadmium Red
    Ultramarine Blue: #1E3A8A
    #ff0000, Duplicate Red
    """
    _, hx_l, nm_l = parse_custom_palette(spec)
    assert hx_l == ["#ff0000", "#1e3a8a"]
    assert nm_l == ["Cadmium Red", "Ultramarine Blue"]

    # Inline comma-separated hexes
    _, hx_i, nm_i = parse_custom_palette("#112233, #445566, #778899")
    assert hx_i == ["#112233", "#445566", "#778899"]
    assert nm_i == [None, None, None]

    # Error on <2 colors
    with pytest.raises(ValueError, match="at least 2"):
        parse_custom_palette("#ff0000")
    with pytest.raises(ValueError, match="at least 2"):
        parse_custom_palette("not a palette")


@pytest.mark.unit
def test_prune_and_sort_palette_preserves_names():
    from pbn_node.backend.models import ColorPalette
    from pbn_node.backend.utils.color import prune_and_sort_palette

    colors_lab = np.array(
        [
            [40.0, 128.0, 128.0],  # dark gray
            [240.0, 128.0, 128.0],  # white
            [180.0, 50.0, 200.0],  # unused green
        ],
        dtype=np.float32,
    )
    pal = ColorPalette(
        colors=colors_lab,
        hex_colors=["#282828", "#f0f0f0", "#00ff00"],
        color_count=3,
        names=["Mars Black", "Titanium White", "Unused Green"],
    )
    new_pal, new_rc = prune_and_sort_palette(pal, {1: 0, 2: 1})
    assert new_pal.hex_colors == ["#f0f0f0", "#282828"]
    assert new_pal.names == ["Titanium White", "Mars Black"]
    assert new_rc == {1: 1, 2: 0}


@pytest.mark.unit
def test_quantize_to_fixed_palette_snaps_and_caps():
    from pbn_node.backend.models import PerceptionInputs
    from pbn_node.backend.quantization.quantizer import ColorQuantizer
    from pbn_node.backend.utils.color import parse_custom_palette

    # 3-band image: red, blue, small yellow accent
    img = np.zeros((40, 60, 3), dtype=np.uint8)
    img[:, :30] = [48, 38, 210]  # BGR ~ #d22630 (Cadmium Red)
    img[:, 30:52] = [138, 58, 30]  # BGR ~ #1e3a8a (Ultramarine Blue)
    img[:, 52:] = [22, 199, 242]  # BGR ~ #f2c716 (Cadmium Yellow)

    centers_lab, hex_colors, names = parse_custom_palette("acrylic_12")
    q = ColorQuantizer(use_ciede2000=True)
    quantized, pal = q.quantize_to_fixed_palette(img, centers_lab, hex_colors, names=names, max_colors=2)

    assert quantized.shape == img.shape
    assert pal.color_count == 2
    assert set(pal.hex_colors).issubset(set(hex_colors))
    assert pal.names is not None and len(pal.names) == 2

    # With detail_mask heavily boosting the small yellow strip, yellow survives in top-2
    dm = np.zeros((40, 60), dtype=np.float32)
    dm[:, 52:] = 1.0
    _, pal_dm = q.quantize_to_fixed_palette(
        img,
        centers_lab,
        hex_colors,
        names=names,
        max_colors=2,
        perception=PerceptionInputs(detail_mask=dm, detail_strength=1.0),
    )
    assert "#f2c716" in pal_dm.hex_colors
