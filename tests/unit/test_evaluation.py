"""Unit tests for backend.evaluation (metrics, advisor, overlay)."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from pbn_node.backend.evaluation import (
    EvaluationMetrics,
    analyze_result,
    evaluate_frame,
    evaluate_metrics,
    render_diagnostic_overlay,
)
from pbn_node.backend.models import ColorPalette, LabelData, ProcessingParameters, SVGResult
from pbn_node.pbn_pipeline import ImageProcessor

EXAMPLE_DIR = Path(__file__).parents[2] / "example_inputs"


def _make_svg_result(
    regions: dict[int, Polygon],
    region_colors: dict[int, int] | None = None,
    working_size: tuple[int, int] = (200, 200),
    hex_colors: list[str] | None = None,
    skipped_regions: set[int] | None = None,
) -> SVGResult:
    hex_list = hex_colors or ["#ff0000", "#0000ff"]
    bgr_list = [[int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16)] for h in hex_list]
    bgr_arr = np.array(bgr_list, dtype=np.uint8).reshape(1, -1, 3)
    lab_colors = cv2.cvtColor(bgr_arr, cv2.COLOR_BGR2LAB)[0].astype(np.float32)

    palette = ColorPalette(colors=lab_colors, hex_colors=hex_list, color_count=len(hex_list))
    skipped = skipped_regions or set()
    positions = {}
    font_sizes = {}
    for rid, poly in regions.items():
        if rid not in skipped:
            c = poly.representative_point()
            positions[rid] = Point(c.x, c.y)
            font_sizes[rid] = 12

    return SVGResult(
        svg_content="<svg></svg>",
        color_palette=palette,
        processing_time=0.05,
        region_count=len(regions),
        label_count=len(positions),
        cleaned_regions=regions,
        label_data=LabelData(positions=positions, font_sizes=font_sizes, skipped_regions=skipped),
        quantized=np.zeros((working_size[1], working_size[0], 3), dtype=np.uint8),
        region_colors=region_colors or dict.fromkeys(regions, 0),
        working_size=working_size,
    )


def test_working_size_coverage_handles_downscaled_inputs():
    # Regions live in 128x128 working_size, even if caller passes larger image_shape
    regions = {1: Polygon([(0, 0), (128, 0), (128, 128), (0, 128)])}
    res = _make_svg_result(regions, working_size=(128, 128))
    m = analyze_result(res, image_shape=(512, 512, 3))
    assert m.working_width == 128
    assert m.working_height == 128
    assert m.fill_coverage > 0.99


def test_hole_aware_fill_coverage_detects_missing_interior():
    # 100x100 outer square with 40x40 hole (hole area = 1600 -> 16% missing)
    outer = [(0, 0), (100, 0), (100, 100), (0, 100)]
    hole = [(30, 30), (70, 30), (70, 70), (30, 70)]
    poly_with_hole = Polygon(outer, [hole])
    res = _make_svg_result({1: poly_with_hole}, working_size=(100, 100))
    m = analyze_result(res)
    assert 0.80 <= m.fill_coverage <= 0.86


def test_thin_sliver_and_micro_region_detection():
    # Region 1: large 180x180 square; Region 2: 2px-wide ribbon; Region 3: 6x6 micro square
    r1 = Polygon([(0, 0), (180, 0), (180, 180), (0, 180)])
    r2 = Polygon([(182, 0), (184, 0), (184, 150), (182, 150)])
    r3 = Polygon([(190, 10), (196, 10), (196, 16), (190, 16)])
    res = _make_svg_result({1: r1, 2: r2, 3: r3}, working_size=(200, 200), skipped_regions={2, 3})
    params = ProcessingParameters(num_colors=2, min_region_width=5)
    m = analyze_result(res, params)
    assert 2 in m.thin_region_ids
    assert 1 not in m.thin_region_ids
    assert 3 in m.micro_region_ids
    assert m.thin_sliver_count >= 1
    assert m.micro_region_count >= 1


def test_custom_palette_and_auto_k_suppress_invalid_tweaks():
    regions = {
        1: Polygon([(0, 0), (100, 0), (100, 200), (0, 200)]),
        2: Polygon([(100, 0), (200, 0), (200, 200), (100, 200)]),
    }
    res = _make_svg_result(regions, region_colors={1: 0, 2: 1}, working_size=(200, 200))

    # Synthetic metrics with high chromatic error + low efficiency
    m = analyze_result(res)
    m.chromatic_p95_delta_e = 28.0
    m.dark_p95_delta_e = 26.0
    m.mean_delta_e = 15.0
    m.p95_delta_e = 25.0
    m.color_efficiency = 0.4

    # 1. custom_palette must never suggest K-means tweaks
    cp_params = ProcessingParameters(num_colors=12, custom_palette="acrylic_12")
    cp_rep = evaluate_metrics(m, cp_params, strictness="balanced")
    for k in ("chroma_weight", "shadow_lift", "ciede2000_merge_thresh", "num_colors"):
        assert k not in cp_rep.suggested_params

    # 2. auto k (num_colors=None) must not emit PALETTE_OVER_COLLAPSED
    auto_params = ProcessingParameters(num_colors=None)
    auto_rep = evaluate_metrics(m, auto_params, strictness="balanced")
    assert all(i.code != "PALETTE_OVER_COLLAPSED" for i in auto_rep.issues)


def test_print_width_cm_flags_small_physical_details():
    regions = {i: Polygon([(i * 10, 0), (i * 10 + 4, 0), (i * 10 + 4, 4), (i * 10, 4)]) for i in range(1, 20)}
    res = _make_svg_result(regions, working_size=(400, 400))
    # 400 px at 5 cm -> 0.125 mm/px -> 4x4 px = 0.25 mm^2 (< 2 mm^2)
    params = ProcessingParameters(num_colors=2, print_width_cm=5.0)
    m = analyze_result(res, params)
    assert m.print_tiny_area_count == 19
    rep = evaluate_metrics(m, params, strictness="balanced")
    assert any(i.code == "PRINT_LEGIBILITY" for i in rep.issues)


def test_conflict_resolution_flat_art_overrides_smoothing():
    m = EvaluationMetrics(
        working_width=512,
        working_height=512,
        total_regions=100,
        speck_count=40,
        speck_ratio=0.4,
        micro_region_count=35,
        micro_region_ratio=0.35,
        thin_sliver_count=10,
        thin_sliver_ratio=0.10,
        largest_region_ratio=0.25,
        labeled_count=85,
        unlabeled_count=15,
        label_coverage=0.85,
        fill_coverage=0.99,
        render_coverage=0.995,
        renderer_delta=0.005,
        actual_color_count=12,
        requested_color_count=12,
        color_efficiency=1.0,
        input_flatness=0.85,
    )
    params = ProcessingParameters(num_colors=12, preset="balanced", use_bilateral=True, smoothing_kernel_size=9)
    rep = evaluate_metrics(m, params, strictness="balanced")
    assert rep.suggested_params.get("preset") == "flat_art"
    # Must NOT emit conflicting photo smoothing override when preset="flat_art" is already suggested
    assert "smoothing_kernel_size" not in rep.suggested_params


def test_overlay_modes_return_valid_bgr_images():
    regions = {
        1: Polygon([(0, 0), (100, 0), (100, 128), (0, 128)]),
        2: Polygon([(100, 0), (128, 0), (128, 128), (100, 128)]),
    }
    res = _make_svg_result(regions, region_colors={1: 0, 2: 1}, working_size=(128, 128), skipped_regions={2})
    src = np.full((128, 128, 3), 120, dtype=np.uint8)
    barrier = np.zeros((128, 128), dtype=np.float32)
    barrier[:, 100] = 0.9

    params = ProcessingParameters(num_colors=2)
    rep = evaluate_frame(res, params, source_thumb_bgr=src, barrier_map=barrier)

    for mode in ("summary", "color_error", "paintability", "gaps_and_edges"):
        img = render_diagnostic_overlay(res, rep, source_thumb_bgr=src, barrier_map=barrier, overlay_mode=mode)
        assert img.dtype == np.uint8
        assert img.ndim == 3 and img.shape[2] == 3
        assert img.shape[0] > 128  # includes header bar


def test_topology_gaps_suggest_simplification_and_shared_borders():
    m = EvaluationMetrics(
        working_width=512,
        working_height=512,
        total_regions=50,
        speck_count=2,
        speck_ratio=0.04,
        micro_region_count=2,
        micro_region_ratio=0.04,
        thin_sliver_count=0,
        thin_sliver_ratio=0.0,
        largest_region_ratio=0.25,
        labeled_count=49,
        unlabeled_count=1,
        label_coverage=0.98,
        fill_coverage=0.91,
        render_coverage=0.98,
        renderer_delta=0.07,
        actual_color_count=12,
        requested_color_count=12,
        color_efficiency=1.0,
    )
    params = ProcessingParameters(num_colors=12, simplification=2.0, use_shared_borders=False)
    rep = evaluate_metrics(m, params, strictness="balanced")
    assert not rep.passed
    assert rep.verdict == "FAIL"
    assert rep.suggested_params.get("simplification") == 1.0
    assert rep.suggested_params.get("use_shared_borders") is True


@pytest.fixture(scope="module")
def example_calibration_runs():
    cake_path = EXAMPLE_DIR / "cake-flat.png"
    boat_path = EXAMPLE_DIR / "boat.webp"
    if not cake_path.exists() or not boat_path.exists():
        pytest.skip("Example fixtures not present")

    from pbn_node.backend.preprocessing.preprocessor import Preprocessor
    from pbn_node.pbn_node import PRESETS

    proc = ImageProcessor()

    cake = cv2.imread(str(cake_path))
    cake_flatness = Preprocessor.estimate_flatness(cake)
    cake_thumb = cv2.resize(cake, (512, 341), interpolation=cv2.INTER_AREA)

    p_bal = ProcessingParameters(num_colors=24, preset="balanced", **PRESETS["balanced"])
    res_bal = proc.process_array(cake, p_bal)

    p_flat = ProcessingParameters(num_colors=24, preset="flat_art", **PRESETS["flat_art"])
    res_flat = proc.process_array(cake, p_flat)

    boat = cv2.imread(str(boat_path))
    boat_flatness = Preprocessor.estimate_flatness(boat)
    boat_thumb = cv2.resize(boat, (512, 341), interpolation=cv2.INTER_AREA)
    res_boat = proc.process_array(boat, p_bal)

    return {
        "cake_bal": (res_bal, p_bal, cake_thumb, cake_flatness),
        "cake_flat": (res_flat, p_flat, cake_thumb, cake_flatness),
        "boat_bal": (res_boat, p_bal, boat_thumb, boat_flatness),
    }


@pytest.mark.parametrize("strictness", ["lenient", "balanced"])
def test_calibration_on_example_fixtures(strictness, example_calibration_runs):
    res_bal, p_bal, cake_thumb, cake_flatness = example_calibration_runs["cake_bal"]
    rep_bal = evaluate_frame(
        res_bal, p_bal, strictness=strictness, source_thumb_bgr=cake_thumb, input_flatness=cake_flatness
    )
    assert rep_bal.passed, f"cake-flat balanced failed on {strictness}: {rep_bal.summary_text}"
    assert rep_bal.score >= 70

    res_flat, p_flat, cake_thumb, cake_flatness = example_calibration_runs["cake_flat"]
    rep_flat = evaluate_frame(
        res_flat, p_flat, strictness=strictness, source_thumb_bgr=cake_thumb, input_flatness=cake_flatness
    )
    assert rep_flat.passed, f"cake-flat flat_art failed on {strictness}: {rep_flat.summary_text}"
    assert rep_flat.metrics.micro_region_ratio < 0.16
    assert rep_flat.score >= 88
    assert rep_flat.suggested_params.get("preset") != "balanced"

    res_boat, p_bal, boat_thumb, boat_flatness = example_calibration_runs["boat_bal"]
    rep_boat = evaluate_frame(
        res_boat, p_bal, strictness=strictness, source_thumb_bgr=boat_thumb, input_flatness=boat_flatness
    )
    assert rep_boat.passed, f"boat balanced failed on {strictness}: {rep_boat.summary_text}"
    assert rep_boat.score >= 80


def test_rasterize_colored_regions_matches_inter_area_downscale():
    from pbn_node.backend.evaluation.metrics import _compute_color_fidelity

    # High-frequency diagonal split at 1024x1024 -> downscaled to 256x256 source thumb
    regions = {
        1: Polygon([(0, 0), (1024, 0), (0, 1024)]),
        2: Polygon([(1024, 0), (1024, 1024), (0, 1024)]),
    }
    palette = ColorPalette(
        colors=np.array([[30, 128, 128], [230, 128, 128]], dtype=np.float32),
        hex_colors=["#141414", "#ebebeb"],
        color_count=2,
    )
    res = _make_svg_result(regions, region_colors={1: 0, 2: 1}, working_size=(1024, 1024))
    res = SVGResult(
        svg_content=res.svg_content,
        color_palette=palette,
        processing_time=0.1,
        region_count=2,
        label_count=2,
        cleaned_regions=regions,
        label_data=res.label_data,
        quantized=np.zeros((1024, 1024, 3), dtype=np.uint8),
        region_colors={1: 0, 2: 1},
        shared_borders={},
        working_size=(1024, 1024),
    )

    full = np.full((1024, 1024, 3), 235, dtype=np.uint8)
    cv2.fillPoly(full, [np.array([[0, 0], [1024, 0], [0, 1024]], dtype=np.int32)], (20, 20, 20))
    thumb = cv2.resize(full, (256, 256), interpolation=cv2.INTER_AREA)

    mean_de, p95_de, _, _, _ = _compute_color_fidelity(res, thumb)
    assert mean_de < 0.5
    assert p95_de < 0.5


def test_invalid_lineart_prior_warning_emitted():
    res = _make_svg_result({1: Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])}, region_colors={1: 0})
    rep = evaluate_frame(
        res,
        ProcessingParameters(num_colors=2, preset="flat_art"),
        prior_warnings=["lineart matches input image (bypassed LineArtPreprocessor?); ignored"],
    )
    codes = {i.code for i in rep.issues}
    assert "INVALID_LINEART_PRIOR" in codes
    assert "EDGE_VIOLATION" not in codes
    assert "lineart_strength" not in rep.suggested_params


def test_detail_over_smoothed_oversized_min_region_and_escalation_caps():
    m_det = EvaluationMetrics(
        working_width=1536,
        working_height=1024,
        total_regions=400,
        speck_count=5,
        speck_ratio=0.01,
        micro_region_count=5,
        micro_region_ratio=0.01,
        thin_sliver_count=2,
        thin_sliver_ratio=0.005,
        largest_region_ratio=0.25,
        labeled_count=400,
        unlabeled_count=0,
        label_coverage=1.0,
        fill_coverage=1.0,
        render_coverage=1.0,
        renderer_delta=0.0,
        actual_color_count=24,
        requested_color_count=24,
        color_efficiency=1.0,
        source_detail_loss=0.16,
        input_flatness=0.68,
    )
    p_bad = ProcessingParameters(
        num_colors=24,
        preset="custom",
        min_region_size=430,
        contrast_merge_thresh=0.0,
        smoothing_kernel_size=11,
        use_bilateral=True,
    )
    rep = evaluate_metrics(m_det, p_bad, strictness="balanced")
    codes = {i.code for i in rep.issues}
    assert "DETAIL_OVER_SMOOTHED" in codes
    assert "OVERSIZED_MIN_REGION" in codes
    assert rep.suggested_params.get("min_region_size") == 0
    assert rep.suggested_params.get("contrast_merge_thresh", 0.0) >= 20.0

    # Escalation caps: min_region_width <= 6, smoothing_kernel_size <= 11
    m_sliv = EvaluationMetrics(
        working_width=1536,
        working_height=1024,
        total_regions=500,
        speck_count=150,
        speck_ratio=0.30,
        micro_region_count=150,
        micro_region_ratio=0.30,
        thin_sliver_count=120,
        thin_sliver_ratio=0.24,
        largest_region_ratio=0.20,
        labeled_count=400,
        unlabeled_count=100,
        label_coverage=0.80,
        fill_coverage=1.0,
        render_coverage=1.0,
        renderer_delta=0.0,
        actual_color_count=24,
        requested_color_count=24,
        color_efficiency=1.0,
        input_flatness=0.45,
    )
    p_cap = ProcessingParameters(
        num_colors=24,
        preset="balanced",
        min_region_width=5,
        smoothing_kernel_size=11,
        use_bilateral=True,
    )
    rep_cap = evaluate_metrics(m_sliv, p_cap, strictness="balanced")
    assert rep_cap.suggested_params.get("min_region_width", 5) <= 6
    assert rep_cap.suggested_params.get("smoothing_kernel_size", 11) <= 11
    assert rep_cap.suggested_params.get("min_region_size", 0) <= 240


def test_inverted_lineart_and_invalid_prior_advisor_rules():
    res = _make_svg_result({1: Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])}, region_colors={1: 0})
    params = ProcessingParameters(num_colors=2, preset="flat_art")

    rep_t = evaluate_frame(
        res,
        params,
        prior_warnings=["lineart polarity looks inverted; ignored — set invert_lineart=True"],
    )
    assert "INVERT_LINEART_NEEDED" in {i.code for i in rep_t.issues}
    assert rep_t.suggested_params.get("invert_lineart") is True

    rep_f = evaluate_frame(
        res,
        params,
        prior_warnings=["lineart polarity looks inverted; ignored — set invert_lineart=False"],
    )
    assert "INVERT_LINEART_NEEDED" in {i.code for i in rep_f.issues}
    assert rep_f.suggested_params.get("invert_lineart") is False

    rep_p = evaluate_frame(
        res,
        params,
        prior_warnings=["depth matches input image (bypassed depth preprocessor?); ignored"],
    )
    assert "INVALID_PRIOR" in {i.code for i in rep_p.issues}
    assert "INVALID_LINEART_PRIOR" not in {i.code for i in rep_p.issues}


def test_ai_preprocess_tip_only_on_noisy_photo_with_warnings():
    params = ProcessingParameters(num_colors=24, preset="balanced")

    # Photo (flatness 0.15 < 0.35) + excess micro warning -> info AI_PREPROCESS_TIP
    m_noisy_warn = EvaluationMetrics(
        working_width=1024,
        working_height=1024,
        total_regions=500,
        speck_count=120,
        speck_ratio=0.24,
        micro_region_count=120,
        micro_region_ratio=0.24,
        thin_sliver_count=5,
        thin_sliver_ratio=0.01,
        largest_region_ratio=0.20,
        labeled_count=490,
        unlabeled_count=10,
        label_coverage=0.98,
        fill_coverage=1.0,
        render_coverage=1.0,
        renderer_delta=0.0,
        actual_color_count=24,
        requested_color_count=24,
        color_efficiency=1.0,
        input_flatness=0.15,
    )
    rep_tip = evaluate_metrics(m_noisy_warn, params, strictness="balanced")
    tips = [i for i in rep_tip.issues if i.code == "AI_PREPROCESS_TIP"]
    assert len(tips) == 1
    assert tips[0].severity == "info"
    assert tips[0].param_tweaks == {}

    # Flat art (0.70 >= 0.35) with same warning -> no AI_PREPROCESS_TIP
    m_flat = EvaluationMetrics(**{**m_noisy_warn.__dict__, "input_flatness": 0.70})
    rep_flat = evaluate_metrics(m_flat, params, strictness="balanced")
    assert "AI_PREPROCESS_TIP" not in {i.code for i in rep_flat.issues}

    # Clean photo (0.15) with zero warnings -> no AI_PREPROCESS_TIP
    m_clean = EvaluationMetrics(
        **{
            **m_noisy_warn.__dict__,
            "speck_count": 5,
            "speck_ratio": 0.01,
            "micro_region_count": 5,
            "micro_region_ratio": 0.01,
        }
    )
    rep_clean = evaluate_metrics(m_clean, params, strictness="balanced")
    assert "AI_PREPROCESS_TIP" not in {i.code for i in rep_clean.issues}


def test_area_weighted_label_coverage_ignores_tiny_unlabeled_specks():
    # Large 100x100 labeled region + two 5x6 (30 px²) skipped specks
    r_big = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])
    s1 = Polygon([(105, 0), (110, 0), (110, 6), (105, 6)])
    s2 = Polygon([(105, 10), (110, 10), (110, 16), (105, 16)])
    res_specks = _make_svg_result(
        {1: r_big, 2: s1, 3: s2},
        region_colors={1: 0, 2: 1, 3: 1},
        working_size=(120, 120),
        skipped_regions={2, 3},
    )
    rep_specks = evaluate_frame(res_specks, ProcessingParameters(num_colors=2), strictness="balanced")
    assert rep_specks.metrics.label_coverage > 0.99
    assert "LOW_LABEL_COVERAGE" not in {i.code for i in rep_specks.issues}

    # Contrast with a large 5000 px² unlabeled region -> drops coverage and triggers LOW_LABEL_COVERAGE
    r_unlabeled = Polygon([(100, 0), (150, 0), (150, 100), (100, 100)])
    res_missing = _make_svg_result(
        {1: r_big, 2: r_unlabeled},
        region_colors={1: 0, 2: 1},
        working_size=(160, 120),
        skipped_regions={2},
    )
    rep_missing = evaluate_frame(res_missing, ProcessingParameters(num_colors=2), strictness="balanced")
    assert rep_missing.metrics.label_coverage < 0.70
    assert "LOW_LABEL_COVERAGE" in {i.code for i in rep_missing.issues}
    assert "area" in rep_missing.summary_text.lower()


def test_overlay_downscaled_preserves_donut_hole_gaps_and_ignores_skipped_hairline():
    # 1600x1600 (> 1280px max_edge so overlay downscales) donut with empty 400x400 interior hole
    donut = Polygon(
        [(0, 0), (1600, 0), (1600, 1600), (0, 1600)],
        holes=[[(600, 600), (1000, 600), (1000, 1000), (600, 1000)]],
    )
    # Thin 1.5px-wide hairline (area = 150 > min_flag_area, approx_width ~ 1.5 < 2.2 * res_scale)
    hairline = Polygon([(10, 10), (110, 10), (110, 11.5), (10, 11.5)])
    res = _make_svg_result(
        {1: donut, 2: hairline},
        region_colors={1: 0, 2: 1},
        working_size=(1600, 1600),
        skipped_regions={2},
    )
    rep = evaluate_frame(res, ProcessingParameters(num_colors=2), strictness="balanced")
    overlay = render_diagnostic_overlay(res, rep, overlay_mode="summary")
    body = overlay[44:, :, :]  # strip 44px header bar
    # Center of the donut hole must be pure red (0, 0, 255) in BGR — not painted over!
    cy, cx = body.shape[0] // 2, body.shape[1] // 2
    assert tuple(int(v) for v in body[cy, cx]) == (0, 0, 255)
    # Skipped thin hairline should NOT be flagged amber (0, 180, 255)
    amber_px = np.all(body == np.array([0, 180, 255], dtype=np.uint8), axis=-1)
    assert not np.any(amber_px)


def test_low_label_coverage_suggests_leader_lines_before_min_region_size():
    r_big = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])
    r_unlabeled = Polygon([(100, 0), (160, 0), (160, 100), (100, 100)])
    res = _make_svg_result(
        {1: r_big, 2: r_unlabeled},
        region_colors={1: 0, 2: 1},
        working_size=(160, 120),
        skipped_regions={2},
    )
    params = ProcessingParameters(num_colors=2, preset="flat_art", use_leader_lines=False)
    rep = evaluate_frame(res, params, strictness="balanced")
    assert "LOW_LABEL_COVERAGE" in {i.code for i in rep.issues}
    assert rep.suggested_params.get("use_leader_lines") is True
    assert "min_region_size" not in rep.suggested_params
