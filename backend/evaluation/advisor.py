"""
Rule-based evaluation advisor for Paint-by-Number templates.
Turns EvaluationMetrics + ProcessingParameters into verdicts, scores, and parameter tweaks.
"""

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ..models import ProcessingParameters, SVGResult
from .metrics import EvaluationMetrics, analyze_result

StrictnessLevel = Literal["lenient", "balanced", "print_ready"]
SeverityLevel = Literal["error", "warn", "info"]
VerdictLevel = Literal["PASS", "WARN", "FAIL"]

STRICTNESS_THRESHOLDS: dict[str, dict[str, float]] = {
    "lenient": {
        "err_fill": 0.94,
        "warn_fill": 0.96,
        "err_delta": 0.08,
        "warn_delta": 0.05,
        "err_label": 0.72,
        "warn_label": 0.85,
        "warn_micro": 0.25,
        "err_micro": 0.45,
        "warn_sliver": 0.18,
        "err_sliver": 0.35,
        "warn_mean_de": 10.0,
        "err_mean_de": 16.0,
        "warn_chrom_p95": 24.0,
        "warn_dark_p95": 22.0,
        "warn_edge": 0.55,
        "warn_detail_loss": 0.15,
        "err_detail_loss": 0.25,
    },
    "balanced": {
        "err_fill": 0.96,
        "warn_fill": 0.98,
        "err_delta": 0.05,
        "warn_delta": 0.03,
        "err_label": 0.82,
        "warn_label": 0.92,
        "warn_micro": 0.15,
        "err_micro": 0.30,
        "warn_sliver": 0.10,
        "err_sliver": 0.25,
        "warn_mean_de": 8.0,
        "err_mean_de": 13.0,
        "warn_chrom_p95": 19.0,
        "warn_dark_p95": 18.0,
        "warn_edge": 0.45,
        "warn_detail_loss": 0.10,
        "err_detail_loss": 0.18,
    },
    "print_ready": {
        "err_fill": 0.98,
        "warn_fill": 0.99,
        "err_delta": 0.03,
        "warn_delta": 0.015,
        "err_label": 0.90,
        "warn_label": 0.96,
        "warn_micro": 0.08,
        "err_micro": 0.18,
        "warn_sliver": 0.05,
        "err_sliver": 0.15,
        "warn_mean_de": 6.5,
        "err_mean_de": 11.0,
        "warn_chrom_p95": 16.0,
        "warn_dark_p95": 15.0,
        "warn_edge": 0.35,
        "warn_detail_loss": 0.08,
        "err_detail_loss": 0.15,
    },
}


@dataclass
class DiagnosticIssue:
    """Single evaluation finding with optional parameter tweak suggestions."""

    severity: SeverityLevel
    code: str
    title: str
    detail: str
    param_tweaks: dict[str, Any]
    priority: int = 50


@dataclass
class EvaluationReport:
    """Complete evaluation verdict, score breakdown, and actionable suggestions."""

    passed: bool
    score: int
    sub_scores: dict[str, int]
    verdict: VerdictLevel
    metrics: EvaluationMetrics
    issues: list[DiagnosticIssue]
    suggested_params: dict[str, Any]
    summary_text: str


def _compute_scores(metrics: EvaluationMetrics, strictness: str) -> tuple[int, dict[str, int]]:
    """Compute decomposed 0-100 score and category sub-scores."""
    # Geometry (max 30)
    fill_pen = max(0.0, (0.995 - metrics.fill_coverage) / 0.06) * 20.0
    delta_pen = max(0.0, (metrics.renderer_delta - 0.005) / 0.08) * 15.0
    geo_score = max(0.0, min(30.0, 30.0 - fill_pen - delta_pen))

    # Paintability (max 30)
    lbl_pen = max(0.0, (0.98 - metrics.label_coverage) / 0.30) * 16.0
    micro_pen = max(0.0, (metrics.micro_region_ratio - 0.04) / 0.35) * 10.0
    sliver_pen = max(0.0, (metrics.thin_sliver_ratio - 0.02) / 0.25) * 10.0
    paint_score = max(0.0, min(30.0, 30.0 - lbl_pen - micro_pen - sliver_pen))

    # Color / Palette (max 25)
    color_pen = 0.0
    if metrics.mean_delta_e is not None:
        color_pen += max(0.0, (metrics.mean_delta_e - 3.5) / 12.0) * 14.0
    if metrics.chromatic_p95_delta_e is not None:
        color_pen += max(0.0, (metrics.chromatic_p95_delta_e - 10.0) / 20.0) * 6.0
    if metrics.dark_p95_delta_e is not None:
        color_pen += max(0.0, (metrics.dark_p95_delta_e - 10.0) / 20.0) * 4.0
    if metrics.near_duplicate_pairs > 0:
        color_pen += min(6.0, metrics.near_duplicate_pairs * 2.5)
    if metrics.color_efficiency < 0.72 and metrics.requested_color_count is not None:
        color_pen += (0.72 - metrics.color_efficiency) * 12.0
    if metrics.source_detail_loss is not None and metrics.source_detail_loss > 0.06:
        color_pen += max(0.0, (metrics.source_detail_loss - 0.06) / 0.16) * 10.0
    color_score = max(0.0, min(25.0, 25.0 - color_pen))

    # Structure (max 15 when edge_violation_ratio is present, else redistributed)
    if metrics.edge_violation_ratio is not None:
        edge_pen = max(0.0, (metrics.edge_violation_ratio - 0.15) / 0.55) * 15.0
        struct_score = max(0.0, min(15.0, 15.0 - edge_pen))
        raw_total = geo_score + paint_score + color_score + struct_score
        sub_scores = {
            "geometry": int(round(geo_score)),
            "paintability": int(round(paint_score)),
            "color": int(round(color_score)),
            "structure": int(round(struct_score)),
        }
    else:
        scale = 100.0 / 85.0
        raw_total = (geo_score + paint_score + color_score) * scale
        sub_scores = {
            "geometry": int(round(geo_score)),
            "paintability": int(round(paint_score)),
            "color": int(round(color_score)),
        }

    # Slight strictness calibration modifier so print_ready reflects tighter expectations
    if strictness == "print_ready" and metrics.print_tiny_area_count > 5:
        raw_total = max(0.0, raw_total - min(8.0, metrics.print_tiny_area_count * 0.5))

    total = int(round(max(0.0, min(100.0, raw_total))))
    return total, sub_scores


def _format_summary(
    verdict: VerdictLevel,
    score: int,
    sub_scores: dict[str, int],
    metrics: EvaluationMetrics,
    issues: list[DiagnosticIssue],
    suggested_params: dict[str, Any],
    strictness: str,
) -> str:
    lines = [
        f"PBN Eval [{strictness}]: {verdict} (Score {score}/100)",
        (
            f"Sub-scores: Geo {sub_scores['geometry']}/30 | "
            f"Paint {sub_scores['paintability']}/30 | "
            f"Color {sub_scores['color']}/25"
            + (f" | Struct {sub_scores['structure']}/15" if "structure" in sub_scores else "")
        ),
        (
            f"Regions: {metrics.total_regions} | Labels: {metrics.label_coverage:.1%} area "
            f"({metrics.unlabeled_count} skipped) | Colors: {metrics.actual_color_count}"
            + (f"/{metrics.requested_color_count}" if metrics.requested_color_count else " (auto)")
        ),
        (
            f"Coverage: Fill {metrics.fill_coverage:.1%} / Render {metrics.render_coverage:.1%} "
            f"(delta +{metrics.renderer_delta:.1%}) | "
            f"Micro: {metrics.micro_region_ratio:.1%} | Slivers: {metrics.thin_sliver_ratio:.1%}"
        ),
    ]
    if metrics.mean_delta_e is not None:
        de_line = f"Color Fidelity: Mean dE {metrics.mean_delta_e:.1f} | p95 dE {metrics.p95_delta_e:.1f}"
        if metrics.chromatic_p95_delta_e is not None:
            de_line += f" | Chromatic p95 {metrics.chromatic_p95_delta_e:.1f}"
        if metrics.dark_p95_delta_e is not None:
            de_line += f" | Dark p95 {metrics.dark_p95_delta_e:.1f}"
        if metrics.source_detail_loss is not None:
            de_line += f" | Detail Loss {metrics.source_detail_loss:.1%}"
        lines.append(de_line)

    if issues:
        lines.append("Findings:")
        for issue in issues[:5]:
            tag = issue.severity.upper()
            lines.append(f"  - [{tag}] {issue.title}: {issue.detail}")
    else:
        lines.append("Findings: None — template looks clean and paintable.")

    if suggested_params:
        tweak_str = ", ".join(f"{k}={v!r}" for k, v in suggested_params.items())
        lines.append(f"Suggested Tweaks: {tweak_str}")

    return "\n".join(lines)


def evaluate_metrics(
    metrics: EvaluationMetrics,
    params: ProcessingParameters | None = None,
    strictness: str = "balanced",
) -> EvaluationReport:
    """
    Evaluate computed metrics against strictness thresholds and produce
    conflict-resolved parameter recommendations.
    """
    if strictness not in STRICTNESS_THRESHOLDS:
        strictness = "balanced"
    th = STRICTNESS_THRESHOLDS[strictness]

    p = params if params is not None else ProcessingParameters()
    is_custom_palette = bool(p.custom_palette.strip())
    is_auto_k = p.num_colors is None
    work_pixels = max(metrics.working_width * metrics.working_height, 1)

    issues: list[DiagnosticIssue] = []
    preset_override = False

    # === Stage 0: Invalid / bypassed prior warnings (Priority 97-99) ===
    if metrics.prior_warnings:
        invert_warns = [w for w in metrics.prior_warnings if "invert_lineart=" in w]
        lineart_warns = [w for w in metrics.prior_warnings if "invert_lineart=" not in w and "lineart" in w]
        other_warns = [w for w in metrics.prior_warnings if "invert_lineart=" not in w and "lineart" not in w]
        if invert_warns:
            issues.append(
                DiagnosticIssue(
                    severity="warn",
                    code="INVERT_LINEART_NEEDED",
                    title="Lineart polarity appears inverted",
                    detail="; ".join(invert_warns),
                    param_tweaks={"invert_lineart": "invert_lineart=True" in invert_warns[0]},
                    priority=99,
                )
            )
        if lineart_warns:
            issues.append(
                DiagnosticIssue(
                    severity="warn",
                    code="INVALID_LINEART_PRIOR",
                    title="Invalid/bypassed lineart prior ignored",
                    detail="; ".join(lineart_warns),
                    param_tweaks={},
                    priority=98,
                )
            )
        if other_warns:
            issues.append(
                DiagnosticIssue(
                    severity="warn",
                    code="INVALID_PRIOR",
                    title="Invalid/bypassed perception prior ignored",
                    detail="; ".join(other_warns),
                    param_tweaks={},
                    priority=97,
                )
            )

    # === Stage A: Preset / Input-Style Alignment (Priority 100) ===
    oversized_thresh = max(220, int(work_pixels / 4000))
    is_oversized_min = p.min_region_size is not None and p.min_region_size > oversized_thresh
    if metrics.input_flatness is not None:
        if metrics.input_flatness >= 0.62 and (p.use_bilateral or p.smoothing_kernel_size > 3):
            preset_override = True
            tweaks_a: dict[str, Any] = {"preset": "flat_art"}
            if is_oversized_min:
                tweaks_a["min_region_size"] = 0
            issues.append(
                DiagnosticIssue(
                    severity="warn",
                    code="FLAT_ART_MISMATCH",
                    title="Flat art processed with photo smoothing",
                    detail=(
                        f"Input flatness is {metrics.input_flatness:.2f} (>=0.62), "
                        "but bilateral blur or majority smoothing is enabled."
                    ),
                    param_tweaks=tweaks_a,
                    priority=100,
                )
            )
        elif metrics.input_flatness < 0.35 and (
            p.preset == "flat_art" or (not p.use_bilateral and p.smoothing_kernel_size <= 3)
        ):
            preset_override = True
            tweaks_b: dict[str, Any] = {"preset": "balanced"}
            if is_oversized_min:
                tweaks_b["min_region_size"] = 0
            issues.append(
                DiagnosticIssue(
                    severity="warn",
                    code="PHOTO_UNDER_SMOOTHED",
                    title="High-detail image processed without smoothing",
                    detail=(
                        f"Input flatness is {metrics.input_flatness:.2f} (<0.35), "
                        "which fragments without bilateral + majority smoothing."
                    ),
                    param_tweaks=tweaks_b,
                    priority=100,
                )
            )

    # === Stage B: Targeted Rules (Priority 90 down to 20) ===
    # 1. Topology & gaps
    if metrics.fill_coverage < th["err_fill"] or metrics.renderer_delta > th["err_delta"]:
        tweaks: dict[str, Any] = {}
        if p.simplification > 1.0:
            tweaks["simplification"] = 1.0
        if not p.use_shared_borders:
            tweaks["use_shared_borders"] = True
        issues.append(
            DiagnosticIssue(
                severity="error",
                code="TOPOLOGY_GAPS",
                title="Topological gaps or excessive simplification",
                detail=(
                    f"Fill coverage {metrics.fill_coverage:.1%}, renderer delta +{metrics.renderer_delta:.1%}. "
                    "Keep simplification <= 1.0 and shared borders enabled."
                ),
                param_tweaks=tweaks,
                priority=95,
            )
        )
    elif metrics.fill_coverage < th["warn_fill"] or metrics.renderer_delta > th["warn_delta"]:
        tweaks = {}
        if p.simplification > 1.0:
            tweaks["simplification"] = 1.0
        if not p.use_shared_borders:
            tweaks["use_shared_borders"] = True
        issues.append(
            DiagnosticIssue(
                severity="warn",
                code="TOPOLOGY_DRIFT",
                title="Minor contour gap drift",
                detail=f"Fill coverage {metrics.fill_coverage:.1%}, renderer delta +{metrics.renderer_delta:.1%}.",
                param_tweaks=tweaks,
                priority=85,
            )
        )

    # 1b. High-contrast source detail loss & oversized manual min_region_size
    photo_allowance = 0.03 if (metrics.input_flatness is not None and metrics.input_flatness < 0.50) else 0.0
    eff_warn_detail = th["warn_detail_loss"] + photo_allowance
    eff_err_detail = th["err_detail_loss"] + photo_allowance
    detail_is_lost = metrics.source_detail_loss is not None and metrics.source_detail_loss > eff_warn_detail

    if metrics.source_detail_loss is not None and metrics.source_detail_loss > eff_warn_detail:
        sev_det: SeverityLevel = "error" if metrics.source_detail_loss > eff_err_detail else "warn"
        tweaks_det: dict[str, Any] = {}
        if p.contrast_merge_thresh < 20.0:
            tweaks_det["contrast_merge_thresh"] = 24.0
        if p.min_region_size is not None and p.min_region_size > max(180, int(work_pixels / 4000)):
            tweaks_det["min_region_size"] = 0
        if not preset_override and p.smoothing_kernel_size > 7:
            tweaks_det["smoothing_kernel_size"] = max(5, p.smoothing_kernel_size - 2)
        issues.append(
            DiagnosticIssue(
                severity=sev_det,
                code="DETAIL_OVER_SMOOTHED",
                title="High-contrast details lost to over-smoothing",
                detail=(
                    f"{metrics.source_detail_loss:.1%} of strong source edges/details lost "
                    "(e.g. eyes, eyebrows, thin strokes)."
                ),
                param_tweaks=tweaks_det,
                priority=78 if sev_det == "error" else 64,
            )
        )

    if is_oversized_min and (
        (metrics.source_detail_loss is not None and metrics.source_detail_loss > 0.05)
        or (metrics.p95_delta_e is not None and metrics.p95_delta_e > 16.0)
    ):
        issues.append(
            DiagnosticIssue(
                severity="warn",
                code="OVERSIZED_MIN_REGION",
                title="Manual min_region_size is oversized for image",
                detail=(
                    f"min_region_size={p.min_region_size} exceeds recommended {oversized_thresh}px; "
                    "reset to 0 (auto) to preserve small features."
                ),
                param_tweaks={"min_region_size": 0},
                priority=66,
            )
        )

    # 2. Label coverage
    if metrics.label_coverage < th["err_label"] or metrics.label_coverage < th["warn_label"]:
        sev: SeverityLevel = "error" if metrics.label_coverage < th["err_label"] else "warn"
        tweaks = {}
        if p.label_mode == "centroid":
            tweaks["label_mode"] = "polylabel"
        if not p.use_leader_lines:
            tweaks["use_leader_lines"] = True
        if not tweaks and not preset_override and not detail_is_lost:
            target_min = min(240, max(100, int(work_pixels / 7000)))
            if p.min_region_size is None or p.min_region_size < target_min:
                tweaks["min_region_size"] = target_min
        issues.append(
            DiagnosticIssue(
                severity=sev,
                code="LOW_LABEL_COVERAGE",
                title="Unlabeled regions",
                detail=(
                    f"Only {metrics.label_coverage:.1%} of region area is labeled "
                    f"({metrics.unlabeled_count}/{metrics.total_regions} regions skipped)."
                ),
                param_tweaks=tweaks,
                priority=80 if sev == "error" else 70,
            )
        )

    # 3. Excess micro regions & thin slivers
    if metrics.micro_region_ratio > th["warn_micro"]:
        sev = "error" if metrics.micro_region_ratio > th["err_micro"] else "warn"
        tweaks = {}
        if not preset_override and not detail_is_lost:
            if not p.use_thin_cleanup and p.preset != "flat_art":
                tweaks["use_thin_cleanup"] = True
            target_min = min(240, max(100, int(work_pixels / 7000)))
            if p.min_region_size is None or p.min_region_size < target_min:
                tweaks["min_region_size"] = target_min
            if p.smoothing_kernel_size < 11 and p.use_bilateral:
                tweaks["smoothing_kernel_size"] = min(11, p.smoothing_kernel_size + 2)
        issues.append(
            DiagnosticIssue(
                severity=sev,
                code="EXCESS_MICRO_REGIONS",
                title="Too many tiny hard-to-paint regions",
                detail=f"{metrics.micro_region_count} micro regions ({metrics.micro_region_ratio:.1%}).",
                param_tweaks=tweaks,
                priority=75 if sev == "error" else 62,
            )
        )

    if metrics.thin_sliver_ratio > th["warn_sliver"]:
        sev = "error" if metrics.thin_sliver_ratio > th["err_sliver"] else "warn"
        tweaks = {}
        if not preset_override and not detail_is_lost:
            if not p.use_thin_cleanup and p.preset != "flat_art":
                tweaks["use_thin_cleanup"] = True
            max_w = 4 if p.preset in ("flat_art", "portrait") else 6
            if p.min_region_width < max_w:
                tweaks["min_region_width"] = min(max_w, p.min_region_width + 2)
        issues.append(
            DiagnosticIssue(
                severity=sev,
                code="EXCESS_THIN_SLIVERS",
                title="Thin ribbon slivers",
                detail=f"{metrics.thin_sliver_count} narrow slivers ({metrics.thin_sliver_ratio:.1%}).",
                param_tweaks=tweaks,
                priority=72 if sev == "error" else 58,
            )
        )

    # 4. Physical print legibility
    if p.print_width_cm > 0.0 and (
        (metrics.median_font_mm is not None and metrics.median_font_mm < 1.8) or metrics.print_tiny_area_count > 12
    ):
        issues.append(
            DiagnosticIssue(
                severity="warn",
                code="PRINT_LEGIBILITY",
                title="Small physical print details",
                detail=(
                    f"At {p.print_width_cm:.0f} cm width, {metrics.print_tiny_area_count} regions < 2 mm^2"
                    + (
                        f" (median label {metrics.median_font_mm:.2f} mm)."
                        if metrics.median_font_mm is not None
                        else "."
                    )
                ),
                param_tweaks={"print_width_cm": round(p.print_width_cm * 1.35, 1)},
                priority=55,
            )
        )

    # 5. Palette collapse & duplicates (guarded for custom_palette and auto k)
    if not is_custom_palette and not is_auto_k and metrics.color_efficiency < 0.72:
        tweaks = {}
        if p.use_palette_merge and p.ciede2000_merge_thresh > 6.0:
            tweaks["ciede2000_merge_thresh"] = max(5.0, round(p.ciede2000_merge_thresh - 3.0, 1))
        issues.append(
            DiagnosticIssue(
                severity="warn",
                code="PALETTE_OVER_COLLAPSED",
                title="Palette merged below requested colors",
                detail=(
                    f"Using {metrics.actual_color_count}/{metrics.requested_color_count} colors "
                    f"({metrics.color_efficiency:.0%})."
                ),
                param_tweaks=tweaks,
                priority=52,
            )
        )

    if not is_custom_palette and metrics.min_palette_delta_e is not None and metrics.min_palette_delta_e < 4.0:
        tweaks = {}
        if not p.use_palette_merge:
            tweaks["use_palette_merge"] = True
        elif p.ciede2000_merge_thresh < 14.0:
            tweaks["ciede2000_merge_thresh"] = min(15.0, round(p.ciede2000_merge_thresh + 2.0, 1))
        issues.append(
            DiagnosticIssue(
                severity="warn",
                code="PALETTE_DUPLICATES",
                title="Near-duplicate paint colors",
                detail=(
                    f"{metrics.near_duplicate_pairs} palette pair(s) closer than 4.0 dE "
                    f"(min {metrics.min_palette_delta_e:.1f})."
                ),
                param_tweaks=tweaks,
                priority=48,
            )
        )

    # 6. Color fidelity (accents, shadows, overall mean dE)
    if metrics.chromatic_p95_delta_e is not None and metrics.chromatic_p95_delta_e > th["warn_chrom_p95"]:
        if is_custom_palette:
            issues.append(
                DiagnosticIssue(
                    severity="warn",
                    code="ACCENT_COLOR_LOSS",
                    title="Saturated accent mismatch vs custom palette",
                    detail=(
                        f"Chromatic p95 dE is {metrics.chromatic_p95_delta_e:.1f}; "
                        "add vivid paint colors to custom_palette."
                    ),
                    param_tweaks={},
                    priority=45,
                )
            )
        elif p.chroma_weight < 2.25:
            issues.append(
                DiagnosticIssue(
                    severity="warn",
                    code="ACCENT_COLOR_LOSS",
                    title="Saturated accents lost in quantization",
                    detail=f"Chromatic p95 dE is {metrics.chromatic_p95_delta_e:.1f}.",
                    param_tweaks={"chroma_weight": min(2.25, round(p.chroma_weight + 0.5, 2))},
                    priority=45,
                )
            )

    if (
        not is_custom_palette
        and metrics.dark_p95_delta_e is not None
        and metrics.dark_p95_delta_e > th["warn_dark_p95"]
        and p.shadow_lift < 0.55
    ):
        issues.append(
            DiagnosticIssue(
                severity="warn",
                code="SHADOW_CRUSH",
                title="Dark tones crushed together",
                detail=f"Dark-tone p95 dE is {metrics.dark_p95_delta_e:.1f}.",
                param_tweaks={"shadow_lift": min(0.6, round(p.shadow_lift + 0.2, 2))},
                priority=42,
            )
        )

    if metrics.mean_delta_e is not None and metrics.mean_delta_e > th["warn_mean_de"]:
        sev = "error" if metrics.mean_delta_e > th["err_mean_de"] else "warn"
        tweaks = {}
        if not is_custom_palette and not is_auto_k and p.num_colors is not None and p.num_colors < 32:
            tweaks["num_colors"] = min(36, p.num_colors + 6)
        issues.append(
            DiagnosticIssue(
                severity=sev,
                code="HIGH_COLOR_ERROR",
                title="High overall color deviation",
                detail=f"Mean color error is {metrics.mean_delta_e:.1f} dE (p95 {metrics.p95_delta_e:.1f}).",
                param_tweaks=tweaks,
                priority=65 if sev == "error" else 40,
            )
        )

    # 7. Edge fidelity
    if metrics.edge_violation_ratio is not None and metrics.edge_violation_ratio > th["warn_edge"]:
        tweaks = {}
        if not preset_override and p.smoothing_kernel_size > 5:
            tweaks["smoothing_kernel_size"] = max(5, p.smoothing_kernel_size - 2)
        if p.perception is not None and p.perception.lineart is not None and p.perception.lineart_strength < 0.9:
            tweaks["lineart_strength"] = min(0.95, round(p.perception.lineart_strength + 0.15, 2))
        issues.append(
            DiagnosticIssue(
                severity="warn",
                code="EDGE_VIOLATION",
                title="Output boundaries drift from lineart/barriers",
                detail=f"{metrics.edge_violation_ratio:.1%} of strong edges lack a matching boundary.",
                param_tweaks=tweaks,
                priority=50,
            )
        )

    # 8. Single-blob collapse
    if metrics.largest_region_ratio > 0.72 and metrics.total_regions < 15:
        tweaks = {}
        if not preset_override and p.smoothing_kernel_size > 5:
            tweaks["smoothing_kernel_size"] = 5
        if not is_custom_palette and p.ciede2000_merge_thresh > 6.0:
            tweaks["ciede2000_merge_thresh"] = 6.0
        issues.append(
            DiagnosticIssue(
                severity="error",
                code="SINGLE_BLOB_COLLAPSE",
                title="Image collapsed into overly large region",
                detail=(
                    f"Largest region covers {metrics.largest_region_ratio:.1%} "
                    f"across only {metrics.total_regions} regions."
                ),
                param_tweaks=tweaks,
                priority=90,
            )
        )

    # 9. Non-blocking AI pre-stylization tip for complex/noisy photos with warnings
    _ai_tip_triggers = {
        "HIGH_COLOR_ERROR",
        "ACCENT_COLOR_LOSS",
        "EXCESS_MICRO_REGIONS",
        "EXCESS_THIN_SLIVERS",
        "DETAIL_OVER_SMOOTHED",
    }
    if (
        metrics.input_flatness is not None
        and metrics.input_flatness < 0.35
        and any(i.code in _ai_tip_triggers for i in issues)
    ):
        issues.append(
            DiagnosticIssue(
                severity="info",
                code="AI_PREPROCESS_TIP",
                title="Consider AI pre-stylization for cleaner regions",
                detail=(
                    "Complex/textured input (flatness < 0.35); pre-stylizing upstream with "
                    "Paint By Number Edit Prompt and using the 'flat_art' preset yields cleaner paintable shapes."
                ),
                param_tweaks={},
                priority=10,
            )
        )

    # Sort issues by priority descending, resolve param conflicts (first-writer-wins)
    issues.sort(key=lambda item: item.priority, reverse=True)
    suggested_params: dict[str, Any] = {}
    for issue in issues:
        for key, val in issue.param_tweaks.items():
            if key not in suggested_params:
                suggested_params[key] = val

    score, sub_scores = _compute_scores(metrics, strictness)
    passed = not any(i.severity == "error" for i in issues)
    verdict: VerdictLevel = "FAIL" if not passed else ("WARN" if any(i.severity == "warn" for i in issues) else "PASS")
    summary_text = _format_summary(verdict, score, sub_scores, metrics, issues, suggested_params, strictness)

    return EvaluationReport(
        passed=passed,
        score=score,
        sub_scores=sub_scores,
        verdict=verdict,
        metrics=metrics,
        issues=issues,
        suggested_params=suggested_params,
        summary_text=summary_text,
    )


def evaluate_frame(
    result: SVGResult,
    params: ProcessingParameters | None = None,
    *,
    strictness: str = "balanced",
    source_thumb_bgr: np.ndarray | None = None,
    input_flatness: float | None = None,
    barrier_map: np.ndarray | None = None,
    prior_warnings: list[str] | None = None,
) -> EvaluationReport:
    """Convenience helper: analyze SVGResult and evaluate metrics in one call."""
    metrics = analyze_result(
        result,
        params,
        source_thumb_bgr=source_thumb_bgr,
        input_flatness=input_flatness,
        barrier_map=barrier_map,
        prior_warnings=prior_warnings,
    )
    return evaluate_metrics(metrics, params, strictness=strictness)
