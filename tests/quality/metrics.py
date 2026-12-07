"""
Quality metrics module for Paint By Number generation.
Thin wrapper delegating to pbn_node.backend.evaluation.metrics.
"""

from dataclasses import dataclass

import numpy as np

from pbn_node.backend.evaluation.metrics import LINEART_EDGE_THRESHOLD, analyze_result
from pbn_node.backend.models import SVGResult

__all__ = ["LINEART_EDGE_THRESHOLD", "QualityReport", "analyze"]


@dataclass
class QualityReport:
    # === Region health ===
    total_regions: int
    speck_count: int  # regions < area_threshold
    speck_ratio: float  # speck_count / total_regions
    largest_region_ratio: float  # largest region / image area

    # === Color palette ===
    actual_color_count: int
    requested_color_count: int
    color_efficiency: float  # actual / requested

    # === Label coverage ===
    label_coverage: float  # labeled_regions / total_regions
    unlabeled_count: int

    # === Edge fidelity ===
    edge_violation_ratio: float | None  # % of lineart edges missing in output

    # === Coverage ===
    fill_coverage: float  # % of pixels covered by raw polygons (geometric health)
    render_coverage: float  # % of pixels covered by renderer (includes shared borders)


def analyze(
    result: SVGResult, image_shape: tuple, requested_colors: int, lineart: np.ndarray | None = None
) -> QualityReport:
    """
    Analyze PBN results and compute quality metrics.
    """
    m = analyze_result(
        result,
        image_shape=image_shape,
        requested_colors=requested_colors,
        lineart=lineart,
    )
    return QualityReport(
        total_regions=m.total_regions,
        speck_count=m.speck_count,
        speck_ratio=m.speck_ratio,
        largest_region_ratio=m.largest_region_ratio,
        actual_color_count=m.actual_color_count,
        requested_color_count=requested_colors,
        color_efficiency=m.color_efficiency,
        label_coverage=m.label_coverage,
        unlabeled_count=m.unlabeled_count,
        edge_violation_ratio=m.edge_violation_ratio,
        fill_coverage=m.fill_coverage,
        render_coverage=m.render_coverage,
    )
