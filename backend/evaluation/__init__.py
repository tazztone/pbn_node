"""Unified evaluation engine for Paint-by-Numbers templates."""

from .advisor import DiagnosticIssue, EvaluationReport, evaluate_frame, evaluate_metrics
from .metrics import LINEART_EDGE_THRESHOLD, EvaluationMetrics, analyze_result
from .overlay import render_diagnostic_overlay

__all__ = [
    "DiagnosticIssue",
    "EvaluationMetrics",
    "EvaluationReport",
    "LINEART_EDGE_THRESHOLD",
    "analyze_result",
    "evaluate_frame",
    "evaluate_metrics",
    "render_diagnostic_overlay",
]
