from typing import Any

import cv2
import numpy as np
import torch
from comfy_api.latest import io

from .backend.evaluation import EvaluationReport, evaluate_frame, render_diagnostic_overlay
from .backend.models import PBNBatchData
from .pbn_node import PBNData


class PBNEvalNode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PBNEvalNode",
            display_name="Paint By Number Eval",
            category="image/process",
            description="Analyzes Paint By Number results, renders diagnostic overlays, and suggests setting tweaks.",
            is_output_node=True,
            inputs=cls._get_inputs(),
            outputs=cls._get_outputs(),
        )

    @classmethod
    def _get_inputs(cls):
        return [
            PBNData.Input(
                "pbn_data",
                tooltip="PBN Data output from Paint By Number node.",
            ),
            io.Combo.Input(
                "strictness",
                options=["lenient", "balanced", "print_ready"],
                default="balanced",
                optional=True,
                tooltip="Evaluation threshold strictness (lenient, balanced, or print_ready).",
            ),
            io.Combo.Input(
                "overlay_mode",
                options=["summary", "color_error", "paintability", "gaps_and_edges"],
                default="summary",
                optional=True,
                tooltip="Diagnostic visualization mode rendered to DIAGNOSTIC_IMAGE.",
            ),
        ]

    @classmethod
    def _get_outputs(cls):
        return [
            io.Image.Output(
                "DIAGNOSTIC_IMAGE",
                display_name="Diagnostic Image",
                tooltip="Diagnostic overlay highlighting gaps, unlabeled regions, thin slivers, or color error.",
            ),
            io.String.Output(
                "REPORT",
                display_name="Report",
                tooltip="Human-readable quality report and suggested parameter tweaks.",
            ),
            io.Boolean.Output(
                "PASSED",
                display_name="Passed",
                tooltip="True when no error-level issues are detected.",
            ),
            io.Int.Output(
                "SCORE",
                display_name="Score",
                tooltip="Overall quality score from 0 to 100 (minimum across batch).",
            ),
        ]

    @staticmethod
    def _build_ui_payload(
        report: EvaluationReport,
        strictness: str,
        overlay_mode: str,
    ) -> dict[str, Any]:
        m = report.metrics
        return {
            "verdict": report.verdict,
            "passed": report.passed,
            "score": report.score,
            "sub_scores": dict(report.sub_scores),
            "strictness": strictness,
            "overlay_mode": overlay_mode,
            "metrics": {
                "total_regions": m.total_regions,
                "label_coverage": round(m.label_coverage, 4),
                "unlabeled_count": m.unlabeled_count,
                "fill_coverage": round(m.fill_coverage, 4),
                "render_coverage": round(m.render_coverage, 4),
                "renderer_delta": round(m.renderer_delta, 4),
                "micro_region_ratio": round(m.micro_region_ratio, 4),
                "thin_sliver_ratio": round(m.thin_sliver_ratio, 4),
                "actual_color_count": m.actual_color_count,
                "mean_delta_e": round(m.mean_delta_e, 2) if m.mean_delta_e is not None else None,
                "source_detail_loss": round(m.source_detail_loss, 4) if m.source_detail_loss is not None else None,
            },
            "issues": [
                {
                    "severity": issue.severity,
                    "code": issue.code,
                    "title": issue.title,
                    "detail": issue.detail,
                    "param_tweaks": dict(issue.param_tweaks),
                }
                for issue in report.issues[:5]
            ],
            "suggested_params": dict(report.suggested_params),
        }

    @classmethod
    def execute(
        cls,
        pbn_data: PBNBatchData,
        strictness: str = "balanced",
        overlay_mode: str = "summary",
    ):
        frames = getattr(pbn_data, "frames", None) or []
        if not frames:
            empty_img = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
            return io.NodeOutput(
                empty_img,
                "PBN Eval: No frames provided.",
                False,
                0,
                ui={"pbn_eval": []},
            )

        overlay_tensors: list[torch.Tensor] = []
        reports: list[EvaluationReport] = []
        ui_payloads: list[dict[str, Any]] = []

        target_hw: tuple[int, int] | None = None
        for frame in frames:
            report = evaluate_frame(
                frame.result,
                frame.params,
                strictness=strictness,
                source_thumb_bgr=frame.source_thumb_bgr,
                input_flatness=frame.input_flatness,
                barrier_map=frame.barrier_map,
                prior_warnings=getattr(frame, "prior_warnings", None),
            )
            overlay_bgr = render_diagnostic_overlay(
                frame.result,
                report,
                source_thumb_bgr=frame.source_thumb_bgr,
                barrier_map=frame.barrier_map,
                overlay_mode=overlay_mode,
            )
            if target_hw is None:
                target_hw = (overlay_bgr.shape[0], overlay_bgr.shape[1])
            elif overlay_bgr.shape[:2] != target_hw:
                overlay_bgr = cv2.resize(
                    overlay_bgr,
                    (target_hw[1], target_hw[0]),
                    interpolation=cv2.INTER_AREA,
                )

            overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
            overlay_tensors.append(torch.from_numpy(overlay_rgb.astype(np.float32) / 255.0))
            reports.append(report)
            ui_payloads.append(cls._build_ui_payload(report, strictness, overlay_mode))

        diag_batch = torch.stack(overlay_tensors, dim=0)
        passed = all(r.passed for r in reports)
        score = min(r.score for r in reports)

        if len(reports) == 1:
            report_text = reports[0].summary_text
        else:
            sections = [f"=== Frame {idx + 1}/{len(reports)} ===\n{r.summary_text}" for idx, r in enumerate(reports)]
            report_text = "\n\n".join(sections)

        return io.NodeOutput(
            diag_batch,
            report_text,
            passed,
            score,
            ui={"pbn_eval": ui_payloads},
        )
