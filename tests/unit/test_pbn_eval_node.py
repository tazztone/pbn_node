"""Unit tests for PBNEvalNode and PBNExtension registration."""

import asyncio
import inspect
import tempfile
from unittest.mock import patch

import pytest
import torch

from pbn_node import comfy_entrypoint
from pbn_node.pbn_eval_node import PBNEvalNode
from pbn_node.pbn_node import PaintByNumberNode


class TestPBNEvalNode:
    def test_schema_inputs_match_execute_parameters(self):
        schema = PBNEvalNode.define_schema()
        input_ids = {inp.name for inp in schema.inputs}
        exec_params = set(inspect.signature(PBNEvalNode.execute).parameters.keys())
        assert input_ids == exec_params
        assert schema.node_id == "PBNEvalNode"
        assert schema.is_output_node is True

    def test_extension_registers_both_nodes(self):
        ext = asyncio.run(comfy_entrypoint())
        nodes = asyncio.run(ext.get_node_list())
        assert PaintByNumberNode in nodes
        assert PBNEvalNode in nodes

    def test_end_to_end_single_and_batch(self, sample_image_tensor):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("folder_paths.get_temp_directory", return_value=tmp):
                pbn_out = PaintByNumberNode.execute(
                    image=sample_image_tensor,
                    num_colors=4,
                    preset="fast",
                )
        pbn_data = pbn_out[5]

        eval_out = PBNEvalNode.execute(
            pbn_data=pbn_data,
            strictness="balanced",
            overlay_mode="summary",
        )
        diag_img, report, passed, score = eval_out
        assert isinstance(diag_img, torch.Tensor)
        assert diag_img.ndim == 4
        assert diag_img.shape[0] == 1
        assert diag_img.shape[3] == 3
        assert float(diag_img.min()) >= 0.0
        assert float(diag_img.max()) <= 1.0
        assert isinstance(report, str)
        assert "PBN Eval [balanced]:" in report
        assert isinstance(passed, bool)
        assert isinstance(score, int)
        assert 0 <= score <= 100

        assert hasattr(eval_out, "ui")
        assert "pbn_eval" in eval_out.ui
        assert len(eval_out.ui["pbn_eval"]) == 1
        payload = eval_out.ui["pbn_eval"][0]
        assert set(payload.keys()) >= {
            "verdict",
            "passed",
            "score",
            "sub_scores",
            "metrics",
            "issues",
            "suggested_params",
        }

        # Batch of 2
        batch_img = torch.cat([sample_image_tensor, sample_image_tensor], dim=0)
        with tempfile.TemporaryDirectory() as tmp:
            with patch("folder_paths.get_temp_directory", return_value=tmp):
                batch_pbn = PaintByNumberNode.execute(
                    image=batch_img,
                    num_colors=4,
                    preset="fast",
                )
        batch_eval = PBNEvalNode.execute(pbn_data=batch_pbn[5])
        assert batch_eval[0].shape[0] == 2
        assert "Frame 1/2" in batch_eval[1]
        assert "Frame 2/2" in batch_eval[1]
        assert len(batch_eval.ui["pbn_eval"]) == 2

    @pytest.mark.parametrize("strictness", ["lenient", "balanced", "print_ready"])
    @pytest.mark.parametrize("overlay_mode", ["summary", "color_error", "paintability", "gaps_and_edges"])
    def test_all_strictness_and_overlay_modes(self, sample_image_tensor, strictness, overlay_mode):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("folder_paths.get_temp_directory", return_value=tmp):
                pbn_out = PaintByNumberNode.execute(
                    image=sample_image_tensor,
                    num_colors=4,
                    preset="fast",
                )
        diag_img, report, passed, score = PBNEvalNode.execute(
            pbn_data=pbn_out[5],
            strictness=strictness,
            overlay_mode=overlay_mode,
        )
        assert diag_img.shape[0] == 1
        assert f"[{strictness}]" in report
        assert isinstance(passed, bool)
        assert 0 <= score <= 100

    def test_js_extension_registers_eval_card(self):
        import os

        js_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "js", "pbn_preview.js"))
        with open(js_path, encoding="utf-8") as f:
            js_src = f.read()
        assert "PBNEvalNode" in js_src
        assert "pbn_eval" in js_src
        assert "Apply Suggested Settings" in js_src
