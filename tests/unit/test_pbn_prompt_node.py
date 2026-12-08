"""Unit tests for PBNPromptNode and extension registration."""

import asyncio
import inspect

import pytest

from pbn_node import comfy_entrypoint
from pbn_node.pbn_eval_node import PBNEvalNode
from pbn_node.pbn_node import PaintByNumberNode
from pbn_node.pbn_prompt_node import PBNPromptNode


class TestPBNPromptNode:
    def test_schema_inputs_match_execute_and_registration(self):
        schema = PBNPromptNode.define_schema()
        input_ids = {inp.name for inp in schema.inputs}
        exec_params = set(inspect.signature(PBNPromptNode.execute).parameters.keys())
        assert input_ids == exec_params
        assert schema.node_id == "PBNPromptNode"
        assert not getattr(schema, "is_output_node", False)

        ext = asyncio.run(comfy_entrypoint())
        nodes = asyncio.run(ext.get_node_list())
        assert PaintByNumberNode in nodes
        assert PBNEvalNode in nodes
        assert PBNPromptNode in nodes

    @pytest.mark.parametrize("style", ["flat_gouache", "portrait", "landscape", "bold_poster"])
    @pytest.mark.parametrize("detail_level", ["beginner", "standard", "detailed"])
    @pytest.mark.parametrize("dialect", ["edit_instruction", "diffusion_img2img"])
    def test_all_styles_details_dialects_avoid_pbn_leak(self, style, detail_level, dialect):
        prompt, neg = PBNPromptNode.execute(style=style, detail_level=detail_level, dialect=dialect)
        assert isinstance(prompt, str) and len(prompt) > 20
        assert isinstance(neg, str) and len(neg) > 20
        low = prompt.lower()
        assert "paint by number" not in low
        assert "coloring book" not in low

    def test_num_colors_no_outlines_and_subject_focus(self):
        p_with, neg_with = PBNPromptNode.execute(num_colors=18, no_outlines=True, subject_focus="keep blue hat")
        assert "18" in p_with
        assert "keep blue hat" in p_with
        assert "no black outlines" in p_with.lower()
        assert "black outlines" in neg_with.lower()

        p_no_cnt, neg_no_out = PBNPromptNode.execute(num_colors=0, no_outlines=False, subject_focus="")
        assert "roughly" not in p_no_cnt.lower()
        assert "black outlines" not in p_no_cnt.lower()
        assert "black outlines" not in neg_no_out.lower()
