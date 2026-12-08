"""Unit tests for PBNPromptNode and extension registration."""

import asyncio
import inspect
import re

import pytest

from pbn_node import comfy_entrypoint
from pbn_node.pbn_eval_node import PBNEvalNode
from pbn_node.pbn_node import PaintByNumberNode
from pbn_node.pbn_prompt_node import (
    BACKGROUNDS,
    DETAIL_LEVELS,
    DIALECTS,
    STYLES,
    PBNPromptNode,
    build_prompt,
    estimate_tokens,
    parse_preview_payload,
)

NEGATION_RE = re.compile(r"\b(no|zero|without)\b", re.IGNORECASE)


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

    def test_input_order_is_backward_compatible(self):
        names = [inp.name for inp in PBNPromptNode.define_schema().inputs]
        assert names == [
            "style",
            "detail_level",
            "num_colors",
            "dialect",
            "no_outlines",
            "subject_focus",
            "background",
        ]

    @pytest.mark.parametrize("style", STYLES)
    @pytest.mark.parametrize("detail_level", DETAIL_LEVELS)
    @pytest.mark.parametrize("dialect", DIALECTS)
    @pytest.mark.parametrize("background", BACKGROUNDS)
    def test_all_combinations_avoid_pbn_leak(self, style, detail_level, dialect, background):
        prompt, neg = PBNPromptNode.execute(
            style=style, detail_level=detail_level, dialect=dialect, background=background
        )
        assert isinstance(prompt, str) and len(prompt) > 20
        assert isinstance(neg, str) and len(neg) > 20
        low = prompt.lower()
        assert "paint by number" not in low
        assert "coloring book" not in low
        assert ".." not in prompt

    @pytest.mark.parametrize("style", STYLES)
    @pytest.mark.parametrize("detail_level", DETAIL_LEVELS)
    @pytest.mark.parametrize("background", BACKGROUNDS)
    def test_diffusion_positive_has_no_negation_and_comma_joined(self, style, detail_level, background):
        prompt, neg = build_prompt(
            style=style,
            detail_level=detail_level,
            dialect="diffusion_img2img",
            background=background,
            subject_focus="blue hat.",
        )
        assert not NEGATION_RE.search(prompt)
        assert "." not in prompt
        assert "edges cohesive" not in prompt
        assert "numbers" in neg and "harsh cast shadows" in neg

    def test_flux_natural_has_no_edit_verb(self):
        for style in STYLES:
            prompt, _ = build_prompt(style=style, dialect="flux_natural")
            assert "restyle this" not in prompt.lower()

    def test_num_colors_no_outlines_and_subject_focus(self):
        p_with, neg_with = PBNPromptNode.execute(num_colors=18, no_outlines=True, subject_focus="keep blue hat")
        assert "18" in p_with
        assert "keep blue hat" in p_with.lower()
        assert "no black outlines" in p_with.lower()
        assert "black outlines" in neg_with.lower()

        p_no_cnt, neg_no_out = PBNPromptNode.execute(num_colors=0, no_outlines=False, subject_focus="")
        assert "roughly" not in p_no_cnt.lower()
        assert "black outlines" not in p_no_cnt.lower()
        assert "black outlines" not in neg_no_out.lower()

    @pytest.mark.parametrize("dialect", DIALECTS)
    def test_subject_focus_punctuation_and_placement(self, dialect):
        prompt, _ = build_prompt(dialect=dialect, subject_focus="both faces and the cake..")
        assert ".." not in prompt
        idx = prompt.find("both faces and the cake")
        assert 0 <= idx < len(prompt) / 2

    def test_subject_focus_imperative_not_duplicated(self):
        prompt, _ = build_prompt(dialect="edit_instruction", subject_focus="preserve the cake.")
        assert "Focus on preserve" not in prompt
        assert "Preserve the cake." in prompt
        assert "Preserve preserve" not in prompt

    def test_background_modes_change_prompt(self):
        for dialect in DIALECTS:
            keep, _ = build_prompt(dialect=dialect, background="keep")
            simp, _ = build_prompt(dialect=dialect, background="simplify")
            solid, _ = build_prompt(dialect=dialect, background="solid_backdrop")
            assert len({keep, simp, solid}) == 3

    def test_invalid_values_fall_back(self):
        prompt, neg = build_prompt(style="nope", detail_level="x", num_colors="abc", dialect="y", background="z")  # type: ignore[arg-type]
        default_prompt, default_neg = build_prompt(num_colors=24)
        assert prompt == default_prompt
        assert neg == default_neg

    def test_execute_ui_payload(self):
        out = PBNPromptNode.execute(dialect="diffusion_img2img", num_colors=12)
        prompt, neg = out
        payload = out.ui["pbn_prompt"][0]
        assert payload["prompt"] == prompt
        assert payload["negative_prompt"] == neg
        assert payload["est_tokens"] == estimate_tokens(prompt) > 0
        assert payload["dialect"] == "diffusion_img2img"
        assert payload["num_colors"] == 12


class TestPreviewPayload:
    def test_defaults_on_empty_or_bad_payload(self):
        expected, _ = build_prompt()
        bad_payloads: list = [{}, None, "x", [1]]
        for bad in bad_payloads:
            assert parse_preview_payload(bad)["prompt"] == expected

    @pytest.mark.parametrize(("raw", "expected"), [("abc", 24), (-5, 0), (999, 48), (None, 24), (12, 12), ("7", 7)])
    def test_num_colors_clamped(self, raw, expected):
        assert parse_preview_payload({"num_colors": raw})["num_colors"] == expected

    def test_payload_matches_build_prompt(self):
        out = parse_preview_payload(
            {"style": "pet_animal", "dialect": "diffusion_img2img", "subject_focus": "corgi.", "background": "simplify"}
        )
        prompt, neg = build_prompt(
            style="pet_animal", dialect="diffusion_img2img", subject_focus="corgi.", background="simplify"
        )
        assert out["prompt"] == prompt
        assert out["negative_prompt"] == neg
        assert out["est_tokens"] == estimate_tokens(prompt)
        assert out["dialect"] == "diffusion_img2img"

    def test_unknown_values_and_bad_types_fall_back(self):
        out = parse_preview_payload({"style": 5, "dialect": "zzz", "no_outlines": "yes", "subject_focus": 3})
        assert out["prompt"] == build_prompt()[0]
        assert out["dialect"] == "edit_instruction"

    def test_on_load_does_not_raise_without_server(self):
        ext = asyncio.run(comfy_entrypoint())
        asyncio.run(ext.on_load())
