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
    COLOR_PALETTES,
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
            "color_palette",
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

    @pytest.mark.parametrize("style", STYLES)
    @pytest.mark.parametrize("detail_level", DETAIL_LEVELS)
    @pytest.mark.parametrize("palette", COLOR_PALETTES)
    def test_diffusion_palette_clean_and_within_token_budget(self, style, detail_level, palette):
        prompt, _ = build_prompt(
            style=style, detail_level=detail_level, color_palette=palette, dialect="diffusion_img2img"
        )
        assert not NEGATION_RE.search(prompt)
        assert "." not in prompt
        assert estimate_tokens(prompt) <= 65, prompt

    @pytest.mark.parametrize("dialect", DIALECTS)
    def test_palettes_are_distinct_and_never_mention_color_counts(self, dialect):
        prompts = {p: build_prompt(dialect=dialect, color_palette=p)[0] for p in COLOR_PALETTES}
        assert len(set(prompts.values())) == len(COLOR_PALETTES)
        for text in prompts.values():
            assert "roughly" not in text.lower()
            assert "distinct flat colors" not in text.lower()

    @pytest.mark.parametrize("dialect", DIALECTS)
    def test_detail_levels_are_distinct(self, dialect):
        prompts = {d: build_prompt(dialect=dialect, detail_level=d)[0] for d in DETAIL_LEVELS}
        assert len(set(prompts.values())) == len(DETAIL_LEVELS)

    @pytest.mark.parametrize("dialect", DIALECTS)
    def test_portrait_does_not_conflict_with_background_or_palette(self, dialect):
        from pbn_node.pbn_prompt_node import STYLE_DESCRIPTIONS

        txt = STYLE_DESCRIPTIONS["portrait"][dialect].lower()
        assert "background" not in txt
        assert "skin-tone" not in txt

    def test_no_outlines_and_subject_focus(self):
        p_with, neg_with = PBNPromptNode.execute(no_outlines=True, subject_focus="keep blue hat")
        assert "keep blue hat" in p_with.lower()
        assert "no black outlines" in p_with.lower()
        assert "black outlines" in neg_with.lower()

        p_no_out, neg_no_out = PBNPromptNode.execute(no_outlines=False, subject_focus="")
        assert "black outlines" not in p_no_out.lower()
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
        prompt, neg = build_prompt(
            style="nope",
            detail_level="x",
            color_palette=5,  # type: ignore[arg-type]
            dialect="y",
            background="z",
        )
        default_prompt, default_neg = build_prompt()
        assert prompt == default_prompt
        assert neg == default_neg

    def test_execute_ui_payload(self):
        out = PBNPromptNode.execute(dialect="diffusion_img2img", color_palette="duotone")
        prompt, neg = out
        payload = out.ui["pbn_prompt"][0]
        assert payload["prompt"] == prompt
        assert payload["negative_prompt"] == neg
        assert payload["est_tokens"] == estimate_tokens(prompt) > 0
        assert payload["dialect"] == "diffusion_img2img"
        assert payload["color_palette"] == "duotone"


class TestPreviewPayload:
    def test_defaults_on_empty_or_bad_payload(self):
        expected, _ = build_prompt()
        bad_payloads: list = [{}, None, "x", [1]]
        for bad in bad_payloads:
            assert parse_preview_payload(bad)["prompt"] == expected

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [("abc", "natural_clustered"), (5, "natural_clustered"), (None, "natural_clustered"), ("duotone", "duotone")],
    )
    def test_color_palette_coerced(self, raw, expected):
        assert parse_preview_payload({"color_palette": raw})["color_palette"] == expected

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
