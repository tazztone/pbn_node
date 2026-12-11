"""Unit tests for PBNPromptNode and extension registration."""

import asyncio
import inspect
import itertools
import json
import os
import re

import pytest

from pbn_node import comfy_entrypoint
from pbn_node.pbn_eval_node import PBNEvalNode
from pbn_node.pbn_node import PaintByNumberNode
from pbn_node.pbn_prompt_node import (
    BACKGROUND_CLAUSES,
    BACKGROUNDS,
    COLOR_PALETTES,
    DETAIL_CLAUSES,
    DETAIL_LEVELS,
    DIALECTS,
    PALETTE_CLAUSES,
    STYLE_CLAUSES,
    STYLES,
    SUBJECT_CLAUSES,
    SUBJECTS,
    PBNPromptNode,
    build_prompt,
    estimate_tokens,
    parse_preview_payload,
    register_prompt_routes,
    resolve_custom_palette_names,
)

NEGATION_RE = re.compile(r"\b(no|zero|without)\b", re.IGNORECASE)
FLUX_LEAK_RE = re.compile(r"\b(no|zero|without|outlines?|text|numbers|labels?|unlabeled)\b", re.IGNORECASE)
JS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "js"))

INPUT_NAMES = [
    "subject",
    "style",
    "detail_level",
    "color_palette",
    "background",
    "dialect",
    "subject_focus",
    "custom_palette",
    "extra_instructions",
]


class TestSchema:
    def test_schema_inputs_match_execute_and_registration(self):
        schema = PBNPromptNode.define_schema()
        input_ids = [inp.name for inp in schema.inputs]
        assert input_ids == INPUT_NAMES
        assert set(input_ids) == set(inspect.signature(PBNPromptNode.execute).parameters)
        assert schema.node_id == "PBNPromptNode"
        assert not getattr(schema, "is_output_node", False)

        ext = asyncio.run(comfy_entrypoint())
        nodes = asyncio.run(ext.get_node_list())
        for node in (PaintByNumberNode, PBNEvalNode, PBNPromptNode):
            assert node in nodes


class TestAxes:
    @pytest.mark.parametrize("dialect", DIALECTS)
    def test_all_combinations_clean(self, dialect):
        for subject, style, detail, bg in itertools.product(SUBJECTS, STYLES, DETAIL_LEVELS, BACKGROUNDS):
            prompt, neg = build_prompt(
                subject=subject, style=style, detail_level=detail, background=bg, dialect=dialect
            )
            low = prompt.lower()
            assert len(prompt) > 20 and len(neg) > 20
            assert "paint by number" not in low and "coloring book" not in low
            assert ".." not in prompt
            assert low.count("lighting") == 1, prompt
            assert low.count("screenprint") <= 1, prompt
            assert "color budget" not in low
            assert not re.search(r"\b\d+ to \d+\b", low), prompt

    def test_clause_tables_have_no_lighting_words(self):
        tables = (SUBJECT_CLAUSES, STYLE_CLAUSES, DETAIL_CLAUSES, PALETTE_CLAUSES, BACKGROUND_CLAUSES)
        for table in tables:
            for clause in table.values():
                for text in (clause.edit, clause.natural, clause.tags):
                    assert "lighting" not in text.lower()

    @pytest.mark.parametrize("dialect", DIALECTS)
    def test_axes_are_distinct(self, dialect):
        for axis, values in (
            ("subject", SUBJECTS),
            ("style", STYLES),
            ("detail_level", DETAIL_LEVELS),
            ("color_palette", COLOR_PALETTES),
            ("background", BACKGROUNDS),
        ):
            prompts = {v: build_prompt(dialect=dialect, **{axis: v})[0] for v in values}
            assert len(set(prompts.values())) == len(values), axis

    @pytest.mark.parametrize("dialect", DIALECTS)
    def test_landscape_depth_dropped_for_solid_backdrop(self, dialect):
        kept, _ = build_prompt(subject="landscape", dialect=dialect)
        solid, _ = build_prompt(subject="landscape", background="solid_backdrop", dialect=dialect)
        assert "foreground" in kept.lower() or "depth layers" in kept.lower()
        assert "foreground" not in solid.lower() and "depth layers" not in solid.lower()

    def test_invalid_values_fall_back(self):
        prompt, neg = build_prompt(
            subject="x",
            style="nope",
            detail_level="x",
            color_palette=5,  # type: ignore[arg-type]
            background="z",
            dialect="y",
            subject_focus=3,  # type: ignore[arg-type]
        )
        assert (prompt, neg) == build_prompt()

    def test_negative_always_lineless(self):
        _, neg = build_prompt()
        assert "black outlines" in neg and "numbers" in neg and "harsh cast shadows" in neg


class TestDialects:
    @pytest.mark.parametrize("subject", SUBJECTS)
    @pytest.mark.parametrize("palette", COLOR_PALETTES)
    def test_diffusion_clean_and_within_budget(self, subject, palette):
        for style, detail, bg in itertools.product(STYLES, DETAIL_LEVELS, BACKGROUNDS):
            prompt, _ = build_prompt(
                subject=subject,
                style=style,
                detail_level=detail,
                color_palette=palette,
                background=bg,
                dialect="diffusion_img2img",
            )
            assert not NEGATION_RE.search(prompt), prompt
            assert "." not in prompt
            assert "original hues" not in prompt
            assert estimate_tokens(prompt) <= 65, (estimate_tokens(prompt), prompt)

    def test_diffusion_budget_with_focus_and_custom_palette(self):
        prompt, _ = build_prompt(
            subject="portrait",
            style="screenprint_poster",
            detail_level="standard",
            background="simplify",
            dialect="diffusion_img2img",
            subject_focus="preserve both faces and the cake",
            custom_palette="acrylic_12",
        )
        assert estimate_tokens(prompt) <= 75, (estimate_tokens(prompt), prompt)
        assert "preserve" not in prompt.lower()

    @pytest.mark.parametrize("subject", SUBJECTS)
    def test_flux_natural_has_no_edit_verbs_or_negations(self, subject):
        for style, palette in itertools.product(STYLES, COLOR_PALETTES):
            prompt, _ = build_prompt(
                subject=subject,
                style=style,
                color_palette=palette,
                dialect="flux_natural",
                subject_focus="preserve both faces.",
            )
            low = prompt.lower()
            assert "restyle this" not in low
            assert "preserve" not in low and "keep " not in low
            assert not FLUX_LEAK_RE.search(prompt), prompt

    def test_edit_instruction_states_exclusions_in_prose(self):
        prompt, _ = build_prompt(dialect="edit_instruction")
        assert prompt.startswith("Keep the exact composition")
        assert "no outlines" in prompt


class TestTextInputs:
    @pytest.mark.parametrize("dialect", DIALECTS)
    def test_subject_focus_punctuation_and_placement(self, dialect):
        prompt, _ = build_prompt(dialect=dialect, subject_focus="both faces and the cake..")
        assert ".." not in prompt
        idx = prompt.find("both faces and the cake")
        assert 0 <= idx < len(prompt) * 0.75

    def test_subject_focus_imperative_per_dialect(self):
        edit, _ = build_prompt(dialect="edit_instruction", subject_focus="preserve the cake.")
        assert "Preserve the cake." in edit
        assert "Keep clear focus on preserve" not in edit and "Preserve preserve" not in edit
        plain, _ = build_prompt(dialect="edit_instruction", subject_focus="the cake")
        assert "Keep clear focus on the cake." in plain
        flux, _ = build_prompt(dialect="flux_natural", subject_focus="keep the cake")
        assert "Clear focus on the cake." in flux
        tags, _ = build_prompt(dialect="diffusion_img2img", subject_focus="Focus on the cake.")
        assert "the cake" in tags and "focus" not in tags.lower()

    @pytest.mark.parametrize("dialect", DIALECTS)
    def test_extra_instructions_appended_cleanly(self, dialect):
        prompt, _ = build_prompt(dialect=dialect, extra_instructions="warm sunlit atmosphere.")
        assert "arm sunlit atmosphere" in prompt
        assert ".." not in prompt
        if dialect == "diffusion_img2img":
            assert "." not in prompt
        else:
            assert "Warm sunlit atmosphere." in prompt

    @pytest.mark.parametrize(
        ("spec", "expect"),
        [
            ("acrylic_12", ["Titanium White", "Cadmium Red"]),
            ("acrylic_24", ["Portrait Pink", "Raw Umber"]),
            ("#C8102E, Cadmium Red\n#1E3A8A, Ultramarine", ["Cadmium Red", "Ultramarine"]),
            ("#ff0000\n#0000ff", ["red", "blue"]),
            ("ochre, sage green, navy", ["ochre", "sage green", "navy"]),
        ],
    )
    def test_custom_palette_names(self, spec, expect):
        names = resolve_custom_palette_names(spec)
        for item in expect:
            assert item in names

    def test_custom_palette_edge_cases(self):
        assert resolve_custom_palette_names("") == []
        assert resolve_custom_palette_names(None) == []
        assert resolve_custom_palette_names("#ff0000") == []  # one hex only: invalid, no plain names

    @pytest.mark.parametrize("dialect", DIALECTS)
    def test_custom_palette_overrides_color_palette(self, dialect):
        prompt, _ = build_prompt(dialect=dialect, color_palette="monochrome", custom_palette="ochre, sage green, navy")
        assert "sage green" in prompt
        assert "monochrome" not in prompt.lower()
        payload = parse_preview_payload({"dialect": dialect, "custom_palette": "ochre, sage green"})
        assert payload["palette_label"] == "custom palette"

    def test_custom_palette_cap(self):
        spec = ", ".join(f"color{i}" for i in range(20))
        edit, _ = build_prompt(dialect="edit_instruction", custom_palette=spec)
        palette_sentence = edit[edit.index("Restrict the colors") :].split(".")[0]
        assert "matching tones" in palette_sentence and "color0" in palette_sentence and "color19" in palette_sentence
        assert palette_sentence.count(", and ") == 1
        tags, _ = build_prompt(dialect="diffusion_img2img", custom_palette=spec)
        palette = tags[tags.index("limited palette of") :].split(", medium shapes")[0]
        assert "color0" in palette and "color19" in palette and palette.count("color") == 4

    def test_truncated_paint_set_spans_hues(self):
        tags, _ = build_prompt(dialect="diffusion_img2img", custom_palette="acrylic_12")
        palette = tags[tags.index("limited palette of") :].split(", medium shapes")[0]
        assert "Titanium White" not in palette and "Mars Black" not in palette
        assert len(palette.split(",")) == 4
        edit, _ = build_prompt(dialect="edit_instruction", custom_palette="acrylic_24")
        palette_sentence = edit[edit.index("Restrict the colors") :].split(".")[0]
        assert palette_sentence.count(", and ") == 1 and "matching tones" in palette_sentence

    def test_negative_focus_dropped_outside_edit_dialect(self):
        edit, _ = build_prompt(dialect="edit_instruction", subject_focus="do not change the hat")
        assert "Do not change the hat." in edit
        for dialect in ("flux_natural", "diffusion_img2img"):
            prompt, _ = build_prompt(dialect=dialect, subject_focus="do not change the hat")
            assert "hat" not in prompt and "Clear focus on do not" not in prompt
            assert prompt == build_prompt(dialect=dialect)[0]

    def test_extra_terminal_punctuation(self):
        edit, _ = build_prompt(dialect="edit_instruction", extra_instructions="keep it bright!")
        assert "Keep it bright!" in edit and "!." not in edit
        tags, _ = build_prompt(dialect="diffusion_img2img", extra_instructions="keep it bright!")
        assert "keep it bright" in tags and "!" not in tags


class TestPayload:
    def test_execute_ui_payload_matches_preview(self):
        out = PBNPromptNode.execute(dialect="diffusion_img2img", color_palette="duotone", subject="portrait")
        prompt, neg = out
        payload = out.ui["pbn_prompt"][0]
        assert payload == parse_preview_payload(
            {"dialect": "diffusion_img2img", "color_palette": "duotone", "subject": "portrait"}
        )
        assert payload["prompt"] == prompt and payload["negative_prompt"] == neg
        assert payload["est_tokens"] == estimate_tokens(prompt) > 0
        assert "word_count" not in payload

    def test_execute_payload_normalizes_invalid_inputs(self):
        out = PBNPromptNode.execute(dialect="bad", color_palette="bad")
        payload = out.ui["pbn_prompt"][0]
        assert payload["dialect"] == "edit_instruction"
        assert payload["color_palette"] == "faithful"
        assert payload["palette_label"] == "faithful"

    def test_defaults_on_empty_or_bad_payload(self):
        expected, _ = build_prompt()
        bad_payloads: list = [{}, None, "x", [1]]
        for bad in bad_payloads:
            assert parse_preview_payload(bad)["prompt"] == expected

    def test_unknown_values_and_bad_types_fall_back(self):
        out = parse_preview_payload({"style": 5, "dialect": "zzz", "subject_focus": 3, "custom_palette": 9})
        assert out["prompt"] == build_prompt()[0]
        assert out["dialect"] == "edit_instruction"

    def test_oversized_text_is_truncated(self):
        out = parse_preview_payload({"subject_focus": "x" * 5000})
        assert len(out["prompt"]) < 1500


class _FakeRoutes:
    def __init__(self):
        self.handlers = {}

    def post(self, path):
        def deco(fn):
            self.handlers[path] = fn
            return fn

        return deco


class _FakeServer:
    def __init__(self):
        self.routes = _FakeRoutes()


class _FakeRequest:
    def __init__(self, data=None, fail=False):
        self._data, self._fail = data, fail

    async def json(self):
        if self._fail:
            raise ValueError("bad json")
        return self._data


class TestRoute:
    def test_register_is_idempotent_and_serves_previews(self):
        pytest.importorskip("aiohttp")
        server = _FakeServer()
        assert register_prompt_routes(server) is True
        assert register_prompt_routes(server) is False
        handler = server.routes.handlers["/pbn/preview_prompt"]

        resp = asyncio.run(handler(_FakeRequest({"dialect": "flux_natural"})))
        assert json.loads(resp.text)["dialect"] == "flux_natural"
        resp = asyncio.run(handler(_FakeRequest(fail=True)))
        assert json.loads(resp.text)["prompt"] == build_prompt()[0]

    def test_on_load_does_not_raise_without_server(self):
        ext = asyncio.run(comfy_entrypoint())
        asyncio.run(ext.on_load())


class TestPreviewJs:
    def _read(self, name):
        with open(os.path.join(JS_DIR, name), encoding="utf-8") as fh:
            return fh.read()

    def test_prompt_preview_module_contract(self):
        js = self._read("pbn_prompt_preview.js")
        assert '"PBNPromptNode"' in js
        assert "/pbn/preview_prompt" in js
        # payload built from live widgets, no stale hardcoded name list
        assert '"detail_level"' not in js and '"extra_instructions"' not in js
        toggle = js[js.index('details.addEventListener("toggle"') :]
        assert "resize();" in toggle.split("});")[0]

    def test_main_preview_no_longer_owns_prompt_node(self):
        assert "PBNPromptNode" not in self._read("pbn_preview.js")

    def test_extra_clause_diffusion_punctuation_cleanup(self):
        prompt, _ = build_prompt(dialect="diffusion_img2img", extra_instructions="warm sun.soft sky! ! crisp clouds")
        assert "warm sun, soft sky, crisp clouds" in prompt
        assert ", ," not in prompt
