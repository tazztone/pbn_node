import os
import tempfile
from unittest.mock import patch

import numpy as np
import pytest

from pbn_node.pbn_node import PaintByNumberNode


class TestPaintByNumberNode:
    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp

    def test_execute_returns_svg_preview(self, sample_image_tensor, temp_dir):
        # Mock folder_paths to use our temp directory
        with patch("folder_paths.get_temp_directory", return_value=temp_dir):
            output = PaintByNumberNode.execute(
                image=sample_image_tensor,
                num_colors=4,
                simplification=1.0,
                output_mode="colored",
            )

            # Check output structure
            assert hasattr(output, "ui")
            assert "pbn_svg" in output.ui
            assert "images" not in output.ui

            # Check SVG references
            svg_refs = output.ui["pbn_svg"]
            assert len(svg_refs) == 1
            filename = svg_refs[0]["filename"]
            assert filename.startswith("pbn_")
            assert filename.endswith(".svg")

            # Check if file exists in temp dir
            filepath = os.path.join(temp_dir, filename)
            assert os.path.exists(filepath)

            # Check content (should be a string starting with <svg or <?xml)
            with open(filepath) as f:
                content = f.read()
                assert content.startswith("<?xml") or content.startswith("<svg")

    def test_svg_filename_determinism(self, sample_image_tensor, temp_dir):
        # Mock folder_paths
        with patch("folder_paths.get_temp_directory", return_value=temp_dir):
            # We need to patch the ImageProcessor constructor to return a mock instance
            # with specific attributes needed for rendering and hashing test.
            with patch("pbn_node.pbn_node.ImageProcessor") as mock_proc_cls:
                from pbn_node.backend.models import ColorPalette, LabelData, SVGResult

                mock_proc_inst = mock_proc_cls.return_value
                mock_proc_inst.process_array.return_value = SVGResult(
                    svg_content="<svg>deterministic test</svg>",
                    color_palette=ColorPalette(colors=np.zeros((1, 3)), hex_colors=["#000000"], color_count=1),
                    processing_time=0.1,
                    region_count=1,
                    label_count=1,
                    cleaned_regions={},
                    label_data=LabelData(positions={}, font_sizes={}, skipped_regions=set()),
                    quantized=np.zeros((128, 128, 3), dtype=np.uint8),
                )

                # Execute twice with same input
                out1 = PaintByNumberNode.execute(
                    image=sample_image_tensor,
                    num_colors=4,
                    simplification=1.0,
                    output_mode="colored",
                )
                out2 = PaintByNumberNode.execute(
                    image=sample_image_tensor,
                    num_colors=4,
                    simplification=1.0,
                    output_mode="colored",
                )

                import hashlib

                fname1 = out1.ui["pbn_svg"][0]["filename"]
                fname2 = out2.ui["pbn_svg"][0]["filename"]

                # Should be exactly the same due to hashing
                assert fname1 == fname2

                # Verify filename structure: pbn_<sha256_hex_16>.svg
                expected_hash = hashlib.sha256(b"<svg>deterministic test</svg>").hexdigest()[:16]
                assert fname1 == f"pbn_{expected_hash}.svg"

            # Verify only one file exists despite two "writes"
            files = os.listdir(temp_dir)
            svg_files = [f for f in files if f.startswith("pbn_") and f.endswith(".svg")]
            assert len(svg_files) == 1

    def test_schema_inputs_match_execute_parameters(self):
        import inspect

        schema = PaintByNumberNode.define_schema()
        input_ids = {inp.name for inp in schema.inputs}
        exec_params = set(inspect.signature(PaintByNumberNode.execute).parameters.keys())
        assert input_ids == exec_params
        assert "invert_lineart" in input_ids
        # Every advanced input must be optional so older saved workflows validate cleanly
        non_optional_advanced = [inp.name for inp in schema.inputs if inp.advanced and not inp.optional]
        assert non_optional_advanced == []

    def test_batch_broadcasting_and_output_types(self, sample_image_tensor, temp_dir):
        import torch

        batch_img = torch.cat([sample_image_tensor, sample_image_tensor], dim=0)
        single_lineart = torch.zeros((1, 128, 128, 3), dtype=torch.float32)
        single_seg = torch.zeros((1, 128, 128, 3), dtype=torch.float32)

        with patch("folder_paths.get_temp_directory", return_value=temp_dir):
            out = PaintByNumberNode.execute(
                image=batch_img,
                lineart=single_lineart,
                segmentation=single_seg,
                num_colors=4,
                preset="fast",
            )

        img_out, svg_out, count_out, chart_out, preview_out, pbn_data_out = out
        assert len(pbn_data_out.frames) == 2
        assert img_out.shape == (2, 128, 128, 3)
        assert preview_out.shape == (2, 128, 128, 3)
        assert isinstance(svg_out, str)
        assert isinstance(count_out, int)
        assert chart_out.shape[0] == 2
        assert chart_out.shape[2:] == (512, 3)
        assert len(out.ui["pbn_svg"]) == 2

    def test_rgba_and_out_of_range_tensor_decoding(self):
        import torch

        # RGBA tensor with values outside [0, 1]
        rgba = torch.full((1, 16, 16, 4), 1.5, dtype=torch.float32)
        rgba[0, 0, 0, :3] = -0.2
        bgr = PaintByNumberNode._torch_to_bgr(rgba)
        assert bgr is not None
        assert bgr.shape == (16, 16, 3)
        assert np.all(bgr[0, 0] == [0, 0, 0])
        assert np.all(bgr[1, 1] == [255, 255, 255])

        # 3-channel grayscale segmentation should auto-detect as grayscale
        gray_seg = torch.zeros((1, 16, 16, 3), dtype=torch.float32)
        gray_seg[0, :8, :, :] = 2.0 / 255.0
        decoded = PaintByNumberNode._decode_segmentation(gray_seg, "auto")
        assert decoded is not None
        assert decoded.dtype == np.int32
        assert decoded[0, 0] == 2

        # 1-channel segmentation with rgb_packed must not crash
        one_ch = torch.zeros((1, 16, 16, 1), dtype=torch.float32)
        decoded_1ch = PaintByNumberNode._decode_segmentation(one_ch, "rgb_packed")
        assert decoded_1ch is not None
        assert decoded_1ch.shape == (16, 16)

    def test_use_auto_albedo_preserves_material_weight(self):
        perception = PaintByNumberNode._prepare_perception_inputs_for_frame(
            lineart_t=None,
            seg_t=None,
            lineart_strength=0.7,
            subject_priority=2.0,
            material_weight=0.85,
            edge_influence=0.3,
            segmentation_format="auto",
            invert_lineart=False,
            use_auto_albedo=True,
        )
        assert perception is not None
        assert perception.material_weight == pytest.approx(0.85)

    def test_palette_chart_renderer_and_min_region_size_wiring(self, sample_image_tensor, temp_dir):
        import torch

        from pbn_node.backend.models import ColorPalette
        from pbn_node.backend.palette_chart import render_palette_chart

        # Normal palette chart
        pal = ColorPalette(
            colors=np.zeros((2, 3), dtype=np.float32),
            hex_colors=["#ff0000", "#00ff00"],
            color_count=2,
        )
        chart = render_palette_chart(pal, width=512)
        assert chart.shape == (48 + 2 * 40 + 16, 512, 3)
        assert chart.dtype == np.uint8
        # First swatch center should be pure red in BGR -> (0, 0, 255)
        assert np.array_equal(chart[48 + 20, 64 + 30], [0, 0, 255])

        # Empty palette chart
        empty_chart = render_palette_chart(ColorPalette(colors=np.zeros((0, 3)), hex_colors=[], color_count=0))
        assert empty_chart.shape == (64, 512, 3)

        # Batch with differing color counts stacks cleanly via vertical padding
        solid = torch.zeros((1, 128, 128, 3), dtype=torch.float32)
        batch_diff = torch.cat([sample_image_tensor, solid], dim=0)
        with patch("folder_paths.get_temp_directory", return_value=temp_dir):
            out = PaintByNumberNode.execute(
                image=batch_diff,
                num_colors=4,
                min_region_size=50,
                preset="fast",
            )
        assert out[3].shape[0] == 2
        assert out[3].shape[2:] == (512, 3)

    def test_colored_preview_output_has_no_labels(self, sample_image_tensor, temp_dir):
        import torch
        from shapely.geometry import Point, Polygon

        from pbn_node.backend.models import ColorPalette, LabelData, SVGResult

        poly = Polygon([(0, 0), (128, 0), (128, 128), (0, 128)])
        mock_result = SVGResult(
            svg_content="<svg></svg>",
            color_palette=ColorPalette(colors=np.zeros((1, 3)), hex_colors=["#102030"], color_count=1),
            processing_time=0.05,
            region_count=1,
            label_count=1,
            cleaned_regions={1: poly},
            label_data=LabelData(positions={1: Point(64, 64)}, font_sizes={1: 24}, skipped_regions=set()),
            quantized=np.zeros((128, 128, 3), dtype=np.uint8),
            region_colors={1: 0},
        )

        with patch("folder_paths.get_temp_directory", return_value=temp_dir):
            with patch("pbn_node.pbn_node.ImageProcessor") as mock_proc_cls:
                mock_proc_cls.return_value.process_array.return_value = mock_result

                out_colored = PaintByNumberNode.execute(
                    image=sample_image_tensor,
                    num_colors=4,
                    output_mode="colored",
                )
                out_outline = PaintByNumberNode.execute(
                    image=sample_image_tensor,
                    num_colors=4,
                    output_mode="outline",
                )

        img_colored, _, _, _, preview_colored, _ = out_colored
        img_outline, _, _, _, preview_outline, _ = out_outline

        assert preview_colored.shape == sample_image_tensor.shape
        assert preview_colored.dtype == torch.float32
        assert float(preview_colored.min()) >= 0.0
        assert float(preview_colored.max()) <= 1.0

        # Colored IMAGE has white label pixels over dark #102030 fill; COLORED_PREVIEW stays solid
        assert not torch.equal(img_colored, preview_colored)
        expected_rgb = torch.tensor([0x10 / 255.0, 0x20 / 255.0, 0x30 / 255.0], dtype=torch.float32)
        assert torch.allclose(preview_colored[0, 64, 64], expected_rgb, atol=1e-3)

        # Outline mode still produces clean colored regions on COLORED_PREVIEW
        assert torch.equal(preview_colored, preview_outline)
        assert not torch.equal(img_outline, preview_outline)

    def test_presets_consistent_and_synced_with_js(self, sample_image_tensor, temp_dir):
        import dataclasses
        import json
        import re

        from pbn_node.backend.models import ProcessingParameters
        from pbn_node.pbn_node import PRESETS

        expected_presets = {"fast", "balanced", "portrait", "flat_art", "landscape"}
        assert set(PRESETS.keys()) == expected_presets

        param_fields = {f.name for f in dataclasses.fields(ProcessingParameters)}
        key_sets = [set(cfg.keys()) for cfg in PRESETS.values()]
        for ks in key_sets:
            assert ks == key_sets[0], "All presets must control the exact same key set"
            assert ks.issubset(param_fields)

        # Parse PBN_PRESETS from js/pbn_preview.js and assert exact key+value parity with PRESETS
        js_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "js", "pbn_preview.js"))
        with open(js_path, encoding="utf-8") as f:
            js_src = f.read()
        m = re.search(r"const\s+PBN_PRESETS\s*=\s*(\{[\s\S]*?\n\});", js_src)
        assert m is not None, "PBN_PRESETS block not found in js/pbn_preview.js"
        json_like = re.sub(r"([\{,\s])([A-Za-z_][A-Za-z0-9_]*)\s*:", r'\1"\2":', m.group(1))
        json_like = re.sub(r",(\s*[\}\]])", r"\1", json_like)
        js_presets = json.loads(json_like)
        assert js_presets == PRESETS, "js/pbn_preview.js PBN_PRESETS drifted from Python PRESETS"
        assert 'name === "min_region_size"' in js_src, "UI preset switch should reset min_region_size"

        # Smoke-test new presets execute cleanly
        with patch("folder_paths.get_temp_directory", return_value=temp_dir):
            for pname in ("flat_art", "landscape"):
                out = PaintByNumberNode.execute(image=sample_image_tensor, num_colors=4, preset=pname)
                assert out[0].shape == sample_image_tensor.shape
                assert out[4].shape == sample_image_tensor.shape

    def test_palette_coverage_and_print_gray_defaults(self, sample_image_tensor, temp_dir):
        from shapely.geometry import Polygon

        from pbn_node.backend.models import ColorPalette
        from pbn_node.backend.palette_chart import compute_color_coverage, render_palette_chart

        regions = {
            1: Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),  # area 100
            2: Polygon([(10, 0), (40, 0), (40, 10), (10, 10)]),  # area 300
        }
        cov = compute_color_coverage(regions, {1: 0, 2: 1}, color_count=2)
        assert cov == pytest.approx([25.0, 75.0])
        assert compute_color_coverage({}, {}, color_count=2) == [0.0, 0.0]

        pal = ColorPalette(colors=np.zeros((2, 3), dtype=np.float32), hex_colors=["#ff0000", "#00ff00"], color_count=2)
        chart_plain = render_palette_chart(pal, width=512)
        chart_cov = render_palette_chart(pal, width=512, coverages=cov)
        assert chart_cov.shape == chart_plain.shape
        assert not np.array_equal(chart_plain, chart_cov)

        with patch("folder_paths.get_temp_directory", return_value=temp_dir):
            out = PaintByNumberNode.execute(
                image=sample_image_tensor,
                num_colors=4,
                output_mode="print_svg",
                preset="fast",
            )
        svg_out = out[1]
        assert 'stroke="#888888"' in svg_out
        assert 'stroke-width="0.8"' in svg_out
        assert "%)" in svg_out

    def test_custom_palette_end_to_end(self, sample_image_tensor, temp_dir):
        from pbn_node.backend.utils.color import PAINT_PALETTE_PRESETS

        with patch("folder_paths.get_temp_directory", return_value=temp_dir):
            out = PaintByNumberNode.execute(
                image=sample_image_tensor,
                num_colors=6,
                custom_palette="acrylic_12",
                preset="fast",
            )
        img_out, svg_out, count_out, chart_out, _, _ = out
        assert img_out.shape == sample_image_tensor.shape
        assert 1 <= count_out <= 6
        assert chart_out.shape[2:] == (512, 3)
        preset_names = {name for _, name in PAINT_PALETTE_PRESETS["acrylic_12"]}
        assert any(name in svg_out for name in preset_names)

    def test_max_processing_size_preserves_output_tensor_shape(self, temp_dir):
        import torch

        from pbn_node.backend.models import ProcessingParameters
        from pbn_node.pbn_pipeline import ImageProcessor

        # 256x256 input processed at max_processing_size=128
        img_t = torch.zeros((1, 256, 256, 3), dtype=torch.float32)
        img_t[0, :, :128, 0] = 0.9
        img_t[0, :, 128:, 2] = 0.9

        proc = ImageProcessor()
        bgr = PaintByNumberNode._torch_to_bgr(img_t[0])
        res = proc.process_array(bgr, ProcessingParameters(num_colors=2, preset="fast", max_processing_size=128))
        assert res.working_size == (128, 128)

        with patch("folder_paths.get_temp_directory", return_value=temp_dir):
            out_colored = PaintByNumberNode.execute(
                image=img_t,
                num_colors=2,
                output_mode="colored",
                preset="fast",
                max_processing_size=128,
            )
            out_quant = PaintByNumberNode.execute(
                image=img_t,
                num_colors=2,
                output_mode="quantized",
                preset="fast",
                max_processing_size=128,
            )
        assert out_colored[0].shape == (1, 256, 256, 3)
        assert out_colored[4].shape == (1, 256, 256, 3)
        assert out_quant[0].shape == (1, 256, 256, 3)

    def test_ui_palette_payload_and_svg_color_index_tags(self, sample_image_tensor, temp_dir):
        with patch("folder_paths.get_temp_directory", return_value=temp_dir):
            out = PaintByNumberNode.execute(
                image=sample_image_tensor,
                num_colors=4,
                preset="fast",
            )
        svg_out = out[1]
        color_count = out[2]
        assert "pbn_palette" in out.ui
        assert len(out.ui["pbn_palette"]) == 1
        entries = out.ui["pbn_palette"][0]
        assert len(entries) == color_count
        assert entries[0]["index"] == 1
        assert entries[0]["hex"].startswith("#")
        assert "coverage" in entries[0]
        assert 'data-color-index="1"' in svg_out

    def test_bypassed_lineart_guard_ignores_raw_image_and_allows_sparse_edges(self, sample_image_tensor, temp_dir):
        import pathlib

        import cv2
        import torch

        from pbn_node.pbn_eval_node import PBNEvalNode

        # 1. Passing raw source image as lineart (simulating bypassed LineArtPreprocessor) is rejected
        with patch("folder_paths.get_temp_directory", return_value=temp_dir):
            out = PaintByNumberNode.execute(
                image=sample_image_tensor,
                lineart=sample_image_tensor,
                num_colors=4,
                preset="fast",
            )
        frame_data = out[5].frames[0]
        assert frame_data.barrier_map is None
        assert frame_data.prior_warnings
        assert "bypassed" in frame_data.prior_warnings[0].lower()

        _, report, _, _ = PBNEvalNode.execute(pbn_data=out[5])
        assert "Invalid/bypassed lineart prior ignored" in report

        # 2. Sparse lineart tensors (both white-on-black and inverted black-on-white) are accepted
        sparse_wb = torch.zeros((1, 128, 128, 3), dtype=torch.float32)
        sparse_wb[:, 64, :, :] = 1.0
        la_wb, warn_wb = PaintByNumberNode._validate_lineart_tensor(sample_image_tensor[0], sparse_wb, False)
        assert la_wb is not None and warn_wb is None

        sparse_bw = torch.ones((1, 128, 128, 3), dtype=torch.float32)
        sparse_bw[:, 64, :, :] = 0.0
        la_bw, warn_bw = PaintByNumberNode._validate_lineart_tensor(sample_image_tensor[0], sparse_bw, True)
        assert la_bw is not None and warn_bw is None

        # 3. Real example lineart fixtures (HED, Canny, Lineart) must all pass
        example_dir = pathlib.Path(__file__).resolve().parents[2] / "example_inputs"
        boat_p = example_dir / "boat.webp"
        boat_t = (
            torch.from_numpy(cv2.imread(str(boat_p))[..., ::-1].astype(np.float32) / 255.0)
            if boat_p.exists()
            else sample_image_tensor[0]
        )
        for fn in ("boat_HED.webp", "boat_cannyedge.webp", "boat_lineart.webp"):
            p = example_dir / fn
            if p.exists():
                im = cv2.imread(str(p))
                t = torch.from_numpy(im[..., ::-1].astype(np.float32) / 255.0).unsqueeze(0)
                la_ok, warn_ok = PaintByNumberNode._validate_lineart_tensor(boat_t, t, False)
                assert la_ok is not None and warn_ok is None, f"False rejection on {fn}: {warn_ok}"

    def test_inverted_lineart_and_passthrough_depth_normals_guards(self, sample_image_tensor, temp_dir):
        import torch

        # Black-on-white lineart with invert=False is rejected and suggests invert_lineart=True
        sparse_bw = torch.ones((1, 128, 128, 3), dtype=torch.float32)
        sparse_bw[:, 64, :, :] = 0.0
        la_bad, warn_bad = PaintByNumberNode._validate_lineart_tensor(sample_image_tensor[0], sparse_bw, False)
        assert la_bad is None and warn_bad is not None and "invert_lineart=True" in warn_bad

        # White-on-black lineart with invert=True is rejected and suggests invert_lineart=False
        sparse_wb = torch.zeros((1, 128, 128, 3), dtype=torch.float32)
        sparse_wb[:, 64, :, :] = 1.0
        la_bad2, warn_bad2 = PaintByNumberNode._validate_lineart_tensor(sample_image_tensor[0], sparse_wb, True)
        assert la_bad2 is None and warn_bad2 is not None and "invert_lineart=False" in warn_bad2

        # Bypassed depth and normals passthroughs are rejected
        d_bad, dwarn = PaintByNumberNode._validate_passthrough_prior(
            sample_image_tensor[0], sample_image_tensor, "depth"
        )
        assert d_bad is None and dwarn is not None and "depth" in dwarn
        n_bad, nwarn = PaintByNumberNode._validate_passthrough_prior(
            sample_image_tensor[0], sample_image_tensor, "normals"
        )
        assert n_bad is None and nwarn is not None and "normals" in nwarn

        # Valid RGB normals & grayscale depth are accepted (no chroma rejection!)
        valid_normals = torch.zeros((1, 128, 128, 3), dtype=torch.float32)
        valid_normals[..., 0] = 0.5
        valid_normals[..., 1] = 0.5
        valid_normals[..., 2] = 1.0
        n_ok, nwarn_ok = PaintByNumberNode._validate_passthrough_prior(sample_image_tensor[0], valid_normals, "normals")
        assert n_ok is not None and nwarn_ok is None

        valid_depth = torch.linspace(0.0, 1.0, 128).view(1, 128, 1, 1).expand(1, 128, 128, 3).clone()
        d_ok, dwarn_ok = PaintByNumberNode._validate_passthrough_prior(sample_image_tensor[0], valid_depth, "depth")
        assert d_ok is not None and dwarn_ok is None

        # End-to-end bypassed depth emits warning on PBNFrameData
        with patch("folder_paths.get_temp_directory", return_value=temp_dir):
            out = PaintByNumberNode.execute(
                image=sample_image_tensor,
                depth=sample_image_tensor,
                num_colors=4,
                preset="fast",
            )
        assert any("depth" in w for w in out[5].frames[0].prior_warnings)
