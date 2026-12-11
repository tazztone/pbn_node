import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from pbn_node.backend.models import ColorPalette, LabelData
from pbn_node.pbn_renderer import PBNRenderer


class TestPBNRenderer:
    @pytest.fixture
    def renderer(self):
        return PBNRenderer()

    @pytest.fixture
    def palette(self):
        return ColorPalette(
            colors=np.array([[255, 0, 0], [0, 0, 255]]),  # RGB centers
            hex_colors=["#FF0000", "#0000FF"],
            color_count=2,
        )

    def test_fill_uses_region_colors_mapping(self, renderer, palette):
        # Region 1 is Blue (index 1), Region 2 is Red (index 0)
        regions = {
            1: Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
            2: Polygon([(10, 0), (20, 0), (20, 10), (10, 10)]),
        }
        region_colors = {1: 1, 2: 0}
        labels = LabelData(positions={}, font_sizes={}, skipped_regions=set())

        canvas = renderer.render(regions, labels, palette, 20, 10, mode="colored", region_colors=region_colors)

        # BGR format: Red is (0, 0, 255), Blue is (255, 0, 0)
        assert np.all(canvas[5, 5] == [255, 0, 0]), "Region 1 should be blue"
        assert np.all(canvas[5, 15] == [0, 0, 255]), "Region 2 should be red"

    def test_label_text_shows_paint_number(self, renderer, palette, monkeypatch):
        # Mock cv2.putText to capture the text being drawn
        captured_text = []

        def mock_put_text(img, text, org, font_face, font_scale, color, thickness, line_type):
            captured_text.append(text)

        import cv2

        monkeypatch.setattr(cv2, "putText", mock_put_text)

        regions = {1: Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])}
        region_colors = {1: 4}  # Color index 4 -> Label "5"
        # We need a palette with at least 5 colors for modulo to work as expected in the test
        palette5 = ColorPalette(colors=np.zeros((5, 3)), hex_colors=["#000000"] * 5, color_count=5)

        labels = LabelData(positions={1: Point(5, 5)}, font_sizes={1: 12}, skipped_regions=set())

        renderer.render(regions, labels, palette5, 10, 10, mode="colored", region_colors=region_colors)

        assert "5" in captured_text, "Label should be '5' (color index 4 + 1)"

    def test_label_contrast_uses_mapped_color(self, renderer, monkeypatch):
        # Mock cv2.putText to capture the color
        captured_colors = []

        def mock_put_text(img, text, org, font_face, font_scale, color, thickness, line_type):
            captured_colors.append(color)

        import cv2

        monkeypatch.setattr(cv2, "putText", mock_put_text)

        # Black color (#000000) should get white text
        palette = ColorPalette(colors=np.zeros((1, 3)), hex_colors=["#000000"], color_count=1)
        regions = {1: Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])}
        region_colors = {1: 0}
        labels = LabelData(positions={1: Point(5, 5)}, font_sizes={1: 12}, skipped_regions=set())

        renderer.render(regions, labels, palette, 10, 10, mode="colored", region_colors=region_colors)

        assert captured_colors[0] == (255, 255, 255), "Dark background should have white text"

    def test_fallback_when_region_colors_is_none(self, renderer, palette):
        regions = {1: Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])}
        labels = LabelData(positions={}, font_sizes={}, skipped_regions=set())

        # Should fallback to (1-1)%2 = 0 (Red)
        canvas = renderer.render(regions, labels, palette, 10, 10, mode="colored", region_colors=None)
        assert np.all(canvas[5, 5] == [0, 0, 255]), "Fallback should use region_id - 1 mapping"

    def test_multiple_regions_same_color(self, renderer, palette, monkeypatch):
        captured_text = []

        def mock_put_text(img, text, org, font_face, font_scale, color, thickness, line_type):
            captured_text.append(text)

        import cv2

        monkeypatch.setattr(cv2, "putText", mock_put_text)

        regions = {
            1: Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
            2: Polygon([(10, 0), (20, 0), (20, 10), (10, 10)]),
        }
        region_colors = {1: 1, 2: 1}  # Both Blue (Label "2")
        labels = LabelData(
            positions={1: Point(5, 5), 2: Point(15, 5)},
            font_sizes={1: 12, 2: 12},
            skipped_regions=set(),
        )

        renderer.render(regions, labels, palette, 20, 10, mode="colored", region_colors=region_colors)

        assert captured_text == ["2", "2"], "Both regions should have the same label"

    def test_hex_to_rgb(self):
        # Basic hex with '#'
        assert PBNRenderer._hex_to_rgb("#FF0000") == (255, 0, 0)
        assert PBNRenderer._hex_to_rgb("#00FF00") == (0, 255, 0)
        assert PBNRenderer._hex_to_rgb("#0000FF") == (0, 0, 255)

        # Hex without '#'
        assert PBNRenderer._hex_to_rgb("FFFFFF") == (255, 255, 255)
        assert PBNRenderer._hex_to_rgb("000000") == (0, 0, 0)

        # Mixed case
        assert PBNRenderer._hex_to_rgb("#aB12eF") == (171, 18, 239)
        assert PBNRenderer._hex_to_rgb("Ab12Ef") == (171, 18, 239)

        # Edge case: checking exact values
        assert PBNRenderer._hex_to_rgb("#123456") == (18, 52, 86)

    def test_render_without_labels(self, renderer, monkeypatch):
        called = False

        def mock_put_text(*args, **kwargs):
            nonlocal called
            called = True

        import cv2

        monkeypatch.setattr(cv2, "putText", mock_put_text)

        palette = ColorPalette(colors=np.zeros((1, 3)), hex_colors=["#000000"], color_count=1)
        regions = {1: Polygon([(0, 0), (20, 0), (20, 20), (0, 20)])}
        region_colors = {1: 0}
        labels = LabelData(positions={1: Point(10, 10)}, font_sizes={1: 12}, skipped_regions=set())

        canvas = renderer.render(
            regions,
            labels,
            palette,
            20,
            20,
            mode="colored",
            region_colors=region_colors,
            draw_labels=False,
        )

        assert not called
        assert np.all(canvas == 0)

    def test_render_outline_custom_print_line_color(self, renderer, palette):
        regions = {1: Polygon([(5, 5), (25, 5), (25, 25), (5, 25)])}
        labels = LabelData(positions={1: Point(15, 15)}, font_sizes={1: 12}, skipped_regions=set())
        canvas = renderer.render(
            regions,
            labels,
            palette,
            30,
            30,
            mode="outline",
            region_colors={1: 0},
            print_line_color="#888888",
            print_stroke_width=0.8,
        )
        # Border pixel at (5, 5) should be gray (136, 136, 136) in BGR
        assert np.array_equal(canvas[5, 5], [0x88, 0x88, 0x88])

    def test_render_scales_working_coords_to_target_resolution(self, renderer, palette):
        regions = {1: Polygon([(0, 0), (50, 0), (50, 100), (0, 100)])}
        labels = LabelData(positions={1: Point(25, 50)}, font_sizes={1: 12}, skipped_regions=set())
        canvas = renderer.render(
            regions,
            labels,
            palette,
            200,
            200,
            mode="colored",
            region_colors={1: 0},
            draw_labels=False,
            source_width=100,
            source_height=100,
        )
        # Left half (x < 100) should be red (0, 0, 255); right half should remain black
        assert np.array_equal(canvas[100, 50], [0, 0, 255])
        assert np.array_equal(canvas[100, 150], [0, 0, 0])

    def test_render_colored_outline_opacity_darkens_shared_border(self, renderer):
        from shapely.geometry import LineString

        palette = ColorPalette(
            colors=np.array([[255, 255, 255], [255, 255, 255]]),
            hex_colors=["#FFFFFF", "#FFFFFF"],
            color_count=2,
        )
        regions = {
            1: Polygon([(0, 0), (15, 0), (15, 30), (0, 30)]),
            2: Polygon([(15, 0), (30, 0), (30, 30), (15, 30)]),
        }
        shared_borders = {
            1: [LineString([(15, 0), (15, 30)])],
            2: [LineString([(15, 0), (15, 30)])],
        }
        labels = LabelData(positions={}, font_sizes={}, skipped_regions=set())

        canvas = renderer.render(
            regions,
            labels,
            palette,
            30,
            30,
            mode="colored",
            region_colors={1: 0, 2: 1},
            shared_borders=shared_borders,
            use_shared_borders=True,
            draw_labels=False,
            colored_outline_opacity=0.5,
        )
        # Interior stays pure white; shared border at x=15 is darkened by ~50%
        assert np.array_equal(canvas[15, 5], [255, 255, 255])
        assert int(canvas[15, 15, 0]) < 160

    def test_render_draws_leader_labels(self, renderer, palette):
        regions = {1: Polygon([(0, 0), (60, 0), (60, 60), (0, 60)])}
        labels = LabelData(
            positions={},
            font_sizes={},
            skipped_regions=set(),
            leader_labels={1: (Point(10, 30), Point(45, 30), 8)},
        )
        canvas = renderer.render(
            regions,
            labels,
            palette,
            60,
            60,
            mode="outline",
            region_colors={1: 0},
            draw_labels=True,
        )
        # Anchor dot at (10, 30) and leader line pixels should be drawn dark on white outline canvas
        assert int(canvas[30, 10, 0]) < 128
        assert int(canvas[30, 20, 0]) < 128

    def test_colored_mode_does_not_bloat_thin_dark_bar(self, renderer):
        palette = ColorPalette(
            colors=np.array([[220, 128, 128], [20, 128, 128]], dtype=np.float32),
            hex_colors=["#f0e0d0", "#101010"],
            color_count=2,
        )
        regions = {
            1: Polygon([(0, 0), (40, 0), (40, 40), (0, 40)]),
            2: Polygon([(10, 18), (30, 18), (30, 21), (10, 21)]),  # 3px-tall dark bar
        }
        labels = LabelData(positions={}, font_sizes={}, skipped_regions=set())
        canvas = renderer.render(
            regions,
            labels,
            palette,
            40,
            40,
            mode="colored",
            region_colors={1: 0, 2: 1},
            use_shared_borders=True,
            draw_labels=False,
        )
        # Rows 16 and 23 (2px outside the 3px bar) must remain light background, not bloated dark!
        assert int(canvas[16, 20, 0]) > 180
        assert int(canvas[23, 20, 0]) > 180
        # Center of 3px bar at row 19 must be dark
        assert int(canvas[19, 20, 0]) < 40

    def test_colored_leader_lines_flip_light_on_dark_background(self, renderer):
        dark_palette = ColorPalette(
            colors=np.array([[15, 128, 128]], dtype=np.float32),
            hex_colors=["#101018"],
            color_count=1,
        )
        regions = {1: Polygon([(0, 0), (60, 0), (60, 60), (0, 60)])}
        labels = LabelData(
            positions={},
            font_sizes={},
            skipped_regions=set(),
            leader_labels={1: (Point(10, 30), Point(45, 30), 8)},
        )
        canvas = renderer.render(
            regions,
            labels,
            dark_palette,
            60,
            60,
            mode="colored",
            region_colors={1: 0},
            draw_labels=True,
        )
        # Anchor dot at (10, 30) and spoke midpoint at (22, 30) must be bright (>150), not black-on-black
        assert int(canvas[30, 10].mean()) > 150
        assert int(canvas[30, 22].mean()) > 150
