import pytest
from shapely.geometry import Polygon

from pbn_node.backend.labeling.label_placer import LabelPlacer


@pytest.mark.unit
class TestLabelPlacer:
    def test_should_skip_label_valid_large(self):
        """Test that a large enough polygon is not skipped."""
        placer = LabelPlacer()
        # Create a 20x20 square, area = 400 > 120
        poly = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)])
        assert placer.should_skip_label(poly) is False

    def test_should_skip_label_valid_small(self):
        """Test that a small polygon is skipped."""
        placer = LabelPlacer()
        # Create a 5x5 square, area = 25 < 120
        poly = Polygon([(0, 0), (5, 0), (5, 5), (0, 5)])
        assert placer.should_skip_label(poly) is True

    def test_should_skip_label_edge_case(self):
        """Test the exact boundary of min_region_area."""
        placer = LabelPlacer()
        # min_region_area is 120. Create a 10 x 12 rectangle, area = 120
        poly = Polygon([(0, 0), (10, 0), (10, 12), (0, 12)])
        assert poly.area == 120
        # should_skip_label returns poly.area < self.min_region_area
        # so 120 < 120 is False
        assert placer.should_skip_label(poly) is False

    def test_should_skip_label_invalid(self):
        """Test that an invalid polygon is skipped."""
        placer = LabelPlacer()
        # Self-intersecting polygon is invalid
        poly = Polygon([(0, 0), (10, 10), (0, 10), (10, 0)])
        assert poly.is_valid is False
        assert placer.should_skip_label(poly) is True

    def test_should_skip_label_none(self):
        """Test that None input is skipped."""
        placer = LabelPlacer()
        assert placer.should_skip_label(None) is True

    def test_should_skip_label_empty(self):
        """Test that an empty polygon is skipped."""
        placer = LabelPlacer()
        poly = Polygon()
        assert poly.is_empty is True
        assert placer.should_skip_label(poly) is True

    def test_inscribed_circle_radius_square(self):
        """Test inscribed circle radius for a perfect square."""
        placer = LabelPlacer()
        # 10x10 square
        poly = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
        radius = placer.inscribed_circle_radius(poly)
        # Expected radius is half the side length: 5
        assert radius == pytest.approx(5.0, abs=1e-1)

    def test_inscribed_circle_radius_rectangle(self):
        """Test inscribed circle radius for a rectangle."""
        placer = LabelPlacer()
        # 20x10 rectangle
        poly = Polygon([(0, 0), (20, 0), (20, 10), (0, 10)])
        radius = placer.inscribed_circle_radius(poly)
        # Expected radius is half the shorter side length: 5
        assert radius == pytest.approx(5.0, abs=1e-1)

    def test_inscribed_circle_radius_invalid_polygon(self):
        """Test inscribed circle radius for an invalid polygon."""
        placer = LabelPlacer()
        # Self-intersecting "hourglass" polygon
        poly = Polygon([(0, 0), (10, 10), (0, 10), (10, 0)])
        # Validates that invalid geometries don't cause crashes, and fallback logic applies
        # Without mocking polylabel, polylabel might still calculate a radius or error out.
        # Ensure it returns a non-negative float
        radius = placer.inscribed_circle_radius(poly)
        assert isinstance(radius, float)
        assert radius >= 0

    def test_inscribed_circle_radius_fallback(self, monkeypatch):
        """Test fallback logic when polylabel fails."""
        placer = LabelPlacer()
        # 10x10 square, area = 100
        poly = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])

        # Mock polylabel to raise an exception
        def raise_err(*args, **kwargs):
            raise Exception("Polylabel error")

        monkeypatch.setattr("pbn_node.backend.labeling.label_placer.polylabel", raise_err)

        import math

        # Fallback calculates: sqrt(area / pi) -> sqrt(100 / pi)
        expected_fallback_radius = math.sqrt(poly.area / math.pi)

        radius = placer.inscribed_circle_radius(poly)

        assert radius == pytest.approx(expected_fallback_radius, abs=1e-5)

    def test_calculate_font_size_standard(self, monkeypatch):
        """Test standard font size calculation (no clamping)."""
        placer = LabelPlacer()
        poly = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)])
        assert poly.area == 400

        # Mock inscribed_circle_radius to return 25
        # 25 * 0.6 = 15, which is between min (8) and max (24)
        monkeypatch.setattr(placer, "inscribed_circle_radius", lambda p: 25.0)

        size = placer.calculate_font_size(poly)
        assert size == 15

    def test_calculate_font_size_clamped_min(self, monkeypatch):
        """Test that font size is clamped to min_font_size (8) for medium regions."""
        placer = LabelPlacer()
        poly = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)])
        assert poly.area == 400

        # Mock inscribed_circle_radius to return 10
        # 10 * 0.6 = 6, which should be clamped to min_font_size (8)
        monkeypatch.setattr(placer, "inscribed_circle_radius", lambda p: 10.0)

        size = placer.calculate_font_size(poly)
        assert size == 8

    def test_calculate_font_size_clamped_max(self, monkeypatch):
        """Test that font size is clamped to max_font_size (24) for large regions."""
        placer = LabelPlacer()
        poly = Polygon([(0, 0), (50, 0), (50, 50), (0, 50)])
        assert poly.area == 2500

        # Mock inscribed_circle_radius to return 100
        # 100 * 0.6 = 60, which should be clamped to max_font_size (24)
        monkeypatch.setattr(placer, "inscribed_circle_radius", lambda p: 100.0)

        size = placer.calculate_font_size(poly)
        assert size == 24

    def test_calculate_font_size_tiny_region(self, monkeypatch):
        """Test that tiny regions (area < 100) allow dropping to tiny_font_size (5)."""
        placer = LabelPlacer()
        # Create a tiny polygon, area = 81
        poly = Polygon([(0, 0), (9, 0), (9, 9), (0, 9)])
        assert poly.area == 81

        # Mock inscribed_circle_radius to return 10
        # 10 * 0.6 = 6, normally clamped to 8, but tiny_font_size is 5
        monkeypatch.setattr(placer, "inscribed_circle_radius", lambda p: 10.0)

        size = placer.calculate_font_size(poly)
        assert size == 6

    def test_calculate_font_size_tiny_region_clamped(self, monkeypatch):
        """Test that tiny regions still clamp to tiny_font_size (5) at the lower end."""
        placer = LabelPlacer()
        # Create a tiny polygon, area = 81
        poly = Polygon([(0, 0), (9, 0), (9, 9), (0, 9)])
        assert poly.area == 81

        # Mock inscribed_circle_radius to return 5
        # 5 * 0.6 = 3, clamped to tiny_font_size (5)
        monkeypatch.setattr(placer, "inscribed_circle_radius", lambda p: 5.0)

        size = placer.calculate_font_size(poly)
        assert size == 5

    def test_polylabel_placement_inside_polygon(self):
        """Test that polylabel_placement returns a point inside an L-shaped polygon,
        where the centroid would be outside."""
        placer = LabelPlacer()
        # L-shaped polygon
        # (0,10) ---- (2,10)
        #   |           |
        #   |         (2,2) ---- (10,2)
        #   |                      |
        # (0,0) ---------------- (10,0)
        poly = Polygon([(0, 0), (10, 0), (10, 2), (2, 2), (2, 10), (0, 10)])

        # Verify the centroid is outside
        centroid = poly.centroid
        assert not poly.contains(centroid)

        # Verify polylabel placement is inside
        point = placer.polylabel_placement(poly)
        assert poly.contains(point)

    def test_polylabel_placement_exception_fallback(self, monkeypatch):
        """Test that polylabel_placement halves precision when polylabel raises an Exception."""
        placer = LabelPlacer()
        poly = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])

        calls = []

        # Create a mock polylabel function that raises an Exception on the first call,
        # but succeeds on subsequent calls.
        import shapely.ops

        def mock_polylabel(polygon, tolerance):
            calls.append(tolerance)
            if len(calls) == 1:
                raise Exception("First call fails")
            # Succeed on the second call
            return shapely.ops.polylabel(polygon, tolerance=tolerance)

        monkeypatch.setattr("pbn_node.backend.labeling.label_placer.polylabel", mock_polylabel)

        # Ensure we start with precision 1.0
        placer.initial_precision = 1.0
        point = placer.polylabel_placement(poly, precision=1.0)

        # Assert polylabel was called first with tolerance 1.0, then 0.5
        assert len(calls) == 2
        assert calls[0] == 1.0
        assert calls[1] == 0.5

        # Assert a valid point was returned (fallback point is inside the polygon)
        assert poly.contains(point)

    def test_polylabel_placement_all_fail_fallback(self, monkeypatch):
        """Test that polylabel_placement falls back to centroid if polylabel always fails."""
        placer = LabelPlacer()
        poly = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])

        # Create a mock polylabel function that always raises an Exception
        def mock_polylabel_always_fails(polygon, tolerance):
            raise Exception("Polylabel always fails")

        monkeypatch.setattr("pbn_node.backend.labeling.label_placer.polylabel", mock_polylabel_always_fails)

        # Ensure we start with precision 1.0
        placer.initial_precision = 1.0
        point = placer.polylabel_placement(poly, precision=1.0)

        # Expected fallback is centroid
        expected_centroid = poly.centroid
        assert point.x == expected_centroid.x
        assert point.y == expected_centroid.y

    def test_collision_nudging_recovers_overlapping_label(self):
        """When two adjacent regions have colliding primary labels, the second is nudged instead of dropped."""
        # Region 1 (larger): 100x12 strip at y=[0, 12], center ~(50, 6)
        # Region 2 (smaller): 90x12 strip at y=[12, 24], center ~(50, 18) -> dy=12 < min_dy (~15.4)
        r1 = Polygon([(0, 0), (100, 0), (100, 12), (0, 12)])
        r2 = Polygon([(5, 12), (95, 12), (95, 24), (5, 24)])
        placer = LabelPlacer(label_mode="centroid", numbers_density=0.0)
        # Make font sizes large enough that centers (50, 6) and (50, 18) collide
        placer.min_font_size = 12
        placer.font_size_factor = 1.4

        label_data = placer.place_labels({1: r1, 2: r2}, width=100, height=24)
        assert 1 in label_data.positions
        assert 2 in label_data.positions
        assert 2 not in label_data.skipped_regions
        assert r2.contains(label_data.positions[2])
        p1, p2 = label_data.positions[1], label_data.positions[2]
        min_dx, min_dy = LabelPlacer._overlap_radii(label_data.font_sizes[1], label_data.font_sizes[2])
        assert abs(p1.x - p2.x) >= min_dx or abs(p1.y - p2.y) >= min_dy

    def test_numbers_density_places_extra_labels_in_large_region(self):
        """Large wide region receives spaced secondary labels when numbers_density > 0 and none when 0."""
        import math

        wide = Polygon([(0, 0), (400, 0), (400, 100), (0, 100)])

        placer_on = LabelPlacer(label_mode="polylabel", numbers_density=1.0)
        ld_on = placer_on.place_labels({1: wide}, width=400, height=100)
        assert 1 in ld_on.positions
        assert 1 in ld_on.extra_labels
        assert len(ld_on.extra_labels[1]) >= 1
        all_pts = [ld_on.positions[1]] + [pt for pt, _ in ld_on.extra_labels[1]]
        for pt in all_pts:
            assert wide.contains(pt)
        for i in range(len(all_pts)):
            for j in range(i + 1, len(all_pts)):
                assert math.hypot(all_pts[i].x - all_pts[j].x, all_pts[i].y - all_pts[j].y) >= 75.0

        placer_off = LabelPlacer(label_mode="polylabel", numbers_density=0.0)
        ld_off = placer_off.place_labels({1: wide}, width=400, height=100)
        assert 1 in ld_off.positions
        assert ld_off.extra_labels == {}

    def test_extra_labels_error_does_not_skip_primary_label(self, monkeypatch):
        """An exception during secondary-label placement must not mark the primary region as skipped."""
        wide = Polygon([(0, 0), (400, 0), (400, 100), (0, 100)])
        placer = LabelPlacer(label_mode="polylabel", numbers_density=1.0)

        def boom(*args, **kwargs):
            raise RuntimeError("secondary label failure")

        monkeypatch.setattr(placer, "_place_extra_labels", boom)
        ld = placer.place_labels({1: wide}, width=400, height=100)
        assert 1 in ld.positions
        assert 1 not in ld.skipped_regions
        assert ld.extra_labels == {}

    def test_place_labels_scales_fonts_and_area_with_resolution(self):
        """Font caps and minimum area thresholds scale proportionally between 512px and 2048px."""
        placer = LabelPlacer(label_mode="polylabel", numbers_density=0.0)
        big_512 = Polygon([(0, 0), (200, 0), (200, 200), (0, 200)])
        big_2048 = Polygon([(0, 0), (800, 0), (800, 800), (0, 800)])
        ld_512 = placer.place_labels({1: big_512}, width=512, height=512)
        ld_2048 = placer.place_labels({1: big_2048}, width=2048, height=2048)
        assert ld_512.font_sizes[1] == 12
        assert ld_2048.font_sizes[1] == 48

    def test_place_labels_skips_ultra_thin_high_area_ribbon(self):
        """A long 3px-wide ribbon (area=210, radius=1.5) is skipped instead of stamped with overflowing text."""
        placer = LabelPlacer(label_mode="polylabel", numbers_density=0.0)
        ribbon = Polygon([(10, 10), (80, 10), (80, 13), (10, 13)])  # area=210, max inscribed radius=1.5
        ld = placer.place_labels({1: ribbon}, width=100, height=100)
        assert 1 not in ld.positions
        assert 1 in ld.skipped_regions

    def test_aabb_overlap_avoids_false_collision_and_shrink_retry_saves_label(self):
        """Vertically stacked labels clear under AABB; colliding labels shrink to tiny_font_size before skipping."""
        # Two 120x18 strips at y=[0, 18] and y=[18, 36], centers (60, 9) and (60, 27) -> dy=18
        # With font_size=12, min_dy = 0.48*(24)+2 = 13.52 < 18, so no false overlap!
        s1 = Polygon([(0, 0), (120, 0), (120, 18), (0, 18)])
        s2 = Polygon([(0, 18), (110, 18), (110, 36), (0, 36)])
        placer = LabelPlacer(label_mode="centroid", numbers_density=0.0)
        placer.min_font_size = 12
        ld = placer.place_labels({1: s1, 2: s2}, width=120, height=36)
        assert 1 in ld.positions and 2 in ld.positions

        # Shrink retry: 20x8 box (area=160, r=4 -> fs=8) inside 160x160 ring (centroid ~(80, 79.9), r=46 -> fs=24).
        # At fs=8, min_dy=17.36 and nudging within dt>=2.8 only reaches y=97.2 (dy=17.3 < 17.36 -> fails).
        # Shrinking to tiny_font_size=5 lowers min_dy to 15.92 and nudging (dt>=2.0) succeeds!
        big_ring = Polygon([(0, 0), (160, 0), (160, 160), (0, 160)], [[(70, 92), (90, 92), (90, 100), (70, 100)]])
        small = Polygon([(70, 92), (90, 92), (90, 100), (70, 100)])
        placer2 = LabelPlacer(label_mode="centroid", numbers_density=0.0)
        ld2 = placer2.place_labels({1: big_ring, 2: small}, width=160, height=160)
        assert 1 in ld2.positions and 2 in ld2.positions
        assert ld2.font_sizes[2] == placer2.tiny_font_size

    def test_leader_line_recovers_small_enclosed_region(self):
        """A medium-small narrow region (area=72, width=4) inside a large host receives a leader callout."""
        host = Polygon([(0, 0), (140, 0), (140, 140), (0, 140)], [[(50, 58), (68, 58), (68, 62), (50, 62)]])
        ribbon = Polygon([(50, 58), (68, 58), (68, 62), (50, 62)])  # area=72 < eff_tiny=80, width=4 >= 2.2
        placer = LabelPlacer(label_mode="polylabel", numbers_density=0.0, enable_leader_lines=True)
        ld = placer.place_labels({1: host, 2: ribbon}, width=140, height=140)

        assert 1 in ld.positions
        assert 2 not in ld.positions  # positions stays strictly interior
        assert 2 not in ld.skipped_regions
        assert 2 in ld.leader_labels
        anchor, text_pt, fs = ld.leader_labels[2]
        assert ribbon.contains(anchor) or ribbon.covers(anchor)
        assert host.contains(text_pt)
        assert fs == placer.tiny_font_size

    def test_tiny_speck_and_hairline_remain_unlabeled(self):
        """Tiny specks (area=25) and ultra-thin hairlines (width<2.2) stay cleanly unlabeled."""
        speck_hole = [(40, 40), (45, 40), (45, 45), (40, 45)]
        hair_hole = [(30, 100), (100, 100), (100, 101), (30, 101)]
        host = Polygon([(0, 0), (160, 0), (160, 160), (0, 160)], [speck_hole, hair_hole])
        speck = Polygon(speck_hole)  # area=25 < 64
        hairline = Polygon(hair_hole)  # area=70 >= 64, but approx_width=1.97 < 2.2
        placer = LabelPlacer(label_mode="polylabel", numbers_density=0.0, enable_leader_lines=True)
        ld = placer.place_labels({1: host, 2: speck, 3: hairline}, width=160, height=160)

        assert 2 in ld.skipped_regions and 2 not in ld.leader_labels
        assert 3 in ld.skipped_regions and 3 not in ld.leader_labels

    def test_shared_leader_groups_nearby_same_color_regions(self):
        """Nearby same-color small regions share one leader number with multiple spokes."""
        r2 = [(40, 50), (58, 50), (58, 54), (40, 54)]  # area=72, color 0
        r3 = [(62, 74), (80, 74), (80, 78), (62, 78)]  # area=72, color 0, ~31px away
        r4 = [(40, 96), (58, 96), (58, 100), (40, 100)]  # area=72, color 1 (different color)
        host = Polygon([(0, 0), (180, 0), (180, 180), (0, 180)], [r2, r3, r4])
        regions = {1: host, 2: Polygon(r2), 3: Polygon(r3), 4: Polygon(r4)}
        colors = {1: 2, 2: 0, 3: 0, 4: 1}
        placer = LabelPlacer(label_mode="polylabel", numbers_density=0.0, enable_leader_lines=True)
        ld = placer.place_labels(regions, width=180, height=180, region_colors=colors)

        assert {2, 3, 4} <= set(ld.leader_labels)
        _, pt2, _ = ld.leader_labels[2]
        _, pt3, _ = ld.leader_labels[3]
        _, pt4, _ = ld.leader_labels[4]
        assert pt2.equals(pt3)
        assert not pt2.equals(pt4)

    def test_svg_deduplicates_shared_leader_text(self):
        """SVG emits one <line> per spoke and a single deduplicated <text> for a shared hub."""
        import numpy as np

        from pbn_node.backend.models import ColorPalette
        from pbn_node.backend.svg_generation.svg_generator import SVGGenerator

        r2 = [(40, 50), (58, 50), (58, 54), (40, 54)]
        r3 = [(62, 74), (80, 74), (80, 78), (62, 78)]
        host = Polygon([(0, 0), (180, 0), (180, 180), (0, 180)], [r2, r3])
        regions = {1: host, 2: Polygon(r2), 3: Polygon(r3)}
        colors = {1: 1, 2: 0, 3: 0}
        ld = LabelPlacer(label_mode="polylabel", numbers_density=0.0, enable_leader_lines=True).place_labels(
            regions, width=180, height=180, region_colors=colors
        )
        palette = ColorPalette(
            colors=np.zeros((2, 3), dtype=np.float32),
            hex_colors=["#ff0000", "#0000ff"],
            color_count=2,
        )
        svg = SVGGenerator().generate_svg(regions, ld, palette, region_colors=colors)
        assert svg.count("<line ") == 2
        assert svg.count('<text data-color-index="1"') == 1
