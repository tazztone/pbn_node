import numpy as np
import pytest
from shapely.geometry import Polygon

from pbn_node.backend.models import RegionData
from pbn_node.backend.vectorization.vectorizer import Vectorizer


@pytest.mark.unit
class TestVectorizer:
    def test_find_contours_simple_rectangle(self):
        vectorizer = Vectorizer()
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:80, 20:80] = 255
        contours = vectorizer.find_contours(mask)

        assert len(contours) == 1
        assert isinstance(contours[0], np.ndarray)
        # cv2.findContours on a rectangle with CHAIN_APPROX_SIMPLE yields 4 points
        assert len(contours[0]) == 4

    def test_find_contours_empty(self):
        vectorizer = Vectorizer()
        mask = np.zeros((100, 100), dtype=np.uint8)
        contours = vectorizer.find_contours(mask)
        assert len(contours) == 0

    def test_visvalingam_whyatt_no_simplification(self):
        vectorizer = Vectorizer()
        # A simple 4-point square
        contour = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.int32)
        simplified = vectorizer.visvalingam_whyatt(contour, tolerance=0.1)
        assert len(simplified) == 4
        assert np.array_equal(simplified, contour)

    def test_visvalingam_whyatt_simplification(self):
        vectorizer = Vectorizer()
        # A square with an extra nearly collinear point at (5, 1)
        contour = np.array([[0, 0], [5, 1], [10, 0], [10, 10], [0, 10]], dtype=np.int32)
        # The area of the triangle formed by (0,0), (5,1), (10,0) is 0.5 * 10 * 1 = 5.
        # With tolerance = 6.0, the point at (5, 1) should be removed.
        simplified = vectorizer.visvalingam_whyatt(contour, tolerance=6.0)
        assert len(simplified) == 4

    def test_visvalingam_whyatt_preserves_shape(self):
        vectorizer = Vectorizer()
        contour = np.array([[[0, 0]], [[5, 1]], [[10, 0]], [[10, 10]], [[0, 10]]], dtype=np.int32)
        simplified = vectorizer.visvalingam_whyatt(contour, tolerance=6.0)
        assert len(simplified.shape) == 3
        assert simplified.shape[1] == 1
        assert simplified.shape[2] == 2
        assert len(simplified) == 4

    def test_visvalingam_whyatt_fewer_than_3_points(self):
        vectorizer = Vectorizer()
        contour = np.array([[0, 0], [10, 0]], dtype=np.int32)
        simplified = vectorizer.visvalingam_whyatt(contour, tolerance=10.0)
        assert np.array_equal(simplified, contour)

    def test_calculate_total_area(self):
        vectorizer = Vectorizer()
        regions = {
            1: Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),  # Area 100
            2: Polygon([(0, 0), (5, 0), (5, 5), (0, 5)]),  # Area 25
        }
        total_area = vectorizer.calculate_total_area(regions)
        assert total_area == 125.0

    def test_calculate_total_area_empty(self):
        vectorizer = Vectorizer()
        regions: dict[int, Polygon] = {}
        total_area = vectorizer.calculate_total_area(regions)
        assert total_area == 0.0

    def test_vectorize(self):
        vectorizer = Vectorizer(use_bezier_smooth=False)
        poly = Polygon([(0, 50), (25, 100), (75, 100), (100, 50), (75, 0), (25, 0)])
        region_data = RegionData(regions={1: poly})

        simplified = vectorizer.vectorize(region_data, simplification=0.01)

        assert 1 in simplified
        assert simplified[1].is_valid
        assert simplified[1].area == pytest.approx(poly.area, rel=0.05)

    def test_vectorize_negative_simplification(self):
        vectorizer = Vectorizer()
        region_data = RegionData(regions={})
        with pytest.raises(ValueError, match="Simplification must be at least 0.0"):
            vectorizer.vectorize(region_data, simplification=-1.0)

    def test_apply_bezier_smoothing_fewer_than_4_points(self):
        vectorizer = Vectorizer(use_bezier_smooth=True)
        coords = np.array([[0, 0], [10, 0], [10, 10]])
        smoothed = vectorizer._apply_bezier_smoothing(coords)
        assert np.array_equal(smoothed, coords)

    def test_apply_bezier_smoothing_4_points(self):
        vectorizer = Vectorizer(use_bezier_smooth=True)
        coords = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
        smoothed = vectorizer._apply_bezier_smoothing(coords, num_points_per_curve=5)
        assert len(smoothed) > 4
        assert np.allclose(smoothed[0], smoothed[-1])
        poly = Polygon(smoothed)
        assert poly.is_valid
        assert poly.area > 0
