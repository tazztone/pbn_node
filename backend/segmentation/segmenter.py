"""
Region segmentation module implementing direct color segmentation and shared border segmentation.
"""

from collections import deque

import cv2
import networkx as nx
import numpy as np
from shapely.geometry import LineString, Polygon
from skimage.color import deltaE_ciede2000

from ..models import RegionData
from ..utils.color import cv_to_std_lab


class RegionSegmenter:
    """
    Implements region segmentation using watershed transform and the novel
    Shared Border Segmentation algorithm to eliminate gaps between regions.
    """

    def __init__(
        self,
        use_ciede2000: bool = True,
        use_thin_cleanup: bool = True,
        min_region_width: int = 5,
        edge_weight_map: np.ndarray | None = None,
        lineart_strength: float = 0.0,
        smoothing_kernel_size: int = 9,
        min_region_size: int | None = None,
    ):
        """
        Initialize segmenter with configuration options.

        Args:
            lineart_strength: How much to trust the edge map [0, 1]
        """
        self.min_distance = 10  # Minimum distance for peak detection
        self.use_ciede2000 = use_ciede2000
        self.use_thin_cleanup = use_thin_cleanup
        self.min_region_width = min_region_width
        self.edge_weight_map = edge_weight_map
        self.lineart_strength = lineart_strength
        self.smoothing_kernel_size = smoothing_kernel_size
        self.min_region_size = min_region_size

    def _thin_region_cleanup(self, mat: np.ndarray, min_width: int) -> np.ndarray:
        """
        Horizontal and vertical scanline pass to merge ribbon regions
        below min_width with their dominant neighbor.
        """
        h, w = mat.shape
        cleaned = mat.copy()
        veto_threshold = max(0.1, 0.8 - (self.lineart_strength * 0.7))

        # Horizontal scanline
        if w > 1:
            for y in range(h):
                row = cleaned[y, :]
                changes = np.flatnonzero(row[1:] != row[:-1])
                if changes.size == 0:
                    continue
                starts = np.empty(changes.size + 1, dtype=np.intp)
                ends = np.empty(changes.size + 1, dtype=np.intp)
                starts[0] = 0
                starts[1:] = changes + 1
                ends[:-1] = changes
                ends[-1] = w - 1

                for start, end in zip(starts, ends, strict=True):
                    if end - start + 1 < min_width:
                        if self.edge_weight_map is not None:
                            if np.max(self.edge_weight_map[y, start : end + 1]) > veto_threshold:
                                continue
                        if start > 0:
                            row[start : end + 1] = row[start - 1]
                        elif end < w - 1:
                            row[start : end + 1] = row[end + 1]

        # Vertical scanline
        if h > 1:
            for x in range(w):
                col = cleaned[:, x]
                changes = np.flatnonzero(col[1:] != col[:-1])
                if changes.size == 0:
                    continue
                starts = np.empty(changes.size + 1, dtype=np.intp)
                ends = np.empty(changes.size + 1, dtype=np.intp)
                starts[0] = 0
                starts[1:] = changes + 1
                ends[:-1] = changes
                ends[-1] = h - 1

                for start, end in zip(starts, ends, strict=True):
                    if end - start + 1 < min_width:
                        if self.edge_weight_map is not None:
                            if np.max(self.edge_weight_map[start : end + 1, x]) > veto_threshold:
                                continue
                        if start > 0:
                            col[start : end + 1] = col[start - 1]
                        elif end < h - 1:
                            col[start : end + 1] = col[end + 1]

        return cleaned

    def _create_color_id_matrix(self, quantized: np.ndarray, colors: np.ndarray) -> np.ndarray:
        """
        Convert quantized BGR image to color ID matrix.
        """
        h, w = quantized.shape[:2]

        # Convert quantized image to LAB for distance calculation
        quantized_lab = cv2.cvtColor(quantized, cv2.COLOR_BGR2LAB).astype(np.float32)

        # Vectorized distance calculation
        # Reshape image to (H*W, 3)
        pixels = quantized_lab.reshape(-1, 3)
        if self.use_ciede2000:
            std_pixels = cv_to_std_lab(pixels)
            std_colors = cv_to_std_lab(colors)

            # (H*W, 3) and (K, 3) -> we need dists (H*W, K)
            k_total = colors.shape[0]
            dists = np.zeros((pixels.shape[0], k_total), dtype=np.float32)

            for k in range(k_total):
                # ciede2000 takes (..., 3) arrays
                # Ensure the color array has at least 2 dimensions for correct broadcasting
                dists[:, k] = deltaE_ciede2000(std_pixels, std_colors[[k]])
        else:
            # Calculate squared Euclidean distances to each color center
            # (H*W, 1, 3) - (1, K, 3) -> (H*W, K, 3) -> sum -> (H*W, K)
            diffs = pixels[:, np.newaxis, :] - colors[np.newaxis, :, :]
            dists = np.sum(diffs**2, axis=2)

        # Find closest color ID for each pixel
        closest_ids = np.argmin(dists, axis=1) + 1  # 1-indexed

        return closest_ids.reshape(h, w).astype(np.int32)

    def _smooth_pbnify_vectorized(self, mat: np.ndarray) -> np.ndarray:
        """
        Vectorized implementation of pbnify's smooth function.
        Uses majority voting in 9x9 neighborhoods.
        """
        h, w = mat.shape
        unique_ids = np.unique(mat)

        # If only one color, no smoothing needed
        if len(unique_ids) <= 1:
            return mat

        counts = np.zeros((len(unique_ids), h, w), dtype=np.float32)

        # Use user-provided kernel size, ensure it's odd and at least 3
        k_size = max(3, self.smoothing_kernel_size | 1)
        kernel = np.ones((k_size, k_size), dtype=np.float32)

        # Build per-pixel attenuation from lineart
        # 1.0 = full vote, 0.0 = no vote (strong edge)
        attenuation = None
        if self.edge_weight_map is not None and self.lineart_strength > 0:
            attenuation = (1.0 - (self.edge_weight_map * self.lineart_strength)).astype(np.float32)

        # For each color, count its neighbors in a 9x9 window
        for i, val in enumerate(unique_ids):
            mask = (mat == val).astype(np.float32)
            if attenuation is not None:
                mask *= attenuation  # edge pixels contribute less to neighbor votes
            # Use OpenCV's filter2D for fast convolution
            counts[i] = cv2.filter2D(mask, -1, kernel, borderType=cv2.BORDER_REFLECT)

        # Get the ID with the maximum count at each pixel
        idx = np.argmax(counts, axis=0)
        smoothed = unique_ids[idx]

        # Phase 1 refinement: preserve original colors at strong edges
        # This prevents the majority vote from 'eating' thin details on lines
        if self.edge_weight_map is not None and self.lineart_strength > 0:
            # Scale threshold based on lineart_strength:
            # strength 1.0 -> threshold 0.2 (very protective)
            # strength 0.0 -> threshold 1.0 (no protection)
            threshold = 1.0 - (self.lineart_strength * 0.8)
            edge_mask = self.edge_weight_map > threshold
            smoothed[edge_mask] = mat[edge_mask]

        return smoothed

    def _get_regions_pbnify(self, mat: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
        """
        Exact implementation of pbnify's getLabelLocs logic.
        Finds connected regions and removes small ones or regions with severe convexity deficits.
        """
        mat = mat.copy()
        h, w = mat.shape
        # Scale min_region_size to image resolution: 0.002% of pixels, min 10
        if self.min_region_size is not None:
            min_region_size = self.min_region_size
        else:
            min_region_size = max(10, (h * w) // 50000)

        # Pass 1: Merge small regions in the raster matrix
        covered = np.zeros((h, w), dtype=bool)
        for y in range(h):
            for x in range(w):
                if not covered[y, x]:
                    region = self._get_region_pbnify(mat, covered, x, y, w, h)
                    if len(region["x"]) < min_region_size:
                        self._remove_region_pbnify(mat, region)

        # Pass 2: Assign unique region IDs using connectedComponents for 100% coverage
        regions_matrix = np.zeros((h, w), dtype=np.int32)
        region_colors = {}
        next_region_id = 1

        unique_colors = np.unique(mat)
        for color_id in unique_colors:
            if color_id == 0:
                continue
            mask = (mat == color_id).astype(np.uint8)
            num_labels, labels = cv2.connectedComponents(mask, connectivity=4)
            for i in range(1, num_labels):
                regions_matrix[labels == i] = next_region_id
                region_colors[next_region_id] = int(color_id) - 1
                next_region_id += 1

        return regions_matrix, region_colors

    def _get_region_pbnify(self, mat: np.ndarray, covered: np.ndarray, x: int, y: int, width: int, height: int) -> dict:
        """
        Implementation of pbnify's getRegion function.
        Uses deque-based flood fill for O(1) pops.
        """
        region = {"value": mat[y, x], "x": [], "y": []}
        value = mat[y, x]

        # Queue-based flood fill
        queue = deque([[x, y]])

        while queue:
            coord = queue.popleft()  # O(1)
            cx, cy = coord[0], coord[1]

            if not covered[cy, cx] and mat[cy, cx] == value:
                region["x"].append(cx)
                region["y"].append(cy)
                covered[cy, cx] = True  # Update the main covered array

                # Add 4-connected neighbors
                if cx > 0:
                    queue.append([cx - 1, cy])
                if cx < width - 1:
                    queue.append([cx + 1, cy])
                if cy > 0:
                    queue.append([cx, cy - 1])
                if cy < height - 1:
                    queue.append([cx, cy + 1])

        return region

    def _remove_region_pbnify(self, mat: np.ndarray, region: dict):
        """
        Implementation of pbnify's removeRegion function, enhanced with edge-awareness.
        Merges small region with the neighbor separated by the WEAKEST edge.
        """
        if not region["x"]:
            return

        x_coords = np.array(region["x"])
        y_coords = np.array(region["y"])
        region_value = region["value"]
        h, w = mat.shape

        # Find all neighbor pixels (4-connected) that are not part of this region
        neighbor_min_edge: dict[int, float] = {}
        neighbor_counts: dict[int, int] = {}

        # Check all boundary pixels of the region
        for x, y in zip(x_coords, y_coords, strict=True):
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h:
                    neighbor_val = mat[ny, nx]
                    if neighbor_val != region_value:
                        edge_val = 0.0
                        if self.edge_weight_map is not None:
                            edge_val = max(self.edge_weight_map[y, x], self.edge_weight_map[ny, nx])

                        neighbor_counts[neighbor_val] = neighbor_counts.get(neighbor_val, 0) + 1
                        if neighbor_val not in neighbor_min_edge or edge_val < neighbor_min_edge[neighbor_val]:
                            neighbor_min_edge[neighbor_val] = edge_val

        # Pick neighbor with the weakest boundary edge (breaking ties by longest shared boundary)
        if neighbor_min_edge:
            best_neighbor = min(neighbor_min_edge, key=lambda k: (neighbor_min_edge[k], -neighbor_counts[k]))
            min_edge = neighbor_min_edge[best_neighbor]

            # Hard Veto: If the weakest boundary is still a strong edge,
            # don't merge. This preserves small geometric details.
            # Scaling: higher strength makes the veto more sensitive.
            # ONLY apply veto if region is large enough to survive vectorization (> 10 px)
            if len(x_coords) > 10:
                veto_threshold = max(0.2, 0.9 - (self.lineart_strength * 0.8))
                if min_edge > veto_threshold:
                    return  # Skip merge! Preserve this small detail.

            new_value = best_neighbor
        else:
            # Fallback to original pbnify logic if no neighbors found
            new_value = region_value
            if y_coords[0] > 0:
                new_value = mat[y_coords[0] - 1, x_coords[0]]
            else:
                y = y_coords[0]
                while y < h and mat[y, x_coords[0]] == region_value:
                    y += 1
                if y < h:
                    new_value = mat[y, x_coords[0]]

        # Assign all pixels in the region to the new value
        mat[y_coords, x_coords] = new_value

    def build_adjacency_graph(self, regions: np.ndarray) -> nx.Graph:
        """
        Build adjacency graph of regions using vectorized shifts.
        """
        graph = nx.Graph()
        region_ids = np.unique(regions)
        region_ids = region_ids[region_ids > 0]
        for region_id in region_ids:
            graph.add_node(int(region_id))

        # Horizontal adjacency
        h_adj = (regions[:, :-1] != regions[:, 1:]) & (regions[:, :-1] > 0) & (regions[:, 1:] > 0)
        if np.any(h_adj):
            pairs = np.column_stack((regions[:, :-1][h_adj], regions[:, 1:][h_adj]))
            # Unique pairs to reduce graph add_edge calls
            unique_pairs = np.unique(np.sort(pairs, axis=1), axis=0)
            for u, v in unique_pairs:
                graph.add_edge(int(u), int(v))

        # Vertical adjacency
        v_adj = (regions[:-1, :] != regions[1:, :]) & (regions[:-1, :] > 0) & (regions[1:, :] > 0)
        if np.any(v_adj):
            pairs = np.column_stack((regions[:-1, :][v_adj], regions[1:, :][v_adj]))
            unique_pairs = np.unique(np.sort(pairs, axis=1), axis=0)
            for u, v in unique_pairs:
                graph.add_edge(int(u), int(v))

        return graph

    def shared_border_segmentation(self, regions: np.ndarray) -> dict[int, list[LineString]]:
        """
        Implement Shared Border Segmentation using a 4-connected pixel-corner crack graph.
        Each adjacency between two regions produces exact pixel-corner crack segments
        in doubled integer coordinates, avoiding 8-connected corner triangles.
        """
        h, w = regions.shape
        shared_borders: dict[int, list[LineString]] = {}
        region_ids = np.unique(regions)
        region_ids = region_ids[region_ids > 0]
        for region_id in region_ids:
            shared_borders[int(region_id)] = []

        # (region1, region2) -> adjacency dict in doubled integer corner coordinates
        pair_adj: dict[tuple[int, int], dict[tuple[int, int], list[tuple[int, int]]]] = {}

        def _add_crack_edge(r1: int, r2: int, u: tuple[int, int], v: tuple[int, int]) -> None:
            pair = (r1, r2) if r1 < r2 else (r2, r1)
            adj = pair_adj.get(pair)
            if adj is None:
                adj = {}
                pair_adj[pair] = adj
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)

        # Horizontal pixel adjacency: (x, y) | (x+1, y) -> vertical crack at x+0.5 from y-0.5 to y+0.5
        h_adj = (regions[:, :-1] != regions[:, 1:]) & (regions[:, :-1] > 0) & (regions[:, 1:] > 0)
        if np.any(h_adj):
            y_coords, x_coords = np.where(h_adj)
            left_ids = regions[:, :-1][h_adj]
            right_ids = regions[:, 1:][h_adj]
            for y, x, left_id, right_id in zip(y_coords, x_coords, left_ids, right_ids, strict=True):
                ix = 2 * int(x) + 1
                iy = 2 * int(y)
                _add_crack_edge(int(left_id), int(right_id), (ix, iy - 1), (ix, iy + 1))

        # Vertical pixel adjacency: (x, y) / (x, y+1) -> horizontal crack at y+0.5 from x-0.5 to x+0.5
        v_adj = (regions[:-1, :] != regions[1:, :]) & (regions[:-1, :] > 0) & (regions[1:, :] > 0)
        if np.any(v_adj):
            y_coords, x_coords = np.where(v_adj)
            top_ids = regions[:-1, :][v_adj]
            bottom_ids = regions[1:, :][v_adj]
            for y, x, top_id, bottom_id in zip(y_coords, x_coords, top_ids, bottom_ids, strict=True):
                ix = 2 * int(x)
                iy = 2 * int(y) + 1
                _add_crack_edge(int(top_id), int(bottom_id), (ix - 1, iy), (ix + 1, iy))

        max_x = float(max(0, w - 1))
        max_y = float(max(0, h - 1))

        def _to_clamped_coords(path: list[tuple[int, int]]) -> list[tuple[float, float]]:
            coords: list[tuple[float, float]] = []
            for ix, iy in path:
                pt = (
                    max(0.0, min(max_x, ix * 0.5)),
                    max(0.0, min(max_y, iy * 0.5)),
                )
                if not coords or coords[-1] != pt:
                    coords.append(pt)
            return coords

        for (region1, region2), adj in pair_adj.items():
            visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()

            def _edge_key(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
                return (a, b) if a < b else (b, a)

            def _trace_path(
                start: tuple[int, int],
                first_next: tuple[int, int],
                _adj=adj,
                _visited=visited_edges,
            ) -> list[tuple[int, int]]:
                path = [start, first_next]
                _visited.add(_edge_key(start, first_next))
                curr = first_next
                while len(_adj[curr]) == 2:
                    next_node = None
                    for nb in _adj[curr]:
                        if _edge_key(curr, nb) not in _visited:
                            next_node = nb
                            break
                    if next_node is None:
                        break
                    _visited.add(_edge_key(curr, next_node))
                    path.append(next_node)
                    curr = next_node
                return path

            # 1. Start from endpoints & junction nodes (degree != 2)
            for node, neighbors in adj.items():
                if len(neighbors) != 2:
                    for nb in neighbors:
                        if _edge_key(node, nb) not in visited_edges:
                            ordered = _trace_path(node, nb)
                            coords = _to_clamped_coords(ordered)
                            if len(coords) >= 2:
                                line = LineString(coords)
                                shared_borders[region1].append(line)
                                shared_borders[region2].append(line)

            # 2. Trace remaining pure closed loops (all nodes degree == 2)
            for node, neighbors in adj.items():
                for nb in neighbors:
                    if _edge_key(node, nb) not in visited_edges:
                        ordered = _trace_path(node, nb)
                        coords = _to_clamped_coords(ordered)
                        if len(coords) >= 2:
                            line = LineString(coords)
                            shared_borders[region1].append(line)
                            shared_borders[region2].append(line)

        return shared_borders

    def segment(self, quantized: np.ndarray, colors: np.ndarray) -> RegionData:
        """
        Complete segmentation pipeline.

        Args:
            quantized: Quantized image (BGR format)
            colors: Color centers in LAB space

        Returns:
            RegionData with segmented regions, borders, and adjacency graph
        """
        # Centralized resizing of edge weight map
        if self.edge_weight_map is not None:
            h, w = quantized.shape[:2]
            if self.edge_weight_map.shape[:2] != (h, w):
                self.edge_weight_map = cv2.resize(self.edge_weight_map, (w, h), interpolation=cv2.INTER_LINEAR)

        # High-quality PBNify-inspired segmentation
        color_id_matrix = self._create_color_id_matrix(quantized, colors)
        smoothed = self._smooth_pbnify_vectorized(color_id_matrix)
        if self.use_thin_cleanup and self.min_region_width > 1:
            smoothed = self._thin_region_cleanup(smoothed, self.min_region_width)
        segmented, initial_region_colors = self._get_regions_pbnify(smoothed)

        # Extract polygons, splitting disjoint island regions
        regions, region_colors = self._extract_polygons(segmented, initial_region_colors)

        # Rebuild final label matrix from split polygons for accurate border and adjacency scanning
        final_matrix = self._regions_to_matrix(regions, quantized.shape[:2])

        # Build adjacency graph and shared borders using the final, fully-split matrix
        adjacency_graph = self.build_adjacency_graph(final_matrix)
        shared_borders = self.shared_border_segmentation(final_matrix)

        return RegionData(
            regions=regions,
            region_colors=region_colors,
            shared_borders=shared_borders,
            adjacency_graph=adjacency_graph,
            segmented_matrix=final_matrix,
        )

    def _extract_polygons(
        self, segmented: np.ndarray, region_colors: dict[int, int]
    ) -> tuple[dict[int, Polygon], dict[int, int]]:
        """
        Extract polygons from segmented label matrix, splitting multi-contour regions (disjoint islands)
        into their own unique region IDs.
        """
        regions = {}
        updated_region_colors = dict(region_colors)
        region_ids = np.unique(segmented)
        region_ids = region_ids[region_ids > 0]

        # Use a safe counter for new island IDs to avoid collisions
        next_id = int(np.max(region_ids)) + 1 if len(region_ids) > 0 else 1

        for region_id in region_ids:
            # Create mask for this region
            mask = (segmented == region_id).astype(np.uint8) * 255

            # Find contours with 2-level hierarchy to preserve interior holes
            contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

            if contours and hierarchy is not None:
                hier = hierarchy[0]
                color_idx = updated_region_colors[region_id]

                # Collect top-level outer contours (parent == -1) along with their child holes
                outer_entries = []
                for idx, contour in enumerate(contours):
                    if hier[idx][3] != -1:
                        continue
                    if len(contour) < 3:
                        continue
                    holes = []
                    child_idx = hier[idx][2]
                    while child_idx != -1:
                        hole_contour = contours[child_idx]
                        if len(hole_contour) >= 3:
                            holes.append(hole_contour.reshape(-1, 2))
                        child_idx = hier[child_idx][0]
                    outer_entries.append((cv2.contourArea(contour), contour, holes))

                # Sort by area descending so the largest part keeps the original region_id
                outer_entries.sort(key=lambda item: item[0], reverse=True)

                assigned_primary = False
                for _area, contour, holes in outer_entries:
                    try:
                        poly = Polygon(contour.reshape(-1, 2), holes)
                        if not poly.is_valid:
                            poly = poly.buffer(0)

                        parts = [poly] if poly.geom_type == "Polygon" else list(poly.geoms)

                        for part in parts:
                            if part.geom_type == "Polygon" and part.is_valid and part.area >= 1.0:
                                if not assigned_primary:
                                    regions[region_id] = part
                                    assigned_primary = True
                                else:
                                    regions[next_id] = part
                                    updated_region_colors[next_id] = color_idx
                                    next_id += 1
                    except Exception:
                        continue
        return regions, updated_region_colors

    def _regions_to_matrix(self, regions: dict[int, Polygon], shape: tuple[int, int]) -> np.ndarray:
        """
        Rasterize final polygon dict back to an integer matrix.
        Draws largest-to-smallest so enclosed islands are never overwritten.
        """
        matrix = np.zeros(shape, dtype=np.int32)
        for region_id, polygon in sorted(regions.items(), key=lambda item: item[1].area, reverse=True):
            pts = np.array(polygon.exterior.coords, dtype=np.int32)
            cv2.fillPoly(matrix, [pts], int(region_id))
        return matrix
