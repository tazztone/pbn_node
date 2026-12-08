"""
Data models for the Paint By Number Generator.
Defines core data structures used throughout the processing pipeline.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal

import networkx as nx
import numpy as np
from shapely.geometry import LineString, Point, Polygon


@dataclass
class PerceptionInputs:
    """Container for perception-stack inputs like albedo, segmentation, and lineart."""

    albedo: np.ndarray | None = None
    segmentation_mask: np.ndarray | None = None
    lineart: np.ndarray | None = None  # [H,W] float32 [0,1] edge weight map
    lineart_strength: float = 0.7  # segmentation boundary hardness [0,1]
    depth: np.ndarray | None = None  # [H,W] float32 [0,1] depth map (bright = near)
    depth_strength: float = 0.7  # depth silhouette influence [0,1]
    normals: np.ndarray | None = None  # [H,W,3] float32 [0,1] tangent-space normal map
    normals_strength: float = 0.5  # surface normal crease influence [0,1]
    detail_mask: np.ndarray | None = None  # [H,W] float32 [0,1] spatial detail priority map
    detail_strength: float = 0.8  # spatial detail protection strength [0,1]
    background_ids: list[int] = field(default_factory=lambda: [0])
    subject_priority: float = 2.0
    edge_influence: float = 0.3  # quantizer: weight of lineart edges on albedo blend [0,1]
    material_weight: float = 0.5  # Blend factor between albedo and original photo

    def __post_init__(self):
        if not (0.0 <= self.material_weight <= 1.0):
            raise ValueError("material_weight must be between 0.0 and 1.0")
        if not (1.0 <= self.subject_priority <= 5.0):
            raise ValueError("subject_priority must be between 1.0 and 5.0")
        if not (0.0 <= self.edge_influence <= 1.0):
            raise ValueError("edge_influence must be between 0.0 and 1.0")
        if not (0.0 <= self.lineart_strength <= 1.0):
            raise ValueError("lineart_strength must be between 0.0 and 1.0")
        if not (0.0 <= self.depth_strength <= 1.0):
            raise ValueError("depth_strength must be between 0.0 and 1.0")
        if not (0.0 <= self.normals_strength <= 1.0):
            raise ValueError("normals_strength must be between 0.0 and 1.0")
        if not (0.0 <= self.detail_strength <= 1.0):
            raise ValueError("detail_strength must be between 0.0 and 1.0")


@dataclass
class ProcessingParameters:
    """Parameters for image processing."""

    num_colors: int | None = None  # None for auto-detection
    simplification: float = 1.0  # 0.5-2.0 pixel tolerance

    # Advanced parameters
    use_ciede2000: bool = True
    use_palette_merge: bool = True
    ciede2000_merge_thresh: float = 10.0
    use_thin_cleanup: bool = True
    min_region_width: int = 5
    use_shared_borders: bool = True
    label_mode: Literal["centroid", "polylabel"] = "polylabel"
    use_bezier_smooth: bool = False
    perception: PerceptionInputs | None = None
    preset: str = "balanced"
    output_mode: str = "colored"
    use_auto_albedo: bool = False
    auto_saliency: bool = False
    auto_preprocess: bool = False
    use_clahe: bool = False
    smoothing_kernel_size: int = 9
    min_region_size: int | None = None
    max_regions: int | None = None
    print_line_color: str = "#888888"
    print_stroke_width: float = 0.8
    custom_palette: str = ""
    numbers_density: float = 1.0
    max_processing_size: int = 1600
    print_width_cm: float = 0.0
    chroma_weight: float = 1.25
    shadow_lift: float = 0.25
    colored_outline_opacity: float = 0.25
    use_bilateral: bool = True
    contrast_merge_thresh: float = 0.0
    use_leader_lines: bool = True

    def __post_init__(self):
        # Validate simplification range
        if self.simplification < 0.5:
            raise ValueError("Simplification must be at least 0.5")
        if not (2.0 <= self.ciede2000_merge_thresh <= 20.0):
            raise ValueError("ciede2000_merge_thresh must be between 2.0 and 20.0")
        if not (2 <= self.min_region_width <= 20):
            raise ValueError("min_region_width must be between 2 and 20")
        if self.num_colors is not None and self.num_colors < 2:
            raise ValueError("num_colors must be at least 2 if provided")
        if self.max_regions is not None and self.max_regions < 2:
            raise ValueError("max_regions must be at least 2 if provided")
        raw_color = self.print_line_color.strip() if isinstance(self.print_line_color, str) else ""
        if raw_color and not raw_color.startswith("#"):
            raw_color = f"#{raw_color}"
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", raw_color):
            raise ValueError("print_line_color must be a valid #RRGGBB hex color")
        self.print_line_color = raw_color.lower()
        if not (0.2 <= self.print_stroke_width <= 5.0):
            raise ValueError("print_stroke_width must be between 0.2 and 5.0")
        if not (0.0 <= self.numbers_density <= 3.0):
            raise ValueError("numbers_density must be between 0.0 and 3.0")
        if self.max_processing_size != 0 and not (64 <= self.max_processing_size <= 4096):
            raise ValueError("max_processing_size must be 0 (native) or between 64 and 4096")
        if not (0.0 <= self.print_width_cm <= 200.0):
            raise ValueError("print_width_cm must be between 0.0 and 200.0")
        if not (0.5 <= self.chroma_weight <= 3.0):
            raise ValueError("chroma_weight must be between 0.5 and 3.0")
        if not (0.0 <= self.shadow_lift <= 1.0):
            raise ValueError("shadow_lift must be between 0.0 and 1.0")
        if not (0.0 <= self.colored_outline_opacity <= 1.0):
            raise ValueError("colored_outline_opacity must be between 0.0 and 1.0")
        if not (0.0 <= self.contrast_merge_thresh <= 60.0):
            raise ValueError("contrast_merge_thresh must be between 0.0 and 60.0")


@dataclass
class ColorPalette:
    """Color palette information."""

    colors: np.ndarray  # LAB color values
    hex_colors: list[str]  # Hex representation for SVG
    color_count: int
    names: list[str | None] | None = None


@dataclass
class RegionData:
    """Data about segmented regions."""

    regions: dict[int, Polygon]  # Region ID -> Polygon
    region_colors: dict[int, int] = field(default_factory=dict)  # Region ID -> Color Index (0-based)
    shared_borders: dict[int, list[LineString]] = field(default_factory=dict)  # Shared border segments
    frame_borders: dict[int, list[LineString]] = field(default_factory=dict)  # Outer image-frame border segments
    adjacency_graph: nx.Graph = field(default_factory=nx.Graph)  # Region adjacency
    segmented_matrix: np.ndarray | None = None  # [H, W] int32 region ID map


@dataclass
class LabelData:
    """Data about label placement."""

    positions: dict[int, Point]  # Region ID -> Primary label position
    font_sizes: dict[int, int]  # Region ID -> Primary font size
    skipped_regions: set[int]  # Regions too small for labels
    extra_labels: dict[int, list[tuple[Point, int]]] = field(default_factory=dict)
    leader_labels: dict[int, tuple[Point, Point, int]] = field(default_factory=dict)

    def iter_all_labels(self) -> Iterator[tuple[int, Point, int]]:
        """Yield (region_id, point, font_size) for every primary and secondary label."""
        for region_id, position in self.positions.items():
            if region_id in self.font_sizes:
                yield (region_id, position, self.font_sizes[region_id])
            for extra_pt, extra_fs in self.extra_labels.get(region_id, ()):
                yield (region_id, extra_pt, extra_fs)

    def iter_leader_labels(self) -> Iterator[tuple[int, Point, Point, int]]:
        """Yield (region_id, anchor_point, text_point, font_size) for leader/callout labels."""
        for region_id, (anchor_pt, text_pt, font_size) in self.leader_labels.items():
            yield (region_id, anchor_pt, text_pt, font_size)


@dataclass
class SVGResult:
    """Final SVG generation result."""

    svg_content: str
    color_palette: ColorPalette
    processing_time: float
    region_count: int
    label_count: int
    cleaned_regions: dict
    label_data: LabelData
    quantized: np.ndarray
    region_colors: dict[int, int] = field(default_factory=dict)
    shared_borders: dict[int, list[LineString]] = field(default_factory=dict)
    working_size: tuple[int, int] | None = None


@dataclass
class PBNFrameData:
    """Per-frame evaluation bundle emitted by PaintByNumberNode inside PBN_DATA."""

    result: SVGResult
    params: ProcessingParameters
    source_thumb_bgr: np.ndarray | None = None
    input_flatness: float | None = None
    barrier_map: np.ndarray | None = None
    prior_warnings: list[str] = field(default_factory=list)


@dataclass
class PBNBatchData:
    """Batch container passed across the PBN_DATA ComfyUI socket."""

    frames: list[PBNFrameData]
