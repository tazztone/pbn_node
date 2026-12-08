import dataclasses
import logging
import time

import cv2
import numpy as np

from .backend.labeling.label_placer import LabelPlacer
from .backend.models import PerceptionInputs, ProcessingParameters, SVGResult
from .backend.palette_chart import compute_color_coverage
from .backend.preprocessing.depth import extract_depth_creases, extract_depth_edges, extract_normal_edges
from .backend.preprocessing.preprocessor import Preprocessor
from .backend.preprocessing.retinex import multiscale_retinex
from .backend.preprocessing.saliency import compute_spectral_residual_saliency
from .backend.quantization.quantizer import ColorQuantizer
from .backend.segmentation.segmenter import RegionSegmenter
from .backend.svg_generation.svg_generator import SVGGenerator
from .backend.utils.color import parse_custom_palette, prune_and_sort_palette
from .backend.utils.filters import extract_segmentation_boundaries
from .backend.vectorization.vectorizer import Vectorizer

# Configure logging
logger = logging.getLogger(__name__)


class ImageProcessor:
    """
    Main orchestrator for the complete image-to-SVG processing pipeline.
    """

    def __init__(self):
        """Initialize the image processor with all module instances."""
        self.preprocessor = Preprocessor()
        self.quantizer = ColorQuantizer()
        self.segmenter = RegionSegmenter()
        self.vectorizer = Vectorizer()
        self.svg_generator = SVGGenerator()
        self.last_barrier_map: np.ndarray | None = None
        self._last_svg_partition: tuple[dict, dict, set[tuple[float, float]]] | None = None

    @staticmethod
    def _report_progress(api, value: int, max_value: int) -> None:
        """Report progress via ComfyUI API if in an active executing context."""
        if api is None:
            return
        try:
            api.execution.set_progress(value, max_value)
        except ValueError:
            pass

    def process_array(self, image_bgr: cv2.Mat, params: ProcessingParameters, api=None) -> SVGResult:
        """
        Process image array through complete pipeline.

        Args:
            image_bgr: Input image in BGR format (numpy array)
            params: Processing parameters
            api: Optional ComfyAPISync instance for progress reporting

        Returns:
            SVGResult with generated SVG and metadata
        """
        start_time = time.perf_counter()
        self.last_barrier_map = None
        self._last_svg_partition = None
        # Local copy of params to avoid mutating original
        p = dataclasses.replace(params)

        try:
            orig_h, orig_w = image_bgr.shape[:2]
            work_bgr = image_bgr
            if p.max_processing_size > 0 and max(orig_h, orig_w) > p.max_processing_size:
                scale = p.max_processing_size / float(max(orig_h, orig_w))
                work_w = max(1, int(round(orig_w * scale)))
                work_h = max(1, int(round(orig_h * scale)))
                work_bgr = cv2.resize(image_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)

            if p.auto_saliency and (p.perception is None or p.perception.detail_mask is None):
                sal = compute_spectral_residual_saliency(work_bgr)
                if p.perception is None:
                    p = dataclasses.replace(p, perception=PerceptionInputs(detail_mask=sal))
                else:
                    p = dataclasses.replace(p, perception=dataclasses.replace(p.perception, detail_mask=sal))

            work_flatness = Preprocessor.estimate_flatness(work_bgr) if p.use_auto_albedo else None
            preprocessed = self._stage_1_preprocessing(work_bgr, p, api)
            (
                perception,
                barrier_map,
                edge_map,
                edge_strength,
                seg_mask,
                depth_map,
                depth_strength,
                detail_mask,
                detail_strength,
            ) = self._stage_2_perception(p, work_bgr.shape[:2], api)
            self.last_barrier_map = barrier_map

            input_for_quantization = preprocessed

            quantized, palette, p = self._stage_3_quantization(
                input_for_quantization, p, perception, api, work_flatness=work_flatness
            )

            guide_map = cv2.cvtColor(preprocessed, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            region_data = self._stage_4_segmentation(
                quantized,
                palette,
                edge_map,
                edge_strength,
                p,
                api,
                color_id_matrix=self.quantizer.last_color_id_matrix,
                guide_map=guide_map,
                segmentation_mask=seg_mask,
                depth_map=depth_map,
                depth_strength=depth_strength,
                detail_mask=detail_mask,
                detail_strength=detail_strength,
            )

            vec_barrier = barrier_map
            if detail_mask is not None and detail_strength > 0.0:
                detail_prot = np.clip(detail_mask * detail_strength, 0.0, 1.0)
                vec_barrier = detail_prot if vec_barrier is None else np.maximum(vec_barrier, detail_prot)

            cleaned_regions, renumbered_colors, renumbered_borders = self._stage_5_vectorization(
                region_data,
                p,
                api,
                barrier_map=vec_barrier,
                detail_mask=detail_mask,
                detail_strength=detail_strength,
            )

            return self._stage_6_finalization(
                cleaned_regions,
                renumbered_colors,
                renumbered_borders,
                quantized,
                barrier_map,
                palette,
                p,
                start_time,
                api,
            )

        except Exception as e:
            logger.error(f"Image processing failed: {str(e)}")
            raise ValueError(f"Image processing failed: {str(e)}") from e

    def _stage_1_preprocessing(self, image_bgr: cv2.Mat, p: ProcessingParameters, api=None):
        logger.info("Stage 1/6: Preprocessing image")
        self._report_progress(api, 1, 6)
        depth = p.perception.depth if p.perception is not None else None
        depth_strength = p.perception.depth_strength if p.perception is not None else 0.0
        detail_mask = p.perception.detail_mask if p.perception is not None else None
        detail_strength = p.perception.detail_strength if p.perception is not None else 0.0
        preserve_edges = (
            p.perception is not None and p.perception.lineart is not None and p.perception.lineart_strength > 0.0
        )
        return self.preprocessor.preprocess(
            image_bgr,
            use_clahe=p.use_clahe,
            depth=depth,
            depth_strength=depth_strength,
            detail_mask=detail_mask,
            detail_strength=detail_strength,
            auto_preprocess=p.auto_preprocess,
            use_bilateral=p.use_bilateral,
            preserve_edges=preserve_edges,
        )

    def _stage_2_perception(self, p: ProcessingParameters, image_shape: tuple[int, int], api=None):
        logger.info("Stage 2/6: Analyzing image perception")
        self._report_progress(api, 2, 6)
        h, w = image_shape
        perception = p.perception

        lineart_map: np.ndarray | None = None
        lineart_strength = 0.0
        seg_mask: np.ndarray | None = None
        depth_map: np.ndarray | None = None
        depth_strength = 0.0
        normals_map: np.ndarray | None = None
        normals_strength = 0.0
        detail_mask: np.ndarray | None = None
        detail_strength = 0.0

        if perception is not None:
            if perception.lineart is not None:
                lineart_map = perception.lineart
                if lineart_map.shape[:2] != (h, w):
                    lineart_map = cv2.resize(lineart_map, (w, h), interpolation=cv2.INTER_LINEAR)
                lineart_strength = perception.lineart_strength
            if perception.segmentation_mask is not None:
                seg_mask = perception.segmentation_mask
                if seg_mask.shape[:2] != (h, w):
                    seg_mask = cv2.resize(seg_mask.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)
            if perception.depth is not None and perception.depth_strength > 0.0:
                depth_map = perception.depth.astype(np.float32, copy=False)
                if depth_map.shape[:2] != (h, w):
                    depth_map = cv2.resize(depth_map, (w, h), interpolation=cv2.INTER_LINEAR)
                depth_strength = perception.depth_strength
            if perception.normals is not None and perception.normals_strength > 0.0:
                normals_map = perception.normals.astype(np.float32, copy=False)
                if normals_map.shape[:2] != (h, w):
                    normals_map = cv2.resize(normals_map, (w, h), interpolation=cv2.INTER_LINEAR)
                normals_strength = perception.normals_strength
            if perception.detail_mask is not None and perception.detail_strength > 0.0:
                detail_mask = np.clip(perception.detail_mask.astype(np.float32, copy=False), 0.0, 1.0)
                if detail_mask.shape[:2] != (h, w):
                    detail_mask = cv2.resize(detail_mask, (w, h), interpolation=cv2.INTER_LINEAR)
                detail_strength = perception.detail_strength

        barrier_map: np.ndarray | None = None
        if lineart_map is not None and lineart_strength > 0:
            barrier_map = np.clip(lineart_map.astype(np.float32) * lineart_strength, 0.0, 1.0)
        if depth_map is not None and depth_strength > 0:
            depth_edges = extract_depth_edges(depth_map) * depth_strength
            barrier_map = depth_edges if barrier_map is None else np.maximum(barrier_map, depth_edges)
        if normals_map is not None and normals_strength > 0:
            normal_edges = extract_normal_edges(normals_map) * normals_strength
            barrier_map = normal_edges if barrier_map is None else np.maximum(barrier_map, normal_edges)
        elif depth_map is not None and depth_strength > 0:
            crease_edges = extract_depth_creases(depth_map) * (0.35 * depth_strength)
            barrier_map = crease_edges if barrier_map is None else np.maximum(barrier_map, crease_edges)
        if seg_mask is not None:
            seg_edges = extract_segmentation_boundaries(seg_mask)
            barrier_map = seg_edges if barrier_map is None else np.maximum(barrier_map, seg_edges)

        has_structural = seg_mask is not None or depth_map is not None or normals_map is not None
        edge_map = barrier_map if has_structural else lineart_map
        edge_strength = max(
            lineart_strength if lineart_map is not None else 0.0,
            depth_strength if depth_map is not None else 0.0,
            normals_strength if normals_map is not None else 0.0,
            0.9 if seg_mask is not None else 0.0,
        )
        return (
            perception,
            barrier_map,
            edge_map,
            edge_strength,
            seg_mask,
            depth_map,
            depth_strength,
            detail_mask,
            detail_strength,
        )

    def _stage_3_quantization(
        self,
        input_for_quantization,
        p: ProcessingParameters,
        perception,
        api=None,
        work_flatness: float | None = None,
    ):
        logger.info("Stage 3/6: Quantizing image colors")
        self._report_progress(api, 3, 6)

        # Update quantizer state
        self.quantizer.use_palette_merge = p.use_palette_merge
        self.quantizer.ciede2000_merge_thresh = p.ciede2000_merge_thresh
        self.quantizer.use_ciede2000 = p.use_ciede2000
        self.quantizer.chroma_weight = p.chroma_weight
        self.quantizer.shadow_lift = p.shadow_lift

        # Auto-albedo: estimate albedo via MSR if enabled (skip on flat art to prevent color shift)
        if p.use_auto_albedo:
            if work_flatness is not None and work_flatness >= 0.60:
                logger.info(f"Skipping auto-albedo (MSR Retinex) on flat-art input (flatness={work_flatness:.2f})")
            else:
                logger.info("Estimating auto-albedo via MSR Retinex")
                auto_albedo = multiscale_retinex(input_for_quantization)
                if perception is None:
                    perception = PerceptionInputs(albedo=auto_albedo)
                else:
                    perception = dataclasses.replace(perception, albedo=auto_albedo)
                p = dataclasses.replace(p, perception=perception)

        if p.custom_palette.strip():
            centers_lab, hex_colors, names = parse_custom_palette(p.custom_palette)
            quantized, palette = self.quantizer.quantize_to_fixed_palette(
                input_for_quantization,
                centers_lab,
                hex_colors,
                names=names,
                max_colors=p.num_colors,
                perception=p.perception,
            )
        else:
            quantized, palette = self.quantizer.quantize(input_for_quantization, p.num_colors, perception=p.perception)
        return quantized, palette, p

    def _stage_4_segmentation(
        self,
        quantized,
        palette,
        edge_map,
        edge_strength,
        p: ProcessingParameters,
        api=None,
        color_id_matrix=None,
        guide_map=None,
        segmentation_mask=None,
        depth_map=None,
        depth_strength: float = 0.0,
        detail_mask=None,
        detail_strength: float = 0.0,
    ):
        logger.info("Stage 4/6: Segmenting regions")
        self._report_progress(api, 4, 6)

        self.segmenter.use_ciede2000 = p.use_ciede2000
        self.segmenter.use_thin_cleanup = p.use_thin_cleanup
        self.segmenter.min_region_width = p.min_region_width
        self.segmenter.edge_weight_map = edge_map
        self.segmenter.lineart_strength = edge_strength
        self.segmenter.smoothing_kernel_size = p.smoothing_kernel_size
        self.segmenter.min_region_size = p.min_region_size
        self.segmenter.max_regions = p.max_regions
        self.segmenter.guide_map = guide_map
        self.segmenter.segmentation_mask = segmentation_mask
        self.segmenter.depth_map = depth_map
        self.segmenter.depth_strength = depth_strength
        self.segmenter.detail_mask = detail_mask
        self.segmenter.detail_strength = detail_strength
        self.segmenter.contrast_merge_thresh = p.contrast_merge_thresh

        return self.segmenter.segment(quantized, palette.colors, color_id_matrix=color_id_matrix)

    def _stage_5_vectorization(
        self,
        region_data,
        p: ProcessingParameters,
        api=None,
        barrier_map=None,
        detail_mask=None,
        detail_strength: float = 0.0,
    ):
        logger.info("Stage 5/6: Vectorizing regions")
        self._report_progress(api, 5, 6)
        self.vectorizer.use_bezier_smooth = p.use_bezier_smooth
        self._last_svg_partition = None
        updated_region_colors = dict(region_data.region_colors)

        # Topology-preserving junction-pinned shared-border partition (with optional Chaikin smoothing)
        if p.use_shared_borders and region_data.shared_borders and region_data.frame_borders:
            cleaned_regions, simplified_borders = self.vectorizer.smooth_shared_partition(
                region_data,
                p.simplification,
                barrier_map=barrier_map,
                detail_mask=detail_mask,
                detail_strength=detail_strength,
                smooth=p.use_bezier_smooth,
            )
            renumbered = self._renumber_regions(cleaned_regions, updated_region_colors, simplified_borders)
            if p.use_bezier_smooth and self.vectorizer.last_svg_partition is not None:
                ctrl_regions, ctrl_borders, pinned_verts = self.vectorizer.last_svg_partition
                sorted_ids = sorted(cleaned_regions)
                svg_regions = {
                    new_id: ctrl_regions[old_id]
                    for new_id, old_id in enumerate(sorted_ids, 1)
                    if old_id in ctrl_regions
                }
                svg_borders = {
                    new_id: ctrl_borders[old_id]
                    for new_id, old_id in enumerate(sorted_ids, 1)
                    if old_id in ctrl_borders
                }
                if len(svg_regions) == len(renumbered[0]):
                    self._last_svg_partition = (svg_regions, svg_borders, pinned_verts)
            return renumbered

        vectorized_regions = self.vectorizer.vectorize(region_data, p.simplification, barrier_map=barrier_map)

        cleaned_regions = vectorized_regions

        # Simplify shared borders to align with simplified polygons (adaptively when barrier_map is present)
        simplified_borders = {}
        if region_data.shared_borders:
            bh, bw = barrier_map.shape[:2] if barrier_map is not None else (0, 0)
            for rid, borders in region_data.shared_borders.items():
                simp_list = []
                for line in borders:
                    tol = p.simplification
                    if barrier_map is not None and bh > 0 and bw > 0:
                        coords = np.asarray(line.coords, dtype=np.float32)
                        xs = np.clip(np.rint(coords[:, 0]).astype(np.intp), 0, bw - 1)
                        ys = np.clip(np.rint(coords[:, 1]).astype(np.intp), 0, bh - 1)
                        score = float(np.mean(barrier_map[ys, xs]))
                        tol = p.simplification * (1.35 - 0.85 * float(np.clip(score, 0.0, 1.0)))
                    simp_line = line.simplify(tol, preserve_topology=True)
                    if not simp_line.is_empty and len(simp_line.coords) >= 2:
                        simp_list.append(simp_line)
                    elif len(line.coords) >= 2:
                        simp_list.append(line)
                simplified_borders[rid] = simp_list

        # Renumber regions, colors, and shared borders to consecutive IDs (1, 2, 3, ...)
        return self._renumber_regions(cleaned_regions, updated_region_colors, simplified_borders)

    def _stage_6_finalization(
        self,
        cleaned_regions,
        renumbered_colors,
        renumbered_borders,
        quantized,
        lineart_map,
        palette,
        p: ProcessingParameters,
        start_time: float,
        api=None,
    ) -> SVGResult:
        logger.info("Stage 6/6: Finalizing template")
        self._report_progress(api, 6, 6)

        palette, renumbered_colors = prune_and_sort_palette(palette, renumbered_colors)

        h, w = quantized.shape[:2]
        label_placer = LabelPlacer(
            label_mode=p.label_mode,
            lineart=lineart_map,
            numbers_density=p.numbers_density,
            enable_leader_lines=p.use_leader_lines,
        )
        label_data = label_placer.place_labels(
            cleaned_regions,
            width=w,
            height=h,
            region_colors=renumbered_colors,
        )

        svg_regions = cleaned_regions
        svg_borders = renumbered_borders
        use_quad = False
        pinned_verts: set[tuple[float, float]] | None = None
        if p.use_bezier_smooth and self._last_svg_partition is not None:
            svg_regions, svg_borders, pinned_verts = self._last_svg_partition
            use_quad = True

        coverages = compute_color_coverage(cleaned_regions, renumbered_colors, palette.color_count)
        svg_content = self.svg_generator.generate_svg(
            svg_regions,
            label_data,
            palette,
            region_colors=renumbered_colors,
            shared_borders=svg_borders,
            use_shared_borders=p.use_shared_borders,
            print_mode=(p.output_mode in ("outline", "print_svg")),
            stroke_color=p.print_line_color,
            stroke_width=p.print_stroke_width,
            coverages=coverages,
            print_width_cm=p.print_width_cm,
            colored_outline_opacity=p.colored_outline_opacity,
            use_quadratic_curves=use_quad,
            pinned_vertices=pinned_verts,
        )

        processing_time = time.perf_counter() - start_time

        return SVGResult(
            svg_content=svg_content,
            color_palette=palette,
            processing_time=processing_time,
            region_count=len(cleaned_regions),
            label_count=len(label_data.positions) + len(label_data.leader_labels),
            cleaned_regions=cleaned_regions,
            label_data=label_data,
            quantized=quantized,
            region_colors=renumbered_colors,
            shared_borders=renumbered_borders,
            working_size=(w, h),
        )

    def _renumber_regions(
        self, regions: dict, region_colors: dict, shared_borders: dict | None = None
    ) -> tuple[dict, dict, dict]:
        """
        Renumber regions to have consecutive IDs starting from 1,
        preserving their color identity and shared borders.
        """
        sorted_ids = sorted(regions)
        renumbered_regions = {new_id: regions[old_id] for new_id, old_id in enumerate(sorted_ids, 1)}
        renumbered_colors = {
            new_id: region_colors[old_id] for new_id, old_id in enumerate(sorted_ids, 1) if old_id in region_colors
        }
        renumbered_borders = (
            {new_id: shared_borders[old_id] for new_id, old_id in enumerate(sorted_ids, 1) if old_id in shared_borders}
            if shared_borders is not None
            else {}
        )
        return renumbered_regions, renumbered_colors, renumbered_borders
