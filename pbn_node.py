import concurrent.futures
import dataclasses
import hashlib
import logging
import os
from typing import Any

import cv2
import folder_paths
import numpy as np
import torch
from comfy_api.latest import ComfyAPISync, io

from .backend.models import PBNBatchData, PBNFrameData, PerceptionInputs, ProcessingParameters
from .backend.palette_chart import compute_color_coverage, render_palette_chart
from .backend.preprocessing.preprocessor import Preprocessor
from .pbn_pipeline import ImageProcessor
from .pbn_renderer import PBNRenderer

PBNData = io.Custom("PBN_DATA")

# Configure logging
logger = logging.getLogger(__name__)

# Preset configuration table
PRESETS: dict[str, dict[str, Any]] = {
    "fast": {
        "use_ciede2000": False,
        "use_palette_merge": True,
        "ciede2000_merge_thresh": 10.0,
        "use_thin_cleanup": False,
        "min_region_width": 5,
        "use_shared_borders": False,
        "label_mode": "centroid",
        "use_bezier_smooth": False,
        "use_auto_albedo": False,
        "auto_preprocess": False,
        "auto_saliency": False,
        "smoothing_kernel_size": 9,
        "use_bilateral": True,
        "contrast_merge_thresh": 0.0,
        "shadow_lift": 0.25,
    },
    "balanced": {
        "use_ciede2000": True,
        "use_palette_merge": True,
        "ciede2000_merge_thresh": 10.0,
        "use_thin_cleanup": True,
        "min_region_width": 5,
        "use_shared_borders": True,
        "label_mode": "polylabel",
        "use_bezier_smooth": True,
        "use_auto_albedo": False,
        "auto_preprocess": True,
        "auto_saliency": False,
        "smoothing_kernel_size": 9,
        "use_bilateral": True,
        "contrast_merge_thresh": 32.0,
        "shadow_lift": 0.25,
    },
    "portrait": {
        "use_ciede2000": True,
        "use_palette_merge": True,
        "ciede2000_merge_thresh": 7.0,
        "use_thin_cleanup": True,
        "min_region_width": 4,
        "use_shared_borders": True,
        "label_mode": "polylabel",
        "use_bezier_smooth": True,
        "use_auto_albedo": True,
        "auto_preprocess": True,
        "auto_saliency": True,
        "smoothing_kernel_size": 7,
        "use_bilateral": True,
        "contrast_merge_thresh": 30.0,
        "shadow_lift": 0.25,
    },
    "flat_art": {
        "use_ciede2000": True,
        "use_palette_merge": True,
        "ciede2000_merge_thresh": 5.0,
        "use_thin_cleanup": False,
        "min_region_width": 3,
        "use_shared_borders": True,
        "label_mode": "polylabel",
        "use_bezier_smooth": True,
        "use_auto_albedo": False,
        "auto_preprocess": False,
        "auto_saliency": False,
        "smoothing_kernel_size": 1,
        "use_bilateral": False,
        "contrast_merge_thresh": 36.0,
        "shadow_lift": 0.25,
    },
    "landscape": {
        "use_ciede2000": True,
        "use_palette_merge": True,
        "ciede2000_merge_thresh": 11.0,
        "use_thin_cleanup": True,
        "min_region_width": 6,
        "use_shared_borders": True,
        "label_mode": "polylabel",
        "use_bezier_smooth": True,
        "use_auto_albedo": False,
        "auto_preprocess": True,
        "auto_saliency": False,
        "smoothing_kernel_size": 11,
        "use_bilateral": True,
        "contrast_merge_thresh": 0.0,
        "shadow_lift": 0.25,
    },
}


class PaintByNumberNode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PaintByNumberNode",
            display_name="Paint By Number",
            category="image/process",
            description="Transforms an image into a paint-by-number template.",
            is_output_node=True,
            inputs=cls._get_inputs(),
            outputs=cls._get_outputs(),
        )

    @classmethod
    def _get_inputs(cls):
        return [
            io.Image.Input(
                "image",
                tooltip="The source image to transform. Supports batch processing.",
            ),
            io.Image.Input(
                "segmentation",
                optional=True,
                tooltip=(
                    "Optional segmentation map (e.g., from SAM or Mask2Former). This tells the "
                    "node where objects start/end, preventing 'color bleeding' and helping to "
                    "protect important details like faces or hands."
                ),
            ),
            io.Image.Input(
                "lineart",
                optional=True,
                tooltip=(
                    "Optional edge map (e.g., from HED, SoftEdge, or Canny preprocessors). "
                    "This tells the node where strong visual boundaries are, preventing "
                    "color regions from bleeding across lines. Any single-channel edge "
                    "map works — wire any 'comfyui_controlnet_aux' preprocessor here."
                ),
            ),
            io.Float.Input(
                "lineart_strength",
                default=0.7,
                min=0.0,
                max=1.0,
                step=0.05,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) How strongly the lineart edges influence region boundaries. "
                    "Higher values create sharper boundaries at edges but may fragment regions."
                ),
            ),
            io.Boolean.Input(
                "invert_lineart",
                default=False,
                optional=True,
                advanced=True,
                tooltip="(Advanced) Invert lineart edge map (enable for black lines on white background).",
            ),
            io.Image.Input(
                "depth",
                optional=True,
                tooltip=(
                    "Optional depth map (e.g., DepthAnything V2, Marigold). Bright = near, dark = far. "
                    "Enforces crisp, texture-free object silhouettes."
                ),
            ),
            io.Float.Input(
                "depth_strength",
                default=0.7,
                min=0.0,
                max=1.0,
                step=0.05,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) How strongly depth silhouettes guide preprocessing, region boundaries, "
                    "and outline preservation."
                ),
            ),
            io.Boolean.Input(
                "invert_depth",
                default=False,
                optional=True,
                advanced=True,
                tooltip="(Advanced) Invert depth map (enable if near objects are dark instead of bright).",
            ),
            io.Image.Input(
                "normals",
                optional=True,
                tooltip=(
                    "Optional surface normal map (e.g., DSINE, BAE, Marigold Normals). "
                    "Preserves geometric creases like folds and architectural corners where depth is continuous."
                ),
            ),
            io.Float.Input(
                "normals_strength",
                default=0.5,
                min=0.0,
                max=1.0,
                step=0.05,
                optional=True,
                advanced=True,
                tooltip="(Advanced) How strongly surface normal creases preserve outlines.",
            ),
            io.Mask.Input(
                "detail_mask",
                optional=True,
                tooltip=(
                    "Optional spatial importance mask (e.g. from FaceDetailer, SAM2, or hand detector). "
                    "White areas preserve fine details (eyes, lips, fingers); black areas simplify aggressively."
                ),
            ),
            io.Float.Input(
                "detail_strength",
                default=0.8,
                min=0.0,
                max=1.0,
                step=0.05,
                optional=True,
                advanced=True,
                tooltip="(Advanced) How strongly detail_mask (or auto_saliency) protects fine features.",
            ),
            io.Boolean.Input(
                "auto_saliency",
                default=False,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) Automatically estimate focal importance via fast Spectral Residual saliency "
                    "when no detail_mask is wired."
                ),
            ),
            io.Int.Input(
                "num_colors",
                default=24,
                min=0,
                max=48,
                tooltip=(
                    "How many unique paint pots you want. Use 0 for 'Auto' mode. "
                    "Beginners should start with 8-12 colors. High-detail projects "
                    "use 24-30."
                ),
            ),
            io.Float.Input(
                "simplification",
                default=1.0,
                min=0.5,
                max=2.0,
                step=0.1,
                display_mode=io.NumberDisplay.slider,
                tooltip=(
                    "Controls how 'wiggly' the lines are. Higher values (1.5+) make it "
                    "easier to paint but lose detail. Lower values (0.5-0.8) keep the "
                    "photo's shapes more accurately but are much harder to paint."
                ),
            ),
            io.Combo.Input(
                "output_mode",
                options=["colored", "outline", "quantized", "print_svg"],
                default="colored",
                tooltip=(
                    "'colored': Template with colors and labels; 'outline': Line-art for "
                    "printing; 'quantized': Posterized test image; 'print_svg': "
                    "High-quality vector file for large printing."
                ),
            ),
            io.Combo.Input(
                "segmentation_format",
                options=["auto", "grayscale", "rgb_packed"],
                default="auto",
                tooltip=(
                    "How to interpret the segmentation map. 'auto' tries to detect. "
                    "'grayscale': single-channel 0–N class labels (SAM, Sapiens). "
                    "'rgb_packed': RGB image where each unique color = one class."
                ),
            ),
            io.Combo.Input(
                "preset",
                options=["fast", "balanced", "portrait", "flat_art", "landscape", "custom"],
                default="balanced",
                tooltip=(
                    "Input-type presets: 'balanced' (general photos), 'portrait' (faces/people with shadow "
                    "removal & saliency), 'flat_art' (AI gouache/cel-shaded/vector illustrations), "
                    "'landscape' (nature/architecture with broader shapes), 'fast' (quick preview), "
                    "'custom' (manual advanced sliders)."
                ),
            ),
            io.Boolean.Input(
                "use_ciede2000",
                default=True,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) Uses the industry-standard CIEDE2000 formula which matches "
                    "colors how human eyes see them (best for skin tones) rather than "
                    "simple math."
                ),
            ),
            io.Boolean.Input(
                "use_palette_merge",
                default=True,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) Automatically combines very similar colors (e.g., two "
                    "slightly different greys) into one to optimize your paint kit."
                ),
            ),
            io.Float.Input(
                "ciede2000_merge_thresh",
                default=10.0,
                min=2.0,
                max=20.0,
                step=0.5,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) How aggressive to be when merging similar colors. Higher "
                    "values result in a smaller, more condensed palette. Default 10.0."
                ),
            ),
            io.Boolean.Input(
                "use_thin_cleanup",
                default=True,
                optional=True,
                advanced=True,
                tooltip="(Advanced) Removes very thin regions that are difficult to paint.",
            ),
            io.Int.Input(
                "min_region_width",
                default=5,
                min=2,
                max=20,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) Minimum pixel size for a region. Smaller bits will be "
                    "merged into neighbors to prevent 'confetti' noise in your template."
                ),
            ),
            io.Boolean.Input(
                "use_shared_borders",
                default=True,
                optional=True,
                advanced=True,
                tooltip=("(Advanced) Uses shared paths in SVG to prevent 'white gaps' between regions when rendering."),
            ),
            io.Combo.Input(
                "label_mode",
                options=["centroid", "polylabel"],
                default="polylabel",
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) 'polylabel' ensures numbers are placed in the widest part "
                    "of complex shapes; 'centroid' uses the exact mathematical center."
                ),
            ),
            io.Boolean.Input(
                "use_bezier_smooth",
                default=False,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) Converts jagged pixel edges into smooth, flowing curves. "
                    "Gives the template a professional, hand-drawn look."
                ),
            ),
            io.Float.Input(
                "subject_priority",
                default=2.0,
                min=1.0,
                max=5.0,
                step=0.1,
                optional=True,
                advanced=True,
                tooltip="(Advanced) Weighting multiplier for the protected subject regions.",
            ),
            io.Float.Input(
                "material_weight",
                default=0.5,
                min=0.0,
                max=1.0,
                step=0.1,
                optional=True,
                advanced=True,
                tooltip=("1.0 uses pure albedo (flattest look); 0.5 blends them for balance."),
            ),
            io.Float.Input(
                "edge_influence",
                default=0.3,
                min=0.0,
                max=1.0,
                step=0.05,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) Weight of lineart edges on color quantization. High values "
                    "ensure color boundaries strictly follow edges."
                ),
            ),
            io.Boolean.Input(
                "use_auto_albedo",
                default=False,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) Automatically estimates shadow-free colors using Retinex. "
                    "Useful for portraits with harsh lighting. Only activates when no "
                    "external Albedo map is wired."
                ),
            ),
            io.Boolean.Input(
                "auto_preprocess",
                default=False,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) Automatically adapt bilateral blur strength to input flatness "
                    "(lighter blur on flat gouache/illustrations, full denoising on photos)."
                ),
            ),
            io.Int.Input(
                "smoothing_kernel_size",
                default=9,
                min=1,
                max=21,
                step=2,
                optional=True,
                advanced=True,
                tooltip="(Advanced) Size of the majority smoothing kernel (odd; 1 = off / bypass).",
            ),
            io.Int.Input(
                "min_region_size",
                default=0,
                min=0,
                max=5000,
                step=10,
                optional=True,
                advanced=True,
                tooltip="(Advanced) Minimum region area in pixels. 0 = auto-scaled to image resolution.",
            ),
            io.Int.Input(
                "max_regions",
                default=0,
                min=0,
                max=5000,
                step=25,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) Optional maximum region count target (0 = unlimited). "
                    "Merges cheapest low-importance regions first."
                ),
            ),
            io.String.Input(
                "print_line_color",
                default="#888888",
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) Hex color for outlines and numbers in outline/print_svg modes "
                    "(light gray like #888888 lets pale paint cover lines easily)."
                ),
            ),
            io.Float.Input(
                "print_stroke_width",
                default=0.8,
                min=0.2,
                max=5.0,
                step=0.1,
                optional=True,
                advanced=True,
                tooltip="(Advanced) Line width for outlines in outline/print_svg modes.",
            ),
            io.String.Input(
                "custom_palette",
                default="",
                multiline=True,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) Snap colors to a fixed physical paint set via CIEDE2000. "
                    "Supports presets ('acrylic_12', 'acrylic_24'), JSON, or lines like '#C8102E, Cadmium Red'. "
                    "Leave empty for automatic K-means."
                ),
            ),
            io.Float.Input(
                "numbers_density",
                default=1.0,
                min=0.0,
                max=3.0,
                step=0.25,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) Controls repeated number labels inside large/winding regions. "
                    "0 = max 1 label per region; 1.0 = balanced; higher = denser."
                ),
            ),
            io.Int.Input(
                "max_processing_size",
                default=1600,
                min=0,
                max=4096,
                step=64,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) Normalize internal processing long edge to this pixel limit "
                    "(0 = native resolution). Keeps 1K and 4K results consistent and fast while "
                    "still vector-rendering raster outputs at full input resolution."
                ),
            ),
            io.Float.Input(
                "print_width_cm",
                default=0.0,
                min=0.0,
                max=200.0,
                step=1.0,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) Optional physical print width in cm for the SVG document "
                    "(0 = pixel units). Emits exact mm width/height while preserving pixel viewBox."
                ),
            ),
            io.Float.Input(
                "chroma_weight",
                default=1.25,
                min=0.5,
                max=3.0,
                step=0.05,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) Emphasizes chromatic a*/b* channels during CIELAB K-means so small "
                    "saturated accents keep dedicated palette slots instead of averaging into neutrals."
                ),
            ),
            io.Float.Input(
                "shadow_lift",
                default=0.25,
                min=0.0,
                max=1.0,
                step=0.05,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) Non-destructive shadow toe-lift during clustering only, separating "
                    "distinct dark tones while keeping final paint colors faithful."
                ),
            ),
            io.Float.Input(
                "colored_outline_opacity",
                default=0.25,
                min=0.0,
                max=1.0,
                step=0.05,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) Opacity of faint region boundaries in colored mode (0 = off). "
                    "Helps verify adjacent similar colors stay distinct; COLORED_PREVIEW stays clean."
                ),
            ),
            io.Boolean.Input(
                "use_bilateral",
                default=True,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) Apply edge-preserving bilateral blur in Stage 1. "
                    "Disable for crisp pre-stylized/cel-shaded inputs."
                ),
            ),
            io.Float.Input(
                "contrast_merge_thresh",
                default=0.0,
                min=0.0,
                max=60.0,
                step=1.0,
                optional=True,
                advanced=True,
                tooltip=(
                    "(Advanced) CIELAB Delta-E gate protecting small high-contrast details "
                    "(e.g. eyes, eyebrows, hair highlights) from blind area/width merging "
                    "(0 = off; 25-36 recommended for flat art/portraits)."
                ),
            ),
            io.Boolean.Input(
                "use_leader_lines",
                default=True,
                optional=True,
                advanced=True,
                tooltip=(
                    "Place shared/callout leader lines for medium-small regions that cannot fit an interior number. "
                    "Tiny specks and thin hairlines remain cleanly unlabeled."
                ),
            ),
        ]

    @classmethod
    def _get_outputs(cls):
        return [
            io.Image.Output(
                "IMAGE",
                tooltip=("The rendered template (colored, outline, or quantized) as a pixel image."),
            ),
            io.String.Output(
                "SVG",
                display_name="SVG Content",
                tooltip=(
                    "High-quality vector SVG file, ideal for large-format printing or professional vector editing."
                ),
            ),
            io.Int.Output(
                "COLOR_COUNT",
                display_name="Color Count",
                tooltip="The total number of unique paint colors required for this template.",
            ),
            io.Image.Output(
                "PALETTE_CHART",
                display_name="Palette Chart",
                tooltip="Printable numbered paint swatch key with hex and RGB codes.",
            ),
            io.Image.Output(
                "COLORED_PREVIEW",
                display_name="Colored Preview",
                tooltip="Clean colored rendering of final PBN regions without numbers, for visual quality inspection.",
            ),
            PBNData.Output(
                "PBN_DATA",
                display_name="PBN Data",
                tooltip="Structured PBN result bundle for Paint By Number Eval node.",
            ),
        ]

    @classmethod
    def execute(
        cls,
        image,
        num_colors=24,
        simplification=1.0,
        output_mode="colored",
        preset="balanced",
        segmentation=None,
        lineart=None,
        lineart_strength=0.7,
        invert_lineart=False,
        depth=None,
        depth_strength=0.7,
        invert_depth=False,
        normals=None,
        normals_strength=0.5,
        detail_mask=None,
        detail_strength=0.8,
        auto_saliency=False,
        segmentation_format="auto",
        use_ciede2000=True,
        use_palette_merge=True,
        ciede2000_merge_thresh=10.0,
        use_thin_cleanup=True,
        min_region_width=5,
        use_shared_borders=True,
        label_mode="polylabel",
        use_bezier_smooth=False,
        subject_priority=2.0,
        material_weight=0.5,
        edge_influence=0.3,
        use_auto_albedo=False,
        auto_preprocess=False,
        smoothing_kernel_size=9,
        min_region_size=0,
        max_regions=0,
        print_line_color="#888888",
        print_stroke_width=0.8,
        custom_palette="",
        numbers_density=1.0,
        max_processing_size=1600,
        print_width_cm=0.0,
        chroma_weight=1.25,
        shadow_lift=0.25,
        colored_outline_opacity=0.25,
        use_bilateral=True,
        contrast_merge_thresh=0.0,
        use_leader_lines=True,
    ):
        # 1. Build ProcessingParameters directly from declared args
        proc_params = ProcessingParameters(
            num_colors=num_colors if num_colors > 0 else None,
            simplification=simplification,
            use_ciede2000=use_ciede2000,
            use_palette_merge=use_palette_merge,
            ciede2000_merge_thresh=ciede2000_merge_thresh,
            use_thin_cleanup=use_thin_cleanup,
            min_region_width=min_region_width,
            use_shared_borders=use_shared_borders,
            label_mode=label_mode,
            use_bezier_smooth=use_bezier_smooth,
            preset=preset,
            output_mode=output_mode,
            use_auto_albedo=use_auto_albedo,
            auto_saliency=auto_saliency,
            auto_preprocess=auto_preprocess,
            smoothing_kernel_size=smoothing_kernel_size,
            min_region_size=min_region_size if min_region_size > 0 else None,
            max_regions=max_regions if max_regions > 0 else None,
            print_line_color=print_line_color,
            print_stroke_width=print_stroke_width,
            custom_palette=custom_palette,
            numbers_density=numbers_density,
            max_processing_size=max_processing_size,
            print_width_cm=print_width_cm,
            chroma_weight=chroma_weight,
            shadow_lift=shadow_lift,
            colored_outline_opacity=colored_outline_opacity,
            use_bilateral=use_bilateral,
            contrast_merge_thresh=contrast_merge_thresh,
            use_leader_lines=use_leader_lines,
        )

        # 2. Apply preset overrides via dataclasses.replace
        proc_params = cls._apply_preset(proc_params, preset)

        # 3. Setup batch processing
        batch_size = image.shape[0]
        result_images = []
        svg_contents = []
        color_counts = []
        palette_charts = []
        colored_previews = []
        palette_payloads = []
        frame_datas: list[PBNFrameData] = []

        api = ComfyAPISync()
        processor = ImageProcessor()
        renderer = PBNRenderer()

        # 4. Batch loop
        for i in range(batch_size):
            if batch_size > 1:
                logger.info(f"Processing image {i + 1}/{batch_size}")

            # Slice the batch tensors to the i-th frame with safe broadcasting
            img_i = image[i]
            lineart_i = (
                lineart[min(i, lineart.shape[0] - 1) : min(i, lineart.shape[0] - 1) + 1]
                if lineart is not None
                else None
            )
            seg_i = (
                segmentation[min(i, segmentation.shape[0] - 1) : min(i, segmentation.shape[0] - 1) + 1]
                if segmentation is not None
                else None
            )
            depth_i = depth[min(i, depth.shape[0] - 1) : min(i, depth.shape[0] - 1) + 1] if depth is not None else None
            normals_i = (
                normals[min(i, normals.shape[0] - 1) : min(i, normals.shape[0] - 1) + 1]
                if normals is not None
                else None
            )
            if detail_mask is not None:
                dm_b = detail_mask.unsqueeze(0) if detail_mask.ndim == 2 else detail_mask
                detail_i = dm_b[min(i, dm_b.shape[0] - 1) : min(i, dm_b.shape[0] - 1) + 1]
            else:
                detail_i = None

            result_tensor, svg_content, color_count, chart_tensor, preview_tensor, palette_entries, frame_data = (
                cls._execute_single(
                    img_i,
                    lineart_i,
                    seg_i,
                    processor,
                    renderer,
                    api,
                    proc_params,
                    lineart_strength=lineart_strength,
                    subject_priority=subject_priority,
                    material_weight=material_weight,
                    edge_influence=edge_influence,
                    segmentation_format=segmentation_format,
                    invert_lineart=invert_lineart,
                    depth_t=depth_i,
                    depth_strength=depth_strength,
                    invert_depth=invert_depth,
                    normals_t=normals_i,
                    normals_strength=normals_strength,
                    detail_t=detail_i,
                    detail_strength=detail_strength,
                )
            )

            result_images.append(result_tensor)
            svg_contents.append(svg_content)
            color_counts.append(color_count)
            palette_charts.append(chart_tensor)
            colored_previews.append(preview_tensor)
            palette_payloads.append(palette_entries)
            frame_datas.append(frame_data)

        # 5. Finalize outputs
        final_image = torch.stack(result_images, dim=0)
        final_colored_preview = torch.stack(colored_previews, dim=0)
        # Pad palette charts vertically to max height across batch so torch.stack always succeeds
        max_chart_h = max(c.shape[0] for c in palette_charts)
        padded_charts = []
        for chart in palette_charts:
            if chart.shape[0] < max_chart_h:
                pad = torch.ones((max_chart_h - chart.shape[0], chart.shape[1], chart.shape[2]), dtype=chart.dtype)
                chart = torch.cat([chart, pad], dim=0)
            padded_charts.append(chart)
        final_palette_chart = torch.stack(padded_charts, dim=0)

        svg_results = cls._save_svg_batch(svg_contents)

        ui_output = {
            "pbn_svg": svg_results,
            "pbn_palette": palette_payloads,
        }

        # Non-list outputs must match declared STRING / INT types in ComfyUI
        out_svg = svg_contents[0]
        out_colors = color_counts[0]
        pbn_batch_data = PBNBatchData(frames=frame_datas)

        return io.NodeOutput(
            final_image,
            out_svg,
            out_colors,
            final_palette_chart,
            final_colored_preview,
            pbn_batch_data,
            ui=ui_output,
        )

    @classmethod
    def _execute_single(
        cls,
        img_tensor,
        lineart_t,
        seg_t,
        processor,
        renderer,
        api,
        proc_params,
        lineart_strength,
        subject_priority,
        material_weight,
        edge_influence,
        segmentation_format,
        invert_lineart,
        depth_t=None,
        depth_strength=0.7,
        invert_depth=False,
        normals_t=None,
        normals_strength=0.5,
        detail_t=None,
        detail_strength=0.8,
    ):
        """Processes a single image frame."""
        h, w, _ = img_tensor.shape

        # Validate perception priors (guards against bypassed preprocessors or inverted lineart)
        prior_warnings: list[str] = []
        lineart_t, lineart_warn = cls._validate_lineart_tensor(img_tensor, lineart_t, invert_lineart)
        if lineart_warn is not None:
            logger.warning(lineart_warn)
            prior_warnings.append(lineart_warn)
        depth_t, depth_warn = cls._validate_passthrough_prior(img_tensor, depth_t, "depth")
        if depth_warn is not None:
            logger.warning(depth_warn)
            prior_warnings.append(depth_warn)
        normals_t, normals_warn = cls._validate_passthrough_prior(img_tensor, normals_t, "normals")
        if normals_warn is not None:
            logger.warning(normals_warn)
            prior_warnings.append(normals_warn)

        # Decode per-frame perception inputs
        perception_i = cls._prepare_perception_inputs_for_frame(
            lineart_t,
            seg_t,
            lineart_strength=lineart_strength,
            subject_priority=subject_priority,
            material_weight=material_weight,
            edge_influence=edge_influence,
            segmentation_format=segmentation_format,
            invert_lineart=invert_lineart,
            use_auto_albedo=proc_params.use_auto_albedo,
            depth_t=depth_t,
            depth_strength=depth_strength,
            invert_depth=invert_depth,
            normals_t=normals_t,
            normals_strength=normals_strength,
            detail_t=detail_t,
            detail_strength=detail_strength,
        )

        # Build per-frame params with frame-specific perception
        proc_params_i = dataclasses.replace(proc_params, perception=perception_i)

        # Convert to OpenCV BGR
        img_bgr = cls._torch_to_bgr(img_tensor)
        if img_bgr is None:
            raise ValueError("Input image tensor could not be decoded to BGR")

        # Process
        result = processor.process_array(img_bgr, proc_params_i, api=api)

        # Render keyed exactly on the frame-specific output_mode
        work_w, work_h = result.working_size if result.working_size is not None else (None, None)
        output_mode_resolved = proc_params_i.output_mode
        if output_mode_resolved == "quantized":
            if result.quantized.shape[:2] != (h, w):
                result_bgr = cv2.resize(result.quantized, (w, h), interpolation=cv2.INTER_NEAREST)
            else:
                result_bgr = result.quantized
        else:
            result_bgr = renderer.render(
                result.cleaned_regions,
                result.label_data,
                result.color_palette,
                w,
                h,
                mode=output_mode_resolved,
                region_colors=result.region_colors,
                shared_borders=result.shared_borders,
                use_shared_borders=proc_params_i.use_shared_borders,
                print_line_color=proc_params_i.print_line_color,
                print_stroke_width=proc_params_i.print_stroke_width,
                source_width=work_w,
                source_height=work_h,
                colored_outline_opacity=proc_params_i.colored_outline_opacity,
            )

        # Convert back to torch RGB
        result_rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
        result_tensor = torch.from_numpy(result_rgb.astype(np.float32) / 255.0)

        coverages = compute_color_coverage(
            result.cleaned_regions,
            result.region_colors,
            result.color_palette.color_count,
        )
        chart_bgr = render_palette_chart(result.color_palette, coverages=coverages)
        chart_rgb = cv2.cvtColor(chart_bgr, cv2.COLOR_BGR2RGB)
        chart_tensor = torch.from_numpy(chart_rgb.astype(np.float32) / 255.0)

        preview_bgr = renderer.render(
            result.cleaned_regions,
            result.label_data,
            result.color_palette,
            w,
            h,
            mode="colored",
            region_colors=result.region_colors,
            shared_borders=result.shared_borders,
            use_shared_borders=proc_params_i.use_shared_borders,
            draw_labels=False,
            source_width=work_w,
            source_height=work_h,
        )
        preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
        preview_tensor = torch.from_numpy(preview_rgb.astype(np.float32) / 255.0)

        pal_names = result.color_palette.names
        palette_entries = [
            {
                "index": idx + 1,
                "hex": hx,
                "name": pal_names[idx] if (pal_names is not None and idx < len(pal_names)) else None,
                "coverage": round(coverages[idx], 1) if idx < len(coverages) else 0.0,
            }
            for idx, hx in enumerate(result.color_palette.hex_colors)
        ]

        max_dim = max(h, w)
        if max_dim > 512:
            scale = 512.0 / float(max_dim)
            thumb_w = max(1, int(round(w * scale)))
            thumb_h = max(1, int(round(h * scale)))
            source_thumb_bgr = cv2.resize(img_bgr, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        else:
            source_thumb_bgr = img_bgr.copy()
        input_flatness = Preprocessor.estimate_flatness(img_bgr)
        raw_barrier = getattr(processor, "last_barrier_map", None)
        barrier_map = raw_barrier if isinstance(raw_barrier, np.ndarray) else None
        frame_data = PBNFrameData(
            result=result,
            params=proc_params_i,
            source_thumb_bgr=source_thumb_bgr,
            input_flatness=input_flatness,
            barrier_map=barrier_map,
            prior_warnings=prior_warnings,
        )

        return (
            result_tensor,
            result.svg_content,
            result.color_palette.color_count,
            chart_tensor,
            preview_tensor,
            palette_entries,
            frame_data,
        )

    @classmethod
    def _apply_preset(cls, params: ProcessingParameters, preset: str) -> ProcessingParameters:
        """Applies preset overrides directly to a ProcessingParameters dataclass."""
        if preset != "custom" and preset in PRESETS:
            overrides = PRESETS[preset]
            return dataclasses.replace(params, preset=preset, **overrides)
        return dataclasses.replace(params, preset=preset)

    @classmethod
    def _prepare_perception_inputs_for_frame(
        cls,
        lineart_t: torch.Tensor | None,
        seg_t: torch.Tensor | None,
        lineart_strength: float,
        subject_priority: float,
        material_weight: float,
        edge_influence: float,
        segmentation_format: str,
        invert_lineart: bool,
        use_auto_albedo: bool = False,
        depth_t: torch.Tensor | None = None,
        depth_strength: float = 0.7,
        invert_depth: bool = False,
        normals_t: torch.Tensor | None = None,
        normals_strength: float = 0.5,
        detail_t: torch.Tensor | None = None,
        detail_strength: float = 0.8,
    ) -> PerceptionInputs | None:
        """Decodes frame-specific input tensors into the PerceptionInputs structure."""
        lineart_np = cls._decode_lineart(lineart_t, invert_lineart)
        segmentation_np = cls._decode_segmentation(seg_t, segmentation_format)
        depth_np = cls._decode_depth(depth_t, invert_depth)
        normals_np = cls._decode_normals(normals_t)
        detail_np = cls._decode_mask(detail_t)

        has_perception = (
            segmentation_np is not None
            or lineart_np is not None
            or depth_np is not None
            or normals_np is not None
            or detail_np is not None
            or use_auto_albedo
        )

        if not has_perception:
            return None

        return PerceptionInputs(
            albedo=None,  # Handled internally in pipeline now
            segmentation_mask=segmentation_np,
            lineart=lineart_np,
            lineart_strength=lineart_strength,
            depth=depth_np,
            depth_strength=depth_strength,
            normals=normals_np,
            normals_strength=normals_strength,
            detail_mask=detail_np,
            detail_strength=detail_strength,
            subject_priority=subject_priority,
            material_weight=material_weight,
            edge_influence=edge_influence,
        )

    @staticmethod
    def _validate_lineart_tensor(
        img_tensor: torch.Tensor,
        lineart_t: torch.Tensor | None,
        invert: bool,
    ) -> tuple[torch.Tensor | None, str | None]:
        """Reject raw-image passthroughs or dense continuous-tone tensors wired to lineart."""
        if lineart_t is None:
            return None, None
        la = lineart_t[0] if lineart_t.ndim == 4 else lineart_t
        im = img_tensor[0] if img_tensor.ndim == 4 else img_tensor

        if la.ndim >= 3 and im.ndim >= 3 and la.shape[:2] == im.shape[:2] and la.shape[2] >= 3 and im.shape[2] >= 3:
            mae = float(torch.mean(torch.abs(la[..., :3].float() - im[..., :3].float())))
            if mae < 0.03:
                return None, "lineart matches input image (bypassed LineArtPreprocessor?); ignored"

        arr = la.detach().cpu().numpy().astype(np.float32)
        chroma_spread = 0.0
        if arr.ndim == 3 and arr.shape[2] >= 3:
            rgb = arr[..., :3]
            chroma_spread = float(np.mean(np.max(rgb, axis=2) - np.min(rgb, axis=2)))
            gray = np.mean(rgb, axis=2)
        elif arr.ndim == 3:
            gray = arr[..., 0]
        else:
            gray = arr

        vmin, vmax = float(gray.min()), float(gray.max())
        g = (gray - vmin) / (vmax - vmin) if (vmax - vmin) > 1e-6 else np.clip(gray, 0.0, 1.0)
        if invert:
            g = 1.0 - g

        frac_bright = float(np.mean(g > 0.8))
        frac_dark = float(np.mean(g < 0.2))
        if chroma_spread < 0.08 and frac_bright > 0.70 and frac_dark < 0.20:
            suggested_invert = not invert
            return (
                None,
                f"lineart polarity looks inverted (bright background, sparse dark lines); "
                f"ignored — set invert_lineart={suggested_invert}",
            )

        frac_hi = float(np.mean(g > 0.5))
        midtone = float(np.mean((g > 0.15) & (g < 0.85)))
        if (chroma_spread > 0.08 and frac_hi > 0.30) or (frac_hi > 0.42 and midtone > 0.45):
            return None, "lineart looks like a continuous-tone image rather than a sparse edge map; ignored"

        return lineart_t, None

    @staticmethod
    def _validate_passthrough_prior(
        img_tensor: torch.Tensor,
        prior_t: torch.Tensor | None,
        prior_name: str,
    ) -> tuple[torch.Tensor | None, str | None]:
        """Reject raw-image passthroughs wired to depth or normals (no chroma check — normals/colormaps are RGB)."""
        if prior_t is None:
            return None, None
        pr = prior_t[0] if prior_t.ndim == 4 else prior_t
        im = img_tensor[0] if img_tensor.ndim == 4 else img_tensor
        if pr.ndim >= 3 and im.ndim >= 3 and pr.shape[:2] == im.shape[:2] and pr.shape[2] >= 3 and im.shape[2] >= 3:
            mae = float(torch.mean(torch.abs(pr[..., :3].float() - im[..., :3].float())))
            if mae < 0.03:
                return None, f"{prior_name} matches input image (bypassed {prior_name} preprocessor?); ignored"
        return prior_t, None

    @staticmethod
    def _torch_to_bgr(t: torch.Tensor | None) -> np.ndarray | None:
        """Converts [H,W,C] or [1,H,W,C] torch RGB/RGBA/gray float32 to BGR uint8."""
        if t is None:
            return None
        arr = t[0] if t.ndim == 4 else t
        img_np = np.clip(arr.cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
        if img_np.ndim == 2:
            return cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
        if img_np.shape[2] == 1:
            return cv2.cvtColor(img_np[:, :, 0], cv2.COLOR_GRAY2BGR)
        if img_np.shape[2] == 4:
            return cv2.cvtColor(img_np, cv2.COLOR_RGBA2BGR)
        return cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    @staticmethod
    def _decode_lineart(t: torch.Tensor | None, invert: bool) -> np.ndarray | None:
        """Decodes Lineart map tensor to [0, 1] grayscale float32."""
        if t is None:
            return None
        arr = t[0].cpu().numpy()
        if arr.ndim == 3:
            if arr.shape[2] == 1:
                arr = arr[:, :, 0]
            else:
                arr = np.mean(arr[:, :, :3], axis=2)
        lineart = arr.astype(np.float32)
        vmin, vmax = lineart.min(), lineart.max()
        if vmax - vmin > 1e-6:
            lineart = (lineart - vmin) / (vmax - vmin)
        else:
            lineart = np.clip(lineart, 0.0, 1.0)
        return 1.0 - lineart if invert else lineart

    @staticmethod
    def _decode_depth(t: torch.Tensor | None, invert: bool) -> np.ndarray | None:
        """Decodes Depth map tensor to [0, 1] grayscale float32 (bright = near)."""
        return PaintByNumberNode._decode_lineart(t, invert)

    @staticmethod
    def _decode_mask(t: torch.Tensor | None) -> np.ndarray | None:
        """Decodes ComfyUI MASK tensor ([H,W], [1,H,W], or [1,H,W,C]) to [H,W] float32 in [0, 1]."""
        if t is None:
            return None
        arr = t.cpu().numpy().astype(np.float32)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 3:
            arr = arr[0] if arr.shape[0] == 1 else np.mean(arr[:, :, :3], axis=2)
        return np.clip(arr, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _decode_normals(t: torch.Tensor | None) -> np.ndarray | None:
        """Decodes surface normal map tensor to [H, W, 3] float32 in [0, 1]."""
        if t is None:
            return None
        arr = t[0].cpu().numpy().astype(np.float32)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=2)
        elif arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.shape[2] > 3:
            arr = arr[:, :, :3]
        return np.clip(arr, 0.0, 1.0)

    @staticmethod
    def _decode_segmentation(t: torch.Tensor | None, fmt: str) -> np.ndarray | None:
        """Decodes Segmentation map tensor based on format."""
        if t is None:
            return None
        seg_arr = np.clip(t[0].cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
        if fmt == "auto":
            if seg_arr.ndim == 2 or seg_arr.shape[-1] == 1:
                fmt = "grayscale"
            elif (
                seg_arr.shape[-1] >= 3
                and np.array_equal(seg_arr[:, :, 0], seg_arr[:, :, 1])
                and np.array_equal(seg_arr[:, :, 0], seg_arr[:, :, 2])
            ):
                fmt = "grayscale"
            else:
                fmt = "rgb_packed"

        if fmt == "grayscale" or seg_arr.ndim == 2 or seg_arr.shape[-1] < 3:
            res = seg_arr[:, :, 0] if seg_arr.ndim == 3 else seg_arr
            return res.astype(np.int32)

        # rgb_packed
        return (
            seg_arr[:, :, 0].astype(np.uint32) * 65536
            + seg_arr[:, :, 1].astype(np.uint32) * 256
            + seg_arr[:, :, 2].astype(np.uint32)
        )

    @staticmethod
    def _write_single_svg(args: tuple[str, str]) -> dict[str, str]:
        content, temp_dir = args
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
        filename = f"pbn_{content_hash}.svg"
        filepath = os.path.join(temp_dir, filename)

        # Only write if file doesn't exist to avoid redundant I/O, safely handling TOCTOU
        try:
            with open(filepath, "x", encoding="utf-8") as f:
                f.write(content)
        except FileExistsError:
            pass

        return {"filename": filename, "subfolder": "", "type": "temp"}

    @staticmethod
    def _save_svg_batch(svg_contents: list[str]) -> list[dict[str, str]]:
        """Saves SVGs to temp directory using content-addressed hashing and a thread pool."""
        temp_dir = folder_paths.get_temp_directory()
        args_list = [(content, temp_dir) for content in svg_contents]

        # Use a ThreadPoolExecutor to prevent synchronous I/O blocking
        with concurrent.futures.ThreadPoolExecutor() as executor:
            svg_results = list(executor.map(PaintByNumberNode._write_single_svg, args_list))

        return svg_results
