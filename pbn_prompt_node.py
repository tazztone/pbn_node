from comfy_api.latest import io

STYLE_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "flat_gouache": {
        "edit_instruction": (
            "Restyle this image as a clean matte flat gouache illustration made of distinct, "
            "uniformly filled color blocks with crisp hard edges."
        ),
        "diffusion_img2img": (
            "clean matte flat gouache illustration, distinct uniformly filled color blocks, crisp hard edges"
        ),
    },
    "portrait": {
        "edit_instruction": (
            "Restyle this portrait as a clean matte flat gouache illustration, preserving exact facial "
            "likeness, clear eyes, eyebrows, and lips, using 3 to 4 clean flat skin-tone planes and "
            "simplified hair and background color blocks."
        ),
        "diffusion_img2img": (
            "clean matte flat gouache portrait illustration, faithful facial likeness, clear eyes, "
            "eyebrows, and lips, 3 to 4 flat skin-tone planes, simplified hair and background blocks"
        ),
    },
    "landscape": {
        "edit_instruction": (
            "Restyle this scene as a clean matte flat gouache landscape illustration with broad "
            "atmospheric color planes, clear foreground-midground-background separation, and "
            "simplified foliage, clouds, and water."
        ),
        "diffusion_img2img": (
            "clean matte flat gouache landscape illustration, broad atmospheric color planes, "
            "clear depth separation, simplified foliage, clouds, and water shapes"
        ),
    },
    "bold_poster": {
        "edit_instruction": (
            "Restyle this image as a mid-century flat screenprint travel poster with bold geometric "
            "color shapes, high-contrast shadow-free planes, and crisp edges."
        ),
        "diffusion_img2img": (
            "mid-century flat screenprint travel poster, bold large geometric color shapes, "
            "shadow-free matte planes, crisp vector-like edges"
        ),
    },
}

DETAIL_DESCRIPTIONS: dict[str, str] = {
    "beginner": "Simplify aggressively into large, bold, easy-to-paint shapes while removing tiny clutter and texture.",
    "standard": "Merge small busy textures and speckles into clean medium shapes while keeping focal features sharp.",
    "detailed": "Preserve fine focal features and small accents cleanly while flattening surface grain and noise.",
}

BASE_NEGATIVE = (
    "numbers, text, labels, watermarks, watercolor bleed, brushstrokes, canvas texture, "
    "photo grain, noise, soft gradients, bokeh, tiny speckles, cluttered micro details"
)
OUTLINE_NEGATIVE = "black outlines, ink lines, line art, comic borders, heavy contours"


class PBNPromptNode(io.ComfyNode):
    """Generates curated prompt presets for upstream AI image-editing models paired with Paint By Number."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PBNPromptNode",
            display_name="Paint By Number Edit Prompt",
            category="image/process",
            description=(
                "Generates prompt presets for upstream AI image-editing models "
                "(pair output with Paint By Number 'flat_art' preset)."
            ),
            inputs=[
                io.Combo.Input(
                    "style",
                    options=["flat_gouache", "portrait", "landscape", "bold_poster"],
                    default="flat_gouache",
                    tooltip="Target flat illustration style optimized for clean PBN region extraction.",
                ),
                io.Combo.Input(
                    "detail_level",
                    options=["beginner", "standard", "detailed"],
                    default="standard",
                    tooltip="Shape complexity: 'beginner' (large bold shapes), 'standard', or 'detailed'.",
                ),
                io.Int.Input(
                    "num_colors",
                    default=24,
                    min=0,
                    max=48,
                    optional=True,
                    tooltip="Target color count included in prompt (0 = omit). Can link to Paint By Number num_colors.",
                ),
                io.Combo.Input(
                    "dialect",
                    options=["edit_instruction", "diffusion_img2img"],
                    default="edit_instruction",
                    optional=True,
                    tooltip=(
                        "'edit_instruction' for Flux Kontext / Qwen-Image-Edit / API editors; "
                        "'diffusion_img2img' for SDXL / Flux img2img + ControlNet."
                    ),
                ),
                io.Boolean.Input(
                    "no_outlines",
                    default=True,
                    optional=True,
                    tooltip=(
                        "Forbid black outlines, ink lines, text, and numbers "
                        "(strongly recommended for clean PBN quantization)."
                    ),
                ),
                io.String.Input(
                    "subject_focus",
                    default="",
                    optional=True,
                    tooltip="Optional subject/likeness preservation focus (e.g. 'preserve both faces and the cake').",
                ),
            ],
            outputs=[
                io.String.Output(
                    "PROMPT",
                    display_name="Prompt",
                    tooltip="Positive prompt for your upstream AI image-edit or img2img node.",
                ),
                io.String.Output(
                    "NEGATIVE_PROMPT",
                    display_name="Negative Prompt",
                    tooltip="Negative prompt (if supported by your upstream edit/diffusion node).",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        style: str = "flat_gouache",
        detail_level: str = "standard",
        num_colors: int = 24,
        dialect: str = "edit_instruction",
        no_outlines: bool = True,
        subject_focus: str = "",
    ):
        style_cfg = STYLE_DESCRIPTIONS.get(style, STYLE_DESCRIPTIONS["flat_gouache"])
        detail_desc = DETAIL_DESCRIPTIONS.get(detail_level, DETAIL_DESCRIPTIONS["standard"])

        parts: list[str] = []
        if dialect == "diffusion_img2img":
            parts.append(style_cfg["diffusion_img2img"])
            if num_colors > 0:
                parts.append(f"cohesive limited palette of roughly {num_colors} distinct flat colors")
            parts.append(detail_desc)
            if no_outlines:
                parts.append("lineless solid matte fills, zero black outlines, no text, no numbers")
            else:
                parts.append("solid matte fills, no text, no numbers")
        else:
            parts.append("Keep the exact composition, pose, framing, and proportions of the original image.")
            parts.append(style_cfg["edit_instruction"])
            if num_colors > 0:
                parts.append(f"Use a cohesive limited palette of roughly {num_colors} distinct flat colors.")
            parts.append(detail_desc)
            if no_outlines:
                parts.append(
                    "Use lineless solid matte fills with no black outlines, no ink lines, "
                    "no brushstrokes, no soft gradients, and no text or numbers."
                )
            else:
                parts.append("Use solid matte fills with no brushstrokes, no soft gradients, and no text or numbers.")

        focus = subject_focus.strip()
        if focus:
            parts.append(f"Focus: {focus}.")

        prompt = " ".join(parts)
        negative_prompt = f"{OUTLINE_NEGATIVE}, {BASE_NEGATIVE}" if no_outlines else BASE_NEGATIVE
        return io.NodeOutput(prompt, negative_prompt)
