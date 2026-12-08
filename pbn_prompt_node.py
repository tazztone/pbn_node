import re
from typing import Any

from comfy_api.latest import io

DIALECTS = ("edit_instruction", "diffusion_img2img", "flux_natural")
STYLES = ("flat_gouache", "portrait", "landscape", "bold_poster", "pet_animal", "cel_shaded")
DETAIL_LEVELS = ("beginner", "standard", "detailed")
BACKGROUNDS = ("keep", "simplify", "solid_backdrop")

STYLE_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "flat_gouache": {
        "edit_instruction": (
            "Restyle this image as a clean matte flat gouache illustration made of distinct, "
            "uniformly filled color blocks with crisp hard edges and even diffused lighting."
        ),
        "diffusion_img2img": (
            "clean matte flat gouache illustration, distinct uniformly filled color blocks, "
            "crisp hard edges, even diffused lighting"
        ),
        "flux_natural": (
            "A clean matte flat gouache illustration built from distinct, uniformly filled color blocks "
            "with crisp hard edges and soft even lighting."
        ),
    },
    "portrait": {
        "edit_instruction": (
            "Restyle this portrait as a clean matte flat gouache illustration, preserving exact facial "
            "likeness, clear eyes, eyebrows, and lips, using 3 to 4 clean flat skin-tone planes and "
            "simplified hair and background color blocks under even diffused lighting."
        ),
        "diffusion_img2img": (
            "clean matte flat gouache portrait illustration, faithful facial likeness, clear eyes, "
            "eyebrows, and lips, 3 to 4 flat skin-tone planes, simplified hair and background blocks, "
            "even diffused lighting"
        ),
        "flux_natural": (
            "A clean matte flat gouache portrait with faithful facial likeness, clear eyes, eyebrows, and lips, "
            "3 to 4 flat skin-tone planes, simplified hair and background color blocks, and soft even lighting."
        ),
    },
    "landscape": {
        "edit_instruction": (
            "Restyle this scene as a clean matte flat gouache landscape illustration with broad "
            "atmospheric color planes, clear foreground-midground-background separation, and "
            "simplified foliage, clouds, and water under even diffused light."
        ),
        "diffusion_img2img": (
            "clean matte flat gouache landscape illustration, broad atmospheric color planes, "
            "clear depth separation, simplified foliage, clouds, and water shapes, even diffused light"
        ),
        "flux_natural": (
            "A clean matte flat gouache landscape with broad atmospheric color planes, clear foreground, "
            "midground, and background separation, and simplified foliage, clouds, and water in soft even light."
        ),
    },
    "bold_poster": {
        "edit_instruction": (
            "Restyle this image as a mid-century flat screenprint travel poster with bold geometric "
            "color shapes, high-contrast shadow-free planes, and crisp edges."
        ),
        "diffusion_img2img": (
            "mid-century flat screenprint travel poster, bold large geometric color shapes, "
            "shadow-free matte planes, crisp vector-like edges, even flat lighting"
        ),
        "flux_natural": (
            "A mid-century flat screenprint travel poster with bold geometric color shapes, "
            "high-contrast shadow-free planes, and crisp edges."
        ),
    },
    "pet_animal": {
        "edit_instruction": (
            "Restyle this animal photo as a clean matte flat gouache illustration, smoothing fur or feathers "
            "into a few clean directional color planes while keeping crisp eyes, nose, and markings, "
            "under even diffused lighting."
        ),
        "diffusion_img2img": (
            "clean matte flat gouache animal illustration, fur simplified into clean directional color planes, "
            "crisp eyes, nose, and markings, even diffused lighting"
        ),
        "flux_natural": (
            "A clean matte flat gouache animal portrait where fur or feathers are simplified into a few clean "
            "directional color planes, with crisp eyes, nose, and markings in soft even lighting."
        ),
    },
    "cel_shaded": {
        "edit_instruction": (
            "Restyle this image as a crisp cel-shaded anime-style illustration with flat color blocks, "
            "sharp-edged two-tone shadow shapes, and even diffused lighting."
        ),
        "diffusion_img2img": (
            "crisp cel-shaded illustration, flat color blocks, sharp-edged two-tone shadow shapes, "
            "clean vector-like edges, even diffused lighting"
        ),
        "flux_natural": (
            "A crisp cel-shaded illustration with flat color blocks, sharp-edged two-tone shadow shapes, "
            "and clean vector-like edges in soft even lighting."
        ),
    },
}

DETAIL_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "edit_instruction": {
        "beginner": (
            "Simplify aggressively into large, bold, easy-to-paint shapes while removing tiny clutter and texture."
        ),
        "standard": (
            "Merge small busy textures and speckles into clean medium shapes while keeping focal features sharp."
        ),
        "detailed": "Preserve fine focal features and small accents cleanly while flattening surface grain and noise.",
    },
    "diffusion_img2img": {
        "beginner": "large bold simple color shapes, minimal detail",
        "standard": "clean medium flat color shapes, simplified textures, sharp focal details",
        "detailed": "clean flat color planes, crisp fine focal details, smooth texture-free surfaces",
    },
    "flux_natural": {
        "beginner": "Shapes are large, bold, and easy to paint, with tiny clutter and texture removed.",
        "standard": "Small busy textures are merged into clean medium shapes while focal features stay sharp.",
        "detailed": "Fine focal features and small accents stay crisp while surface grain is flattened smooth.",
    },
}

BACKGROUND_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "keep": {"edit_instruction": "", "diffusion_img2img": "", "flux_natural": ""},
    "simplify": {
        "edit_instruction": (
            "Simplify the background into 2 to 4 broad flat color planes so the subject keeps the color budget."
        ),
        "diffusion_img2img": "simplified background of 2 to 4 broad flat color planes",
        "flux_natural": "The background is simplified into 2 to 4 broad flat color planes.",
    },
    "solid_backdrop": {
        "edit_instruction": "Replace the busy background with one clean solid matte backdrop color.",
        "diffusion_img2img": "single solid matte backdrop color, clean plain background",
        "flux_natural": "The background is one clean, solid matte backdrop color.",
    },
}

BASE_NEGATIVE = (
    "numbers, text, labels, watermarks, watercolor bleed, brushstrokes, canvas texture, "
    "photo grain, noise, soft gradients, bokeh, tiny speckles, cluttered micro details, harsh cast shadows"
)
OUTLINE_NEGATIVE = "black outlines, ink lines, line art, comic borders, heavy contours"

_IMPERATIVE_RE = re.compile(r"^(keep|preserve|maintain|retain|focus|do not|don't)\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def estimate_tokens(text: str) -> int:
    """Rough CLIP-style token estimate (words + punctuation)."""
    return len(_TOKEN_RE.findall(text))


def _pick(value: Any, options: tuple[str, ...], default: str) -> str:
    return value if isinstance(value, str) and value in options else default


def _clean_focus(subject_focus: Any) -> str:
    if not isinstance(subject_focus, str):
        return ""
    return subject_focus.strip().rstrip(".,;: ").strip()


def build_prompt(
    style: str = "flat_gouache",
    detail_level: str = "standard",
    num_colors: int = 24,
    dialect: str = "edit_instruction",
    no_outlines: bool = True,
    subject_focus: str = "",
    background: str = "keep",
) -> tuple[str, str]:
    """Build (positive, negative) prompt. Pure function; shared by node and preview route."""
    style = _pick(style, STYLES, "flat_gouache")
    detail_level = _pick(detail_level, DETAIL_LEVELS, "standard")
    dialect = _pick(dialect, DIALECTS, "edit_instruction")
    background = _pick(background, BACKGROUNDS, "keep")
    try:
        n_colors = max(0, min(48, int(num_colors)))
    except (TypeError, ValueError):
        n_colors = 24
    focus = _clean_focus(subject_focus)

    style_txt = STYLE_DESCRIPTIONS[style][dialect]
    detail_txt = DETAIL_DESCRIPTIONS[dialect][detail_level]
    bg_txt = BACKGROUND_DESCRIPTIONS[background][dialect]

    if dialect == "diffusion_img2img":
        tags = [style_txt]
        if focus:
            tags.append(focus)
        if n_colors > 0:
            tags.append(f"cohesive limited palette of roughly {n_colors} distinct flat colors")
        tags.append(detail_txt)
        if bg_txt:
            tags.append(bg_txt)
        tags.append(
            "lineless flat solid fills, clean unlabeled artwork"
            if no_outlines
            else "solid matte color fills, clean unlabeled artwork"
        )
        prompt = ", ".join(tags)
    else:
        parts: list[str] = []
        if dialect == "edit_instruction":
            parts.append("Keep the exact composition, pose, framing, and proportions of the original image.")
        else:
            parts.append("The composition, pose, framing, and proportions stay faithful to the original image.")
        parts.append(style_txt)
        if focus:
            if _IMPERATIVE_RE.match(focus):
                parts.append(f"{focus[0].upper()}{focus[1:]}.")
            elif dialect == "edit_instruction":
                parts.append(f"Focus on {focus}.")
            else:
                parts.append(f"Clear focus on {focus}.")
        if n_colors > 0:
            if dialect == "edit_instruction":
                parts.append(f"Use a cohesive limited palette of roughly {n_colors} distinct flat colors.")
            else:
                parts.append(f"A cohesive limited palette of roughly {n_colors} distinct flat colors is used.")
        parts.append(detail_txt)
        if bg_txt:
            parts.append(bg_txt)
        if dialect == "edit_instruction":
            if no_outlines:
                parts.append(
                    "Use even diffused lighting with no harsh cast shadows, lineless solid matte fills "
                    "with no black outlines, no ink lines, no brushstrokes, no soft gradients, "
                    "and no text or numbers."
                )
            else:
                parts.append(
                    "Use even diffused lighting with no harsh cast shadows and solid matte fills "
                    "with no brushstrokes, no soft gradients, and no text or numbers."
                )
        else:
            if no_outlines:
                parts.append(
                    "Everything is rendered as lineless solid matte fills with soft even lighting, "
                    "clean unlabeled artwork, and zero outlines, text, or numbers."
                )
            else:
                parts.append(
                    "Everything is rendered as solid matte fills with soft even lighting and clean unlabeled artwork."
                )
        prompt = " ".join(parts)

    negative_prompt = f"{OUTLINE_NEGATIVE}, {BASE_NEGATIVE}" if no_outlines else BASE_NEGATIVE
    return prompt, negative_prompt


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
            has_intermediate_output=True,
            inputs=[
                io.Combo.Input(
                    "style",
                    options=list(STYLES),
                    default="flat_gouache",
                    tooltip="Target flat illustration style optimized for clean PBN region extraction.",
                ),
                io.Combo.Input(
                    "detail_level",
                    options=list(DETAIL_LEVELS),
                    default="standard",
                    tooltip="Shape complexity: 'beginner' (large bold shapes), 'standard', or 'detailed'.",
                ),
                io.Int.Input(
                    "num_colors",
                    default=24,
                    min=0,
                    max=48,
                    optional=True,
                    tooltip=(
                        "Target flat color count included in prompt (0 = omit color count from prompt). "
                        "Can link to Paint By Number num_colors."
                    ),
                ),
                io.Combo.Input(
                    "dialect",
                    options=list(DIALECTS),
                    default="edit_instruction",
                    optional=True,
                    tooltip=(
                        "'edit_instruction' for Flux Kontext / Qwen-Image-Edit / API editors; "
                        "'diffusion_img2img' for SDXL / SD1.5 tag-style img2img + ControlNet; "
                        "'flux_natural' for Flux.1 Dev img2img (descriptive prose, ignores negative prompt)."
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
                    placeholder="e.g. both faces and the cake",
                    tooltip="Optional subject/likeness preservation focus (e.g. 'preserve both faces and the cake').",
                ),
                io.Combo.Input(
                    "background",
                    options=list(BACKGROUNDS),
                    default="keep",
                    optional=True,
                    tooltip=(
                        "'keep' leaves background as is; 'simplify' reduces it to a few flat planes; "
                        "'solid_backdrop' replaces it with one solid color (saves paint pots)."
                    ),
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
        background: str = "keep",
    ):
        prompt, negative_prompt = build_prompt(
            style, detail_level, num_colors, dialect, no_outlines, subject_focus, background
        )
        return io.NodeOutput(
            prompt,
            negative_prompt,
            ui={
                "pbn_prompt": [
                    {
                        "prompt": prompt,
                        "negative_prompt": negative_prompt,
                        "est_tokens": estimate_tokens(prompt),
                        "dialect": dialect,
                        "num_colors": num_colors,
                    }
                ]
            },
        )
