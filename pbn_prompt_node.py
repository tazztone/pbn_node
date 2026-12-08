import re
from typing import Any

from comfy_api.latest import io

DIALECTS = ("edit_instruction", "diffusion_img2img", "flux_natural")
STYLES = ("flat_gouache", "portrait", "landscape", "bold_poster", "pet_animal", "cel_shaded")
DETAIL_LEVELS = ("beginner", "standard", "detailed")
BACKGROUNDS = ("keep", "simplify", "solid_backdrop")
COLOR_PALETTES = (
    "natural_clustered",
    "analogous",
    "harmonious_muted",
    "warm_earthy",
    "cool_nordic",
    "pastel_tints",
    "vintage_screenprint",
    "duotone",
    "monochrome",
)

STYLE_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "flat_gouache": {
        "edit_instruction": (
            "Restyle this image as a clean matte flat gouache illustration made of distinct, "
            "uniformly filled color blocks with crisp hard edges and even diffused lighting."
        ),
        "diffusion_img2img": "matte flat gouache illustration, uniform color blocks, crisp edges, even lighting",
        "flux_natural": (
            "A clean matte flat gouache illustration built from distinct, uniformly filled color blocks "
            "with crisp hard edges and soft even lighting."
        ),
    },
    "portrait": {
        "edit_instruction": (
            "Restyle this portrait as a clean matte flat gouache illustration, preserving exact facial "
            "likeness and clear eyes, eyebrows, and lips, with flat tonal facial planes and simplified hair "
            "under even diffused lighting."
        ),
        "diffusion_img2img": (
            "matte flat gouache portrait, faithful likeness, clear eyes and lips, flat tonal facial planes, "
            "simplified hair, even lighting"
        ),
        "flux_natural": (
            "A clean matte flat gouache portrait with faithful facial likeness, clear eyes, eyebrows, and lips, "
            "flat tonal facial planes, simplified hair, and soft even lighting."
        ),
    },
    "landscape": {
        "edit_instruction": (
            "Restyle this scene as a clean matte flat gouache landscape illustration with broad "
            "atmospheric color planes, clear foreground-midground-background separation, and "
            "simplified foliage, clouds, and water under even diffused light."
        ),
        "diffusion_img2img": (
            "matte flat gouache landscape, broad color planes, clear depth layers, simplified foliage, "
            "clouds, water, even lighting"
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
            "mid-century flat screenprint poster, bold geometric shapes, shadow-free matte planes, crisp edges"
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
            "matte flat gouache animal illustration, simplified directional fur planes, crisp eyes and nose, "
            "even lighting"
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
            "crisp cel-shaded illustration, flat color blocks, two-tone shadow shapes, clean edges, even lighting"
        ),
        "flux_natural": (
            "A crisp cel-shaded illustration with flat color blocks, sharp-edged two-tone shadow shapes, "
            "and clean vector-like edges in soft even lighting."
        ),
    },
}

# Hue/tint clustering: models understand color-grade language far better than color counts, and tighter
# hue/value clusters let Paint By Number's K-means separate fewer, cleaner pots.
PALETTE_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "natural_clustered": {
        "edit_instruction": ("Keep the original hues but merge stray off-tints into clean, cohesive color families."),
        "diffusion_img2img": "original hues, cohesive color families",
        "flux_natural": "The original hues are kept, with stray off-tints merged into clean, cohesive color families.",
    },
    "analogous": {
        "edit_instruction": (
            "Cluster all colors into one tight analogous hue family with a unified color temperature."
        ),
        "diffusion_img2img": "analogous hue family, unified color temperature",
        "flux_natural": "All colors cluster into one tight analogous hue family with a unified color temperature.",
    },
    "harmonious_muted": {
        "edit_instruction": (
            "Apply one unified color grade of muted, desaturated neutrals with 2 to 3 cohesive accent hues."
        ),
        "diffusion_img2img": "unified muted color grade, desaturated neutrals, 2 to 3 accent hues",
        "flux_natural": "One unified color grade of muted, desaturated neutrals with 2 to 3 cohesive accent hues.",
    },
    "warm_earthy": {
        "edit_instruction": "Grade the colors into a warm earthy family of ochre, terracotta, olive, umber, and cream.",
        "diffusion_img2img": "warm earthy palette, ochre, terracotta, olive, umber, cream",
        "flux_natural": "The colors form a warm earthy family of ochre, terracotta, olive, umber, and cream.",
    },
    "cool_nordic": {
        "edit_instruction": (
            "Grade the colors into a cool nordic family of slate blue, sage, dusty teal, and soft gray."
        ),
        "diffusion_img2img": "cool nordic palette, slate blue, sage, dusty teal, soft gray",
        "flux_natural": "The colors form a cool nordic family of slate blue, sage, dusty teal, and soft gray.",
    },
    "pastel_tints": {
        "edit_instruction": "Use high-key soft pastel tints with lifted shadows and low chroma variance.",
        "diffusion_img2img": "high-key pastel tints, lifted shadows, low chroma variance",
        "flux_natural": "Colors are high-key soft pastel tints with lifted shadows and low chroma variance.",
    },
    "vintage_screenprint": {
        "edit_instruction": ("Use a retro limited-ink screenprint palette of a few bold dominant hues on warm cream."),
        "diffusion_img2img": "retro limited-ink screenprint palette, few bold hues, warm cream",
        "flux_natural": (
            "The colors are a retro limited-ink screenprint palette of a few bold dominant hues on warm cream."
        ),
    },
    "duotone": {
        "edit_instruction": (
            "Reduce the image to the 2 dominant complementary hue families of the source, "
            "each stepped into light, mid, and dark tints."
        ),
        "diffusion_img2img": "duotone, 2 complementary hue families, light mid dark tints",
        "flux_natural": (
            "The image is reduced to the 2 dominant complementary hue families of the source, "
            "each stepped into light, mid, and dark tints."
        ),
    },
    "monochrome": {
        "edit_instruction": (
            "Reduce the image to the single dominant hue of the source, stepped into clean light-to-dark value bands."
        ),
        "diffusion_img2img": "monochrome, single dominant hue, clean light to dark value bands",
        "flux_natural": (
            "The image is reduced to the single dominant hue of the source, stepped into clean light-to-dark "
            "value bands."
        ),
    },
}

# detail_level owns shape complexity AND tonal value steps per hue.
DETAIL_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "edit_instruction": {
        "beginner": (
            "Use only 2 to 3 bold tonal value bands per hue in large, easy-to-paint shapes, "
            "removing tiny clutter and texture."
        ),
        "standard": (
            "Use 3 to 4 clean stepped value planes per hue in medium shapes, merging small busy textures "
            "while keeping focal features sharp."
        ),
        "detailed": (
            "Use finer stepped tonal transitions and keep crisp fine focal features and small accents "
            "while flattening surface grain."
        ),
    },
    "diffusion_img2img": {
        "beginner": "2 to 3 bold tonal bands per hue, large simple shapes",
        "standard": "3 to 4 tonal planes per hue, medium flat shapes, sharp focal details",
        "detailed": "fine stepped tonal shifts, crisp focal accents, smooth surfaces",
    },
    "flux_natural": {
        "beginner": (
            "Each hue uses only 2 to 3 bold tonal value bands in large, easy-to-paint shapes, "
            "with tiny clutter and texture removed."
        ),
        "standard": (
            "Each hue uses 3 to 4 clean stepped value planes in medium shapes, with small busy textures merged "
            "and focal features kept sharp."
        ),
        "detailed": (
            "Tonal transitions are finer and stepped, with crisp fine focal features and small accents "
            "and surface grain flattened smooth."
        ),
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
    color_palette: str = "natural_clustered",
    dialect: str = "edit_instruction",
    no_outlines: bool = True,
    subject_focus: str = "",
    background: str = "keep",
) -> tuple[str, str]:
    """Build (positive, negative) prompt. Pure function; shared by node and preview route."""
    style = _pick(style, STYLES, "flat_gouache")
    detail_level = _pick(detail_level, DETAIL_LEVELS, "standard")
    color_palette = _pick(color_palette, COLOR_PALETTES, "natural_clustered")
    dialect = _pick(dialect, DIALECTS, "edit_instruction")
    background = _pick(background, BACKGROUNDS, "keep")
    focus = _clean_focus(subject_focus)

    style_txt = STYLE_DESCRIPTIONS[style][dialect]
    palette_txt = PALETTE_DESCRIPTIONS[color_palette][dialect]
    detail_txt = DETAIL_DESCRIPTIONS[dialect][detail_level]
    bg_txt = BACKGROUND_DESCRIPTIONS[background][dialect]

    if dialect == "diffusion_img2img":
        tags = [style_txt]
        if focus:
            tags.append(focus)
        tags.append(palette_txt)
        tags.append(detail_txt)
        if bg_txt:
            tags.append(bg_txt)
        tags.append("lineless solid fills, clean artwork" if no_outlines else "solid matte fills, clean artwork")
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
        parts.append(palette_txt)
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


def parse_preview_payload(data: Any) -> dict[str, Any]:
    """Sanitize untrusted JSON from the live-preview route and build the preview result."""
    if not isinstance(data, dict):
        data = {}
    color_palette = _pick(data.get("color_palette"), COLOR_PALETTES, "natural_clustered")
    dialect = _pick(data.get("dialect"), DIALECTS, "edit_instruction")
    focus = data.get("subject_focus", "")
    focus = focus[:500] if isinstance(focus, str) else ""
    no_outlines = data.get("no_outlines", True)
    prompt, negative_prompt = build_prompt(
        style=data.get("style", "flat_gouache"),
        detail_level=data.get("detail_level", "standard"),
        color_palette=color_palette,
        dialect=dialect,
        no_outlines=no_outlines if isinstance(no_outlines, bool) else True,
        subject_focus=focus,
        background=data.get("background", "keep"),
    )
    return {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "est_tokens": estimate_tokens(prompt),
        "word_count": len(prompt.split()),
        "dialect": dialect,
        "color_palette": color_palette,
    }


_ROUTES_REGISTERED = False


def register_prompt_routes() -> bool:
    """Register POST /pbn/preview_prompt. Safe no-op outside a running ComfyUI server."""
    global _ROUTES_REGISTERED
    if _ROUTES_REGISTERED:
        return False
    try:
        from aiohttp import web
        from server import PromptServer
    except ImportError:
        return False
    instance = getattr(PromptServer, "instance", None)
    if instance is None:
        return False

    @instance.routes.post("/pbn/preview_prompt")
    async def _preview_prompt(request):
        try:
            data = await request.json()
        except Exception:
            data = {}
        return web.json_response(parse_preview_payload(data))

    _ROUTES_REGISTERED = True
    return True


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
                    tooltip=(
                        "Shape complexity and tonal value steps per hue: 'beginner' (2-3 bold bands, large shapes), "
                        "'standard' (3-4 planes), 'detailed' (finer stepped tones)."
                    ),
                ),
                io.Combo.Input(
                    "color_palette",
                    options=list(COLOR_PALETTES),
                    default="natural_clustered",
                    optional=True,
                    tooltip=(
                        "Hue/tint clustering & color grade. Tighter palettes (analogous, duotone, monochrome, "
                        "warm_earthy, etc.) cluster colors naturally so Paint By Number needs fewer pots."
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
        color_palette: str = "natural_clustered",
        dialect: str = "edit_instruction",
        no_outlines: bool = True,
        subject_focus: str = "",
        background: str = "keep",
    ):
        prompt, negative_prompt = build_prompt(
            style, detail_level, color_palette, dialect, no_outlines, subject_focus, background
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
                        "color_palette": color_palette,
                    }
                ]
            },
        )
