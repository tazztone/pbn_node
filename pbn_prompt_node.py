import colorsys
import re
from dataclasses import dataclass
from typing import Any

from comfy_api.latest import io

SUBJECTS = ("general", "portrait", "pet_animal", "landscape")
STYLES = ("flat_vector", "matte_gouache", "screenprint_poster", "paper_cutout", "lineless_cel")
DETAIL_LEVELS = ("beginner", "standard", "detailed")
COLOR_PALETTES = (
    "faithful",
    "analogous",
    "muted_neutral",
    "warm_earthy",
    "cool_nordic",
    "pastel",
    "duotone",
    "monochrome",
)
BACKGROUNDS = ("keep", "simplify", "solid_backdrop")
DIALECTS = ("edit_instruction", "flux_natural", "diffusion_img2img")

MAX_TEXT_LEN = 500


@dataclass(frozen=True)
class Clause:
    """One prompt fragment in the three dialect shapes."""

    edit: str
    natural: str
    tags: str

    def for_dialect(self, dialect: str) -> str:
        if dialect == "edit_instruction":
            return self.edit
        if dialect == "flux_natural":
            return self.natural
        return self.tags


EMPTY = Clause("", "", "")

# Subject owns feature preservation only: no medium, lighting, or background words.
SUBJECT_CLAUSES: dict[str, Clause] = {
    "general": EMPTY,
    "portrait": Clause(
        "Preserve exact facial likeness with clear eyes, eyebrows, and lips, flat tonal facial planes, "
        "and simplified hair.",
        "Facial likeness is faithful, with clear eyes, eyebrows, and lips, flat tonal facial planes, "
        "and simplified hair.",
        "faithful likeness, clear eyes and lips, flat facial planes",
    ),
    "pet_animal": Clause(
        "Smooth fur or feathers into a few clean directional color planes while keeping crisp eyes, "
        "nose, and markings.",
        "Fur or feathers are smoothed into a few clean directional color planes, with crisp eyes, nose, and markings.",
        "directional fur planes, crisp eyes and nose",
    ),
    "landscape": Clause(
        "Use broad atmospheric color planes with simplified foliage, clouds, and water.",
        "The scene uses broad atmospheric color planes with simplified foliage, clouds, and water.",
        "broad atmospheric planes, simple foliage, clouds",
    ),
}
# Appended for landscape only when the background is kept or simplified.
LANDSCAPE_DEPTH = Clause(
    "Keep clear foreground, midground, and background layers.",
    "Clear foreground, midground, and background layers stay separated.",
    "clear depth layers",
)

# Style owns medium and edge rendering only: no subject, tone-count, or lighting words.
STYLE_CLAUSES: dict[str, Clause] = {
    "flat_vector": Clause(
        "Restyle this image as a clean flat vector illustration made of crisp, borderless uniform color shapes.",
        "A clean flat vector illustration built from crisp, borderless uniform color shapes.",
        "flat vector illustration, crisp borderless color shapes",
    ),
    "matte_gouache": Clause(
        "Restyle this image as a smooth flat matte gouache illustration with clean, unblended uniform color shapes.",
        "A smooth flat matte gouache illustration made of clean, unblended uniform color shapes.",
        "flat matte gouache illustration, unblended uniform color shapes",
    ),
    "screenprint_poster": Clause(
        "Restyle this image as a mid-century flat screenprint poster with bold geometric color shapes and crisp edges.",
        "A mid-century flat screenprint poster with bold geometric color shapes and crisp edges.",
        "mid-century flat screenprint poster, bold geometric shapes",
    ),
    "paper_cutout": Clause(
        "Restyle this image as a flat layered paper-cutout illustration with crisp stepped color silhouettes.",
        "A flat layered paper-cutout illustration with crisp stepped color silhouettes.",
        "flat paper-cutout illustration, crisp stepped color silhouettes",
    ),
    "lineless_cel": Clause(
        "Restyle this image as a crisp lineless cel-shaded illustration with clean hard-edged flat color blocks.",
        "A crisp lineless cel-shaded illustration built from clean hard-edged flat color blocks.",
        "lineless cel-shaded illustration, hard-edged flat blocks",
    ),
}

# Detail owns shape size and tonal stepping qualitatively. No numerals: image models cannot count bands.
DETAIL_CLAUSES: dict[str, Clause] = {
    "beginner": Clause(
        "Use broad, easy-to-paint shapes with minimal tonal steps per hue, removing tiny clutter and texture.",
        "Shapes are broad and easy to paint, with minimal tonal steps per hue and tiny clutter removed.",
        "broad easy shapes, minimal tonal steps",
    ),
    "standard": Clause(
        "Use medium shapes with moderate stepped tonal planes per hue, merging small busy textures "
        "while keeping focal features sharp.",
        "Shapes are medium, with moderate stepped tonal planes per hue, small busy textures merged, "
        "and focal features sharp.",
        "medium shapes, moderate tonal planes, sharp focal details",
    ),
    "detailed": Clause(
        "Use finer stepped tonal planes and keep crisp small focal features and accents while flattening "
        "surface grain.",
        "Tonal planes are finer and stepped, with crisp small focal features and accents and surface grain "
        "flattened smooth.",
        "fine tonal planes, crisp focal accents, smooth surfaces",
    ),
}

# Palette owns the hue family only. Language models grade color well and count it badly,
# so tight hue clusters let K-means find fewer, cleaner pots.
PALETTE_CLAUSES: dict[str, Clause] = {
    "faithful": Clause(
        "Keep the original hues, merging stray off-tints into cohesive color families.",
        "The original hues stay faithful, with stray off-tints merged into cohesive color families.",
        "cohesive natural colors",
    ),
    "analogous": Clause(
        "Cluster all colors into one tight analogous hue family with a unified color temperature.",
        "All colors cluster into one tight analogous hue family with a unified color temperature.",
        "analogous hue family, unified color temperature",
    ),
    "muted_neutral": Clause(
        "Apply one unified grade of muted, desaturated neutrals with a few cohesive accent hues.",
        "One unified grade of muted, desaturated neutrals with a few cohesive accent hues.",
        "unified muted grade, desaturated neutrals, few accent hues",
    ),
    "warm_earthy": Clause(
        "Grade the colors into a warm earthy family of ochre, terracotta, olive, umber, and cream.",
        "The colors form a warm earthy family of ochre, terracotta, olive, umber, and cream.",
        "warm earthy palette, ochre, terracotta, olive, umber",
    ),
    "cool_nordic": Clause(
        "Grade the colors into a cool nordic family of slate blue, sage, dusty teal, and soft gray.",
        "The colors form a cool nordic family of slate blue, sage, dusty teal, and soft gray.",
        "cool nordic palette, slate blue, sage, dusty teal, gray",
    ),
    "pastel": Clause(
        "Use high-key soft pastel tints with lifted tones and low chroma variance.",
        "Colors are high-key soft pastel tints with lifted tones and low chroma variance.",
        "high-key pastel tints, low chroma variance",
    ),
    "duotone": Clause(
        "Reduce the image to the two dominant complementary hue families of the source in clean stepped tints.",
        "The image is reduced to the two dominant complementary hue families of the source in clean stepped tints.",
        "duotone, two complementary hue families, stepped tints",
    ),
    "monochrome": Clause(
        "Reduce the image to the single dominant hue of the source in clean pale-to-deep value bands.",
        "The image is reduced to the single dominant hue of the source in clean pale-to-deep value bands.",
        "monochrome, single dominant hue, pale to deep value bands",
    ),
}

BACKGROUND_CLAUSES: dict[str, Clause] = {
    "keep": EMPTY,
    "simplify": Clause(
        "Simplify the background into a few broad flat color planes.",
        "The background is simplified into a few broad flat color planes.",
        "simple flat background planes",
    ),
    "solid_backdrop": Clause(
        "Replace the background with a single solid matte backdrop color.",
        "The background is a single solid matte backdrop color.",
        "solid matte backdrop",
    ),
}

# Lighting and lineless finish are stated once, here. Positive framing for flux_natural:
# naming outlines, text, or numbers in positive prose makes T5/CLIP draw them.
FINISH = Clause(
    "Render with soft even lighting and solid edge-to-edge matte fills, with no outlines, brushstrokes, "
    "gradients, cast shadows, text, or numbers.",
    "Rendered with soft even lighting, smooth edge-to-edge solid matte fills, and clean full-bleed illustration.",
    "soft even lighting, lineless matte fills, clean artwork",
)

COMPOSITION = Clause(
    "Keep the exact composition, pose, framing, and proportions of the original image.",
    "The composition, pose, framing, and proportions stay faithful to the original image.",
    "",
)

NEGATIVE_PROMPT = (
    "black outlines, ink lines, line art, comic borders, heavy contours, "
    "numbers, text, labels, watermarks, watercolor bleed, brushstrokes, canvas texture, "
    "photo grain, noise, soft gradients, bokeh, tiny speckles, cluttered micro details, harsh cast shadows"
)

_POS_IMPERATIVE_RE = re.compile(
    r"^(?:please\s+)?(?:keep|preserve|maintain|retain|focus(?:\s+on)?|protect|highlight)\s+", re.IGNORECASE
)
_ANY_IMPERATIVE_RE = re.compile(
    r"^(?:please\s+)?(?:keep|preserve|maintain|retain|focus|protect|highlight|do\s+not|don't|never|avoid)\b",
    re.IGNORECASE,
)
_NEG_IMPERATIVE_RE = re.compile(r"^(?:please\s+)?(?:do\s+not|don't|never|avoid)\b", re.IGNORECASE)
_NEUTRAL_NAME_RE = re.compile(r"\b(?:white|black|gray|grey|titanium|ivory|mars)\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_HEX_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")


def estimate_tokens(text: str) -> int:
    """Rough CLIP-style token estimate (words + punctuation)."""
    return len(_TOKEN_RE.findall(text))


def _pick(value: Any, options: tuple[str, ...], default: str) -> str:
    return value if isinstance(value, str) and value in options else default


def _clean_text(value: Any, max_len: int = MAX_TEXT_LEN) -> str:
    if not isinstance(value, str):
        return ""
    return re.sub(r"\s+", " ", value[:max_len]).strip().rstrip(".,;: ").strip()


def _hex_to_color_name(hex_str: str) -> str:
    """Coarse human color name for a #RRGGBB value."""
    h = hex_str.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    hue, sat, val = colorsys.rgb_to_hsv(r, g, b)
    hue *= 360.0
    if val < 0.18:
        return "black"
    if sat < 0.12:
        if val > 0.92:
            return "white"
        return "light gray" if val > 0.65 else "gray"
    if sat < 0.35 and val > 0.85 and 20 <= hue < 70:
        return "cream"
    if 15 <= hue < 45 and val < 0.65:
        return "brown"
    if hue < 15 or hue >= 345:
        return "red" if sat > 0.5 else "dusty rose"
    if hue < 45:
        return "orange"
    if hue < 70:
        return "yellow"
    if hue < 100:
        return "olive"
    if hue < 165:
        return "green"
    if hue < 200:
        return "teal"
    if hue < 255:
        return "navy" if val < 0.5 else "blue"
    if hue < 290:
        return "purple"
    return "pink" if val > 0.7 else "magenta"


def _dedupe(names: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for name in names:
        key = name.lower()
        if name and key not in seen:
            seen.add(key)
            out.append(name)
    return out


def resolve_custom_palette_names(spec: Any) -> list[str]:
    """Paint/color names from a `custom_palette` spec (same format as PaintByNumberNode), else plain names."""
    if not isinstance(spec, str) or not spec.strip():
        return []
    text = spec.strip()[:2000]
    try:
        from .backend.utils.color import parse_custom_palette

        _, hex_colors, names = parse_custom_palette(text)
    except ValueError:
        tokens = [_clean_text(t) for t in re.split(r"[,;\n\r]+", text)]
        return _dedupe([t for t in tokens if t and not _HEX_RE.match(t)])
    return _dedupe([name or _hex_to_color_name(hx) for hx, name in zip(hex_colors, names, strict=True)])


def _sample_palette_names(names: list[str], cap: int) -> list[str]:
    """Pick up to `cap` names spread across the list, preferring chromatic over neutral ones."""
    if len(names) <= cap:
        return names
    chromatic = [n for n in names if not _NEUTRAL_NAME_RE.search(n)]
    pool = chromatic if len(chromatic) >= cap else chromatic + [n for n in names if n not in chromatic]
    if len(pool) <= cap:
        return pool
    step = (len(pool) - 1) / (cap - 1) if cap > 1 else 0.0
    return [pool[round(i * step)] for i in range(cap)]


def _palette_clause(names: list[str], dialect: str) -> str:
    cap = 4 if dialect == "diffusion_img2img" else 12
    shown = _sample_palette_names(names, cap)
    if dialect == "diffusion_img2img":
        return f"limited palette of {', '.join(shown)}"
    if len(names) > cap:
        joined = f"{', '.join(shown)}, and matching tones"
    elif len(shown) > 1:
        joined = f"{', '.join(shown[:-1])}, and {shown[-1]}"
    else:
        joined = shown[0]
    if dialect == "edit_instruction":
        return f"Restrict the colors to a cohesive palette of {joined}."
    return f"The color palette is built from {joined}."


def _focus_clause(focus: str, dialect: str) -> str:
    if not focus:
        return ""
    if dialect == "edit_instruction":
        if _ANY_IMPERATIVE_RE.match(focus):
            return f"{focus[0].upper()}{focus[1:]}."
        return f"Keep clear focus on {focus}."
    if _NEG_IMPERATIVE_RE.match(focus):
        return ""
    stripped = _POS_IMPERATIVE_RE.sub("", focus).strip().rstrip(".")
    if not stripped:
        return ""
    if dialect == "flux_natural":
        return f"Clear focus on {stripped}."
    return stripped


def _extra_clause(extra: str, dialect: str) -> str:
    if not extra:
        return ""
    if dialect == "diffusion_img2img":
        cleaned = re.sub(r"\s*[.!?]+\s*", ", ", extra)
        return re.sub(r"\s*,\s*(?:,\s*)+", ", ", cleaned).strip(", ")
    body = f"{extra[0].upper()}{extra[1:]}"
    return body if body[-1] in ".!?" else f"{body}."


def _normalize(params: dict[str, Any]) -> dict[str, Any]:
    return {
        "subject": _pick(params.get("subject"), SUBJECTS, "general"),
        "style": _pick(params.get("style"), STYLES, "flat_vector"),
        "detail_level": _pick(params.get("detail_level"), DETAIL_LEVELS, "standard"),
        "color_palette": _pick(params.get("color_palette"), COLOR_PALETTES, "faithful"),
        "background": _pick(params.get("background"), BACKGROUNDS, "keep"),
        "dialect": _pick(params.get("dialect"), DIALECTS, "edit_instruction"),
        "subject_focus": _clean_text(params.get("subject_focus")),
        "custom_names": resolve_custom_palette_names(params.get("custom_palette")),
        "extra": _clean_text(params.get("extra_instructions")),
    }


def _assemble(n: dict[str, Any]) -> tuple[str, str]:
    dialect = n["dialect"]
    palette = _palette_clause(n["custom_names"], dialect) if n["custom_names"] else None
    subject = SUBJECT_CLAUSES[n["subject"]].for_dialect(dialect)
    depth = ""
    if n["subject"] == "landscape" and n["background"] != "solid_backdrop":
        depth = LANDSCAPE_DEPTH.for_dialect(dialect)
    parts = [
        COMPOSITION.for_dialect(dialect),
        STYLE_CLAUSES[n["style"]].for_dialect(dialect),
        subject,
        depth,
        _focus_clause(n["subject_focus"], dialect),
        palette if palette is not None else PALETTE_CLAUSES[n["color_palette"]].for_dialect(dialect),
        DETAIL_CLAUSES[n["detail_level"]].for_dialect(dialect),
        BACKGROUND_CLAUSES[n["background"]].for_dialect(dialect),
        _extra_clause(n["extra"], dialect),
        FINISH.for_dialect(dialect),
    ]
    parts = [p for p in parts if p]
    return (", ".join(parts) if dialect == "diffusion_img2img" else " ".join(parts)), NEGATIVE_PROMPT


def build_prompt(
    subject: str = "general",
    style: str = "flat_vector",
    detail_level: str = "standard",
    color_palette: str = "faithful",
    background: str = "keep",
    dialect: str = "edit_instruction",
    subject_focus: str = "",
    custom_palette: str = "",
    extra_instructions: str = "",
) -> tuple[str, str]:
    """Build (positive, negative) prompt. Pure function; shared by node and preview route."""
    return _assemble(
        _normalize(
            {
                "subject": subject,
                "style": style,
                "detail_level": detail_level,
                "color_palette": color_palette,
                "background": background,
                "dialect": dialect,
                "subject_focus": subject_focus,
                "custom_palette": custom_palette,
                "extra_instructions": extra_instructions,
            }
        )
    )


def _build_payload(params: dict[str, Any]) -> dict[str, Any]:
    """Normalize raw params and build the UI/preview payload. Single path for node and route."""
    n = _normalize(params)
    prompt, negative = _assemble(n)
    return {
        "prompt": prompt,
        "negative_prompt": negative,
        "est_tokens": estimate_tokens(prompt),
        "dialect": n["dialect"],
        "color_palette": n["color_palette"],
        "palette_label": "custom palette" if n["custom_names"] else n["color_palette"].replace("_", " "),
    }


def parse_preview_payload(data: Any) -> dict[str, Any]:
    """Sanitize untrusted JSON from the live-preview route and build the preview result."""
    return _build_payload(data if isinstance(data, dict) else {})


_REGISTERED_SERVERS: set[int] = set()


def register_prompt_routes(server_instance: Any = None) -> bool:
    """Register POST /pbn/preview_prompt once per server. Safe no-op outside a running ComfyUI server."""
    try:
        from aiohttp import web
    except ImportError:
        return False
    instance = server_instance
    if instance is None:
        try:
            from server import PromptServer
        except ImportError:
            return False
        instance = getattr(PromptServer, "instance", None)
    if instance is None or id(instance) in _REGISTERED_SERVERS:
        return False

    @instance.routes.post("/pbn/preview_prompt")
    async def _preview_prompt(request):
        try:
            data = await request.json()
        except Exception:
            data = {}
        return web.json_response(parse_preview_payload(data))

    _REGISTERED_SERVERS.add(id(instance))
    return True


class PBNPromptNode(io.ComfyNode):
    """Generates lineless flat-illustration prompts for upstream AI image-editing models paired with Paint By Number."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PBNPromptNode",
            display_name="Paint By Number Edit Prompt",
            category="image/process",
            description=(
                "Generates lineless flat-illustration prompts for upstream AI image-editing models "
                "(pair output with Paint By Number 'flat_art' preset)."
            ),
            has_intermediate_output=True,
            inputs=[
                io.Combo.Input(
                    "subject",
                    options=list(SUBJECTS),
                    default="general",
                    tooltip="Subject type: adds feature-preservation wording (faces, fur, landscape layers).",
                ),
                io.Combo.Input(
                    "style",
                    options=list(STYLES),
                    default="flat_vector",
                    tooltip="Flat medium and edge look. Independent of subject. Always lineless.",
                ),
                io.Combo.Input(
                    "detail_level",
                    options=list(DETAIL_LEVELS),
                    default="standard",
                    tooltip="Shape size and tonal stepping per hue: beginner (broad), standard, detailed (finer).",
                ),
                io.Combo.Input(
                    "color_palette",
                    options=list(COLOR_PALETTES),
                    default="faithful",
                    optional=True,
                    tooltip=(
                        "Hue family and color grade. Tighter families (analogous, duotone, monochrome, ...) "
                        "let Paint By Number use fewer pots. Ignored when custom_palette is set."
                    ),
                ),
                io.Combo.Input(
                    "background",
                    options=list(BACKGROUNDS),
                    default="keep",
                    optional=True,
                    tooltip="'keep' as is; 'simplify' to a few flat planes; 'solid_backdrop' one color (saves pots).",
                ),
                io.Combo.Input(
                    "dialect",
                    options=list(DIALECTS),
                    default="edit_instruction",
                    optional=True,
                    tooltip=(
                        "'edit_instruction': Flux Kontext / Qwen-Image-Edit / API editors. "
                        "'flux_natural': Flux.1 Dev img2img (prose, negative prompt ignored). "
                        "'diffusion_img2img': SDXL / SD1.5 tag-style img2img + ControlNet."
                    ),
                ),
                io.String.Input(
                    "subject_focus",
                    default="",
                    optional=True,
                    placeholder="e.g. both faces and the cake",
                    tooltip="Optional subject to keep sharp. Leading verbs like 'preserve' are normalized per dialect.",
                ),
                io.String.Input(
                    "custom_palette",
                    default="",
                    optional=True,
                    placeholder="e.g. acrylic_12, or #C8102E, Cadmium Red",
                    tooltip=(
                        "Optional physical paint set (same format as Paint By Number custom_palette) "
                        "or plain color names. Steers the editor toward those colors; overrides color_palette."
                    ),
                ),
                io.String.Input(
                    "extra_instructions",
                    default="",
                    optional=True,
                    placeholder="e.g. warm sunlit atmosphere",
                    tooltip="Optional freeform addition, placed before the lineless finish clause.",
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
        subject: str = "general",
        style: str = "flat_vector",
        detail_level: str = "standard",
        color_palette: str = "faithful",
        background: str = "keep",
        dialect: str = "edit_instruction",
        subject_focus: str = "",
        custom_palette: str = "",
        extra_instructions: str = "",
    ):
        payload = _build_payload(
            {
                "subject": subject,
                "style": style,
                "detail_level": detail_level,
                "color_palette": color_palette,
                "background": background,
                "dialect": dialect,
                "subject_focus": subject_focus,
                "custom_palette": custom_palette,
                "extra_instructions": extra_instructions,
            }
        )
        return io.NodeOutput(payload["prompt"], payload["negative_prompt"], ui={"pbn_prompt": [payload]})
