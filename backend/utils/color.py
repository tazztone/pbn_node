import json
import re

import cv2
import numpy as np

from ..models import ColorPalette

PAINT_PALETTE_PRESETS: dict[str, list[tuple[str, str]]] = {
    "acrylic_12": [
        ("#f4f4f0", "Titanium White"),
        ("#1c1c1e", "Mars Black"),
        ("#d22630", "Cadmium Red"),
        ("#9b1b30", "Alizarin Crimson"),
        ("#f2c716", "Cadmium Yellow"),
        ("#c8963e", "Yellow Ochre"),
        ("#1e3a8a", "Ultramarine Blue"),
        ("#2a85c7", "Cerulean Blue"),
        ("#136f4a", "Phthalo Green"),
        ("#537d3d", "Sap Green"),
        ("#a04628", "Burnt Sienna"),
        ("#4a3222", "Burnt Umber"),
    ],
    "acrylic_24": [
        ("#f4f4f0", "Titanium White"),
        ("#e8dfd1", "Unbleached Titanium"),
        ("#9ca3af", "Neutral Gray"),
        ("#1c1c1e", "Mars Black"),
        ("#fef08a", "Lemon Yellow"),
        ("#f2c716", "Cadmium Yellow"),
        ("#f59e0b", "Cadmium Orange"),
        ("#c8963e", "Yellow Ochre"),
        ("#b47b44", "Raw Sienna"),
        ("#a04628", "Burnt Sienna"),
        ("#6b4c35", "Raw Umber"),
        ("#4a3222", "Burnt Umber"),
        ("#e04f3e", "Vermilion"),
        ("#d22630", "Cadmium Red"),
        ("#9b1b30", "Alizarin Crimson"),
        ("#c0267d", "Quinacridone Magenta"),
        ("#f4a4b8", "Portrait Pink"),
        ("#5b2c6f", "Dioxazine Purple"),
        ("#1e3a8a", "Ultramarine Blue"),
        ("#1d4ed8", "Cobalt Blue"),
        ("#2a85c7", "Cerulean Blue"),
        ("#0f766e", "Phthalo Turquoise"),
        ("#136f4a", "Phthalo Green"),
        ("#537d3d", "Sap Green"),
    ],
}

_HEX_TOKEN_RE = re.compile(r"(?:^|[^0-9a-fA-F])#([0-9a-fA-F]{6})(?:$|[^0-9a-fA-F])")
_EXACT_HEX_RE = re.compile(r"^#?([0-9a-fA-F]{6})$")


def _normalize_hex(token: str) -> str | None:
    m = _EXACT_HEX_RE.match(token.strip())
    return f"#{m.group(1).lower()}" if m else None


def parse_custom_palette(spec: str) -> tuple[np.ndarray, list[str], list[str | None]]:
    """
    Parse a custom/physical paint palette specification into
    (cv_lab_centers_float32, hex_colors, names).

    Supports:
    - Built-in preset names ('acrylic_12', 'acrylic_24')
    - JSON: list of hex strings, list of {'hex'/'color', 'name'} dicts, or {name: hex} dict
    - Line/semicolon-separated text: '#RRGGBB, Paint Name', 'Paint Name: #RRGGBB', or '#RRGGBB'
    """
    text = spec.strip()
    if not text:
        raise ValueError("custom_palette must contain at least 2 valid #RRGGBB colors")

    entries: list[tuple[str, str | None]] = []
    preset_key = text.lower()
    if preset_key in PAINT_PALETTE_PRESETS:
        entries = [(hx.lower(), name) for hx, name in PAINT_PALETTE_PRESETS[preset_key]]
    elif text[0] in "[{":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in custom_palette: {exc}") from exc

        if isinstance(data, list):
            for item in data:
                if isinstance(item, str):
                    hx = _normalize_hex(item)
                    if hx:
                        entries.append((hx, None))
                elif isinstance(item, dict):
                    raw_hx = item.get("hex") or item.get("color") or ""
                    hx = _normalize_hex(str(raw_hx))
                    if hx:
                        raw_name = item.get("name")
                        name = str(raw_name).strip() if raw_name is not None else None
                        entries.append((hx, name or None))
        elif isinstance(data, dict):
            for k, v in data.items():
                ks, vs = str(k).strip(), str(v).strip()
                hk = _normalize_hex(ks)
                hv = _normalize_hex(vs)
                if hv:
                    entries.append((hv, ks or None))
                elif hk:
                    entries.append((hk, vs or None))
    else:
        raw_lines = re.split(r"[\r\n;]+", text)
        for line in raw_lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("//"):
                continue
            hex_matches = list(_HEX_TOKEN_RE.finditer(stripped))
            if len(hex_matches) > 1:
                for m in hex_matches:
                    entries.append((f"#{m.group(1).lower()}", None))
                continue
            if len(hex_matches) == 1:
                m = hex_matches[0]
                hx = f"#{m.group(1).lower()}"
                # Remove the matched #RRGGBB token and clean remaining text as optional paint name
                start = stripped.find(f"#{m.group(1)}")
                rem = (stripped[:start] + stripped[start + 7 :]).strip(" ,:-|\t")
                entries.append((hx, rem or None))
                continue
            # Also handle bare 6-char hex tokens separated by commas/spaces
            tokens = [t.strip() for t in re.split(r"[,\s]+", stripped) if t.strip()]
            for tok in tokens:
                hx = _normalize_hex(tok)
                if hx:
                    entries.append((hx, None))

    # Deduplicate by normalized hex, keeping first non-empty name
    dedup_hex: list[str] = []
    dedup_names: list[str | None] = []
    seen: dict[str, int] = {}
    for hx, name in entries:
        if hx in seen:
            idx = seen[hx]
            if dedup_names[idx] is None and name:
                dedup_names[idx] = name
        else:
            seen[hx] = len(dedup_hex)
            dedup_hex.append(hx)
            dedup_names.append(name)

    if len(dedup_hex) < 2:
        raise ValueError("custom_palette must contain at least 2 valid #RRGGBB colors")

    bgr = np.array(
        [[int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16)] for h in dedup_hex],
        dtype=np.uint8,
    ).reshape(1, -1, 3)
    centers_lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0].astype(np.float32)
    return centers_lab, dedup_hex, dedup_names


def cv_to_std_lab(lab: np.ndarray) -> np.ndarray:
    """
    Convert OpenCV LAB (L: 0-255, a: 0-255, b: 0-255) to standard LAB
    (L: 0-100, a: -128-127, b: -128-127).
    """
    std = np.zeros_like(lab, dtype=np.float32)
    std[..., 0] = lab[..., 0] * 100.0 / 255.0
    std[..., 1] = lab[..., 1] - 128.0
    std[..., 2] = lab[..., 2] - 128.0
    return std


def std_to_cv_lab(std_lab: np.ndarray) -> np.ndarray:
    """
    Convert standard LAB (L: 0-100, a: -128-127, b: -128-127) to OpenCV LAB
    (L: 0-255, a: 0-255, b: 0-255).
    """
    cv_lab = np.empty_like(std_lab, dtype=np.float32)
    cv_lab[..., 0] = np.clip(std_lab[..., 0] * 2.55, 0.0, 255.0)
    cv_lab[..., 1] = np.clip(std_lab[..., 1] + 128.0, 0.0, 255.0)
    cv_lab[..., 2] = np.clip(std_lab[..., 2] + 128.0, 0.0, 255.0)
    return cv_lab


def prune_and_sort_palette(palette: ColorPalette, region_colors: dict[int, int]) -> tuple[ColorPalette, dict[int, int]]:
    """
    Prune palette entries with zero surviving regions and sort remaining colors
    perceptually: achromatics (C* < 10) light-to-dark first, then chromatics
    grouped by LAB hue angle (15-degree buckets) and light-to-dark within each bucket.
    Remaps region_colors values to contiguous 0..M-1 indices.
    """
    if palette.color_count == 0 or not region_colors:
        return palette, dict(region_colors)

    used = sorted({c for c in region_colors.values() if 0 <= c < palette.color_count})
    if not used:
        return palette, dict(region_colors)

    std_lab = cv_to_std_lab(palette.colors[used])
    lightness = std_lab[:, 0]
    a_chan = std_lab[:, 1]
    b_chan = std_lab[:, 2]
    chroma = np.hypot(a_chan, b_chan)
    hue = (np.degrees(np.arctan2(b_chan, a_chan)) + 360.0) % 360.0

    def _sort_key(pos: int) -> tuple[int, float, float, float]:
        if chroma[pos] < 10.0:
            return (0, -float(lightness[pos]), 0.0, 0.0)
        return (1, float(int(hue[pos] // 15.0)), -float(lightness[pos]), float(hue[pos]))

    order = sorted(range(len(used)), key=_sort_key)
    ordered_old_indices = [used[pos] for pos in order]
    old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(ordered_old_indices)}

    new_names = [palette.names[i] for i in ordered_old_indices] if palette.names is not None else None
    new_palette = ColorPalette(
        colors=palette.colors[ordered_old_indices],
        hex_colors=[palette.hex_colors[i] for i in ordered_old_indices],
        color_count=len(ordered_old_indices),
        names=new_names,
    )
    new_region_colors = {rid: old_to_new[cid] for rid, cid in region_colors.items() if cid in old_to_new}
    return new_palette, new_region_colors
