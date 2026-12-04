import numpy as np

from ..models import ColorPalette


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


def prune_and_sort_palette(
    palette: ColorPalette, region_colors: dict[int, int]
) -> tuple[ColorPalette, dict[int, int]]:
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

    new_palette = ColorPalette(
        colors=palette.colors[ordered_old_indices],
        hex_colors=[palette.hex_colors[i] for i in ordered_old_indices],
        color_count=len(ordered_old_indices),
    )
    new_region_colors = {rid: old_to_new[cid] for rid, cid in region_colors.items() if cid in old_to_new}
    return new_palette, new_region_colors
