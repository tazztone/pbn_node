# pbn_node

ComfyUI custom node pack (V3 API, `image/process`) that turns a raster image into a
printable paint-by-number template: perceptually quantized palette, vector regions
with shared borders, numbered labels, SVG + raster + palette-chart outputs. Local only.
Single technical doc; `README.md` covers install.

Recommended workflow for complex photos:
`Load Image -> PBNPromptNode -> AI Image Edit -> PaintByNumberNode (preset="flat_art") -> PBNEvalNode`.

## Nodes

| Node (display name) | File | Role |
|---|---|---|
| `PaintByNumberNode` (Paint By Number) | `pbn_node.py` | Image(+priors) -> SVG, raster, palette chart, `PBN_DATA`. |
| `PBNEvalNode` (Paint By Number Eval) | `pbn_eval_node.py` | Local quality eval of `PBN_DATA`: score, report, overlay, suggested fixes. |
| `PBNPromptNode` (Paint By Number Edit Prompt) | `pbn_prompt_node.py` | Prompt generator for upstream AI pre-stylization. |

### PaintByNumberNode

Exact defaults/ranges/tooltips: `define_schema()` in `pbn_node.py`. Input groups and
non-obvious semantics:

- **Priors (all optional)**: `segmentation` (`auto`/`grayscale`/`rgb_packed`) splits color
  budget and makes boundaries hard barriers; `lineart` (+`invert_lineart`) biases toward flat
  albedo and attenuates smoothing across edges; `depth` (bright = near, `invert_depth`) and
  `normals` add silhouette/crease barriers; `detail_mask` protects fine features while
  simplifying background; `auto_saliency` estimates one when none wired. Each has a `*_strength`.
- **Core**: `num_colors` (`0` = auto elbow, cap 20), `simplification` (0.5–2.0), `output_mode`, `preset`.
- **Palette/color**: CIEDE2000 assignment + iterative merge, `chroma_weight`, `shadow_lift`,
  `material_weight`/`use_auto_albedo`, `custom_palette` (`acrylic_12`, `acrylic_24`, JSON, or
  `#RRGGBB, Name` lines; snapped via CIEDE2000, bypasses K-means).
- **Geometry/cleanup**: thin cleanup (`min_region_width`), `min_region_size` (`0` = auto-scale),
  `max_regions` (RAG cap), `smoothing_kernel_size` (`1` = bypass), `contrast_merge_thresh`
  (protects small high-contrast details; `0` = off), shared borders, Bézier smoothing,
  `use_bilateral`/`auto_preprocess`, `max_processing_size` (default 1600, `0` = native).
- **Print/labels**: `label_mode`, `numbers_density`, `use_leader_lines` (default `true`,
  groups nearby same-color callouts onto one shared number; skips tiny specks/hairlines),
  `print_line_color`, `print_stroke_width`, `colored_outline_opacity`, `print_width_cm` (emits
  `mm` SVG size, pixel `viewBox`).

**Presets** (`fast`, `balanced`, `portrait`, `flat_art`, `landscape`, `custom`): non-custom
presets overwrite preset-controlled widgets; `custom` leaves them untouched. Intent: `fast` =
no CIEDE2000/borders/Bézier; `balanced` = default; `portrait` = tighter merge, auto-albedo,
auto-saliency, small kernel; `flat_art` = no blur, kernel 1, low merge ΔE, crisp borders;
`landscape` = looser merge, bigger kernel. `PRESETS` (`pbn_node.py`) and `PBN_PRESETS`
(`js/pbn_preview.js`) must stay identical; tests enforce parity.

| Output | Type | Content |
|---|---|---|
| `IMAGE` | IMAGE | Raster in `output_mode`. |
| `SVG` | STRING | SVG; batch = first frame (UI payload carries all). |
| `COLOR_COUNT` | INT | Palette size; batch = first frame. |
| `PALETTE_CHART` | IMAGE | Numbered swatches, hex/RGB (or paint name), coverage %. |
| `COLORED_PREVIEW` | IMAGE | Unnumbered colored render. |
| `PBN_DATA` | PBN_DATA | `PBNBatchData` bundle for the eval node. |

### PBNEvalNode

Inputs: `pbn_data`, `strictness` (`lenient`/`balanced`/`print_ready`), `overlay_mode`
(`summary`/`color_error`/`paintability`/`gaps_and_edges`). Outputs: `DIAGNOSTIC_IMAGE`,
`REPORT` (PASS/WARN/FAIL, score breakdown, tweaks), `PASSED` (no `error` issues), `SCORE`
(batch minimum). Engine in `backend/evaluation/`:

- `metrics.py`: hole-aware fill/render coverage, area-weighted `label_coverage`, micro-region
  and inscribed-diameter sliver ratios, physical `mm` legibility (when `print_width_cm > 0`),
  palette duplicate/tiny-pot checks, CIEDE2000 fidelity (overall, chromatic, dark),
  `source_detail_loss`, `edge_violation_ratio`, `prior_warnings`, `input_flatness`.
- `advisor.py`: 2-stage rule engine. Stage 0 flags ignored/invalid priors (e.g.
  `INVERT_LINEART_NEEDED`); Stage A checks input style vs preset (flat vs photo); Stage B
  merges prioritized parameter fixes with guards (`custom_palette`, auto `k`), safe escalation
  caps, and a non-blocking `AI_PREPROCESS_TIP` for noisy photos. Score = Geometry 30 +
  Paintability 30 + Color 25 + Structure 15 (redistributed when no barriers).
- `overlay.py`: renders the four overlay modes with a metrics header.
- `js/pbn_preview.js`: status card + **Apply Suggested Settings** (follows `pbn_data` links
  through `Reroute`s; applies `preset` first, then overrides).

### PBNPromptNode

Generates always-lineless flat-illustration `PROMPT` / `NEGATIVE_PROMPT` (keeps ink
lines/text/numbers out of quantization). Inputs are orthogonal axes, each owning one concern:
`subject` (feature preservation), `style` (medium/edges), `detail_level` (shape size +
qualitative tonal stepping), `color_palette` (hue family), `background`, `dialect`, plus
optional `subject_focus`, `custom_palette`, `extra_instructions`. Clause text lives in uniform
`Clause(edit, natural, tags)` tables in `pbn_prompt_node.py`; lighting and the lineless finish are
stated once. Color count is deliberately **not** prompted (image models can't count bins;
K-means enforces `num_colors`); tight hue families and tonal stepping cluster colors so
K-means yields fewer, cleaner pots. `custom_palette` reuses `parse_custom_palette`
(`backend/utils/color.py`): paint names (or coarse hex color names) steer the editor and
override `color_palette`.

| Dialect | Target | Shape |
|---|---|---|
| `edit_instruction` | Flux Kontext, Qwen-Image-Edit, API editors | Imperative sentences; exclusions in prose. |
| `diffusion_img2img` | SDXL/SD1.5 + ControlNet | Comma tags, affirmative only; exclusions in `NEGATIVE_PROMPT`. |
| `flux_natural` | Flux.1 Dev img2img | Descriptive prose, no edit verbs, strictly positive framing (naming outlines/text/numbers makes T5/CLIP draw them). |

`build_prompt()` is the single source of truth; leading verbs in `subject_focus` are
normalized per dialect. Node and route share `_build_payload()` (normalized values).
Live preview: `js/pbn_prompt_preview.js` POSTs all live widget values (no hardcoded name
list) to `/pbn/preview_prompt` (registered once per server by `register_prompt_routes`,
called from `PBNExtension.on_load`, sanitized by `parse_preview_payload`); linked inputs
resolve only on run, so `onExecuted` delivers the exact `pbn_prompt` payload
(`has_intermediate_output=True`). Positional `widgets_values` changed in the axis rework.

## Pipeline and data contracts

```
IMAGE [B,H,W,C] -> PaintByNumberNode (presets, decode, batch loop)
  -> ImageProcessor.process_array
       1 Preprocess -> 2 Perception -> 3 Quantize -> 4 Segment -> 5 Vectorize -> 6 Finalize
  -> SVGResult -> PBNRenderer (raster) + SVG string + palette chart
```

Strictly linear: each stage consumes the previous result, never reaches backward. All
cross-stage contracts live in `backend/models.py`; `__post_init__` validates ranges up front.
`ImageProcessor` is reused across a batch; progress via `api.execution.set_progress` (1–6);
failures wrap in `ValueError`.

| Dataclass | Produced by | Purpose |
|---|---|---|
| `PerceptionInputs` | Node (+auto-albedo in Stage 3) | Priors, strengths, subject/background controls. |
| `ProcessingParameters` | Node | All scalar config incl. perception. |
| `ColorPalette` | Stage 3 | LAB colors, hex, size, optional names. |
| `RegionData` | Stage 4 | Polygons, region->color map, shared/frame borders, adjacency, label matrix. |
| `LabelData` | Stage 6 | Primary/extra/leader labels, font sizes, skipped regions. |
| `SVGResult` | Stage 6 | SVG, palette, regions, labels, quantized raster, borders, `working_size`. |
| `PBNFrameData` / `PBNBatchData` | Node | Per-frame eval bundle: result, params, 512 px thumb, flatness, barrier map, prior warnings. |

1. **Preprocess.** Median pre-filter (skipped with explicit lineart) + bilateral (skip via
   `use_bilateral=False`). `estimate_flatness` (tile-median interior LAB std, ≤1024 px)
   separates flat art from photos for `auto_preprocess` and eval. Depth/`detail_mask` adds a
   stronger background blur and a depth-guided filter band at occlusion silhouettes.
2. **Perception.** Resize priors; per-pixel max into one `barrier_map` (lineart,
   depth silhouettes, normal creases, depth creases only without normals, segmentation
   boundaries at fixed 0.9). Plain lineart is used when no segmentation/depth/normals exist.
3. **Quantize.** Optional lineart/albedo blending and Retinex auto-albedo (auto-skipped for
   flat art). Auto `k` via `kneed` over 2..20. Standard-CIELAB `k-means++` on a deterministic
   50k subsample with `chroma_weight`, non-destructive `shadow_lift` (final centers come from
   unlifted pixels), optional depth weighting; over-clusters before merge when `k >= 6`.
   Segmentation splits the color budget by area × priority (≥2 per segment). Assignment via
   unique-LAB lookup (CIEDE2000 or squared LAB), then iterative pixel-weighted palette merge
   below `ciede2000_merge_thresh`. `custom_palette` snaps directly instead.
4. **Segment.** AA-fringe cleanup; guided-filter majority-vote smoothing (barrier-attenuated,
   per-class with segmentation, finer kernel in `detail_mask`, coarser in background,
   contrast gate preserves coherent high-contrast features); barrier-aware thin-ribbon and
   diagonal-sliver cleanup; RAG priority-queue merge of small/narrow components by
   CIEDE2000 + edge + segmentation + depth cost (confetti damping drops the contrast
   exemption for repetitive dots); depth split of same-color regions; hole-preserving
   `RETR_CCOMP` polygons (`buffer(0)` repair); shared borders traced through a pixel-corner
   crack graph, one `LineString` per disconnected crack.
5. **Vectorize.** With `use_bezier_smooth` + `use_shared_borders`: `smooth_shared_partition`
   simplifies each shared chain once (barrier-adaptive tolerance), junction/corner-pinned
   Chaikin, `polygonize`, and caches the control partition so Stage 6 emits exact
   junction-pinned quadratic B-spline (`Q`) paths. Otherwise Visvalingam-Whyatt
   (`O(N log N)`, resolution-independent tolerance, barrier-weighted) + optional Catmull-Rom
   Bézier; holes simplified, invalid results fall back. Ids renumbered from 1.
6. **Finalize.** Prune unused colors; sort palette (achromatics light->dark, then 15° hue
   buckets); remap indices so labels and chart rows agree. Labels: `polylabel` (100 ms timeout,
   centroid fallback) or `centroid`; avoid barriers/edges/collisions (ridge nudge -> tiny font
   -> skip); `leader_labels` for medium-small survivors (skips tiny specks/hairlines; nearby
   same-color callouts group onto one shared hub number with deduplicated text); `extra_labels`
   in large regions when `numbers_density > 0`. SVG: tight viewBox, color-grouped `evenodd`
   paths, palette coverage comment, labels print `color_index + 1`.

## Rendering and ComfyUI integration

`PBNRenderer` redraws `SVGResult` at original resolution (vector-scaling polygons, borders,
labels when `max_processing_size` downscaled). Raster and SVG evolve independently.

| Mode | Raster | SVG |
|---|---|---|
| `colored` | 2× supersampled fills, labels, optional faint outlines. | Fills + labels; strokes match fills (no AA gaps). |
| `outline` | White bg, `print_line_color` outlines, labels. | White fills + line-color boundaries. |
| `quantized` | Raw quantized raster, no renderer. | Still from vector result. |
| `print_svg` | Outline raster + deduped shared borders + frame. | Primary print artifact. |

`COLORED_PREVIEW` = `colored` with `draw_labels=False`. `PALETTE_CHART` = fixed 512 px width.

- `execute()` builds `ProcessingParameters`, applies the preset, loops frames with shared
  `ImageProcessor`/`PBNRenderer`. Shorter prior batches reuse the last frame; charts are padded
  to the tallest before stacking.
- Decoding validates priors: raw-image passthroughs, wrong-polarity or dense continuous-tone
  lineart are ignored with a warning and recorded in `prior_warnings`. Lineart/depth
  normalized to [0,1] (optional invert); normals clipped to [0,1] RGB; segmentation packed as
  grayscale ids or 24-bit RGB.
- SVGs written to ComfyUI temp dir, SHA-256 content-addressed (16 hex chars), exclusive-create,
  thread pool.
- `js/pbn_preview.js`: inline SVG preview with clickable swatches (highlights
  `data-color-index`), "Copy to `custom_palette`", bidirectional preset sync (resets
  `min_region_size` to `0` on non-`custom` preset), plus the eval card above. `js/pbn_prompt_preview.js` owns the prompt node preview.

## Repository layout

```
pbn_node/
├── __init__.py              # V3 extension entry
├── pbn_node.py              # Schema, decoding, presets, batch loop
├── pbn_eval_node.py         # Eval node
├── pbn_prompt_node.py       # Prompt node
├── pbn_pipeline.py          # ImageProcessor (6 stages)
├── pbn_renderer.py          # Raster adapter over SVGResult
├── backend/
│   ├── models.py            # Shared dataclasses
│   ├── palette_chart.py
│   ├── evaluation/          # metrics, advisor, overlays
│   ├── preprocessing/  quantization/  segmentation/
│   ├── vectorization/  labeling/  svg_generation/  utils/
├── js/pbn_preview.js        # SVG preview, eval card, preset sync
├── js/pbn_prompt_preview.js # Prompt node live preview
├── example_inputs/
└── tests/                   # conftest.py, mock_comfyui.py, run_tests.py, unit/, integration/, quality/
```

## Testing and development

Always run through the wrapper so ComfyUI mocks load first (`../../venv` assumes the repo
sits in `ComfyUI/custom_nodes/`):

```bash
../../venv/bin/python tests/run_tests.py              # unit + integration
../../venv/bin/python tests/run_tests.py --all        # + quality benchmarks
../../venv/bin/python tests/run_tests.py --quality    # quality only
../../venv/bin/python tests/run_tests.py unit/ -v     # one suite
```

`tests/conftest.py` installs `folder_paths`/`comfy`/`comfy_api` mocks and puts the parent
dir on `sys.path` (import `pbn_node.backend...`). `tests/pytest.ini` overrides ComfyUI's
config and declares `unit`/`integration`/`quality` markers.

**Quality suite** (`tests/quality/metrics.py` wraps `backend/evaluation/metrics.py`).
Guards: fill coverage > 97%, render coverage > 99%, label coverage > 85%, renderer delta
(`render − fill`) < 5 pp, plus per-color-count speck limits (adaptive threshold
`0.016 / requested_colors × pixels`). Skips if `example_inputs/boat.webp` is missing.
`simplification` cliff: `0.5` ~lossless, `1.0` recommended edge, `1.5` renderer must seal
~10 pp, `2.0` > 14 pp (unsafe for print registration).

```bash
../../venv/bin/python tests/quality/render_report.py                 # HTML report
../../venv/bin/python tests/quality/render_report.py --llm-review --api-key KEY
../../venv/bin/python tests/quality/quick_iteration.py --sweep --tag grid_v1
```

Reports in `tests/quality/output/`; LLM reviews cached in `tests/quality/.llm_cache.json`.

Dev: `uvx ruff check .`, `uvx ruff format .`, `uvx mypy .`, `pre-commit install`.
Deps: `numpy`, `opencv-python`, `scikit-image`, `scikit-learn`, `kneed`, `shapely`,
`networkx`, `scipy` (transitive), `pytest`.

## Design rules

- Stages are one-way; cross-stage data lives in `backend/models.py`.
- Scale thresholds by resolution or color count; no single-size pixel constants.
- Region identity != color identity: labels are `color_index + 1`, so islands share a number.
- Raster and SVG are independent adapters over `SVGResult`.
- Per-execution state only; no tensor cache survives a call.
- Presets are duplicated in Python and JS; change both together.

## Roadmap

- In-node color merge/split sliders (swatch highlight and copy-to-`custom_palette` exist).
- Tighten speck-ratio guards toward 0.30 as small-region merging improves.
- Research: SAM 3.1 / DA3 / Sapiens2 masks for semantic priority; DexiNed/HED edges.

Retired (don't reintroduce without new evidence): SLIC superpixels, Mediapipe content-aware
protection, normal-map-guided SLIC, Sapiens body-part priority.
