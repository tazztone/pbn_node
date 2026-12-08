# pbn_node

`pbn_node` is a ComfyUI custom node (V3 API) that turns a raster image into a
printable paint-by-number template: a perceptually quantized palette, vector
regions with shared borders, numbered labels, and matching SVG, raster, and
palette-chart outputs. Everything runs locally.

This is the project's single technical document. `README.md` is a short
pointer; usage, internals, testing, and roadmap live here.

## At a glance

| Area | Implementation |
|---|---|
| Runtime | Python 3.10+, ComfyUI V3 node API |
| Color | LAB K-means, CIEDE2000 assignment and palette merge, perceptual sort |
| Geometry | Shapely polygons, pixel-corner shared borders, Visvalingam-Whyatt simplification |
| Perception | Optional segmentation, lineart, depth, and surface-normal priors |
| Output | SVG, colored/outline raster, palette chart, unnumbered preview |
| Tests | pytest with mocked ComfyUI modules and a quality-metrics suite |

## Install and run

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/tazztone/pbn_node
pip install -r pbn_node/requirements.txt
```

Restart ComfyUI. The node appears under `image/process` as **Paint By Number**.
It accepts ComfyUI `IMAGE` tensors and supports batches.

## Node interface

### Source and perception inputs

| Input | Default | Effect |
|---|---|---|
| `image` | required | Source RGB image batch. |
| `segmentation` | none | Optional class map. Splits the color budget per segment and makes segment boundaries hard barriers. |
| `segmentation_format` | `auto` | `auto`, `grayscale` (0–N class ids), or `rgb_packed` (each unique RGB value is a class). |
| `lineart` | none | Optional edge map (Canny, HED, SoftEdge, …). Biases quantization toward flat albedo near edges and attenuates smoothing across them. |
| `lineart_strength` | `0.7` | Edge barrier strength, `0.0`–`1.0`. |
| `invert_lineart` | `false` | Invert the edge map for black lines on white. |
| `depth` | none | Optional depth map, bright = near. Sharpens silhouettes and adds depth barriers. |
| `depth_strength` | `0.7` | Depth influence on preprocessing, segmentation, and barriers, `0.0`–`1.0`. |
| `invert_depth` | `false` | Invert the depth map when near objects are dark. |
| `normals` | none | Optional tangent-space normal map. Preserves creases where depth is continuous. |
| `normals_strength` | `0.5` | Normal-crease influence, `0.0`–`1.0`. |
| `detail_mask` | none | Optional spatial importance mask (e.g. FaceDetailer, SAM2). Protects fine features while simplifying background. |
| `detail_strength` | `0.8` | Spatial detail protection strength, `0.0`–`1.0`. |
| `auto_saliency` | `false` | Estimate focal importance via fast Spectral Residual + LAB saliency when no `detail_mask` is wired. |

### Core controls

| Input | Default | Effect |
|---|---|---|
| `num_colors` | `24` | Paint-pot count. `0` selects `k` automatically (elbow method, capped at 20). |
| `simplification` | `1.0` | Contour detail, `0.5`–`2.0`. Higher values are easier to paint and lose detail. |
| `output_mode` | `colored` | `colored`, `outline`, `quantized`, or `print_svg`. |
| `preset` | `balanced` | `fast`, `balanced`, `portrait`, `flat_art`, `landscape`, or `custom`. |

### Advanced controls

| Input | Default | Effect |
|---|---|---|
| `use_ciede2000` | `true` | Use perceptual CIEDE2000 for pixel-to-palette assignment; otherwise squared LAB distance. |
| `use_palette_merge` | `true` | Merge perceptually close palette entries iteratively. |
| `ciede2000_merge_thresh` | `10.0` | Merge threshold in ΔE, `2.0`–`20.0`. Higher values condense the palette more. |
| `use_thin_cleanup` | `true` | Merge thin ribbon regions that are hard to paint. |
| `min_region_width` | `5` | Minimum ribbon width in pixels, `2`–`20`. |
| `use_shared_borders` | `true` | Emit one shared boundary instead of two overlapping strokes; also seals raster gaps. |
| `label_mode` | `polylabel` | `polylabel` (widest interior point) or `centroid` (faster, may fall outside concave shapes). |
| `use_bezier_smooth` | `false` | Fit Catmull-Rom cubic Béziers to simplified contours. |
| `subject_priority` | `2.0` | Weight multiplier for non-background segments, `1.0`–`5.0`. Also scales depth foreground weighting. |
| `material_weight` | `0.5` | Albedo blend weight during quantization. `1.0` = pure albedo, `0.0` = original image. |
| `edge_influence` | `0.3` | How strongly lineart pushes quantizer input toward flat albedo near edges, `0.0`–`1.0`. |
| `use_auto_albedo` | `false` | Estimate shadow-free albedo with multiscale Retinex. |
| `auto_preprocess` | `false` | Adapt bilateral blur strength automatically to input flatness (lighter blur on flat art, full denoising on photos). |
| `smoothing_kernel_size` | `9` | Majority-vote kernel size, odd, `1`–`21` (`1` = bypass Stage 4 majority smoothing). |
| `min_region_size` | `0` | Minimum region area in pixels. `0` auto-scales to image resolution. |
| `max_regions` | `0` | Optional maximum region count cap (`0` = unlimited); merges cheapest low-importance regions via RAG. |
| `print_line_color` | `#888888` | Hex color for outlines and numbers in `outline` / `print_svg` modes (light gray lets pale paint cover lines easily). |
| `print_stroke_width` | `0.8` | Stroke width for outlines in `outline` / `print_svg` modes, `0.2`–`5.0`. |
| `custom_palette` | `""` | Optional fixed physical paint set (`acrylic_12`, `acrylic_24`, JSON, or `#RRGGBB, Name` lines) snapped via CIEDE2000. |
| `numbers_density` | `1.0` | Controls repeated number labels inside large/winding regions (`0` = max 1 label/region; `1.0` = balanced; up to `3.0`). |
| `max_processing_size` | `1600` | Normalizes internal processing long edge (`0` = native). Keeps 1.5K stylized art at native pixels while normalizing 3K–4K photos and vector-rendering raster outputs at full input resolution. |
| `print_width_cm` | `0.0` | Optional physical print width in cm (`0` = pixel units); emits exact `mm` SVG `width`/`height` while keeping pixel `viewBox`. |
| `chroma_weight` | `1.25` | Scales standard CIELAB `a*`/`b*` axes during K-means (`0.5`–`3.0`) so small saturated accents win palette slots over near-duplicate neutrals. |
| `shadow_lift` | `0.25` | Non-destructive gamma toe-lift (`0.0`–`1.0`) applied only during K-means clustering to separate dark tones while keeping final paint colors faithful. |
| `colored_outline_opacity` | `0.25` | Opacity of faint 1px shared-border outlines in numbered `colored` mode (`0.0`–`1.0`); `COLORED_PREVIEW` stays clean (`0.0`). |
| `use_bilateral` | `true` | Apply Stage 1 bilateral blur. Disable (`false`) for crisp pre-stylized/cel-shaded art. |
| `contrast_merge_thresh` | `0.0` | CIELAB ΔE gate (`0.0`–`60.0`) protecting small high-contrast details (eyes, eyebrows, hair highlights) from blind area/width merging (`0` = off). |

### Presets

Non-custom presets overwrite the preset-controlled widgets; `custom` leaves
manual values untouched. The JavaScript preview duplicates this table, so
update both `PRESETS` in `pbn_node.py` and `PBN_PRESETS` in `js/pbn_preview.js`.

| Preset | CIEDE2000 | Merge ΔE | Thin cleanup / min width | Shared borders | Label mode | Bézier | Auto-albedo | Bilateral / Auto-prep | Auto-saliency | Smooth kernel | Contrast gate ΔE | Shadow lift |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `fast` | off | 10.0 | off / 5 | off | centroid | off | off | on / off | off | 9 | 0.0 | 0.25 |
| `balanced` | on | 10.0 | on / 5 | on | polylabel | on | off | on / on | off | 9 | 32.0 | 0.25 |
| `portrait` | on | 7.0 | on / 4 | on | polylabel | on | on | on / on | on | 7 | 30.0 | 0.25 |
| `flat_art` | on | 5.0 | off / 3 | on | polylabel | on | off | off / off | off | 1 | 36.0 | 0.25 |
| `landscape` | on | 11.0 | on / 6 | on | polylabel | on | off | on / on | off | 11 | 0.0 | 0.25 |
| `custom` | unchanged | unchanged | unchanged | unchanged | unchanged | unchanged | unchanged | unchanged | unchanged | unchanged | unchanged | unchanged |

### Outputs

| Output | Type | Content |
|---|---|---|
| `IMAGE` | IMAGE | Raster in the selected `output_mode`. |
| `SVG` | STRING | SVG document. For batches, the string is the first frame; the UI preview carries all frames. |
| `COLOR_COUNT` | INT | Palette size. For batches, the first frame. |
| `PALETTE_CHART` | IMAGE | Printable numbered swatches with hex and RGB values. |
| `COLORED_PREVIEW` | IMAGE | Unnumbered colored render of the final regions. |
| `PBN_DATA` | PBN_DATA | Structured per-frame result bundle (`PBNBatchData`) for **Paint By Number Eval**. |

## Evaluation node (`PBNEvalNode`)

`PBNEvalNode` (`pbn_eval_node.py`, registered under `image/process` as **Paint By Number Eval**)
evaluates `PBN_DATA` locally via `backend/evaluation/` without external APIs or double-wiring the source image.

### Inputs and outputs

| Socket | Direction | Type | Purpose |
|---|---|---|---|
| `pbn_data` | Input | `PBN_DATA` | Bundle from `PaintByNumberNode` (`SVGResult`, active `ProcessingParameters`, 512 px source thumbnail, input flatness, barrier map). |
| `strictness` | Input | COMBO | Threshold profile: `lenient`, `balanced` (default), or `print_ready`. |
| `overlay_mode` | Input | COMBO | `summary` (gaps + unlabeled + slivers), `color_error` (CIEDE2000 heatmap), `paintability` (region comfort map), or `gaps_and_edges`. |
| `DIAGNOSTIC_IMAGE` | Output | IMAGE | Annotated BGR/RGB diagnostic overlay batch. |
| `REPORT` | Output | STRING | Verdict (`PASS`/`WARN`/`FAIL`), 0–100 score breakdown, metrics, and suggested tweaks. |
| `PASSED` | Output | BOOLEAN | `True` when zero `error`-severity issues exist. |
| `SCORE` | Output | INT | Minimum 0–100 quality score across the batch. |

### Evaluation engine (`backend/evaluation/`)

- **`metrics.py`** computes hole-aware `fill_coverage` and `render_coverage` in `working_size`,
  `micro_region_ratio` (aligned to `max(100, pixels / 10000)`), inscribed-diameter `thin_sliver_ratio`,
  physical `mm` print legibility (when `print_width_cm > 0`), palette duplicate/tiny-pot checks,
  source CIEDE2000 fidelity (overall, chromatic `C* > 35`, and dark `L* < 30`),
  high-contrast `source_detail_loss` (gradient attenuation + ΔE on strong source edges),
  `edge_violation_ratio`, `prior_warnings`, and `input_flatness` (4×4 tile-median interior 5×5 LAB std).
- **`advisor.py`** applies a 2-stage conflict-resolved rule engine: Stage 0 surfaces
  `INVERT_LINEART_NEEDED` (suggesting `invert_lineart`), `INVALID_LINEART_PRIOR`, or `INVALID_PRIOR`
  when a bypassed/continuous-tone/wrong-polarity prior is ignored; Stage A checks input-style vs preset alignment
  (`flat_art >= 0.62` vs photo smoothing `< 0.35`); and Stage B merges targeted parameter fixes by
  priority with mode guards (`custom_palette` and auto `k`), `DETAIL_OVER_SMOOTHED` / `OVERSIZED_MIN_REGION`
  checks, safe escalation caps (`min_region_width <= 6`, `smoothing_kernel_size <= 11`, `min_region_size <= 240`),
  and a non-blocking `AI_PREPROCESS_TIP` (`info`) when noisy photos (`< 0.35`) trigger quality warnings.
  Scores decompose into Geometry (30), Paintability (30), Color (25), and Structure (15, redistributed when no barriers exist).
- **`overlay.py`** renders the 4 diagnostic overlay modes with a metrics header bar.
- **`js/pbn_preview.js`** renders an inline `PBNEvalNode` status card and a 1-click
  **Apply Suggested Settings** button that traverses `pbn_data` links (including `Reroute`s) to
  update the upstream `PaintByNumberNode` (`preset` applied first, then overrides).

## Prompt helper (`PBNPromptNode`) & 2-stage AI workflow

`PBNPromptNode` (`pbn_prompt_node.py`, registered under `image/process` as **Paint By Number Edit Prompt**)
generates lineless flat-illustration prompts (`PROMPT` and `NEGATIVE_PROMPT`) for upstream AI image-editing
models (Flux Kontext, Qwen-Image-Edit, API editors, or SDXL/Flux img2img) across 6 styles
(`flat_gouache`, `portrait`, `landscape`, `bold_poster`, `pet_animal`, `cel_shaded`), 3 detail levels
(`beginner`, `standard`, `detailed`), 3 dialects, a `color_palette` control, and a `background` control
(`keep`, `simplify`, `solid_backdrop`), with `no_outlines=True` preventing black ink lines, text, or numbers from
corrupting quantization.

Color count is deliberately **not** prompted: image models cannot count palette bins, and Paint By Number's
K-means already enforces `num_colors`. Instead the prompt clusters colors by language models understand:
`color_palette` sets the hue/tint family (`natural_clustered`, `analogous`, `harmonious_muted`, `warm_earthy`,
`cool_nordic`, `pastel_tints`, `vintage_screenprint`, `duotone`, `monochrome`), and `detail_level` sets tonal
value steps per hue (2-3 / 3-4 / finer). Tighter hue/value clusters give K-means fewer, cleaner pots.

| Dialect | Target | Shape |
|---|---|---|
| `edit_instruction` | Flux Kontext, Qwen-Image-Edit, API editors | Imperative sentences; exclusions stated in prose. |
| `diffusion_img2img` | SDXL / SD1.5 img2img + ControlNet | Comma-joined affirmative tags only (CLIP ignores "no"); exclusions live in `NEGATIVE_PROMPT`. |
| `flux_natural` | Flux.1 Dev img2img | Descriptive prose, no edit verbs; exclusions in positive prose since negatives are ignored. |

`build_prompt()` in `pbn_prompt_node.py` is the single source of truth. `subject_focus` is cleaned of trailing
punctuation and placed right after the style clause. `background` is the last input so saved workflows keep
their positional `widgets_values` (`color_palette` replaced the former `num_colors` slot; old saved nodes need
that widget re-set once).

**Live preview.** `js/pbn_preview.js` adds a non-serialized DOM widget to the node: prompt text, collapsible
negative prompt (auto-open for `diffusion_img2img`), color-palette and rough token pills (amber above 75 tokens
for `diffusion_img2img`), and Copy buttons with a non-HTTPS clipboard fallback. It POSTs widget values to
`/pbn/preview_prompt` (registered in `PBNExtension.on_load`, payload sanitized by `parse_preview_payload`) and
re-renders on widget edit (debounced), workflow load, and link changes. Linked inputs resolve only on run, so the
badge reads `Linked: run to resolve` until `onExecuted` delivers the exact `pbn_prompt` UI payload
(`has_intermediate_output=True`; the node is not an output root).

Recommended workflow for complex photos:
`Load Image -> PBNPromptNode -> AI Image Edit Node -> PaintByNumberNode (preset='flat_art', no lineart needed) -> PBNEvalNode`.

## Data flow

```
IMAGE tensors [B, H, W, C]
        │
        ▼
PaintByNumberNode          presets, tensor decoding, batch loop
        │
        ▼
ImageProcessor.process_array
        │
        ├─ Stage 1  Preprocess        bilateral + optional depth-guided silhouettes
        ├─ Stage 2  Perception        normalize priors, build structural barrier map
        ├─ Stage 3  Quantize          ColorPalette, quantized BGR, 1-based color ids
        ├─ Stage 4  Segment           RegionData (polygons, borders, adjacency)
        ├─ Stage 5  Vectorize         simplified polygons, borders, renumbered ids
        └─ Stage 6  Finalize          labels, palette sort, SVGResult
        │
        ▼
SVGResult ──► PBNRenderer (raster)  +  SVG string  +  palette chart
```

The pipeline is strictly linear: each stage consumes the previous stage's
result and never reaches backward. All cross-stage contracts live in
`backend/models.py`.

| Dataclass | Produced by | Purpose |
|---|---|---|
| `PerceptionInputs` | Node; auto-albedo added in Stage 3 | Optional priors plus influence weights and subject/background controls. |
| `ProcessingParameters` | Node | All scalar processing configuration, including perception. |
| `ColorPalette` | Stage 3 | LAB colors, hex strings, and palette size. |
| `RegionData` | Stage 4 | `{region_id: Polygon}`, color-index map, shared-border `LineString`s, adjacency graph, and raster label matrix. |
| `LabelData` | Stage 6 | Interior label positions, extra labels, leader/callout labels, font sizes, and skipped regions. |
| `SVGResult` | Stage 6 | SVG, palette, timings, regions, labels, quantized raster, region colors, and shared borders. |

`PerceptionInputs.__post_init__` and `ProcessingParameters.__post_init__`
validate weights and ranges before work starts.

## Pipeline stages

`ImageProcessor` keeps one instance of each module and reuses it for every
frame in an execution. `process_array()` reports progress through
`api.execution.set_progress` (1–6) and wraps failures in a `ValueError`.

### Stage 1 — Preprocessing

A rank-order median pre-filter (`k=3`, skipped when an explicit `lineart` prior is
active so thin edges remain crisp) followed by a bilateral filter (`d=15`,
color/space σ `100`) flattens repeating textures while keeping structural edges and 3px+ facial features.
Optional CLAHE is available through `use_clahe` on `ProcessingParameters` but is
not a node widget. `Preprocessor.estimate_flatness` measures 4×4 tile-median interior 5×5 LAB std
(excluding step edges) at `<= 1024 px` so `auto_preprocess` and `PBNEvalNode` separate flat illustrations from photos.

When depth or `detail_mask` is present, far/low-detail background pixels receive
a second stronger bilateral pass before silhouette and focal sharpening. Around
depth discontinuities, a guided filter of the original image (guided by depth)
replaces the bilateral result in a band around depth jumps so foreground and
background colors do not bleed across occlusion silhouettes.

### Stage 2 — Perception

Priors are resized to the image and combined into one structural
`barrier_map` with per-pixel maximum:

- lineart × `lineart_strength`
- depth silhouettes × `depth_strength`
- normal creases × `normals_strength`
- depth creases at `0.35 × depth_strength`, only when no normal map is supplied
- segmentation boundaries at fixed strength `0.9`

The barrier map is the edge map for segmentation and for label exclusion. When
none of segmentation, depth, or normals is supplied, plain lineart is used
instead.

### Stage 3 — Color quantization

1. **Input blending.** With lineart and `edge_influence > 0`, pixels are blended
   toward the albedo map (or a median-blurred image when no albedo exists). With
   `use_auto_albedo`, multiscale Retinex computes a shadow-free albedo first
   (automatically skipped when pre-Stage-1 `input_flatness >= 0.60` so flat art keeps exact colors).
   When an albedo exists, it is also blended at `material_weight` for
   clustering.
2. **k selection.** An explicit `num_colors` is clamped to at least 2. Auto mode
   uses a deterministic sample and `kneed.KneeLocator` over `k=2..20`;
   near-monochrome images use `k=3`.
3. **Clustering.** Standard CIELAB (`L* ∈ [0,100]`, `a*, b* ∈ [-128,127]`) K-means
   with `k-means++`, deterministic 50k-pixel subsampling, chroma-weighted samples,
   `chroma_weight` axis scaling, non-destructive `shadow_lift` toe-curve (final
   palette centers are recomputed from unlifted pixels), and optional foreground
   weighting by depth. When `use_palette_merge` is enabled and `k >= 6`, K-means
   slightly over-clusters before merging so small accents survive neutral collapse.
4. **Budget split.** When a segmentation mask exists and `k >= 4`, segments
   larger than 0.5% of the image share the color budget by area × priority
   (background 1.0, foreground `subject_priority`). At most `k` segments are
   kept and each receives at least 2 colors; each segment is clustered
   independently, then the full image is reassigned to the merged centers.
5. **Assignment and merge.** Pixels are assigned through a unique-LAB lookup
   table using CIEDE2000 (or squared LAB distance when disabled). Close palette
   pairs are merged iteratively using pixel-count-weighted centroids while the
   minimum pair is below `ciede2000_merge_thresh` (gently scaled by
   `sqrt(16 / k)` for `k > 16` so larger palettes keep distinct accents). When
   `custom_palette` is supplied, K-means is bypassed and pixels snap directly to
   the physical paint set via CIEDE2000 (optionally capped to `num_colors` by
   weighted usage).

Stage 3 returns a `ColorPalette`, a quantized BGR image, and a 1-based color-id
matrix cached on the quantizer for Stage 4.

### Stage 4 — Region segmentation

- **AA-fringe cleanup & smoothing.** `_clean_aa_fringes` strips 1px interpolated transition halos
  along flat-region borders without touching high-contrast strokes. A majority vote over the color-label
  matrix, accelerated by a precomputed 1-channel guided filter (grayscale guide) or 2-channel guided
  filter (image + depth), then smooths noise; when `contrast_merge_thresh > 0`, coherent `>= 12 px`
  high-contrast features (eyes, eyebrows, glasses, lips) are preserved through majority voting.
  Far/low-detail background regions use a coarser majority kernel (`k_bg`) while `detail_mask` regions
  use a finer kernel (`k_detail`). Lineart/depth/normal barriers attenuate the vote and preserve
  original labels at strong edges. With a segmentation mask (≤128 classes), each class is smoothed in isolation.
- **Thin cleanup.** Horizontal and vertical scanline passes plus a
  distance-transform diagonal-sliver pass merge thin ribbons narrower than
  `min_region_width`, unless a strong barrier vetoes the merge.
- **Small-region & inscribed-radius merge.** Components below `min_region_size`
  (or the resolution-scaled default `max(10, H×W/10000)`, aligned with
  `LabelPlacer`'s legibility floor) or with a distance-transform inscribed
  radius too narrow for `min_region_width` (relaxed inside `detail_mask`) are
  folded into the neighbor with the lowest CIEDE2000 + edge + segmentation +
  depth cost via a RAG priority queue. Repetitive-confetti damping disables
  `contrast_merge_thresh` exemption when a host borders `>= 5` tiny same-color
  sub-threshold islands (e.g. polka-dot noise) while keeping unique focal features intact.
- **Depth split.** Without a segmentation mask and with
  `depth_strength >= 0.3`, same-color regions are split across strong depth
  silhouettes; barrier pixels are assigned to the depth-closest component.
- **Polygons.** 4-connected components become region ids. Bounding-box-cropped
  `cv2.findContours(RETR_CCOMP)` preserves holes, invalid polygons are repaired
  with `buffer(0)`, and disjoint outer contours become separate regions.
- **Borders.** Adjacency uses vectorized pixel shifts. Shared borders are traced
  through a 4-connected pixel-corner crack graph in doubled coordinates, then
  clamped to image bounds. Disconnected cracks become separate `LineString`s, so
  a pair of regions that touch in two places never gets a spurious line across
  the image.

Output is `RegionData`.

### Stage 5 — Vectorization

When both `use_bezier_smooth` and `use_shared_borders` are enabled (default for
`balanced`, `portrait`, `flat_art`, and `landscape`), `smooth_shared_partition`
deduplicates and simplifies each internal shared border chain once with
barrier-adaptive tolerance (`simplification × (1.35 − 0.85 × edge_score)`),
applies junction- and sharp-corner-pinned (`>60°`) Chaikin corner-cutting (`iterations=1`) to reconstruct
smoothed Shapely/raster polygons via `shapely.ops.polygonize`, and caches the
pre-Chaikin control partition + pinned junction/corner/frame vertices so Stage 6 can emit
exact junction-pinned quadratic B-spline (`Q`) SVG paths.

Otherwise, contours are simplified with Visvalingam-Whyatt in `O(N log N)` time
using a resolution-independent area tolerance
(`max(0.1, simplification² × total_area / 500000)`), with vertices near
structural barriers weighted by `1 + 3 × barrier_weight` and optional
Catmull-Rom cubic Bézier smoothing. Holes are simplified too; invalid results
fall back to the original polygon. Regions, colors, and borders are then
renumbered to consecutive ids starting at 1.

### Stage 6 — Finalization

- **Palette.** Unused colors are pruned and remaining entries are sorted:
  achromatics (chroma < 10) light-to-dark first, then chromatics by 15° LAB hue
  buckets, light-to-dark within each bucket. Region color indices are remapped,
  so label numbers and palette-chart rows always agree.
- **Labels.** `polylabel` finds the pole of inaccessibility (with a 100 ms
  timeout and centroid fallback); `centroid` is the faster alternative. Regions
  under 120 px² use the tiny-font fallback, and regions under 80 px² are
  skipped by interior placement. Label positions avoid a dilated structural-edge
  exclusion mask, image-edge margins, and glyph-proportionate AABB label
  bounding boxes; colliding labels are nudged along the polygon's local
  distance-transform ridge and retried at `tiny_font_size` before skipping. A
  second pass places shortened **leader/callout labels** (`LabelData.leader_labels`)
  for surviving small regions (`>= 16 × area_scale` px²) into adjacent host
  regions. When `numbers_density > 0`, genuinely large/winding regions also
  receive well-spaced secondary labels stored in `LabelData.extra_labels`.
- **SVG.** The viewBox is the tight region bounds plus 2 px padding. Paths are
  grouped by color and use `fill-rule="evenodd"` so holes are preserved; when
  `use_bezier_smooth` + `use_shared_borders` are active, fills and shared borders
  emit exact junction-pinned quadratic B-spline (`Q`) commands. Colored mode draws
  fill and stroke in the same color so anti-aliasing cannot show gaps, and
  chooses black/white label text by luminance. Print mode uses white fills and
  configurable `print_line_color` (default `#888888`) / `print_stroke_width`
  (default `0.8`) boundaries and numbers; when shared borders are enabled it also
  emits deduplicated shared borders and an outer frame. A palette comment with
  area coverage percentages is embedded, coordinates use one decimal place, and
  labels print `color_index + 1` so every island of one paint pot shares a
  number.
- **Result.** Returns `SVGResult` with the SVG, palette, regions, labels,
  quantized raster, timing, and counts.

## Rendering and output modes

`PBNRenderer` is a separate adapter that redraws `SVGResult` regions to BGR at
the original image resolution (vector-scaling polygons, shared borders, strokes,
and labels when `max_processing_size` downscaled internal processing). Raster
and vector outputs evolve independently.

| Mode | Raster output | SVG output |
|---|---|---|
| `colored` | 2× supersampled antialiased filled regions (without 2px border bloat), visible labels, and optional subtle outlines. | Colored fills + labels; strokes match fills. |
| `outline` | White background, `print_line_color` (default `#888888`) outlines, labels. | Print-style white fills + `print_line_color` boundaries. |
| `quantized` | Raw quantized raster; no renderer. | Still generated from the vector result. |
| `print_svg` | White background, `print_line_color` deduplicated shared borders + frame when shared borders are enabled, labels. | Primary print artifact: white fills, `print_line_color` boundaries, shared borders when enabled. |

`COLORED_PREVIEW` always uses `colored` with `draw_labels=False`.
`PALETTE_CHART` is a fixed-width 512 px chart with one row per paint pot: number,
swatch, hex, RGB values (or paint name when `custom_palette` is used), and area coverage percentage.

## ComfyUI integration

`PaintByNumberNode` is an `io.ComfyNode`:

- `define_schema()` declares inputs, outputs, tooltips, defaults, ranges, and
  advanced flags.
- `execute()` builds `ProcessingParameters`, applies the preset, then processes
  each batch frame with shared `ImageProcessor` and `PBNRenderer` instances.
  If a perception tensor has fewer frames than the image batch, the last frame
  is reused. Palette charts are padded to the tallest chart before stacking.
  `SVG` and `COLOR_COUNT` outputs come from the first frame; the `pbn_svg` UI
  payload contains every frame.
- Tensor decoding validates `lineart` against raw-image passthroughs, wrong-polarity black-on-white maps, or dense continuous-tone images,
  and validates `depth`/`normals` against raw-image passthroughs
  (logging a warning and recording `prior_warnings` on `PBNFrameData` when ignored), normalizes lineart and depth to `[0, 1]` (with optional
  inversion), clips normals to `[0, 1]` RGB, and packs segmentation as
  grayscale class ids or 24-bit RGB (`r×65536 + g×256 + b`).
- SVGs are written to ComfyUI's temp directory with SHA-256 content-addressed
  names (first 16 hex chars), exclusive-create semantics, and a thread pool.
- `js/pbn_preview.js` registers a DOM widget that renders the SVG inline with
  clickable palette swatches (highlighting `data-color-index` groups), a
  "Copy to `custom_palette`" button for quick manual palette editing, and
  bidirectional preset widget sync (resetting `min_region_size` to `0` on non-`custom` preset selection).

## Repository layout

```
pbn_node/
├── __init__.py                  # V3 extension entry point
├── pbn_node.py                  # Node schema, decoding, presets, batch loop
├── pbn_eval_node.py             # Paint By Number Eval node (V3)
├── pbn_prompt_node.py           # Paint By Number Edit Prompt node (V3)
├── pbn_pipeline.py              # Six-stage orchestrator (ImageProcessor)
├── pbn_renderer.py              # Raster adapter over SVGResult
├── backend/
│   ├── models.py                # All shared dataclasses
│   ├── palette_chart.py         # Printable swatch chart
│   ├── evaluation/              # Shared metrics, rule advisor, diagnostic overlays
│   ├── preprocessing/           # Bilateral, depth silhouettes, Retinex
│   ├── quantization/            # LAB K-means, budget split, palette merge
│   ├── segmentation/            # Guided smoothing, regions, shared borders
│   ├── vectorization/           # Visvalingam-Whyatt, Bézier smoothing
│   ├── labeling/                # Polylabel/centroid placement
│   ├── svg_generation/          # SVG path assembly
│   └── utils/                   # LAB helpers, guided filters
├── js/pbn_preview.js            # Inline SVG preview + preset sync
├── example_inputs/              # Sample images and edge maps
└── tests/
    ├── conftest.py              # Fixtures and ComfyUI mocks
    ├── mock_comfyui.py          # Module stubs for standalone runs
    ├── run_tests.py             # Required test runner
    ├── unit/                    # Module-level tests
    ├── integration/             # Pipeline and node tests
    └── quality/                 # Metrics, thresholds, reports, sweeps
```

## Testing

Always run through the wrapper so ComfyUI mocks load before imports:

```bash
# Fast unit + integration tests (default)
../../venv/bin/python tests/run_tests.py

# Everything, including quality benchmarks
../../venv/bin/python tests/run_tests.py --all

# Quality suite only
../../venv/bin/python tests/run_tests.py --quality

# One suite, verbose
../../venv/bin/python tests/run_tests.py unit/ -v
```

The `../../venv` path assumes the repo sits in `ComfyUI/custom_nodes/`.
`tests/conftest.py` installs `folder_paths`, `comfy`, and `comfy_api` mocks
before collection, inserts the parent directory on `sys.path` so tests import
`pbn_node.backend...`, and provides an RGB image and tensor fixture.
`tests/pytest.ini` overrides ComfyUI's parent pytest config and declares the
`unit`, `integration`, and `quality` markers.

### Quality suite

`tests/quality/metrics.py` is a thin wrapper over `backend/evaluation/metrics.py` and computes:

| Metric | Meaning |
|---|---|
| Speck ratio | Regions below an adaptive area threshold (`0.016 / requested_colors × pixels`). |
| Color efficiency | Actual / requested colors. |
| Label coverage | Labeled / total regions. |
| Fill coverage | Area covered by raw polygons; catches topological drift. |
| Render coverage | Area covered after 2 px shared borders; catches visible gaps. |
| Renderer delta | `render_coverage − fill_coverage`; guard is < 5 percentage points. |
| Edge violation ratio | Strong lineart edges missing near output boundaries. |
| Largest region ratio | Largest region area / image area. |

Current calibrated guards require fill coverage > 97%, render coverage > 99%,
label coverage > 85%, and renderer delta < 5 pp, with per-color-count speck
limits. Tighten the speck limits as small-region merging improves.

The `simplification` parameter has a non-linear failure point: `0.5` is nearly
lossless, `1.0` is the recommended edge of the cliff, `1.5` destroys shared
vertices and the renderer must seal ~10 pp, and `2.0` exceeds 14 pp and is unsafe
for print registration.

### Visual review

```bash
# Side-by-side HTML report with metrics
../../venv/bin/python tests/quality/render_report.py

# Add LLM vision critique (OpenAI-compatible endpoint)
../../venv/bin/python tests/quality/render_report.py --llm-review --api-key YOUR_KEY

# Parameter sweep grid
../../venv/bin/python tests/quality/quick_iteration.py --sweep --tag grid_v1
```

Reports land in `tests/quality/output/`. LLM reviews are cached in
`tests/quality/.llm_cache.json` by image hash. The quality suite skips when
`example_inputs/boat.webp` is missing.

## Development

```bash
uvx ruff check .
uvx ruff format .
uvx mypy .
pip install pre-commit && pre-commit install
```

Dependencies: `numpy`, `opencv-python`, `scikit-image`, `scikit-learn`, `kneed`,
`shapely`, `networkx`, `scipy` (transitive), and `pytest`.

Design rules:

- Stages are one-way. Cross-stage data belongs in `backend/models.py`.
- Keep thresholds resolution- or color-count-scaled; do not hardcode pixel
  constants that only work at one image size.
- Region identity and color identity are separate. Labels are
  `color_index + 1`, so islands of one color share a number.
- Raster and SVG are independent adapters over `SVGResult`.
- Per-execution state only. `ImageProcessor` is reused within a batch, but no
  tensor cache survives the call.
- Presets are duplicated in Python and JavaScript; change both together.

## Roadmap

Open items:

- **Interactive palette controls** — basic swatch highlighting and
  copy-to-`custom_palette` are implemented in `js/pbn_preview.js`; future work
  could add direct in-node color merge/split sliders.
- **Tighter quality guards** — converge speck-ratio limits toward 0.30 as
  small-region aggregation improves.
- **Research** — SAM 3.1 / DA3 / Sapiens2 masks for semantic priority, and
  learned edge detectors (DexiNed, HED) for cleaner contours.

Retired after evaluation: SLIC superpixels, Mediapipe content-aware protection,
normal-map-guided SLIC, and Sapiens body-part priority. They did not improve
output enough to justify their cost and should not be reintroduced without new
evidence.
