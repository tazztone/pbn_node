import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

/**
 * Paint By Number Node - SVG Vector Preview Extension
 *
 * This extension adds a custom DOM widget to the PaintByNumberNode to render
 * the generated SVG as a vector graphic using an <img> tag. This provides
 * a sharp, scalable preview alongside the pixel-based preview.
 */
const PBN_PRESETS = {
  fast: {
    use_ciede2000: false,
    use_palette_merge: true,
    ciede2000_merge_thresh: 10.0,
    use_thin_cleanup: false,
    min_region_width: 5,
    use_shared_borders: false,
    label_mode: "centroid",
    use_bezier_smooth: false,
    use_auto_albedo: false,
    auto_preprocess: false,
    auto_saliency: false,
    smoothing_kernel_size: 9,
  },
  balanced: {
    use_ciede2000: true,
    use_palette_merge: true,
    ciede2000_merge_thresh: 10.0,
    use_thin_cleanup: true,
    min_region_width: 5,
    use_shared_borders: true,
    label_mode: "polylabel",
    use_bezier_smooth: true,
    use_auto_albedo: false,
    auto_preprocess: true,
    auto_saliency: false,
    smoothing_kernel_size: 9,
  },
  portrait: {
    use_ciede2000: true,
    use_palette_merge: true,
    ciede2000_merge_thresh: 7.0,
    use_thin_cleanup: true,
    min_region_width: 4,
    use_shared_borders: true,
    label_mode: "polylabel",
    use_bezier_smooth: true,
    use_auto_albedo: true,
    auto_preprocess: true,
    auto_saliency: true,
    smoothing_kernel_size: 7,
  },
  flat_art: {
    use_ciede2000: true,
    use_palette_merge: true,
    ciede2000_merge_thresh: 6.5,
    use_thin_cleanup: true,
    min_region_width: 3,
    use_shared_borders: true,
    label_mode: "polylabel",
    use_bezier_smooth: true,
    use_auto_albedo: false,
    auto_preprocess: true,
    auto_saliency: true,
    smoothing_kernel_size: 5,
  },
  landscape: {
    use_ciede2000: true,
    use_palette_merge: true,
    ciede2000_merge_thresh: 11.0,
    use_thin_cleanup: true,
    min_region_width: 6,
    use_shared_borders: true,
    label_mode: "polylabel",
    use_bezier_smooth: true,
    use_auto_albedo: false,
    auto_preprocess: true,
    auto_saliency: false,
    smoothing_kernel_size: 11,
  },
};

const PRESET_CONTROLLED_KEYS = Object.keys(PBN_PRESETS.balanced);

app.registerExtension({
  name: "pbn.preview",
  async beforeRegisterNodeDef(nodeType, nodeData, app) {
    if (nodeData.name === "PaintByNumberNode") {
      // 1. Hook onNodeCreated to initialize the preview container and preset sync
      const onNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        onNodeCreated?.apply(this, arguments);

        // Bidirectional preset <-> advanced widget synchronization
        const presetWidget = this.widgets?.find((w) => w.name === "preset");
        if (presetWidget) {
          const origPresetCb = presetWidget.callback;
          presetWidget.callback = (value, ...rest) => {
            origPresetCb?.call(presetWidget, value, ...rest);
            const presetValues = PBN_PRESETS[value];
            if (presetValues && this.widgets) {
              this._pbnSyncingPreset = true;
              try {
                for (const [key, val] of Object.entries(presetValues)) {
                  const w = this.widgets.find((item) => item.name === key);
                  if (w && w.value !== val) {
                    w.value = val;
                  }
                }
              } finally {
                this._pbnSyncingPreset = false;
              }
              this.setDirtyCanvas(true, true);
            }
          };

          for (const key of PRESET_CONTROLLED_KEYS) {
            const w = this.widgets?.find((item) => item.name === key);
            if (!w) continue;
            const origCb = w.callback;
            w.callback = (value, ...rest) => {
              origCb?.call(w, value, ...rest);
              if (!this._pbnSyncingPreset && presetWidget.value !== "custom") {
                presetWidget.value = "custom";
                this.setDirtyCanvas(true, true);
              }
            };
          }
        }

        // Create a container for the SVG
        const container = document.createElement("div");
        container.classList.add("pbn-svg-preview-container");
        container.style.width = "100%";
        container.style.height = "100%";
        container.style.minHeight = "200px";
        // Subtle background for visibility
        container.style.background = "var(--comfy-input-bg, rgba(0, 0, 0, 0.1))";
        container.style.borderRadius = "4px";
        container.style.marginTop = "0px";
        container.style.display = "none"; // Hidden until first execution
        container.style.overflow = "hidden"; // Prevent scrollbars
        container.style.flexDirection = "column";

        // Create a single reusable img element
        const img = document.createElement("img");
        img.style.width = "100%";
        img.style.height = "100%";
        img.style.objectFit = "contain";
        img.style.display = "block";
        img.alt = "PBN SVG Preview";

        container.appendChild(img);
        this.pbn_svg_container = container;
        this.pbn_svg_img = img;

        // Add as a DOM widget so it moves with the node
        this.addDOMWidget("pbn_svg_preview", "custom", container, {
          serialize: false,
          getValue() {
            return "";
          },
          setValue(v) {},
        });
      };

      // 2. Hook onExecuted to update the preview with new SVG data
      const onExecuted = nodeType.prototype.onExecuted;
      nodeType.prototype.onExecuted = function (message) {
        onExecuted?.apply(this, arguments);

        if (!this.pbn_svg_container || !this.pbn_svg_img) {
          return;
        }

        if (message?.pbn_svg && Array.isArray(message.pbn_svg) && message.pbn_svg.length > 0) {
          // Reset styling
          this.pbn_svg_container.style.display = "flex";
          this.pbn_svg_img.style.border = "none";
          this.pbn_svg_img.alt = "PBN SVG Preview";

          // Use only the first SVG to keep it simple
          const svg = message.pbn_svg[0];

          // Construct the standard ComfyUI view URL
          const params = new URLSearchParams({
            filename: svg.filename,
            type: svg.type,
            subfolder: svg.subfolder,
            t: Date.now(), // Cache busting
          });

          this.pbn_svg_img.onload = () => {
            const minSize = this.computeSize();
            this.setSize([
              Math.max(this.size[0], minSize[0]),
              Math.max(this.size[1], minSize[1]),
            ]);
            this.setDirtyCanvas(true, true);
          };

          this.pbn_svg_img.onerror = () => {
            this.pbn_svg_img.alt = "Failed to load SVG preview";
            this.pbn_svg_img.style.border = "1px solid red";
          };

          // Trigger image load
          const viewPath = "/view?" + params.toString();
          this.pbn_svg_img.src = api.apiURL ? api.apiURL(viewPath) : (api.api_base || "") + viewPath;
        }
      };
    }
  },
});
