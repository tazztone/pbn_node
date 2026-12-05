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
    use_bilateral: true,
    contrast_merge_thresh: 0.0,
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
    use_bilateral: true,
    contrast_merge_thresh: 0.0,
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
    use_bilateral: true,
    contrast_merge_thresh: 25.0,
  },
  flat_art: {
    use_ciede2000: true,
    use_palette_merge: true,
    ciede2000_merge_thresh: 5.0,
    use_thin_cleanup: false,
    min_region_width: 3,
    use_shared_borders: true,
    label_mode: "polylabel",
    use_bezier_smooth: false,
    use_auto_albedo: false,
    auto_preprocess: false,
    auto_saliency: false,
    smoothing_kernel_size: 1,
    use_bilateral: false,
    contrast_merge_thresh: 22.0,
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
    use_bilateral: true,
    contrast_merge_thresh: 0.0,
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

        // Create a container for the palette toolbar + SVG preview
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
        container.style.gap = "4px";

        // Interactive palette bar (copy-to-custom_palette + clickable highlight swatches)
        const paletteBar = document.createElement("div");
        paletteBar.classList.add("pbn-palette-bar");
        paletteBar.style.display = "none";
        paletteBar.style.flexWrap = "wrap";
        paletteBar.style.alignItems = "center";
        paletteBar.style.gap = "4px";
        paletteBar.style.padding = "4px 6px";
        paletteBar.style.borderBottom = "1px solid rgba(255, 255, 255, 0.12)";
        paletteBar.style.fontSize = "11px";

        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.textContent = "Copy to custom_palette";
        copyBtn.style.padding = "2px 6px";
        copyBtn.style.fontSize = "11px";
        copyBtn.style.cursor = "pointer";
        copyBtn.style.borderRadius = "3px";
        copyBtn.style.border = "1px solid rgba(255, 255, 255, 0.25)";
        copyBtn.style.background = "rgba(255, 255, 255, 0.08)";
        copyBtn.style.color = "inherit";
        copyBtn.addEventListener("click", () => {
          const entries = this._pbnPalette || [];
          if (!entries.length) return;
          const lines = entries.map((e) => (e.name ? `${e.hex}, ${e.name}` : e.hex)).join("\n");
          const cpWidget = this.widgets?.find((w) => w.name === "custom_palette");
          if (cpWidget) {
            cpWidget.value = lines;
            cpWidget.callback?.call(cpWidget, lines);
            this.setDirtyCanvas(true, true);
          }
          copyBtn.textContent = "Copied!";
          setTimeout(() => {
            copyBtn.textContent = "Copy to custom_palette";
          }, 1200);
        });

        const swatchWrap = document.createElement("div");
        swatchWrap.style.display = "flex";
        swatchWrap.style.flexWrap = "wrap";
        swatchWrap.style.gap = "3px";
        swatchWrap.style.alignItems = "center";

        paletteBar.appendChild(copyBtn);
        paletteBar.appendChild(swatchWrap);
        container.appendChild(paletteBar);

        // Inline SVG mount + fallback <img> element
        const svgHost = document.createElement("div");
        svgHost.style.width = "100%";
        svgHost.style.flex = "1 1 auto";
        svgHost.style.display = "none";
        svgHost.style.alignItems = "center";
        svgHost.style.justifyContent = "center";
        svgHost.style.overflow = "hidden";

        const img = document.createElement("img");
        img.style.width = "100%";
        img.style.height = "100%";
        img.style.objectFit = "contain";
        img.style.display = "block";
        img.alt = "PBN SVG Preview";

        container.appendChild(svgHost);
        container.appendChild(img);
        this.pbn_svg_container = container;
        this.pbn_svg_host = svgHost;
        this.pbn_svg_img = img;
        this.pbn_palette_bar = paletteBar;
        this.pbn_swatch_wrap = swatchWrap;
        this._pbnPalette = [];
        this._pbnActiveColor = null;

        this._pbnApplyHighlight = (activeIdx) => {
          this._pbnActiveColor = activeIdx;
          const svgEl = this.pbn_svg_host?.querySelector("svg");
          if (svgEl) {
            const nodes = svgEl.querySelectorAll("[data-color-index]");
            for (const el of nodes) {
              const idx = Number(el.getAttribute("data-color-index"));
              el.style.opacity = activeIdx === null || idx === activeIdx ? "1" : "0.12";
            }
          }
          for (const chip of this.pbn_swatch_wrap?.children || []) {
            const idx = Number(chip.dataset.colorIndex);
            chip.style.outline = activeIdx === idx ? "2px solid #fff" : "none";
          }
        };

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

        if (message?.pbn_palette && Array.isArray(message.pbn_palette) && message.pbn_palette.length > 0) {
          const entries = message.pbn_palette[0] || [];
          this._pbnPalette = entries;
          this._pbnActiveColor = null;
          this.pbn_swatch_wrap.innerHTML = "";
          for (const entry of entries) {
            const chip = document.createElement("button");
            chip.type = "button";
            chip.dataset.colorIndex = String(entry.index);
            chip.textContent = String(entry.index);
            chip.title = `${entry.index}: ${entry.hex}${entry.name ? " - " + entry.name : ""} (${entry.coverage}%)`;
            chip.style.minWidth = "20px";
            chip.style.height = "18px";
            chip.style.padding = "0 4px";
            chip.style.fontSize = "10px";
            chip.style.lineHeight = "16px";
            chip.style.borderRadius = "3px";
            chip.style.border = "1px solid rgba(255,255,255,0.25)";
            chip.style.cursor = "pointer";
            chip.style.background = entry.hex;
            const hex = entry.hex.replace("#", "");
            const r = parseInt(hex.slice(0, 2), 16) || 0;
            const g = parseInt(hex.slice(2, 4), 16) || 0;
            const b = parseInt(hex.slice(4, 6), 16) || 0;
            chip.style.color = 0.299 * r + 0.587 * g + 0.114 * b < 128 ? "#fff" : "#000";
            chip.addEventListener("click", () => {
              const next = this._pbnActiveColor === entry.index ? null : entry.index;
              this._pbnApplyHighlight(next);
            });
            this.pbn_swatch_wrap.appendChild(chip);
          }
          this.pbn_palette_bar.style.display = entries.length ? "flex" : "none";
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

          const viewPath = "/view?" + params.toString();
          const viewUrl = api.apiURL ? api.apiURL(viewPath) : (api.api_base || "") + viewPath;

          const resizeNode = () => {
            const minSize = this.computeSize();
            this.setSize([
              Math.max(this.size[0], minSize[0]),
              Math.max(this.size[1], minSize[1]),
            ]);
            this.setDirtyCanvas(true, true);
          };

          const showFallbackImg = () => {
            this.pbn_svg_host.style.display = "none";
            this.pbn_svg_host.innerHTML = "";
            this.pbn_svg_img.style.display = "block";
            this.pbn_svg_img.onload = resizeNode;
            this.pbn_svg_img.onerror = () => {
              this.pbn_svg_img.alt = "Failed to load SVG preview";
              this.pbn_svg_img.style.border = "1px solid red";
            };
            this.pbn_svg_img.src = viewUrl;
          };

          fetch(viewUrl)
            .then((resp) => (resp.ok ? resp.text() : Promise.reject(new Error(`HTTP ${resp.status}`))))
            .then((svgText) => {
              const doc = new DOMParser().parseFromString(svgText, "image/svg+xml");
              const svgEl = doc.querySelector("svg");
              if (!svgEl || doc.querySelector("parsererror")) {
                showFallbackImg();
                return;
              }
              for (const s of svgEl.querySelectorAll("script")) {
                s.remove();
              }
              svgEl.style.width = "100%";
              svgEl.style.height = "auto";
              svgEl.style.maxHeight = "100%";
              svgEl.style.display = "block";
              this.pbn_svg_host.innerHTML = "";
              this.pbn_svg_host.appendChild(svgEl);
              this.pbn_svg_host.style.display = "flex";
              this.pbn_svg_img.style.display = "none";
              this._pbnApplyHighlight(null);
              resizeNode();
            })
            .catch(() => {
              showFallbackImg();
            });
        }
      };
    }
  },
});
