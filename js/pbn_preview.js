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
    shadow_lift: 0.25,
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
    contrast_merge_thresh: 32.0,
    shadow_lift: 0.25,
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
    contrast_merge_thresh: 30.0,
    shadow_lift: 0.25,
  },
  flat_art: {
    use_ciede2000: true,
    use_palette_merge: true,
    ciede2000_merge_thresh: 5.0,
    use_thin_cleanup: false,
    min_region_width: 3,
    use_shared_borders: true,
    label_mode: "polylabel",
    use_bezier_smooth: true,
    use_auto_albedo: false,
    auto_preprocess: false,
    auto_saliency: false,
    smoothing_kernel_size: 1,
    use_bilateral: false,
    contrast_merge_thresh: 36.0,
    shadow_lift: 0.25,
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
    shadow_lift: 0.25,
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
                const minRegWidget = this.widgets.find((item) => item.name === "min_region_size");
                if (minRegWidget && minRegWidget.value !== 0) {
                  minRegWidget.value = 0;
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

    if (nodeData.name === "PBNEvalNode") {
      function findUpstreamPBNNode(node) {
        const graph = app?.graph;
        if (!graph || !node?.inputs) return null;
        const pbnInput = node.inputs.find((inp) => inp.name === "pbn_data");
        if (!pbnInput || pbnInput.link == null) return null;

        let linkId = pbnInput.link;
        for (let hop = 0; hop < 16 && linkId != null; hop++) {
          const link = graph.links?.[linkId] || graph.getLink?.(linkId);
          if (!link) return null;
          const srcNode = graph.getNodeById?.(link.origin_id);
          if (!srcNode) return null;
          if (srcNode.comfyClass === "PaintByNumberNode") {
            return srcNode;
          }
          if (srcNode.type === "Reroute" || srcNode.comfyClass === "Reroute") {
            const rIn = srcNode.inputs?.[0];
            linkId = rIn ? rIn.link : null;
          } else {
            return null;
          }
        }
        return null;
      }

      const onNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        onNodeCreated?.apply(this, arguments);

        const card = document.createElement("div");
        card.classList.add("pbn-eval-card");
        card.style.display = "none";
        card.style.flexDirection = "column";
        card.style.gap = "6px";
        card.style.padding = "8px";
        card.style.borderRadius = "4px";
        card.style.background = "var(--comfy-input-bg, rgba(0, 0, 0, 0.18))";
        card.style.fontSize = "11px";
        card.style.lineHeight = "1.35";
        card.style.width = "100%";
        card.style.boxSizing = "border-box";

        const header = document.createElement("div");
        header.style.display = "flex";
        header.style.alignItems = "center";
        header.style.justifyContent = "space-between";
        header.style.gap = "8px";

        const badge = document.createElement("span");
        badge.style.padding = "2px 7px";
        badge.style.borderRadius = "3px";
        badge.style.fontWeight = "600";
        badge.style.fontSize = "11px";

        const scoreEl = document.createElement("span");
        scoreEl.style.fontWeight = "600";

        header.appendChild(badge);
        header.appendChild(scoreEl);

        const subRow = document.createElement("div");
        subRow.style.display = "flex";
        subRow.style.flexWrap = "wrap";
        subRow.style.gap = "6px";
        subRow.style.opacity = "0.85";
        subRow.style.fontSize = "10px";

        const issueList = document.createElement("div");
        issueList.style.display = "flex";
        issueList.style.flexDirection = "column";
        issueList.style.gap = "3px";

        const applyBtn = document.createElement("button");
        applyBtn.type = "button";
        applyBtn.textContent = "Apply Suggested Settings";
        applyBtn.style.display = "none";
        applyBtn.style.padding = "4px 8px";
        applyBtn.style.fontSize = "11px";
        applyBtn.style.cursor = "pointer";
        applyBtn.style.borderRadius = "3px";
        applyBtn.style.border = "1px solid rgba(255, 255, 255, 0.25)";
        applyBtn.style.background = "rgba(70, 140, 230, 0.25)";
        applyBtn.style.color = "inherit";
        applyBtn.addEventListener("click", () => {
          const suggested = this._pbnSuggestedParams || {};
          const keys = Object.keys(suggested);
          if (!keys.length) return;
          const targetNode = findUpstreamPBNNode(this);
          if (!targetNode || !targetNode.widgets) return;

          // Apply preset first so its widget sync runs before any extra overrides
          if (Object.prototype.hasOwnProperty.call(suggested, "preset")) {
            const pw = targetNode.widgets.find((w) => w.name === "preset");
            if (pw) {
              pw.value = suggested.preset;
              pw.callback?.call(pw, suggested.preset);
            }
          }
          for (const [key, val] of Object.entries(suggested)) {
            if (key === "preset") continue;
            const w = targetNode.widgets.find((item) => item.name === key);
            if (w) {
              w.value = val;
              w.callback?.call(w, val);
            }
          }
          targetNode.setDirtyCanvas?.(true, true);
          applyBtn.textContent = "Applied!";
          app?.extensionManager?.toast?.add?.({
            severity: "success",
            summary: "PBN Eval",
            detail: `Applied ${keys.length} setting(s) to Paint By Number`,
            life: 2500,
          });
          setTimeout(() => {
            applyBtn.textContent = "Apply Suggested Settings";
          }, 1500);
        });

        card.appendChild(header);
        card.appendChild(subRow);
        card.appendChild(issueList);
        card.appendChild(applyBtn);

        this.pbn_eval_card = card;
        this.pbn_eval_badge = badge;
        this.pbn_eval_score = scoreEl;
        this.pbn_eval_subrow = subRow;
        this.pbn_eval_issues = issueList;
        this.pbn_eval_apply_btn = applyBtn;
        this._pbnSuggestedParams = {};

        this.addDOMWidget("pbn_eval_card", "custom", card, {
          serialize: false,
          getValue() {
            return "";
          },
          setValue(v) {},
        });
      };

      const onExecuted = nodeType.prototype.onExecuted;
      nodeType.prototype.onExecuted = function (message) {
        onExecuted?.apply(this, arguments);
        const payload = message?.pbn_eval?.[0];
        if (!payload || !this.pbn_eval_card) return;

        this.pbn_eval_card.style.display = "flex";
        const verdict = payload.verdict || "PASS";
        const palette = {
          PASS: { bg: "#1f5f32", fg: "#d8f5df" },
          WARN: { bg: "#785310", fg: "#fef0c7" },
          FAIL: { bg: "#7d2222", fg: "#ffd8d8" },
        }[verdict] || { bg: "#444", fg: "#fff" };

        this.pbn_eval_badge.textContent = verdict;
        this.pbn_eval_badge.style.background = palette.bg;
        this.pbn_eval_badge.style.color = palette.fg;
        this.pbn_eval_score.textContent = `Score: ${payload.score ?? 0}/100`;

        const sub = payload.sub_scores || {};
        const subParts = [
          `Geo ${sub.geometry ?? 0}/30`,
          `Paint ${sub.paintability ?? 0}/30`,
          `Color ${sub.color ?? 0}/25`,
        ];
        if (Object.prototype.hasOwnProperty.call(sub, "structure")) {
          subParts.push(`Struct ${sub.structure}/15`);
        }
        this.pbn_eval_subrow.textContent = subParts.join("  |  ");

        this.pbn_eval_issues.innerHTML = "";
        const issues = payload.issues || [];
        if (!issues.length) {
          const ok = document.createElement("div");
          ok.textContent = "No issues detected.";
          ok.style.opacity = "0.8";
          this.pbn_eval_issues.appendChild(ok);
        } else {
          for (const issue of issues) {
            const row = document.createElement("div");
            const sev = (issue.severity || "info").toUpperCase();
            row.textContent = `[${sev}] ${issue.title}`;
            row.title = issue.detail || "";
            this.pbn_eval_issues.appendChild(row);
          }
        }

        const suggested = payload.suggested_params || {};
        this._pbnSuggestedParams = suggested;
        const hasTweaks = Object.keys(suggested).length > 0;
        const canApply = hasTweaks && Boolean(findUpstreamPBNNode(this));
        this.pbn_eval_apply_btn.style.display = canApply ? "block" : "none";

        const minSize = this.computeSize();
        this.setSize([Math.max(this.size[0], minSize[0]), Math.max(this.size[1], minSize[1])]);
        this.setDirtyCanvas(true, true);
      };
    }

    if (nodeData.name === "PBNPromptNode") {
      const copyText = async (text) => {
        try {
          if (navigator.clipboard?.writeText && window.isSecureContext) {
            await navigator.clipboard.writeText(text);
            return true;
          }
        } catch (e) {
          // fall through to legacy path
        }
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        let ok = false;
        try {
          ok = document.execCommand("copy");
        } catch (e) {
          ok = false;
        }
        ta.remove();
        return ok;
      };

      const styleBtn = (btn) => {
        btn.type = "button";
        btn.style.padding = "2px 6px";
        btn.style.fontSize = "11px";
        btn.style.cursor = "pointer";
        btn.style.borderRadius = "3px";
        btn.style.border = "1px solid rgba(255, 255, 255, 0.25)";
        btn.style.background = "rgba(255, 255, 255, 0.08)";
        btn.style.color = "inherit";
      };

      const stylePill = (el) => {
        el.style.padding = "1px 6px";
        el.style.borderRadius = "9px";
        el.style.fontSize = "10px";
        el.style.background = "rgba(255, 255, 255, 0.1)";
      };

      const styleTextBox = (el, maxHeight) => {
        el.style.whiteSpace = "pre-wrap";
        el.style.wordBreak = "break-word";
        el.style.userSelect = "text";
        el.style.maxHeight = maxHeight;
        el.style.overflowY = "auto";
        el.style.padding = "6px";
        el.style.borderRadius = "3px";
        el.style.background = "rgba(0, 0, 0, 0.22)";
        el.style.lineHeight = "1.4";
        // keep wheel scrolling inside the box instead of zooming the canvas
        el.addEventListener(
          "wheel",
          (e) => {
            if (el.scrollHeight > el.clientHeight) e.stopPropagation();
          },
          { passive: true }
        );
      };

      const onNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        onNodeCreated?.apply(this, arguments);

        const container = document.createElement("div");
        container.classList.add("pbn-prompt-preview");
        container.style.display = "flex";
        container.style.flexDirection = "column";
        container.style.gap = "6px";
        container.style.padding = "8px";
        container.style.borderRadius = "4px";
        container.style.background = "var(--comfy-input-bg, rgba(0, 0, 0, 0.18))";
        container.style.fontSize = "11px";
        container.style.width = "100%";
        container.style.minHeight = "150px";
        container.style.boxSizing = "border-box";

        const header = document.createElement("div");
        header.style.display = "flex";
        header.style.justifyContent = "space-between";
        header.style.alignItems = "center";
        header.style.flexWrap = "wrap";
        header.style.gap = "6px";

        const pills = document.createElement("div");
        pills.style.display = "flex";
        pills.style.flexWrap = "wrap";
        pills.style.gap = "4px";
        const statusPill = document.createElement("span");
        const colorPill = document.createElement("span");
        const tokPill = document.createElement("span");
        for (const p of [statusPill, colorPill, tokPill]) {
          stylePill(p);
          pills.appendChild(p);
        }
        statusPill.textContent = "Live";

        const copyBtn = document.createElement("button");
        copyBtn.textContent = "Copy";
        styleBtn(copyBtn);
        header.appendChild(pills);
        header.appendChild(copyBtn);

        const posBox = document.createElement("div");
        styleTextBox(posBox, "140px");
        posBox.textContent = "…";

        const details = document.createElement("details");
        const summary = document.createElement("summary");
        summary.style.cursor = "pointer";
        summary.style.display = "flex";
        summary.style.justifyContent = "space-between";
        summary.style.alignItems = "center";
        const sumLabel = document.createElement("span");
        sumLabel.textContent = "Negative Prompt";
        const copyNegBtn = document.createElement("button");
        copyNegBtn.textContent = "Copy Neg";
        styleBtn(copyNegBtn);
        summary.appendChild(sumLabel);
        summary.appendChild(copyNegBtn);
        const negBox = document.createElement("div");
        styleTextBox(negBox, "90px");
        negBox.style.marginTop = "4px";
        details.appendChild(summary);
        details.appendChild(negBox);

        container.appendChild(header);
        container.appendChild(posBox);
        container.appendChild(details);

        const flashCopied = (btn, label, text) => {
          copyText(text).then((ok) => {
            btn.textContent = ok ? "Copied!" : "Copy failed";
            setTimeout(() => {
              btn.textContent = label;
            }, 1200);
          });
        };
        copyBtn.addEventListener("click", () => flashCopied(copyBtn, "Copy", this._pbnPromptText || ""));
        copyNegBtn.addEventListener("click", (e) => {
          e.preventDefault();
          e.stopPropagation();
          flashCopied(copyNegBtn, "Copy Neg", this._pbnNegText || "");
        });

        this._pbnPromptText = "";
        this._pbnNegText = "";
        this._pbnPromptReqId = 0;
        this._pbnNegDialect = null;
        this._pbnNegUserToggled = false;
        let negLabel = "Negative Prompt";
        const updateSumLabel = () => {
          sumLabel.textContent = `${details.open ? "▾" : "▸"} ${negLabel}`;
        };
        details.addEventListener("toggle", () => {
          updateSumLabel();
          if (this._pbnNegAutoToggling) {
            this._pbnNegAutoToggling = false;
            return;
          }
          this._pbnNegUserToggled = true;
        });
        updateSumLabel();

        const resize = () => {
          const minSize = this.computeSize();
          this.setSize([Math.max(this.size[0], minSize[0]), Math.max(this.size[1], minSize[1])]);
          this.setDirtyCanvas(true, true);
        };

        const render = (res, status) => {
          this._pbnPromptText = res.prompt || "";
          this._pbnNegText = res.negative_prompt || "";
          posBox.textContent = this._pbnPromptText;
          negBox.textContent = this._pbnNegText;
          statusPill.textContent = status;
          colorPill.textContent = res.num_colors > 0 ? `${res.num_colors} colors` : "colors: omitted";
          const tok = res.est_tokens ?? 0;
          tokPill.textContent = `~${tok} tok`;
          const warn = res.dialect === "diffusion_img2img" && tok > 75;
          tokPill.style.background = warn ? "#f5b942" : "rgba(255, 255, 255, 0.1)";
          tokPill.style.color = warn ? "#000" : "inherit";
          tokPill.title = warn ? "Over ~75 tokens: CLIP-based models may truncate the tail" : "Rough token estimate";
          const isDiff = res.dialect === "diffusion_img2img";
          negLabel = isDiff ? "Negative Prompt" : "Negative Prompt (optional for this dialect)";
          if (this._pbnNegDialect !== res.dialect) {
            this._pbnNegDialect = res.dialect;
            this._pbnNegUserToggled = false;
          }
          if (!this._pbnNegUserToggled) {
            if (details.open !== isDiff) {
              this._pbnNegAutoToggling = true;
              details.open = isDiff;
            }
          }
          updateSumLabel();
          resize();
        };

        const collectPayload = () => {
          const payload = {};
          for (const w of this.widgets || []) {
            if (
              ["style", "detail_level", "num_colors", "dialect", "no_outlines", "subject_focus", "background"].includes(
                w.name
              )
            ) {
              payload[w.name] = w.value;
            }
          }
          return payload;
        };

        let timer = null;
        this._pbnSchedulePromptPreview = (delayMs = 0) => {
          clearTimeout(timer);
          timer = setTimeout(async () => {
            const reqId = ++this._pbnPromptReqId;
            const hasLinked = (this.inputs || []).some((inp) => inp.link != null);
            try {
              const resp = await api.fetchApi("/pbn/preview_prompt", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(collectPayload()),
              });
              if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
              const res = await resp.json();
              if (reqId !== this._pbnPromptReqId) return;
              render(res, hasLinked ? "Linked: run to resolve" : "Live");
            } catch (e) {
              if (reqId !== this._pbnPromptReqId) return;
              statusPill.textContent = "Preview unavailable";
            }
          }, delayMs);
        };

        for (const w of this.widgets || []) {
          const orig = w.callback;
          w.callback = (...args) => {
            orig?.apply(w, args);
            this._pbnSchedulePromptPreview(w.name === "subject_focus" ? 120 : 0);
          };
          if (w.name === "subject_focus" && w.inputEl) {
            w.inputEl.addEventListener("input", () => this._pbnSchedulePromptPreview(120));
          }
        }

        this.addDOMWidget("pbn_prompt_preview", "custom", container, {
          serialize: false,
          getValue() {
            return "";
          },
          setValue(v) {},
        });

        this._pbnRenderPrompt = render;
        this._pbnSchedulePromptPreview(0);
      };

      const onConfigure = nodeType.prototype.onConfigure;
      nodeType.prototype.onConfigure = function () {
        const r = onConfigure?.apply(this, arguments);
        // widget values are restored after onNodeCreated
        setTimeout(() => this._pbnSchedulePromptPreview?.(0), 0);
        return r;
      };

      const onConnectionsChange = nodeType.prototype.onConnectionsChange;
      nodeType.prototype.onConnectionsChange = function () {
        const r = onConnectionsChange?.apply(this, arguments);
        this._pbnSchedulePromptPreview?.(0);
        return r;
      };

      const onExecuted = nodeType.prototype.onExecuted;
      nodeType.prototype.onExecuted = function (message) {
        onExecuted?.apply(this, arguments);
        const res = message?.pbn_prompt?.[0];
        if (res && this._pbnRenderPrompt) {
          this._pbnPromptReqId++; // drop in-flight live previews
          this._pbnRenderPrompt(res, "Executed");
        }
      };
    }
  },
});
