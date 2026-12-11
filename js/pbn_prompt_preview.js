import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

/**
 * PBNPromptNode live preview: shows the generated prompt / negative prompt under the node.
 * Widget values are POSTed to /pbn/preview_prompt (Python build_prompt is the single source of truth).
 * Linked inputs only resolve on run, so onExecuted delivers the exact payload.
 */
const STYLE_ID = "pbn-prompt-preview-styles";
const PREVIEW_WIDGET = "pbn_prompt_preview";
const DEFAULT_NEG_LABEL = "Negative Prompt";

const NEG_LABELS = {
  diffusion_img2img: DEFAULT_NEG_LABEL,
  edit_instruction: "Negative Prompt (optional for edit models)",
  flux_natural: "Negative Prompt (ignored by Flux)",
};

function injectStyles() {
  if (document.getElementById(STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = STYLE_ID;
  style.textContent = `
    .pbn-prompt-preview { display: flex; flex-direction: column; gap: 6px; padding: 8px; border-radius: 4px;
      background: var(--comfy-input-bg, rgba(0, 0, 0, 0.18)); font-size: 11px; width: 100%; min-height: 110px;
      box-sizing: border-box; }
    .pbn-pp-header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; }
    .pbn-pp-pills { display: flex; flex-wrap: wrap; gap: 4px; }
    .pbn-pp-pill { padding: 1px 6px; border-radius: 9px; font-size: 10px; background: rgba(255, 255, 255, 0.1); }
    .pbn-pp-pill--warn { background: #f5b942; color: #000; }
    .pbn-pp-btn { padding: 2px 6px; font-size: 11px; cursor: pointer; border-radius: 3px; color: inherit;
      border: 1px solid rgba(255, 255, 255, 0.25); background: rgba(255, 255, 255, 0.08); }
    .pbn-pp-box { white-space: pre-wrap; word-break: break-word; user-select: text; max-height: 140px;
      overflow-y: auto; padding: 6px; border-radius: 3px; background: rgba(0, 0, 0, 0.22); line-height: 1.4; }
    .pbn-pp-box--neg { max-height: 90px; margin-top: 4px; }
    .pbn-pp-summary { cursor: pointer; display: flex; justify-content: space-between; align-items: center; }
    .pbn-pp-details--muted .pbn-pp-summary, .pbn-pp-details--muted .pbn-pp-box { opacity: 0.55; }
  `;
  document.head.appendChild(style);
}

async function copyText(text) {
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
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function button(label) {
  const btn = el("button", "pbn-pp-btn", label);
  btn.type = "button";
  return btn;
}

function scrollBox(className) {
  const box = el("div", className);
  // keep wheel scrolling inside the box instead of zooming the canvas
  box.addEventListener(
    "wheel",
    (e) => {
      if (box.scrollHeight > box.clientHeight) e.stopPropagation();
    },
    { passive: true }
  );
  return box;
}

app.registerExtension({
  name: "pbn.prompt_preview",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "PBNPromptNode") return;
    injectStyles();

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      onNodeCreated?.apply(this, arguments);

      const container = el("div", "pbn-prompt-preview");
      const header = el("div", "pbn-pp-header");
      const pills = el("div", "pbn-pp-pills");
      const statusPill = el("span", "pbn-pp-pill", "Live");
      const palettePill = el("span", "pbn-pp-pill");
      const tokPill = el("span", "pbn-pp-pill");
      pills.append(statusPill, palettePill, tokPill);
      const copyBtn = button("Copy");
      header.append(pills, copyBtn);

      const posBox = scrollBox("pbn-pp-box");
      posBox.textContent = "…";

      const details = el("details");
      const summary = el("summary", "pbn-pp-summary");
      const sumLabel = el("span");
      const copyNegBtn = button("Copy Neg");
      summary.append(sumLabel, copyNegBtn);
      const negBox = scrollBox("pbn-pp-box pbn-pp-box--neg");
      details.append(summary, negBox);

      container.append(header, posBox, details);

      this._pbnPromptText = "";
      this._pbnNegText = "";
      this._pbnPromptReqId = 0;
      this._pbnNegDialect = null;
      this._pbnNegUserToggled = false;
      this._pbnNegAutoToggling = false;
      let negLabel = DEFAULT_NEG_LABEL;

      const resize = () => {
        const minSize = this.computeSize();
        this.setSize([Math.max(this.size[0], minSize[0]), Math.max(this.size[1], minSize[1])]);
        this.setDirtyCanvas(true, true);
      };
      const updateSumLabel = () => {
        sumLabel.textContent = `${details.open ? "▾" : "▸"} ${negLabel}`;
      };

      details.addEventListener("toggle", () => {
        updateSumLabel();
        resize();
        if (this._pbnNegAutoToggling) {
          this._pbnNegAutoToggling = false;
          return;
        }
        this._pbnNegUserToggled = true;
      });
      updateSumLabel();

      const flashCopied = (btn, label, text) => {
        copyText(text).then((ok) => {
          btn.textContent = ok ? "Copied!" : "Copy failed";
          setTimeout(() => {
            btn.textContent = label;
          }, 1200);
        });
      };
      copyBtn.addEventListener("click", () => flashCopied(copyBtn, "Copy", this._pbnPromptText));
      copyNegBtn.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        flashCopied(copyNegBtn, "Copy Neg", this._pbnNegText);
      });

      const render = (res, status) => {
        this._pbnPromptText = res.prompt || "";
        this._pbnNegText = res.negative_prompt || "";
        posBox.textContent = this._pbnPromptText;
        negBox.textContent = this._pbnNegText;
        statusPill.textContent = status;
        palettePill.textContent = res.palette_label || (res.color_palette || "faithful").replace(/_/g, " ");

        const tok = res.est_tokens ?? 0;
        const warn = res.dialect === "diffusion_img2img" && tok > 75;
        tokPill.textContent = `~${tok} tok`;
        tokPill.classList.toggle("pbn-pp-pill--warn", warn);
        tokPill.title = warn ? "Over ~75 tokens: CLIP-based models may truncate the tail" : "Rough token estimate";

        const dialect = res.dialect;
        const wantOpen = dialect === "diffusion_img2img";
        negLabel = NEG_LABELS[dialect] || DEFAULT_NEG_LABEL;
        details.classList.toggle("pbn-pp-details--muted", dialect === "flux_natural");
        if (this._pbnNegDialect !== dialect) {
          this._pbnNegDialect = dialect;
          this._pbnNegUserToggled = false;
        }
        if (!this._pbnNegUserToggled && details.open !== wantOpen) {
          this._pbnNegAutoToggling = true;
          details.open = wantOpen;
        }
        updateSumLabel();
        resize();
      };

      // All real widgets feed the preview; no hardcoded name list to drift from the Python schema.
      const isInputWidget = (w) => w.name && w.name !== PREVIEW_WIDGET && w.type !== "custom";
      const collectPayload = () => {
        const payload = {};
        for (const w of this.widgets || []) {
          if (isInputWidget(w)) payload[w.name] = w.value;
        }
        return payload;
      };

      let timer = null;
      this._pbnCancelPromptPreview = () => {
        clearTimeout(timer);
        this._pbnPromptReqId++;
      };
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
        if (!isInputWidget(w)) continue;
        const orig = w.callback;
        w.callback = (...args) => {
          orig?.apply(w, args);
          this._pbnSchedulePromptPreview(w.inputEl ? 120 : 0);
        };
        if (w.inputEl) w.inputEl.addEventListener("input", () => this._pbnSchedulePromptPreview(120));
      }

      this.addDOMWidget(PREVIEW_WIDGET, "custom", container, {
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

    const onRemoved = nodeType.prototype.onRemoved;
    nodeType.prototype.onRemoved = function () {
      this._pbnCancelPromptPreview?.();
      return onRemoved?.apply(this, arguments);
    };
  },
});
