import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

/**
 * Paint By Number Node - SVG Vector Preview Extension
 *
 * This extension adds a custom DOM widget to the PaintByNumberNode to render
 * the generated SVG as a vector graphic using an <img> tag. This provides
 * a sharp, scalable preview alongside the pixel-based preview.
 */
app.registerExtension({
  name: "pbn.preview",
  async beforeRegisterNodeDef(nodeType, nodeData, app) {
    if (nodeData.name === "PaintByNumberNode") {
      // 1. Hook onNodeCreated to initialize the preview container
      const onNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        onNodeCreated?.apply(this, arguments);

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
