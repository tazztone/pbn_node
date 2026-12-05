# ComfyUI Paint by Number

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://python.org)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-custom%20node-orange)](https://github.com/comfyanonymous/ComfyUI)
[![Lint](https://img.shields.io/badge/lint-ruff-purple)](https://docs.astral.sh/ruff/)

A ComfyUI custom node that turns images into printable paint-by-number
templates: perceptually quantized colors, shared-border vector regions, numbered
labels, and SVG, raster, and palette-chart outputs.

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/tazztone/pbn_node
pip install -r pbn_node/requirements.txt
```

Restart ComfyUI. The node appears under **Image > Process > Paint By Number**.

## Documentation

Everything else — node inputs and outputs, presets, pipeline stages, rendering,
testing, development commands, and the roadmap — lives in
[ARCHITECTURE.md](ARCHITECTURE.md).

## License

MIT
