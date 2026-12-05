# AGENTS.md

## Purpose
- Maintain the ComfyUI PBN node using V3 API and modular backend.
- Use 'comfyui-node-*' development skills for all node-related tasks.

## Commands
- Test: `../../venv/bin/python tests/run_tests.py`
- *Note: The `../../venv` path assumes this repository is located within `ComfyUI/custom_nodes/` and uses the ComfyUI virtual environment.*

## Non-obvious conventions
- **Mocks**: Always use `run_tests.py`; it loads ComfyUI mocks in `tests/conftest.py`.
- **Imports**: In tests, use package-level: `from pbn_node.backend...`.

## Done criteria
- **Docs updated**: ARCHITECTURE.md reflects the changes (if needed). README.md is only a short pointer.
- **Visual quality check**: Produce a PBN from `example_inputs/cake-flat.png` (metrics + visual inspection of rendered outputs) after each session to judge quality and prevent regressions.
