from comfy_api.latest import ComfyExtension, io

from .pbn_eval_node import PBNEvalNode
from .pbn_node import PaintByNumberNode


class PBNExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [PaintByNumberNode, PBNEvalNode]


async def comfy_entrypoint() -> PBNExtension:
    return PBNExtension()


WEB_DIRECTORY = "./js"
__all__ = ["comfy_entrypoint", "WEB_DIRECTORY"]
