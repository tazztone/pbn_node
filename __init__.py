from comfy_api.latest import ComfyExtension, io

from .pbn_eval_node import PBNEvalNode
from .pbn_node import PaintByNumberNode
from .pbn_prompt_node import PBNPromptNode, register_prompt_routes


class PBNExtension(ComfyExtension):
    async def on_load(self) -> None:
        register_prompt_routes()

    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [PaintByNumberNode, PBNEvalNode, PBNPromptNode]


async def comfy_entrypoint() -> PBNExtension:
    return PBNExtension()


WEB_DIRECTORY = "./js"
__all__ = ["comfy_entrypoint", "WEB_DIRECTORY"]
