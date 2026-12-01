import importlib
import logging

from comfy_api.latest import ComfyExtension, IO
from typing_extensions import override


def _ensure_extensions():
    """Install the bundled CUDA extension wheels if they are not importable yet."""
    try:
        import cudavoxelize  # noqa: F401
        import fillhole_cpp  # noqa: F401
        return
    except ImportError:
        pass
    from .install import ensure_wheels

    logging.getLogger("ComfyUI-Direct3D-V3").info("Installing the Direct3D-V3 CUDA extensions")
    ensure_wheels()
    importlib.invalidate_caches()


_ensure_extensions()

from .nodes import NODES  # noqa: E402


class Direct3DV3Extension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return NODES


async def comfy_entrypoint() -> Direct3DV3Extension:
    return Direct3DV3Extension()
