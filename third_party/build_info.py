"""Version tags shared by the extension builds and install.py.

A compiled extension only works with the torch / CUDA build it was compiled against, so wheels
carry it as a local version, e.g. ``0.1.0+torch2.10.cu130``. install.py uses the same tag to pick
the wheel matching the running environment.
"""

import torch


def build_tag():
    torch_version = ".".join(torch.__version__.split("+")[0].split(".")[:2])
    cuda = (torch.version.cuda or "").replace(".", "")
    return f"torch{torch_version}.cu{cuda}"


def wheel_version(base):
    return f"{base}+{build_tag()}"
