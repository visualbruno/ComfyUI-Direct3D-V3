"""Build the fill_holes and voxelization CUDA extensions as wheels for the running Python / torch.

Run it with the Python of the ComfyUI environment the wheels are meant for:

    Windows (from an "x64 Native Tools" prompt, or after calling vcvars64.bat):
        set DISTUTILS_USE_SDK=1
        set CUDA_HOME=C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.0
        python third_party\\build_wheels.py
    Linux:
        CUDA_HOME=/usr/local/cuda-12.8 python third_party/build_wheels.py
      nvcc only accepts host compilers up to a certain GCC version (GCC 13 for CUDA 12.8). If the default
      GCC is newer, install an older one (e.g. sudo apt install g++-13) and select it:
        CC=gcc-13 CXX=g++-13 NVCC_PREPEND_FLAGS="-ccbin g++-13" CUDA_HOME=/usr/local/cuda-12.8 \
            python third_party/build_wheels.py

The CUDA toolkit must have the same major version as torch.version.cuda. Wheels are written to
wheels/windows or wheels/linux and named after the torch / CUDA build, e.g.
fillhole_cpp-0.1.0+torch2.10.cu130-cp313-cp313-win_amd64.whl.
By default they target every GPU architecture the installed torch supports; set
TORCH_CUDA_ARCH_LIST to override.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
EXTENSIONS = ("fill_holes", "voxelization")


def default_arch_list():
    archs = [arch.removeprefix("sm_") for arch in torch.cuda.get_arch_list() if arch.startswith("sm_")]
    if not archs:
        raise SystemExit("torch reports no CUDA architectures; set TORCH_CUDA_ARCH_LIST.")
    versions = [f"{arch[:-1]}.{arch[-1]}" for arch in archs]
    # PTX for the newest architecture lets future GPUs JIT-compile the kernels.
    versions[-1] += "+PTX"
    return ";".join(versions)


def main():
    platform = "windows" if sys.platform == "win32" else "linux"
    out = HERE.parent / "wheels" / platform
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("TORCH_CUDA_ARCH_LIST", default_arch_list())
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, archs {env['TORCH_CUDA_ARCH_LIST']}", flush=True)
    # Build from a copy so the source folders stay free of build/ and egg-info/ output.
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "third_party"
        shutil.copytree(HERE, source, ignore=shutil.ignore_patterns("build", "*.egg-info", "__pycache__"))
        for name in EXTENSIONS:
            print(f"Building {name}...", flush=True)
            subprocess.run(
                [sys.executable, "-m", "pip", "wheel", "--no-build-isolation", "--no-deps",
                 "-w", str(out), str(source / name)],
                check=True, env=env,
            )
    print(f"Wheels written to {out}")


if __name__ == "__main__":
    main()
