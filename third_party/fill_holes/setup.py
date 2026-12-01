import sys
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from build_info import wheel_version  # noqa: E402

setup(
    name="fillhole_cpp",
    version=wheel_version("0.1.0"),
    ext_modules=[
        CUDAExtension(
            name="fillhole_cpp",
            sources=["src/fillhole.cpp", "src/fillhole_kernel.cu"],
            # Let PyTorch select its required C++ standard.
            extra_compile_args=["-O3"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
