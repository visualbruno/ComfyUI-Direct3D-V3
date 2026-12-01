import sys
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from build_info import wheel_version  # noqa: E402

setup(
    name="cudavoxelize",
    version=wheel_version("0.1.0"),
    ext_modules=[
        CUDAExtension("cudavoxelize", ["src/voxel_kernel.cu", "src/voxel_cuda.cpp"]),
    ],
    cmdclass={"build_ext": BuildExtension},
)
