"""Install the prebuilt fill_holes and voxelization CUDA extensions that match this environment.

ComfyUI-Manager runs this file after installing the node; it can also be run by hand with the
ComfyUI Python. Wheels live in wheels/windows and wheels/linux, named after the torch / CUDA build
they were compiled for (see third_party/build_info.py). Without a matching wheel, build one with
third_party/build_wheels.py.
"""

import subprocess
import sys
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGES = ("fillhole_cpp", "cudavoxelize")


def _build_tag():
    sys.path.insert(0, str(HERE / "third_party"))
    try:
        from build_info import build_tag
    finally:
        sys.path.pop(0)
    return build_tag()


def _wheel_folder():
    return HERE / "wheels" / ("windows" if sys.platform == "win32" else "linux")


def _installed_version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def ensure_wheels(quiet=False):
    """Install each extension wheel unless the matching version is already installed.

    Returns the packages that are still missing (no matching wheel and nothing installed).
    """
    tag = _build_tag()
    python = f"cp{sys.version_info.major}{sys.version_info.minor}"
    platform = "win_amd64" if sys.platform == "win32" else "linux_x86_64"
    missing = []
    for package in PACKAGES:
        wheels = sorted(_wheel_folder().glob(f"{package}-*+{tag}-{python}-{python}-{platform}.whl"))
        if not wheels:
            if _installed_version(package) is None:
                missing.append(package)
            if not quiet:
                print(f"[Direct3D-V3] No prebuilt {package} wheel for {tag} / {python} / {platform}.")
            continue
        wheel = wheels[-1]
        version = wheel.name.split("-")[1]
        if _installed_version(package) == version:
            continue
        print(f"[Direct3D-V3] Installing {wheel.name}")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(wheel)], check=True
        )
    if missing and not quiet:
        print(
            "[Direct3D-V3] Build the missing extensions for this environment with "
            f"'{sys.executable} {HERE / 'third_party' / 'build_wheels.py'}', then run install.py again."
        )
    return missing


if __name__ == "__main__":
    sys.exit(1 if ensure_wheels() else 0)
