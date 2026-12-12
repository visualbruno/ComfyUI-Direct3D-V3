"""Convert a full-precision Direct3D-V3 model to INT8 ("direct3d-v3-w8g32", see models/int8.py).

    python -m direct3d.quantize_int8 wushuang98/Direct3D-V3-1.1 <output folder>

The source is a model folder or a Hugging Face repository. Every Linear weight with at least
65,536 values becomes int8 with one fp32 scale per group of 32 input weights; all other tensors
are kept in fp32. Configs, model_index.json and LICENSE are copied unchanged.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from .models import int8
from .models.sparse_dit import SparseDiT
from .pipeline import RESOLUTIONS

MIN_PARAMS = 65_536
GROUP = int8.DEFAULT_GROUP


def quantize(weight):
    """Return (int8 weight, fp32 scales) with scale = max(|w|) / 127 for each group of GROUP inputs."""
    out_features, in_features = weight.shape
    groups = weight.float().view(out_features, in_features // GROUP, GROUP)
    scale = groups.abs().amax(dim=2, keepdim=True) / 127
    # All-zero groups get scale 0; dividing by a tiny value keeps their int8 values at 0.
    q8 = (groups / scale.clamp_min(torch.finfo(torch.float32).tiny)).round_().clamp_(-127, 127).to(torch.int8)
    return q8.view(out_features, in_features), scale.view(out_features, in_features // GROUP)


def convert_stage(source, target, config):
    with torch.device("meta"):
        model = SparseDiT(**config)
    linears = {f"{name}.weight" for name, module in model.named_modules() if type(module) is nn.Linear}
    tensors = {}
    with safe_open(source, framework="pt", device="cpu") as archive:
        for key in archive.keys():
            tensor = archive.get_tensor(key)
            if key in linears and tensor.numel() >= MIN_PARAMS and tensor.shape[1] % GROUP == 0:
                tensors[key + int8.Q_SUFFIX], tensors[key + int8.S_SUFFIX] = quantize(tensor)
            else:
                tensors[key] = tensor.float()
    save_file(tensors, target, metadata={"format": int8.FORMAT, "group": str(GROUP)})


def main():
    parser = argparse.ArgumentParser(description="Convert a Direct3D-V3 model to INT8 (w8g32).")
    parser.add_argument("source", help="model folder or Hugging Face repository, e.g. wushuang98/Direct3D-V3-1.1")
    parser.add_argument("output", type=Path, help="folder for the INT8 model")
    args = parser.parse_args()

    source = Path(args.source)
    if not source.is_dir():
        source = Path(snapshot_download(args.source, allow_patterns=["*.json", "shape_transformers_*/*", "LICENSE"]))
    index = json.loads((source / "model_index.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("model_index.json", "config.json", "LICENSE"):
        if (source / name).is_file():
            shutil.copyfile(source / name, args.output / name)
    for stage in RESOLUTIONS:
        folder = index.get(f"shape_transformers_{stage}")
        if folder is None or not (source / folder / "model.safetensors").is_file():
            continue
        (args.output / folder).mkdir(exist_ok=True)
        shutil.copyfile(source / folder / "config.json", args.output / folder / "config.json")
        config = json.loads((source / folder / "config.json").read_text(encoding="utf-8"))
        print(f"Quantizing the {stage} stage")
        convert_stage(source / folder / "model.safetensors", args.output / folder / "model.safetensors", config["denoiser"])


if __name__ == "__main__":
    main()
