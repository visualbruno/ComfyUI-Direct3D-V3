import torch
from safetensors import safe_open
from torch import nn

from . import int8
from .fp8 import SCALE_SUFFIX, FP8Linear, fp8_layer_names, quantize_weight
from .sparse_dit import SparseDiT


def _replace_linears(model, names, make):
    """Swap the named nn.Linear modules for make(linear)."""
    for name in names:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, make(getattr(parent, child)))


def _find_prefix(names, keys, allow_wrapped, path):
    # A quantized weight is stored as "<key>.q8" (INT8) instead of "<key>".
    prefixes = ("", "model.", "model.model.") if allow_wrapped else ("",)
    for prefix in prefixes:
        if all(prefix + key in names or prefix + key + int8.Q_SUFFIX in names for key in keys):
            return prefix
    raise ValueError(f"Checkpoint {path} does not match the configured SparseDiT parameters.")


def load_denoiser(path, config, dtype, *, allow_wrapped=False, device="cpu", fp8=None):
    """Load a SparseDiT checkpoint in full precision, FP8 or INT8 (w8g32) format.

    fp8=None keeps the precision the checkpoint was saved in: FP8 checkpoints (from
    tools/convert_checkpoint.py) and INT8 checkpoints stay quantized in memory.
    fp8=True quantizes a full-precision checkpoint to FP8 while loading.
    fp8=False expands a quantized checkpoint to `dtype`.
    Tensors are converted one at a time straight onto `device`, so a full-precision
    checkpoint is never fully materialized in memory.
    """
    with torch.device("meta"):
        model = SparseDiT(**config)
    keys = list(model.state_dict().keys())
    with safe_open(path, framework="pt", device="cpu") as archive:
        names = set(archive.keys())
        metadata = archive.metadata() or {}
        prefix = _find_prefix(names, keys, allow_wrapped, path)

        def read(key):
            return archive.get_tensor(prefix + key).to(device=device)

        int8_layers = {key[: -len(".weight")] for key in keys if prefix + key + int8.Q_SUFFIX in names}
        stored_fp8 = any(name.endswith(SCALE_SUFFIX) for name in names)
        if int8_layers and fp8:
            raise ValueError(f"{path} is already quantized to INT8 and cannot be loaded as FP8.")
        keep_quantized = fp8 is None
        use_fp8 = (stored_fp8 and keep_quantized) or (fp8 is True and not int8_layers)
        group = int(metadata.get("group", int8.DEFAULT_GROUP))
        fp8_weights = {f"{name}.weight" for name in fp8_layer_names(model)} if (stored_fp8 or use_fp8) else set()

        tensors = {}
        for key in keys:
            layer = key[: -len(".weight")]
            if layer in int8_layers and key.endswith(".weight"):
                q8, scale = read(key + int8.Q_SUFFIX), read(key + int8.S_SUFFIX)
                if keep_quantized:
                    tensors[layer + int8.Q_SUFFIX], tensors[layer + int8.S_SUFFIX] = q8, scale.float()
                else:
                    tensors[key] = int8.dequantize(q8, scale, group, dtype)
            elif key in fp8_weights:
                scale_key = layer + SCALE_SUFFIX
                weight, scale = (read(key), read(scale_key)) if stored_fp8 else quantize_weight(read(key))
                if use_fp8:
                    tensors[key], tensors[scale_key] = weight, scale
                else:
                    tensors[key] = (weight.float() * scale).to(dtype)
            else:
                tensors[key] = read(key).to(dtype=dtype)

    if int8_layers and keep_quantized:
        _replace_linears(
            model, sorted(int8_layers),
            lambda linear: int8.Int8Linear(
                linear.in_features, linear.out_features, linear.bias is not None,
                group=group, compute_dtype=dtype, device="meta",
            ),
        )
    if use_fp8:
        _replace_linears(
            model, sorted(key[: -len(".weight")] for key in fp8_weights),
            lambda linear: FP8Linear(
                linear.in_features, linear.out_features, linear.bias is not None,
                compute_dtype=dtype, device="meta",
            ),
        )
    model.load_state_dict(tensors, assign=True, strict=True)
    return model.eval()
