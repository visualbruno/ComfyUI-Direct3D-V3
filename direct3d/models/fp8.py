"""Weight-only FP8 storage for the SparseDiT linear layers.

Weights are stored as float8_e4m3fn with one fp32 scale per output channel and are
expanded back to the activation dtype right before each matmul. This halves the
memory taken by the weights compared with fp16. The computation itself still runs
in fp16/bf16, so it works on any CUDA GPU, including ones without FP8 tensor cores
(anything older than Ada / sm_89).
"""

import torch
import torch.nn.functional as F
from torch import nn

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8_DTYPE).max
SCALE_SUFFIX = ".weight_scale"
# Small layers (embeddings, the pixel decoder's tiny MLPs, output heads) are a negligible
# share of the weights but sit closest to the input and output, so they stay in fp16.
MIN_FP8_PARAMS = 1_000_000


class FP8Linear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, *, compute_dtype=torch.float16, device=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.compute_dtype = compute_dtype
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=FP8_DTYPE, device=device), requires_grad=False
        )
        self.weight_scale = nn.Parameter(
            torch.empty(out_features, 1, dtype=torch.float32, device=device), requires_grad=False
        )
        self.bias = (
            nn.Parameter(torch.empty(out_features, dtype=compute_dtype, device=device), requires_grad=False)
            if bias
            else None
        )

    def forward(self, x):
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        weight = self.weight.to(dtype) * self.weight_scale.to(dtype)
        bias = None if self.bias is None else self.bias.to(dtype)
        return F.linear(x.to(dtype), weight, bias)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


def quantize_weight(weight):
    """Return (fp8 weight, per-output-channel fp32 scale) for a 2D weight."""
    weight = weight.float()
    scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / FP8_MAX
    return (weight / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE), scale


def fp8_layer_names(model):
    """Names of the linear layers that are stored in FP8."""
    return [
        name
        for name, module in model.named_modules()
        if type(module) is nn.Linear and module.weight.numel() >= MIN_FP8_PARAMS
    ]
