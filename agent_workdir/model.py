"""Template: Original PyTorch model to optimize.

Replace this with the actual model from the analysis pipeline.
Pattern: Model class + get_inputs() + get_init_inputs()
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    """Example: RMSNorm (replace with actual target operation)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float16))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        return (self.weight * x * torch.rsqrt(variance + self.eps)).to(x.dtype)


def get_inputs():
    """Returns a list of input tensors for Model.forward()."""
    return [torch.randn(1, 128, 4096, dtype=torch.float16, device="cuda")]


def get_init_inputs():
    """Returns a list of args for Model.__init__()."""
    return [4096]
