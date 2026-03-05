"""AITER LayerNorm integration template.

Includes both standalone LayerNorm and fused Residual+LayerNorm.
"""
import torch
import torch.nn as nn

try:
    from aiter import layer_norm, layernorm2d_fwd_with_add
    AITER_AVAILABLE = True
except ImportError:
    AITER_AVAILABLE = False


class AiterLayerNorm(nn.Module):
    """Drop-in replacement for LayerNorm using AITER."""

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if AITER_AVAILABLE and x.is_cuda:
            return layer_norm(x, self.weight, self.bias, self.eps)
        return torch.nn.functional.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)


class AiterFusedResidualLayerNorm(nn.Module):
    """Fused residual add + layer normalization.

    Instead of: hidden = hidden + residual; hidden = layernorm(hidden)
    Does both in one kernel pass, halving memory traffic.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor, residual: torch.Tensor):
        if AITER_AVAILABLE and hidden_states.is_cuda:
            output = torch.empty_like(hidden_states)
            residual_out = torch.empty_like(hidden_states)
            layernorm2d_fwd_with_add(
                output, hidden_states, residual, residual_out,
                self.weight, self.bias, self.eps
            )
            return output, residual_out
        combined = hidden_states + residual
        normed = torch.nn.functional.layer_norm(
            combined, (combined.shape[-1],), self.weight, self.bias, self.eps
        )
        return normed, combined


class Model(nn.Module):
    """Reference PyTorch LayerNorm."""
    def __init__(self, hidden_size, eps=1e-5):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, eps=eps)

    def forward(self, x):
        return self.norm(x)


class ModelNew(nn.Module):
    """AITER-optimized LayerNorm."""
    def __init__(self, hidden_size, eps=1e-5):
        super().__init__()
        self.norm = AiterLayerNorm(hidden_size, eps=eps)

    def forward(self, x):
        return self.norm(x)


def get_inputs():
    return [torch.randn(1, 64, 4096, dtype=torch.float16, device="cuda")]

def get_init_inputs():
    return [4096]
