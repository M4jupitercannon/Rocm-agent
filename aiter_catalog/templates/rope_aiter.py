"""AITER Rotary Position Embedding integration template."""
import torch
import torch.nn as nn

try:
    from aiter import rope_fwd
    AITER_AVAILABLE = True
except ImportError:
    AITER_AVAILABLE = False


def apply_rotary_emb_pytorch(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Standard PyTorch RoPE implementation."""
    x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class Model(nn.Module):
    """Reference PyTorch RoPE."""
    def __init__(self, head_dim):
        super().__init__()
        self.head_dim = head_dim

    def forward(self, x, cos, sin):
        return apply_rotary_emb_pytorch(x, cos, sin)


class ModelNew(nn.Module):
    """AITER-optimized RoPE (when available, falls back to PyTorch)."""
    def __init__(self, head_dim):
        super().__init__()
        self.head_dim = head_dim

    def forward(self, x, cos, sin):
        if AITER_AVAILABLE and x.is_cuda:
            output = torch.empty_like(x)
            rope_fwd(output, x, cos, sin)
            return output
        return apply_rotary_emb_pytorch(x, cos, sin)


def get_inputs():
    B, S, H, D = 1, 128, 32, 128
    return [
        torch.randn(B, S, H, D, dtype=torch.float16, device="cuda"),
        torch.randn(1, S, 1, D // 2, dtype=torch.float16, device="cuda"),
        torch.randn(1, S, 1, D // 2, dtype=torch.float16, device="cuda"),
    ]

def get_init_inputs():
    return [128]
