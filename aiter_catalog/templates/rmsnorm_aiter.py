"""AITER RMSNorm integration template.

Replaces PyTorch RMSNorm with aiter.rmsnorm2d_fwd for ROCm acceleration.
"""
import torch
import torch.nn as nn

AITER_AVAILABLE = False
try:
    from aiter import rmsnorm2d_fwd
    _arch = torch.cuda.get_device_properties(0).gcnArchName
    if _arch.startswith("gfx94") or _arch.startswith("gfx95"):
        AITER_AVAILABLE = True
    del _arch
except (ImportError, Exception):
    pass


class AiterRMSNorm(nn.Module):
    """Drop-in replacement for RMSNorm using AITER CK backend."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if AITER_AVAILABLE and x.is_cuda:
            return rmsnorm2d_fwd(x.clone(), self.weight, self.eps)
        variance = x.pow(2).mean(-1, keepdim=True)
        return self.weight * x * torch.rsqrt(variance + self.eps)


class Model(nn.Module):
    """Reference PyTorch RMSNorm."""
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float16))
        self.eps = eps

    def forward(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        return self.weight * x * torch.rsqrt(variance + self.eps)


class ModelNew(nn.Module):
    """AITER-optimized RMSNorm."""
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float16))
        self.eps = eps

    def forward(self, x):
        return rmsnorm2d_fwd(x.clone(), self.weight, self.eps)


def get_inputs():
    return [torch.randn(1, 128, 4096, dtype=torch.float16, device="cuda")]

def get_init_inputs():
    return [4096]
