"""AITER GEMM integration templates.

Covers A16W16 (BF16/FP16), A8W8 (INT8), and A4W4 (INT4) variants.
Note: rocBLAS is often already near-optimal for A16W16 — benchmark before replacing.
"""
import torch
import torch.nn as nn

try:
    from aiter import gemm_a16w16, gemm_a8w8
    AITER_GEMM_AVAILABLE = True
except ImportError:
    AITER_GEMM_AVAILABLE = False


class Model(nn.Module):
    """Reference PyTorch linear layer."""
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=torch.float16))
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float16))

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight, self.bias)


class ModelNew(nn.Module):
    """AITER GEMM A16W16 — use only if benchmarks show improvement over rocBLAS."""
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=torch.float16))
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float16))

    def forward(self, x):
        if AITER_GEMM_AVAILABLE and x.is_cuda:
            out = gemm_a16w16(x, self.weight.T)
            return out + self.bias
        return torch.nn.functional.linear(x, self.weight, self.bias)


def get_inputs():
    return [torch.randn(1, 64, 4096, dtype=torch.float16, device="cuda")]

def get_init_inputs():
    return [4096, 11008]
