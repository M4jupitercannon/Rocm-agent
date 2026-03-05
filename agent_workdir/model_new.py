"""Template: Optimized model using AITER / Triton kernels.

Must have the same interface as model.py: ModelNew with same init args and forward signature.
kernel_tester expects Model, ModelNew, get_inputs, get_init_inputs all in one file.
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl


class Model(nn.Module):
    """Reference PyTorch RMSNorm (baseline for comparison)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float16))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        return (self.weight * x * torch.rsqrt(variance + self.eps)).to(x.dtype)


@triton.jit
def _rmsnorm_kernel(
    x_ptr, w_ptr, out_ptr,
    stride_x, N: tl.constexpr, eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Example: Triton RMSNorm kernel for ROCm."""
    row = tl.program_id(0)
    x_start = x_ptr + row * stride_x
    out_start = out_ptr + row * stride_x

    var = tl.zeros([BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_start + cols, mask=mask, other=0.0).to(tl.float32)
        var += x * x
    var = tl.sum(var) / N

    rrms = tl.math.rsqrt(var + eps)

    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_start + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        result = x * rrms * w
        tl.store(out_start + cols, result.to(tl.float16), mask=mask)


class ModelNew(nn.Module):
    """Optimized RMSNorm using Triton (or AITER if available)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float16))
        self.eps = eps
        self.hidden_size = hidden_size

        self._use_aiter = False
        try:
            from aiter import rmsnorm2d_fwd  # noqa: F401
            arch = torch.cuda.get_device_properties(0).gcnArchName
            if arch.startswith("gfx94") or arch.startswith("gfx95"):
                self._use_aiter = True
        except (ImportError, Exception):
            pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._use_aiter:
            from aiter import rmsnorm2d_fwd
            return rmsnorm2d_fwd(x.clone(), self.weight, self.eps)

        B = x.shape[0] * (x.shape[1] if x.dim() > 2 else 1)
        N = self.hidden_size
        x_flat = x.reshape(-1, N)
        out = torch.empty_like(x_flat)
        BLOCK_N = triton.next_power_of_2(N) if N <= 8192 else 1024
        _rmsnorm_kernel[(B,)](x_flat, self.weight, out, x_flat.stride(0), N, self.eps, BLOCK_N)
        return out.reshape(x.shape)


def get_inputs():
    return [torch.randn(1, 128, 4096, dtype=torch.float16, device="cuda")]

def get_init_inputs():
    return [4096]
