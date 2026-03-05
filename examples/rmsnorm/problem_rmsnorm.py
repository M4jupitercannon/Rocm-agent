"""RMSNorm optimization example: PyTorch baseline vs AITER/Triton.

Usage:
    python problem_rmsnorm.py                    # self-test
    python -m optimizer.kernel_tester problem_rmsnorm.py  # via kernel tester
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl


# ─── Reference: PyTorch RMSNorm ───────────────────────────────────

class Model(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float16))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        return (self.weight * x * torch.rsqrt(variance + self.eps)).to(x.dtype)


# ─── Triton kernel ────────────────────────────────────────────────

@triton.jit
def _rmsnorm_fwd(
    x_ptr, w_ptr, out_ptr,
    stride_x, N: tl.constexpr, eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = x_ptr + row * stride_x
    out_row = out_ptr + row * stride_x

    var_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        var_acc += x * x
    var = tl.sum(var_acc) / N
    rrms = tl.math.rsqrt(var + eps)

    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_row + cols, (x * rrms * w).to(tl.float16), mask=mask)


# ─── Optimized: AITER-first, Triton fallback ─────────────────────

class ModelNew(nn.Module):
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

        # Triton fallback
        shape = x.shape
        N = self.hidden_size
        x_2d = x.reshape(-1, N)
        M = x_2d.shape[0]
        out = torch.empty_like(x_2d)
        BLOCK_N = triton.next_power_of_2(N) if N <= 8192 else 1024
        _rmsnorm_fwd[(M,)](x_2d, self.weight, out, x_2d.stride(0), N, self.eps, BLOCK_N)
        return out.reshape(shape)


# ─── Input generators ─────────────────────────────────────────────

HIDDEN_SIZE = 4096
BATCH, SEQ = 1, 128

def get_inputs():
    return [torch.randn(BATCH, SEQ, HIDDEN_SIZE, dtype=torch.float16, device="cuda")]

def get_init_inputs():
    return [HIDDEN_SIZE]


# ─── Self-test ────────────────────────────────────────────────────

if __name__ == "__main__":
    import time

    model_ref = Model(*get_init_inputs()).eval().cuda()
    model_new = ModelNew(*get_init_inputs()).eval().cuda()

    for trial in range(5):
        x = get_inputs()[0]
        ref = model_ref(x)
        new = model_new(x)
        torch.testing.assert_close(new, ref, atol=1e-2, rtol=1e-2)
    print("Correctness: PASSED (5 trials)")

    x = get_inputs()[0]
    for _ in range(10):
        model_ref(x)
        model_new(x)
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(100):
        model_ref(x)
    torch.cuda.synchronize()
    ref_us = ((time.perf_counter() - start) / 100) * 1e6

    start = time.perf_counter()
    for _ in range(100):
        model_new(x)
    torch.cuda.synchronize()
    new_us = ((time.perf_counter() - start) / 100) * 1e6

    print(f"PyTorch:  {ref_us:8.1f} us")
    print(f"Optimized:{new_us:8.1f} us")
    print(f"Speedup:  {ref_us/new_us:.3f}x")
    print(f"Backend:  {'AITER' if model_new._use_aiter else 'Triton'}")
