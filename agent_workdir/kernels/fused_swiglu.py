"""Example: Fused SwiGLU (SiLU + Mul) Triton kernel for ROCm.

SwiGLU: output = SiLU(gate) * up
Fusing saves one full memory pass over the intermediate tensor.
"""

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 64}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_SIZE": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=16, num_stages=2),
    ],
    key=["n_elements"],
)
@triton.jit
def _fused_swiglu_kernel(
    gate_ptr, up_ptr, out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    gate = tl.load(gate_ptr + offsets, mask=mask).to(tl.float32)
    up = tl.load(up_ptr + offsets, mask=mask).to(tl.float32)

    silu_gate = gate * tl.sigmoid(gate)
    result = silu_gate * up

    tl.store(out_ptr + offsets, result.to(tl.float16), mask=mask)


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused SiLU(gate) * up."""
    assert gate.shape == up.shape
    n_elements = gate.numel()
    output = torch.empty_like(gate)
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _fused_swiglu_kernel[grid](gate, up, output, n_elements)
    return output


if __name__ == "__main__":
    torch.manual_seed(0)
    B, N = 128, 11008
    gate = torch.randn(B, N, dtype=torch.float16, device="cuda")
    up = torch.randn(B, N, dtype=torch.float16, device="cuda")

    ref = torch.nn.functional.silu(gate) * up
    out = fused_swiglu(gate, up)

    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
    print("Correctness: PASSED")

    import time
    for _ in range(10):
        fused_swiglu(gate, up)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(100):
        fused_swiglu(gate, up)
    torch.cuda.synchronize()
    us = ((time.perf_counter() - start) / 100) * 1e6
    print(f"Fused SwiGLU: {us:.1f} us")
