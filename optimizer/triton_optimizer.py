"""Custom Triton kernel generation and optimization for ROCm GPUs.

Generates problem files with Model (original) + ModelNew (Triton-optimized)
for bottlenecks that don't have an AITER match.
"""

import argparse
import json
import os
import textwrap
from typing import Optional


TRITON_HEADER = '''\
import torch
import torch.nn as nn
import triton
import triton.language as tl
'''

AUTOTUNE_CONFIGS_ELEMENTWISE = '''\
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
'''

AUTOTUNE_CONFIGS_2D = '''\
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 256, "BLOCK_N": 128}, num_warps=8, num_stages=2),
    ],
    key=["M", "N"],
)
'''


def generate_swiglu_problem(shapes: dict, output_path: str) -> str:
    """Generate SwiGLU fusion problem file."""
    hidden = shapes.get("hidden_size", 4096)
    intermediate = shapes.get("intermediate_size", 11008)
    seq = shapes.get("seq_len", 128)

    code = TRITON_HEADER + f'''

class Model(nn.Module):
    """Reference: separate SiLU + Mul."""
    def __init__(self):
        super().__init__()

    def forward(self, gate, up):
        return torch.nn.functional.silu(gate) * up


{AUTOTUNE_CONFIGS_ELEMENTWISE}
@triton.jit
def _swiglu_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    gate = tl.load(gate_ptr + offsets, mask=mask).to(tl.float32)
    up = tl.load(up_ptr + offsets, mask=mask).to(tl.float32)

    silu_gate = gate * tl.sigmoid(gate)
    result = silu_gate * up

    tl.store(out_ptr + offsets, result.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    """Fused SwiGLU via Triton."""
    def __init__(self):
        super().__init__()

    def forward(self, gate, up):
        n_elements = gate.numel()
        output = torch.empty_like(gate)
        grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
        _swiglu_kernel[grid](gate, up, output, n_elements)
        return output


def get_inputs():
    return [
        torch.randn({seq}, {intermediate}, dtype=torch.float16, device="cuda"),
        torch.randn({seq}, {intermediate}, dtype=torch.float16, device="cuda"),
    ]

def get_init_inputs():
    return []
'''
    with open(output_path, "w") as f:
        f.write(code)
    return output_path


def generate_geglu_problem(shapes: dict, output_path: str) -> str:
    """Generate GeGLU fusion problem file."""
    intermediate = shapes.get("intermediate_size", 11008)
    seq = shapes.get("seq_len", 128)

    code = TRITON_HEADER + f'''

class Model(nn.Module):
    """Reference: separate GELU + Mul."""
    def __init__(self):
        super().__init__()

    def forward(self, gate, up):
        return torch.nn.functional.gelu(gate, approximate="tanh") * up


{AUTOTUNE_CONFIGS_ELEMENTWISE}
@triton.jit
def _geglu_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    gate = tl.load(gate_ptr + offsets, mask=mask).to(tl.float32)
    up = tl.load(up_ptr + offsets, mask=mask).to(tl.float32)

    c = 0.044715
    gelu_gate = 0.5 * gate * (1.0 + tl.math.tanh(0.7978845608 * (gate + c * gate * gate * gate)))
    result = gelu_gate * up

    tl.store(out_ptr + offsets, result.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    """Fused GeGLU via Triton."""
    def __init__(self):
        super().__init__()

    def forward(self, gate, up):
        n_elements = gate.numel()
        output = torch.empty_like(gate)
        grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
        _geglu_kernel[grid](gate, up, output, n_elements)
        return output


def get_inputs():
    return [
        torch.randn({seq}, {intermediate}, dtype=torch.float16, device="cuda"),
        torch.randn({seq}, {intermediate}, dtype=torch.float16, device="cuda"),
    ]

def get_init_inputs():
    return []
'''
    with open(output_path, "w") as f:
        f.write(code)
    return output_path


def generate_rmsnorm_problem(shapes: dict, output_path: str) -> str:
    """Generate RMSNorm custom Triton problem (when AITER is not available)."""
    hidden = shapes.get("hidden_size", 4096)
    seq = shapes.get("seq_len", 128)

    code = TRITON_HEADER + f'''

class Model(nn.Module):
    """Reference PyTorch RMSNorm."""
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float16))
        self.eps = eps

    def forward(self, x):
        variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        return (self.weight * x * torch.rsqrt(variance + self.eps)).to(x.dtype)


@triton.jit
def _rmsnorm_kernel(
    x_ptr, w_ptr, out_ptr,
    stride_x, N: tl.constexpr, eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    x_start = x_ptr + row * stride_x
    out_start = out_ptr + row * stride_x

    # Compute variance in FP32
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
        tl.store(out_start + cols, result.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    """Triton RMSNorm."""
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float16))
        self.eps = eps
        self.hidden_size = hidden_size

    def forward(self, x):
        B = x.shape[0] * (x.shape[1] if x.dim() > 2 else 1)
        N = self.hidden_size
        x_flat = x.reshape(-1, N)
        out = torch.empty_like(x_flat)
        BLOCK_N = min(triton.next_power_of_2(N), 4096) if N <= 8192 else 1024
        _rmsnorm_kernel[(B,)](x_flat, self.weight, out, x_flat.stride(0), N, self.eps, BLOCK_N)
        return out.reshape(x.shape)


def get_inputs():
    return [torch.randn(1, {seq}, {hidden}, dtype=torch.float16, device="cuda")]

def get_init_inputs():
    return [{hidden}]
'''
    with open(output_path, "w") as f:
        f.write(code)
    return output_path


def generate_fused_qkv_proj_problem(shapes: dict, output_path: str) -> str:
    """Generate fused QKV projection problem file.

    Merges 3 separate Q/K/V linear projections into one GEMM + split.
    """
    hidden = shapes.get("hidden_size", 4096)
    num_heads = shapes.get("num_heads", 32)
    head_dim = hidden // num_heads
    seq = shapes.get("seq_len", 128)

    code = TRITON_HEADER + f'''

class Model(nn.Module):
    """Reference: 3 separate linear projections for Q, K, V."""
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.float16)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.float16)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.float16)

    def forward(self, x):
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        return q, k, v


class ModelNew(nn.Module):
    """Fused QKV: single GEMM with 3x output width, then split."""
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv_proj = nn.Linear(hidden_size, 3 * hidden_size, bias=False, dtype=torch.float16)

    def forward(self, x):
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        return q, k, v


def get_inputs():
    return [torch.randn(1, {seq}, {hidden}, dtype=torch.float16, device="cuda")]

def get_init_inputs():
    return [{hidden}, {num_heads}]
'''
    with open(output_path, "w") as f:
        f.write(code)
    return output_path


def generate_fused_mlp_problem(shapes: dict, output_path: str) -> str:
    """Generate fused MLP block problem: gate_proj + activation + up_proj multiply."""
    hidden = shapes.get("hidden_size", 4096)
    intermediate = shapes.get("intermediate_size", 11008)
    seq = shapes.get("seq_len", 128)

    code = TRITON_HEADER + f'''

class Model(nn.Module):
    """Reference: separate gate_proj, silu, up_proj, multiply."""
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=torch.float16)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=torch.float16)

    def forward(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        return torch.nn.functional.silu(gate) * up


{AUTOTUNE_CONFIGS_ELEMENTWISE}
@triton.jit
def _fused_mlp_act_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Fused SiLU(gate) * up — element-wise part of MLP."""
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    gate = tl.load(gate_ptr + offsets, mask=mask).to(tl.float32)
    up = tl.load(up_ptr + offsets, mask=mask).to(tl.float32)

    silu_gate = gate * tl.sigmoid(gate)
    result = silu_gate * up

    tl.store(out_ptr + offsets, result.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    """Fused MLP: combined gate/up GEMM + Triton SiLU*mul kernel."""
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden_size, 2 * intermediate_size, bias=False, dtype=torch.float16)
        self.intermediate_size = intermediate_size

    def forward(self, x):
        gate_up = self.gate_up_proj(x)
        gate, up = gate_up.split(self.intermediate_size, dim=-1)
        gate = gate.contiguous()
        up = up.contiguous()
        n_elements = gate.numel()
        output = torch.empty_like(gate)
        grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
        _fused_mlp_act_kernel[grid](gate, up, output, n_elements)
        return output


def get_inputs():
    return [torch.randn(1, {seq}, {hidden}, dtype=torch.float16, device="cuda")]

def get_init_inputs():
    return [{hidden}, {intermediate}]
'''
    with open(output_path, "w") as f:
        f.write(code)
    return output_path


def generate_fused_softmax_topk_problem(shapes: dict, output_path: str) -> str:
    """Generate fused Softmax + TopK problem for MoE gating."""
    num_experts = shapes.get("num_experts", 8)
    top_k = shapes.get("top_k", 2)
    seq = shapes.get("seq_len", 128)

    code = TRITON_HEADER + f'''

class Model(nn.Module):
    """Reference: separate softmax + topk."""
    def __init__(self, num_experts, top_k):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k

    def forward(self, router_logits):
        probs = torch.softmax(router_logits, dim=-1)
        topk_weights, topk_indices = torch.topk(probs, self.top_k, dim=-1)
        return topk_weights, topk_indices


@triton.jit
def _fused_softmax_topk_kernel(
    logits_ptr, out_weights_ptr, out_indices_ptr,
    M, N: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Fused softmax + top-k in a single pass per row."""
    row = tl.program_id(0)
    logits_start = logits_ptr + row * N
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    # Load and compute softmax
    x = tl.load(logits_start + cols, mask=mask, other=float("-inf")).to(tl.float32)
    x_max = tl.max(x)
    exp_x = tl.exp(x - x_max)
    sum_exp = tl.sum(exp_x)
    probs = exp_x / sum_exp

    # Top-K via iterative max (K is small, typically 1-4)
    remaining = probs
    weights_start = out_weights_ptr + row * K
    indices_start = out_indices_ptr + row * K

    for k_idx in range(K):
        val = tl.where(mask, remaining, float("-inf"))
        best_val = tl.max(val)
        is_best = (remaining == best_val) & mask
        best_idx = tl.min(tl.where(is_best, cols, N))
        tl.store(weights_start + k_idx, best_val)
        tl.store(indices_start + k_idx, best_idx)
        remaining = tl.where(cols == best_idx, float("-inf"), remaining)


class ModelNew(nn.Module):
    """Fused softmax + topk via Triton."""
    def __init__(self, num_experts, top_k):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k

    def forward(self, router_logits):
        M, N = router_logits.shape
        K = self.top_k
        BLOCK_N = triton.next_power_of_2(N)
        out_weights = torch.empty(M, K, dtype=torch.float32, device=router_logits.device)
        out_indices = torch.empty(M, K, dtype=torch.int64, device=router_logits.device)
        _fused_softmax_topk_kernel[(M,)](
            router_logits, out_weights, out_indices, M, N, K, BLOCK_N
        )
        return out_weights.to(router_logits.dtype), out_indices


def get_inputs():
    return [torch.randn({seq}, {num_experts}, dtype=torch.float16, device="cuda")]

def get_init_inputs():
    return [{num_experts}, {top_k}]
'''
    with open(output_path, "w") as f:
        f.write(code)
    return output_path


GENERATORS = {
    "swiglu": generate_swiglu_problem,
    "geglu": generate_geglu_problem,
    "rmsnorm": generate_rmsnorm_problem,
    "fused_qkv_proj": generate_fused_qkv_proj_problem,
    "fused_mlp": generate_fused_mlp_problem,
    "fused_softmax_topk": generate_fused_softmax_topk_problem,
}


def generate_problems(bottlenecks_path: str, fusion_path: Optional[str] = None,
                      output_dir: Optional[str] = None, model_shapes_path: Optional[str] = None) -> list[str]:
    """Generate Triton problem files for targets without AITER match."""
    with open(bottlenecks_path) as f:
        bottlenecks = json.load(f)

    shapes = {}
    if model_shapes_path and os.path.isfile(model_shapes_path):
        with open(model_shapes_path) as f:
            shapes = json.load(f)

    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(bottlenecks_path), "..", "problems")
    os.makedirs(output_dir, exist_ok=True)

    fusions = []
    if fusion_path and os.path.isfile(fusion_path):
        with open(fusion_path) as f:
            fusions = json.load(f)

    generated = []

    for fuse in fusions:
        if fuse.get("optimization") == "triton_fused":
            template_name = fuse.get("triton_template", "")
            gen = GENERATORS.get(template_name)
            if gen:
                path = os.path.join(output_dir, f"fused_{template_name}.py")
                gen(shapes, path)
                generated.append(path)
                print(f"  Generated: {path}")

    for bn in bottlenecks:
        if bn.get("optimization_strategy") == "triton_custom":
            name_lower = bn["name"].lower()
            if "norm" in name_lower and "rms" in name_lower:
                path = os.path.join(output_dir, "triton_rmsnorm.py")
                generate_rmsnorm_problem(shapes, path)
                generated.append(path)
                print(f"  Generated: {path}")

    print(f"\nGenerated {len(generated)} Triton problem files")
    return generated


def main():
    parser = argparse.ArgumentParser(description="Generate Triton optimization problem files")
    parser.add_argument("--bottlenecks", required=True)
    parser.add_argument("--fusions")
    parser.add_argument("--output-dir")
    parser.add_argument("--model-shapes")
    args = parser.parse_args()
    generate_problems(args.bottlenecks, args.fusions, args.output_dir, args.model_shapes)


if __name__ == "__main__":
    main()
