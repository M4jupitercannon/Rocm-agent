"""AITER Fused MoE integration template.

Replaces sequential expert routing + GEMM with a single fused kernel.
"""
import torch
import torch.nn as nn

try:
    from aiter import fmoe_g1u1
    AITER_AVAILABLE = True
except ImportError:
    AITER_AVAILABLE = False


class Model(nn.Module):
    """Reference PyTorch sequential MoE."""
    def __init__(self, hidden_size, intermediate_size, num_experts, top_k):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.w1 = nn.Parameter(torch.randn(num_experts, intermediate_size, hidden_size, dtype=torch.float16))
        self.w2 = nn.Parameter(torch.randn(num_experts, hidden_size, intermediate_size, dtype=torch.float16))

    def forward(self, x):
        scores = self.gate(x)
        topk_weights, topk_ids = torch.topk(torch.softmax(scores, dim=-1), self.top_k, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(x)
        for i in range(self.top_k):
            expert_id = topk_ids[..., i]
            weight = topk_weights[..., i:i+1]
            for e in range(self.num_experts):
                mask = (expert_id == e)
                if mask.any():
                    tokens = x[mask]
                    h = tokens @ self.w1[e].T
                    h = torch.nn.functional.silu(h)
                    h = h @ self.w2[e].T
                    out[mask] += weight[mask] * h
        return out


class ModelNew(nn.Module):
    """AITER fused MoE — single kernel for routing + expert compute."""
    def __init__(self, hidden_size, intermediate_size, num_experts, top_k):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.w1 = nn.Parameter(torch.randn(num_experts, intermediate_size, hidden_size, dtype=torch.float16))
        self.w2 = nn.Parameter(torch.randn(num_experts, hidden_size, intermediate_size, dtype=torch.float16))

    def forward(self, x):
        scores = self.gate(x)
        if AITER_AVAILABLE and x.is_cuda:
            return fmoe_g1u1(
                x, self.w1, self.w2,
                scores, self.top_k,
                renormalize=True,
            )
        return Model.forward(self, x)


def get_inputs():
    return [torch.randn(1, 64, 4096, dtype=torch.float16, device="cuda")]

def get_init_inputs():
    return [4096, 11008, 8, 2]
