"""AITER Flash Attention integration template.

Replaces torch SDPA with aiter.flash_attn_func for ROCm.
"""
import torch
import torch.nn as nn

AITER_AVAILABLE = False
try:
    from aiter import flash_attn_func
    AITER_AVAILABLE = True
except ImportError:
    pass


class AiterFlashAttention(nn.Module):
    """Flash Attention using AITER CK/ASM backend."""

    def __init__(self, causal: bool = True, dropout_p: float = 0.0):
        super().__init__()
        self.causal = causal
        self.dropout_p = dropout_p

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                softmax_scale: float = None):
        """
        Args:
            q: (batch, seqlen_q, nheads, headdim)
            k: (batch, seqlen_k, nheads_k, headdim)
            v: (batch, seqlen_k, nheads_k, headdim)
        """
        if AITER_AVAILABLE and q.is_cuda:
            out, softmax_lse, _ = flash_attn_func(
                q, k, v,
                dropout_p=self.dropout_p,
                softmax_scale=softmax_scale,
                causal=self.causal,
            )
            return out

        scale = softmax_scale or (q.shape[-1] ** -0.5)
        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)
        out = torch.nn.functional.scaled_dot_product_attention(
            q_t, k_t, v_t,
            dropout_p=self.dropout_p,
            is_causal=self.causal,
            scale=scale,
        )
        return out.transpose(1, 2)


class Model(nn.Module):
    """Reference PyTorch SDPA."""
    def __init__(self, causal=True):
        super().__init__()
        self.causal = causal

    def forward(self, q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            is_causal=self.causal,
        ).transpose(1, 2)


class ModelNew(nn.Module):
    """AITER-optimized Flash Attention."""
    def __init__(self, causal=True):
        super().__init__()
        self.causal = causal
        if not AITER_AVAILABLE:
            raise RuntimeError("AITER flash_attn_func not available; cannot create ModelNew")

    def forward(self, q, k, v):
        out, _, _ = flash_attn_func(q, k, v, causal=self.causal)
        return out


def get_inputs():
    B, S, H, D = 1, 128, 32, 128
    return [
        torch.randn(B, S, H, D, dtype=torch.float16, device="cuda"),
        torch.randn(B, S, H, D, dtype=torch.float16, device="cuda"),
        torch.randn(B, S, H, D, dtype=torch.float16, device="cuda"),
    ]

def get_init_inputs():
    return [True]
