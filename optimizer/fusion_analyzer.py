"""Detect fusion opportunities from trace data and bottleneck list.

Scans for adjacent operator patterns that can be fused (AITER fused ops or Triton).
"""

import argparse
import csv
import json
import os
from typing import Optional


FUSION_PATTERNS = [
    {
        "id": "ResidualNorm",
        "description": "Fuse residual addition + normalization into single kernel",
        "components": ["aten::add", "rmsnorm|layer_norm|aten::layer_norm|aten::native_layer_norm"],
        "aiter_fn": "aiter.layernorm2d_fwd_with_add",
        "template": "layernorm_aiter.py",
        "memory_reduction_pct": 40,
    },
    {
        "id": "QKNormRoPECache",
        "description": "Fuse QK norm + RoPE + KV cache write into single kernel",
        "components": ["qk_norm|aten::layer_norm", "rope|rotary", "kv_cache|cache"],
        "aiter_fn": "aiter.fused_qk_rope_concat_and_cache_mla",
        "template": None,
        "memory_reduction_pct": 60,
    },
    {
        "id": "SwiGLU",
        "description": "Fuse SiLU + element-wise multiply (SwiGLU activation)",
        "components": ["silu|aten::silu|silu_and_mul", "aten::mul"],
        "aiter_fn": "aiter.silu_and_mul",
        "template": None,
        "memory_reduction_pct": 33,
    },
    {
        "id": "GeGLU",
        "description": "Fuse GELU + element-wise multiply (GeGLU activation)",
        "components": ["gelu|aten::gelu|gelu_and_mul", "aten::mul"],
        "aiter_fn": "aiter.gelu_and_mul",
        "template": None,
        "memory_reduction_pct": 33,
    },
    {
        "id": "LinearBiasAct",
        "description": "Fuse linear + bias + activation into single kernel",
        "components": ["aten::addmm|aten::linear", "silu|relu|gelu"],
        "aiter_fn": None,
        "triton_template": "fused_linear_act",
        "memory_reduction_pct": 30,
    },
    {
        "id": "RoPEFusion",
        "description": "Fuse rotary position embedding components (cos, sin, cat) into single kernel",
        "components": ["rope|rotary|cos_cached", "aten::cat|aten::stack"],
        "aiter_fn": "aiter.rope_fwd",
        "template": "rope_aiter.py",
        "memory_reduction_pct": 40,
    },
    {
        "id": "QKVProjection",
        "description": "Merge 3 separate Q/K/V linear projections into one fused GEMM (requires 3+ GEMMs with same K dim)",
        "components": ["aten::mm|aten::addmm|linear", "aten::mm|aten::addmm|linear", "aten::mm|aten::addmm|linear"],
        "aiter_fn": None,
        "triton_template": "fused_qkv_proj",
        "memory_reduction_pct": 25,
        "min_component_count": 3,
        "min_total_pct": 5.0,
    },
    {
        "id": "MLPBlock",
        "description": "Fuse gate_proj + activation + up_proj multiply into single kernel",
        "components": ["aten::mm|aten::addmm", "silu|gelu|aten::silu|aten::gelu", "aten::mul"],
        "aiter_fn": None,
        "triton_template": "fused_mlp",
        "memory_reduction_pct": 35,
    },
    {
        "id": "SoftmaxTopK",
        "description": "Fuse softmax + topk for MoE gating",
        "components": ["aten::softmax|aten::_softmax", "aten::topk"],
        "aiter_fn": None,
        "triton_template": "fused_softmax_topk",
        "memory_reduction_pct": 30,
    },
    {
        "id": "ResidualRMSNormQuant",
        "description": "Fuse residual add + RMSNorm + FP8 quantization",
        "components": ["aten::add", "rmsnorm|rms_norm", "quant|aten::_to_copy|aten::to"],
        "aiter_fn": "aiter.layernorm2d_fwd_with_add",
        "template": "layernorm_aiter.py",
        "memory_reduction_pct": 55,
    },
]


def _match_component(op_name: str, pattern: str) -> bool:
    """Check if an op name matches a fusion component pattern."""
    for alt in pattern.split("|"):
        if alt.lower() in op_name.lower():
            return True
    return False


def detect_fusions(bottlenecks_path: str, profile_dir: str,
                   output_path: Optional[str] = None,
                   catalog_path: Optional[str] = None) -> list[dict]:
    """Detect fusion opportunities from bottleneck list and op traces."""
    with open(bottlenecks_path, encoding="utf-8") as f:
        bottlenecks = json.load(f)

    op_names = [bn["name"] for bn in bottlenecks]

    opportunities = []
    for pattern in FUSION_PATTERNS:
        components = pattern["components"]
        min_count = pattern.get("min_component_count", len(set(components)))
        matched_ops = []
        all_matched = True

        if min_count > len(set(components)):
            count = sum(
                1 for op_name in op_names
                if _match_component(op_name, components[0])
            )
            if count >= min_count:
                matched_ops = [
                    op_name for op_name in op_names
                    if _match_component(op_name, components[0])
                ][:min_count]
            else:
                all_matched = False
        else:
            used_ops = set()
            for component_pattern in components:
                found = False
                for op_name in op_names:
                    if op_name not in used_ops and _match_component(op_name, component_pattern):
                        matched_ops.append(op_name)
                        used_ops.add(op_name)
                        found = True
                        break
                if not found:
                    all_matched = False
                    break

        if not all_matched or len(matched_ops) < 2:
            continue

        total_pct = sum(
            bn.get("cuda_time_percent", 0) for bn in bottlenecks
            if bn["name"] in matched_ops
        )

        min_pct = pattern.get("min_total_pct", 0.0)
        if total_pct < min_pct:
            continue

        opportunity = {
            "pattern_id": pattern["id"],
            "description": pattern["description"],
            "matched_ops": matched_ops,
            "combined_time_pct": round(total_pct, 2),
            "est_memory_reduction_pct": pattern["memory_reduction_pct"],
        }

        if pattern.get("aiter_fn"):
            opportunity["optimization"] = "aiter_fused"
            opportunity["aiter_fn"] = pattern["aiter_fn"]
            opportunity["template"] = pattern.get("template")
        elif pattern.get("triton_template"):
            opportunity["optimization"] = "triton_fused"
            opportunity["triton_template"] = pattern["triton_template"]
        else:
            opportunity["optimization"] = "manual"

        for bn in bottlenecks:
            if bn["name"] in matched_ops and bn.get("top_shapes"):
                opportunity["example_shapes"] = bn["top_shapes"][:2]
                break

        opportunities.append(opportunity)

    opportunities.sort(key=lambda x: x["combined_time_pct"], reverse=True)

    if output_path is None:
        output_path = os.path.join(os.path.dirname(bottlenecks_path), "fusion_opportunities.json")
    with open(output_path, "w") as f:
        json.dump(opportunities, f, indent=2)

    print(f"Fusion opportunities: {len(opportunities)}")
    for opp in opportunities:
        opt_type = opp["optimization"]
        print(f"  {opp['pattern_id']:20s} [{opt_type:13s}] "
              f"{opp['combined_time_pct']:5.1f}% GPU time, "
              f"~{opp['est_memory_reduction_pct']}% mem reduction")
        print(f"    Ops: {', '.join(opp['matched_ops'][:3])}")

    return opportunities


def main():
    parser = argparse.ArgumentParser(description="Detect fusion opportunities")
    parser.add_argument("--bottlenecks", required=True)
    parser.add_argument("--profile-dir", required=True)
    parser.add_argument("--output")
    parser.add_argument("--catalog")
    args = parser.parse_args()
    detect_fusions(args.bottlenecks, args.profile_dir, args.output, args.catalog)


if __name__ == "__main__":
    main()
