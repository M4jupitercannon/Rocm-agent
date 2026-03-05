"""Match bottlenecks against the AITER operator catalog.

Reads bottlenecks.json + operator_map.json and produces aiter_recommendations.json.
"""

import argparse
import json
import os
import re
from typing import Optional


def _normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def load_catalog(catalog_path: Optional[str] = None) -> dict:
    if catalog_path is None:
        catalog_path = os.path.join(os.path.dirname(__file__), "..", "aiter_catalog", "operator_map.json")
    try:
        with open(catalog_path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"WARNING: AITER catalog not found at {catalog_path}")
        return {"operators": {}, "fusion_patterns": {}}


def match_bottlenecks(bottlenecks_path: str, catalog_path: Optional[str] = None,
                      output_path: Optional[str] = None) -> list[dict]:
    """Match bottleneck operators to AITER operators.

    Returns list of matched recommendations.
    """
    with open(bottlenecks_path, encoding="utf-8") as f:
        bottlenecks = json.load(f)

    catalog = load_catalog(catalog_path)
    operators = catalog.get("operators", {})
    fusions = catalog.get("fusion_patterns", {})

    recommendations = []

    for bn in bottlenecks:
        strategy = bn.get("optimization_strategy", "")
        if strategy not in ("aiter_available", "aiter_gemm_candidate"):
            continue

        name = bn["name"]
        name_lower = name.lower()
        matched_ops = []

        if strategy == "aiter_gemm_candidate":
            matched_ops = [("GEMM_A16W16", operators.get("GEMM_A16W16", {}))]
        else:
            for op_id, op_info in operators.items():
                for trace_name in op_info.get("trace_names", []):
                    if trace_name.lower() in name_lower:
                        matched_ops.append((op_id, op_info))
                        break

            if not matched_ops:
                fallback_map = {
                    ("norm", "rms"): "RMSNorm",
                    ("norm",): "LayerNorm",
                    ("attention",): "FlashAttention",
                    ("sdpa",): "FlashAttention",
                    ("moe",): "FusedMoE",
                    ("rope",): "RoPE",
                    ("rotary",): "RoPE",
                }
                for keywords, op_id in fallback_map.items():
                    if all(kw in name_lower for kw in keywords) and op_id in operators:
                        matched_ops = [(op_id, operators[op_id])]
                        break

        for op_id, op_info in matched_ops:
            if not op_info:
                continue
            rec = {
                "bottleneck": name,
                "cuda_time_percent": bn.get("cuda_time_percent", 0),
                "aiter_operator": op_id,
                "aiter_fn": op_info.get("aiter_fn"),
                "import": op_info.get("import"),
                "category": op_info.get("category"),
                "expected_speedup": op_info.get("expected_speedup"),
                "benchmark_before_adopt": op_info.get("benchmark_before_adopt", False),
            }
            if op_info.get("vllm_flag"):
                rec["vllm_flag"] = op_info["vllm_flag"]
            if bn.get("top_shapes"):
                rec["top_shapes"] = bn["top_shapes"][:3]
                underopt = [s for s in bn["top_shapes"]
                            if s.get("roofline_efficiency_pct") is not None]
                if underopt:
                    rec["worst_efficiency_pct"] = min(s["roofline_efficiency_pct"] for s in underopt)
                    rec["bound_types"] = list(set(s.get("bound", "unknown") for s in underopt))
            recommendations.append(rec)

    vllm_flags = {}
    for rec in recommendations:
        flag = rec.get("vllm_flag")
        if flag:
            vllm_flags[flag] = "1"
    if vllm_flags:
        vllm_flags["VLLM_ROCM_USE_AITER"] = "1"

    result = {
        "recommendations": recommendations,
        "vllm_env_flags": vllm_flags,
        "matched_count": len(recommendations),
        "total_bottlenecks": len(bottlenecks),
    }

    if output_path is None:
        output_path = os.path.join(os.path.dirname(bottlenecks_path), "aiter_recommendations.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"AITER matches: {len(recommendations)} / {len(bottlenecks)} bottlenecks")
    for rec in recommendations:
        print(f"  {rec['bottleneck'][:40]:40s} → {rec['aiter_operator']:20s} ({rec['expected_speedup']})")
    if vllm_flags:
        print("\nvLLM env flags:")
        for k, v in vllm_flags.items():
            print(f"  export {k}={v}")

    return recommendations


def main():
    parser = argparse.ArgumentParser(description="Match bottlenecks to AITER operators")
    parser.add_argument("--bottlenecks", required=True)
    parser.add_argument("--catalog")
    parser.add_argument("--output")
    args = parser.parse_args()
    match_bottlenecks(args.bottlenecks, args.catalog, args.output)


if __name__ == "__main__":
    main()
