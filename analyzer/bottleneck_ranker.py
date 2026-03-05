"""Phase 3b: Generate bottlenecks.json with roofline data and optimization strategy tags."""

import argparse
import csv
import json
import os
import sys
import glob
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from analyzer.platform_specs import get_specs, detect_platform, roofline_efficiency


GEMM_EFFICIENCY_THRESHOLDS = {
    "compute": 80.0,
    "memory": 70.0,
}


def load_aiter_catalog(catalog_path: Optional[str] = None) -> dict:
    """Load AITER operator catalog for matching."""
    if catalog_path is None:
        catalog_path = os.path.join(os.path.dirname(__file__), "..", "aiter_catalog", "operator_map.json")
    if os.path.isfile(catalog_path):
        with open(catalog_path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _is_gemm_underoptimized(roofline_shapes: list[dict]) -> bool:
    """Check if a GEMM op has any shape with roofline efficiency below thresholds.

    Returns True if at least one top shape is under-optimized:
    - compute-bound with efficiency < 80%
    - memory-bound with efficiency < 70%
    """
    for shape in roofline_shapes:
        eff = shape.get("roofline_efficiency_pct")
        bound = shape.get("bound")
        if eff is None or bound is None:
            continue
        threshold = GEMM_EFFICIENCY_THRESHOLDS.get(bound, 80.0)
        if eff < threshold:
            return True
    return False


def classify_optimization_strategy(name: str, categories: str, catalog: dict,
                                   roofline_shapes: Optional[list[dict]] = None) -> str:
    """Determine optimization strategy for an operator.

    For GEMM ops, uses roofline efficiency gating instead of blanket skip:
    - compute-bound GEMM with efficiency < 80% -> aiter_gemm_candidate
    - memory-bound GEMM with efficiency < 70% -> aiter_gemm_candidate
    - efficient GEMM above thresholds -> skip
    """
    ops = catalog.get("operators", {})
    name_lower = name.lower()
    cats_lower = categories.lower()

    if "gemm" in cats_lower and "fused" not in name_lower:
        if roofline_shapes and _is_gemm_underoptimized(roofline_shapes):
            return "aiter_gemm_candidate"
        return "skip"

    for op_name, op_info in ops.items():
        for trace_name in op_info.get("trace_names", []):
            if trace_name.lower() in name_lower:
                return "aiter_available"

    if "norm" in name_lower or "rms" in name_lower or "layer_norm" in name_lower:
        return "aiter_available"
    if "sdpa" in cats_lower or "attention" in name_lower:
        return "aiter_available"
    if "moe" in name_lower:
        return "aiter_available"
    if "silu_and_mul" in name_lower or "gelu_and_mul" in name_lower:
        return "aiter_available"
    if "silu" in name_lower or "gelu" in name_lower:
        return "fusion_candidate"
    if "rope" in name_lower or "rotary" in name_lower:
        return "aiter_available"
    if "copy" in name_lower or "memcpy" in name_lower:
        return "skip"

    return "triton_custom"


def generate_bottlenecks(profile_dir: str, output_path: Optional[str] = None,
                         catalog_path: Optional[str] = None) -> list[dict]:
    """Read TraceLens CSVs and generate ranked bottlenecks with roofline data."""
    platform = detect_platform()
    specs = get_specs(platform)
    catalog = load_aiter_catalog(catalog_path)

    report_dirs = {}
    for d in sorted(glob.glob(os.path.join(profile_dir, "*_report"))):
        if os.path.isdir(d) and os.path.isfile(os.path.join(d, "ops_summary.csv")):
            key = os.path.basename(d).replace("_report", "")
            report_dirs[key] = d

    phase_key = next(
        (k for k in ("decode", "prefilldecode", "combined", "full") if k in report_dirs),
        next(iter(report_dirs), None)
    )
    if not phase_key:
        print("ERROR: No TraceLens report directories found")
        return []

    report_dir = report_dirs[phase_key]
    print(f"Using phase: {phase_key} (report dir: {report_dir})")

    ops = []
    with open(os.path.join(report_dir, "ops_summary.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ops.append(row)

    unified = []
    unified_path = os.path.join(report_dir, "unified_perf_summary.csv")
    if os.path.isfile(unified_path):
        with open(unified_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                unified.append(row)

    op_roofline = {}
    for row in unified:
        name = row.get("name", "")
        op_roofline.setdefault(name, [])
        entry = {"input_dims": row.get("Input Dims", "")}
        for col in ("GFLOPS", "Data Moved (MB)", "FLOPS/Byte", "TB/s_mean", "TFLOPS/s_mean", "Percentage (%)"):
            val = row.get(col, "")
            if val:
                try:
                    entry[col] = float(val)
                except ValueError:
                    pass
        op_roofline[name].append(entry)

    bottlenecks = []
    for row in ops:
        name = row.get("name", "")
        try:
            pct = float(row.get("Percentage (%)", 0))
        except (ValueError, TypeError):
            pct = 0.0
        try:
            total_ms = float(row.get("total_direct_kernel_time_ms", 0))
        except (ValueError, TypeError):
            total_ms = 0.0
        try:
            count = int(float(row.get("Count", 0)))
        except (ValueError, TypeError):
            count = 0
        cats = row.get("Categories", "")

        # Build roofline shape data first (needed for GEMM gating)
        shape_entries = []
        shapes = op_roofline.get(name, [])
        if shapes:
            top_shapes = sorted(shapes, key=lambda s: s.get("Percentage (%)", 0), reverse=True)[:5]
            for s in top_shapes:
                se = {"input_dims": s["input_dims"]}
                for k, jk in [
                    ("GFLOPS", "gflops"), ("Data Moved (MB)", "data_moved_mb"),
                    ("FLOPS/Byte", "flops_per_byte"), ("TFLOPS/s_mean", "tflops_per_s"),
                    ("TB/s_mean", "tb_per_s"), ("Percentage (%)", "pct_of_total"),
                ]:
                    if k in s:
                        se[jk] = s[k]
                if "FLOPS/Byte" in s and "TFLOPS/s_mean" in s and "TB/s_mean" in s:
                    eff, bound = roofline_efficiency(s["FLOPS/Byte"], s["TFLOPS/s_mean"], s["TB/s_mean"], platform)
                    se["roofline_efficiency_pct"] = eff
                    se["bound"] = bound
                shape_entries.append(se)

        strategy = classify_optimization_strategy(name, cats, catalog, shape_entries)

        entry = {
            "name": name,
            "count": count,
            "total_dur_ms": total_ms,
            "cuda_time_percent": pct,
            "optimization_strategy": strategy,
            "phase": phase_key,
            "categories": cats,
        }
        if shape_entries:
            entry["top_shapes"] = shape_entries

        bottlenecks.append(entry)

    if output_path is None:
        output_path = os.path.join(profile_dir, "bottlenecks.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(bottlenecks, f, indent=2)
    print(f"Saved {output_path} ({len(bottlenecks)} entries)")

    print(f"\nTop bottlenecks ({phase_key} phase, {platform}):")
    print(f"  {'#':>3s}  {'Op':45s} {'Time%':>6s} {'Strategy':20s}")
    print(f"  {'─' * 80}")
    for i, b in enumerate(bottlenecks[:15], 1):
        print(f"  {i:3d}. {b['name'][:43]:<43s} {b['cuda_time_percent']:5.1f}%  {b['optimization_strategy']:20s}")

    return bottlenecks


def main():
    parser = argparse.ArgumentParser(description="ROCm-Agent bottleneck ranking")
    parser.add_argument("--profile-dir", required=True, help="Profile directory with TraceLens reports")
    parser.add_argument("--output", help="Output path for bottlenecks.json")
    parser.add_argument("--catalog", help="Path to aiter_catalog/operator_map.json")
    args = parser.parse_args()

    generate_bottlenecks(args.profile_dir, args.output, args.catalog)


if __name__ == "__main__":
    main()
