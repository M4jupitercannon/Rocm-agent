"""GEMM baseline benchmarking: rocBLAS vs torch.compile vs AITER.

Benchmarks each under-optimized GEMM shape BEFORE recommending AITER,
following CUDA-Agent's verification methodology:
- CUDA device-time profiling (not wall clock)
- 5 warmup + 10 measured iterations
- 3-way comparison (rocBLAS / torch.compile / AITER)
- 3% speedup threshold to recommend AITER
"""

import argparse
import json
import os
import re
from typing import Optional

import torch
import torch.profiler

SPEEDUP_THRESHOLD = 1.03


def _parse_gemm_shapes(input_dims_str: str) -> list[tuple[int, ...]]:
    """Extract (M, N, K) from TraceLens input_dims string like '[[1, 4096], [4096, 11008]]'."""
    shapes = []
    try:
        dims = json.loads(input_dims_str.replace("'", '"'))
        if len(dims) >= 2:
            a, b = dims[0], dims[1]
            if len(a) == 2 and len(b) == 2:
                M, K1 = a
                K2, N = b
                if K1 == K2:
                    shapes.append((M, N, K1))
    except (json.JSONDecodeError, ValueError, IndexError, TypeError):
        nums = [int(x) for x in re.findall(r'\d+', input_dims_str)]
        if len(nums) >= 3:
            shapes.append(tuple(nums[:3]))
    return shapes


def _benchmark_cuda_time(fn, warmup: int = 5, iters: int = 10) -> float:
    """Measure average GPU device time in microseconds.

    Tries torch.profiler first; falls back to cuda.Event timing if profiler
    doesn't capture GPU events (common on ROCm/HIP).
    """
    with torch.no_grad():
        for _ in range(warmup):
            fn()

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
            with_stack=False,
        ) as prof:
            torch.cuda.synchronize()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()

    total_us = sum(
        e.device_time for e in prof.events()
        if hasattr(e, 'device_type') and e.device_type.name in ("CUDA", "HIP", "PrivateUse1")
    )
    if total_us > 0:
        return total_us / iters

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        start_event.record()
        for _ in range(iters):
            fn()
        end_event.record()
        torch.cuda.synchronize()
    elapsed_ms = start_event.elapsed_time(end_event)
    return (elapsed_ms * 1000.0) / iters


def benchmark_gemm_shape(M: int, N: int, K: int, dtype=torch.float16,
                         device: str = "cuda") -> dict:
    """Benchmark a single GEMM shape: rocBLAS vs torch.compile vs AITER."""
    A = torch.randn(M, K, dtype=dtype, device=device)
    B = torch.randn(K, N, dtype=dtype, device=device)

    def rocblas_fn():
        return torch.mm(A, B)

    compiled_mm = torch.compile(torch.mm)
    def compile_fn():
        return compiled_mm(A, B)

    # Warmup torch.compile
    with torch.no_grad():
        for _ in range(3):
            compile_fn()

    rocblas_us = _benchmark_cuda_time(rocblas_fn)
    compile_us = _benchmark_cuda_time(compile_fn)

    result = {
        "shape": {"M": M, "N": N, "K": K},
        "dtype": str(dtype),
        "rocblas_us": round(rocblas_us, 2),
        "torch_compile_us": round(compile_us, 2),
    }

    try:
        from aiter import gemm_a16w16
        B_T = B.T.contiguous()
        def aiter_fn():
            return gemm_a16w16(A, B_T)
        with torch.no_grad():
            for _ in range(3):
                aiter_fn()
        aiter_us = _benchmark_cuda_time(aiter_fn)
        result["aiter_us"] = round(aiter_us, 2)
        result["speedup_vs_rocblas"] = round(rocblas_us / aiter_us, 4) if aiter_us > 0 else 0
        result["speedup_vs_compile"] = round(compile_us / aiter_us, 4) if aiter_us > 0 else 0
        best_baseline_us = min(rocblas_us, compile_us) if compile_us > 0 else rocblas_us
        speedup_vs_best = rocblas_us / aiter_us if aiter_us > 0 else 0
        result["speedup_vs_best_baseline"] = round(best_baseline_us / aiter_us, 4) if aiter_us > 0 else 0
        result["aiter_recommended"] = result["speedup_vs_best_baseline"] >= SPEEDUP_THRESHOLD
    except ImportError:
        result["aiter_us"] = None
        result["speedup_vs_rocblas"] = None
        result["speedup_vs_compile"] = None
        result["aiter_recommended"] = False
        result["aiter_error"] = "AITER not installed"
    except Exception as e:
        result["aiter_us"] = None
        result["speedup_vs_rocblas"] = None
        result["speedup_vs_compile"] = None
        result["aiter_recommended"] = False
        result["aiter_error"] = str(e)

    return result


def benchmark_gemm_candidates(recommendations_path: str,
                              output_path: Optional[str] = None) -> dict:
    """Benchmark all GEMM candidates from aiter_recommendations.json.

    Filters recommendations to only those marked benchmark_before_adopt,
    benchmarks each unique shape, and updates recommendations.
    """
    with open(recommendations_path) as f:
        data = json.load(f)

    recs = data.get("recommendations", [])
    gemm_recs = [r for r in recs if r.get("benchmark_before_adopt", False)]

    if not gemm_recs:
        print("No GEMM candidates requiring benchmark.")
        return {"benchmarks": [], "recommendations_updated": 0}

    unique_shapes = set()
    for rec in gemm_recs:
        for shape in rec.get("top_shapes", []):
            dims_str = shape.get("input_dims", "")
            for mnk in _parse_gemm_shapes(dims_str):
                unique_shapes.add(mnk)

    print(f"Benchmarking {len(unique_shapes)} unique GEMM shapes...")
    benchmarks = []
    shape_results = {}
    for M, N, K in sorted(unique_shapes):
        print(f"  [{M}x{K}] x [{K}x{N}] ...", end=" ", flush=True)
        result = benchmark_gemm_shape(M, N, K)
        benchmarks.append(result)
        shape_results[(M, N, K)] = result

        tag = "RECOMMENDED" if result["aiter_recommended"] else "skip"
        speedup = result.get("speedup_vs_rocblas")
        speedup_str = f"{speedup:.4f}x" if speedup else "N/A"
        print(f"rocBLAS={result['rocblas_us']:.1f}us  "
              f"compile={result['torch_compile_us']:.1f}us  "
              f"AITER={result.get('aiter_us', 'N/A')}us  "
              f"speedup={speedup_str}  [{tag}]")

    recommended_count = sum(1 for b in benchmarks if b["aiter_recommended"])
    filtered_recs = []
    for rec in recs:
        if not rec.get("benchmark_before_adopt", False):
            filtered_recs.append(rec)
            continue
        has_recommended_shape = False
        for shape in rec.get("top_shapes", []):
            dims_str = shape.get("input_dims", "")
            for mnk in _parse_gemm_shapes(dims_str):
                if mnk in shape_results and shape_results[mnk]["aiter_recommended"]:
                    has_recommended_shape = True
                    break
        if has_recommended_shape:
            rec["benchmark_validated"] = True
            filtered_recs.append(rec)
        else:
            print(f"  Dropping GEMM rec: {rec['bottleneck'][:40]} (below {SPEEDUP_THRESHOLD}x threshold)")

    data["recommendations"] = filtered_recs
    data["matched_count"] = len(filtered_recs)

    vllm_flags = {}
    for rec in filtered_recs:
        flag = rec.get("vllm_flag")
        if flag:
            vllm_flags[flag] = "1"
    if vllm_flags:
        vllm_flags["VLLM_ROCM_USE_AITER"] = "1"
    data["vllm_env_flags"] = vllm_flags

    with open(recommendations_path, "w") as f:
        json.dump(data, f, indent=2)

    out = {
        "benchmarks": benchmarks,
        "total_shapes": len(unique_shapes),
        "recommended_shapes": recommended_count,
        "speedup_threshold": SPEEDUP_THRESHOLD,
        "recommendations_updated": len(filtered_recs),
    }
    if output_path is None:
        output_path = os.path.join(os.path.dirname(recommendations_path), "gemm_benchmark_results.json")
    with open(output_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\nGEMM Benchmark Summary:")
    print(f"  Shapes tested: {len(unique_shapes)}")
    print(f"  AITER recommended: {recommended_count} (threshold: {SPEEDUP_THRESHOLD}x)")
    print(f"  Saved: {output_path}")
    return out


def main():
    parser = argparse.ArgumentParser(description="Benchmark GEMM shapes: rocBLAS vs AITER")
    parser.add_argument("--recommendations", required=True, help="Path to aiter_recommendations.json")
    parser.add_argument("--output", help="Output path for gemm_benchmark_results.json")
    args = parser.parse_args()
    benchmark_gemm_candidates(args.recommendations, args.output)


if __name__ == "__main__":
    main()
