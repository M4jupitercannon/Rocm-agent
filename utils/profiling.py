"""Performance profiling utilities: 3-way benchmark with CUDA device time.

Adapted from CUDA-Agent's profiling.py with:
- CUDA device-time profiling (torch.profiler, not wall clock)
- 3-way benchmark: PyTorch baseline / torch.compile / optimized
- 3% speedup threshold vs torch.compile
"""

import importlib.util
import json
import os
import sys
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.profiler

SPEEDUP_THRESHOLD = 1.03


def load_module(path: str):
    spec = importlib.util.spec_from_file_location("mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cuda_device_time(fn, warmup: int = 5, iters: int = 10) -> float:
    """Measure average CUDA device time in microseconds via torch.profiler.

    Adapted from CUDA-Agent profiling.py — uses ProfilerActivity.CUDA
    to measure actual GPU time, excluding CPU overhead.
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
        if hasattr(e, 'device_type') and e.device_type.name == "CUDA"
    )
    return total_us / iters if iters > 0 else 0.0


def benchmark_3way(problem_path: str, warmup: int = 5, iters: int = 10,
                   device: str = "cuda") -> dict:
    """3-way benchmark: PyTorch baseline / torch.compile / optimized (AITER/Triton).

    Returns dict with all three timings, speedup ratios, and threshold check.
    """
    mod = load_module(problem_path)

    init_inputs = mod.get_init_inputs()
    if not isinstance(init_inputs, (list, tuple)):
        init_inputs = [init_inputs]

    model_ref = mod.Model(*init_inputs).eval().to(device)
    model_new = mod.ModelNew(*init_inputs).eval().to(device)

    try:
        model_new.load_state_dict(model_ref.state_dict())
    except (RuntimeError, KeyError):
        pass

    inputs = mod.get_inputs()
    if not isinstance(inputs, (list, tuple)):
        inputs = [inputs]
    ref_inputs = [x.to(device) if isinstance(x, torch.Tensor) else x for x in inputs]
    new_inputs = [x.clone() if isinstance(x, torch.Tensor) else x for x in ref_inputs]

    baseline_us = cuda_device_time(lambda: model_ref(*ref_inputs), warmup, iters)

    try:
        model_compile = torch.compile(model_ref)
        with torch.no_grad():
            for _ in range(3):
                model_compile(*ref_inputs)
        compile_us = cuda_device_time(lambda: model_compile(*ref_inputs), warmup, iters)
    except Exception:
        compile_us = baseline_us

    optimized_us = cuda_device_time(lambda: model_new(*new_inputs), warmup, iters)

    speedup_vs_baseline = baseline_us / optimized_us if optimized_us > 0 else float("inf")
    speedup_vs_compile = compile_us / optimized_us if optimized_us > 0 else float("inf")

    return {
        "torch_baseline_us": round(baseline_us, 2),
        "torch_compile_us": round(compile_us, 2),
        "optimized_us": round(optimized_us, 2),
        "speedup_vs_baseline": round(speedup_vs_baseline, 4),
        "speedup_vs_compile": round(speedup_vs_compile, 4),
        "meets_threshold": speedup_vs_compile >= SPEEDUP_THRESHOLD,
        "threshold": SPEEDUP_THRESHOLD,
        "iters": iters,
    }


def profile_with_torch(model, inputs, output_path: str, warmup: int = 5, iters: int = 20):
    """Collect a torch.profiler trace for a model."""
    with torch.no_grad():
        for _ in range(warmup):
            model(*inputs)

        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=True,
            with_stack=True,
            with_flops=True,
        ) as prof:
            for _ in range(iters):
                model(*inputs)
            torch.cuda.synchronize()

    prof.export_chrome_trace(output_path)
    return prof


def summarize_kernel_times(prof, top_n: int = 20) -> list[dict]:
    """Extract top-N GPU kernel times from a profiler trace."""
    events = prof.key_averages()
    events = sorted(events, key=lambda e: e.cuda_time_total, reverse=True)

    results = []
    for e in events[:top_n]:
        if e.cuda_time_total > 0:
            results.append({
                "name": e.key,
                "cuda_time_total_us": round(e.cuda_time_total, 1),
                "count": e.count,
                "avg_us": round(e.cuda_time_total / max(e.count, 1), 1),
            })
    return results


def full_comparison(problem_path: str, output_dir: Optional[str] = None) -> dict:
    """Run full comparison: correctness + 3-way benchmark + optional trace."""
    from utils.verification import verify_correctness

    result = {"problem": os.path.basename(problem_path)}

    correctness = verify_correctness(problem_path)
    result["accuracy"] = "PASSED" if correctness["passed"] else "FAILED"
    result.update(correctness)

    if correctness["passed"]:
        perf = benchmark_3way(problem_path)
        result.update(perf)
    else:
        result["speedup_vs_baseline"] = None
        result["speedup_vs_compile"] = None
        result["meets_threshold"] = False

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, os.path.basename(problem_path).replace(".py", "_result.json"))
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)

    return result
