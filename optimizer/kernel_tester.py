"""Correctness verification and performance benchmarking for optimized kernels.

Adapted from CUDA-Agent's verification.py + profiling.py with:
- block_torch_functional() to prevent ModelNew from calling PyTorch ops
- state_dict synchronization between Model and ModelNew
- Cloned inputs to avoid in-place interference
- Recursive check_equal for nested outputs
- CUDA device-time profiling (not wall clock)
- 3-way benchmark: PyTorch baseline / torch.compile / optimized
- 3% speedup threshold vs torch.compile
"""

import argparse
import importlib.util
import json
import os
from contextlib import contextmanager
from typing import Optional

import torch
import torch.nn.functional as F
import torch.profiler

SPEEDUP_THRESHOLD = 1.03


def load_problem(path: str):
    """Import a problem file and return the module."""
    spec = importlib.util.spec_from_file_location("problem", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def transform_tensors(tensors, fn):
    """Recursively apply fn to all tensors in a nested structure."""
    if isinstance(tensors, torch.Tensor):
        return fn(tensors)
    if isinstance(tensors, (list, tuple)):
        return [transform_tensors(x, fn) for x in tensors]
    if isinstance(tensors, dict):
        return {k: transform_tensors(v, fn) for k, v in tensors.items()}
    return tensors


def check_equal(actual, expected, atol: float = 1e-2, rtol: float = 1e-2):
    """Recursively compare outputs (tensors, lists, tuples, dicts).

    Adapted from CUDA-Agent verification.py.
    """
    assert type(actual) == type(expected), f"{type(actual)} != {type(expected)}"
    if isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected), f"len {len(actual)} != {len(expected)}"
        for x, y in zip(actual, expected):
            check_equal(x, y, atol, rtol)
    elif isinstance(actual, dict):
        for key in expected:
            assert key in actual, f"Missing key: {key}"
            check_equal(actual[key], expected[key], atol, rtol)
    elif isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    elif isinstance(actual, (str, float, int)):
        assert actual == expected, f"{actual} != {expected}"


@contextmanager
def block_torch_functional(excludes: set | None = None):
    """Monkey-patch torch.nn.functional to prevent ModelNew from calling PyTorch ops.

    Adapted from CUDA-Agent verification.py. Ensures the optimized model
    actually uses custom kernels rather than falling back to PyTorch.
    """
    if excludes is None:
        excludes = set()

    originals = {}
    for name in dir(F):
        attr = getattr(F, name)
        if callable(attr) and not name.startswith("_") and name not in excludes:
            originals[name] = attr

            def wrapper(*args, __name=name, **kwargs):
                raise RuntimeError(
                    f"torch.nn.functional.{__name} is not allowed in ModelNew. "
                    f"Use custom AITER/Triton kernels instead."
                )
            setattr(F, name, wrapper)

    try:
        yield
    finally:
        for name, attr in originals.items():
            setattr(F, name, attr)


def _initialize_models(mod):
    """Create Model and ModelNew with synchronized weights."""
    init_inputs = mod.get_init_inputs()
    if not isinstance(init_inputs, (list, tuple)):
        init_inputs = [init_inputs]

    model_ref = mod.Model(*init_inputs).eval().cuda()
    model_new = mod.ModelNew(*init_inputs).eval().cuda()

    try:
        model_new.load_state_dict(model_ref.state_dict())
    except (RuntimeError, KeyError):
        pass

    return model_ref, model_new


def _build_inputs(mod):
    """Build separate ref and new inputs (cloned to avoid in-place interference)."""
    inputs = mod.get_inputs()
    if not isinstance(inputs, (list, tuple)):
        inputs = [inputs]
    ref_inputs = transform_tensors(inputs, lambda x: x.cuda())
    new_inputs = transform_tensors(ref_inputs, lambda x: x.clone())
    return ref_inputs, new_inputs


def _cuda_device_time(fn, warmup: int = 5, iters: int = 10) -> float:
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


def test_kernel(problem_path: str, n_trials: int = 5,
                atol: float = 1e-2, rtol: float = 1e-2,
                enforce_no_torch_fn: bool = True) -> dict:
    """Test correctness of ModelNew vs Model.

    Uses CUDA-Agent verification procedures:
    - state_dict sync, cloned inputs, block_torch_functional, recursive check_equal
    """
    mod = load_problem(problem_path)
    model_ref, model_new = _initialize_models(mod)

    all_pass = True
    max_atol_seen = 0.0
    max_rtol_seen = 0.0
    details = []

    with torch.no_grad():
        for trial in range(n_trials):
            ref_inputs, new_inputs = _build_inputs(mod)

            ref_out = model_ref(*ref_inputs)

            if enforce_no_torch_fn:
                try:
                    with block_torch_functional():
                        new_out = model_new(*new_inputs)
                except RuntimeError as e:
                    if "is not allowed in ModelNew" in str(e):
                        print(f"  Trial {trial}: FAIL — ModelNew calls forbidden PyTorch op: {e}")
                        all_pass = False
                        details.append({"trial": trial, "error": str(e)})
                        continue
                    raise
            else:
                new_out = model_new(*new_inputs)

            try:
                check_equal(new_out, ref_out, atol=atol, rtol=rtol)
            except AssertionError as e:
                all_pass = False
                details.append({"trial": trial, "error": str(e)[:200]})
                print(f"  Trial {trial}: FAIL — {e}")
                continue

            if isinstance(ref_out, torch.Tensor) and isinstance(new_out, torch.Tensor):
                diff = (ref_out.float() - new_out.float()).abs()
                abs_err = diff.max().item()
                rel_err = (diff / (ref_out.float().abs() + 1e-8)).max().item()
                max_atol_seen = max(max_atol_seen, abs_err)
                max_rtol_seen = max(max_rtol_seen, rel_err)

            print(f"  [PASS] check {trial + 1}/{n_trials}")

    result = {
        "passed": all_pass,
        "n_trials": n_trials,
        "max_atol": max_atol_seen,
        "max_rtol": max_rtol_seen,
        "tolerance": {"atol": atol, "rtol": rtol},
        "enforce_no_torch_fn": enforce_no_torch_fn,
    }
    if details:
        result["failures"] = details

    tag = "PASSED" if all_pass else "FAILED"
    print(f"Correctness: {tag} (max_atol={max_atol_seen:.6f}, max_rtol={max_rtol_seen:.6f})")
    return result


def benchmark_kernel(problem_path: str, warmup: int = 5, iters: int = 10) -> dict:
    """3-way benchmark: PyTorch baseline / torch.compile / optimized.

    Uses CUDA device time (torch.profiler) not wall clock.
    Reports speedup vs both baseline and torch.compile.
    """
    mod = load_problem(problem_path)
    model_ref, model_new = _initialize_models(mod)

    ref_inputs, new_inputs = _build_inputs(mod)

    baseline_us = _cuda_device_time(lambda: model_ref(*ref_inputs), warmup, iters)

    try:
        model_compile = torch.compile(model_ref)
        with torch.no_grad():
            for _ in range(3):
                model_compile(*ref_inputs)
        compile_us = _cuda_device_time(lambda: model_compile(*ref_inputs), warmup, iters)
    except Exception:
        compile_us = baseline_us

    optimized_us = _cuda_device_time(lambda: model_new(*new_inputs), warmup, iters)

    speedup_vs_baseline = baseline_us / optimized_us if optimized_us > 0 else float("inf")
    speedup_vs_compile = compile_us / optimized_us if optimized_us > 0 else float("inf")
    meets_threshold = speedup_vs_compile >= SPEEDUP_THRESHOLD

    result = {
        "torch_baseline_us": round(baseline_us, 2),
        "torch_compile_us": round(compile_us, 2),
        "optimized_us": round(optimized_us, 2),
        "speedup_vs_baseline": round(speedup_vs_baseline, 4),
        "speedup_vs_compile": round(speedup_vs_compile, 4),
        "meets_threshold": meets_threshold,
        "threshold": SPEEDUP_THRESHOLD,
        "iters": iters,
    }

    print(f"RESULT_JSON: {json.dumps(result)}")
    print(f"  Torch Baseline:  {baseline_us:10.1f} us")
    print(f"  Torch Compile:   {compile_us:10.1f} us")
    print(f"  Optimized:       {optimized_us:10.1f} us")
    print(f"  Speedup vs base: {speedup_vs_baseline:.4f}x")
    print(f"  Speedup vs comp: {speedup_vs_compile:.4f}x {'[PASS]' if meets_threshold else '[BELOW THRESHOLD]'}")
    return result


def test_and_bench(problem_path: str, output_path: Optional[str] = None,
                   atol: float = 1e-2, rtol: float = 1e-2) -> dict:
    """Run both correctness test and 3-way benchmark, save combined result."""
    print(f"\n{'='*60}")
    print(f"Testing: {os.path.basename(problem_path)}")
    print(f"{'='*60}")

    correctness = test_kernel(problem_path, atol=atol, rtol=rtol)
    perf = benchmark_kernel(problem_path) if correctness["passed"] else {}

    result = {
        "problem": os.path.basename(problem_path),
        "accuracy": "PASSED" if correctness["passed"] else "FAILED",
        **correctness,
        **perf,
    }

    if output_path is None:
        output_path = problem_path.replace(".py", "_result.json")
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    return result


def main():
    parser = argparse.ArgumentParser(description="ROCm-Agent kernel tester")
    parser.add_argument("problem", help="Path to problem file")
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument("--no-block-torch", action="store_true",
                        help="Disable block_torch_functional enforcement")
    parser.add_argument("--output")
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--rtol", type=float, default=1e-2)
    args = parser.parse_args()

    if args.test_only:
        test_kernel(args.problem, atol=args.atol, rtol=args.rtol,
                    enforce_no_torch_fn=not args.no_block_torch)
    elif args.bench_only:
        benchmark_kernel(args.problem)
    else:
        test_and_bench(args.problem, args.output, args.atol, args.rtol)


if __name__ == "__main__":
    main()
