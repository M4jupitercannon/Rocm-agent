"""Output correctness verification utilities.

Adapted from CUDA-Agent's verification.py with:
- block_torch_functional(): prevents ModelNew from calling torch.nn.functional ops
- check_equal(): recursive comparison of nested outputs
- state_dict synchronization between Model and ModelNew
- Cloned inputs to prevent in-place interference
"""

import importlib.util
from contextlib import contextmanager
from typing import Optional

import torch
import torch.nn.functional as F


def load_module(path: str):
    """Dynamically import a Python module from path."""
    spec = importlib.util.spec_from_file_location("mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_equal(actual, expected, atol: float = 1e-2, rtol: float = 1e-2):
    """Recursively compare outputs — supports tensors, lists, tuples, dicts.

    Adapted from CUDA-Agent verification.py.
    """
    assert type(actual) == type(expected), (
        f"Type mismatch: {type(actual).__name__} vs {type(expected).__name__}")
    if isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected), (
            f"Length mismatch: {len(actual)} vs {len(expected)}")
        for x, y in zip(actual, expected):
            check_equal(x, y, atol, rtol)
    elif isinstance(actual, dict):
        for key in expected:
            assert key in actual, f"Missing key: {key}"
            check_equal(actual[key], expected[key], atol, rtol)
    elif isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    elif isinstance(actual, (str, float, int, bool)):
        assert actual == expected, f"Value mismatch: {actual} != {expected}"


@contextmanager
def block_torch_functional(excludes: set | None = None):
    """Monkey-patch torch.nn.functional to block PyTorch fallback in ModelNew.

    Adapted from CUDA-Agent verification.py. Raises RuntimeError if ModelNew
    calls any torch.nn.functional function (except those in excludes).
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


def transform_tensors(data, fn):
    """Recursively apply fn to all tensors in a nested structure."""
    if isinstance(data, torch.Tensor):
        return fn(data)
    if isinstance(data, (list, tuple)):
        return [transform_tensors(x, fn) for x in data]
    if isinstance(data, dict):
        return {k: transform_tensors(v, fn) for k, v in data.items()}
    return data


def verify_correctness(
    problem_path: str,
    n_trials: int = 5,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    device: str = "cuda",
    enforce_no_torch_fn: bool = True,
) -> dict:
    """Verify that ModelNew produces the same output as Model.

    Uses CUDA-Agent verification procedures:
    - state_dict sync: ModelNew gets identical weights as Model
    - cloned inputs: separate copies avoid in-place interference
    - block_torch_functional: (optional) prevents PyTorch fallback
    - check_equal: recursive comparison of nested outputs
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

    all_pass = True
    max_abs = 0.0
    max_rel = 0.0
    details = []

    for trial in range(n_trials):
        inputs = mod.get_inputs()
        if not isinstance(inputs, (list, tuple)):
            inputs = [inputs]

        ref_inputs = transform_tensors(inputs, lambda x: x.to(device))
        new_inputs = transform_tensors(ref_inputs, lambda x: x.clone())

        with torch.no_grad():
            ref_out = model_ref(*ref_inputs)

            if enforce_no_torch_fn:
                try:
                    with block_torch_functional():
                        new_out = model_new(*new_inputs)
                except RuntimeError as e:
                    if "is not allowed in ModelNew" in str(e):
                        all_pass = False
                        details.append({"trial": trial, "error": str(e)[:200]})
                        continue
                    raise
            else:
                new_out = model_new(*new_inputs)

        try:
            check_equal(new_out, ref_out, atol=atol, rtol=rtol)
        except AssertionError as e:
            all_pass = False
            details.append({"trial": trial, "error": str(e)[:200]})
            continue

        if isinstance(ref_out, torch.Tensor) and isinstance(new_out, torch.Tensor):
            diff = (ref_out.float() - new_out.float()).abs()
            abs_err = diff.max().item()
            rel_err = (diff / (ref_out.float().abs() + 1e-8)).max().item()
            max_abs = max(max_abs, abs_err)
            max_rel = max(max_rel, rel_err)

    return {
        "passed": all_pass,
        "n_trials": n_trials,
        "max_abs_error": max_abs,
        "max_rel_error": max_rel,
        "tolerance": {"atol": atol, "rtol": rtol},
        "enforce_no_torch_fn": enforce_no_torch_fn,
        "failures": details,
    }


def compare_outputs(
    ref_tensors: list[torch.Tensor],
    new_tensors: list[torch.Tensor],
    atol: float = 1e-2,
    rtol: float = 1e-2,
) -> dict:
    """Compare two lists of tensors directly using recursive check_equal."""
    try:
        check_equal(new_tensors, ref_tensors, atol=atol, rtol=rtol)
        return {"passed": True, "max_abs_error": 0.0, "errors": []}
    except (AssertionError, RuntimeError) as e:
        return {"passed": False, "max_abs_error": -1, "errors": [{"error": str(e)[:200]}]}
