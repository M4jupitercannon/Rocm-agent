"""Triton/HIP compilation utilities for ROCm.

Triton uses JIT compilation — no manual build step needed.
This module provides helpers for precompilation, cache management,
and HIP extension building when needed.
"""

import os
import subprocess
import sys
import tempfile
from typing import Optional


def get_triton_cache_dir() -> str:
    """Return the Triton JIT cache directory."""
    return os.environ.get("TRITON_CACHE_DIR", os.path.expanduser("~/.triton/cache"))


def clear_triton_cache():
    """Clear Triton JIT cache (useful when changing kernel code)."""
    cache_dir = get_triton_cache_dir()
    if os.path.isdir(cache_dir):
        import shutil
        shutil.rmtree(cache_dir)
        print(f"Cleared Triton cache: {cache_dir}")


def precompile_triton_kernel(kernel_path: str, target_arch: Optional[str] = None) -> bool:
    """Import a Triton kernel file to trigger JIT compilation.

    This is useful for warming the cache before benchmarking.
    """
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("kernel_mod", kernel_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        print(f"Precompiled: {kernel_path}")
        return True
    except Exception as e:
        print(f"Compilation failed for {kernel_path}: {e}")
        return False


def build_hip_extension(name: str, sources: list[str], output_dir: Optional[str] = None,
                        extra_cflags: Optional[list[str]] = None) -> str | None:
    """Build a HIP C++ extension using torch.utils.cpp_extension.

    Rarely needed — prefer Triton JIT. Use only for hand-written HIP kernels.
    """
    try:
        from torch.utils.cpp_extension import load
        ext = load(
            name=name,
            sources=sources,
            extra_cflags=extra_cflags or ["-O3"],
            build_directory=output_dir,
            verbose=True,
        )
        print(f"Built HIP extension: {name}")
        return name
    except Exception as e:
        print(f"HIP extension build failed: {e}")
        return None


def check_triton_available() -> dict:
    """Check Triton installation and ROCm backend."""
    info = {"available": False}
    try:
        import triton
        info["available"] = True
        info["version"] = triton.__version__
        info["cache_dir"] = get_triton_cache_dir()
    except ImportError:
        pass

    try:
        import torch
        info["torch_hip"] = hasattr(torch.version, "hip") and torch.version.hip is not None
    except ImportError:
        info["torch_hip"] = False

    return info


if __name__ == "__main__":
    import json
    print(json.dumps(check_triton_available(), indent=2))
