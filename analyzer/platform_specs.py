"""AMD GPU platform peak specifications for roofline analysis.

Specs are MAX ACHIEVABLE (measured), not theoretical peak.
Sources: TraceLens platform_specs.py, AMD ROCm benchmarks.
"""

import json
import warnings
from typing import Optional

PLATFORM_SPECS = {
    "MI300X": {
        "mem_bw_tbps": 5.3,
        "matrix_bf16_tflops": 708,
        "matrix_fp16_tflops": 654,
        "matrix_fp8_tflops": 1273,
        "vector_fp32_tflops": 163,
        "arch": "gfx942",
        "family": "CDNA3",
        "wave_size": 64,
        "cu_count": 304,
        "hbm_gb": 192,
    },
    "MI325X": {
        "mem_bw_tbps": 6.0,
        "matrix_bf16_tflops": 843,
        "matrix_fp16_tflops": 794,
        "matrix_fp8_tflops": 1519,
        "vector_fp32_tflops": 163,
        "arch": "gfx942",
        "family": "CDNA3",
        "wave_size": 64,
        "cu_count": 304,
        "hbm_gb": 256,
    },
    "MI355X": {
        "mem_bw_tbps": 8.0,
        "matrix_bf16_tflops": 1686,
        "matrix_fp16_tflops": 1686,
        "matrix_fp8_tflops": 3567,
        "vector_fp32_tflops": 326,
        "arch": "gfx950",
        "family": "CDNA4",
        "wave_size": 64,
        "cu_count": 304,
        "hbm_gb": 288,
    },
}


def detect_platform() -> str:
    """Auto-detect GPU platform name from rocm-smi or return default."""
    try:
        import subprocess
        out = subprocess.check_output(
            ["rocm-smi", "--showproductname"], text=True, timeout=5, stderr=subprocess.DEVNULL
        )
        for name in PLATFORM_SPECS:
            if name in out:
                return name
    except (FileNotFoundError, subprocess.SubprocessError):
        pass
    warnings.warn(
        "Could not detect GPU platform via rocm-smi, defaulting to MI300X. "
        "Roofline calculations may be inaccurate. Set platform explicitly if needed.",
        stacklevel=2,
    )
    return "MI300X"


def get_specs(platform: Optional[str] = None) -> dict:
    """Get platform specs, auto-detecting if platform is None."""
    if platform is None:
        platform = detect_platform()
    return PLATFORM_SPECS.get(platform, PLATFORM_SPECS["MI300X"])


def ridge_point(platform: Optional[str] = None, dtype: str = "bf16") -> float:
    """Compute the roofline ridge point (FLOPS/Byte) for the given platform and dtype.

    Below this point the kernel is memory-bound; above it, compute-bound.
    """
    specs = get_specs(platform)
    key = f"matrix_{dtype}_tflops"
    peak_tflops = specs.get(key, specs["matrix_bf16_tflops"])
    peak_bw = specs["mem_bw_tbps"]
    return peak_tflops / peak_bw


def roofline_efficiency(
    flops_per_byte: float,
    achieved_tflops: float,
    achieved_tbps: float,
    platform: Optional[str] = None,
    dtype: str = "bf16",
) -> tuple[float, str]:
    """Compute roofline efficiency and bound type.

    Returns (efficiency_percent, "memory" | "compute").
    """
    specs = get_specs(platform)
    rp = ridge_point(platform, dtype)
    peak_bw = specs["mem_bw_tbps"]
    key = f"matrix_{dtype}_tflops"
    peak_compute = specs.get(key, specs["matrix_bf16_tflops"])

    if flops_per_byte < rp:
        eff = (achieved_tbps / peak_bw) * 100 if peak_bw > 0 else 0
        return round(eff, 2), "memory"
    else:
        eff = (achieved_tflops / peak_compute) * 100 if peak_compute > 0 else 0
        return round(eff, 2), "compute"


if __name__ == "__main__":
    platform = detect_platform()
    specs = get_specs(platform)
    rp = ridge_point(platform)
    print(f"Platform: {platform}")
    print(f"  Memory BW:    {specs['mem_bw_tbps']} TB/s")
    print(f"  BF16 Peak:    {specs['matrix_bf16_tflops']} TFLOPS")
    print(f"  FP8 Peak:     {specs['matrix_fp8_tflops']} TFLOPS")
    print(f"  Ridge Point:  {rp:.1f} FLOPS/Byte")
    print(f"  Architecture: {specs['arch']} ({specs['family']})")
    print(json.dumps(specs, indent=2))
