"""AMD GPU detection and information utilities."""

import subprocess
import re
import json
from typing import Optional


def detect_rocm_version() -> str:
    """Read ROCm version from /opt/rocm/.info/version."""
    try:
        with open("/opt/rocm/.info/version") as f:
            return f.read().strip().split("-")[0]
    except (FileNotFoundError, PermissionError):
        return "unknown"


def detect_gpu_arch() -> str:
    """Detect GPU architecture string (e.g. gfx942, gfx1201)."""
    try:
        out = subprocess.check_output(
            ["rocminfo"], text=True, timeout=10, stderr=subprocess.DEVNULL
        )
        match = re.search(r"(gfx\w+)", out)
        if match:
            return match.group(1)
    except (FileNotFoundError, subprocess.SubprocessError):
        pass

    try:
        with open("/sys/class/kfd/kfd/topology/nodes/0/properties") as f:
            for line in f:
                if "gfx_target_version" in line:
                    v = int(line.split()[1])
                    if v > 0:
                        maj, min_, step = v // 10000, (v % 10000) // 100, v % 100
                        return f"gfx{maj}{min_:x}{step:x}"
    except (FileNotFoundError, ValueError):
        pass

    return "unknown"


def detect_gpu_name() -> str:
    """Detect GPU product name via rocm-smi."""
    try:
        out = subprocess.check_output(
            ["rocm-smi", "--showproductname"], text=True, timeout=10, stderr=subprocess.DEVNULL
        )
        for line in out.splitlines():
            line = line.strip()
            if any(name in line for name in ("MI300X", "MI325X", "MI355X", "MI350X", "MI210", "MI250")):
                return line
            if "Instinct" in line:
                return line
        for line in out.splitlines():
            if "Card" in line and "series" in line.lower():
                return line.strip()
    except (FileNotFoundError, subprocess.SubprocessError):
        pass
    return "unknown"


def detect_gpu_count() -> int:
    """Count available AMD GPUs."""
    try:
        out = subprocess.check_output(
            ["rocm-smi", "--showid"], text=True, timeout=10, stderr=subprocess.DEVNULL
        )
        return max(1, out.count("GPU["))
    except (FileNotFoundError, subprocess.SubprocessError):
        pass
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.device_count()
    except ImportError:
        pass
    return 0


def detect_docker_available() -> bool:
    """Check if Docker is available."""
    try:
        subprocess.check_output(["docker", "info"], timeout=10, stderr=subprocess.DEVNULL)
        return True
    except (FileNotFoundError, subprocess.SubprocessError):
        return False


def get_gpu_memory_info() -> list[dict]:
    """Get per-GPU free/total memory via PyTorch."""
    info = []
    try:
        import torch
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            info.append({
                "device": i,
                "name": torch.cuda.get_device_name(i),
                "free_gb": round(free / 1e9, 1),
                "total_gb": round(total / 1e9, 1),
            })
    except (ImportError, RuntimeError):
        pass
    return info


def pick_best_gpu() -> int:
    """Return device index with most free memory."""
    infos = get_gpu_memory_info()
    if not infos:
        import warnings
        warnings.warn("No GPUs detected by get_gpu_memory_info(); defaulting to device 0")
        return 0
    return max(infos, key=lambda x: x["free_gb"])["device"]


def collect_env_info(output_path: Optional[str] = None) -> dict:
    """Collect comprehensive environment information."""
    info = {
        "rocm_version": detect_rocm_version(),
        "gpu_arch": detect_gpu_arch(),
        "gpu_name": detect_gpu_name(),
        "gpu_count": detect_gpu_count(),
        "docker_available": detect_docker_available(),
        "best_gpu": pick_best_gpu(),
        "gpu_memory": get_gpu_memory_info(),
    }
    try:
        import torch
        info["pytorch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
    except ImportError:
        info["pytorch_version"] = "not installed"
        info["cuda_available"] = False
    try:
        import vllm
        info["vllm_version"] = vllm.__version__
    except ImportError:
        info["vllm_version"] = "not installed"
    try:
        import aiter
        info["aiter_available"] = True
    except ImportError:
        info["aiter_available"] = False

    if output_path:
        with open(output_path, "w") as f:
            json.dump(info, f, indent=2)
    return info


if __name__ == "__main__":
    info = collect_env_info()
    print(json.dumps(info, indent=2))
