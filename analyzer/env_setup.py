"""Phase 0: Environment setup for ROCm-Agent.

Creates a Docker container (preferred) or Python venv with vLLM-ROCm and AITER.
"""

import argparse
import json
import os
import subprocess
import sys


def detect_platform():
    """Detect ROCm version, GPU arch, Docker availability."""
    rocm_ver = "unknown"
    try:
        with open("/opt/rocm/.info/version") as f:
            rocm_ver = f.read().strip().split("-")[0]
    except FileNotFoundError:
        pass

    gpu_arch = "unknown"
    try:
        out = subprocess.check_output(["rocminfo"], text=True, timeout=10, stderr=subprocess.DEVNULL)
        import re
        m = re.search(r"(gfx\w+)", out)
        if m:
            gpu_arch = m.group(1)
    except (FileNotFoundError, subprocess.SubprocessError):
        pass

    docker_ok = False
    try:
        subprocess.check_output(["docker", "info"], timeout=10, stderr=subprocess.DEVNULL)
        docker_ok = True
    except (FileNotFoundError, subprocess.SubprocessError):
        pass

    return {"rocm_version": rocm_ver, "gpu_arch": gpu_arch, "docker_available": docker_ok}


def search_docker_image(gpu_arch: str, rocm_version: str) -> str | None:
    """Search Docker Hub for a compatible rocm/vllm-dev image."""
    tag_pattern = "nightly_main" if gpu_arch.startswith("gfx9") else "navi" if gpu_arch.startswith("gfx1") else ""
    if not tag_pattern:
        return None

    rocm_major_minor = ".".join(rocm_version.split(".")[:2])
    for page in range(1, 6):
        try:
            raw = subprocess.check_output([
                "curl", "-sL",
                f"https://hub.docker.com/v2/repositories/rocm/vllm-dev/tags?page_size=100&page={page}&ordering=last_updated"
            ], text=True, timeout=30)
            import json as _json
            data = _json.loads(raw)
            tags = [t["name"] for t in data.get("results", [])]
            matches = [t for t in tags if tag_pattern in t.lower()]
            if matches:
                best = next((t for t in matches if f"rocm{rocm_major_minor}" in t), matches[0])
                return best
        except (subprocess.SubprocessError, json.JSONDecodeError):
            continue
    return None


def create_container(image_tag: str, output_dir: str, container_name: str = "rocm_agent") -> dict:
    """Create or start a Docker container."""
    image = f"rocm/vllm-dev:{image_tag}"
    subprocess.run(["docker", "pull", image], check=False, capture_output=True)

    existing = subprocess.run(
        ["docker", "ps", "-a", "--format", "{{.Names}}"],
        capture_output=True, text=True
    ).stdout.strip().split("\n")

    if container_name in existing:
        subprocess.run(["docker", "start", container_name], check=True, capture_output=True)
    else:
        subprocess.run([
            "docker", "run", "-d",
            "--name", container_name,
            "--device=/dev/kfd", "--device=/dev/dri",
            "--group-add", "video", "--group-add", "render",
            "--cap-add=SYS_PTRACE", "--security-opt", "seccomp=unconfined",
            "--shm-size", "16G",
            "-v", f"{output_dir}:/workspace/output",
            "-p", "8192:8192", "-p", "8193:8193",
            image, "sleep", "infinity",
        ], check=True, capture_output=True)

    verify = subprocess.run(
        ["docker", "exec", container_name, "python3", "-c",
         "import torch, vllm; print(f'torch={torch.__version__} vllm={vllm.__version__} gpus={torch.cuda.device_count()}')"],
        capture_output=True, text=True
    )
    print(f"Container verify: {verify.stdout.strip()}")

    best_gpu = subprocess.run(
        ["docker", "exec", container_name, "python3", "-c",
         "import torch; b,bf=0,0\nfor i in range(torch.cuda.device_count()):\n f,_=torch.cuda.mem_get_info(i)\n if f>bf: b,bf=i,f\nprint(b)"],
        capture_output=True, text=True
    ).stdout.strip()

    return {
        "env_type": "docker",
        "container": container_name,
        "image": image,
        "best_gpu": int(best_gpu) if best_gpu.isdigit() else 0,
    }


def setup_venv(output_dir: str) -> dict:
    """Fallback: create Python venv with vLLM and AITER."""
    venv_path = os.path.join(output_dir, "venv")
    if not os.path.isdir(venv_path):
        subprocess.run([sys.executable, "-m", "venv", venv_path, "--system-site-packages"], check=True)

    pip = os.path.join(venv_path, "bin", "pip")
    python = os.path.join(venv_path, "bin", "python3")

    subprocess.run([pip, "install", "vllm", "--extra-index-url", "https://wheels.vllm.ai/rocm/"],
                   check=False, capture_output=True)
    subprocess.run([pip, "install", "transformers", "accelerate"], check=False, capture_output=True)

    # Install AITER
    aiter_dir = os.path.join(output_dir, "aiter")
    if not os.path.isdir(aiter_dir):
        subprocess.run(["git", "clone", "--recursive", "https://github.com/ROCm/aiter.git", aiter_dir],
                       check=False, capture_output=True)
    if os.path.isdir(aiter_dir):
        subprocess.run([python, "setup.py", "develop"], cwd=aiter_dir, check=False, capture_output=True)

    verify = subprocess.run([python, "-c", "import torch, vllm; print(f'torch={torch.__version__} vllm={vllm.__version__}')"],
                            capture_output=True, text=True)
    print(f"Venv verify: {verify.stdout.strip()}")

    best_gpu = 0
    try:
        out = subprocess.check_output([python, "-c",
            "import torch; b,bf=0,0\nfor i in range(torch.cuda.device_count()):\n f,_=torch.cuda.mem_get_info(i)\n if f>bf: b,bf=i,f\nprint(b)"],
            text=True)
        best_gpu = int(out.strip())
    except (subprocess.SubprocessError, ValueError):
        pass

    aiter_ok = subprocess.run([python, "-c", "import aiter"], capture_output=True).returncode == 0

    return {
        "env_type": "venv",
        "venv_path": venv_path,
        "best_gpu": best_gpu,
        "aiter_available": aiter_ok,
    }


def main():
    parser = argparse.ArgumentParser(description="ROCm-Agent environment setup")
    parser.add_argument("--output-dir", required=True, help="Output directory for the project")
    parser.add_argument("--container-name", default="rocm_agent", help="Docker container name")
    args = parser.parse_args()

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    platform = detect_platform()
    print(f"Platform: ROCm={platform['rocm_version']} GPU={platform['gpu_arch']} Docker={platform['docker_available']}")

    env_info = {**platform}

    if platform["docker_available"]:
        image_tag = search_docker_image(platform["gpu_arch"], platform["rocm_version"])
        if image_tag:
            print(f"Found Docker image: rocm/vllm-dev:{image_tag}")
            docker_info = create_container(image_tag, output_dir, args.container_name)
            env_info.update(docker_info)
        else:
            print("No matching Docker image found, falling back to venv")
            venv_info = setup_venv(output_dir)
            env_info.update(venv_info)
    else:
        print("Docker not available, setting up venv")
        venv_info = setup_venv(output_dir)
        env_info.update(venv_info)

    env_path = os.path.join(output_dir, "env_info.json")
    with open(env_path, "w") as f:
        json.dump(env_info, f, indent=2)
    print(f"Saved {env_path}")
    print(json.dumps(env_info, indent=2))


if __name__ == "__main__":
    main()
