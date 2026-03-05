"""Phase 2: Trace collection for vLLM or general PyTorch models."""

import argparse
import json
import os
import subprocess
import time


def collect_vllm_trace(model: str, output_dir: str, port: int = 8193,
                       num_prompts: int = 30, concurrency: int = 16,
                       input_len: int = 1024, output_len: int = 1024) -> str | None:
    """Collect vLLM kernel trace with enforce-eager + record_shapes.

    Returns path to traces directory, or None on failure.
    """
    profile_dir = os.path.join(output_dir, "profile")
    traces_dir = os.path.join(profile_dir, "traces")
    os.makedirs(traces_dir, exist_ok=True)

    env_info_path = os.path.join(output_dir, "env_info.json")
    env_type = "venv"
    if os.path.isfile(env_info_path):
        with open(env_info_path) as f:
            env_type = json.load(f).get("env_type", "venv")

    trace_dir_for_config = "/workspace/output/profile/traces" if env_type == "docker" else os.path.realpath(traces_dir)

    profiler_cfg = json.dumps({
        "profiler": "torch",
        "torch_profiler_dir": trace_dir_for_config,
        "torch_profiler_record_shapes": True,
        "torch_profiler_with_stack": True,
        "torch_profiler_with_flops": True,
        "torch_profiler_with_memory": False,
        "torch_profiler_use_gzip": True,
        "ignore_frontend": True,
    })

    log_path = os.path.join(output_dir, "vllm_trace.log")
    env = os.environ.copy()
    env["VLLM_RPC_TIMEOUT"] = "1800000"

    log_file = open(log_path, "w")
    serve_proc = subprocess.Popen(
        ["vllm", "serve", model, "--dtype", "auto", "--max-model-len", "4096",
         "--port", str(port), "--disable-log-requests", "--enforce-eager",
         "--profiler-config", profiler_cfg],
        stdout=log_file, stderr=log_file, env=env,
    )

    print(f"Waiting for trace server on port {port}...")
    for _ in range(120):
        try:
            r = subprocess.run(["curl", "-s", f"http://localhost:{port}/health"],
                               capture_output=True, timeout=5)
            if r.returncode == 0:
                break
        except subprocess.SubprocessError:
            pass
        time.sleep(5)
    else:
        print("ERROR: trace server did not start")
        serve_proc.terminate()
        serve_proc.wait(timeout=10)
        log_file.close()
        return None

    print("Starting profiler...")
    resp = subprocess.run(["curl", "-s", "-X", "POST", f"http://localhost:{port}/start_profile"],
                          capture_output=True, text=True)
    print(f"start_profile: {resp.stdout.strip()}")
    time.sleep(2)

    bench_log = os.path.join(profile_dir, "bench_trace.log")
    bench_cmd = [
        "vllm", "bench", "serve", "--model", model, "--port", str(port),
        "--dataset-name", "random", "--input-len", str(input_len),
        "--output-len", str(output_len), "--num-prompts", str(num_prompts),
        "--max-concurrency", str(concurrency), "--request-rate", "inf",
        "--save-result", "--result-dir", profile_dir,
        "--result-filename", "trace_benchmark.json", "--label", "trace",
    ]
    with open(bench_log, "w") as bl:
        subprocess.run(bench_cmd, stdout=bl, stderr=bl, timeout=600)

    print("Stopping profiler...")
    resp = subprocess.run(["curl", "-s", "-X", "POST", f"http://localhost:{port}/stop_profile"],
                          capture_output=True, text=True)
    print(f"stop_profile: {resp.stdout.strip()}")
    time.sleep(15)

    serve_proc.terminate()
    try:
        serve_proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        serve_proc.kill()
    log_file.close()

    traces = [f for f in os.listdir(traces_dir) if f.endswith((".json", ".json.gz"))]
    print(f"Trace files: {traces}")
    return traces_dir if traces else None


def collect_pytorch_trace(model_path: str, output_dir: str, iters: int = 20) -> str | None:
    """Collect PyTorch profiler trace for a general model."""
    import importlib.util
    import torch

    profile_dir = os.path.join(output_dir, "profile")
    traces_dir = os.path.join(profile_dir, "traces")
    os.makedirs(traces_dir, exist_ok=True)

    spec = importlib.util.spec_from_file_location("model_mod", model_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    init_inputs = mod.get_init_inputs()
    if not isinstance(init_inputs, (list, tuple)):
        init_inputs = [init_inputs]

    model = mod.Model(*init_inputs).eval().cuda()
    inputs = mod.get_inputs()
    if not isinstance(inputs, (list, tuple)):
        inputs = [inputs]
    inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in inputs]

    with torch.no_grad():
        for _ in range(5):
            model(*inputs)

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
            with_stack=True,
            with_flops=True,
        ) as prof:
            for _ in range(iters):
                model(*inputs)
            torch.cuda.synchronize()

    trace_path = os.path.join(traces_dir, "pytorch_trace.json.gz")
    prof.export_chrome_trace(trace_path)
    print(f"Saved trace to {trace_path}")
    return traces_dir


def main():
    parser = argparse.ArgumentParser(description="ROCm-Agent trace collection")
    parser.add_argument("--model", required=True, help="HuggingFace model or path to model.py")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=["vllm", "pytorch"], default="vllm")
    parser.add_argument("--port", type=int, default=8193)
    parser.add_argument("--num-prompts", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()

    if args.mode == "vllm":
        collect_vllm_trace(args.model, args.output_dir, args.port, args.num_prompts, args.concurrency)
    else:
        collect_pytorch_trace(args.model, args.output_dir)


if __name__ == "__main__":
    main()
