"""Phase 1: Baseline benchmarking for vLLM or general PyTorch models."""

import argparse
import json
import os
import subprocess
import time


def run_vllm_baseline(model: str, output_dir: str, port: int = 8192,
                      input_len: int = 1024, output_len: int = 1024,
                      num_prompts: int = 100, concurrency: int = 16) -> dict:
    """Start vLLM serve, run benchmark, return metrics."""
    profile_dir = os.path.join(output_dir, "profile")
    os.makedirs(profile_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "vllm_baseline.log")

    log_file = open(log_path, "w")
    serve_proc = subprocess.Popen(
        ["vllm", "serve", model, "--dtype", "auto", "--max-model-len", "4096",
         "--port", str(port), "--disable-log-requests"],
        stdout=log_file, stderr=log_file,
    )

    print(f"Waiting for vLLM server on port {port}...")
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
        print("ERROR: vLLM server did not start")
        serve_proc.terminate()
        serve_proc.wait(timeout=10)
        log_file.close()
        return {}

    print("Server ready, running benchmark...")
    bench_log = os.path.join(profile_dir, "bench_baseline.log")
    result_file = os.path.join(profile_dir, "baseline_benchmark.json")

    bench_cmd = [
        "vllm", "bench", "serve", "--model", model, "--port", str(port),
        "--dataset-name", "random", "--input-len", str(input_len),
        "--output-len", str(output_len), "--num-prompts", str(num_prompts),
        "--max-concurrency", str(concurrency), "--request-rate", "inf",
        "--save-result", "--result-dir", profile_dir,
        "--result-filename", "baseline_benchmark.json", "--label", "baseline",
    ]
    with open(bench_log, "w") as bl:
        subprocess.run(bench_cmd, stdout=bl, stderr=bl, timeout=600)

    serve_proc.terminate()
    try:
        serve_proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        serve_proc.kill()
    log_file.close()

    if os.path.isfile(result_file):
        with open(result_file) as f:
            data = json.load(f)
        metrics = {k: data.get(k) for k in [
            "output_throughput", "request_throughput", "mean_tpot_ms",
            "mean_ttft_ms", "mean_itl_ms", "completed"
        ]}
        print("=== Baseline Metrics ===")
        for k, v in metrics.items():
            print(f"  {k}: {v}")
        return data

    print(f"ERROR: benchmark result not found at {result_file}")
    return {}


def run_pytorch_baseline(model_path: str, output_dir: str, iters: int = 100) -> dict:
    """Benchmark a general PyTorch model (Model + get_inputs pattern)."""
    import importlib.util
    import torch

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
        for _ in range(10):
            model(*inputs)

        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iters):
            model(*inputs)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

    avg_us = (elapsed / iters) * 1e6
    print(f"PyTorch Baseline: {avg_us:.1f} us ({iters} iters)")

    result = {"baseline_us": avg_us, "iters": iters}
    result_path = os.path.join(output_dir, "profile", "baseline_benchmark.json")
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    return result


def main():
    parser = argparse.ArgumentParser(description="ROCm-Agent baseline runner")
    parser.add_argument("--model", required=True, help="HuggingFace model name or path to model.py")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=["vllm", "pytorch"], default="vllm")
    parser.add_argument("--port", type=int, default=8192)
    parser.add_argument("--input-len", type=int, default=1024)
    parser.add_argument("--output-len", type=int, default=1024)
    parser.add_argument("--num-prompts", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()

    if args.mode == "vllm":
        run_vllm_baseline(args.model, args.output_dir, args.port,
                          args.input_len, args.output_len, args.num_prompts, args.concurrency)
    else:
        run_pytorch_baseline(args.model, args.output_dir)


if __name__ == "__main__":
    main()
