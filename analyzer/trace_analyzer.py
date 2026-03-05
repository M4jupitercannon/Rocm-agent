"""Phase 3a: Trace splitting and TraceLens performance analysis."""

import argparse
import json
import os
import subprocess
import sys


TRACELENS_SEARCH_PATHS = [
    "/TraceLens-internal", "/TraceLens",
    os.path.expanduser("~/TraceLens-internal"),
    os.path.expanduser("~/TraceLens"),
]

TRACELENS_REPO = "https://github.com/AMD-AGI/TraceLens.git"


def find_tracelens(explicit_path: str | None = None) -> str | None:
    """Locate TraceLens installation."""
    if explicit_path and os.path.isdir(explicit_path):
        return explicit_path
    env_path = os.environ.get("TRACELENS_DIR")
    if env_path and os.path.isdir(env_path):
        return env_path
    for p in TRACELENS_SEARCH_PATHS:
        if os.path.isdir(p):
            tl = os.path.join(p, "TraceLens") if not p.endswith("TraceLens") else p
            if os.path.isdir(tl):
                return tl
    return None


def clone_tracelens(dest: str) -> str:
    """Clone TraceLens from GitHub."""
    print(f"Cloning TraceLens to {dest}...")
    subprocess.run(["git", "clone", "--depth", "1", TRACELENS_REPO, dest],
                   check=True, capture_output=True)
    return dest


def run_analysis(traces_dir: str, output_dir: str, tracelens_dir: str | None = None,
                 skip_validation: bool = False) -> dict:
    """Run the full trace analysis pipeline.

    Uses analyze_kernels.py if available (from model-optimize scripts),
    or falls back to direct TraceLens invocation.
    """
    tl = find_tracelens(tracelens_dir)
    if tl is None:
        tl = clone_tracelens(os.path.join(output_dir, "TraceLens"))

    analyze_script = None
    for candidate in [
        os.path.join(output_dir, "scripts", "analyze_kernels.py"),
        os.path.join(output_dir, "profile", "analyze_kernels.py"),
        os.path.join(os.path.dirname(__file__), "..", "scripts", "analyze_kernels.py"),
    ]:
        if os.path.isfile(candidate):
            analyze_script = candidate
            break

    if analyze_script:
        cmd = [sys.executable, analyze_script, "-i", traces_dir, "-o", output_dir]
        if skip_validation:
            cmd.append("--skip-validation")
        if tl:
            cmd.extend(["--tracelens-dir", tl])
        print(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        print(result.stdout[-2000:] if len(result.stdout) > 2000 else result.stdout)
        if result.returncode != 0:
            print(f"STDERR: {result.stderr[-1000:]}")
    else:
        print("analyze_kernels.py not found — running TraceLens standalone directly")
        _run_tracelens_standalone(tl, traces_dir, output_dir)

    summary_path = os.path.join(output_dir, "analysis_summary.json")
    if os.path.isfile(summary_path):
        with open(summary_path) as f:
            return json.load(f)
    return {}


def _run_tracelens_standalone(tracelens_dir: str, traces_dir: str, output_dir: str):
    """Direct TraceLens standalone analysis invocation."""
    standalone_script = os.path.join(
        tracelens_dir, "AgenticMode", "Standalone", "generate_perf_report_pytorch_vllm.py"
    )
    if not os.path.isfile(standalone_script):
        for root, dirs, files in os.walk(tracelens_dir):
            if "generate_perf_report_pytorch_vllm.py" in files:
                standalone_script = os.path.join(root, "generate_perf_report_pytorch_vllm.py")
                break

    trace_files = sorted(
        [os.path.join(traces_dir, f) for f in os.listdir(traces_dir)
         if f.endswith((".json", ".json.gz")) and "rank-0" in f],
        key=os.path.getmtime, reverse=True
    )
    if not trace_files:
        trace_files = sorted(
            [os.path.join(traces_dir, f) for f in os.listdir(traces_dir)
             if f.endswith((".json", ".json.gz")) and "async_llm" not in f],
            key=os.path.getmtime, reverse=True
        )

    if not trace_files:
        print("ERROR: No suitable trace files found")
        return

    trace_file = trace_files[0]
    report_dir = os.path.join(output_dir, "full_report")
    os.makedirs(report_dir, exist_ok=True)

    cmd = [sys.executable, standalone_script, "-i", trace_file, "-o", report_dir]
    print(f"Running TraceLens: {' '.join(cmd)}")
    subprocess.run(cmd, capture_output=True, text=True, timeout=600)


def main():
    parser = argparse.ArgumentParser(description="ROCm-Agent trace analysis")
    parser.add_argument("--traces-dir", required=True, help="Directory with trace files")
    parser.add_argument("--output-dir", required=True, help="Output directory for reports")
    parser.add_argument("--tracelens-dir", help="Path to TraceLens installation")
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args()

    run_analysis(args.traces_dir, args.output_dir, args.tracelens_dir, args.skip_validation)


if __name__ == "__main__":
    main()
