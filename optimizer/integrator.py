"""Integration: apply optimized kernels into vLLM (CustomOp + env vars) or general PyTorch (model_new.py).

Two paths:
1. vLLM: generate aiter_env.sh + optional CustomOp plugin for custom Triton kernels
2. General PyTorch: generate model_new.py with AITER and Triton imports
"""

import argparse
import json
import os
import shutil
from typing import Optional


def generate_aiter_env_script(recommendations_path: str, output_path: Optional[str] = None) -> str:
    """Generate shell script that sets AITER env vars for vLLM."""
    with open(recommendations_path) as f:
        data = json.load(f)

    flags = data.get("vllm_env_flags", {})
    if not flags:
        flags["VLLM_ROCM_USE_AITER"] = "1"

    if output_path is None:
        output_path = os.path.join(os.path.dirname(recommendations_path), "..", "optimized", "aiter_env.sh")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    lines = [
        "#!/bin/bash",
        "# ROCm-Agent: AITER environment configuration for vLLM",
        f"# Generated from: {os.path.basename(recommendations_path)}",
        "",
    ]
    for key in sorted(flags.keys()):
        lines.append(f"export {key}={flags[key]}")

    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.chmod(output_path, 0o755)

    print(f"Generated: {output_path}")
    for key in sorted(flags.keys()):
        print(f"  export {key}={flags[key]}")
    return output_path


def generate_vllm_plugin(triton_kernels: list[str], output_dir: Optional[str] = None) -> str:
    """Generate a vLLM plugin directory for custom Triton kernels.

    Creates:
      - __init__.py with CustomOp registrations
      - manifest.json listing kernels and their ops
    """
    if output_dir is None:
        output_dir = os.path.join("optimized", "vllm_plugin")
    os.makedirs(output_dir, exist_ok=True)

    init_lines = [
        '"""ROCm-Agent vLLM Plugin — custom Triton kernels via CustomOp."""',
        "",
        "import os",
        "import sys",
        "",
        "# Ensure kernel directory is importable",
        "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))",
        "",
        "from vllm.model_executor.custom_op import CustomOp",
        "",
    ]
    manifest_entries = []

    for kernel_path in triton_kernels:
        name = os.path.splitext(os.path.basename(kernel_path))[0]
        class_name = "".join(w.capitalize() for w in name.split("_")) + "Op"
        abs_kernel = os.path.abspath(kernel_path)
        manifest_entries.append({"name": name, "class": class_name, "source": abs_kernel})

        dest = os.path.join(output_dir, os.path.basename(kernel_path))
        if os.path.abspath(kernel_path) != os.path.abspath(dest):
            shutil.copy2(kernel_path, dest)

        init_lines.extend([
            f"class {class_name}(CustomOp):",
            f'    """Custom op: {name}"""',
            "",
            "    def forward_hip(self, *args, **kwargs):",
            f'        from {name} import ModelNew',
            "        if not hasattr(self, '_impl'):",
            "            self._impl = ModelNew()",
            "        return self._impl(*args, **kwargs)",
            "",
            "    def forward_native(self, *args, **kwargs):",
            f'        from {name} import Model',
            "        if not hasattr(self, '_impl'):",
            "            self._impl = Model()",
            "        return self._impl(*args, **kwargs)",
            "",
        ])

    # Register all ops after class definitions
    for kernel_path in triton_kernels:
        name = os.path.splitext(os.path.basename(kernel_path))[0]
        class_name = "".join(w.capitalize() for w in name.split("_")) + "Op"
        init_lines.extend([f"{class_name}.register_oot()", ""])

    init_path = os.path.join(output_dir, "__init__.py")
    with open(init_path, "w") as f:
        f.write("\n".join(init_lines))

    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest_entries, f, indent=2)

    print(f"Generated vLLM plugin: {output_dir}/")
    print(f"  {len(triton_kernels)} CustomOps registered")
    return output_dir


def generate_pytorch_model_new(recommendations_path: str, original_model_path: str,
                               output_path: Optional[str] = None) -> str:
    """Generate model_new.py that replaces ops with AITER calls."""
    with open(recommendations_path) as f:
        data = json.load(f)

    recs = data.get("recommendations", [])
    if output_path is None:
        output_path = os.path.join(os.path.dirname(recommendations_path), "..", "optimized", "model_new.py")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    imports = set()
    replacements = []
    for rec in recs:
        imp = rec.get("import")
        if imp:
            imports.add(imp)
        replacements.append(
            f"#   {rec['bottleneck'][:40]} → {rec.get('aiter_fn', 'N/A')} ({rec.get('expected_speedup', 'N/A')})"
        )

    lines = [
        '"""ROCm-Agent optimized model using AITER operators.',
        "",
        "Replacements:",
        *replacements,
        '"""',
        "",
        "import torch",
        "import torch.nn as nn",
        "",
        *sorted(imports),
        "",
        f"# Based on: {os.path.basename(original_model_path)}",
        "# TODO: Copy original model architecture and replace matched ops",
        "# with AITER equivalents listed in the imports above.",
        "",
        "",
        "class ModelNew(nn.Module):",
        '    """Optimized model with AITER operator replacements."""',
        "",
        "    def __init__(self, *args, **kwargs):",
        "        super().__init__()",
        "        # TODO: Initialize with same architecture as Model",
        "        raise NotImplementedError('Copy architecture from original model')",
        "",
        "    def forward(self, *args, **kwargs):",
        "        # TODO: Replace target ops with AITER calls",
        "        raise NotImplementedError('Replace ops with AITER equivalents')",
        "",
    ]

    with open(output_path, "w") as f:
        f.write("\n".join(lines))

    print(f"Generated: {output_path}")
    print(f"  {len(imports)} AITER imports, {len(replacements)} op replacements planned")
    return output_path


def generate_optimization_manifest(recommendations_path: str, fusion_path: Optional[str] = None,
                                   problem_results_dir: Optional[str] = None,
                                   output_path: Optional[str] = None) -> dict:
    """Generate optimization_manifest.json summarizing all optimizations."""
    with open(recommendations_path) as f:
        rec_data = json.load(f)

    fusions = []
    if fusion_path and os.path.isfile(fusion_path):
        with open(fusion_path) as f:
            fusions = json.load(f)

    results = []
    if problem_results_dir and os.path.isdir(problem_results_dir):
        for fname in os.listdir(problem_results_dir):
            if fname.endswith("_result.json"):
                with open(os.path.join(problem_results_dir, fname)) as f:
                    results.append(json.load(f))

    manifest = {
        "aiter_recommendations": rec_data.get("recommendations", []),
        "fusion_opportunities": fusions,
        "kernel_test_results": results,
        "vllm_env_flags": rec_data.get("vllm_env_flags", {}),
        "summary": {
            "aiter_matches": rec_data.get("matched_count", 0),
            "fusion_opportunities": len(fusions),
            "kernels_tested": len(results),
            "kernels_passed": sum(1 for r in results if r.get("accuracy") == "PASSED"),
        },
    }

    if output_path is None:
        output_path = os.path.join(os.path.dirname(recommendations_path), "..", "problems", "optimization_manifest.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Optimization manifest: {output_path}")
    s = manifest["summary"]
    print(f"  AITER matches: {s['aiter_matches']}")
    print(f"  Fusion opportunities: {s['fusion_opportunities']}")
    print(f"  Kernels tested: {s['kernels_tested']} ({s['kernels_passed']} passed)")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="ROCm-Agent integration")
    sub = parser.add_subparsers(dest="command")

    env_p = sub.add_parser("env", help="Generate AITER env script")
    env_p.add_argument("--recommendations", required=True)
    env_p.add_argument("--output")

    plugin_p = sub.add_parser("plugin", help="Generate vLLM CustomOp plugin")
    plugin_p.add_argument("--kernels", nargs="+", required=True)
    plugin_p.add_argument("--output-dir")

    model_p = sub.add_parser("model", help="Generate model_new.py")
    model_p.add_argument("--recommendations", required=True)
    model_p.add_argument("--original-model", required=True)
    model_p.add_argument("--output")

    manifest_p = sub.add_parser("manifest", help="Generate optimization manifest")
    manifest_p.add_argument("--recommendations", required=True)
    manifest_p.add_argument("--fusions")
    manifest_p.add_argument("--results-dir")
    manifest_p.add_argument("--output")

    args = parser.parse_args()

    if args.command == "env":
        generate_aiter_env_script(args.recommendations, args.output)
    elif args.command == "plugin":
        generate_vllm_plugin(args.kernels, args.output_dir)
    elif args.command == "model":
        generate_pytorch_model_new(args.recommendations, args.original_model, args.output)
    elif args.command == "manifest":
        generate_optimization_manifest(args.recommendations, args.fusions, args.results_dir, args.output)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
