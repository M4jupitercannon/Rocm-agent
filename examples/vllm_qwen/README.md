# Example: Full vLLM Pipeline for Qwen3-8B

This example demonstrates the complete ROCm-Agent pipeline for optimizing a vLLM-served model:

1. **Analyze**: env setup, baseline benchmark, trace collection, roofline analysis
2. **Optimize**: AITER matching, fusion detection, Triton kernels, integration

## Prerequisites

- AMD GPU (MI300X/MI325X/MI355X)
- ROCm 6.x+ installed
- Docker (recommended) or vLLM installed locally
- `Qwen/Qwen3-8B` accessible (or replace with another model)

## Run

```bash
# Full pipeline (takes 10-30 minutes)
bash run_example.sh

# Or step by step:
bash run_example.sh --analyze-only   # Just analysis
bash run_example.sh --optimize-only  # Just optimization (after analysis)
```

## Expected Output

```
<output_dir>/
├── env_info.json
├── profile/
│   ├── baseline_benchmark.json
│   ├── traces/
│   ├── bottlenecks.json
│   ├── analysis_summary.json
│   ├── aiter_recommendations.json
│   └── fusion_opportunities.json
├── problems/
│   ├── fused_swiglu.py
│   └── optimization_manifest.json
└── optimized/
    └── aiter_env.sh
```

## Apply Optimizations

```bash
# Quick path: AITER env vars
source <output_dir>/optimized/aiter_env.sh
vllm serve Qwen/Qwen3-8B --dtype auto

# Check bottlenecks.json for detailed per-op recommendations
```
