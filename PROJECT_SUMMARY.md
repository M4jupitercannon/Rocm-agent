# ROCm-Agent — Implementation Summary

## Todo List (All Completed)

| # | ID | Task | Status |
|---|-----|------|--------|
| 1 | scaffold | Create project scaffold: README.md, pyproject.toml, requirements.txt, directory structure | Completed |
| 2 | platform-specs | Create utils/gpu_info.py and analyzer/platform_specs.py with AMD GPU detection and peak specs | Completed |
| 3 | aiter-catalog | Create aiter_catalog/operator_map.json and templates/ with AITER operator mappings and integration snippets | Completed |
| 4 | analyzer-skill | Write analyzer/SKILL.md combining model-analyzer.md phases 0-4 with CUDA-Agent analysis patterns | Completed |
| 5 | analyzer-scripts | Implement analyzer/ Python scripts: env_setup.py, baseline_runner.py, profiler.py, trace_analyzer.py, bottleneck_ranker.py | Completed |
| 6 | optimizer-skill | Write optimizer/SKILL.md combining CUDA-Agent optimization loop with AITER-first strategy and fusion detection | Completed |
| 7 | optimizer-scripts | Implement optimizer/ Python scripts: aiter_matcher.py, fusion_analyzer.py, triton_optimizer.py, kernel_tester.py, integrator.py | Completed |
| 8 | agent-workdir | Create agent_workdir/ with ROCm-adapted SKILL.md, model templates, and Triton kernel examples | Completed |
| 9 | utils | Implement utils/: compile.py (Triton JIT), verification.py, profiling.py (adapted from CUDA-Agent) | Completed |
| 10 | cli-scripts | Create scripts/analyze.sh, optimize.sh, run_pipeline.sh as CLI entry points | Completed |
| 11 | examples | Create examples/rmsnorm/ and examples/vllm_qwen/ with working end-to-end demonstrations | Completed |
| 12 | code-review-r1 | Code review round 1: bug fixes across 13 issues (3 critical, 3 high, 7 medium) | Completed |
| 13 | pipeline-test | Pipeline test on Qwen2.5-7B-Instruct and Qwen3-8B — fixed AITER API mismatches, profiler integration | Completed |
| 14 | code-review-r2 | Code review round 2: 21 issues (3 critical, 6 high, 7 medium, 5 low) | Completed |

---

## Code Review Fixes — Round 1 (13 issues)

| # | Severity | File(s) | Fix |
|---|----------|---------|-----|
| 1 | Critical | `analyzer/env_setup.py` | Fixed GPU selection logic in Docker path — variable reuse (`_`) caused `free > total` comparison (always false), now uses `bf` to track best free memory |
| 2 | Critical | `aiter_catalog/templates/fused_moe_aiter.py` | Added missing `get_inputs()` and `get_init_inputs()` for kernel tester compatibility |
| 3 | Critical | `aiter_catalog/templates/layernorm_aiter.py` | Added `Model`/`ModelNew` pair and input generators to match standard template pattern |
| 4 | High | `analyzer/`, `optimizer/`, `utils/`, `aiter_catalog/` | Added `__init__.py` to all package directories for proper Python package imports |
| 5 | High | `pyproject.toml` | Added `accelerate` to dependencies (was in requirements.txt but missing from pyproject.toml) |
| 6 | High | `bottleneck_ranker.py`, `profiling.py`, shell scripts | Added `sys.path` setup for cross-package imports; added `PYTHONPATH` export to all shell scripts |
| 7 | Medium | `optimizer/aiter_matcher.py` | Replaced hardcoded `operators["RMSNorm"]` dict access with data-driven fallback map that checks key existence |
| 8 | Medium | `analyzer/platform_specs.py` | Added `warnings.warn()` when silently falling back to MI300X platform specs |
| 9 | Medium | `analyzer/baseline_runner.py`, `analyzer/profiler.py` | Replaced `shell=True` f-string commands with list-based `subprocess.Popen`/`run` to prevent shell injection |
| 10 | Medium | `analyzer/baseline_runner.py`, `analyzer/profiler.py` | Replaced `pkill` pattern matching with proper `serve_proc.terminate()`/`.wait()`/`.kill()` lifecycle including early-return cleanup |
| 11 | Medium | `utils/verification.py` | Removed redundant manual `abs_err <= atol or rel_err <= rtol` check; now relies solely on `torch.testing.assert_close` |
| 12 | Medium | `optimizer/triton_optimizer.py` | Replaced hardcoded `tl.float16` in Triton `tl.store` with `out_ptr.dtype.element_ty` to preserve input dtype (bf16/fp16) |
| 13 | Medium | `optimizer/integrator.py` | Plugin now adds `sys.path` setup, copies kernel files into plugin directory, and separates class definitions from `register_oot()` calls |

---

## Pipeline Test Fixes (Qwen2.5-7B-Instruct + Qwen3-8B)

| # | File(s) | Fix |
|---|---------|-----|
| 1 | `operator_map.json`, all AITER templates, `SKILL.md`, examples | Fixed AITER API mismatches: `rmsnorm2d` → `rmsnorm2d_fwd`, `fused_moe` → `fmoe_g1u1`, `aiter.ops.pos_encoding.rope_fwd` → `aiter.rope_fwd`, `aiter.ops.gemm.*` → `aiter.gemm_*`, `fused_qk_norm_rope_cache_quant` → `fused_qk_rope_concat_and_cache_mla` |
| 2 | `agent_workdir/model_new.py`, `examples/rmsnorm/problem_rmsnorm.py` | Updated AITER API calls to match corrected names |
| 3 | All AITER templates + examples | Fixed `rmsnorm2d_fwd` call signature: was `(out, x, weight, eps)` 4-arg, actual is `(x, weight, eps)` 3-arg (modifies in-place + returns result) |
| 4 | All AITER templates + examples | Added GPU architecture check (`gfx94*/gfx95*`) for AITER availability — CK kernels only compile on CDNA, not RDNA |
| 5 | `kernel_tester.py`, `gemm_benchmarker.py` | Added `cuda.Event` timing fallback when `torch.profiler` doesn't capture GPU events (ROCm/HIP) |
| 6 | `analyzer/bottleneck_ranker.py` | Added `silu_and_mul`/`gelu_and_mul` → `aiter_available` classification (was `fusion_candidate`) |

---

## Code Review Fixes — Round 2 (21 issues)

| # | Severity | File(s) | Fix |
|---|----------|---------|-----|
| 1 | Critical | `optimizer/fusion_analyzer.py` | Fixed stale `aiter.fused_qk_norm_rope_cache_quant` → `aiter.fused_qk_rope_concat_and_cache_mla` in QKNormRoPECache pattern |
| 2 | Critical | `aiter_catalog/operator_map.json` | Changed LayerNorm API from `aiter.layer_norm` to `aiter.layernorm2d_fwd` (CK-optimized path) |
| 3 | Critical | `utils/verification.py` | Fixed duplicate `(AssertionError, AssertionError)` → `(AssertionError, RuntimeError)` |
| 4 | High | `fusion_analyzer.py`, `operator_map.json` | Added `aiter.silu_and_mul` / `aiter.gelu_and_mul` as AITER-first paths for SwiGLU/GeGLU (was Triton-only) |
| 5 | High | `kernel_tester.py`, `gemm_benchmarker.py` | Fixed `device_type.name == "CUDA"` to also accept `"HIP"` and `"PrivateUse1"` for ROCm |
| 6 | High | `flash_attention_aiter.py` | Added `AITER_AVAILABLE` guard in `ModelNew.__init__` — raises RuntimeError if AITER not installed |
| 7 | High | `optimizer/aiter_matcher.py` | Added `FileNotFoundError` handling in `load_catalog()` with graceful fallback to empty catalog |
| 8 | High | `analyzer/bottleneck_ranker.py` | Wrapped CSV float parsing in try/except for malformed values (empty strings, "N/A") |
| 9 | High | `optimizer/gemm_benchmarker.py` | Fixed threshold comparison to use `speedup_vs_best_baseline` (min of rocBLAS and torch.compile) instead of rocBLAS-only; also fixed HIP device_type |
| 10 | Medium | `analyzer/trace_analyzer.py` | Removed incorrect fallback that returned parent directory when TraceLens subdir was missing |
| 11 | Medium | `optimizer/fusion_analyzer.py` | Added `min_total_pct` filter (5%) to QKVProjection pattern; prevents false positives from any 3 GEMMs |
| 12 | Medium | `optimizer/triton_optimizer.py` | Capped `BLOCK_N` at 4096 via `min(next_power_of_2(N), 4096)` to prevent shared memory overflow on large hidden dims |
| 13 | Medium | `agent_workdir/model_new.py` | Added `Model` class so file is self-contained for `kernel_tester.py` (expects Model + ModelNew in one file) |
| 14 | Medium | `agent_workdir/SKILL.md` | Fixed stale LayerNorm API docs: `aiter.layer_norm` → `aiter.layernorm2d_fwd` |
| 15 | Medium | `scripts/analyze.sh` | Added automatic `model_shapes.json` generation from HuggingFace `AutoConfig` at end of analysis |
| 16 | Medium | `utils/verification.py`, `kernel_tester.py` | Unified `block_torch_functional` error message to `"is not allowed in ModelNew"` (was `"is blocked"` in verification.py) |
| 17 | Low | `bottleneck_ranker.py`, `aiter_matcher.py`, `fusion_analyzer.py` | Added `encoding="utf-8"` to all `open()` calls for cross-locale compatibility |
| 18 | Low | `utils/gpu_info.py` | Added `warnings.warn()` in `pick_best_gpu()` when no GPUs detected (was silent default to 0) |
| 19 | Low | `aiter_catalog/templates/rmsnorm_aiter.py` | Standardized `get_inputs()` shape from `(1,64,4096)` to `(1,128,4096)` to match other templates |
| 20 | Low | `scripts/run_pipeline.sh` | Replaced unquoted `$SKIP_ENV` with bash array to prevent word-splitting issues |
| 21 | Low | `scripts/optimize.sh` | Replaced unquoted `$FUSIONS_ARG`/`$SHAPES_ARG`/`$RESULTS_ARG` with bash arrays for safe argument passing |

---

## File Summary (44 files)

### Scaffold (3 files)

| File | Description |
|------|-------------|
| `README.md` | Project overview, architecture diagram, quick start, supported hardware table |
| `pyproject.toml` | Python build config with setuptools, optional vllm/dev dependencies. Includes `accelerate` in core deps. |
| `requirements.txt` | Core deps: torch, transformers, triton, accelerate |

### analyzer/ — Tool 1: Profiling + Bottleneck Analysis (8 files)

| File | Lines | Description |
|------|-------|-------------|
| `__init__.py` | 0 | Package init |
| `SKILL.md` | ~150 | Agent instructions: Phases 0-3 (env setup, baseline, profiling, roofline analysis). Covers vLLM and general PyTorch modes. Critical rules for trace collection (enforce-eager, record_shapes). Platform specs table. |
| `env_setup.py` | ~195 | Phase 0: Docker `rocm/vllm-dev` container creation with GPU passthrough, or venv fallback. AITER installation. Saves `env_info.json`. Fixed GPU selection logic in Docker path. |
| `baseline_runner.py` | ~142 | Phase 1: `vllm serve` + `vllm bench serve` for vLLM models, or `torch.profiler` timing for general PyTorch. Saves `baseline_benchmark.json`. Uses list-based subprocess with proper process lifecycle management. |
| `profiler.py` | ~165 | Phase 2: Trace collection with `--enforce-eager` + `--profiler-config` (record_shapes). Handles `/start_profile` and `/stop_profile` API calls. Uses list-based subprocess with proper cleanup. Also supports direct PyTorch profiling. |
| `trace_analyzer.py` | ~134 | Phase 3a: TraceLens integration — auto-discovers or clones from GitHub. Calls `analyze_kernels.py` or runs standalone analysis. Produces per-phase CSVs. Fixed fallback path that incorrectly returned parent directory. |
| `bottleneck_ranker.py` | ~210 | Phase 3b: Reads TraceLens CSVs, computes roofline efficiency per op, tags optimization strategy (`aiter_available`, `fusion_candidate`, `triton_custom`, `skip`). Generates `bottlenecks.json`. Safe CSV float parsing with try/except. UTF-8 encoding on all file I/O. |
| `platform_specs.py` | ~125 | MI300X/MI325X/MI355X peak specs (mem BW, BF16/FP8 TFLOPS, wave size, CU count). Auto-detect via `rocm-smi` with warning on fallback. Ridge point and roofline efficiency calculation. |

### optimizer/ — Tool 2: AITER + Triton Optimization (8 files)

| File | Lines | Description |
|------|-------|-------------|
| `__init__.py` | 0 | Package init |
| `SKILL.md` | ~206 | Agent instructions: AITER-first strategy, decision tree (AITER → fusion → Triton), optimization loop (implement → test → benchmark → iterate), Triton kernel guidelines for AMD (wave64, autotune configs), integration paths (vLLM CustomOp, AITER env vars, PyTorch model_new.py). |
| `aiter_matcher.py` | ~138 | Reads `bottlenecks.json` + `operator_map.json`, matches ops to AITER functions by trace name patterns. Safe fallback matching with key existence checks. FileNotFoundError handling on catalog load. UTF-8 encoding. Generates `aiter_recommendations.json` with vLLM env flags. |
| `fusion_analyzer.py` | ~167 | Detects fusion patterns: ResidualNorm, QKNormRoPECache, SwiGLU (AITER `silu_and_mul`), GeGLU (AITER `gelu_and_mul`), QKVProjection (with `min_total_pct` filter), MLPBlock, SoftmaxTopK, ResidualRMSNormQuant. Checks AITER fused variants first, then Triton. Generates `fusion_opportunities.json`. |
| `triton_optimizer.py` | ~520 | Generates Triton `@triton.jit` problem files for targets without AITER match. Templates for SwiGLU, GeGLU, RMSNorm, fused QKV projection. Uses `@triton.autotune` with AMD-appropriate configs (BLOCK_SIZE 64-2048, wave64). Dtype-preserving output via `out_ptr.dtype.element_ty`. BLOCK_N capped at 4096. |
| `kernel_tester.py` | ~314 | Correctness: `torch.testing.assert_close` (atol=1e-2, rtol=1e-2) across 5 random inputs with `block_torch_functional`. Benchmark: 3-way (baseline/torch.compile/optimized) using CUDA/HIP/PrivateUse1 device time. Outputs `RESULT_JSON`. |
| `gemm_benchmarker.py` | ~229 | GEMM benchmarking: rocBLAS vs torch.compile vs AITER for each under-optimized shape. Uses `speedup_vs_best_baseline` (min of rocBLAS/compile) with 3% threshold. HIP-compatible device time profiling. |
| `integrator.py` | ~264 | Two integration paths: (1) vLLM — `aiter_env.sh` + `CustomOp.register_oot()` plugin with kernel file copying and `sys.path` setup, (2) General PyTorch — `model_new.py` with AITER imports. Also generates `optimization_manifest.json`. |

### aiter_catalog/ — AITER Operator Knowledge Base (8 files)

| File | Lines | Description |
|------|-------|-------------|
| `__init__.py` | 0 | Package init |
| `operator_map.json` | ~237 | 15 operators (RMSNorm via `rmsnorm2d_fwd`, LayerNorm via `layernorm2d_fwd`, FlashAttention, FMHA_v3, FusedMoE via `fmoe_g1u1`, RoPE via `rope_fwd`, GEMM A16W16/A8W8/A4W4, etc.) with AITER function, import path, vLLM flag, supported dtypes, expected speedup, trace name patterns. 9 fusion patterns including SwiGLU/GeGLU with AITER `silu_and_mul`/`gelu_and_mul`. |
| `templates/rmsnorm_aiter.py` | ~62 | Drop-in RMSNorm replacement using `aiter.rmsnorm2d_fwd`. Includes Model/ModelNew pair with standardized `(1,128,4096)` inputs. |
| `templates/layernorm_aiter.py` | ~85 | LayerNorm + fused Residual+LayerNorm (`layernorm2d_fwd_with_add`). Includes Model/ModelNew pair. |
| `templates/flash_attention_aiter.py` | ~87 | Flash Attention via `aiter.flash_attn_func`. Model/ModelNew pair with AITER_AVAILABLE guard in ModelNew.__init__. |
| `templates/rope_aiter.py` | ~55 | RoPE via `aiter.rope_fwd`. |
| `templates/fused_moe_aiter.py` | ~70 | Fused MoE via `aiter.fmoe_g1u1` — replaces sequential expert routing + GEMM. |
| `templates/gemm_aiter.py` | ~45 | GEMM A16W16 via `aiter.gemm_a16w16`. Note: rocBLAS often already near-optimal. |

### agent_workdir/ — CUDA-Agent Style Workspace Template (4 files)

| File | Lines | Description |
|------|-------|-------------|
| `SKILL.md` | ~130 | ROCm-adapted agent instructions. AITER-first rule with corrected API names (`rmsnorm2d_fwd`, `layernorm2d_fwd`, `fmoe_g1u1`, `rope_fwd`). Triton kernel rules (wave64, autotune, FP32 accumulation), forbidden/allowed ops in ModelNew, success criteria. |
| `model.py` | ~32 | Template: original PyTorch model (RMSNorm example) with `get_inputs()` + `get_init_inputs()`. |
| `model_new.py` | ~100 | Template: self-contained with both `Model` (baseline) and `ModelNew` (AITER-first, Triton fallback) plus input generators. Compatible with `kernel_tester.py`. |
| `kernels/fused_swiglu.py` | ~55 | Example fused SwiGLU Triton kernel with `@triton.autotune` (6 configs), self-test, and benchmark. |

### utils/ — Shared Utilities (5 files)

| File | Lines | Description |
|------|-------|-------------|
| `__init__.py` | 0 | Package init |
| `gpu_info.py` | ~135 | AMD GPU detection via `rocminfo`, `rocm-smi`, `/sys/class/kfd`. ROCm version, GPU arch, memory info, best GPU selection with warning on empty GPU list. Comprehensive `collect_env_info()`. |
| `compile.py` | ~75 | Triton cache management (clear/get cache dir), kernel precompilation, HIP extension builder (fallback for hand-written HIP C++). |
| `verification.py` | ~185 | Output correctness verification for Model/ModelNew pattern. Multi-trial `verify_correctness()` using `torch.testing.assert_close`. `block_torch_functional()` with unified error message matching `kernel_tester.py`. Catches `(AssertionError, RuntimeError)`. Direct `compare_outputs()` for tensor lists. |
| `profiling.py` | ~112 | `benchmark_model()` (single model timing), `compare_models()` (Model vs ModelNew speedup), `profile_with_torch()` (trace export), `full_comparison()` (correctness + benchmark). Includes `sys.path` setup for cross-package imports. |

### scripts/ — CLI Entry Points (3 files)

| File | Lines | Description |
|------|-------|-------------|
| `analyze.sh` | ~130 | Runs Phases 0-3 sequentially. Sets `PYTHONPATH` for cross-package imports. Auto-generates `model_shapes.json` from HuggingFace `AutoConfig`. Options: `--model`, `--output`, `--mode`, `--port`, `--skip-env/baseline/profile`. |
| `optimize.sh` | ~140 | Runs AITER matching → GEMM benchmarking → fusion detection → Triton generation → testing → integration. Uses bash arrays for safe argument passing. Options: `--project`, `--skip-aiter/fusion/triton`, `--test-only`. |
| `run_pipeline.sh` | ~69 | Full pipeline: calls `analyze.sh` then `optimize.sh`. Uses bash arrays for safe argument passing. Prints final instructions for applying AITER env vars. |

### examples/ — Working Demonstrations (6 files)

| File | Lines | Description |
|------|-------|-------------|
| `rmsnorm/README.md` | ~25 | Quick guide for the RMSNorm single-op optimization example. Uses corrected `aiter.rmsnorm2d_fwd` API. |
| `rmsnorm/problem_rmsnorm.py` | ~95 | Complete Model + ModelNew (AITER-first, Triton fallback) with self-test and benchmark. |
| `rmsnorm/run_example.sh` | ~15 | One-command test script. |
| `vllm_qwen/README.md` | ~40 | Full vLLM pipeline guide for Qwen3-8B. Prerequisites, expected output structure, how to apply. |
| `vllm_qwen/run_example.sh` | ~50 | Runs full analyze + optimize pipeline with `--analyze-only` / `--optimize-only` options. |
| `vllm_qwen/sample_bottlenecks.json` | ~70 | Realistic sample bottlenecks for testing optimizer without running actual profiling. |
