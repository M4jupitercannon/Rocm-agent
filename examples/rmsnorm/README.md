# Example: RMSNorm Optimization

This example demonstrates the ROCm-Agent workflow for optimizing a single operation (RMSNorm) using three paths:

1. **AITER path** — use `aiter.rmsnorm2d_fwd` (fastest if available)
2. **Triton path** — custom `@triton.jit` kernel
3. **Baseline** — standard PyTorch RMSNorm

## Run

```bash
cd examples/rmsnorm

# Test correctness
python problem_rmsnorm.py

# Or use the kernel tester
python -m optimizer.kernel_tester problem_rmsnorm.py
```

## Files

- `problem_rmsnorm.py` — Model (PyTorch) + ModelNew (AITER/Triton) with inputs
- `run_example.sh` — One-command test script
