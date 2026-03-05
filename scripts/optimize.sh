#!/bin/bash
# ROCm-Agent: Run the optimization pipeline
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}"

usage() {
    echo "Usage: $0 --project <project_dir> [options]"
    echo ""
    echo "Options:"
    echo "  --project         Project directory (from analyze.sh output)"
    echo "  --skip-aiter      Skip AITER matching"
    echo "  --skip-fusion     Skip fusion detection"
    echo "  --skip-triton     Skip Triton kernel generation"
    echo "  --test-only       Only run tests, don't generate integration"
    exit 1
}

PROJECT="" SKIP_AITER=false SKIP_FUSION=false SKIP_TRITON=false TEST_ONLY=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --project)     PROJECT="$2"; shift 2 ;;
        --skip-aiter)  SKIP_AITER=true; shift ;;
        --skip-fusion) SKIP_FUSION=true; shift ;;
        --skip-triton) SKIP_TRITON=true; shift ;;
        --test-only)   TEST_ONLY=true; shift ;;
        -h|--help)     usage ;;
        *)             echo "Unknown option: $1"; usage ;;
    esac
done

[[ -z "$PROJECT" ]] && usage

PROJECT="$(realpath "$PROJECT")"
PROFILE="$PROJECT/profile"
BOTTLENECKS="$PROFILE/bottlenecks.json"

if [[ ! -f "$BOTTLENECKS" ]]; then
    echo "ERROR: $BOTTLENECKS not found. Run analyze.sh first."
    exit 1
fi

echo "=========================================="
echo "ROCm-Agent Optimizer"
echo "  Project: $PROJECT"
echo "=========================================="

# Step 1: AITER Matching
if [[ "$SKIP_AITER" == "false" ]]; then
    echo ""
    echo ">>> Step 1: AITER Matching"
    python3 "$SCRIPT_DIR/optimizer/aiter_matcher.py" \
        --bottlenecks "$BOTTLENECKS" \
        --catalog "$SCRIPT_DIR/aiter_catalog/operator_map.json" \
        --output "$PROFILE/aiter_recommendations.json"
fi

# Step 1.5: GEMM Benchmarking (rocBLAS vs torch.compile vs AITER)
if [[ "$SKIP_AITER" == "false" ]] && [[ -f "$PROFILE/aiter_recommendations.json" ]]; then
    echo ""
    echo ">>> Step 1.5: GEMM Benchmarking"
    python3 "$SCRIPT_DIR/optimizer/gemm_benchmarker.py" \
        --recommendations "$PROFILE/aiter_recommendations.json" \
        --output "$PROFILE/gemm_benchmark_results.json" || true
fi

# Step 2: Fusion Detection
if [[ "$SKIP_FUSION" == "false" ]]; then
    echo ""
    echo ">>> Step 2: Fusion Detection"
    python3 "$SCRIPT_DIR/optimizer/fusion_analyzer.py" \
        --bottlenecks "$BOTTLENECKS" \
        --profile-dir "$PROFILE" \
        --output "$PROFILE/fusion_opportunities.json"
fi

# Step 3: Triton Kernel Generation
if [[ "$SKIP_TRITON" == "false" ]]; then
    echo ""
    echo ">>> Step 3: Triton Kernel Generation"
    TRITON_ARGS=(--bottlenecks "$BOTTLENECKS" --output-dir "$PROJECT/problems")
    [[ -f "$PROFILE/fusion_opportunities.json" ]] && TRITON_ARGS+=(--fusions "$PROFILE/fusion_opportunities.json")
    [[ -f "$PROFILE/model_shapes.json" ]] && TRITON_ARGS+=(--model-shapes "$PROFILE/model_shapes.json")

    python3 "$SCRIPT_DIR/optimizer/triton_optimizer.py" "${TRITON_ARGS[@]}"
fi

# Step 4: Test & Benchmark generated kernels
if [[ -d "$PROJECT/problems" ]]; then
    echo ""
    echo ">>> Step 4: Testing Kernels"
    for problem in "$PROJECT/problems"/*.py; do
        [[ -f "$problem" ]] || continue
        echo "  Testing: $(basename "$problem")"
        python3 "$SCRIPT_DIR/optimizer/kernel_tester.py" "$problem" \
            --output "$PROJECT/problems/$(basename "$problem" .py)_result.json" || true
    done
fi

# Step 5: Integration
if [[ "$TEST_ONLY" == "false" ]]; then
    echo ""
    echo ">>> Step 5: Integration"

    # AITER env script
    if [[ -f "$PROFILE/aiter_recommendations.json" ]]; then
        python3 "$SCRIPT_DIR/optimizer/integrator.py" env \
            --recommendations "$PROFILE/aiter_recommendations.json" \
            --output "$PROJECT/optimized/aiter_env.sh"
    fi

    # Optimization manifest
    if [[ -f "$PROFILE/aiter_recommendations.json" ]]; then
        MANIFEST_ARGS=(--recommendations "$PROFILE/aiter_recommendations.json")
        [[ -f "$PROFILE/fusion_opportunities.json" ]] && MANIFEST_ARGS+=(--fusions "$PROFILE/fusion_opportunities.json")
        [[ -d "$PROJECT/problems" ]] && MANIFEST_ARGS+=(--results-dir "$PROJECT/problems")
        MANIFEST_ARGS+=(--output "$PROJECT/problems/optimization_manifest.json")

        python3 "$SCRIPT_DIR/optimizer/integrator.py" manifest "${MANIFEST_ARGS[@]}"
    fi
fi

echo ""
echo "=========================================="
echo "Optimization complete."
echo "  Recommendations: $PROFILE/aiter_recommendations.json"
echo "  Fusions:         $PROFILE/fusion_opportunities.json"
echo "  Problems:        $PROJECT/problems/"
echo "  Integration:     $PROJECT/optimized/"
echo "=========================================="
