#!/bin/bash
# Full vLLM pipeline example for Qwen3-8B
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

MODEL="${MODEL:-Qwen/Qwen3-8B}"
OUTPUT="${OUTPUT:-/tmp/rocm_agent_qwen}"
PORT="${PORT:-8192}"

usage() {
    echo "Usage: $0 [options]"
    echo ""
    echo "Options:"
    echo "  --analyze-only   Only run analysis"
    echo "  --optimize-only  Only run optimization (requires prior analysis)"
    echo "  --model NAME     Model name (default: $MODEL)"
    echo "  --output DIR     Output directory (default: $OUTPUT)"
    exit 1
}

ANALYZE=true OPTIMIZE=true

while [[ $# -gt 0 ]]; do
    case $1 in
        --analyze-only)  OPTIMIZE=false; shift ;;
        --optimize-only) ANALYZE=false; shift ;;
        --model)         MODEL="$2"; shift 2 ;;
        --output)        OUTPUT="$2"; shift 2 ;;
        -h|--help)       usage ;;
        *)               echo "Unknown: $1"; usage ;;
    esac
done

echo "============================================================"
echo "ROCm-Agent: vLLM Pipeline Example"
echo "  Model:  $MODEL"
echo "  Output: $OUTPUT"
echo "============================================================"

if [[ "$ANALYZE" == "true" ]]; then
    echo ""
    echo ">>> Running Analyzer..."
    bash "$PROJECT_ROOT/scripts/analyze.sh" \
        --model "$MODEL" --output "$OUTPUT" \
        --mode vllm --port "$PORT" \
        --num-prompts 50 --trace-prompts 20
fi

if [[ "$OPTIMIZE" == "true" ]]; then
    if [[ ! -f "$OUTPUT/profile/bottlenecks.json" ]]; then
        echo "ERROR: bottlenecks.json not found. Run analysis first."
        exit 1
    fi

    echo ""
    echo ">>> Running Optimizer..."
    bash "$PROJECT_ROOT/scripts/optimize.sh" --project "$OUTPUT"
fi

echo ""
echo "============================================================"
echo "Done!"
if [[ -f "$OUTPUT/optimized/aiter_env.sh" ]]; then
    echo ""
    echo "To apply AITER optimizations:"
    echo "  source $OUTPUT/optimized/aiter_env.sh"
    echo "  vllm serve $MODEL --dtype auto"
fi
echo "============================================================"
