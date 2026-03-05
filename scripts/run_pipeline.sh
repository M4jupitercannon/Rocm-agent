#!/bin/bash
# ROCm-Agent: Full analyze + optimize pipeline
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$(cd "$SCRIPT_DIR/.." && pwd):${PYTHONPATH:-}"

usage() {
    echo "Usage: $0 --model <model_name> --output <output_dir> [options]"
    echo ""
    echo "Options:"
    echo "  --model          HuggingFace model name"
    echo "  --output         Output directory"
    echo "  --mode           vllm or pytorch (default: vllm)"
    echo "  --port           Base port for vLLM (default: 8192)"
    echo "  --skip-env       Skip environment setup"
    exit 1
}

MODEL="" OUTPUT="" MODE="vllm" PORT=8192 SKIP_ENV=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --model)    MODEL="$2"; shift 2 ;;
        --output)   OUTPUT="$2"; shift 2 ;;
        --mode)     MODE="$2"; shift 2 ;;
        --port)     PORT="$2"; shift 2 ;;
        --skip-env) SKIP_ENV="--skip-env"; shift ;;
        -h|--help)  usage ;;
        *)          echo "Unknown option: $1"; usage ;;
    esac
done

[[ -z "$MODEL" || -z "$OUTPUT" ]] && usage

echo "============================================================"
echo "ROCm-Agent Full Pipeline"
echo "  Model:  $MODEL"
echo "  Output: $OUTPUT"
echo "  Mode:   $MODE"
echo "============================================================"

# Phase 1: Analyze
echo ""
echo ">>> PHASE 1: ANALYSIS"
ANALYZE_ARGS=(--model "$MODEL" --output "$OUTPUT" --mode "$MODE" --port "$PORT")
[[ -n "$SKIP_ENV" ]] && ANALYZE_ARGS+=("$SKIP_ENV")
bash "$SCRIPT_DIR/analyze.sh" "${ANALYZE_ARGS[@]}"

# Phase 2: Optimize
echo ""
echo ">>> PHASE 2: OPTIMIZATION"
bash "$SCRIPT_DIR/optimize.sh" --project "$OUTPUT"

echo ""
echo "============================================================"
echo "Pipeline complete."
echo ""
echo "Key artifacts:"
echo "  Analysis:      $OUTPUT/profile/bottlenecks.json"
echo "  AITER config:  $OUTPUT/optimized/aiter_env.sh"
echo "  Manifest:      $OUTPUT/problems/optimization_manifest.json"
echo ""
echo "To apply AITER optimizations in vLLM:"
echo "  source $OUTPUT/optimized/aiter_env.sh"
echo "  vllm serve $MODEL ..."
echo "============================================================"
