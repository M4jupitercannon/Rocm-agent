#!/bin/bash
# ROCm-Agent: Run the full analysis pipeline (Phases 0-3)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}"

usage() {
    echo "Usage: $0 --model <model_name> --output <output_dir> [options]"
    echo ""
    echo "Options:"
    echo "  --model          HuggingFace model name (e.g., Qwen/Qwen3-8B)"
    echo "  --output         Output directory"
    echo "  --mode           vllm or pytorch (default: vllm)"
    echo "  --port           Base port for vLLM serve (default: 8192)"
    echo "  --num-prompts    Number of prompts for benchmark (default: 100)"
    echo "  --trace-prompts  Number of prompts during trace (default: 30)"
    echo "  --skip-env       Skip environment setup"
    echo "  --skip-baseline  Skip baseline benchmark"
    echo "  --skip-profile   Skip profiling"
    exit 1
}

MODEL="" OUTPUT="" MODE="vllm" PORT=8192
NUM_PROMPTS=100 TRACE_PROMPTS=30
SKIP_ENV=false SKIP_BASELINE=false SKIP_PROFILE=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --model)       MODEL="$2"; shift 2 ;;
        --output)      OUTPUT="$2"; shift 2 ;;
        --mode)        MODE="$2"; shift 2 ;;
        --port)        PORT="$2"; shift 2 ;;
        --num-prompts) NUM_PROMPTS="$2"; shift 2 ;;
        --trace-prompts) TRACE_PROMPTS="$2"; shift 2 ;;
        --skip-env)    SKIP_ENV=true; shift ;;
        --skip-baseline) SKIP_BASELINE=true; shift ;;
        --skip-profile)  SKIP_PROFILE=true; shift ;;
        -h|--help)     usage ;;
        *)             echo "Unknown option: $1"; usage ;;
    esac
done

[[ -z "$MODEL" || -z "$OUTPUT" ]] && usage

OUTPUT="$(realpath "$OUTPUT")"
mkdir -p "$OUTPUT/profile"

echo "=========================================="
echo "ROCm-Agent Analyzer"
echo "  Model:  $MODEL"
echo "  Output: $OUTPUT"
echo "  Mode:   $MODE"
echo "=========================================="

# Phase 0: Environment Setup
if [[ "$SKIP_ENV" == "false" ]]; then
    echo ""
    echo ">>> Phase 0: Environment Setup"
    python3 "$SCRIPT_DIR/analyzer/env_setup.py" --output-dir "$OUTPUT"
fi

# Phase 1: Baseline Run
if [[ "$SKIP_BASELINE" == "false" ]]; then
    echo ""
    echo ">>> Phase 1: Baseline Benchmark"
    python3 "$SCRIPT_DIR/analyzer/baseline_runner.py" \
        --model "$MODEL" --output-dir "$OUTPUT" --mode "$MODE" \
        --port "$PORT" --num-prompts "$NUM_PROMPTS"
fi

# Phase 2: Profiling
if [[ "$SKIP_PROFILE" == "false" ]]; then
    echo ""
    echo ">>> Phase 2: Trace Collection"
    TRACE_PORT=$((PORT + 1))
    python3 "$SCRIPT_DIR/analyzer/profiler.py" \
        --model "$MODEL" --output-dir "$OUTPUT" --mode "$MODE" \
        --port "$TRACE_PORT" --num-prompts "$TRACE_PROMPTS"
fi

# Phase 3: Analysis
echo ""
echo ">>> Phase 3: Trace Analysis + Bottleneck Ranking"
if [[ -d "$OUTPUT/profile/traces" ]]; then
    python3 "$SCRIPT_DIR/analyzer/trace_analyzer.py" \
        --traces-dir "$OUTPUT/profile/traces" --output-dir "$OUTPUT/profile"

    python3 "$SCRIPT_DIR/analyzer/bottleneck_ranker.py" \
        --profile-dir "$OUTPUT/profile" \
        --catalog "$SCRIPT_DIR/aiter_catalog/operator_map.json"
else
    echo "WARNING: No traces directory found. Skipping analysis."
fi

# Generate model_shapes.json from HuggingFace config if possible
if [[ ! -f "$OUTPUT/model_shapes.json" ]]; then
    echo ""
    echo ">>> Generating model_shapes.json from HuggingFace config..."
    python3 -c "
import json, sys
try:
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained('$MODEL', trust_remote_code=True)
    shapes = {
        'hidden_size': getattr(cfg, 'hidden_size', 4096),
        'intermediate_size': getattr(cfg, 'intermediate_size', 11008),
        'num_attention_heads': getattr(cfg, 'num_attention_heads', 32),
        'num_key_value_heads': getattr(cfg, 'num_key_value_heads', getattr(cfg, 'num_attention_heads', 32)),
        'head_dim': getattr(cfg, 'head_dim', getattr(cfg, 'hidden_size', 4096) // getattr(cfg, 'num_attention_heads', 32)),
        'num_hidden_layers': getattr(cfg, 'num_hidden_layers', 32),
        'vocab_size': getattr(cfg, 'vocab_size', 32000),
        'max_position_embeddings': getattr(cfg, 'max_position_embeddings', 4096),
        'model_type': getattr(cfg, 'model_type', 'unknown'),
    }
    if hasattr(cfg, 'num_local_experts'):
        shapes['num_experts'] = cfg.num_local_experts
        shapes['num_experts_per_tok'] = getattr(cfg, 'num_experts_per_tok', 2)
    with open('$OUTPUT/model_shapes.json', 'w') as f:
        json.dump(shapes, f, indent=2)
    print(f'  Saved model_shapes.json: {json.dumps(shapes)}')
except Exception as e:
    print(f'  WARNING: Could not generate model_shapes.json: {e}', file=sys.stderr)
" 2>&1 || true
fi

echo ""
echo "=========================================="
echo "Analysis complete. Artifacts in: $OUTPUT/profile/"
echo "  - bottlenecks.json"
echo "  - analysis_summary.json"
echo "  - model_shapes.json"
echo "=========================================="
