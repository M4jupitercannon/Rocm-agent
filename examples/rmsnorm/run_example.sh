#!/bin/bash
# Run the RMSNorm optimization example
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

echo "=== RMSNorm Optimization Example ==="
echo ""

echo "--- Self-test ---"
cd "$SCRIPT_DIR"
python3 problem_rmsnorm.py

echo ""
echo "--- Kernel Tester ---"
cd "$PROJECT_ROOT"
python3 -m optimizer.kernel_tester "$SCRIPT_DIR/problem_rmsnorm.py"
