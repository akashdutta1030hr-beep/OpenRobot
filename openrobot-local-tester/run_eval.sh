#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════
# Standalone Local Testing System Runner
# ═══════════════════════════════════════════════════════════

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Verify arguments
if [ $# -lt 1 ]; then
    echo "Usage: $0 /path/to/your/model_dir"
    exit 1
fi

MODEL_DIR="$1"

# 1. Structural Pre-check
echo "Step 1: Running structural format verification..."
python3 "${SCRIPT_DIR}/check_model.py" --model "${MODEL_DIR}"

echo ""

# 2. Comprehensive Trajectory Scoring Evaluation
echo "Step 2: Starting trajectory error and action MSE testing..."
python3 "${SCRIPT_DIR}/evaluate_model.py" --model "${MODEL_DIR}"
