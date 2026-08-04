#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/mnt/nvme1/Jungmin"
WGSM_DIR="$PROJECT_ROOT/WGSM"
RUN_NAME="${1:-minival50_prompt_budget_curve_v2_corrected}"
BUDGETS="${2:-128,256,512,1024,4096}"
OUTPUT_ROOT="$WGSM_DIR/SAM evaluation/minival_proposal_protocol/$RUN_NAME"

cd "$PROJECT_ROOT"

echo "[preflight] Compiling corrected allocation and generation modules"
python3 -m py_compile \
  WGSM/budget_controller.py \
  WGSM/evaluate_budget_controller_with_sam.py \
  WGSM/generate_minival_guided_amg_proposals.py

echo "[preflight] Verifying the failed 230x352 / B4096 allocation contract"
python3 - <<'PY'
import sys
from dataclasses import replace

sys.path.insert(0, "/mnt/nvme1/Jungmin/WGSM")
sys.path.insert(0, "/mnt/nvme1/Jungmin")

from config import BudgetConfig, QualityDiversityConfig, UniformBranchConfig
from budget_controller import BudgetController
from evaluate_budget_controller_with_sam import (
    build_dense_grid_queries,
    get_variants,
)

shape = (230, 352)
budget = 4096

dense = build_dense_grid_queries(shape, budget)
assert len(dense) == budget
assert len({(round(q.x, 7), round(q.y, 7)) for q in dense}) == budget

uniform_variant = next(v for v in get_variants() if v.name == "UniformOnly-128")
uniform_variant = replace(uniform_variant, total_budget=budget)
controller = BudgetController(
    BudgetConfig(total_budget=budget, uniform_fraction=uniform_variant.uniform_fraction),
    QualityDiversityConfig(),
    UniformBranchConfig(),
)
uniform, diagnostic = controller.allocate([], shape)
assert len(uniform) == budget
assert diagnostic.final_shortfall == 0
assert len({(round(q.x, 7), round(q.y, 7)) for q in uniform}) == budget
assert all(0 <= q.x < shape[1] and 0 <= q.y < shape[0] for q in uniform)

print(
    "PASS:",
    "dense=4096, uniform=4096,",
    f"exact_fallback={diagnostic.exact_budget_fallback_count}",
)
PY

echo "[run] Starting a clean corrected curve: $RUN_NAME"
echo "[run] Budgets: $BUDGETS"
bash "$WGSM_DIR/run_minival50_prompt_budget_curve.sh" "$RUN_NAME" "$BUDGETS"

if [[ ! -f "$OUTPUT_ROOT/BUDGET_CURVE_COMPLETE.json" ]]; then
  echo "[ERROR] Corrected curve finished without its completion marker." >&2
  exit 1
fi

echo "[PASS] Corrected prompt-budget curve is complete:"
echo "$OUTPUT_ROOT/BUDGET_CURVE_COMPLETE.json"
