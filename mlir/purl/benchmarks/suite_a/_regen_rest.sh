#!/usr/bin/env bash
# Regenerate noise_scaling + period_sweep + leakage_heating_ablation (main_table is run
# separately), then run the 8-assertion gate. Run AFTER the main_table regen completes.
set -u
cd "$(dirname "$0")"
CAL=/home/vadeo/catalyst/mlir/purl/calibrations
HERON=$CAL/ibm_heron_r3_156q.json
PY=python3

echo "=== noise_scaling (Heron) ==="
$PY eval_suite_a.py --mode noise --calib $HERON --shots 300 --seeds 2 2>&1 | grep -viE "warning|UserWarning"

echo "=== period_sweep (Heron, A2,A3) ==="
$PY eval_suite_a.py --mode period --calib $HERON --shots 300 --seeds 2 --bench A2,A3 2>&1 | grep -viE "warning|UserWarning"

echo "=== leakage_heating_ablation ==="
$PY eval_suite_a.py --mode ablation --shots 300 --seeds 2 2>&1 | grep -viE "warning|UserWarning"

echo "=== GATE ==="
$PY ../../results/validate_results.py
