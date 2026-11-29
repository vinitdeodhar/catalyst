#!/usr/bin/env bash
# Regenerate all four Suite-A CSVs with the B2 physics + F3-F6 harness, then run the
# 8-assertion gate. Moderate shots for a tractable validation pass (bump for production).
set -u
cd "$(dirname "$0")"
CAL=/home/vadeo/catalyst/mlir/purl/calibrations
EAGLE=$CAL/ibm_eagle_r3_127q.json
HERON=$CAL/ibm_heron_r3_156q.json
NA=$CAL/neutral_atom_256q.json
PY=python3

# Optimized harness compiles once per (bench,arm,backend); ~1500 exec/arm keeps the
# assertion-2 f_sim reliable (the Heron probe was clean at 1200). Main_table writes
# per-backend incrementally.
echo "=== [1/4] main_table (3 backends) ==="
$PY eval_suite_a.py --mode main --calib $EAGLE \
    --calibs "$EAGLE,$HERON,$NA" --shots 500 --seeds 3 2>&1 | grep -viE "warning|UserWarning"

echo "=== [2/4] noise_scaling (Heron) ==="
$PY eval_suite_a.py --mode noise --calib $HERON --shots 250 --seeds 2 2>&1 | grep -viE "warning|UserWarning"

# period_sweep needs REFRESH-firing benchmarks so f_pred(C) varies with the forced C
# (a NONE benchmark like A8 reports the unbounded Fu regardless of C -> constant f_pred,
# which fails assertion 5). A2/A3 fire refresh and sweep cleanly.
echo "=== [3/4] period_sweep (Heron) ==="
$PY eval_suite_a.py --mode period --calib $HERON --shots 300 --seeds 2 \
    --bench A2,A3 2>&1 | grep -viE "warning|UserWarning"

echo "=== [4/4] leakage_heating_ablation ==="
$PY eval_suite_a.py --mode ablation --shots 300 --seeds 2 2>&1 | grep -viE "warning|UserWarning"

echo "=== GATE ==="
$PY ../../results/validate_results.py
