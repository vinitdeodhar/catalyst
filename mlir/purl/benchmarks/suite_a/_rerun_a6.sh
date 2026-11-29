#!/usr/bin/env bash
# Re-run ONLY A6 on all 3 backends (new build with cnot-sandwiches propagation) and splice
# its rows into suite_a_main_table.csv, leaving every other benchmark's rows untouched
# (A6 is the only benchmark affected by the cnot-sandwiches option).
set -u
cd "$(dirname "$0")"
CAL=/home/vadeo/catalyst/mlir/purl/calibrations
EAGLE=$CAL/ibm_eagle_r3_127q.json
HERON=$CAL/ibm_heron_r3_156q.json
NA=$CAL/neutral_atom_256q.json
MAIN=../../results/suite_a_main_table.csv

python3 eval_suite_a.py --mode main --bench A6 --calib $EAGLE \
    --calibs "$EAGLE,$HERON,$NA" --shots 1000 --seeds 2 --out /tmp/a6_rows.csv \
    2>&1 | grep -viE "warning|UserWarning"

python3 - "$MAIN" /tmp/a6_rows.csv <<'PY'
import csv, sys
main_path, a6_path = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(main_path)))
a6 = list(csv.DictReader(open(a6_path)))
fields = list(rows[0].keys())
kept = [r for r in rows if r["bench_id"] != "A6"]
# place the fresh A6 rows back; order doesn't matter to the gate
out = kept + [{k: r.get(k, "") for k in fields} for r in a6]
with open(main_path, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader(); w.writerows(out)
print(f"spliced {len(a6)} A6 rows into {main_path} ({len(out)} total)")
PY
