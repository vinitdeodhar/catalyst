#!/usr/bin/env bash
# reproduce.sh -- end-to-end PURL-EVAL-V2 reproduction.
#
# Runs every experiment, regenerates the result artifacts, and verifies them:
#   Suite A (A1-A5)      -> suite_a_main_table / noise_scaling / period_sweep /
#                           leakage_heating_ablation .csv
#   Suite B (B1-B5)      -> suite_b_compiler_scalability / spectator_adaptation /
#                           large_fidelity_depth .csv
#   results/RESULTS.md   -> the 7 CSVs embedded verbatim (format-locked)
#   Table 4              -> suite_a_summary_table.csv / .tex (Unb./Purl/|dF|, no Mode)
#   verify + gate        -> verify_results_md.py (verbatim) + validate_results.py (8 gates)
#
# Usage:
#   ./reproduce.sh              # validation shots -- the config that passes the gate
#   ./reproduce.sh fast         # low-shot smoke run (quick; may miss the tight gate bounds)
#
# Prerequisites:
#   - the compiler built: (cd .. && make dialects)          -> ../build/bin/quantum-opt
#   - the Catalyst frontend + qsim runtime device (make frontend / make runtime)
#   - pip install -r requirements.txt   (stim, numpy; PennyLane+Catalyst from the tree)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"   # ABSOLUTE mlir/purl -- the Suite A probe chdir's
cd "$HERE"                              # to a tmpdir, so calib paths MUST be absolute.
export PYTHONPATH="$HERE"
export PYTHONWARNINGS=ignore            # silence PennyLane/Catalyst deprecation noise

MODE="${1:-validation}"
case "$MODE" in
  fast)
    SA_MAIN="--shots 150 --seeds 2"; SA_NOISE="--shots 100 --seeds 1"
    SA_PERIOD="--shots 120 --seeds 1"; SA_ABL="--shots 120 --seeds 1"
    SB_SIM="--shots 80 --seeds 2" ;;
  validation)
    SA_MAIN="--shots 500 --seeds 3"; SA_NOISE="--shots 250 --seeds 2"
    SA_PERIOD="--shots 300 --seeds 2"; SA_ABL="--shots 300 --seeds 2"
    SB_SIM="--shots 200 --seeds 2" ;;
  *) echo "usage: $0 [validation|fast]"; exit 2 ;;
esac

CAL="$HERE/calibrations"
EAGLE="$CAL/ibm_eagle_r3_127q.json"
HERON="$CAL/ibm_heron_r3_156q.json"
NA="$CAL/neutral_atom_256q.json"

QO="$HERE/../build/bin/quantum-opt"
if [ ! -x "$QO" ]; then
  echo "ERROR: $QO not found. Build the compiler first:  (cd .. && make dialects)" >&2
  exit 1
fi

SA=benchmarks/suite_a/eval_suite_a.py
SB=benchmarks/suite_b/eval_suite_b.py
SBSIM=benchmarks/suite_b/eval_suite_b_sim.py

echo "========== Suite A (A1-A5) -- qutrit trajectory sim [$MODE] =========="
python3 $SA --mode main   --calib "$EAGLE" --calibs "$EAGLE,$HERON,$NA" $SA_MAIN
python3 $SA --mode noise  --calib "$HERON" $SA_NOISE
python3 $SA --mode period --calib "$HERON" --bench A2,A3 $SA_PERIOD   # A2/A3 fire refresh
python3 $SA --mode ablation $SA_ABL                                  # heating_micro (RQ2)

echo "========== Suite B (B1-B5) -- compiler scaling + Clifford twin =========="
python3 $SB --widths 64,256,512 --families B1,B2,B3,B4,B5            # 512Q backends
python3 $SBSIM --mode spectator --widths 8,16,32,64,128 $SB_SIM
python3 $SBSIM --mode fidelity  --widths 256,512 $SB_SIM

echo "========== Regenerate artifacts =========="
python3 results/gen_results_md.py        # RESULTS.md = the 7 CSVs, verbatim
python3 results/gen_suite_a_table.py     # Table 4 summary (CSV + LaTeX)

echo "========== Verify + acceptance gate =========="
python3 results/verify_results_md.py     # RESULTS.md matches the CSVs byte-for-byte
python3 results/validate_results.py      # the 8-assertion gate (exits nonzero on failure)

echo
echo "DONE: results/*.csv + RESULTS.md regenerated; verify + 8-assertion gate passed."
