"""
gen_results_md.py -- regenerate RESULTS.md by embedding the 7 result CSVs verbatim
under their `## <name>.csv` headings, with the suites + hardware preamble. The embedded
blocks match the source CSVs byte-for-byte (verify_results_md.py checks this).

    python mlir/purl/results/gen_results_md.py
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
CSVS = [
    "suite_a_main_table.csv",
    "suite_a_noise_scaling.csv",
    "suite_a_period_sweep.csv",
    "suite_a_leakage_heating_ablation.csv",
    "suite_b_compiler_scalability.csv",
    "suite_b_spectator_adaptation.csv",
    "suite_b_large_fidelity_depth.csv",
]

PREAMBLE = """# PURL-EVAL-V2 Results

## Suites run

**Suite A** (small-scale exact-physics, 4-12 qubits), benchmarks A1-A5:
A1 rus_ps_entangle, A2 ipe_hamiltonian, A3 rodeo_eigen_scan, A4 bell_repeater_s1,
A5 rus_thin_tail.
Arms: Unbounded, Purl.

**Suite B** (large-scale compiler + Clifford-twin, 64-512 qubits), families B1-B5 at
N in {64, 128, 256, 512}:
B1 banked_rus_factory, B2 spectator_coupled_rus, B3 distributed_ipe_tiles,
B4 heralded_repeater_spine, B5 heterogeneous_mix.

## Hardware

Calibration profiles (mlir/purl/calibrations/): ibm_eagle_r3_127q, ibm_heron_r3_156q,
neutral_atom_256q, neutral_atom_512q, ibm_heavy_hex_512q. Noise is applied by the qutrit
trajectory simulator (Suite A, exact) and the stim Clifford-twin executor (Suite B).

- Suite A main_table: ibm_eagle_r3_127q, ibm_heron_r3_156q, neutral_atom_256q (all three)
- Suite A noise_scaling / period_sweep: ibm_heron_r3_156q
- Suite A leakage_heating_ablation: neutral_atom_256q (heating_micro, the standalone RQ2
  Figure-4c crossover microbenchmark -- a 6-CNOT-per-trip non-Clifford walk, not a Suite-A
  A* benchmark; memoryless p_leak sweep stays NONE, reset-clearable heating_eta sweep fires
  migrate, binary-reset ablation)
- Suite B compiler_scalability: ibm_heavy_hex_512q, neutral_atom_512q, ibm_eagle_r3_127q
- Suite B spectator_adaptation / large_fidelity_depth: ibm_heron_r3_156q Clifford twin
  (heron_twin)
"""


def main():
    parts = [PREAMBLE.rstrip("\n")]
    missing = []
    for name in CSVS:
        p = os.path.join(HERE, name)
        if not os.path.isfile(p):
            missing.append(name)
            continue
        body = open(p).read().rstrip("\n")
        parts.append(f"\n## {name}\n\n```\n{body}\n```")
    out = "\n".join(parts) + "\n"
    with open(os.path.join(HERE, "RESULTS.md"), "w") as fh:
        fh.write(out)
    print(f"wrote RESULTS.md ({len(CSVS) - len(missing)}/{len(CSVS)} CSVs embedded)")
    if missing:
        print("MISSING (not yet regenerated):", ", ".join(missing))


if __name__ == "__main__":
    main()
