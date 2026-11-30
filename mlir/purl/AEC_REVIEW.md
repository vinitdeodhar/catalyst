# Purl — Artifact Evaluation (AEC) Guide

A crisp, reviewer-facing guide: dependencies → setup → build → test → reproduction.
Everything needed to reproduce is contained below; the links to
[`README.md`](README.md) and [`doc/specs/PURL_SPEC.md`](../../doc/specs/PURL_SPEC.md)
are for deeper background only, not required for reproduction.

## 1. What this artifact is

**Purl** is an MLIR compiler pass (in the Catalyst tree) that bounds the coherent depth
of carry-type dynamic quantum loops, plus a noise simulator + eval harness that measures
the fidelity it recovers. The artifact reproduces the paper's evaluation: **Suite A**
(A1–A5, small-scale exact-physics) and **Suite B** (B1–B5, 64–512-qubit compiler scaling
+ Clifford twin). The evaluation emits **7 result CSVs** (embedded verbatim in
`results/RESULTS.md`) plus a Table 4 summary CSV — 8 tracked `results/*.csv` in all —
checked by an **8-assertion gate** (`results/validate_results.py`).

## 2. Claims ↔ evidence

| Paper claim | Evidence (artifact) | Gate assertion |
|---|---|---|
| Cutting recovers fidelity vs. unbounded, gap grows with noise | `suite_a_main_table.csv`, `suite_a_noise_scaling.csv` | 2, 4 |
| Cost model predicts delivered fidelity (\|f_pred−f_sim\| ≤ 0.02) | `suite_a_main_table.csv`, `suite_a_period_sweep.csv` | 2, 5 |
| Correct decisions incl. restraint (refresh / migrate / none) | `suite_a_main_table.csv` (decision col) | 3 |
| RQ2 heating crossover: migrate only pays with clearable aging | `suite_a_leakage_heating_ablation.csv` (`heating_micro`) | 6 |
| Pass scales to 512 qubits; refresh/migrate fire | `suite_b_compiler_scalability.csv` | 7 |
| Spectator adaptation + large-N fidelity/depth | `suite_b_spectator_adaptation.csv`, `suite_b_large_fidelity_depth.csv` | 8 |

## 3. Requirements

- **OS**: Linux or macOS (developed on Linux/WSL2). x86-64.
- **Disk/RAM**: ~40 GB free + ~16 GB RAM for the one-time LLVM/MLIR build.
- **Toolchain**: a C++17 compiler, CMake ≥ 3.20, Ninja, Python ≥ 3.10, git.
- **Python packages**: `stim>=1.14`, `numpy>2.0.0` (in `requirements.txt`); PennyLane +
  Catalyst come from the top-level Catalyst install. *No other ad-hoc installs* — every
  dependency is pinned in a `requirements.txt` (`requirements.txt` here, root
  `requirements.txt` for the toolchain).

## 4. Setup

```bash
git clone <repo> && cd catalyst
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # root: build/toolchain deps
pip install -r mlir/purl/requirements.txt  # eval deps: stim, numpy
```

Already handed a built checkout? Skip the clone/venv, confirm the build-sanity check in
§5, then go to §6.

## 5. Build

From the repo root (first LLVM build is slow — hours):

```bash
make llvm stablehlo enzyme    # one-time: LLVM/MLIR + StableHLO + Enzyme
make dialects                 # Purl dialect + passes -> mlir/build/bin/{quantum-opt,catalyst}
make frontend                 # the @qjit frontend
make runtime                  # the qsim runtime device Suite A executes on
```

Incremental rebuild after editing the pass:
`cmake --build mlir/build --target quantum-opt catalyst-cli`.

**Build sanity:** `ls mlir/build/bin/quantum-opt` must exist before reproduction.

## 6. Test (kick the tires)

```bash
cd mlir/purl
PYTHONPATH=. python3 sim/validate.py                               # simulator gates
../build/bin/quantum-opt --help >/dev/null && echo "quantum-opt OK" # pass built
./reproduce.sh fast                                                # low-shot smoke run (~minutes)
```

All three commands run from `mlir/purl` (the `cd` above is sticky for the rest of §6
and §7) in a normal POSIX shell. Each exits **0** on success: `sim/validate.py` prints
its simulator gates, the `quantum-opt` line echoes `quantum-opt OK`, and `reproduce.sh
fast` ends with the 8-gate summary.

`reproduce.sh fast` runs the whole pipeline at reduced shots: quick, but the tight
fidelity assertions (gate #2) may not hold at low statistics — it confirms the plumbing,
not the headline numbers.

## 7. Full reproduction

```bash
cd mlir/purl
./reproduce.sh            # validation shots — the config that passes all 8 gates
```

This runs Suite A (main / noise / period / ablation) + Suite B (compiler scaling +
Clifford twin), regenerates `results/RESULTS.md` and the Table 4 summary, verifies
RESULTS.md is byte-for-byte consistent with the CSVs, and runs the 8-assertion gate.

**Expected final output:**

```
  [OK] every f_sim in [0,1]
  [OK] abs_delta_f <= 0.02 for A1-A5 x 3 backends (purl arm)
  [OK] 5 benchmarks x 2 arms + non-null p50/p99 on every arm
  [OK] rmse_purl <= rmse_unbounded + 1SE (A1-A5, lambda=1)
  [OK] period_sweep f_pred(C) varies and |f_pred-f_sim| <= 0.025
  [OK] ablation: NONE@0, no gain<-0.002, binary-reset rows present
  [OK] Suite B compiler: 512Q backends + refresh/migrate fire
  [OK] Suite B large_fidelity: >=3 families with distinct metrics

ALL 8 GATES PASS
DONE: results/*.csv + RESULTS.md regenerated; verify + 8-assertion gate passed.
```

The gate (`results/validate_results.py`) exits **0** iff all pass; `reproduce.sh` exits
nonzero on any failure. Run the gate standalone against the shipped CSVs without
re-running experiments (from `mlir/purl`): `python3 results/validate_results.py`.

**Runtime (approximate, single workstation):** `fast` ≈ a few minutes; the default
validation run ≈ tens of minutes to a couple of hours (Suite A recompiles each
benchmark × arm × backend and averages trajectories; dominated by the renewal arms).
Stochastic shots mean exact CSV values vary slightly run-to-run — the gate checks
bounds/relations, not bit-exact equality.

## 8. Inspecting results

- `results/RESULTS.md` — the 7 CSVs embedded verbatim (format-locked: data only, no
  prose). Regenerated by `gen_results_md.py`, checked by `verify_results_md.py`.
- `results/suite_a_summary_table.{csv,tex}` — paper **Table 4** (per-target Unb./Purl/
  \|ΔF\|), from `gen_suite_a_table.py`.
- `doc/specs/PURL_EVAL_KNOWN_GAPS.md` — background caveats (kept out of RESULTS.md by
  repo rule). Note: the current A1–A5 gate excludes **no** rows, so the shipped results
  need no exceptions to interpret — the pointer is background, not required reading.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `quantum-opt not found` | run `make dialects` (repo root); check `mlir/build/bin/`. |
| `ModuleNotFoundError: stim/numpy` | `pip install -r mlir/purl/requirements.txt`. |
| Suite A import errors (pennylane/catalyst) | `make frontend && make runtime`; use the venv. |
| Gate #2 fails after `fast` | expected at low shots — use `./reproduce.sh` (validation). |
| LLVM build OOM | reduce parallelism: `make llvm COMPILER_LAUNCHER= ... -j<small>`. |

## 10. License

Apache License 2.0 — see the repo-root [`LICENSE`](../../LICENSE).
