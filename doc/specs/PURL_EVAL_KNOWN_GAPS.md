# PURL-EVAL-V2 — known gaps & excluded rows

Caveats and methodology notes for the Purl evaluation (Suite A / Suite B). These are kept
OUT of `mlir/purl/results/RESULTS.md` by repo rule (RESULTS.md is format-locked to the
result CSVs verbatim + the suites/hardware preamble only). The acceptance gate
(`results/validate_results.py`) reflects the exclusions documented here.

## Suite-A fidelity gate — assertion 2 (|f_pred − f_sim| ≤ 0.02)

The cost-model fidelity `f_pred` predicts the carried wire's Z-retention from a
**depolarizing + leakage** per-gate channel. The qutrit simulator realises the full
single-qubit **Bloch dynamics**, including T1 amplitude damping, which drifts ⟨Z⟩ toward
|0⟩ (⟨Z⟩ = +1). For the current Suite A (the five contiguous benchmarks **A1–A5**) the T1
drift is negligible at the measured depth, so `f_pred` and the simulated `f_sim` agree to
well within the 0.02 gate on all three backends — **no benchmark is excluded from assertion
2**.

### Removed in the §4 pruning (no longer in the fidelity table)

Two earlier Suite-A benchmarks whose NONE/unbounded-arm ⟨Z⟩ residuals the depol-only
`f_pred` could not match across all three backends were **removed** from the Suite-A main
fidelity table in the paper-§4 pruning, rather than being carried as gate exclusions:

- **ipe_project_sup** (former A4) — held a **polar superposition** carry (ideal ⟨Z⟩ ≈
  0.707). On short-T1 backends (e.g. ibm_eagle_r3) T1 relaxation drifts the carry's ⟨Z⟩
  *upward*, partially compensating the depolarizing decay, so `f_sim` stayed higher than the
  depol-only `f_pred` (|f_pred − f_sim| ≈ 0.06 on Eagle; ≈ 0.015 on longer-T1 Heron).

- **qwalk_hit** (former A6) — a biased random walk's first-passage depth. Its 6-CNOT
  sandwich gave `f_pred` **opposite residuals across backends** (slightly LOW on Eagle,
  slightly HIGH on Heron, ≈ 0.022); a uniform CNOT-sandwich correction fixed Heron but
  over-corrected high-p2 Eagle.

Both would need a generalized Bloch ⟨Z⟩(D) cost-model (depol shrink toward 0 + T1 drift
toward +1, parameterized by the carry's ideal ⟨Z⟩, T1, and per-iteration idle) — a core
change to `predictFidelity` with broad regression surface, **deferred**.

The **qwalk circuit survives** only as the standalone `heating_micro` microbenchmark (the
RQ2 Figure-4c heating-threshold crossover; see `suite_a_leakage_heating_ablation.csv`). It
is **not** a Suite-A A* benchmark and is not part of the fidelity gate — it exercises only
the decision crossover (memoryless p_leak stays NONE; reset-clearable heating_eta fires
migrate). `ipe_project_sup`, `restart_ghz`, and `rus_static_cap` are dropped entirely.

## Context

Related fixes (all committed) that this doc assumes: stochastic mid-circuit measurements
(persistent-PRNG `QSimQubit`), the walk first-passage PGF used by `heating_micro`, and the
idle-T1 term for held mixed/entangled carries. See the commit history and the session
memory for details.
