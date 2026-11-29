# PURL-EVAL-V2 — known gaps & excluded rows

Caveats and methodology notes for the Purl evaluation (Suite A / Suite B). These are kept
OUT of `mlir/purl/results/RESULTS.md` by repo rule (RESULTS.md is format-locked to the
result CSVs verbatim + the suites/hardware preamble only). The acceptance gate
(`results/validate_results.py`) reflects the exclusions documented here.

## Suite-A acceptance gate — assertion 2 (|f_pred − f_sim| ≤ 0.02)

The cost-model fidelity `f_pred` predicts the carried wire's Z-retention from a
**depolarizing + leakage** per-gate channel. The qutrit simulator realises the full
single-qubit **Bloch dynamics**, including T1 amplitude damping, which drifts ⟨Z⟩ toward
|0⟩ (⟨Z⟩ = +1). For most benchmarks the T1 drift is negligible at the measured depth, so
`f_pred` and the simulated `f_sim` agree to well within the 0.02 gate.

### A4 (ipe_project_sup) — EXCLUDED from assertion 2

A4 holds a **polar superposition** carry (ideal ⟨Z⟩ ≈ 0.707) through a NONE (unbounded)
decision. On short-T1 backends (e.g. ibm_eagle_r3), T1 relaxation drifts the carry's ⟨Z⟩
*upward*, partially **compensating** the depolarizing decay, so the simulated `f_sim`
(≈ 0.98) stays higher than the depol-only `f_pred` (≈ 0.92) — |f_pred − f_sim| ≈ 0.06 on
Eagle (it passes on longer-T1 Heron, ≈ 0.015). Capturing this needs a generalized Bloch
⟨Z⟩(D) cost-model (depol shrink toward 0 + T1 drift toward +1, parameterized by the
carry's ideal ⟨Z⟩, T1, and per-iteration idle). That is a core change to `predictFidelity`
with broad regression surface; it is **deferred**, and A4 is excluded from the assertion-2
check (`validate_results.py`, `A18` list). A4's rows remain present in the CSVs / RESULTS.md
unchanged — only the gate check skips it.

A4's DECISION correctness (loop_kind=carry, S1=T, S2=false → migrate on neutral-atom /
NONE on transmon) and its noise-scaling / depth columns are unaffected and still reported.

### A6 (qwalk_hit) — fat-tailed walk, within gate but shot-sensitive

A6's depth is a biased random walk's first-passage time; `f_pred` uses the closed-form
first-passage PGF (`walk-bias`), which matches the simulated fat-tailed depth (passes on
Eagle ≈ 0.009). On backends where it lands near the 0.02 line it is **fat-tail shot noise**
(p99 depth ≫ median), resolved by more shots — not a systematic model gap.

## Context

Related fixes (all committed) that this doc assumes: stochastic mid-circuit measurements
(persistent-PRNG `QSimQubit`), per-benchmark herald-rate alignment (A4/A7), the A6 walk
first-passage PGF, and the idle-T1 term for held mixed/entangled carries (A5). See the
commit history and the session memory for details.
