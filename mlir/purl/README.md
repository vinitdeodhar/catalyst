# Purl — Compiler-Managed Cutting of Unbounded Quantum Loops

Purl detects **carry-type dynamic quantum loops** — loops that hold a live qubit
across a measurement-conditioned `while` — and, when a hardware cost model says it
is profitable, **cuts** the carried wire to bound its coherent depth, recovering
delivered-state fidelity that unbounded holding loses to decoherence.

Purl has two halves that share **one real-hardware calibration JSON**:

1. **An MLIR compiler pass** (`--purl` + `--purl-lower-renew`) in the Catalyst tree
   that classifies the loop, proves the carried state, selects a **cut strategy**, and
   rewrites the loop (via an abstract `purl.renew` op, or a direct SWAP for migrate).
2. **A noise simulator + eval harness** (this directory) that measures delivered
   fidelity on the *same* JSON, cross-validating the pass's prediction.

**Cut strategies** (spec §5.1): `refresh` (γ=1, proven-known state → re-prepare it),
`migrate` (γ=1, unknown state → SWAP onto a fresh partner; the cost model's default for
unknown states), `knit` (γ²=16 quasi-probability, kept as a comparison arm), or `none`.

The full design is in [`doc/specs/PURL_SPEC.md`](../../doc/specs/PURL_SPEC.md); the
evaluation plan is in [`doc/specs/PURL_EVAL_V2_PLAN.md`](../../doc/specs/PURL_EVAL_V2_PLAN.md).

---

## 1. TL;DR — reproduce every result in one command

From **this directory** (`mlir/purl/`), after the build in §3:

```bash
pip install -r requirements.txt
./reproduce.sh                 # runs Suite A + Suite B, regenerates RESULTS.md, runs the gate
# ./reproduce.sh fast          # low-shot smoke run (quick; may miss the tight gate bounds)
```

`reproduce.sh` runs every experiment, regenerates `results/RESULTS.md` (+ the Table 4
summary), checks it is byte-for-byte consistent with the CSVs, and runs the
8-assertion acceptance gate — exiting nonzero if anything fails. The last line is
`DONE: ... verify + 8-assertion gate passed.` on success.

---

## 2. Repository layout

```
doc/specs/PURL_SPEC.md              # the specification
doc/specs/PURL_EVAL_V2_PLAN.md      # the evaluation plan (Suite A / Suite B)
doc/specs/PURL_EVAL_KNOWN_GAPS.md   # caveats / excluded rows (kept OUT of RESULTS.md)
mlir/include/Purl/ , mlir/lib/Purl/ # the Purl dialect + the two passes (C++)
mlir/test/Quantum/Purl/             # FileCheck / lit tests
frontend/catalyst/passes/           # the @qjit decorators (purl, purl_lower_renew)
mlir/purl/                          # THIS package — simulator + benchmarks + eval
  reproduce.sh                      # one-command end-to-end reproduction
  requirements.txt                  # Python deps (stim, numpy)
  calibrations/                     # the shared per-backend hardware JSONs (§5)
  sim/        qsim.py, stim_qutrit_executor.py, ibm_dataset.py, validate.py
  eval/       qsim_device.py        # the noisy QSimDevice used by the @qjit programs
              run_all.py, programs.py   # (legacy single-driver eval kept for reference)
  benchmarks/
    suite_a/  suite_a.py            # A1-A5 registry + heating_micro (RQ2 microbench)
              eval_suite_a.py       # Suite A harness (main / noise / period / ablation)
    suite_b/  suite_b.py            # B1-B5 family registry
              eval_suite_b.py       # compiler scaling (quantum-opt, 64-512 qubits)
              eval_suite_b_sim.py   # Clifford-twin sim (spectator + large-fidelity)
  results/    RESULTS.md            # the 7 result CSVs embedded verbatim (format-locked)
              gen_results_md.py     # regenerates RESULTS.md from the CSVs
              gen_suite_a_table.py  # Table 4 summary (CSV + LaTeX, no Mode column)
              validate_results.py   # the 8-assertion acceptance gate
              verify_results_md.py  # checks RESULTS.md == the CSVs byte-for-byte
```

---

## 3. Prerequisites and build

### 3a. The Python eval

```bash
pip install -r mlir/purl/requirements.txt    # stim (Clifford twin) + numpy
```

PennyLane and Catalyst themselves come from the top-level Catalyst install.

### 3b. The MLIR pass and tools (needed by Suite A and Suite B)

Purl builds as part of Catalyst's MLIR dialects. From the repo root:

```bash
# one-time: build LLVM/MLIR, StableHLO, Enzyme (slow, hours the first time)
make llvm stablehlo enzyme

# build the Catalyst dialects, including the Purl dialect + passes
# (produces mlir/build/bin/{quantum-opt, catalyst})
make dialects

# the @qjit frontend + the qsim runtime device the Suite A programs execute on
make frontend
make runtime

# fast incremental rebuild after editing the pass:
cmake --build mlir/build --target quantum-opt catalyst-cli
```

Suite A compiles each benchmark `@qjit` (both passes) and runs it on the noisy
`QSimDevice`, so it needs the frontend + runtime. Suite B's compiler-scaling track
invokes `mlir/build/bin/quantum-opt` directly; its Clifford-twin track is pure
Python + `stim`.

---

## 4. The benchmarks

Two suites, each run with **two arms**: `unbounded` (passes disabled) and `purl`
(the cost-model-selected cut). Fixed-period baselines (`eager_c1`, `fixed_c5`) were
pruned (paper §4).

### Suite A — small-scale exact-physics (A1–A5)

Each is a Catalyst `@qjit` program executed on the qutrit trajectory `QSimDevice`
across three backends (eagle_r3, heron_r3, neutral_256).

| id | benchmark | held carry | expected decision |
|----|-----------|------------|-------------------|
| A1 | `rus_ps_entangle`  | magic state `H T H T H \|0>` + 3Q consumer | **refresh** |
| A2 | `ipe_hamiltonian`  | Z-eigenstate, commuting controlled-RZ        | **refresh** |
| A3 | `rodeo_eigen_scan` | Z-eigenstate, rodeo controlled-RZ scan       | **refresh** |
| A4 | `bell_repeater_s1` | half-Bell (not separable, S1=false)          | migrate (NA) / none (transmon) |
| A5 | `rus_thin_tail`    | magic state, very short tail                 | **none** (restraint) |

**`heating_micro`** (not a Suite-A `A*` benchmark) is the standalone **RQ2 Figure-4c**
heating-threshold crossover microbenchmark — a 6-CNOT-per-trip non-Clifford walk. It
drives `leakage_heating_ablation.csv`: a memoryless `p_leak` sweep (never cleared by a
swap on an unencoded carrier → stays NONE) and a reset-clearable `heating_eta` sweep
(→ migrate), plus a binary-reset ablation.

### Suite B — large-scale compiler + Clifford twin (B1–B5)

Families generated at N ∈ {64, 128, 256, 512}; the compiler track includes the two
512-qubit backends (heavy-hex + neutral atom).

| id | family | track | expected decision |
|----|--------|-------|-------------------|
| B1 | `banked_rus_factory`     | refresh factory          | refresh |
| B2 | `spectator_coupled_rus`  | spectator adaptation (twin) | refresh @ C\* |
| B3 | `distributed_ipe_tiles`  | tiled IPE                | refresh |
| B4 | `heralded_repeater_spine`| repeater spine           | migrate |
| B5 | `heterogeneous_mix`      | mixed carriers           | refresh + migrate |

---

## 5. Hardware calibrations

The shared per-backend JSONs live in `calibrations/` (gate times, T1/T2, per-edge
2q error + leakage, heating_eta, coupling map):

`ibm_eagle_r3_127q`, `ibm_heron_r3_156q`, `neutral_atom_256q`, `neutral_atom_512q`,
`ibm_heavy_hex_512q`.

Both halves of Purl read the *same* JSON, so the cost model's prediction and the
simulator's measured fidelity are on identical physics. Regenerate the IBM-derived
profiles with `PYTHONPATH=. python3 sim/ibm_dataset.py`.

---

## 6. Running the suites individually

`reproduce.sh` (§1) is the normal path. To run a single track (from `mlir/purl/`,
`PYTHONPATH=.`):

```bash
CAL=calibrations
# Suite A — main comparison table across 3 backends
python3 benchmarks/suite_a/eval_suite_a.py --mode main \
    --calib $CAL/ibm_eagle_r3_127q.json \
    --calibs "$CAL/ibm_eagle_r3_127q.json,$CAL/ibm_heron_r3_156q.json,$CAL/neutral_atom_256q.json" \
    --shots 500 --seeds 3
# Suite A — other CSVs
python3 benchmarks/suite_a/eval_suite_a.py --mode noise   --calib $CAL/ibm_heron_r3_156q.json
python3 benchmarks/suite_a/eval_suite_a.py --mode period  --calib $CAL/ibm_heron_r3_156q.json --bench A2,A3
python3 benchmarks/suite_a/eval_suite_a.py --mode ablation

# Suite B — compiler scaling (needs mlir/build/bin/quantum-opt)
python3 benchmarks/suite_b/eval_suite_b.py --widths 64,256,512 --families B1,B2,B3,B4,B5
# Suite B — Clifford twin (stim)
python3 benchmarks/suite_b/eval_suite_b_sim.py --mode spectator --widths 8,16,32,64,128
python3 benchmarks/suite_b/eval_suite_b_sim.py --mode fidelity  --widths 256,512
```

Each writes its `results/*.csv`. Then regenerate + gate:

```bash
python3 results/gen_results_md.py        # RESULTS.md (the 7 CSVs, verbatim)
python3 results/gen_suite_a_table.py     # Table 4 summary (CSV + LaTeX)
python3 results/verify_results_md.py     # RESULTS.md == CSVs, byte-for-byte
python3 results/validate_results.py      # the 8-assertion acceptance gate
```

### 6a. RESULTS.md is format-locked

`results/RESULTS.md` contains **only** the 7 result CSVs embedded verbatim plus the
`## Suites run` / `## Hardware` preamble — no analysis or commentary. Regenerate it
with `gen_results_md.py`; keep it passing `verify_results_md.py`. All caveats, known
gaps, and excluded rows go in `doc/specs/PURL_EVAL_KNOWN_GAPS.md`, never in RESULTS.md.

### 6b. The acceptance gate (`validate_results.py`)

Eight assertions over `results/*.csv` (exit 0 iff all pass), e.g. every `f_sim ∈ [0,1]`;
`|f_pred − f_sim| ≤ 0.02` for A1–A5 × 3 backends on the purl arm; `rmse_purl ≤
rmse_unbounded + 1 SE`; the period-sweep cost-model check; the ablation NONE@0 /
migrate-fires / binary-reset rows; and Suite B refresh/migrate firing on the 512-qubit
backends. See the file header for the exclusion rationale.

---

## 7. Using the pass directly

### 7a. On MLIR (`quantum-opt`)

`--purl` runs analysis + rewrite (refresh/knit emit `purl.renew`; migrate emits a SWAP);
`--purl-lower-renew` expands `purl.renew` into concrete ops. Run them in sequence:

```bash
mlir/build/bin/quantum-opt \
  --purl="calib=mlir/purl/calibrations/ibm_eagle_r3_127q.json p=0.1 shots=20000 carry-qubit=0" \
  --purl-lower-renew  program.mlir
```

Use `--purl="... analyze-only=true"` to emit the `purl.*` analysis attributes
(`purl.decision`, `purl.period_C`, `purl.predicted_fidelity`, …) **without** rewriting.
Leakage is calibration data in the JSON (`leak_2q_default` / per-edge `leak_2q`), not a
CLI knob. Full option glossary: spec §3.0. Before/after IR examples:
[`doc/specs/PURL_RENEW_EXAMPLES.md`](../../doc/specs/PURL_RENEW_EXAMPLES.md).

### 7b. Inside a `@qjit` program

Apply the passes as QNode decorators (analysis then lowering):

```python
import pennylane as qml
from catalyst import qjit, while_loop, measure
from catalyst.passes import purl, purl_lower_renew

@qjit
@purl_lower_renew
@purl(calib="mlir/purl/calibrations/ibm_eagle_r3_127q.json", p=0.1, shots=20000)
@qml.qnode(qml.device("lightning.qubit", wires=2))
def rus():
    qml.Hadamard(0); qml.T(0); qml.Hadamard(0); qml.T(0); qml.Hadamard(0)  # held |psi0>
    @while_loop(lambda cont: cont)
    def loop(cont):
        qml.Hadamard(1); m = measure(1); return m   # coin on wire 1; wire 0 held
    loop(True)
    return qml.expval(qml.PauliZ(0))

print(rus())   # compiles + runs; Purl cuts the held wire when profitable
```

---

## 8. Strategies

| strategy | γ | carried state | cut action |
|---|---|---|---|
| `refresh` | 1 | proven known | measure + reset + re-prepare the known state (`purl.renew`) |
| `migrate` | 1 | unknown (cost-model default, spec §13) | SWAP the state onto a fresh partner (3 CNOTs) + reset the abandoned wire; `purl.pair` |
| `knit` | 4 (γ²=16) | unknown (comparison arm / `force-knit`) | quasi-probability wire cut, threads a signed weight (`purl.renew`) |
| `none` | — | any | not profitable → loop unchanged |

---

## 9. Validation gates and lit tests

Simulator + benchmark sanity gates (run after any simulator change):

```bash
PYTHONPATH=. python3 sim/validate.py
```

The MLIR lit tests (after building `quantum-opt`, §3b):

```bash
mlir/llvm-project/build/bin/llvm-lit -sv mlir/build/test/Quantum/Purl
make test-mlir      # (= cmake --build mlir/build --target check-dialects)
```

---

## 10. Adding a new benchmark

A Suite-A benchmark is a **carry-type** loop: a held carried wire (the delivered
state) plus a measurement-conditioned coin, built as a Catalyst `@qjit` program.

1. **Add a builder to `benchmarks/suite_a/suite_a.py`** following the existing
   `A1`–`A5` shape: `@qml.qnode(dev, mcm_method="one-shot")`, a held carry on wire 0,
   a `@while_loop` coin, `return qml.expval(qml.PauliZ(0)), k`. Keep the loop body
   **provably a known state (or known Pauli) on the held wire** so the pass can prove a
   known state and refresh. Return via `_build(...)` with a `meta` dict recording the
   expected `(loop_kind, s1, s2, decision)`.
2. **Register it** in the `SUITE_A = {...}` dict (keep the ids contiguous, `A1..An`).
3. **Run it:**
   ```bash
   PYTHONPATH=. python3 benchmarks/suite_a/eval_suite_a.py --mode main --bench <id> --calib calibrations/ibm_eagle_r3_127q.json
   ```
4. **(Optional) MLIR side** — add a lit test under `mlir/test/Quantum/Purl/` with the
   Catalyst-emitted IR shape for your loop (see `register_refresh.mlir`).
5. Re-run `./reproduce.sh` and update the gate (`validate_results.py`) if the benchmark
   count changes.

---

## 11. Further reading

- [`doc/specs/PURL_SPEC.md`](../../doc/specs/PURL_SPEC.md) — full specification.
- [`doc/specs/PURL_EVAL_V2_PLAN.md`](../../doc/specs/PURL_EVAL_V2_PLAN.md) — the eval plan.
- [`doc/specs/PURL_EVAL_KNOWN_GAPS.md`](../../doc/specs/PURL_EVAL_KNOWN_GAPS.md) — caveats.
- `eval/qsim_device.py` + `runtime/lib/backend/qsim_qubit/` — the qutrit trajectory
  device Suite A executes on; `sim/stim_qutrit_executor.py` — the Suite B Clifford twin.
- `mlir/lib/Purl/Transforms/Purl.cpp` — the analysis + rewrite pass.
