// Copyright 2026 Xanadu Quantum Technologies Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef PURL_PASSES
#define PURL_PASSES

include "mlir/Pass/PassBase.td"

def PurlPass : Pass<"purl"> {
    let summary = "Detect carry-type dynamic loops, select a cut strategy from the "
                  "hardware cost model, and emit an abstract purl.renew at each cut site.";
    let description = [{
        The analysis + rewrite half of Purl (spec 3). Classifies the loop, computes
        body depth, proves the carried state (for refresh), runs the profitability
        cost model, and -- when profitable -- emits a single purl.renew op inside the
        periodic cut guard with the chosen strategy (refresh or migrate) baked in.
        Emits purl.* attributes (class, window, known_state, strategy, C, predicted,
        predicted_fidelity).
    }];

    let dependentDialects = [
        "arith::ArithDialect",
        "scf::SCFDialect",
        "tensor::TensorDialect",
        "func::FuncDialect",
        "catalyst::quantum::QuantumDialect",
        "catalyst::purl::PurlDialect"
    ];

    let options = [
        Option<"calib", "calib", "std::string", /*default=*/"\"\"",
            "Path to the hardware calibration JSON (or 'unit' for layer counting).">,
        Option<"pSuccess", "p", "double", /*default=*/"0.625",
            "RUS per-iteration success probability (profile input).">,
        Option<"cutPeriod", "C", "int", /*default=*/"0",
            "Override the cut period C (0 = cost-model arg-min).">,
        Option<"budgetFraction", "f", "double", /*default=*/"0.05",
            "Coherence-budget fraction for C_max = floor(f*T2/(B+tau)).">,
        Option<"analyzeOnly", "analyze-only", "bool", /*default=*/"false",
            "Emit purl.* attributes without rewriting the IR.">,
        Option<"shots", "shots", "int", /*default=*/"0",
            "Shot budget S (0 = legacy: fire best mechanism, no profitability veto).">,
        Option<"margin", "margin", "double", /*default=*/"1.0",
            "Profitability margin: fire iff predicted*margin < predicted(NONE).">,
        Option<"sigma0", "sigma0", "double", /*default=*/"1.0",
            "Per-shot standard deviation of the observable (profile input).">,
        Option<"carryQubit", "carry-qubit", "int", /*default=*/"0",
            "Physical qubit index the carried wire maps to (placement input).">,
        Option<"depth", "depth", "int", /*default=*/"0",
            "Report purl.fidelity_at_depth at this runtime depth D in iterations (0 = off).">,
        Option<"encoded", "encoded", "bool", /*default=*/"false",
            "The carried wire is an error-DETECTED logical patch (spec F2.4, e.g. the "
            "[4,1,2] code in A7/B5): a migrate swap clears its per-gate leakage. When "
            "false (unencoded), memoryless base leakage is NOT cleared by a swap -- "
            "migrate then only pays off against reset-clearable heating (heating_eta).">,
        Option<"carryIdealZ", "carry-ideal-z", "double", /*default=*/"1.0",
            "The carried wire's IDEAL <Z> (the benchmark's noiseless expectation). A held "
            "carry still idles during the body's measurements (the simulator damps it only "
            "over readout windows), so a maximally-mixed / entangled carry (ideal <Z> ~ 0, "
            "e.g. A5's half-Bell) relaxes under T1 toward |0> and its Z-readout fidelity "
            "falls below 1. When |ideal <Z>| is small and the carry is held, f_pred applies "
            "the idle-T1 factor exp(-D*nro*readout/T1) so it is not stuck at 1.0.">,
        Option<"cnotSandwiches", "cnot-sandwiches", "int", /*default=*/"0",
            "Number of CNOT 'sandwiches' per iteration on the carried wire (a CNOT pair "
            "sharing a control with gates between, e.g. A6's qwalk coupling). Within a "
            "sandwich the depolarizing error on the shared control between the two CNOTs "
            "propagates to the target via the second CNOT -- an extra carry <Z> flip the "
            "carry-local gate count misses. Each sandwich multiplies the per-iteration "
            "fidelity by (1 - 8/15 p2) (the control X/Y marginal of the 2q depolarizer).">,
        Option<"walkBias", "walk-bias", "double", /*default=*/"0.0",
            "First-passage down-step probability q of a hitting-time WALK carry (spec A6 "
            "qwalk): the loop depth is the walk's first-passage time from pos=1 to 0, NOT "
            "a geometric RUS trip. When q>0 the unbounded delivered fidelity uses the "
            "biased-walk first-passage PGF E[F^T] = (1-sqrt(1-4 p q F^2))/(2 p F) "
            "(p=1-q) instead of the geometric mean, so f_pred matches the fat-tailed "
            "simulated depth. 0 = ordinary geometric loop.">,
        Option<"equatorialWeight", "equatorial-weight", "double", /*default=*/"1.0",
            "Carried state's Bloch equatorial weight w = x^2 + y^2 in [0,1] (spec F2): "
            "1.0 = equatorial |+> (full dephasing), 0.0 = polar |0>/|1> "
            "(dephasing-robust). Benchmarks pass their ideal state's w so pred_fidelity "
            "is the true STATE fidelity.">,
        Option<"globalTableau", "global-tableau", "bool", /*default=*/"false",
            "Instrumentation baseline (spec §4.1): certify S2 by tracking the WHOLE "
            "register stabilizer tableau (naive O(N^2)) instead of the slice-local "
            "O(|S|^2) carry slice. Used to benchmark slice-local vs global certification "
            "scaling; emits t_cert_global_ms vs t_cert_slice_ms on the module.">
    ];
}

def LowerRenewPass : Pass<"purl-lower-renew"> {
    let summary = "Mechanically expand each purl.renew into its concrete op sequence.";
    let description = [{
        The code-generation half of Purl (spec 3.7). A purely mechanical rewrite that
        switches on purl.renew's `strategy`: `refresh` -> measure + reset + inline the
        `prep` region (+ pauli_correction) for each active wire; `migrate` -> 3-CNOT
        SWAP of each active onto its partner + reset the vacated wire. Performs NO
        analysis; reads only the op.
    }];

    let dependentDialects = [
        "arith::ArithDialect",
        "scf::SCFDialect",
        "func::FuncDialect",
        "catalyst::quantum::QuantumDialect",
        "catalyst::purl::PurlDialect"
    ];

    let options = [
        Option<"legacyBinaryReset", "legacy-binary-reset", "bool", /*default=*/"false",
            "Ablation (spec §1.3): lower resets as a naive measure + conditional-X "
            "instead of the honest multilevel |2>->|1>->|0> purge "
            "(quantum.custom \"PurlResetMultilevel\"). The binary form cannot clear "
            "|2> leakage, which the Suite-A leakage ablation exposes.">
    ];
}

#endif // PURL_PASSES
