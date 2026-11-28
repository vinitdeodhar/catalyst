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

#ifndef PURL_OPS
#define PURL_OPS

include "mlir/IR/BuiltinTypes.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

include "Quantum/IR/QuantumDialect.td"
include "Quantum/IR/QuantumTypes.td"
include "Purl/IR/PurlDialect.td"

//===----------------------------------------------------------------------===//
// Purl attributes
//===----------------------------------------------------------------------===//

// Renew mode chosen by --purl (baked into the op; --purl-lower-renew switches
// on it). refresh = measure + reset + re-prepare a proven known state;
// migrate = move each active state onto a fresh partner wire (3-CNOT SWAP) and
// reset the vacated wire. Both are gamma=1 (no quasi-probability weight).
def PurlStrategy : I32EnumAttr<"Strategy", "Purl renew mode",
    [
        I32EnumAttrCase<"refresh", 1>,
        I32EnumAttrCase<"migrate", 2>,
    ]> {
    let cppNamespace = "catalyst::purl";
    let genSpecializedAttr = 0;
}
def PurlStrategyAttr : EnumAttr<Purl_Dialect, PurlStrategy, "strategy">;

// Single-qubit Pauli label for the refresh KnownPauli `pauli_correction`
// (`none` = identity).
def PurlPauli : I32EnumAttr<"Pauli", "Single-qubit Pauli label",
    [
        I32EnumAttrCase<"none", 0>,
        I32EnumAttrCase<"X",    1>,
        I32EnumAttrCase<"Y",    2>,
        I32EnumAttrCase<"Z",    3>,
    ]> {
    let cppNamespace = "catalyst::purl";
    let genSpecializedAttr = 0;
}
def PurlPauliAttr : EnumAttr<Purl_Dialect, PurlPauli, "pauli">;

//===----------------------------------------------------------------------===//
// Purl operations
//===----------------------------------------------------------------------===//

def YieldOp : Purl_Op<"yield", [Pure, ReturnLike, Terminator,
        ParentOneOf<["RenewOp"]>]> {
    let summary = "Terminate a purl.renew `prep` region, yielding the prepared qubits.";
    let arguments = (ins Variadic<QubitType>:$qubits);
    let assemblyFormat = [{ ($qubits^ `:` type($qubits))? attr-dict }];
}

def RenewOp : Purl_Op<"renew", [AttrSizedOperandSegments, AttrSizedResultSegments,
        SingleBlockImplicitTerminator<"YieldOp">]> {
    let summary = "Abstract renewal of one or more carried loop qubits (spec 3.7).";
    let description = [{
        Emitted by `--purl` inside the periodic `if counter == C` cut guard, and
        expanded by `--purl-lower-renew`. The op is self-contained: every decision
        is baked in as operands/attribute/region, so the lowering does no analysis.
        Both modes are gamma=1 (no quasi-probability weight) and leave the
        downstream expval intact. The lowering expands each wire purely locally.

        `strategy = refresh`: `$partners` is empty. Measure + reset each `$actives`
        wire and replay the `prep` region to re-prepare the known |psi0>
        (applying `pauli_correction` for a KnownPauli). `$out_actives` are the
        re-prepared wires; `$out_partners` is empty.

        `strategy = migrate`: `$partners` is paired 1:1 with `$actives`. SWAP each
        active state onto its fresh partner (three CNOTs) and reset the vacated
        wire. `$out_actives[i]` carries the migrated state (so the carry slot keeps
        holding the state), `$out_partners[i]` is the reset fresh wire. The `prep`
        region is unused (an empty `purl.yield`).

        Verifier: refresh -> no partners, |out_actives| == |actives|, |out_partners|
        == 0, and the prep region has |actives| block args and yields |actives|
        qubits. migrate -> |partners| == |actives|, |out_actives| == |actives|,
        |out_partners| == |partners|.
    }];

    let arguments = (ins
        Variadic<QubitType>:$actives,
        Variadic<QubitType>:$partners,
        PurlStrategyAttr:$strategy,
        DefaultValuedAttr<PurlPauliAttr, "::catalyst::purl::Pauli::none">:$pauli_correction
    );
    let results = (outs
        Variadic<QubitType>:$out_actives,
        Variadic<QubitType>:$out_partners
    );
    let regions = (region SizedRegion<1>:$prep);

    let hasVerifier = 1;
}

#endif // PURL_OPS
