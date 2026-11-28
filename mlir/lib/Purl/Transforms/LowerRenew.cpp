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

// --purl-lower-renew: mechanically expand each purl.renew into its concrete op
// sequence (spec 3.7). Purely code-generation -- no analysis, reads only the op.
// Each active wire is expanded independently (single- or multi-wire), so both
// refresh and migrate lower purely locally.

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"

#include "Quantum/IR/QuantumOps.h"
#include "Purl/IR/PurlOps.h"

using namespace mlir;
using namespace catalyst::quantum;

namespace catalyst {
namespace purl {

#define GEN_PASS_DECL_LOWERRENEWPASS
#define GEN_PASS_DEF_LOWERRENEWPASS
#include "Purl/Transforms/Passes.h.inc"

namespace {

// single-qubit gate helper
static Value gate(OpBuilder &b, Location loc, StringRef name, Value q)
{
    auto op = CustomOp::create(b, loc, name, ValueRange{q}, ValueRange{}, ValueRange{},
                               ValueRange{});
    return op.getOutQubits()[0];
}

// guarded single-wire transform: `scf.if cond { then(q) } else { q }`
static Value guarded(OpBuilder &b, Location loc, Value cond, Value q,
                     llvm::function_ref<Value(OpBuilder &, Value)> thenFn)
{
    auto ifOp = scf::IfOp::create(
        b, loc, cond,
        [&](OpBuilder &tb, Location l) { scf::YieldOp::create(tb, l, thenFn(tb, q)); },
        [&](OpBuilder &eb, Location l) { scf::YieldOp::create(eb, l, q); });
    return ifOp.getResult(0);
}

// Honest multilevel reset (spec §1.3): an unconditional |2>->|1>->|0> purge of the
// full transmon manifold (or a cold-atom swap on neutral atoms), modeled as a single
// custom gate with a valid QIR identifier (no dots). Unlike the binary idiom it clears
// |2> leakage. The noisy simulator (Phase 6) implements its semantics; downstream
// Catalyst lowering treats it as an ordinary named custom gate.
static Value resetMultilevel(OpBuilder &b, Location loc, Value q)
{
    auto op = CustomOp::create(b, loc, "PurlResetMultilevel", ValueRange{q},
                               ValueRange{}, ValueRange{}, ValueRange{});
    return op.getOutQubits()[0];
}

// Naive binary reset: measure + conditional-X to |0>. Cannot clear |2> leakage --
// kept only for the --purl-lower-renew=legacy-binary-reset ablation.
static Value resetBinary(OpBuilder &b, Location loc, Value q)
{
    Type qT = q.getType(), i1 = b.getI1Type();
    auto m = MeasureOp::create(b, loc, i1, qT, q, IntegerAttr());
    return guarded(b, loc, m.getMres(), m.getOutQubit(),
                   [&](OpBuilder &gb, Value in) { return gate(gb, loc, "PauliX", in); });
}

// Reset a wire using the mode selected by the --legacy-binary-reset ablation flag.
static Value resetWire(OpBuilder &b, Location loc, Value q, bool legacyBinary)
{
    return legacyBinary ? resetBinary(b, loc, q) : resetMultilevel(b, loc, q);
}

// REFRESH (gamma=1): for each active wire, measure (end segment) + reset to |0> +
// replay the captured |psi0> prep region. Weight-free; the expval upstream is
// untouched. The prep region takes one block argument per active wire and yields
// one re-prepared qubit per active wire.
static void lowerRefresh(RenewOp op, bool legacyBinary)
{
    OpBuilder b(op);
    Location loc = op.getLoc();

    SmallVector<Value> reset;
    for (Value a : op.getActives())
        reset.push_back(resetWire(b, loc, a, legacyBinary));

    // inline the prep region on the reset wires: clone its body mapping each region
    // block argument to its reset qubit, then take the yielded prepared qubits.
    Block &blk = op.getPrep().front();
    IRMapping map;
    for (unsigned i = 0; i < blk.getNumArguments(); ++i)
        map.map(blk.getArgument(i), reset[i]);
    for (Operation &o : blk.without_terminator())
        b.clone(o, map);
    auto y = cast<YieldOp>(blk.getTerminator());

    for (unsigned i = 0; i < op.getOutActives().size(); ++i)
        op.getOutActives()[i].replaceAllUsesWith(map.lookupOrDefault(y.getQubits()[i]));
    op.erase();
}

// MIGRATE (gamma=1): for each (active, partner) pair, SWAP the active state onto
// the fresh partner (three CNOTs) and reset the vacated wire. After the SWAP the
// state physically lives on the partner wire; it is returned as out_active so the
// carry slot keeps holding the state, and the vacated (now |0>) wire is reset and
// returned as out_partner. The state moves WITHOUT being measured/re-prepared, and
// carrier-stuck leakage stays behind on the reset wire. expval is intact.
static void lowerMigrate(RenewOp op, bool legacyBinary)
{
    OpBuilder b(op);
    Location loc = op.getLoc();

    auto cnot = [&](Value cq, Value tq) -> std::pair<Value, Value> {
        auto c = CustomOp::create(b, loc, "CNOT", ValueRange{cq, tq}, ValueRange{},
                                  ValueRange{}, ValueRange{});
        auto outs = c.getOutQubits();
        return {outs[0], outs[1]};
    };

    for (unsigned i = 0; i < op.getActives().size(); ++i) {
        Value live = op.getActives()[i];
        Value partner = op.getPartners()[i];
        auto [x1, y1] = cnot(live, partner);  // CNOT(live, partner)
        auto [y2, x2] = cnot(y1, x1);         // CNOT(partner, live)
        auto [x3, y3] = cnot(x2, y2);         // CNOT(live, partner)
        // x3 holds |0> (old live wire), y3 holds the migrated state (old partner)
        op.getOutActives()[i].replaceAllUsesWith(y3);
        op.getOutPartners()[i].replaceAllUsesWith(resetWire(b, loc, x3, legacyBinary));
    }
    op.erase();
}

struct LowerRenewPass : impl::LowerRenewPassBase<LowerRenewPass> {
    using LowerRenewPassBase::LowerRenewPassBase;

    void runOnOperation() final
    {
        // collect first: we erase each op as we expand it.
        SmallVector<RenewOp> ops;
        getOperation()->walk([&](RenewOp op) { ops.push_back(op); });
        for (RenewOp op : ops) {
            if (op.getStrategy() == Strategy::refresh)
                lowerRefresh(op, legacyBinaryReset);
            else
                lowerMigrate(op, legacyBinaryReset);
        }
    }
};

} // namespace
} // namespace purl
} // namespace catalyst
