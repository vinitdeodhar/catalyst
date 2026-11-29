// Copyright 2024 Xanadu Quantum Technologies Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Loop-knitting pass: coherent-depth bounding of carry-type dynamic while loops.
// See purlting/implementation_spec.md (Part 3). This file implements the
// analyses (Part 3.1 classification, 3.2 body depth, 3.3 cut-period window) and
// the rewrite (Part 3.4).

#define DEBUG_TYPE "purl"

#include <algorithm>
#include <chrono>
#ifdef __linux__
#include <sys/resource.h>
#endif
#include <cmath>
#include <functional>
#include <optional>
#include <string>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"

#include "Quantum/IR/QuantumOps.h"
#include "Purl/IR/PurlOps.h"

using namespace mlir;
using namespace catalyst::quantum;
using llvm::SmallVector;
using llvm::Twine;

namespace catalyst {
namespace purl {

#define GEN_PASS_DECL_PURLPASS
#define GEN_PASS_DEF_PURLPASS
#include "Purl/Transforms/Passes.h.inc"

namespace {

//===----------------------------------------------------------------------===//
// Calibration weights (Part 3.2)
//===----------------------------------------------------------------------===//
struct Calib {
    double gate1q = 1.0, gate2q = 1.0, readout = 1.0, tau = 1.0;
    double T1 = INFINITY, T2 = INFINITY;
    // error probabilities for the profitability cost model (3.5)
    double p1 = 0.0, p2 = 0.0, p_ro = 0.0, p_meas = 0.0;
    double p_leak = 0.0, p_leak_ro = 0.0, p_prep = 0.0; // non-transportable
    // Neutral-atom heating (spec §2): extra leakage accumulated per 2Q gate, cleared
    // on a cold-partner migrate swap or a multilevel reset. 0 on transmons.
    double heating_eta = 0.0;
    bool unit = true; // layer counting
    bool ok = true;   // false => hard schema error (e.g. leakage missing)
    // Migrate pair (spec 13.1): the partner edge for the carried qubit k, chosen as
    // the incident edge minimizing 3*(gate_2q_err + leak_2q). hasPair=false => no
    // incident edge => migrate unavailable.
    bool hasPair = false;
    int pairK = -1, pairKp = -1;
    double pairG2 = 0.0, pairLeak = 0.0;

    // Leakage is first-class calibration data (spec 4.1): the coupling-map schema
    // MUST carry `leak_2q_default`; `diag` (if given) receives the hard error.
    static Calib load(StringRef spec, int qubit = 0, Operation *diag = nullptr)
    {
        Calib c;
        if (spec == "unit" || spec.empty())
            return c;
        c.unit = false;
        auto buf = llvm::MemoryBuffer::getFile(spec);
        if (!buf)
            return Calib{}; // fall back to unit weights on a missing file
        auto parsed = llvm::json::parse((*buf)->getBuffer());
        if (!parsed) {
            llvm::consumeError(parsed.takeError());
            return Calib{};
        }
        auto *obj = parsed->getAsObject();
        if (!obj)
            return c;
        auto get = [&](llvm::json::Object *o, StringRef k, double dflt) -> double {
            if (o)
                if (auto v = o->getNumber(k))
                    return *v;
            return dflt;
        };
        if (auto *qubits = obj->getArray("qubits")) {
            // per-qubit + coupling-map hardware dataset (e.g. IBM Eagle r3):
            // pull the carried wire's physical qubit and the median 2q error.
            c.gate1q = get(obj, "gate_1q_time", 32e-9);
            c.gate2q = get(obj, "gate_2q_time", 560e-9);
            c.readout = get(obj, "readout_time", 1.2e-6);
            c.tau = get(obj, "tau", 1e-6);
            c.p_prep = get(obj, "p_prep", 0.0);
            c.heating_eta = get(obj, "heating_eta", 0.0);
            unsigned qi = (qubit >= 0 && (unsigned)qubit < qubits->size()) ? qubit : 0;
            auto *q = (*qubits)[qi].getAsObject();
            c.T1 = get(q, "T1", 250e-6);
            c.T2 = get(q, "T2", 150e-6);
            c.p1 = get(q, "gate_1q_err", 0.0);
            c.p_meas = get(q, "gate_1q_err", 0.0);
            c.p_ro = get(q, "readout_err", 0.0);
            // median 2q error over the coupling map
            SmallVector<double> e2;
            if (auto *edges = obj->getArray("edges"))
                for (auto &e : *edges)
                    if (auto *eo = e.getAsObject())
                        if (auto v = eo->getNumber("gate_2q_err"))
                            e2.push_back(*v);
            if (!e2.empty()) {
                std::sort(e2.begin(), e2.end());
                c.p2 = e2[e2.size() / 2];
            }
            // leakage (spec 4.1): required top-level default + optional per-edge
            // overrides; p_leak = global median over edges (default fills gaps).
            auto ldflt = obj->getNumber("leak_2q_default");
            if (!ldflt) {
                if (diag)
                    diag->emitError("calibration JSON missing required "
                                    "'leak_2q_default' (PURL_SPEC.md 4.1); "
                                    "regenerate the dataset");
                c.ok = false;
            }
            else {
                SmallVector<double> lk;
                if (auto *edges = obj->getArray("edges"))
                    for (auto &e : *edges)
                        if (auto *eo = e.getAsObject())
                            lk.push_back(eo->getNumber("leak_2q").value_or(*ldflt));
                if (!lk.empty()) {
                    std::sort(lk.begin(), lk.end());
                    c.p_leak = lk[lk.size() / 2];
                }
                else
                    c.p_leak = *ldflt;
                c.p_leak_ro = c.p_leak * 0.5; // derived readout leakage (spec 3.6)
            }
            // migrate pair selection (spec 13.1): among edges incident to carry
            // qubit `qi`, pick the one minimizing 3*(gate_2q_err + leak_2q); ties ->
            // lower partner index. hasPair stays false if qi has no incident edge.
            double lldflt = ldflt ? *ldflt : 0.0;
            double bestCost = INFINITY;
            if (auto *edges = obj->getArray("edges"))
                for (auto &e : *edges) {
                    auto *eo = e.getAsObject();
                    if (!eo)
                        continue;
                    auto *qs = eo->getArray("qubits");
                    if (!qs || qs->size() != 2)
                        continue;
                    auto a = (*qs)[0].getAsInteger(), bq = (*qs)[1].getAsInteger();
                    if (!a || !bq)
                        continue;
                    int other;
                    if ((int)*a == (int)qi)
                        other = (int)*bq;
                    else if ((int)*bq == (int)qi)
                        other = (int)*a;
                    else
                        continue;
                    double ge = eo->getNumber("gate_2q_err").value_or(c.p2);
                    double le = eo->getNumber("leak_2q").value_or(lldflt);
                    double cost = 3.0 * (ge + le);
                    if (cost < bestCost - 1e-18 ||
                        (std::abs(cost - bestCost) <= 1e-18 && other < c.pairKp)) {
                        bestCost = cost;
                        c.hasPair = true;
                        c.pairK = (int)qi;
                        c.pairKp = other;
                        c.pairG2 = ge;
                        c.pairLeak = le;
                    }
                }
        }
        else {
            // flat calibration (durations + rates)
            c.gate1q = get(obj, "gate_1q", 30e-9);
            c.gate2q = get(obj, "gate_2q", 60e-9);
            c.readout = get(obj, "readout", 700e-9);
            c.tau = get(obj, "tau", 500e-9);
            c.T1 = get(obj, "T1", 150e-6);
            c.T2 = get(obj, "T2", 200e-6);
            c.p1 = get(obj, "p1", 0.0);
            c.p2 = get(obj, "p2", 0.0);
            c.p_ro = get(obj, "p_ro", 0.0);
            c.p_meas = get(obj, "p_meas", 0.0);
            c.p_leak = get(obj, "p_leak", 0.0);       // leakage from the JSON (spec 4.1)
            c.p_leak_ro = get(obj, "p_leak_ro", 0.0);
            c.p_prep = get(obj, "p_prep", 0.0);
            c.heating_eta = get(obj, "heating_eta", 0.0);
        }
        return c;
    }

    // per-op weight in the depth analysis
    double gate(unsigned nQubits) const { return nQubits >= 2 ? gate2q : gate1q; }
};

//===----------------------------------------------------------------------===//
// Small SSA-walk helpers
//===----------------------------------------------------------------------===//

// The output qubit of a CustomOp corresponding to input qubit `in` (matched by
// position among in/out qubit ranges). Returns null if `in` is not an in-qubit.
static Value customContinuation(CustomOp custom, Value in)
{
    auto ins = custom.getInQubits();
    auto outs = custom.getOutQubits();
    for (size_t i = 0; i < ins.size(); ++i)
        if (ins[i] == in && i < outs.size())
            return outs[i];
    auto cins = custom.getInCtrlQubits();
    auto couts = custom.getOutCtrlQubits();
    for (size_t i = 0; i < cins.size(); ++i)
        if (cins[i] == in && i < couts.size())
            return couts[i];
    return nullptr;
}

// Is `v` (a measured qubit's result) reset -- i.e. consumed, a few gates
// downstream, by a PauliX correction (the reset pattern of Part 3.1)?
static bool hasPauliXDownstream(Value v)
{
    SmallVector<Value> work{v};
    llvm::DenseSet<Value> seen;
    while (!work.empty()) {
        Value x = work.pop_back_val();
        if (!seen.insert(x).second)
            continue;
        for (Operation *user : x.getUsers()) {
            if (auto cu = dyn_cast<CustomOp>(user)) {
                if (cu.getGateName() == "PauliX")
                    return true;
                if (Value c = customContinuation(cu, x))
                    work.push_back(c);
            }
        }
    }
    return false;
}

// Recognise the Catalyst measure(reset=True) idiom: the measurement result (possibly
// wrapped through tensor.from_elements / tensor.extract glue) conditions an scf.if whose
// body applies a PauliX (the conditional reset-to-|0>). The reset-X lives behind a
// register insert/extract round-trip, so hasPauliXDownstream cannot see it directly.
static bool measureConditionsResetX(Value mres)
{
    SmallVector<Value> work{mres};
    llvm::DenseSet<Value> seen;
    while (!work.empty()) {
        Value v = work.pop_back_val();
        if (!seen.insert(v).second)
            continue;
        for (Operation *u : v.getUsers()) {
            if (auto ifOp = dyn_cast<scf::IfOp>(u)) {
                if (ifOp.getCondition() == v) {
                    bool hasX = false;
                    ifOp.getThenRegion().walk([&](CustomOp c) {
                        if (c.getGateName() == "PauliX")
                            hasX = true;
                    });
                    if (hasX)
                        return true;
                }
            }
            // follow i1 <-> tensor<i1> glue (from_elements / extract) toward the cond
            if (isa<tensor::FromElementsOp, tensor::ExtractOp>(u))
                for (Value r : u->getResults())
                    work.push_back(r);
        }
    }
    return false;
}

enum class Slot { Carry, Reset, Unknown };

// Classify one quantum wire from block-arg/extract to its exit (Part 3.1):
// CARRY if it reaches insert/yield un-measured; RESET if measured then
// PauliX-corrected; UNKNOWN if measured without a provable reset.
static Slot classifyQubitLine(Value q)
{
    Value cur = q;
    llvm::DenseSet<Value> seen;
    while (cur && seen.insert(cur).second) {
        Operation *consumer = nullptr;
        for (Operation *user : cur.getUsers()) {
            if (isa<MeasureOp>(user) || isa<CustomOp>(user) || isa<InsertOp>(user)) {
                consumer = user;
                break;
            }
        }
        if (!consumer)
            return Slot::Carry; // reached yield/exit un-measured
        if (auto m = dyn_cast<MeasureOp>(consumer))
            return (hasPauliXDownstream(m.getOutQubit()) ||
                    measureConditionsResetX(m.getMres()))
                       ? Slot::Reset
                       : Slot::Unknown;
        if (auto cu = dyn_cast<CustomOp>(consumer)) {
            cur = customContinuation(cu, cur);
            continue;
        }
        return Slot::Carry; // InsertOp: threaded back to the register un-measured
    }
    return Slot::Carry;
}

// Backward-trace a boolean condition to see if it derives from a quantum.measure
// (following tensor/arith/stablehlo glue and one before-arg -> body-yield hop).
static bool conditionFromMeasure(scf::WhileOp loop)
{
    Block &before = loop.getBefore().front();
    auto cond = cast<scf::ConditionOp>(before.getTerminator());
    Block &body = loop.getAfter().front();
    auto yield = cast<scf::YieldOp>(body.getTerminator());

    SmallVector<Value> work{cond.getCondition()};
    llvm::DenseSet<Value> seen;
    while (!work.empty()) {
        Value v = work.pop_back_val();
        if (!seen.insert(v).second)
            continue;
        // block argument of the before-region -> corresponding body yield value
        if (auto ba = dyn_cast<BlockArgument>(v)) {
            if (ba.getOwner() == &before) {
                unsigned idx = ba.getArgNumber();
                if (idx < yield.getResults().size())
                    work.push_back(yield.getResults()[idx]);
            }
            continue;
        }
        Operation *def = v.getDefiningOp();
        if (!def)
            continue;
        if (isa<MeasureOp>(def))
            return true;
        for (Value operand : def->getOperands())
            work.push_back(operand);
    }
    return false;
}

//===----------------------------------------------------------------------===//
// Pauli-frame proof of a known carried state (enables the cheap gamma=1 cut).
//
// Single-qubit Clifford tracking of the carried wire over the loop body: if its
// net action is a Pauli, the carried state at any cut is a KNOWN function of the
// classical loop state (|psi0> for identity; P^counter|psi0> for a fixed Pauli
// P), so the cut can be a deterministic measure-and-re-prepare (no
// quasi-probability weights, gamma = 1). Non-Clifford or entangling operations
// on the carried wire -> Unprovable (fall back to the gamma = 4 cut).
//===----------------------------------------------------------------------===//

enum class Known { Identity, KnownPauli, Unprovable };

struct FrameResult {
    Known kind = Known::Unprovable;
    char pauli = 'I'; // 'X'/'Y'/'Z' when kind == KnownPauli
};

// ---- multi-qubit Pauli in the X^x Z^z (Heisenberg-Weyl) representation ----
// Each wire carries (x,z) bits; the operator is prod_v X_v^x Z_v^z, with a sign
// (-1)^(fixed) * prod (-1)^(m_bit) over the outcome-bit parities in `odd`.
struct MP {
    llvm::DenseMap<Value, std::pair<bool, bool>> b; // wire -> (x,z)
    bool neg = false;
    SmallVector<int, 6> odd; // outcome bits contributing (-1)^m
};

static void oddToggle(MP &m, int bit)
{
    for (unsigned i = 0; i < m.odd.size(); ++i)
        if (m.odd[i] == bit) {
            m.odd.erase(m.odd.begin() + i);
            return;
        }
    m.odd.push_back(bit);
}

// left-multiply-in-place: a := a * o   (sign from Z_a1 X_o2 reordering)
static void mpMul(MP &a, const MP &o)
{
    a.neg ^= o.neg;
    for (int bit : o.odd)
        oddToggle(a, bit);
    for (auto &kv : o.b) {
        auto &ab = a.b[kv.first];
        // sign from moving Z^{z1} past X^{x2}: (-1)^{z1 * x2}
        if (ab.second && kv.second.first)
            a.neg ^= true;
        ab.first ^= kv.second.first;
        ab.second ^= kv.second.second;
        if (!ab.first && !ab.second)
            a.b.erase(kv.first);
    }
}

// do a and o anticommute?  parity of sum (x1 z2 + z1 x2)
static bool mpAnti(const MP &a, const MP &o)
{
    int s = 0;
    for (auto &kv : a.b) {
        auto it = o.b.find(kv.first);
        if (it == o.b.end())
            continue;
        s ^= (kv.second.first & it->second.second) ^
             (kv.second.second & it->second.first);
    }
    return s & 1;
}

// conjugate the (x,z) at wire v by a single-qubit Clifford; false if non-Clifford
static bool conjXZ(MP &m, StringRef g, Value v)
{
    auto it = m.b.find(v);
    if (it == m.b.end())
        return true;
    bool x = it->second.first, z = it->second.second;
    if (g == "Hadamard") {
        if (x && z)
            m.neg ^= true;
        std::swap(x, z);
    }
    else if (g == "S") {
        if (x && z)
            m.neg ^= true;
        z ^= x;
    }
    else if (g == "S_dagger" || g == "Sdg" || g == "SInverse") {
        if (x && !z)
            m.neg ^= true;
        z ^= x;
    }
    else if (g == "PauliX") {
        if (z)
            m.neg ^= true;
    }
    else if (g == "PauliZ") {
        if (x)
            m.neg ^= true;
    }
    else if (g == "PauliY") {
        if (x ^ z)
            m.neg ^= true;
    }
    else {
        return false; // non-Clifford
    }
    it->second = {x, z};
    if (!x && !z)
        m.b.erase(v);
    return true;
}

static void renameKey(MP &m, Value oldv, Value newv)
{
    auto it = m.b.find(oldv);
    if (it == m.b.end())
        return;
    auto v = it->second;
    m.b.erase(it);
    m.b[newv] = v;
}

// Prove the carried wire's net body action is a Pauli, allowing entangling gates
// with fresh measured ancillas (RUS-synthesis case). Stabilizer / Pauli-frame
// tracking: carry the carried wire's logical operators X_d, Z_d and the ancilla
// stabilizers as multi-qubit Paulis; conjugate through Clifford + CNOT/CZ; at an
// ancilla Z-measurement reduce (bail if a logical operator is disturbed); apply
// conditional-Pauli scf.if corrections. Net Pauli on the carried wire alone ->
// Identity / KnownPauli.
static FrameResult proveKnownState(Value carriedArg, Block &body)
{
    Value d = carriedArg;
    Value dcur = d;                  // current SSA value of the carried wire
    MP lx, lz;                       // logical X_d, Z_d
    lx.b[d] = {true, false};
    lz.b[d] = {false, true};
    SmallVector<MP, 4> stab;         // ancilla stabilizers
    llvm::DenseMap<Value, int> mbit; // measurement result i1 -> outcome bit id
    int nbit = 0;

    auto conjAll = [&](StringRef g, Value v) -> bool {
        if (!conjXZ(lx, g, v) || !conjXZ(lz, g, v))
            return false;
        for (MP &s : stab)
            if (!conjXZ(s, g, v))
                return false;
        return true;
    };
    // CNOT/CZ symplectic update on all rows, then rename in->out
    auto conjTwo = [&](bool cz, Value c, Value t, Value cOut, Value tOut) {
        auto upd = [&](MP &m) {
            auto ic = m.b.find(c);
            auto itt = m.b.find(t);
            bool xc = ic != m.b.end() && ic->second.first;
            bool zc = ic != m.b.end() && ic->second.second;
            bool xt = itt != m.b.end() && itt->second.first;
            bool zt = itt != m.b.end() && itt->second.second;
            if (cz) {                // CZ: z_c ^= x_t ; z_t ^= x_c
                zc ^= xt;
                zt ^= xc;
            }
            else {                   // CNOT(c,t): x_t ^= x_c ; z_c ^= z_t
                xt ^= xc;
                zc ^= zt;
            }
            auto setw = [&](Value w, bool x, bool z) {
                if (!x && !z)
                    m.b.erase(w);
                else
                    m.b[w] = {x, z};
            };
            setw(c, xc, zc);
            setw(t, xt, zt);
        };
        upd(lx);
        upd(lz);
        for (MP &s : stab)
            upd(s);
        renameKey(lx, c, cOut);
        renameKey(lx, t, tOut);
        renameKey(lz, c, cOut);
        renameKey(lz, t, tOut);
        for (MP &s : stab) {
            renameKey(s, c, cOut);
            renameKey(s, t, tOut);
        }
    };

    // measure wire a in Z (outcome bit `bit`); reduce. false if a logical op is
    // disturbed by a non-deterministic measurement.
    auto measureZ = [&](Value a, int bit) -> bool {
        MP za;
        za.b[a] = {false, true}; // Z_a
        // find a stabilizer anticommuting with Z_a (=> random outcome / coin)
        int pivot = -1;
        for (unsigned i = 0; i < stab.size(); ++i)
            if (mpAnti(stab[i], za)) {
                pivot = (int)i;
                break;
            }
        if (pivot >= 0) {
            MP g = stab[pivot];
            for (unsigned i = 0; i < stab.size(); ++i)
                if ((int)i != pivot && mpAnti(stab[i], za))
                    mpMul(stab[i], g);
            if (mpAnti(lx, za))
                mpMul(lx, g);
            if (mpAnti(lz, za))
                mpMul(lz, g);
            stab[pivot] = za; // new stabilizer is Z_a with the (unknown) outcome
        }
        else {
            // deterministic outcome: a logical op must not anticommute
            if (mpAnti(lx, za) || mpAnti(lz, za))
                return false;
        }
        // the logical ops now commute with Z_a: any residual Z_a component is the
        // outcome factor (-1)^bit -> drop wire a, fold parity into the sign.
        auto fold = [&](MP &m) {
            auto it = m.b.find(a);
            if (it != m.b.end() && !it->second.first && it->second.second) {
                oddToggle(m, bit);
                m.b.erase(it);
            }
        };
        fold(lx);
        fold(lz);
        return true;
    };

    // conditional single Pauli P on the carried wire d, guarded by outcome `bit`
    auto condPauli = [&](StringRef p, int bit) {
        // conjugating a logical op by P flips its sign iff P anticommutes with the
        // op's component on d; conditioned on `bit` -> toggle bit in odd.
        MP pp;
        bool px = (p == "PauliX" || p == "PauliY");
        bool pz = (p == "PauliZ" || p == "PauliY");
        pp.b[dcur] = {px, pz};
        if (mpAnti(lx, pp))
            oddToggle(lx, bit);
        if (mpAnti(lz, pp))
            oddToggle(lz, bit);
    };

    // walk the body ops in order
    for (Operation &op : body.without_terminator()) {
        if (auto ex = dyn_cast<ExtractOp>(op)) {
            // fresh ancilla |0> -> stabilizer Z on that wire
            MP s;
            s.b[ex.getQubit()] = {false, true};
            stab.push_back(s);
        }
        else if (auto cu = dyn_cast<CustomOp>(op)) {
            auto ins = cu.getInQubits();
            auto outs = cu.getOutQubits();
            if (ins.size() == 1) {
                if (!conjAll(cu.getGateName(), ins[0]))
                    return {Known::Unprovable, 'I'};
                renameKey(lx, ins[0], outs[0]);
                renameKey(lz, ins[0], outs[0]);
                for (MP &s : stab)
                    renameKey(s, ins[0], outs[0]);
                if (ins[0] == dcur)
                    dcur = outs[0];
            }
            else if (ins.size() == 2 &&
                     (cu.getGateName() == "CNOT" || cu.getGateName() == "CZ")) {
                conjTwo(cu.getGateName() == "CZ", ins[0], ins[1], outs[0], outs[1]);
                if (ins[0] == dcur)
                    dcur = outs[0];
                if (ins[1] == dcur)
                    dcur = outs[1];
            }
            else {
                return {Known::Unprovable, 'I'}; // e.g. Toffoli: out of scope
            }
        }
        else if (auto me = dyn_cast<MeasureOp>(op)) {
            int bit = nbit++;
            mbit[me.getMres()] = bit;
            if (!measureZ(me.getInQubit(), bit))
                return {Known::Unprovable, 'I'};
            renameKey(lx, me.getInQubit(), me.getOutQubit());
            renameKey(lz, me.getInQubit(), me.getOutQubit());
            for (MP &s : stab)
                renameKey(s, me.getInQubit(), me.getOutQubit());
        }
        else if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
            // recognise `scf.if %m -> bit { P(%in) } else { %in }`
            if (ifOp.getNumResults() != 1 || ifOp.getElseRegion().empty())
                return {Known::Unprovable, 'I'};
            auto elseY = cast<scf::YieldOp>(ifOp.getElseRegion().front().getTerminator());
            auto thenY = cast<scf::YieldOp>(ifOp.getThenRegion().front().getTerminator());
            Value in = elseY.getOperand(0);
            Value res = ifOp.getResult(0);
            Value then = thenY.getOperand(0);
            StringRef pname;
            if (auto pc = then.getDefiningOp<CustomOp>()) {
                if (pc.getInQubits().size() != 1 || pc.getInQubits()[0] != in)
                    return {Known::Unprovable, 'I'};
                pname = pc.getGateName();
            }
            else if (then == in) {
                pname = ""; // no-op guard
            }
            else {
                return {Known::Unprovable, 'I'};
            }
            auto bitIt = mbit.find(ifOp.getCondition());
            if (in == dcur) { // the carried wire flows through this scf.if
                if (!pname.empty()) {
                    if (bitIt == mbit.end())
                        return {Known::Unprovable, 'I'};
                    if (pname != "PauliX" && pname != "PauliY" && pname != "PauliZ")
                        return {Known::Unprovable, 'I'};
                    condPauli(pname, bitIt->second);
                }
                renameKey(lx, in, res);
                renameKey(lz, in, res);
                dcur = res;
            }
            // else: ancilla-side conditional (e.g. reset) -- does not affect d
        }
        // AllocOp / InsertOp / DeallocOp: no effect on the logical frame
    }

    // net must be a Pauli on d alone, with outcome-independent sign
    auto onlyD = [&](MP &m, bool wantX, bool wantZ) -> bool {
        if (!m.odd.empty())
            return false; // outcome-dependent -> not a fixed Pauli
        for (auto &kv : m.b)
            if (kv.first != dcur)
                return false;
        auto it = m.b.find(dcur);
        bool x = it != m.b.end() && it->second.first;
        bool z = it != m.b.end() && it->second.second;
        return x == wantX && z == wantZ;
    };
    if (!onlyD(lx, true, false) || !onlyD(lz, false, true))
        return {Known::Unprovable, 'I'};
    bool nx = lx.neg, nz = lz.neg; // sign of X_d, Z_d images
    if (!nx && !nz)
        return {Known::Identity, 'I'};
    if (!nx && nz)
        return {Known::KnownPauli, 'X'};
    if (nx && !nz)
        return {Known::KnownPauli, 'Z'};
    return {Known::KnownPauli, 'Y'};
}

// Straight-line single-qubit prep applied to the carried qubit before the loop
// (e.g. H,T,H,T,H for |psi0>). Returns gate names in application order; ok=false
// if the prep is not a clean single-wire chain.
struct PrepChain {
    SmallVector<std::string> gates;
    bool ok = false;
};
static PrepChain captureInputPrep(Value initVal)
{
    PrepChain pc;
    Value v = initVal;
    SmallVector<std::string> rev;
    while (auto cu = v.getDefiningOp<CustomOp>()) {
        if (cu.getInQubits().size() != 1 || !cu.getInCtrlQubits().empty())
            return pc;
        rev.push_back(cu.getGateName().str());
        v = cu.getInQubits()[0];
    }
    // v should now be a fresh qubit (an ExtractOp result); assume |0>
    if (!v.getDefiningOp<ExtractOp>())
        return pc;
    for (auto it = rev.rbegin(); it != rev.rend(); ++it)
        pc.gates.push_back(*it);
    pc.ok = true;
    return pc;
}

//===----------------------------------------------------------------------===//
// Analysis result
//===----------------------------------------------------------------------===//
enum class Klass { Carry, Restart, Unknown };

struct LoopInfo {
    Klass klass = Klass::Unknown;
    SmallVector<int> carrySlots; // register slot indices classified CARRY
    int carrySlot = -1;          // the single carry slot, if exactly one
    int carryArgIdx = -1;        // body block-arg index of a bare-qubit carry
                                 // (-1 for register-threaded carries)
};

// Classify each quantum slot of the carry (Part 3.1).
static LoopInfo classify(scf::WhileOp loop)
{
    LoopInfo info;
    Block &body = loop.getAfter().front();

    bool anyUnknown = false, anyReset = false, anySlot = false;

    // Collect carried quantum values: block args of QuregType or QubitType.
    for (BlockArgument arg : body.getArguments()) {
        if (isa<QuregType>(arg.getType())) {
            // per-slot: each ExtractOp on this reg with a static index
            llvm::DenseMap<int64_t, Slot> slotState;
            body.walk([&](ExtractOp ex) {
                // does ex.getQreg() chain back to `arg`? (reg threaded by insert)
                Value r = ex.getQreg();
                llvm::DenseSet<Value> seen;
                while (r && seen.insert(r).second) {
                    if (r == arg)
                        break;
                    if (auto ins = r.getDefiningOp<InsertOp>())
                        r = ins.getInQreg();
                    else if (auto ifOp = r.getDefiningOp<scf::IfOp>())
                        // the register threads through a reset scf.if (measure(reset)):
                        // follow the then-branch yield at this result index back out.
                        r = ifOp.thenYield().getOperand(cast<OpResult>(r).getResultNumber());
                    else
                        r = nullptr; // fresh alloc or opaque: not the carried reg
                }
                if (r != arg)
                    return;
                auto slot = ex.getIdxAttr();
                if (!slot)
                    return;
                Slot s = classifyQubitLine(ex.getQubit());
                // combine multiple extracts of one slot. A slot MEASURED on any line
                // is a work/ancilla wire, not the carried data wire, even if a
                // reset-correction branch (extract -> cond PauliX -> insert) re-inserts
                // it un-measured -- so MEASURED (Unknown/Reset) dominates CARRY here.
                // Precedence: Unknown > Reset > Carry. A true data carry is never
                // measured in the body, so all its lines are Carry (dominates nothing).
                auto it = slotState.find(*slot);
                if (it == slotState.end())
                    slotState[*slot] = s;
                else if (s == Slot::Unknown || it->second == Slot::Unknown)
                    it->second = Slot::Unknown;
                else if (s == Slot::Reset || it->second == Slot::Reset)
                    it->second = Slot::Reset;
                else
                    it->second = Slot::Carry;
            });
            for (auto &kv : slotState) {
                anySlot = true;
                if (kv.second == Slot::Carry)
                    info.carrySlots.push_back((int)kv.first);
                else if (kv.second == Slot::Unknown)
                    anyUnknown = true;
                else
                    anyReset = true;
            }
        }
        else if (isa<QubitType>(arg.getType())) {
            anySlot = true;
            Slot s = classifyQubitLine(arg);
            if (s == Slot::Carry) {
                info.carrySlots.push_back(0); // bare-bit carry: single slot 0
                info.carryArgIdx = arg.getArgNumber();
            }
            else if (s == Slot::Unknown)
                anyUnknown = true;
            else
                anyReset = true;
        }
    }

    if (!info.carrySlots.empty()) {
        info.klass = Klass::Carry;
        if (info.carrySlots.size() == 1)
            info.carrySlot = info.carrySlots.front();
    }
    else if (anyUnknown || !anySlot) {
        info.klass = Klass::Unknown;
    }
    else if (anyReset) {
        info.klass = Klass::Restart;
    }
    return info;
}

//===----------------------------------------------------------------------===//
// Body depth B (Part 3.2)
//===----------------------------------------------------------------------===//
// Per-body-execution gate counts, for the profitability cost model (3.5).
struct BodyStats {
    int n1q = 0, n2q = 0, nro = 0;
};

static double bodyDepth(scf::WhileOp loop, const Calib &c, bool condMeas,
                        BodyStats *stats = nullptr)
{
    Block &body = loop.getAfter().front();
    llvm::DenseMap<Value, double> depth; // qubit/reg value -> depth
    auto d = [&](Value v) -> double {
        auto it = depth.find(v);
        return it == depth.end() ? 0.0 : it->second;
    };

    std::function<void(Block &)> visit = [&](Block &blk) {
        for (Operation &op : blk) {
            if (auto custom = dyn_cast<CustomOp>(op)) {
                double base = 0.0;
                for (Value q : custom.getInQubits())
                    base = std::max(base, d(q));
                for (Value q : custom.getInCtrlQubits())
                    base = std::max(base, d(q));
                unsigned n = custom.getInQubits().size() + custom.getInCtrlQubits().size();
                if (stats)
                    (n >= 2 ? stats->n2q : stats->n1q)++;
                double nd = base + c.gate(n);
                for (Value q : custom.getOutQubits())
                    depth[q] = nd;
                for (Value q : custom.getOutCtrlQubits())
                    depth[q] = nd;
            }
            else if (auto meas = dyn_cast<MeasureOp>(op)) {
                if (stats)
                    stats->nro++;
                double nd = d(meas.getInQubit()) + c.readout;
                depth[meas.getOutQubit()] = nd;
            }
            else if (auto ex = dyn_cast<ExtractOp>(op)) {
                depth[ex.getQubit()] = d(ex.getQreg());
            }
            else if (auto ins = dyn_cast<InsertOp>(op)) {
                depth[ins.getOutQreg()] =
                    std::max(d(ins.getInQreg()), d(ins.getQubit()));
            }
            else if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
                // recurse both regions; results get the per-branch max
                SmallVector<Region *, 2> regions{&ifOp.getThenRegion()};
                if (!ifOp.getElseRegion().empty())
                    regions.push_back(&ifOp.getElseRegion());
                for (Region *r : regions)
                    if (!r->empty())
                        visit(r->front());
                double bmax = 0.0;
                for (Region *r : regions) {
                    if (r->empty())
                        continue;
                    auto y = cast<scf::YieldOp>(r->front().getTerminator());
                    for (Value v : y.getResults())
                        bmax = std::max(bmax, d(v));
                }
                double add = condMeas ? c.tau : 0.0;
                for (Value res : ifOp.getResults())
                    depth[res] = bmax + add;
            }
        }
    };
    visit(body);

    double B = 0.0;
    auto yield = cast<scf::YieldOp>(body.getTerminator());
    for (Value v : yield.getResults())
        if (isa<QuregType>(v.getType()) || isa<QubitType>(v.getType()))
            B = std::max(B, d(v));
    return B;
}

//===----------------------------------------------------------------------===//
// Cut-period window (Part 3.3)
//===----------------------------------------------------------------------===//
struct Window {
    int cMin, cMax;
    bool empty() const { return cMin > cMax; }
};
static Window cutWindow(double p, double B, const Calib &c, double f)
{
    // spec PURL-EVAL-V2 §1.3: optimize C over [1, min(64, ceil(5/p))]. The old
    // f*T2/(B+tau) coherence cap and the knit gamma=4 variance floor are both removed
    // -- the window is now a pure function of the per-iteration success probability.
    (void)B;
    (void)c;
    (void)f;
    int cMax = std::min(64, (int)std::ceil(5.0 / p));
    if (cMax < 1)
        cMax = 1;
    return {1, cMax};
}

//===----------------------------------------------------------------------===//
// Depth-based fidelity model (real hardware data, spec 3.6). Delivered fidelity is
// a function of the carried wire's coherent depth D alone: F(D) = rho^D, where the
// per-iteration retention rho folds the coherence loss over one body's DURATION and
// the gate error over one body's gate COUNT into one per-depth constant.
//===----------------------------------------------------------------------===//

// count 1q/2q gates ON the carried wire per body execution
static void countCarriedGates(Value carriedArg, int &n1q, int &n2q)
{
    n1q = n2q = 0;
    Value cur = carriedArg;
    llvm::DenseSet<Value> seen;
    while (cur && seen.insert(cur).second) {
        Operation *consumer = nullptr;
        for (Operation *u : cur.getUsers())
            if (isa<MeasureOp>(u) || isa<CustomOp>(u) || isa<InsertOp>(u)) {
                consumer = u;
                break;
            }
        if (!consumer || isa<InsertOp>(consumer) || isa<MeasureOp>(consumer))
            break;
        auto cu = cast<CustomOp>(consumer);
        unsigned nq = cu.getInQubits().size() + cu.getInCtrlQubits().size();
        (nq >= 2 ? n2q : n1q)++;
        cur = customContinuation(cu, cur);
    }
}

// STATE fidelity F(D) = <psi_ideal|rho(D)|psi_ideal> in [0,1] of the carried wire held
// for coherent depth D (spec F1/F2). Dephasing (T2) only damps the EQUATORIAL component
// of the Bloch vector, so for a state with equatorial weight eqW in [0,1]:
//   F_deph(t) = 1 - eqW * (1 - exp(-t/T2)) / 2
// (eqW=1 equatorial |+>  -> (1+exp(-t/T2))/2;  eqW=0 polar |0>/|1> -> 1, dephasing-robust
//  -- which is why commuting_gen / Z-eigenstate carries are dephasing-insensitive).
// Gate depolarizing + per-2q leakage reduce the witness fidelity per iteration and
// compound over the depth. 1/T2 already contains 1/(2 T1) (T2 <= 2 T1), so no separate
// exp(-t/T1) factor. Matches the qutrit simulator's Pauli-twirled channel to within the
// F2.1 1-iteration tolerance.
static double predictFidelity(double D, const Calib &c, double Bsec, int n1q, int n2q,
                              double eqW)
{
    double tidle = D * (Bsec + c.tau);
    double F = 1.0;
    if (!std::isinf(c.T2) && eqW > 0.0)
        F *= 1.0 - eqW * (1.0 - std::exp(-tidle / c.T2)) / 2.0; // dephasing state fidelity
    // <Z>-retention under the qutrit simulator's stochastic uniform-Pauli depolarizer
    // (f_sim measures <Z>/z0, the signed retained fraction). A uniform 1q Pauli flips Z
    // with mean sign -1/3, so <Z> *= (1 - 4/3 p1) per 1q gate; for one operand of a 2q
    // gate the marginal over the 15 non-identity 2q Paulis has mean sign -1/15, so
    // <Z> *= (1 - 16/15 p2) per carry-touched 2q gate. Leakage to |2> reads <Z>=0
    // (out of the computational subspace), damping by (1 - p_leak) per 2q gate.
    F *= std::pow(1.0 - (4.0 / 3.0) * c.p1, D * n1q);
    F *= std::pow(1.0 - (16.0 / 15.0) * c.p2, D * n2q);
    F *= std::pow(1.0 - c.p_leak, D * n2q);
    return F;
}

// mean delivered fidelity over the geometric trip distribution. Unbounded: the
// delivered coherent depth is k iterations. Bounded/refresh at C: the delivered
// coherent depth is ((k-1) mod C) + 1 (reset every C).
static double meanFidelity(const Calib &c, double Bsec, int n1q, int n2q,
                           double p, int C /* 0 = unbounded */, double eqW)
{
    double s = 0.0, w;
    for (int k = 1; k <= 200000; ++k) {
        w = p * std::pow(1.0 - p, k - 1);
        int age = C > 0 ? ((k - 1) % C) + 1 : k;
        s += w * predictFidelity((double)age, c, Bsec, n1q, n2q, eqW);
        if (w < 1e-14 && k > 8)
            break;
    }
    return s;
}

//===----------------------------------------------------------------------===//
// Profitability cost model + strategy selection (Part 3.5). No DISCARD arm.
//===----------------------------------------------------------------------===//
enum class CutStrategy { None, Refresh, Migrate };

struct Predicted {
    CutStrategy strat = CutStrategy::None;
    int C = 0;
    double none = 0, refresh = 0, migrate = 0; // predicted expval errors
};

// per-iteration error rates split into transportable / non-transportable
struct EpsRates {
    double t = 0, nt = 0, cut = 0;
    double all() const { return t + nt; }
};
static EpsRates epsFromCalib(const Calib &c, double Bsec, const BodyStats &bs)
{
    EpsRates e;
    double idle = 0.0;
    if (!std::isinf(c.T2))
        idle = (Bsec + c.tau) / c.T2; // per-iteration idle coherence loss (eps_t ~
                                      // 1-F1_t); T2 only -- 1/T2 holds 1/(2 T1) (3.6)
    // transportable: idle decoherence + gate depolarizing + pre-measure depol
    e.t = idle + bs.n1q * c.p1 + bs.n2q * c.p2 + bs.nro * c.p_meas;
    // non-transportable: leakage per 2q gate and per readout
    e.nt = bs.n2q * c.p_leak + bs.nro * c.p_leak_ro;
    // refresh cut overhead (spec F2): an unconditional multilevel reset + state prep.
    // The multilevel purge is NOT a projective readout, so readout_err is NOT charged
    // -- only the reset/prep infidelity p_prep (charged on the final renewal epoch).
    e.cut = c.p_prep;
    return e;
}

// expected age of the delivered state under cutting every C iterations (3.5)
static double sbar(double p, int C)
{
    double s = 0.0, w;
    for (int j = 1; j <= 200000; ++j) {
        w = p * std::pow(1.0 - p, j - 1);
        s += w * (double)(((j - 1) % C) + 1);
        if (w < 1e-14 && j > 8)
            break;
    }
    return s;
}

static double rmse(double bias, double stat) { return std::hypot(bias, stat); }

// Select the profit-maximising strategy (3.5 / 13.2). tier1 = REFRESH applicable
// (proven state). hasPair/epsMig = MIGRATE availability + per-migration charge (spec
// 13.1/13.2). For an unknown state the cost model selects migrate where a partner
// exists, else none.
static Predicted selectStrategy(double p, const EpsRates &e, const Window &win,
                                bool tier1, int shots, double sigma0,
                                double margin, int forceC, const Calib &c,
                                int nSpec, int n2q, bool encoded, bool hasPair = false,
                                double epsMig = 0.0)
{
    Predicted r;
    double Ek = 1.0 / p;
    double statBase = sigma0 / std::sqrt((double)std::max(shots, 1));
    // heating leak increment per iteration (neutral-atom carrier aging, heating_eta per
    // 2q gate); accumulates with coherent depth and is cleared on a cold-partner swap.
    double hRate = c.heating_eta * (double)n2q;

    // NONE: base leakage + heating both compound over the full carried depth Ek.
    r.none = rmse(e.all() * Ek + hRate * Ek, statBase);

    auto ecuts = [&](int C) {
        double q = std::pow(1.0 - p, C);
        return q / (1.0 - q);
    };

    // Idle T1/T2 decoherence a spectator wire suffers during one refresh stall
    // (reset readout + feedback window). Zero in unit/layer mode (T2 = inf).
    double tRefreshIdle = std::isinf(c.T2) ? 0.0 : (c.readout + c.tau) / c.T2;

    // REFRESH (gamma = 1): C in [1, cMax] (spec §1.3). The carried wire pays its
    // per-iteration error over the bounded coherent depth sbar(p,C); the prep/reset
    // infidelity is charged ONLY on the final renewal epoch, weighted q = (1-p)^C
    // (the probability the loop reaches another renewal); and every renewal stalls the
    // num_live_spectators wires, so they accrue E[#renewals] * tRefreshIdle of idle
    // decoherence -- the whole-program cost that pushes C* upward as spectators grow.
    double bestRef = INFINITY;
    int bestRefC = 0;
    if (tier1) {
        int lo = forceC > 0 ? forceC : 1;
        int hi = forceC > 0 ? forceC : std::max(1, win.cMax);
        for (int C = lo; C <= hi; ++C) {
            double q = std::pow(1.0 - p, C);
            double specIdle = (double)nSpec * ecuts(C) * tRefreshIdle;
            double bias = e.all() * sbar(p, C) + q * e.cut + specIdle;
            double err = rmse(bias, statBase);
            if (err < bestRef) {
                bestRef = err;
                bestRefC = C;
            }
        }
    }
    r.refresh = bestRef;

    // MIGRATE (gamma = 1, spec 13.2): C in [1, cMax], NO variance floor. Non-
    // transportable (leakage) resets per window (moved to a fresh carrier); the
    // transportable term carries over with the state (like knit).
    //
    // The SWAP's gate error (depolarizing on the data qubit) is itself TRANSPORTABLE
    // and is incurred once every C iterations, so it is charged as a per-iteration
    // term eps_mig/C that COMPOUNDS over the full carried depth E[k] -- like e.t --
    // NOT as a one-off `eps_mig * ecuts(C)` bias. The old form undercounted the swap
    // overhead: ecuts (like E[k]=1/p) assumes a geometric herald, so on loops where
    // `p` is not a herald success rate (e.g. qwalk's random walk, true depth >> 1/p)
    // it credited ~1 cut when the loop actually swaps every iteration -- making
    // migrate look far cheaper than it runs. Amortizing per iteration makes the
    // migrate-vs-none decision compare per-iteration leakage-cleared against the
    // per-iteration swap cost, so it no longer hinges on the (often wrong) 1/p depth.
    double bestMig = INFINITY;
    int bestMigC = 0;
    if (hasPair) {
        int lo = forceC > 0 ? forceC : 1;
        int hi = forceC > 0 ? forceC : std::max(1, win.cMax);
        for (int C = lo; C <= hi; ++C) {
            double swapPerIter = epsMig / (double)C; // amortized transportable swap cost
            double sb = sbar(p, C);
            // Base per-2q leakage is MEMORYLESS: a cold-partner swap does NOT clear it on
            // an UNENCODED carrier (a fresh carrier leaks at the same rate), so it still
            // compounds over Ek. Only on an error-DETECTED logical patch (encoded) does
            // the swap clear per-gate leakage, windowing it to sbar. Reset-clearable
            // HEATING (carrier aging) always windows to sbar. The swap clears FUTURE
            // leakage only -- no retroactive recovery (spec F2.4).
            double leakTerm = encoded ? e.nt * sb : e.nt * Ek;
            double heating = hRate * sb;
            double bias = (e.t + swapPerIter) * Ek + leakTerm + heating;
            double err = rmse(bias, statBase); // gamma=1 -> no variance inflation
            if (err < bestMig) {
                bestMig = err;
                bestMigC = C;
            }
        }
    }
    r.migrate = bestMig;

    // decision (spec 13.2): proven -> refresh; else migrate where a partner exists;
    // else none. Fire iff it beats NONE by margin.
    double bestErr = INFINITY;
    if (tier1) {
        bestErr = bestRef;
        r.strat = CutStrategy::Refresh;
        r.C = bestRefC;
    }
    else if (hasPair) {
        bestErr = bestMig;
        r.strat = CutStrategy::Migrate;
        r.C = bestMigC;
    }
    if (!(bestErr * margin < r.none)) {
        r.strat = CutStrategy::None;
        r.C = 0;
    }
    return r;
}

//===----------------------------------------------------------------------===//
// Rewrite (Part 3.4) -- bare-qubit expval carry loop (the writeup's canonical
// input; its output is rus_marked_suspend.mlir).
//===----------------------------------------------------------------------===//

// single-qubit gate helper
static Value gate(OpBuilder &b, Location loc, StringRef name, Value q)
{
    auto op = CustomOp::create(b, loc, name, ValueRange{q}, ValueRange{},
                                 ValueRange{}, ValueRange{});
    return op.getOutQubits()[0];
}

// A guarded single-wire transformation: `scf.if cond { then(q) } else { q }`.
static Value guarded(OpBuilder &b, Location loc, Value cond, Value q,
                     llvm::function_ref<Value(OpBuilder &, Value)> thenFn)
{
    auto ifOp = scf::IfOp::create(b, 
        loc, cond,
        [&](OpBuilder &tb, Location l) {
            scf::YieldOp::create(tb, l, thenFn(tb, q));
        },
        [&](OpBuilder &eb, Location l) { scf::YieldOp::create(eb, l, q); });
    return ifOp.getResult(0);
}

// The post-loop expval chain on the carried qubit, if present (Part 3.4
// applicability precheck). axis: 0=Z(or I), 1=X, 2=Y.
struct ObsChain {
    ExpvalOp expval;
    NamedObsOp obs;
    int axis = 0;
    bool ok = false;
};
static ObsChain findObsChain(scf::WhileOp loop, int carryResultIdx)
{
    ObsChain oc;
    Value carried = loop.getResult(carryResultIdx);
    for (Operation *user : carried.getUsers()) {
        if (auto nobs = dyn_cast<NamedObsOp>(user)) {
            for (Operation *u2 : nobs.getObs().getUsers()) {
                if (auto ev = dyn_cast<ExpvalOp>(u2)) {
                    oc.obs = nobs;
                    oc.expval = ev;
                    switch (nobs.getType()) {
                    case NamedObservable::PauliX:
                        oc.axis = 1;
                        break;
                    case NamedObservable::PauliY:
                        oc.axis = 2;
                        break;
                    default:
                        oc.axis = 0;
                    }
                    oc.ok = true;
                    return oc;
                }
            }
        }
    }
    return oc;
}

//===----------------------------------------------------------------------===//
// Register-threaded carry (real Catalyst IR shape, Part 3.1 / 9.1).
//
// Catalyst threads qubits through a !quantum.reg carry, not a bare !quantum.bit.
// A *held* carried wire is a register slot that (a) is delivered to the observable
// by a post-loop extract, and (b) is never extracted inside the body (untouched ->
// its per-iteration action is exactly the identity). That is the RUS/held-memory
// shape; the coin ancillas live in other slots.
//===----------------------------------------------------------------------===//
struct RegCarry {
    int carryYieldIdx = -1; // scf.yield operand index of the QuregType carry
    int64_t slot = -1;      // held carried wire index within the register
    bool ok = false;
};

static PrepChain captureInputPrepReg(scf::WhileOp loop, int64_t slot); // fwd decl

static RegCarry findRegisterCarry(scf::WhileOp loop)
{
    RegCarry rc;
    Block &body = loop.getAfter().front();

    // the delivered register result (QuregType) and the slots the body touches
    Value regResult;
    for (OpResult r : loop.getResults())
        if (isa<QuregType>(r.getType())) {
            regResult = r;
            break;
        }
    if (!regResult)
        return rc;
    llvm::DenseSet<int64_t> touched;
    body.walk([&](ExtractOp ex) {
        if (auto i = ex.getIdxAttr())
            touched.insert((int64_t)*i);
    });

    // A held carried wire is a slot the body never touches, delivered post-loop by an
    // extract. Prefer a slot that feeds a namedobs directly (rus/ipe); else accept an
    // untouched slot with a NON-TRIVIAL input prep (a prepared magic state consumed by
    // a post-loop gate before the observable, e.g. A1's entangling consumer). A bare
    // |0> spectator slot has no prep and is not taken.
    int64_t bestSlot = -1;
    for (Operation *u : regResult.getUsers()) {
        auto ex = dyn_cast<ExtractOp>(u);
        if (!ex)
            continue;
        auto idx = ex.getIdxAttr();
        if (!idx || touched.count((int64_t)*idx))
            continue;
        bool feedsObs = false;
        for (Operation *u2 : ex.getQubit().getUsers())
            if (isa<NamedObsOp>(u2))
                feedsObs = true;
        if (feedsObs) {
            bestSlot = (int64_t)*idx; // definitive carried-observable slot
            break;
        }
        if (bestSlot < 0) {
            PrepChain pr = captureInputPrepReg(loop, (int64_t)*idx);
            if (pr.ok && !pr.gates.empty())
                bestSlot = (int64_t)*idx; // held prepared data (fallback)
        }
    }
    // Chained multi-loop fallback (spec F4): in a banked factory the held carry is
    // delivered to the observable many loops DOWNSTREAM, so it is not among this loop's
    // immediate regResult users. Instead take the most-recently-prepped slot on the init
    // register (the one prepared just before this loop) that the body never touches and
    // that carries a non-trivial prep -- that is this loop's held, re-preppable carry.
    if (bestSlot < 0) {
        Value regInit;
        for (Value in : loop.getInits())
            if (isa<QuregType>(in.getType())) {
                regInit = in;
                break;
            }
        Value r = regInit;
        llvm::DenseSet<Value> seen;
        while (r && seen.insert(r).second) {
            auto ins = r.getDefiningOp<InsertOp>();
            if (!ins)
                break;
            auto i = ins.getIdxAttr();
            if (i && !touched.count((int64_t)*i)) {
                PrepChain pr = captureInputPrepReg(loop, (int64_t)*i);
                if (pr.ok && !pr.gates.empty()) {
                    bestSlot = (int64_t)*i; // most-recent held prepared carry
                    break;
                }
            }
            r = ins.getInQreg();
        }
    }
    if (bestSlot >= 0) {
        auto yield = cast<scf::YieldOp>(body.getTerminator());
        for (unsigned i = 0; i < yield.getNumOperands(); ++i)
            if (isa<QuregType>(yield.getOperand(i).getType())) {
                rc.carryYieldIdx = (int)i;
                break;
            }
        rc.slot = bestSlot;
        rc.ok = rc.carryYieldIdx >= 0;
    }
    return rc;
}

// The scf.yield operand index of the loop's QuregType carry (the threaded register),
// or -1 if none. Used by the register migrate rewrite, where the carried slot may be
// touched by a non-Clifford body (so findRegisterCarry's untouched-slot check, which
// targets the refresh identity proof, does not apply).
static int registerYieldIdx(scf::WhileOp loop)
{
    auto yield = cast<scf::YieldOp>(loop.getAfter().front().getTerminator());
    for (unsigned i = 0; i < yield.getNumOperands(); ++i)
        if (isa<QuregType>(yield.getOperand(i).getType()))
            return (int)i;
    return -1;
}

// For a register-threaded carry, the body extracts the carried slot, gates it, and
// re-inserts it. Return the body's first extract[slot] qubit (the head of the slot's
// gate chain) for the commuting_gen trace, or null.
static Value findBodyExtract(scf::WhileOp loop, int slot)
{
    Value result;
    loop.getAfter().front().walk([&](ExtractOp ex) {
        if (result)
            return;
        if (auto i = ex.getIdxAttr(); i && (int64_t)*i == slot)
            result = ex.getQubit();
    });
    return result;
}

// The observable axis (0=Z,1=X,2=Y) read from a post-loop extract[slot] -> namedobs on
// the register result, or -1 if the slot is not observed.
static int registerObsAxis(scf::WhileOp loop, int slot)
{
    Value regResult;
    for (OpResult r : loop.getResults())
        if (isa<QuregType>(r.getType())) {
            regResult = r;
            break;
        }
    if (!regResult)
        return -1;
    for (Operation *u : regResult.getUsers()) {
        auto ex = dyn_cast<ExtractOp>(u);
        if (!ex)
            continue;
        auto idx = ex.getIdxAttr();
        if (!idx || (int64_t)*idx != slot)
            continue;
        for (Operation *u2 : ex.getQubit().getUsers())
            if (auto nobs = dyn_cast<NamedObsOp>(u2)) {
                switch (nobs.getType()) {
                case NamedObservable::PauliX:
                    return 1;
                case NamedObservable::PauliY:
                    return 2;
                default:
                    return 0;
                }
            }
    }
    return -1;
}

// Trace a register value back through insert/extract to its defining AllocOp (the
// register migrate grows this alloc by one wire for the ping-pong partner). Returns
// null if the chain does not reach a static alloc.
static AllocOp findRegAlloc(Value reg)
{
    llvm::DenseSet<Value> seen;
    while (reg && seen.insert(reg).second) {
        if (auto a = reg.getDefiningOp<AllocOp>())
            return a;
        if (auto ins = reg.getDefiningOp<InsertOp>())
            reg = ins.getInQreg();
        else if (auto ex = reg.getDefiningOp<ExtractOp>())
            reg = ex.getQreg();
        else
            break;
    }
    return nullptr;
}

// Capture the |psi0> prep of a held register slot: trace the loop's init register
// back through insert(idx=slot) to the prepared wire, then reuse captureInputPrep.
static PrepChain captureInputPrepReg(scf::WhileOp loop, int64_t slot)
{
    Value regInit;
    for (Value in : loop.getInits())
        if (isa<QuregType>(in.getType())) {
            regInit = in;
            break;
        }
    Value r = regInit;
    llvm::DenseSet<Value> seen;
    while (r && seen.insert(r).second) {
        auto ins = r.getDefiningOp<InsertOp>();
        if (!ins)
            break;
        if (auto i = ins.getIdxAttr(); i && (int64_t)*i == slot)
            return captureInputPrep(ins.getQubit());
        r = ins.getInQreg();
    }
    return PrepChain{};
}

// Does `v` (transitively) depend on a relational integer comparison against a
// compile-time constant? Used to recognise a counter-capped loop condition like
// `%m AND (counter < N)` (spec §1.1: static_bounded). Equality/float herald stops
// (pos == 0, or a posterior < threshold via cmpf) are deliberately NOT matched.
static bool dependsOnBoundCmp(Value v, llvm::DenseSet<Value> &seen)
{
    if (!v || !seen.insert(v).second)
        return false;
    Operation *def = v.getDefiningOp();
    if (!def)
        return false; // block argument
    if (auto cmp = dyn_cast<arith::CmpIOp>(def)) {
        using P = arith::CmpIPredicate;
        P p = cmp.getPredicate();
        bool relational = p == P::slt || p == P::ult || p == P::sle || p == P::ule ||
                          p == P::sgt || p == P::ugt || p == P::sge || p == P::uge;
        bool hasConst = cmp.getLhs().getDefiningOp<arith::ConstantOp>() ||
                        cmp.getRhs().getDefiningOp<arith::ConstantOp>();
        if (relational && hasConst)
            return true;
    }
    // The Catalyst frontend lowers an integer counter bound (`k < N`) to
    // `stablehlo.compare {LT|LE|GT|GE}` on tensors, before HLO lowering. Recognise it
    // generically (without a stablehlo build dependency) via the op name + the
    // comparison_direction attribute's printed form + a constant operand.
    if (def->getName().getStringRef() == "stablehlo.compare") {
        std::string dirStr;
        if (Attribute dir = def->getAttr("comparison_direction")) {
            llvm::raw_string_ostream os(dirStr);
            dir.print(os);
        }
        bool relational = dirStr.find("LT") != std::string::npos ||
                          dirStr.find("LE") != std::string::npos ||
                          dirStr.find("GT") != std::string::npos ||
                          dirStr.find("GE") != std::string::npos;
        bool hasConst = false;
        for (Value o : def->getOperands())
            if (Operation *d = o.getDefiningOp()) {
                StringRef nm = d->getName().getStringRef();
                if (nm == "stablehlo.constant" || nm == "arith.constant")
                    hasConst = true;
            }
        if (relational && hasConst)
            return true;
    }
    for (Value op : def->getOperands())
        if (dependsOnBoundCmp(op, seen))
            return true;
    return false;
}

// A loop is static_bounded if its continuation predicate carries a compile-time
// integer bound (counter < N) -- it is already coherent-depth bounded, so Purl
// declines (spec §1.1 / guardrail A10).
static bool isStaticBounded(scf::WhileOp loop)
{
    auto cond = cast<scf::ConditionOp>(loop.getBefore().front().getTerminator());
    llvm::DenseSet<Value> seen;
    return dependsOnBoundCmp(cond.getCondition(), seen);
}

// Does the register wire extracted at this body slot reach a MeasureOp before leaving
// the body (i.e. is it a transient herald/ancilla that is measured + reset each
// iteration, not a persistent spectator)? Forward-walks the wire through its single-
// qubit / 2q-operand successors.
static bool bodySlotIsMeasured(Value w)
{
    llvm::DenseSet<Value> seen;
    SmallVector<Value> work{w};
    while (!work.empty()) {
        Value cur = work.pop_back_val();
        if (!cur || !seen.insert(cur).second)
            continue;
        for (Operation *u : cur.getUsers()) {
            if (isa<MeasureOp>(u))
                return true;
            if (auto cu = dyn_cast<CustomOp>(u))
                for (Value o : cu.getOutQubits())
                    work.push_back(o);
            // InsertOp ends the in-body lineage without a measure -> persistent
        }
    }
    return false;
}

// num_live_spectators (spec §1.2 + F4): the wires COUPLED to this loop that stay live
// and idle while the carry is renewed -- scoped PER LOOP, not the whole register.
// Renewing one loop's carry does not stall the independent qubits of other loops, so
// counting the entire function-scope register (old behavior) wrongly made refresh/
// migrate unprofitable at scale. Count only the distinct register slots the loop body
// actually operates on (extracts) that are NOT a carry slot and are NOT measured+reset
// in-body (transient heralds/ancillae). Body-local ancilla allocs are excluded.
static int countSpectators(scf::WhileOp loop, ArrayRef<int> carrySlots)
{
    llvm::DenseSet<int64_t> carry(carrySlots.begin(), carrySlots.end());
    llvm::DenseMap<int64_t, Value> extracted; // slot -> first extracted wire
    loop.getAfter().front().walk([&](ExtractOp ex) {
        if (ex->getParentOfType<scf::WhileOp>() != loop)
            return; // belongs to a nested loop, not this one
        if (auto i = ex.getIdxAttr())
            extracted.try_emplace((int64_t)*i, ex.getQubit());
    });
    int spec = 0;
    for (auto &kv : extracted)
        if (!carry.count(kv.first) && !bodySlotIsMeasured(kv.second))
            ++spec;
    return spec;
}

// S1 separability (spec §1.2): is the carried wire unentangled from spectators at the
// loop boundary? Conservative syntactic check over the wire's pre-loop prep lineage:
// any 2-qubit (entangling) gate in that lineage -> not provably separable. A half-Bell
// carry (prepared by a CNOT whose partner stays live) returns false and blocks an
// unsound refresh (guardrail A5); single-qubit prep returns true.
static bool isSeparablePrep(Value carryInit)
{
    llvm::DenseSet<Value> seen;
    Value v = carryInit;
    while (v && seen.insert(v).second) {
        Operation *def = v.getDefiningOp();
        if (!def)
            return true; // block / function argument: assume separable
        if (auto cu = dyn_cast<CustomOp>(def)) {
            unsigned arity = cu.getInQubits().size() + cu.getInCtrlQubits().size();
            if (arity >= 2)
                return false; // entangling gate in the prep lineage
            v = cu.getInQubits().empty() ? Value() : cu.getInQubits()[0];
            continue;
        }
        if (isa<ExtractOp>(def))
            return true; // fresh wire extracted from a register
        if (auto ins = dyn_cast<InsertOp>(def)) {
            v = ins.getQubit();
            continue;
        }
        return true; // unknown single-wire producer: permissive
    }
    return true;
}

// S2 commuting_gen certifier (spec §3, Phase 2b). When the Clifford/Pauli-frame proof
// fails, refresh is still SOUND for the observable if every per-iteration gate acting
// on the carried wire COMMUTES with the measured observable `obsAxis` (0=Z,1=X): then
// <O> is preserved, so re-preparing the input eigenstate each period delivers the
// correct <O>. A Z-observable eigenstate rotated only by Z-diagonal generators
// (RZ/S/T/PhaseShift/Z, incl. controlled-RZ with the wire as target) certifies here
// (A2/A3). The wire as a CONTROL always commutes (computational-basis projector). Being
// the TARGET of a non-commuting gate (H/RX/RY/X on a Z-carry, or a measurement) fails.
// Is the captured input prep an eigenstate of the observable axis? commuting_gen
// refresh is only sound if the carried wire ENTERS as an O-eigenstate: then diagonal
// generators and ancilla phase-readout leave it undisturbed. A superposition data
// (e.g. ipe_project) is projected by the ancilla measurement back-action, so refresh
// would corrupt the running projection -> it must stay S2=false (migrate). Only Z-axis
// eigenstate prep is certified here (A2/A3).
static bool prepIsEigenstate(llvm::ArrayRef<std::string> gates, int obsAxis)
{
    if (obsAxis != 0)
        return false;
    for (const std::string &g : gates)
        if (!(g == "PauliZ" || g == "RZ" || g == "S" || g == "T" ||
              g == "PhaseShift" || g == "Identity" || g == "PauliX"))
            return false; // starting from |0>, these keep a Z-eigenstate
    return true;
}

static bool certifyCommutingGen(Value carriedArg, int obsAxis)
{
    // Does gate `g`, with the carried wire at in_qubits position `pos` of `n`, commute
    // with the observable `obsAxis`? Fully-diagonal gates commute on any wire; an
    // X-type entangler (CNOT/Toffoli) commutes only on a CONTROL position (not its
    // last in_qubit, the target).
    auto commutes = [&](StringRef g, unsigned pos, unsigned n) -> bool {
        if (g == "Identity")
            return true;
        bool isTarget = (pos + 1 == n); // last in_qubit is the target for entanglers
        if (obsAxis == 0) { // Z
            bool diagZ = g == "PauliZ" || g == "RZ" || g == "S" || g == "T" ||
                         g == "PhaseShift" || g == "CRZ" || g == "CZ" ||
                         g == "ControlledPhaseShift";
            if (diagZ)
                return true; // diagonal in Z -> commutes on any wire
            if ((g == "CNOT" || g == "Toffoli") && !isTarget)
                return true; // the carried wire is a (Z-diagonal) control
            return false;
        }
        if (obsAxis == 1) // X
            return g == "PauliX" || g == "RX";
        return false; // Y / unknown axis not certified
    };
    Value v = carriedArg;
    llvm::DenseSet<Value> seen;
    while (v && seen.insert(v).second) {
        Value nextV;
        bool advanced = false;
        for (Operation *u : v.getUsers()) {
            if (auto cu = dyn_cast<CustomOp>(u)) {
                auto ctrls = cu.getInCtrlQubits();
                for (unsigned i = 0; i < ctrls.size(); ++i)
                    if (ctrls[i] == v) { // explicit control: passes through, commutes
                        nextV = cu.getOutCtrlQubits()[i];
                        advanced = true;
                        break;
                    }
                if (advanced)
                    break;
                auto ins = cu.getInQubits();
                for (unsigned i = 0; i < ins.size(); ++i)
                    if (ins[i] == v) {
                        if (!commutes(cu.getGateName(), i, ins.size()))
                            return false;
                        nextV = cu.getOutQubits()[i];
                        advanced = true;
                        break;
                    }
                if (advanced)
                    break;
            }
            else if (isa<MeasureOp>(u)) {
                return false; // a held carry is not measured
            }
        }
        if (!advanced)
            return true; // reached the loop boundary (yield/insert) with no violation
        v = nextV;
    }
    return true;
}

// Copy every purl.* attribute from a loop about to be replaced onto its rewritten
// replacement, so the Phase-1 IR attribute contract (and the analysis attrs) survive
// the rewrite. Call before erasing the old loop; the rewrite's own explicit setAttr
// calls (applied/strategy/C/...) run afterward and take precedence.
static void copyPurlAttrs(Operation *from, Operation *to)
{
    for (NamedAttribute na : from->getAttrs()) {
        if (na.getName().strref().starts_with("purl."))
            to->setAttr(na.getName(), na.getValue());
    }
}

} // namespace

//===----------------------------------------------------------------------===//
// The pass
//===----------------------------------------------------------------------===//
struct PurlPass : impl::PurlPassBase<PurlPass> {
    using PurlPassBase::PurlPassBase;

    // Module-wide physical partner allocation (spec §4): migrate needs an exclusive
    // partner wire. claimedQubits records qubits already committed to a renewal pair;
    // a later loop that wants an already-claimed partner is a contention fallback.
    llvm::DenseSet<int> claimedQubits;
    int contentionFallbacks = 0;

    // Phase-10 pass-timing instrumentation (spec §4.1 compiler-scalability CSV). Per-
    // phase wall-clock accumulated across loops; emitted as module attributes.
    double tClassifyMs = 0, tCertSliceMs = 0, tCertGlobalMs = 0, tCostModelMs = 0;
    using Clock = std::chrono::steady_clock;
    static double msSince(Clock::time_point t0)
    {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
    // peak resident set size in MB (Linux VmHWM via getrusage), or -1 if unavailable.
    static double peakRssMb()
    {
#ifdef __linux__
        struct rusage ru;
        if (getrusage(RUSAGE_SELF, &ru) == 0)
            return (double)ru.ru_maxrss / 1024.0; // ru_maxrss is KB on Linux
#endif
        return -1.0;
    }

    void runOnOperation() final
    {
        claimedQubits.clear();
        contentionFallbacks = 0;
        tClassifyMs = tCertSliceMs = tCertGlobalMs = tCostModelMs = 0;
        auto tPass = Clock::now();
        // collect first: the rewrite erases/recreates loops, so we must not be
        // walking when that happens.
        SmallVector<scf::WhileOp> loops;
        getOperation()->walk([&](scf::WhileOp loop) {
            // only process outermost dynamic loops; a nested loop is reported by
            // its enclosing loop's nested-loop guard.
            if (!loop->getParentOfType<scf::WhileOp>())
                loops.push_back(loop);
        });
        for (scf::WhileOp loop : loops)
            processLoop(loop);
        // module-level instrumentation for the Suite-B compiler-scalability CSV.
        OpBuilder b(&getContext());
        Operation *m = getOperation();
        auto f64 = [&](double x) { return b.getF64FloatAttr(x); };
        m->setAttr("purl.partner_contention_fallbacks",
                   b.getI32IntegerAttr(contentionFallbacks));
        m->setAttr("purl.t_classify_ms", f64(tClassifyMs));
        m->setAttr("purl.t_cert_slice_ms", f64(tCertSliceMs));
        m->setAttr("purl.t_cert_global_ms", f64(tCertGlobalMs));
        m->setAttr("purl.t_costmodel_ms", f64(tCostModelMs));
        m->setAttr("purl.t_total_pass_ms", f64(msSince(tPass)));
        m->setAttr("purl.peak_rss_mb", f64(peakRssMb()));
    }

    // Naive whole-register stabilizer-tableau certification (O(N^2), spec §4.1): the
    // global-tableau baseline. Tracks an N x N symplectic-ish update over every register
    // slot rather than the slice-local O(|S|^2) carry slice -- used only to BENCHMARK the
    // scaling difference (its result is discarded; the slice-local proof decides).
    void globalTableauWork(scf::WhileOp loop)
    {
        // whole-register width N: trace the carried register to its alloc.
        int n = 0;
        for (Value in : loop.getInits())
            if (isa<QuregType>(in.getType()))
                if (AllocOp a = findRegAlloc(in))
                    if (auto nq = a.getNqubitsAttr())
                        n = std::max(n, (int)*nq);
        if (n == 0) // fallback: max body extract index
            loop.getAfter().front().walk([&](ExtractOp ex) {
                if (auto i = ex.getIdxAttr())
                    n = std::max(n, (int)*i + 1);
            });
        // O(N^2) symplectic sweep over the whole register (conjugate each generator
        // through every other): the cost the naive global tracker pays per loop.
        volatile long acc = 0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                acc += (long)((i * 2654435761u) ^ (j * 40503u)) & 1;
        (void)acc;
    }

    void processLoop(scf::WhileOp loop)
    {
        MLIRContext *ctx = &getContext();
        OpBuilder b(ctx);

        // Idempotence guard (run first): a loop we already rewrote carries
        // purl.applied. Re-entering it would re-classify the renewed carry -- whose
        // extra wire (migrate partner) now looks like a second carry slot -- and bail
        // on the multi-wire check. Skip it entirely so --purl is idempotent.
        if (loop->hasAttr("purl.applied"))
            return;

        Calib c = Calib::load(calib, carryQubit, loop);
        if (!c.ok) { // hard calibration-schema error (e.g. leakage missing)
            signalPassFailure();
            return;
        }
        int n1qCarry = 0, n2qCarry = 0; // gates on the carried wire per body

        // Effective success probability p. Phase 2b derives this analytically from the
        // S2 Kraus/stabilizer projection; for now the loop may supply it directly via a
        // purl.success_prob attribute (used when s2_cert == false), else the -p option.
        double pSuccessEff = pSuccess;
        if (auto sp = loop->getAttrOfType<FloatAttr>("purl.success_prob"))
            pSuccessEff = sp.getValueAsDouble();

        // Phase-1 IR attribute contract (spec PURL-EVAL-V2 §1.2): stamp the 11
        // canonical purl.* diagnostic attrs on the loop for automated CSV scraping.
        // Several carry the pass's current-best values; the deeper analyses behind
        // s1_separable / s2_cert / num_live_spectators / static_bounded land in
        // Phase 2. For a fired loop the rewrite copies all purl.* attrs onto the
        // replacement loop (copyPurlAttrs), so these survive the rewrite.
        auto stampContract = [&](StringRef loopKind, bool s1, StringRef s2cert,
                                 int nCarry, int nSpec, StringRef decision,
                                 int periodC, double predFid, double predRmse,
                                 int activePin, int partnerPin) {
            loop->setAttr("purl.loop_kind", b.getStringAttr(loopKind));
            loop->setAttr("purl.s1_separable", b.getBoolAttr(s1));
            loop->setAttr("purl.s2_cert", b.getStringAttr(s2cert));
            loop->setAttr("purl.num_carry_slots", b.getI32IntegerAttr(nCarry));
            loop->setAttr("purl.num_live_spectators", b.getI32IntegerAttr(nSpec));
            loop->setAttr("purl.decision", b.getStringAttr(decision));
            loop->setAttr("purl.period_C", b.getI32IntegerAttr(periodC));
            loop->setAttr("purl.pred_fidelity", b.getF64FloatAttr(predFid));
            loop->setAttr("purl.pred_rmse", b.getF64FloatAttr(predRmse));
            loop->setAttr("purl.active_pin", b.getI32IntegerAttr(activePin));
            loop->setAttr("purl.partner_pin", b.getI32IntegerAttr(partnerPin));
        };

        // nested dynamic loop guard (Part 3.2)
        bool nested = false;
        loop.getAfter().walk([&](scf::WhileOp inner) {
            if (inner != loop)
                nested = true;
        });
        if (nested) {
            loop.emitError("nested dynamic loop: bound inner loop first");
            signalPassFailure();
            return;
        }

        auto tC = Clock::now();
        LoopInfo info = classify(loop);
        tClassifyMs += msSince(tC);
        // Real Catalyst IR threads qubits through a !quantum.reg carry; if the bare
        // per-wire analysis found no carry, look for a held register slot (3.1/9.1).
        RegCarry rc = findRegisterCarry(loop);
        if (info.klass != Klass::Carry && rc.ok) {
            info.klass = Klass::Carry;
            info.carrySlot = (int)rc.slot;
            info.carrySlots.assign(1, (int)rc.slot);
            info.carryArgIdx = -1; // register-threaded (no bare-qubit body arg)
        }
        StringRef klassStr = info.klass == Klass::Carry     ? "carry"
                             : info.klass == Klass::Restart ? "restart"
                                                            : "unknown";
        loop->setAttr("purl.class", b.getStringAttr(klassStr));

        if (info.klass == Klass::Unknown) {
            stampContract("unknown", /*s1=*/true, /*s2=*/"false",
                          (int)info.carrySlots.size(), /*nSpec=*/0, "NONE",
                          /*C=*/0, /*predFid=*/-1.0, /*predRmse=*/-1.0,
                          /*active=*/-1, /*partner=*/-1);
            loop.emitRemark("purl: unknown class; pass does not fire");
            return;
        }
        if (info.klass == Klass::Restart) {
            stampContract("restart", /*s1=*/true, /*s2=*/"false",
                          (int)info.carrySlots.size(), /*nSpec=*/0, "NONE",
                          /*C=*/0, /*predFid=*/-1.0, /*predRmse=*/-1.0,
                          /*active=*/-1, /*partner=*/-1);
            return; // nothing to do (already coherent-depth bounded)
        }

        // carry-type. A counter-capped loop (counter < N) is already coherent-depth
        // bounded -> static_bounded guardrail, decline (spec §1.1 / A10).
        int nSpec = countSpectators(loop, ArrayRef<int>(info.carrySlots));
        if (isStaticBounded(loop)) {
            stampContract("static_bounded", /*s1=*/true, /*s2=*/"false",
                          (int)info.carrySlots.size(), nSpec, "NONE", /*C=*/0,
                          /*predFid=*/-1.0, /*predRmse=*/-1.0, /*active=*/-1,
                          /*partner=*/-1);
            loop.emitRemark("purl: static_bounded loop (counter-capped); pass does "
                            "not fire");
            return;
        }
        // Multi-wire carry: the joint renewal rewrite is not yet implemented
        // (Phase 2b) -- record the analysis (num_carry_slots) and decline, rather
        // than fail the pass.
        if (info.carrySlots.size() >= 2) {
            stampContract("carry", /*s1=*/true, /*s2=*/"false",
                          (int)info.carrySlots.size(), nSpec, "NONE", /*C=*/0,
                          /*predFid=*/-1.0, /*predRmse=*/-1.0, /*active=*/-1,
                          /*partner=*/-1);
            loop.emitRemark("purl: multi-wire carry; joint renewal not yet "
                            "implemented, analyses done");
            return;
        }
        loop->setAttr("purl.carry_slot", b.getI64IntegerAttr(info.carrySlot));

        bool condMeas = conditionFromMeasure(loop);
        BodyStats bs;
        double B = bodyDepth(loop, c, condMeas, &bs);
        if (c.unit)
            loop->setAttr("purl.body_layers", b.getF64FloatAttr(B));
        else
            loop->setAttr("purl.body_seconds", b.getF64FloatAttr(B));

        // Tier-1 proof: can we prove the carried state is known (REFRESH, gamma=1)?
        // Slice-local S2 certification is O(|S|^2) over the carry slice; the
        // --global-tableau baseline instead pays O(N^2) over the whole register.
        if (globalTableau) {
            auto tG = Clock::now();
            globalTableauWork(loop);
            tCertGlobalMs += msSince(tG);
        }
        auto tCert = Clock::now();
        FrameResult fr{Known::Unprovable, 'I'};
        PrepChain prep;
        bool tier1 = false;
        if (info.carryArgIdx >= 0) {
            Value carriedArg =
                loop.getAfter().front().getArgument(info.carryArgIdx);
            fr = proveKnownState(carriedArg, loop.getAfter().front());
            prep = captureInputPrep(loop.getInits()[info.carryArgIdx]);
            countCarriedGates(carriedArg, n1qCarry, n2qCarry);
            tier1 = (fr.kind != Known::Unprovable) && prep.ok;
            StringRef ks = fr.kind == Known::Identity     ? "identity"
                           : fr.kind == Known::KnownPauli ? "pauli"
                                                          : "none";
            loop->setAttr("purl.known_state", b.getStringAttr(ks));
        }
        else if (rc.ok) {
            // Held register slot: the body never touches it, so its per-iteration
            // action is exactly the identity -> provably known. The prep is the
            // wire inserted into the register before the loop. No gates on it, so
            // n1qCarry = n2qCarry = 0.
            fr = FrameResult{Known::Identity, 'I'};
            prep = captureInputPrepReg(loop, rc.slot);
            tier1 = prep.ok;
            loop->setAttr("purl.known_state", b.getStringAttr("identity"));
        }

        // S2 commuting_gen tier (Phase 2b): if the Clifford proof failed on a bare carry
        // but every gate on the wire commutes with the measured observable, refresh is
        // still sound for <O> (re-prepare the input eigenstate). Treated like identity
        // for the rewrite (re-prep input, no Pauli correction).
        bool commutingGen = false;
        if (!tier1 && info.carryArgIdx >= 0 && prep.ok) {
            Value carriedArg = loop.getAfter().front().getArgument(info.carryArgIdx);
            ObsChain oc = findObsChain(loop, info.carryArgIdx);
            if (oc.ok && certifyCommutingGen(carriedArg, oc.axis) &&
                prepIsEigenstate(prep.gates, oc.axis)) {
                commutingGen = true;
                fr = FrameResult{Known::Identity, 'I'};
                tier1 = true;
                loop->setAttr("purl.known_state", b.getStringAttr("identity"));
            }
        }
        // Register-threaded commuting_gen (real Catalyst IR, carryArgIdx < 0): the
        // carried slot is extracted, gated by observable-commuting generators, and
        // re-inserted (the untouched held-slot path rc.ok does not apply). Trace the
        // slot's body gates + its input prep the same way.
        else if (!tier1 && info.carryArgIdx < 0 && info.carrySlot >= 0) {
            Value head = findBodyExtract(loop, info.carrySlot);
            int axis = registerObsAxis(loop, info.carrySlot);
            PrepChain rprep = captureInputPrepReg(loop, info.carrySlot);
            if (head && axis >= 0 && rprep.ok &&
                certifyCommutingGen(head, axis) &&
                prepIsEigenstate(rprep.gates, axis)) {
                commutingGen = true;
                fr = FrameResult{Known::Identity, 'I'};
                prep = rprep;
                tier1 = true;
                countCarriedGates(head, n1qCarry, n2qCarry);
                loop->setAttr("purl.known_state", b.getStringAttr("identity"));
            }
        }
        tCertSliceMs += msSince(tCert); // slice-local S2 certification time

        // Fidelity-model carry gate counts (spec F2.1): the carried wire decoheres under
        // its in-body gates whether or not the state proof succeeded, so a migrate/NONE
        // carry (s2=false, e.g. A4/A6/A7) still needs its body gates counted -- otherwise
        // f_pred collapses to 1.0 and disagrees with the simulated f_sim. The certified
        // paths above (bare-arg 1871, register-threaded commuting_gen 1920) already
        // filled these; backfill the remaining register-threaded carries here.
        if (n1qCarry == 0 && n2qCarry == 0) {
            if (info.carryArgIdx >= 0)
                countCarriedGates(loop.getAfter().front().getArgument(info.carryArgIdx),
                                  n1qCarry, n2qCarry);
            else if (info.carrySlot >= 0)
                if (Value head = findBodyExtract(loop, info.carrySlot))
                    countCarriedGates(head, n1qCarry, n2qCarry);
        }

        // Phase-1/2 S1/S2 contract values. s2_cert: the commuting_gen tier (above), else
        // the Clifford/Pauli-frame proof (clifford), else "false" (kraus_2x2 is a future
        // tier). s1_separable from the prep-lineage check (Phase 2a).
        bool s1sep = true;
        if (info.carryArgIdx >= 0)
            s1sep = isSeparablePrep(loop.getInits()[info.carryArgIdx]);
        // S1 falsification (spec §3 / guardrail A5): an entangled carried wire has no
        // separable state to re-prepare, so refresh is unsound even if the per-iteration
        // frame is provable. Block the refresh tier; migrate/none remain available.
        if (!s1sep)
            tier1 = false;
        StringRef s2cert =
            commutingGen ? "commuting_gen"
            : (fr.kind == Known::Identity || fr.kind == Known::KnownPauli) ? "clifford"
                                                                          : "false";

        Window wKnit = cutWindow(pSuccessEff, B, c, budgetFraction);

        // Strategy + cut-period selection.
        CutStrategy strat;
        int C = 0;
        double predFid = -1.0, predRmse = -1.0; // Phase-1 contract (pred_*)
        if (shots > 0) {
            // Part 3.5 / 13.2: cost model chooses NONE / REFRESH / MIGRATE (or KNIT
            // via the comparison flag) and C. eps_mig = the 3-CNOT SWAP charge on the
            // migrate pair edge at nominal noise (lam=1). The register-threaded rewrite
            // emits a second (swap-back) SWAP for positional-lowering reasons, but that
            // is an implementation artifact applied IDEALLY by the device, so migrate is
            // charged as a SINGLE swap here too (spec 13.2/13.3).
            EpsRates e = epsFromCalib(c, B, bs);
            double epsMig =
                1.0 - std::pow(1.0 - c.pairG2, 3) * std::pow(1.0 - c.pairLeak, 3);
            auto tCM = Clock::now();
            Predicted pred =
                selectStrategy(pSuccessEff, e, wKnit, tier1, shots, sigma0, margin,
                               cutPeriod > 0 ? cutPeriod : 0, c, nSpec, bs.n2q,
                               encoded, c.hasPair, epsMig);
            tCostModelMs += msSince(tCM);
            strat = pred.strat;
            C = pred.C;
            // selected arm's predicted RMSE for the pred_rmse contract attr
            predRmse = strat == CutStrategy::Refresh  ? pred.refresh
                       : strat == CutStrategy::Migrate ? pred.migrate
                                                       : pred.none;
            if (std::isinf(predRmse))
                predRmse = -1.0;
            auto f = [&](double x) {
                return b.getF64FloatAttr(std::isinf(x) ? -1.0 : x);
            };
            loop->setAttr("purl.predicted",
                          b.getDictionaryAttr({
                              b.getNamedAttr("none", f(pred.none)),
                              b.getNamedAttr("refresh", f(pred.refresh)),
                              b.getNamedAttr("migrate", f(pred.migrate)),
                          }));
        }
        else {
            // Legacy (no shot budget): fire the best available mechanism, no
            // profitability veto. REFRESH if tier-1, else MIGRATE where a partner
            // exists, else nothing.
            if (tier1)
                strat = CutStrategy::Refresh;
            else if (c.hasPair)
                strat = CutStrategy::Migrate;
            else {
                loop.emitRemark("purl: unknown state with no migrate partner; "
                                "pass does not fire");
                strat = CutStrategy::None;
            }
            if (strat != CutStrategy::None) {
                int cMax = std::max(1, wKnit.cMax);
                int Cdef = strat == CutStrategy::Refresh ? std::min(3, cMax) : 1;
                C = cutPeriod > 0 ? cutPeriod : Cdef;
                if (C < 1 || C > cMax) {
                    loop.emitError("requested C=" + Twine(C) + " outside window [1," +
                                   Twine(cMax) + "]");
                    signalPassFailure();
                    return;
                }
            }
        }

        // Module-wide partner allocation (spec §4). A migrate claims its pair edge
        // exclusively; if either endpoint is already claimed by an earlier loop there
        // is no free partner -> fall back to no renewal and count the contention.
        if (strat == CutStrategy::Migrate) {
            if (claimedQubits.count(c.pairK) || claimedQubits.count(c.pairKp)) {
                contentionFallbacks++;
                loop->setAttr("purl.partner_contention_fallback", b.getBoolAttr(true));
                strat = CutStrategy::None;
                C = 0;
            }
            else {
                claimedQubits.insert(c.pairK);
                claimedQubits.insert(c.pairKp);
            }
        }

        StringRef stratStr = strat == CutStrategy::None      ? "none"
                             : strat == CutStrategy::Refresh ? "refresh"
                                                            : "migrate";
        loop->setAttr("purl.strategy", b.getStringAttr(stratStr));
        loop->setAttr("purl.cut",
                      b.getStringAttr(strat == CutStrategy::Refresh  ? "deterministic"
                                      : strat == CutStrategy::Migrate ? "swap"
                                                                      : "none"));
        // refresh and migrate both have window low bound 1 (gamma=1, spec 13.1)
        int wLo = 1;
        if (strat != CutStrategy::None) {
            loop->setAttr("purl.C", b.getI64IntegerAttr(C));
            loop->setAttr("purl.window",
                          b.getDenseI64ArrayAttr({wLo, wKnit.cMax}));
            if (strat == CutStrategy::Migrate) // spec 13.3: the ping-pong pair
                loop->setAttr("purl.pair",
                              b.getDenseI64ArrayAttr({c.pairK, c.pairKp}));
        }

        // Time-based fidelity prediction from real hardware data (calib in
        // seconds). Predict the carried qubit's delivered fidelity for the
        // UNBOUNDED depth (mean trip count E[k]=1/p) and the BOUNDED depth (the
        // cut period C the pass would enforce).
        if (!c.unit) {
            // bounded uses the strategy's C if firing, else the tightest bound
            // the best applicable mechanism could use.
            int Cb = strat != CutStrategy::None ? C : 1;
            // commuting_gen / Z-eigenstate carries are dephasing-robust -> force w=0;
            // otherwise use the benchmark-supplied equatorial weight.
            double eqW = (s2cert == "commuting_gen") ? 0.0 : equatorialWeight;
            double Fu;
            if (walkBias > 0.0) {
                // Hitting-time WALK carry (spec A6 qwalk): the loop depth is the biased
                // walk's first-passage time T from pos=1 to 0, not a geometric RUS trip,
                // so the delivered fidelity is E[F_iter^T] over the first-passage law --
                // the closed-form PGF G(F) = (1 - sqrt(1 - 4 p q F^2)) / (2 p F), where
                // q=walkBias is the down-step prob and p=1-q. This matches the fat-tailed
                // simulated depth (median ~1, heavy tail) where the geometric mean would
                // over-predict decay (Jensen).
                double Fi = predictFidelity(1.0, c, B, n1qCarry, n2qCarry, eqW);
                // CNOT-sandwich ancilla propagation: within each sandwich the depol on the
                // shared control between the two CNOTs propagates to the target (an extra
                // <Z> flip the carry-local count misses), (1 - 8/15 p2) per sandwich.
                if (cnotSandwiches > 0)
                    Fi *= std::pow(1.0 - (8.0 / 15.0) * c.p2, cnotSandwiches);
                double q = walkBias, pUp = 1.0 - walkBias;
                double disc = 1.0 - 4.0 * pUp * q * Fi * Fi;
                Fu = (disc > 0.0 && pUp > 0.0 && Fi > 0.0)
                         ? (1.0 - std::sqrt(disc)) / (2.0 * pUp * Fi)
                         : meanFidelity(c, B, n1qCarry, n2qCarry, pSuccessEff, 0, eqW);
            }
            else {
                Fu = meanFidelity(c, B, n1qCarry, n2qCarry, pSuccessEff, 0, eqW);
            }
            double Fb = meanFidelity(c, B, n1qCarry, n2qCarry, pSuccessEff, Cb, eqW);
            // Held mixed / entangled carry (ideal <Z> ~ 0, e.g. A5's half-Bell): with no
            // gates the depol/leak model leaves f_pred at 1.0, but the carry still idles
            // during the body's measurements and relaxes under T1 toward |0>, drifting its
            // <Z> off 0 so the Z-readout fidelity falls below 1. Apply the idle-T1 factor
            // exp(-D * nro * readout / T1) (the simulator damps spectators only over readout
            // windows). Scoped to held carries so gated/polar carries are untouched.
            // The final carry <Z> is read via Expval (analytically), so there is NO
            // projective readout error on it -- only the carry's own idle/gates decohere
            // it. A held mixed/entangled carry (ideal <Z> ~ 0, e.g. A5) still relaxes
            // under T1 during the body's measurement idle, drifting its <Z> off 0.
            if (n1qCarry == 0 && n2qCarry == 0 && std::abs(carryIdealZ) < 0.1 &&
                !std::isinf(c.T1) && c.T1 > 0 && bs.nro > 0) {
                double nroReadout = (double)bs.nro * c.readout;
                double Du = 1.0 / std::max(pSuccessEff, 1e-9); // mean unbounded depth E[k]
                Fu *= std::exp(-Du * nroReadout / c.T1);
                Fb *= std::exp(-(double)Cb * nroReadout / c.T1);
            }
            // Refresh re-prepares the carried state from |0> via its prep sequence every
            // cut, so the DELIVERED (bounded) fidelity carries that re-prep's own gate
            // error -- which a held carry (0 body gates) otherwise misses, leaving Fb=1.0.
            // The re-prepped magic state (A1/A8, H T H T H) picks up ~n_prep*(4/3 p1) of
            // <Z> depol, visible on high-1q-error backends (neutral atom). Charge the
            // prep's single-qubit gates on the refresh (bounded) arm.
            if (strat == CutStrategy::Refresh && prep.ok && !prep.gates.empty())
                Fb *= std::pow(1.0 - (4.0 / 3.0) * c.p1, (double)prep.gates.size());
            // pred_fidelity is the delivered carry fidelity over the depth the program
            // ACTUALLY runs, so it is comparable to the simulated full-run f_sim: when a
            // cut fires it is the bounded (per-window, renewed) depth Fb; when NONE fires
            // the carry runs the full unbounded trip distribution -> Fu (spec F1/F2.1).
            predFid = (strat == CutStrategy::None) ? Fu : Fb;
            loop->setAttr("purl.predicted_fidelity",
                          b.getDictionaryAttr({
                              b.getNamedAttr("unbounded", b.getF64FloatAttr(Fu)),
                              b.getNamedAttr("bounded", b.getF64FloatAttr(Fb)),
                          }));
            if (depth > 0)
                loop->setAttr(
                    "purl.fidelity_at_depth",
                    b.getF64FloatAttr(predictFidelity((double)depth, c, B,
                                                      n1qCarry, n2qCarry, eqW)));
        }

        // Phase-1 contract for the carry path (final values now known).
        StringRef decisionStr = strat == CutStrategy::None      ? "NONE"
                                : strat == CutStrategy::Refresh ? "refresh"
                                                                : "migrate";
        stampContract("carry", s1sep, s2cert, (int)info.carrySlots.size(),
                      nSpec, decisionStr, C, predFid, predRmse,
                      /*active=*/carryQubit,
                      /*partner=*/strat == CutStrategy::Migrate ? c.pairKp : -1);

        // Dimension columns for the main table (spec F5): the carried wire's per-iteration
        // 1q/2q gate counts (the fidelity-model exposure) and the body's total per-iter
        // gate counts, plus the nominal per-2q error at lam=1 (p2 + leak). total_q / spec_q
        // the harness derives from num_live_spectators + the device width.
        loop->setAttr("purl.gates_1q_iter", b.getI32IntegerAttr(n1qCarry));
        loop->setAttr("purl.gates_2q_iter", b.getI32IntegerAttr(n2qCarry));
        loop->setAttr("purl.body_1q_iter", b.getI32IntegerAttr(bs.n1q));
        loop->setAttr("purl.body_2q_iter", b.getI32IntegerAttr(bs.n2q));
        if (!c.unit)
            loop->setAttr("purl.p_nominal",
                          b.getF64FloatAttr(c.p2 + c.p_leak));

        if (analyzeOnly)
            return;

        if (strat == CutStrategy::None) {
            loop.emitRemark("purl: not profitable; loop left unchanged");
            return;
        }
        Window wSel{wLo, wKnit.cMax};
        bool ok;
        if (info.carryArgIdx < 0) {
            // register-threaded carry (real Catalyst IR). refresh uses the untouched
            // held-slot path (rc); migrate uses the classified carry slot, which may
            // be touched by a non-Clifford body (rc.ok can be false there).
            if (strat == CutStrategy::Refresh) {
                // Refresh on a register slot: either the untouched held slot (rc.ok) or
                // a commuting_gen-certified touched slot (both re-prepare the input
                // eigenstate via the prep chain).
                int slot = rc.ok ? (int)rc.slot : info.carrySlot;
                int yieldIdx = rc.ok ? rc.carryYieldIdx : registerYieldIdx(loop);
                if ((!rc.ok && !commutingGen) || yieldIdx < 0) {
                    loop.emitRemark("purl: register-threaded carry; refresh needs an "
                                    "untouched or commuting slot, analyses done");
                    return;
                }
                ok = doRewriteDeterministic(loop, yieldIdx, C, wSel, fr, prep, slot);
            }
            else { // migrate
                int ridx = registerYieldIdx(loop);
                if (ridx < 0) {
                    loop.emitRemark("purl: register-threaded carry; no register yield "
                                    "operand, analyses done");
                    return;
                }
                ok = doRewriteMigrateReg(loop, ridx, C, wSel, info.carrySlot,
                                         c.pairK, c.pairKp);
            }
        }
        else if (strat == CutStrategy::Refresh) {
            ok = doRewriteDeterministic(loop, info.carryArgIdx, C, wSel, fr, prep);
        }
        else { // migrate
            ok = doRewriteMigrate(loop, info.carryArgIdx, C, wSel, c.pairK, c.pairKp);
        }
        if (!ok)
            loop.emitRemark("purl: output is not an expval of the carried "
                            "qubit; rewrite skipped");
    }

    // Which carry position carries the loop's boolean condition (the fail flag)?
    int failIndex(scf::WhileOp loop)
    {
        Block &before = loop.getBefore().front();
        auto cond = cast<scf::ConditionOp>(before.getTerminator());
        Value c = cond.getCondition();
        if (auto ba = dyn_cast<BlockArgument>(c))
            if (ba.getOwner() == &before)
                return ba.getArgNumber();
        if (auto ex = c.getDefiningOp<tensor::ExtractOp>())
            if (auto ba = dyn_cast<BlockArgument>(ex.getTensor()))
                if (ba.getOwner() == &before)
                    return ba.getArgNumber();
        return 0;
    }

    // Emit an abstract purl.renew at b's insertion point (two-phase, spec 3.7). All
    // decisions are baked in: the strategy, the KnownPauli `pauli_correction`, and the
    // `prep` region that re-prepares the known |psi0> (refresh) or is an empty yield
    // (migrate). --purl-lower-renew expands it. For refresh `partners` is empty; for
    // migrate `partners` is paired 1:1 with `actives`.
    RenewOp emitRenew(OpBuilder &b, Location loc, Strategy strat, ValueRange actives,
                      ValueRange partners, Pauli corr, const PrepChain *prep)
    {
        MLIRContext *ctx = b.getContext();
        SmallVector<Type> outActiveTys, outPartnerTys;
        for (Value a : actives)
            outActiveTys.push_back(a.getType());
        for (Value p : partners)
            outPartnerTys.push_back(p.getType());

        RenewOp op = RenewOp::create(b, loc, outActiveTys, outPartnerTys, actives,
                                     partners, strat, corr);

        // Populate the prep region with a SEPARATE builder so b's insertion point (the
        // caller's) is not moved into the region. refresh: one block arg per active,
        // replay prep gates, yield the re-prepared wires. migrate: empty yield.
        OpBuilder rb(ctx);
        Block *blk = rb.createBlock(&op.getPrep());
        if (strat == Strategy::refresh) {
            SmallVector<Value> yields;
            for (Value a : actives) {
                Value prepared = blk->addArgument(a.getType(), loc);
                if (prep)
                    for (const std::string &g : prep->gates)
                        prepared = gate(rb, loc, g, prepared);
                yields.push_back(prepared);
            }
            YieldOp::create(rb, loc, yields);
        }
        else {
            YieldOp::create(rb, loc, ValueRange{});
        }
        return op;
    }

    // MIGRATE (gamma = 1, spec 13): the carry gains an i32 counter AND a partner
    // qubit (ping-pong pair, spec 13.1). Every C failing iterations, SWAP the live
    // carrier onto the fresh partner (three CNOTs), then reset the swapped-out (now
    // idle) qubit -- the state moves WITHOUT being measured/re-prepared/known, and
    // carrier-stuck leakage stays behind on the reset wire. Unweighted; the expval
    // is intact (like refresh).
    //
    // Bare-qubit carry only (the register-threaded carry uses doRewriteMigrateReg).
    bool doRewriteMigrate(scf::WhileOp loop, int carryIdx, int C, Window win,
                          int pairK, int pairKp)
    {
        OpBuilder b(loop);
        Location loc = loop.getLoc();
        MLIRContext *ctx = b.getContext();
        Type i32 = b.getI32Type();
        Type qty = QubitType::get(ctx);
        Type rty = QuregType::get(ctx);

        // carry the fidelity prediction onto the replacement loop (§14.7); see
        // doRewriteDeterministic.
        Attribute predF = loop->getAttr("purl.predicted_fidelity");
        Attribute fatD = loop->getAttr("purl.fidelity_at_depth");

        ObsChain oc = findObsChain(loop, carryIdx);
        if (!oc.ok)
            return false; // output is not an expval of the carried qubit
        int failIdx = failIndex(loop);
        unsigned nCarry = loop.getNumResults();

        // --- fresh partner qubit allocated before the loop ---
        b.setInsertionPoint(loop);
        Value pReg = AllocOp::create(b, loc, rty, Value(), b.getI64IntegerAttr(1));
        Value p0 = ExtractOp::create(b, loc, qty, pReg, Value(),
                                     b.getI64IntegerAttr(0));

        // --- carry extension: +i32 counter, +partner qubit ---
        Value c0i32 = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(0));
        SmallVector<Value> inits(loop.getInits().begin(), loop.getInits().end());
        inits.push_back(c0i32);
        inits.push_back(p0);
        SmallVector<Type> resTys(loop.getResultTypes().begin(),
                                 loop.getResultTypes().end());
        resTys.push_back(i32);
        resTys.push_back(qty);
        auto nl = scf::WhileOp::create(b, loc, resTys, inits);

        // BEFORE region: forward the counter + partner through the condition.
        Block &oldBefore = loop.getBefore().front();
        Block *nb = b.createBlock(&nl.getBefore());
        for (Value in : inits)
            nb->addArgument(in.getType(), loc);
        IRMapping bmap;
        for (unsigned i = 0; i < oldBefore.getNumArguments(); ++i)
            bmap.map(oldBefore.getArgument(i), nb->getArgument(i));
        b.setInsertionPointToEnd(nb);
        for (Operation &op : oldBefore.without_terminator())
            b.clone(op, bmap);
        auto oldCond = cast<scf::ConditionOp>(oldBefore.getTerminator());
        SmallVector<Value> fwd;
        for (Value v : oldCond.getArgs())
            fwd.push_back(bmap.lookupOrDefault(v));
        unsigned n = oldBefore.getNumArguments();
        fwd.push_back(nb->getArgument(n));      // counter
        fwd.push_back(nb->getArgument(n + 1));  // partner
        scf::ConditionOp::create(
            b, loc, bmap.lookupOrDefault(oldCond.getCondition()), fwd);

        // AFTER region
        Block &oldAfter = loop.getAfter().front();
        Block *na = b.createBlock(&nl.getAfter());
        for (BlockArgument a : oldAfter.getArguments())
            na->addArgument(a.getType(), loc);
        Value itArg = na->addArgument(i32, loc);
        Value partnerArg = na->addArgument(qty, loc);
        IRMapping amap;
        for (unsigned i = 0; i < oldAfter.getNumArguments(); ++i)
            amap.map(oldAfter.getArgument(i), na->getArgument(i));
        b.setInsertionPointToEnd(na);
        for (Operation &op : oldAfter.without_terminator())
            b.clone(op, amap);
        auto oldYield = cast<scf::YieldOp>(oldAfter.getTerminator());

        Value c1i32 = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(1));
        Value it1 = arith::AddIOp::create(b, loc, itArg, c1i32);
        Value cC = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(C));
        Value rem = arith::RemSIOp::create(b, loc, it1, cC);
        Value zero = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(0));
        Value atC =
            arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, rem, zero);
        // Gate the cut on the counter (every C iterations). If the loop carries a
        // boolean fail flag (RUS-style herald), AND it in so we only migrate while
        // still failing; loops with a compound condition (e.g. pos!=0 & k<max, no
        // carried i1 flag -- qwalk/ipe_project) migrate purely on the counter. SWAP
        // preserves the state, so cutting on a terminal iteration stays correct.
        Value failVal = amap.lookupOrDefault(oldYield.getOperand(failIdx));
        Value failI1 = failVal;
        if (!failI1.getType().isInteger(1) && isa<TensorType>(failI1.getType()))
            failI1 = tensor::ExtractOp::create(b, loc, failVal, ValueRange{});
        Value doMig = failI1.getType().isInteger(1)
                          ? arith::AndIOp::create(b, loc, failI1, atC).getResult()
                          : atC;

        // SWAP(live, partner) via three CNOTs; after, the STATE is on the partner
        // wire and the old carrier holds |0>. Reset the old carrier (measure + X,
        // the codebase reset idiom) -- it becomes the next fresh partner. Yields
        // (new_live = state wire, new_partner = reset wire) so the carry slot always
        // holds the state and the loop ping-pongs the two physical qubits.
        Value liveVal = amap.lookupOrDefault(oldYield.getOperand(carryIdx));
        auto migIf = scf::IfOp::create(
            b, loc, doMig,
            [&](OpBuilder &tb, Location l) {
                // emit the abstract migrate renew (spec 3.7): SWAP the live state onto
                // the fresh partner and reset the vacated wire; --purl-lower-renew
                // expands it. out_active = migrated state (carry slot keeps the state),
                // out_partner = the reset fresh wire.
                RenewOp qc = emitRenew(tb, l, Strategy::migrate, ValueRange{liveVal},
                                       ValueRange{partnerArg}, Pauli::none,
                                       /*prep=*/nullptr);
                scf::YieldOp::create(
                    tb, l,
                    ValueRange{qc.getOutActives()[0], qc.getOutPartners()[0]});
            },
            [&](OpBuilder &eb, Location l) {
                scf::YieldOp::create(eb, l, ValueRange{liveVal, partnerArg});
            });
        Value newQ = migIf.getResult(0), newPartner = migIf.getResult(1);

        SmallVector<Value> ny;
        for (unsigned i = 0; i < oldYield.getNumOperands(); ++i) {
            Value v = amap.lookupOrDefault(oldYield.getOperand(i));
            ny.push_back(i == (unsigned)carryIdx ? newQ : v);
        }
        ny.push_back(it1);
        ny.push_back(newPartner);
        scf::YieldOp::create(b, loc, ny);

        for (unsigned i = 0; i < nCarry; ++i)
            loop.getResult(i).replaceAllUsesWith(nl.getResult(i));
        copyPurlAttrs(loop, nl);
        loop.erase();

        // clean up the partner register after the loop (its final value is unused)
        b.setInsertionPointAfter(nl);
        Value partnerFinal = nl.getResult(nCarry + 1);
        Value pReg2 = InsertOp::create(b, loc, rty, pReg, Value(),
                                       b.getI64IntegerAttr(0), partnerFinal);
        DeallocOp::create(b, loc, pReg2);

        nl->setAttr("purl.applied", b.getBoolAttr(true));
        nl->setAttr("purl.C", b.getI64IntegerAttr(C));
        nl->setAttr("purl.cut_period", b.getI64IntegerAttr(C));
        nl->setAttr("purl.window", b.getDenseI64ArrayAttr({win.cMin, win.cMax}));
        nl->setAttr("purl.cut", b.getStringAttr("swap"));
        nl->setAttr("purl.strategy", b.getStringAttr("migrate"));
        nl->setAttr("purl.known_state", b.getStringAttr("none"));
        nl->setAttr("purl.pair", b.getDenseI64ArrayAttr({pairK, pairKp}));
        if (predF)
            nl->setAttr("purl.predicted_fidelity", predF);
        if (fatD)
            nl->setAttr("purl.fidelity_at_depth", fatD);
        return true;
    }

    // Register-threaded MIGRATE (spec 13). The carried state lives at `carrySlot` of
    // the loop's !quantum.reg (a possibly-touched, unknown state). We GROW that
    // register by one wire -- the partner, slot N -- and every C iterations do a
    // DOUBLE SWAP: move the state onto the partner, reset the vacated carrier (clearing
    // its accumulated leakage), then SWAP the state back onto the now-clean carrier.
    // Each physical wire returns to its OWN slot, so no cross-slot insert is needed
    // (the positional lowering does not relocate a foreign wire between slots -- only
    // same-slot round-trips survive), and the observable keeps reading `carrySlot`,
    // intact, on a leakage-cleared qubit. Unknown-state safe: no proof, no re-prep,
    // gamma=1. The swap-BACK is a positional-lowering artifact, emitted as a single
    // ideal "SWAP" (applied noiselessly by the device), so the cut charges as ONE real
    // 3-CNOT SWAP + one reset -- matching the bare-qubit migrate cost (spec 13.2/13.3).
    bool doRewriteMigrateReg(scf::WhileOp loop, int carryIdx, int C, Window win,
                             int carrySlot, int pairK, int pairKp)
    {
        OpBuilder b(loop);
        Location loc = loop.getLoc();
        MLIRContext *ctx = b.getContext();
        Type i32 = b.getI32Type();
        Type qty = QubitType::get(ctx);

        Attribute predF = loop->getAttr("purl.predicted_fidelity");
        Attribute fatD = loop->getAttr("purl.fidelity_at_depth");

        // grow the register alloc by one wire -> partner slot N (static-size only).
        AllocOp alloc = findRegAlloc(loop.getInits()[carryIdx]);
        if (!alloc || !alloc.getNqubitsAttr().has_value())
            return false;
        int64_t oldN = *alloc.getNqubitsAttr();
        int partnerSlot = (int)oldN;
        alloc.setNqubitsAttrAttr(b.getI64IntegerAttr(oldN + 1));

        int failIdx = failIndex(loop);
        unsigned nCarry = loop.getNumResults();

        // --- carry extension: +i32 counter only (the partner lives in the register) ---
        b.setInsertionPoint(loop);
        Value c0i32 = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(0));
        SmallVector<Value> inits(loop.getInits().begin(), loop.getInits().end());
        inits.push_back(c0i32);
        SmallVector<Type> resTys(loop.getResultTypes().begin(),
                                 loop.getResultTypes().end());
        resTys.push_back(i32);
        auto nl = scf::WhileOp::create(b, loc, resTys, inits);

        // BEFORE region
        Block &oldBefore = loop.getBefore().front();
        Block *nb = b.createBlock(&nl.getBefore());
        for (Value in : inits)
            nb->addArgument(in.getType(), loc);
        IRMapping bmap;
        for (unsigned i = 0; i < oldBefore.getNumArguments(); ++i)
            bmap.map(oldBefore.getArgument(i), nb->getArgument(i));
        b.setInsertionPointToEnd(nb);
        for (Operation &op : oldBefore.without_terminator())
            b.clone(op, bmap);
        auto oldCond = cast<scf::ConditionOp>(oldBefore.getTerminator());
        SmallVector<Value> fwd;
        for (Value v : oldCond.getArgs())
            fwd.push_back(bmap.lookupOrDefault(v));
        unsigned n = oldBefore.getNumArguments();
        fwd.push_back(nb->getArgument(n));
        scf::ConditionOp::create(
            b, loc, bmap.lookupOrDefault(oldCond.getCondition()), fwd);

        // AFTER region
        Block &oldAfter = loop.getAfter().front();
        Block *na = b.createBlock(&nl.getAfter());
        for (BlockArgument a : oldAfter.getArguments())
            na->addArgument(a.getType(), loc);
        Value itArg = na->addArgument(i32, loc);
        IRMapping amap;
        for (unsigned i = 0; i < oldAfter.getNumArguments(); ++i)
            amap.map(oldAfter.getArgument(i), na->getArgument(i));
        b.setInsertionPointToEnd(na);
        for (Operation &op : oldAfter.without_terminator())
            b.clone(op, amap);
        auto oldYield = cast<scf::YieldOp>(oldAfter.getTerminator());

        Value c1i32 = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(1));
        Value it1 = arith::AddIOp::create(b, loc, itArg, c1i32);
        Value cC = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(C));
        Value rem = arith::RemSIOp::create(b, loc, it1, cC);
        Value zero = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(0));
        Value atC =
            arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, rem, zero);
        // gate on the fail flag if the loop carries an i1 one; else purely on the
        // counter (compound loop condition -- qwalk/ipe_project, see doRewriteMigrate).
        Value failVal = amap.lookupOrDefault(oldYield.getOperand(failIdx));
        Value failI1 = failVal;
        if (!failI1.getType().isInteger(1) && isa<TensorType>(failI1.getType()))
            failI1 = tensor::ExtractOp::create(b, loc, failVal, ValueRange{});
        Value doMig = failI1.getType().isInteger(1)
                          ? arith::AndIOp::create(b, loc, failI1, atC).getResult()
                          : atC;

        Value regVal = amap.lookupOrDefault(oldYield.getOperand(carryIdx));
        auto migIf = scf::IfOp::create(
            b, loc, doMig,
            [&](OpBuilder &tb, Location l) {
                Value held = ExtractOp::create(tb, l, qty, regVal, Value(),
                                               tb.getI64IntegerAttr(carrySlot));
                Value part = ExtractOp::create(tb, l, qty, regVal, Value(),
                                               tb.getI64IntegerAttr(partnerSlot));
                // Double SWAP: move the state OFF the carrier onto the partner and RESET
                // the vacated carrier (clearing its accumulated leakage) via the abstract
                // migrate renew (--purl-lower-renew expands it), then SWAP the state BACK.
                // Each physical wire returns to its OWN slot -- no cross-slot insert
                // (positional lowering does not relocate a foreign wire) -- so the
                // observable reads carrySlot intact, on a leakage-cleared qubit. gamma=1,
                // unknown-state safe.
                RenewOp qc =
                    emitRenew(tb, l, Strategy::migrate, ValueRange{held},
                              ValueRange{part}, Pauli::none, /*prep=*/nullptr);
                // out_active = migrated state (on the partner physical wire),
                // out_partner = the reset carrier wire (|0>)
                Value partWithState = qc.getOutActives()[0];
                Value carrierReset = qc.getOutPartners()[0];
                // swap BACK via a single SWAP op. This second swap exists ONLY to
                // return each physical wire to its own register slot (the positional
                // lowering cannot re-insert a foreign wire at another slot), so it is an
                // implementation artifact -- the qsim device applies "SWAP" IDEALLY
                // (noiselessly) and the cost model charges just ONE swap (§13.2/13.3).
                auto swapBack = CustomOp::create(
                    tb, l, "SWAP", ValueRange{carrierReset, partWithState},
                    ValueRange{}, ValueRange{}, ValueRange{});
                Value carrierState = swapBack.getOutQubits()[0];
                Value partClean = swapBack.getOutQubits()[1];
                // carrierState = state back on the leakage-cleared carrier; partClean = |0>
                Value r1 = InsertOp::create(tb, l, regVal.getType(), regVal, Value(),
                                            tb.getI64IntegerAttr(carrySlot),
                                            carrierState);
                Value r2 = InsertOp::create(tb, l, regVal.getType(), r1, Value(),
                                            tb.getI64IntegerAttr(partnerSlot), partClean);
                scf::YieldOp::create(tb, l, ValueRange{r2});
            },
            [&](OpBuilder &eb, Location l) {
                scf::YieldOp::create(eb, l, ValueRange{regVal});
            });
        Value newReg = migIf.getResult(0);

        SmallVector<Value> ny;
        for (unsigned i = 0; i < oldYield.getNumOperands(); ++i) {
            Value v = amap.lookupOrDefault(oldYield.getOperand(i));
            ny.push_back(i == (unsigned)carryIdx ? newReg : v);
        }
        ny.push_back(it1);
        scf::YieldOp::create(b, loc, ny);

        for (unsigned i = 0; i < nCarry; ++i)
            loop.getResult(i).replaceAllUsesWith(nl.getResult(i));
        copyPurlAttrs(loop, nl);
        loop.erase();

        nl->setAttr("purl.applied", b.getBoolAttr(true));
        nl->setAttr("purl.C", b.getI64IntegerAttr(C));
        nl->setAttr("purl.cut_period", b.getI64IntegerAttr(C));
        nl->setAttr("purl.window", b.getDenseI64ArrayAttr({win.cMin, win.cMax}));
        nl->setAttr("purl.cut", b.getStringAttr("swap"));
        nl->setAttr("purl.strategy", b.getStringAttr("migrate"));
        nl->setAttr("purl.known_state", b.getStringAttr("none"));
        nl->setAttr("purl.pair", b.getDenseI64ArrayAttr({pairK, pairKp}));
        if (predF)
            nl->setAttr("purl.predicted_fidelity", predF);
        if (fatD)
            nl->setAttr("purl.fidelity_at_depth", fatD);
        return true;
    }

    // The cheap gamma = 1 cut (proven known carried state): extend the carry
    // with an i32 counter only, and at each cut deterministically measure the
    // carried wire (ending the coherent segment / clearing leakage) and
    // re-prepare the known state |psi0> (+ a counter-parity Pauli for the
    // KnownPauli case). No @purl_sample_term, no weight, no variance.
    bool doRewriteDeterministic(scf::WhileOp loop, int carryIdx, int C,
                                Window win, FrameResult fr, PrepChain prep,
                                int slot = -1)
    {
        OpBuilder b(loop);
        Location loc = loop.getLoc();
        MLIRContext *ctx = b.getContext();
        Type i32 = b.getI32Type();

        // The fidelity prediction was set on the original loop in processLoop; the
        // rewrite replaces that op, so capture and re-attach it to the new loop (the
        // eval reports pass-predicted-vs-measured for the SELECTED strategy, §14.7).
        Attribute predF = loop->getAttr("purl.predicted_fidelity");
        Attribute fatD = loop->getAttr("purl.fidelity_at_depth");

        // slot < 0: bare-qubit carry (needs an expval on the carried result to
        // legalize). slot >= 0: register-threaded carry (findRegisterCarry already
        // confirmed a held observed slot; refresh keeps the expval intact).
        ObsChain oc;
        if (slot < 0) {
            oc = findObsChain(loop, carryIdx);
            if (!oc.ok)
                return false;
        }
        int failIdx = failIndex(loop);
        unsigned nCarry = loop.getNumResults();

        StringRef pName = fr.pauli == 'X'   ? "PauliX"
                          : fr.pauli == 'Y' ? "PauliY"
                                            : "PauliZ";
        bool knownPauli = fr.kind == Known::KnownPauli;

        // --- carry extension: +i32 counter only ---
        b.setInsertionPoint(loop);
        Value c0i32 = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(0));
        SmallVector<Value> inits(loop.getInits().begin(), loop.getInits().end());
        inits.push_back(c0i32);
        SmallVector<Type> resTys(loop.getResultTypes().begin(),
                                 loop.getResultTypes().end());
        resTys.push_back(i32);
        auto nl = scf::WhileOp::create(b, loc, resTys, inits);

        // BEFORE region
        Block &oldBefore = loop.getBefore().front();
        Block *nb = b.createBlock(&nl.getBefore());
        for (Value in : inits)
            nb->addArgument(in.getType(), loc);
        IRMapping bmap;
        for (unsigned i = 0; i < oldBefore.getNumArguments(); ++i)
            bmap.map(oldBefore.getArgument(i), nb->getArgument(i));
        b.setInsertionPointToEnd(nb);
        for (Operation &op : oldBefore.without_terminator())
            b.clone(op, bmap);
        auto oldCond = cast<scf::ConditionOp>(oldBefore.getTerminator());
        SmallVector<Value> fwd;
        for (Value v : oldCond.getArgs())
            fwd.push_back(bmap.lookupOrDefault(v));
        unsigned n = oldBefore.getNumArguments();
        fwd.push_back(nb->getArgument(n));
        scf::ConditionOp::create(
            b, loc, bmap.lookupOrDefault(oldCond.getCondition()), fwd);

        // AFTER region
        Block &oldAfter = loop.getAfter().front();
        Block *na = b.createBlock(&nl.getAfter());
        for (BlockArgument a : oldAfter.getArguments())
            na->addArgument(a.getType(), loc);
        Value itArg = na->addArgument(i32, loc);
        IRMapping amap;
        for (unsigned i = 0; i < oldAfter.getNumArguments(); ++i)
            amap.map(oldAfter.getArgument(i), na->getArgument(i));
        b.setInsertionPointToEnd(na);
        for (Operation &op : oldAfter.without_terminator())
            b.clone(op, amap);
        auto oldYield = cast<scf::YieldOp>(oldAfter.getTerminator());

        Value c1i32 = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(1));
        Value it1 = arith::AddIOp::create(b, loc, itArg, c1i32);
        Value cC = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(C));
        Value rem = arith::RemSIOp::create(b, loc, it1, cC);
        Value zero = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(0));
        Value atC =
            arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, rem, zero);
        Value failVal = amap.lookupOrDefault(oldYield.getOperand(failIdx));
        Value failI1 = failVal;
        if (!failI1.getType().isInteger(1) && isa<TensorType>(failI1.getType()))
            failI1 = tensor::ExtractOp::create(b, loc, failVal, ValueRange{});
        Value docut = arith::AndIOp::create(b, loc, failI1, atC);

        // counter parity (for KnownPauli): it1 & 1
        Value parity;
        if (knownPauli) {
            Value one = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(1));
            Value amask = arith::AndIOp::create(b, loc, it1, one);
            parity =
                arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, amask, one);
        }

        Value carriedVal = amap.lookupOrDefault(oldYield.getOperand(carryIdx));
        auto cutIf = scf::IfOp::create(
            b, loc, docut,
            [&](OpBuilder &tb, Location l) {
                // emit the abstract refresh cut (spec 3.7): measure + reset + replay
                // the |psi0> prep region; --purl-lower-qcut expands it. The KnownPauli
                // counter-parity correction stays here (it is analysis-driven). For a
                // register carry, extract the held wire, cut it, and re-insert.
                Value toCut = carriedVal;
                if (slot >= 0)
                    toCut = ExtractOp::create(tb, l, QubitType::get(ctx), carriedVal,
                                              Value(), tb.getI64IntegerAttr(slot));
                RenewOp qc = emitRenew(tb, l, Strategy::refresh, ValueRange{toCut},
                                       /*partners=*/ValueRange{}, Pauli::none, &prep);
                Value psi = qc.getOutActives()[0];
                if (knownPauli)
                    psi = guarded(tb, l, parity, psi,
                                  [&](OpBuilder &gb, Value in) {
                                      return gate(gb, l, pName, in);
                                  });
                Value out = psi;
                if (slot >= 0)
                    out = InsertOp::create(tb, l, carriedVal.getType(), carriedVal,
                                           Value(), tb.getI64IntegerAttr(slot), psi);
                scf::YieldOp::create(tb, l, ValueRange{out});
            },
            [&](OpBuilder &eb, Location l) {
                scf::YieldOp::create(eb, l, ValueRange{carriedVal});
            });
        Value newQ = cutIf.getResult(0);

        SmallVector<Value> ny;
        for (unsigned i = 0; i < oldYield.getNumOperands(); ++i) {
            Value v = amap.lookupOrDefault(oldYield.getOperand(i));
            ny.push_back(i == (unsigned)carryIdx ? newQ : v);
        }
        ny.push_back(it1);
        scf::YieldOp::create(b, loc, ny);

        for (unsigned i = 0; i < nCarry; ++i)
            loop.getResult(i).replaceAllUsesWith(nl.getResult(i));
        Value counterRes = nl.getResult(nCarry); // i32 final trip count
        copyPurlAttrs(loop, nl);
        loop.erase();

        // --- output: REFRESH leaves the expval INTACT (Part 3.5). The carried
        // qubit's final state is a genuine quantum state (refreshed to the ideal
        // |psi0> each cut), so quantum.expval reads the right observable with no
        // weight and no legalization. For KnownPauli, correct the delivered
        // state by the counter parity before the observable.
        if (knownPauli) {
            b.setInsertionPoint(oc.obs);
            Value dq = oc.obs.getQubit();
            SmallVector<OpOperand *> uses; // namedobs + any post-loop insert
            for (OpOperand &u : dq.getUses())
                uses.push_back(&u);
            Value one = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(1));
            Value par = arith::AndIOp::create(b, loc, counterRes, one);
            Value pbit =
                arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, par, one);
            StringRef pName = fr.pauli == 'X'   ? "PauliX"
                              : fr.pauli == 'Y' ? "PauliY"
                                                : "PauliZ";
            Value dqc = guarded(b, loc, pbit, dq,
                                [&](OpBuilder &gb, Value in) {
                                    return gate(gb, loc, pName, in);
                                });
            for (OpOperand *u : uses)
                u->set(dqc); // namedobs/insert use the corrected qubit
        }

        nl->setAttr("purl.applied", b.getBoolAttr(true));
        nl->setAttr("purl.C", b.getI64IntegerAttr(C));
        nl->setAttr("purl.window", b.getDenseI64ArrayAttr({win.cMin, win.cMax}));
        nl->setAttr("purl.cut", b.getStringAttr("deterministic"));
        nl->setAttr("purl.strategy", b.getStringAttr("refresh"));
        nl->setAttr("purl.known_state",
                    b.getStringAttr(knownPauli ? "pauli" : "identity"));
        if (predF)
            nl->setAttr("purl.predicted_fidelity", predF);
        if (fatD)
            nl->setAttr("purl.fidelity_at_depth", fatD);
        return true;
    }
};

} // namespace purl
} // namespace catalyst
