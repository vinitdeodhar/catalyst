// Copyright 2026 Xanadu Quantum Technologies Inc.
//
// Standalone smoke test for the 3-level qutrit QSimQubit device (Phase 6).
// Not part of the CMake build; compile + run manually from the repo root:
//
//   g++ -std=c++20 -fopenmp -O2 \
//     -I runtime/include -I runtime/lib/backend/common \
//     -I runtime/lib/backend/qsim_qubit \
//     runtime/lib/backend/qsim_qubit/qutrit_smoke_test.cpp -o /tmp/qutrit_smoke \
//   && /tmp/qutrit_smoke
//
// Validates the qutrit physics that the 2-level device could not express: real |2>
// leakage (out of the computational subspace), and the honest multilevel reset
// (PurlResetMultilevel) clearing |2> where a binary reset cannot.

#include "QSimQubit.hpp"
#include <cmath>
#include <cstdio>

using namespace Catalyst::Runtime::Devices;

static int fails = 0;
static void chk(const char *what, double got, double want, double tol = 1e-9)
{
    bool ok = std::fabs(got - want) <= tol;
    printf("  [%s] %s: got %.6f want %.6f\n", ok ? "OK" : "FAIL", what, got, want);
    if (!ok)
        fails++;
}
static void chk_near(const char *what, double got, double want, double tol)
{
    bool ok = std::fabs(got - want) <= tol;
    printf("  [%s] %s: got %.4f want ~%.4f\n", ok ? "OK" : "FAIL", what, got, want);
    if (!ok)
        fails++;
}

int main()
{
    // 1. noiseless |1>: X|0> -> <Z> = -1
    {
        QSimQubit d("lam:0");
        auto q = d.AllocateQubits(1);
        d.NamedOperation("PauliX", {}, {q[0]});
        auto o = d.Observable(ObsId::PauliZ, {}, {q[0]});
        chk("X|0> Z", d.Expval(o), -1.0);
    }
    // 2. noiseless Bell: H,CNOT -> single-wire <Z0> = 0
    {
        QSimQubit d("lam:0");
        auto q = d.AllocateQubits(2);
        d.NamedOperation("Hadamard", {}, {q[0]});
        d.NamedOperation("CNOT", {}, {q[0], q[1]});
        auto o = d.Observable(ObsId::PauliZ, {}, {q[0]});
        chk("Bell Z0", d.Expval(o), 0.0);
    }
    // 3. PurlResetMultilevel clears |1>: X, reset -> <Z> = +1
    {
        QSimQubit d("lam:0");
        auto q = d.AllocateQubits(1);
        d.NamedOperation("PauliX", {}, {q[0]});
        d.NamedOperation("PurlResetMultilevel", {}, {q[0]});
        auto o = d.Observable(ObsId::PauliZ, {}, {q[0]});
        chk("reset Z", d.Expval(o), 1.0);
    }
    // 4. heavy leakage: a 2q gate at p_leak=1 moves |1> -> |2>; <Z> -> 0 (out of subspace)
    {
        QSimQubit d("lam:1,p_leak:1.0,T1:1e9,T2:1e9");
        auto q = d.AllocateQubits(2);
        d.NamedOperation("PauliX", {}, {q[0]});
        d.NamedOperation("CNOT", {}, {q[0], q[1]});
        auto o = d.Observable(ObsId::PauliZ, {}, {q[0]});
        chk_near("leak Z0 (|2> out of subspace)", d.Expval(o), 0.0, 1e-9);
    }
    // 5. multilevel reset clears |2>: leak then PurlResetMultilevel -> <Z> = +1
    {
        QSimQubit d("lam:1,p_leak:1.0,T1:1e9,T2:1e9");
        auto q = d.AllocateQubits(2);
        d.NamedOperation("PauliX", {}, {q[0]});
        d.NamedOperation("CNOT", {}, {q[0], q[1]});
        d.NamedOperation("PurlResetMultilevel", {}, {q[0]});
        auto o = d.Observable(ObsId::PauliZ, {}, {q[0]});
        chk("leak+multilevel-reset Z0", d.Expval(o), 1.0);
    }
    // 6. ablation: a binary reset (Measure + conditional X) CANNOT clear |2>; the wire
    //    stays leaked so <Z> = 0. This is why the honest multilevel reset is needed.
    {
        QSimQubit d("lam:1,p_leak:1.0,T1:1e9,T2:1e9");
        auto q = d.AllocateQubits(2);
        d.NamedOperation("PauliX", {}, {q[0]});
        d.NamedOperation("CNOT", {}, {q[0], q[1]});
        auto r = d.Measure(q[0], std::nullopt); // measure (garbage on |2>)
        if (*r)
            d.NamedOperation("PauliX", {}, {q[0]}); // conditional-X on {0,1}: no-op on |2>
        auto o = d.Observable(ObsId::PauliZ, {}, {q[0]});
        chk_near("binary-reset leaves |2> (Z0=0)", d.Expval(o), 0.0, 1e-9);
    }
    printf(fails ? "\nSMOKE FAILED (%d)\n" : "\nSMOKE OK\n", fails);
    return fails ? 1 : 0;
}
