// Copyright 2026 Xanadu Quantum Technologies Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

#pragma once

// QSimQubit -- a Catalyst runtime device (QuantumDevice plugin): a 3-level QUTRIT
// ({|0>,|1>,|2>}^N) Monte-Carlo TRAJECTORY statevector simulator with the Purl
// honest-physics noise model (spec PURL-EVAL-V2 §3.1). It is the execution backend
// for Suite A: a compiled Catalyst program -- with the two Purl passes in the
// pipeline -- runs against the SAME hardware calibration the passes read, so
// delivered fidelity under decoherence + leakage is measured end to end.
//
// Why qutrit: |2> is a REAL amplitude (not a classical flag). Leakage moves |1> ->
// |2> population; a 2q gate touching a |2> operand suffers depolarizing seepage +
// phase scrambling; T1 relaxes |2> -> |1> -> |0>; neutral-atom heating raises the
// per-gate leak rate with a per-wire gate-count age that is cleared ONLY by the
// multilevel reset (PurlResetMultilevel) or a cold-partner migrate swap. The naive
// binary reset (measure + conditional-X) canNOT clear |2>, which the Suite-A leakage
// ablation exposes.
//
// The flat calibration (T1/T2, gate/readout/tau durations, p1/p2/p_ro/p_meas,
// p_leak, heating_eta) and the global noise scale `lam` arrive as device kwargs; the
// Python device flattens them from the shared calibration JSON via the same loader
// the passes use. One trajectory per execution; the eval harness averages over
// shots x seeds.
//
// State: psi_ is a base-3 statevector of dimension 3^n (qutrit q's trit =
// (idx / 3^q) % 3, little-endian). The big kernels are OpenMP-parallelized.

#include <cmath>
#include <complex>
#include <cstdlib>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "DataView.hpp"
#include "QuantumDevice.hpp"
#include "Types.h"
#include "Utils.hpp"

namespace Catalyst::Runtime::Devices {

using cd = std::complex<double>;

class QSimQubit final : public Catalyst::Runtime::QuantumDevice {
    // --- calibration (flat, kwargs; SI seconds / probabilities) ---
    double gate1q_ = 30e-9, gate2q_ = 60e-9, readout_ = 700e-9, tau_ = 500e-9;
    double T1_ = INFINITY, T2_ = INFINITY;
    double p1_ = 0.0, p2_ = 0.0, p_ro_ = 0.0, p_meas_ = 0.0, p_leak_ = 0.0;
    double p_leak_partner_ = 0.0;     // leakage on the migrate partner (clean) edge
    long partner_qubit_ = -1;         // migrate partner qubit index (grown top slot)
    double heating_eta_ = 0.0;        // neutral-atom per-2q-gate heating: effective
                                      // leak rate += heating_eta * age (gate count),
                                      // cleared on multilevel reset / cold-partner swap.
    double tau_age_ = INFINITY;       // legacy aging scale (leak *= 1 + age/tau_age);
                                      // INF = off. heating_eta is the §2 model.
    double lam_ = 1.0;                 // global noise scale (0 = exactly noiseless)
    double inv_T1_ = 0.0, inv_Tphi_ = 0.0;

    // --- trajectory state (base-3) ---
    std::size_t n_ = 0, shots_ = 0;
    std::size_t live_ = 0;            // qubits allocated but not yet released
    std::size_t dim_ = 1;            // 3^n_
    std::vector<std::size_t> pow3_;  // pow3_[q] = 3^q
    std::vector<cd> psi_;            // qutrit statevector, base-3 little-endian
    std::vector<double> age_;        // per-qubit accumulated 2q-gate count (heating)
    std::mt19937 own_rng_{0};
    std::mt19937 *rng_ = &own_rng_;  // -> the shared persistent PRNG (see SetDevicePRNG)

    // Process-persistent trajectory PRNG. Catalyst re-creates the ExecutionContext per
    // program execution (and a fresh device instance), so a per-instance PRNG re-seeds
    // identically every shot -> deterministic trajectory. This static generator is seeded
    // ONCE from the runtime seed and ADVANCES across all shots, so each shot is an
    // independent Born-sampled trajectory (depths follow geometric(p)).
    static std::mt19937 &sharedPRNG()
    {
        static std::mt19937 g{0};
        return g;
    }
    static bool &sharedSeeded()
    {
        static bool s = false;
        return s;
    }

    bool res_true_ = true, res_false_ = false;
    struct Obs { ObsId id; QubitIdType wire; };
    std::vector<Obs> obs_;

    double urand() { return std::uniform_real_distribution<double>(0.0, 1.0)(*rng_); }

  public:
    explicit QSimQubit(const std::string &kwargs = "{}")
    {
        auto kv = Catalyst::Runtime::parse_kwargs(kwargs);
        auto get = [&](const char *k, double dflt) {
            auto it = kv.find(k);
            return it == kv.end() ? dflt : std::stod(it->second);
        };
        gate1q_ = get("gate_1q", gate1q_);
        gate2q_ = get("gate_2q", gate2q_);
        readout_ = get("readout", readout_);
        tau_ = get("tau", tau_);
        T1_ = get("T1", T1_);
        T2_ = get("T2", T2_);
        p1_ = get("p1", 0.0);
        p2_ = get("p2", 0.0);
        p_ro_ = get("p_ro", 0.0);
        p_meas_ = get("p_meas", 0.0);
        p_leak_ = get("p_leak", 0.0);
        p_leak_partner_ = get("p_leak_partner", p_leak_);
        partner_qubit_ = (long)std::llround(get("partner_qubit", -1.0));
        heating_eta_ = get("heating_eta", 0.0);
        tau_age_ = get("tau_age", INFINITY);
        lam_ = get("lam", 1.0);
        if (!std::isinf(T1_) && !std::isinf(T2_) && T1_ > 0 && T2_ > 0) {
            inv_T1_ = 1.0 / T1_;
            inv_Tphi_ = std::max(0.0, 1.0 / T2_ - 1.0 / (2.0 * T1_));
        }
    }
    ~QSimQubit() override = default;
    QSimQubit(const QSimQubit &) = delete;
    QSimQubit &operator=(const QSimQubit &) = delete;
    QSimQubit(QSimQubit &&) = delete;
    QSimQubit &operator=(QSimQubit &&) = delete;

    // ---------------- qubit / execution management ----------------
  private:
    void rebuildPow3()
    {
        pow3_.assign(n_, 1);
        std::size_t p = 1;
        for (std::size_t q = 0; q < n_; ++q) {
            pow3_[q] = p;
            p *= 3;
        }
        dim_ = p;
    }

  public:
    // Additive allocation (base-3). New qubits are high-order trits in |0>; existing
    // amplitudes keep their base-3 index (new high trits = 0), so a mid-circuit
    // partner alloc (the migrate rewrite) does not disturb the live state.
    auto AllocateQubits(std::size_t n) -> std::vector<QubitIdType> override
    {
        std::size_t base = n_;
        std::size_t oldDim = dim_;
        n_ += n;
        rebuildPow3();
        std::vector<cd> old;
        old.swap(psi_);
        psi_.assign(dim_, cd(0.0, 0.0));
        if (base == 0) {
            if (!psi_.empty())
                psi_[0] = cd(1.0, 0.0);
        }
        else {
            for (std::size_t i = 0; i < oldDim; ++i) // new trits = 0 -> same index
                psi_[i] = old[i];
        }
        age_.resize(n_, 0.0);
        live_ += n;
        std::vector<QubitIdType> ids(n);
        for (std::size_t i = 0; i < n; ++i)
            ids[i] = (QubitIdType)(base + i);
        return ids;
    }
    void ReleaseQubits(const std::vector<QubitIdType> &ids) override
    {
        live_ -= std::min(live_, ids.size());
        if (live_ == 0) {
            psi_.clear();
            age_.clear();
            pow3_.clear();
            n_ = 0;
            dim_ = 1;
        }
    }
    auto GetNumQubits() const -> std::size_t override { return n_; }
    void SetDeviceShots(std::size_t s) override { shots_ = s; }
    auto GetDeviceShots() const -> std::size_t override { return shots_; }
    void SetDevicePRNG(std::mt19937 *gen) override
    {
        // Catalyst re-creates the ExecutionContext (re-seeding its PRNG to the SAME qjit
        // seed) on EVERY program execution, so pointing rng_ at it would replay an
        // identical trajectory each shot -- the mid-circuit measurements, and hence the
        // measurement-driven loop depth, would be deterministic (all "shots" identical;
        // only distinct seeds would vary). Instead seed our OWN persistent PRNG ONCE from
        // the runtime seed and let it ADVANCE across shots -- the device is pooled and
        // reused across executions (ExecutionContext::getOrCreateDevice), so each shot is
        // an independent Born-sampled trajectory, reproducible from the first seed. Depths
        // then follow the intended geometric(p) distribution instead of collapsing.
        if (gen && !sharedSeeded()) {
            sharedPRNG().seed((*gen)());
            sharedSeeded() = true;
        }
        rng_ = &sharedPRNG(); // shared persistent stream, advances across every shot
    }

  private:
    // ---------------- base-3 statevector kernels ----------------
    int trit(std::size_t idx, std::size_t q) const { return (int)((idx / pow3_[q]) % 3); }

    void renorm()
    {
        double nrm = 0.0;
        for (auto &z : psi_)
            nrm += std::norm(z);
        if (nrm > 0) {
            double inv = 1.0 / std::sqrt(nrm);
#pragma omp parallel for schedule(static)
            for (long long i = 0; i < (long long)dim_; ++i)
                psi_[(std::size_t)i] *= inv;
        }
    }

    // apply a 2x2 U on the {|0>,|1>} subspace of qutrit q (|2> untouched)
    void apply1q(const cd U[2][2], std::size_t q)
    {
        const std::size_t step = pow3_[q];
#pragma omp parallel for schedule(static)
        for (long long ii = 0; ii < (long long)dim_; ++ii) {
            std::size_t i = (std::size_t)ii;
            if (trit(i, q) != 0)
                continue;
            std::size_t j = i + step; // trit 0 -> 1
            cd a = psi_[i], b = psi_[j];
            psi_[i] = U[0][0] * a + U[0][1] * b;
            psi_[j] = U[1][0] * a + U[1][1] * b;
        }
    }

    // apply U on target's {|0>,|1>} conditioned on every control trit == 1
    void applyCtrl1q(const cd U[2][2], const std::vector<std::size_t> &controls,
                     std::size_t target)
    {
        const std::size_t step = pow3_[target];
#pragma omp parallel for schedule(static)
        for (long long ii = 0; ii < (long long)dim_; ++ii) {
            std::size_t i = (std::size_t)ii;
            if (trit(i, target) != 0)
                continue;
            bool ok = true;
            for (auto c : controls)
                if (trit(i, c) != 1) {
                    ok = false;
                    break;
                }
            if (!ok)
                continue;
            std::size_t j = i + step;
            cd a = psi_[i], b = psi_[j];
            psi_[i] = U[0][0] * a + U[0][1] * b;
            psi_[j] = U[1][0] * a + U[1][1] * b;
        }
    }

    double probTrit(std::size_t q, int d) const
    {
        double p = 0.0;
        for (std::size_t i = 0; i < dim_; ++i)
            if (trit(i, q) == d)
                p += std::norm(psi_[i]);
        return p;
    }

    // collapse qutrit q onto trit value d (project + renormalize)
    void collapseTrit(std::size_t q, int d)
    {
        double nrm = 0.0;
        for (std::size_t i = 0; i < dim_; ++i) {
            if (trit(i, q) != d)
                psi_[i] = cd(0.0, 0.0);
            else
                nrm += std::norm(psi_[i]);
        }
        if (nrm > 0) {
            double s = 1.0 / std::sqrt(nrm);
            for (auto &z : psi_)
                z *= s;
        }
    }

    // relabel trit `from` -> `to` on qutrit q (move amplitudes between levels). Assumes
    // the `to` level is empty for that branch (true right after a collapse to `from`).
    void relabelTrit(std::size_t q, int from, int to)
    {
        if (from == to)
            return;
        const std::size_t sf = pow3_[q] * (std::size_t)from;
        const std::size_t sto = pow3_[q] * (std::size_t)to;
        for (std::size_t i = 0; i < dim_; ++i) {
            if (trit(i, q) != from)
                continue;
            std::size_t base = i - sf;
            psi_[base + sto] = psi_[i];
            psi_[i] = cd(0.0, 0.0);
        }
    }

    // ---------------- Pauli helpers (on the {0,1} subspace) ----------------
    static void pauli(char kind, cd U[2][2])
    {
        if (kind == 'X') { U[0][0] = 0; U[0][1] = 1; U[1][0] = 1; U[1][1] = 0; }
        else if (kind == 'Y') { U[0][0] = 0; U[0][1] = cd(0,-1); U[1][0] = cd(0,1); U[1][1] = 0; }
        else { U[0][0] = 1; U[0][1] = 0; U[1][0] = 0; U[1][1] = -1; }  // Z
    }
    void applyPauli(char kind, std::size_t q)
    {
        cd U[2][2];
        pauli(kind, U);
        apply1q(U, q);
    }

    // apply a random phase e^{i*theta} to the |2> branch of q (leakage phase scramble)
    void scramblePhase2(std::size_t q)
    {
        double theta = 2.0 * M_PI * urand();
        cd ph = std::exp(cd(0.0, theta));
        const std::size_t s2 = pow3_[q] * 2;
        for (std::size_t i = 0; i < dim_; ++i)
            if (trit(i, q) == 2) {
                (void)s2;
                psi_[i] *= ph;
            }
    }

    // ---------------- noise channels (qutrit trajectory) ----------------
    // T1/T2 idle on qutrit q for time dt: amplitude damping |1>->|0> (rate 1/T1) and
    // |2>->|1> (rate ~2/T1, the transmon ladder), plus pure dephasing on |1> and |2>.
    void idleQubit(std::size_t q, double dt)
    {
        if (dt <= 0 || lam_ == 0.0 || inv_T1_ <= 0.0)
            return;
        double eff = lam_ * dt;
        // |2> -> |1> (faster)
        double g2 = 1.0 - std::exp(-2.0 * eff * inv_T1_);
        if (g2 > 0) {
            double p2 = probTrit(q, 2);
            if (p2 > 0 && urand() < g2 * p2) {
                collapseTrit(q, 2);
                relabelTrit(q, 2, 1);
            }
            else {
                double s = std::sqrt(1.0 - g2);
                for (std::size_t i = 0; i < dim_; ++i)
                    if (trit(i, q) == 2)
                        psi_[i] *= s;
                renorm();
            }
        }
        // |1> -> |0>
        double g1 = 1.0 - std::exp(-eff * inv_T1_);
        if (g1 > 0) {
            double p1 = probTrit(q, 1);
            if (p1 > 0 && urand() < g1 * p1) {
                collapseTrit(q, 1);
                relabelTrit(q, 1, 0);
            }
            else {
                double s = std::sqrt(1.0 - g1);
                for (std::size_t i = 0; i < dim_; ++i)
                    if (trit(i, q) == 1)
                        psi_[i] *= s;
                renorm();
            }
        }
        // pure dephasing: a random Z-phase on |1> (and a scramble on |2>)
        if (inv_Tphi_ > 0) {
            double p_pd = 1.0 - std::exp(-eff * inv_Tphi_);
            if (urand() < p_pd / 2.0)
                applyPauli('Z', q);
            if (probTrit(q, 2) > 0 && urand() < p_pd / 2.0)
                scramblePhase2(q);
        }
    }

    void idleOthers(const std::vector<std::size_t> &active, double dt)
    {
        if (dt <= 0 || lam_ == 0.0)
            return;
        for (std::size_t q = 0; q < n_; ++q) {
            bool act = false;
            for (auto a : active)
                if (a == q) { act = true; break; }
            if (!act)
                idleQubit(q, dt);
        }
    }

    // per-gate depolarizing on the operated {0,1} subspaces (uniform Pauli)
    void depol(const std::vector<std::size_t> &qs)
    {
        if (lam_ == 0.0)
            return;
        std::size_t k = qs.size();
        double p = (k >= 2) ? p2_ : p1_;
        if (p <= 0.0)
            return;
        if (urand() >= lam_ * p)
            return;
        if (k == 1) {
            int r = std::uniform_int_distribution<int>(0, 2)(*rng_);
            applyPauli(r == 0 ? 'X' : r == 1 ? 'Y' : 'Z', qs[0]);
            return;
        }
        std::vector<int> picks(k);
        bool any = false;
        while (!any)
            for (std::size_t i = 0; i < k; ++i) {
                picks[i] = std::uniform_int_distribution<int>(0, 3)(*rng_);
                any = any || picks[i] != 0;
            }
        for (std::size_t i = 0; i < k; ++i)
            if (picks[i] == 1) applyPauli('X', qs[i]);
            else if (picks[i] == 2) applyPauli('Y', qs[i]);
            else if (picks[i] == 3) applyPauli('Z', qs[i]);
    }

    // per-2q-gate leakage |1> -> |2> + neutral-atom heating. The effective rate is the
    // per-edge base (the clean partner edge for a migrate SWAP leaks far less) plus the
    // heating term eta*age, where age counts 2q gates since the last reset/cold swap.
    void leak2q(const std::vector<std::size_t> &qs)
    {
        if (lam_ == 0.0)
            return;
        bool onPartner = false;
        for (auto q : qs)
            if ((long)q == partner_qubit_)
                onPartner = true;
        double base = onPartner ? p_leak_partner_ : p_leak_;
        for (auto q : qs) {
            double rate = base;
            if (!std::isinf(tau_age_))
                rate *= (1.0 + age_[q] / tau_age_);        // legacy aging lever
            rate += heating_eta_ * age_[q];                // §2 heating (eta per gate)
            age_[q] += 1.0;                                // this 2q gate ages the wire
            double pl = lam_ * rate;
            if (pl > 0.0 && probTrit(q, 1) > 0 && urand() < pl) {
                // leak event: the |1> population seeps out of the computational space
                collapseTrit(q, 1);
                relabelTrit(q, 1, 2);
            }
        }
    }

    // a 2q gate touching a |2>-populated operand suffers depolarizing seepage + phase
    // scrambling (the leaked level corrupts the interaction). Returns true if any
    // operand was leaked (the computational action is then also scrambled, not clean).
    bool seepage2q(const std::vector<std::size_t> &qs)
    {
        bool leaked = false;
        for (auto q : qs)
            if (probTrit(q, 2) > 1e-15) {
                leaked = true;
                scramblePhase2(q);
            }
        if (leaked) {
            // depolarize the computational subspace of every touched wire
            for (auto q : qs) {
                int r = std::uniform_int_distribution<int>(0, 2)(*rng_);
                applyPauli(r == 0 ? 'X' : r == 1 ? 'Y' : 'Z', q);
            }
        }
        return leaked;
    }

    // multilevel reset (PurlResetMultilevel): purge the full manifold to |0> and clear
    // the heating age. Samples the trit by Born, collapses, and relabels it to |0> so
    // the wire ends disentangled in |0> -- clearing |2> leakage the binary reset cannot.
    void resetMultilevel(std::size_t q)
    {
        double p0 = probTrit(q, 0), p1 = probTrit(q, 1), p2 = probTrit(q, 2);
        double tot = p0 + p1 + p2;
        int d = 0;
        if (tot > 0) {
            double u = urand() * tot;
            d = (u < p0) ? 0 : (u < p0 + p1) ? 1 : 2;
        }
        collapseTrit(q, d);
        relabelTrit(q, d, 0);
        age_[q] = 0.0;
    }

    // build the 2x2 unitary of a 1q named gate (inverse-aware)
    static bool unitary1q(const std::string &name, const std::vector<double> &p,
                          bool inv, cd U[2][2])
    {
        const double s2 = 1.0 / std::sqrt(2.0);
        if (name == "Hadamard") { U[0][0]=s2; U[0][1]=s2; U[1][0]=s2; U[1][1]=-s2; return true; }
        if (name == "PauliX") { pauli('X', U); return true; }
        if (name == "PauliY") { pauli('Y', U); return true; }
        if (name == "PauliZ") { pauli('Z', U); return true; }
        if (name == "Identity") { U[0][0]=1; U[0][1]=0; U[1][0]=0; U[1][1]=1; return true; }
        if (name == "S") { U[0][0]=1; U[0][1]=0; U[1][0]=0; U[1][1]= inv?cd(0,-1):cd(0,1); return true; }
        if (name == "T") { double a=M_PI/4*(inv?-1:1); U[0][0]=1; U[0][1]=0; U[1][0]=0; U[1][1]=std::exp(cd(0,a)); return true; }
        if (name == "RX") { double a=(inv?-1:1)*p[0]/2; U[0][0]=std::cos(a); U[0][1]=cd(0,-std::sin(a)); U[1][0]=cd(0,-std::sin(a)); U[1][1]=std::cos(a); return true; }
        if (name == "RY") { double a=(inv?-1:1)*p[0]/2; U[0][0]=std::cos(a); U[0][1]=-std::sin(a); U[1][0]=std::sin(a); U[1][1]=std::cos(a); return true; }
        if (name == "RZ") { double a=(inv?-1:1)*p[0]/2; U[0][0]=std::exp(cd(0,-a)); U[0][1]=0; U[1][0]=0; U[1][1]=std::exp(cd(0,a)); return true; }
        if (name == "PhaseShift") { double a=(inv?-1:1)*p[0]; U[0][0]=1; U[0][1]=0; U[1][0]=0; U[1][1]=std::exp(cd(0,a)); return true; }
        return false;
    }

  public:
    // ---------------- gate application ----------------
    void NamedOperation(const std::string &name, const std::vector<double> &params,
                        const std::vector<QubitIdType> &wires, bool inverse = false,
                        const std::vector<QubitIdType> &controlled_wires = {},
                        const std::vector<bool> & = {},
                        const std::vector<std::string> & = {}) override
    {
        std::vector<std::size_t> w;
        for (auto q : wires)
            w.push_back((std::size_t)q);
        std::vector<std::size_t> ctrl;
        for (auto q : controlled_wires)
            ctrl.push_back((std::size_t)q);

        // The honest multilevel reset: unconditionally purge |2>->|1>->|0> and clear
        // the heating age. Emitted by --purl-lower-renew for refresh/migrate resets.
        if (name == "PurlResetMultilevel") {
            // the multilevel purge (reset + feedback) stalls all live spectator wires,
            // which accrue T1/T2 idle decoherence during it (spec F2.2) -- so an
            // aggressive renewal period (Eager-C1) pays the whole-program spectator
            // penalty the cost model charges.
            idleOthers({w[0]}, readout_ + tau_);
            resetMultilevel(w[0]);
            return;
        }

        // The migrate swap-BACK: a positional-lowering artifact (round-trip to the own
        // register slot), applied IDEALLY (no idle/depol/leakage), matching the cost
        // model's single-swap charge (spec §13.2/13.3).
        if (name == "SWAP") {
            cd X[2][2] = {{cd(0, 0), cd(1, 0)}, {cd(1, 0), cd(0, 0)}};
            applyCtrl1q(X, {w[0]}, w[1]);
            applyCtrl1q(X, {w[1]}, w[0]);
            applyCtrl1q(X, {w[0]}, w[1]);
            return;
        }

        std::string nm = name;
        std::vector<double> pr = params;
        if (nm == "CNOT") { nm = "PauliX"; ctrl.push_back(w[0]); w = {w[1]}; }
        else if (nm == "CZ") { nm = "PauliZ"; ctrl.push_back(w[0]); w = {w[1]}; }
        else if (nm == "Toffoli") { nm = "PauliX"; ctrl.push_back(w[0]); ctrl.push_back(w[1]); w = {w[2]}; }
        else if (nm == "CRX") { nm = "RX"; ctrl.push_back(w[0]); w = {w[1]}; }
        else if (nm == "CRY") { nm = "RY"; ctrl.push_back(w[0]); w = {w[1]}; }
        else if (nm == "CRZ") { nm = "RZ"; ctrl.push_back(w[0]); w = {w[1]}; }

        std::size_t arity = w.size() + ctrl.size();
        std::vector<std::size_t> touched = w;
        touched.insert(touched.end(), ctrl.begin(), ctrl.end());

        idleOthers(touched, arity >= 2 ? gate2q_ : gate1q_);

        // a 2q gate touching a leaked (|2>) operand seeps + scrambles instead of acting
        // cleanly on the computational subspace.
        bool seeped = (arity >= 2) && seepage2q(touched);
        if (!seeped) {
            cd U[2][2];
            if (!unitary1q(nm, pr, inverse, U))
                RT_FAIL(("QSimQubit: unsupported gate " + name).c_str());
            if (ctrl.empty())
                apply1q(U, w[0]);
            else
                applyCtrl1q(U, ctrl, w[0]);
            depol(touched);
        }
        if (arity >= 2)
            leak2q(touched);
    }

    auto Measure(QubitIdType wire, std::optional<int32_t> postselect) -> Result override
    {
        std::size_t q = (std::size_t)wire;
        idleOthers({q}, readout_);

        // pre-measurement depolarizing flip
        if (lam_ > 0 && p_meas_ > 0 && urand() < lam_ * p_meas_)
            applyPauli(std::uniform_int_distribution<int>(0, 2)(*rng_) == 0 ? 'X'
                       : std::uniform_int_distribution<int>(0, 2)(*rng_) == 1 ? 'Y'
                                                                              : 'Z',
                       q);

        // sample the trit by Born over {0,1,2}. A |2> readout is GARBAGE (uniform bit);
        // measurement re-initializes the physical qubit, so clear the heating age.
        double p0 = probTrit(q, 0), p1 = probTrit(q, 1), p2 = probTrit(q, 2);
        double tot = p0 + p1 + p2;
        int outcome;
        if (postselect.has_value()) {
            outcome = *postselect;
            collapseTrit(q, outcome);
            age_[q] = 0.0;
            int reported = outcome;
            if (lam_ > 0 && p_ro_ > 0 && urand() < lam_ * p_ro_)
                reported = 1 - outcome;
            return reported ? &res_true_ : &res_false_;
        }
        double u = (tot > 0 ? urand() * tot : 0.0);
        int d = (u < p0) ? 0 : (u < p0 + p1) ? 1 : 2;
        collapseTrit(q, d);
        age_[q] = 0.0;
        if (d == 2) {
            // leaked readout: report a uniform garbage bit (the state stays in |2>)
            return (urand() < 0.5) ? &res_true_ : &res_false_;
        }
        int reported = d;
        if (lam_ > 0 && p_ro_ > 0 && urand() < lam_ * p_ro_)
            reported = 1 - d;
        return reported ? &res_true_ : &res_false_;
    }

    // ---------------- observables + expval ----------------
    auto Observable(ObsId id, const std::vector<cd> &,
                    const std::vector<QubitIdType> &wires) -> ObsIdType override
    {
        obs_.push_back({id, wires.empty() ? 0 : wires[0]});
        return (ObsIdType)(obs_.size() - 1);
    }

    auto Expval(ObsIdType key) -> double override
    {
        const Obs &o = obs_[(std::size_t)key];
        std::size_t q = (std::size_t)o.wire;
        if (o.id == ObsId::Identity)
            return 1.0;
        // Pauli observables are supported on the {0,1} subspace; the |2> (leaked)
        // population is out of the computational subspace and contributes 0 to <P>.
        const std::size_t s1 = pow3_[q];
        if (o.id == ObsId::PauliZ) {
            double e = 0.0;
            for (std::size_t i = 0; i < dim_; ++i) {
                int d = trit(i, q);
                if (d == 0)
                    e += std::norm(psi_[i]);
                else if (d == 1)
                    e -= std::norm(psi_[i]);
                // d == 2: leaked, contributes 0
            }
            return e;
        }
        // PauliX / PauliY: off-diagonal between |0> and |1> only
        cd acc(0.0, 0.0);
        for (std::size_t i = 0; i < dim_; ++i) {
            if (trit(i, q) != 0)
                continue;
            cd a = psi_[i], b = psi_[i + s1];
            if (o.id == ObsId::PauliX)
                acc += std::conj(a) * b + std::conj(b) * a;
            else // PauliY
                acc += std::conj(a) * (cd(0, -1) * b) + std::conj(b) * (cd(0, 1) * a);
        }
        return acc.real();
    }
};

} // namespace Catalyst::Runtime::Devices
