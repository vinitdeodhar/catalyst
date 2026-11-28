"""
stim_qutrit_executor.py -- the Track B-Sim Clifford-twin executor (spec §4.1).

Suite B runs at 64-512 qubits, far beyond an exact statevector. The benchmarks are
compiled as exact non-Clifford MLIR for the pass, but EXECUTED as semantics-preserving
Clifford TWINS (T -> S, RZ(theta) -> nearest Clifford) so a stabilizer simulator can
reach the scale. This module wraps `stim.TableauSimulator` with the honest-physics
overlay the exact qutrit device models, in a form compatible with the Clifford backend:

  * per-step Pauli-twirled T1/T2 idle decay on every live spectator wire,
  * a classical per-qubit `is_leaked` bitmask (the |2> qutrit level, which stim cannot
    represent, tracked classically: a leaked wire reads out garbage, contributes 0 to a
    Pauli expectation, and no-ops a 2q gate it touches -- the seepage),
  * per-qubit gate-heating counters (age += 1 per 2q gate; leak rate = p_leak +
    heating_eta*age; cleared on a multilevel reset / cold-partner swap).

The executor exposes a small Clifford gate API; a benchmark (or the QRT trace hook)
drives it op by op. One trajectory per run; the Suite-B harness averages over shots x
seeds with a multiprocess worker pool.
"""

import math

import numpy as np
import stim


class StimQutritExecutor:
    # stim PauliString letter codes
    _PZ = {"X": 1, "Y": 2, "Z": 3}

    def __init__(self, n, calib, lam=1.0, seed=0, partner_qubit=-1):
        self.n = n
        self.s = stim.TableauSimulator()
        self.s.set_num_qubits(n)
        self.lam = float(lam)
        self.rng = np.random.default_rng(seed)
        self.leaked = np.zeros(n, dtype=bool)
        self.age = np.zeros(n, dtype=float)
        self.partner = partner_qubit
        c = calib
        self.gate1q = float(c.get("gate_1q", 30e-9))
        self.gate2q = float(c.get("gate_2q", 60e-9))
        self.readout = float(c.get("readout", 700e-9))
        T1 = float(c.get("T1", math.inf))
        T2 = float(c.get("T2", math.inf))
        self.inv_T1 = 1.0 / T1 if T1 > 0 and not math.isinf(T1) else 0.0
        inv_Tphi = (1.0 / T2 - 1.0 / (2.0 * T1)) if (T2 > 0 and T1 > 0
                                                     and not math.isinf(T2)) else 0.0
        self.inv_Tphi = max(0.0, inv_Tphi)
        self.p_leak = float(c.get("p_leak", 0.0))
        self.p_leak_partner = float(c.get("p_leak_partner", self.p_leak))
        self.heating_eta = float(c.get("heating_eta", 0.0))

    # ---- Pauli-twirled T1/T2 idle on the live spectators of an op --------------------
    def _idle_others(self, active, dt):
        if dt <= 0 or self.lam == 0.0:
            return
        eff = self.lam * dt
        p_relax = 0.25 * (1.0 - math.exp(-eff * self.inv_T1)) if self.inv_T1 else 0.0
        p_deph = 0.5 * (1.0 - math.exp(-eff * self.inv_Tphi)) if self.inv_Tphi else 0.0
        for q in range(self.n):
            if q in active or self.leaked[q]:
                continue
            # amplitude damping twirled -> X/Y each w.p. p_relax; dephasing -> Z w.p. p_deph
            u = self.rng.random()
            if u < p_relax:
                self.s.x(q)
            elif u < 2 * p_relax:
                self.s.y(q)
            if self.rng.random() < p_deph:
                self.s.z(q)

    # ---- leakage + heating on a 2q gate's operands ----------------------------------
    def _leak2q(self, qs):
        if self.lam == 0.0:
            return
        on_partner = any(q == self.partner for q in qs)
        base = self.p_leak_partner if on_partner else self.p_leak
        for q in qs:
            rate = base + self.heating_eta * self.age[q]
            self.age[q] += 1.0
            if (not self.leaked[q]) and self.rng.random() < self.lam * rate:
                self.leaked[q] = True

    # ---- Clifford gate API ----------------------------------------------------------
    def _1q(self, fn, q):
        self._idle_others({q}, self.gate1q)
        if not self.leaked[q]:
            fn(q)

    def h(self, q): self._1q(self.s.h, q)
    def s_gate(self, q): self._1q(self.s.s, q)
    def sdg(self, q): self._1q(self.s.s_dag, q)
    def x(self, q): self._1q(self.s.x, q)
    def y(self, q): self._1q(self.s.y, q)
    def z(self, q): self._1q(self.s.z, q)

    def _2q(self, fn, a, b):
        self._idle_others({a, b}, self.gate2q)
        if not (self.leaked[a] or self.leaked[b]):  # seepage: leaked operand no-ops
            fn(a, b)
        self._leak2q((a, b))

    def cnot(self, a, b): self._2q(self.s.cnot, a, b)
    def cz(self, a, b): self._2q(self.s.cz, a, b)

    def swap(self, a, b):
        # ideal (noiseless) swap-back artifact -- just exchange stabilizer + classical
        self.s.swap(a, b)
        self.leaked[a], self.leaked[b] = self.leaked[b], self.leaked[a]
        self.age[a], self.age[b] = self.age[b], self.age[a]

    def reset_multilevel(self, q):
        # honest multilevel purge: clears |2> leakage AND the heating age
        self.s.reset(q)
        self.leaked[q] = False
        self.age[q] = 0.0

    def measure(self, q, reset=True):
        self._idle_others({q}, self.readout)
        if self.leaked[q]:
            bit = bool(self.rng.random() < 0.5)  # garbage readout
            if reset:
                self.reset_multilevel(q)
            return bit
        bit = bool(self.s.measure(q))
        self.age[q] = 0.0
        if reset:
            self.s.reset(q)
        return bit

    # ---- stabilizer expectation (leakage-degraded) ----------------------------------
    def expval_pauli(self, axis, q):
        """<P_q> for P in {Z,X,Y}; a leaked wire is out of the computational subspace
        -> contributes 0."""
        if self.leaked[q]:
            return 0.0
        ps = ["_"] * self.n
        ps[q] = {0: "Z", 1: "X", 2: "Y"}[axis]
        return float(self.s.peek_observable_expectation(stim.PauliString("".join(ps))))
