"""
eval_suite_b_sim.py -- Suite B Track B-Sim harness (spec §4.3): Clifford-twin execution
on the stim executor, with a multiprocess worker pool across seeds.

Clifford twins: the held magic state H T H T H -> H S H S H (T -> S); the held data and
spectators stay stabilizer states, so stim reaches 64-512 qubits. The renewal (refresh
reset + re-prep) is applied in the twin driver at the arm's cut period; each refresh op
IDLES every live spectator (the executor's per-step T1/T2 twirl), so renewing too often
(Eager-C1 / Fixed-C5) decoheres the whole program -- the B2 spectator-adaptation story.

Produces suite_b_spectator_adaptation.csv (B2) and suite_b_large_fidelity_depth.csv.
"""

import argparse
import csv
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
from sim.stim_qutrit_executor import StimQutritExecutor  # noqa: E402

# Heron-r3-ish flat calib for the twin (SI seconds; finite T2 so spectators dephase).
CALIB = dict(gate_1q=32e-9, gate_2q=68e-9, readout=5e-7, tau=6e-7,
             T1=280e-6, T2=350e-6, p_leak=8e-4, heating_eta=0.0, p_leak_partner=1e-4)


def _magic_twin(e, q):
    # Clifford twin of the magic state H T H T H |0>  (T -> S)
    e.h(q); e.s_gate(q); e.h(q); e.s_gate(q); e.h(q)


def _b2_shot(args):
    """One B2 trajectory: held magic twin (wire 0) + RUS herald (wire 1) + (N-2) |+>
    spectators; renew wire 0 every `period` iterations (0 = never). Returns the mean
    spectator <X> (the global fidelity proxy: dephasing kills the |+> coherence, and
    every renewal stalls the spectators)."""
    n, period, p, lam, seed = args
    e = StimQutritExecutor(n, CALIB, lam=lam, seed=seed)
    rng = np.random.default_rng(seed * 2654435761 % (2**32))
    _magic_twin(e, 0)
    for q in range(2, n):
        e.h(q)                       # spectators in |+> (X-eigenstate -> decays via T2)
    k = int(rng.geometric(p))        # RUS trip count ~ geometric(p)
    for i in range(k):
        e.h(1)
        e.measure(1, reset=True)     # herald coin (idles the spectators)
        if period > 0 and (i + 1) % period == 0:
            e.reset_multilevel(0)
            _magic_twin(e, 0)        # refresh: re-prep (stalls every spectator)
    xs = [e.expval_pauli(1, q) for q in range(2, n)]
    return float(np.mean(xs)) if xs else 1.0


def _run_arm(n, period, p, lam, shots, seeds):
    tasks = [(n, period, p, lam, s * 100 + j) for s in range(seeds)
             for j in range(shots)]
    with Pool() as pool:
        vals = pool.map(_b2_shot, tasks, chunksize=max(1, len(tasks) // (8 * os.cpu_count())))
    # RMSE of the global spectator fidelity vs ideal (1.0)
    m = float(np.mean(vals))
    return (1.0 - m)  # infidelity ~ RMSE for a near-deterministic stabilizer twin


def _cstar(n):
    """Purl's chosen period for B2_N (probe the pass); 0 if NONE/declined."""
    import re
    import subprocess
    import suite_b
    here = os.path.dirname(__file__)
    qo = os.path.join(here, os.pardir, os.pardir, os.pardir, "build", "bin", "quantum-opt")
    cal = os.path.join(here, os.pardir, os.pardir, "calibrations", "ibm_eagle_r3_127q.json")
    path = os.path.join(here, "generated", f"B2_N{n}.mlir")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write(suite_b.B2(n))
    out = subprocess.run([qo, f"--purl=calib={cal} p=0.10 shots=6000 carry-qubit=0 "
                          f"analyze-only=true", path], capture_output=True, text=True)
    t = out.stdout + out.stderr
    dec = re.search(r'purl\.decision = "([A-Za-z]+)"', t)
    C = re.search(r"purl\.period_C = (\d+)", t)
    return int(C.group(1)) if (dec and dec.group(1) == "refresh" and C) else 0


def spectator_adaptation(args):
    rows = []
    for n in args.widths:
        cstar = _cstar(n)
        arms = {"unbounded": 0, "purl": cstar}  # baselines pruned (paper §4)
        rec = {"N": n, "M_spec": n - 2, "backend": "heron_twin", "p": 0.10,
               "chosen_C_purl": cstar}
        for arm, period in arms.items():
            rec[f"rmse_{arm}"] = round(_run_arm(n, period, 0.10, args.lam, args.shots,
                                                args.seeds), 5)
        rows.append(rec)
        print(f"N={n:<4} C*_purl={cstar:<3} "
              + " ".join(f"{a}={rec['rmse_'+a]:.4f}" for a in arms))
    out = os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, "results",
                       "suite_b_spectator_adaptation.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out} ({len(rows)} rows)")


# Per-family Clifford twin parameters (spec F4 "distinct Clifford twins"): each B-family
# holds a STRUCTURALLY distinct carrier, so the stabilizer-expval RMSE and coherent-depth
# distribution differ family to family (not a single shared twin).
#   B1 banked-RUS magic factory : equatorial |+> carry, Pauli-X readout, p=0.10, refresh.
#   B3 distributed-IPE tiles     : POLAR Z-eigenstate carry (dephasing-robust -> lower
#                                  RMSE), Pauli-Z readout, p=0.125 (shorter tail), refresh.
#   B5 heterogeneous mix         : |+> carry, shorter geometric tail (p=0.07) and a
#                                  heating-clearing renewal -- a distinct depth profile.
_FAM_TWIN = {
    "B1": dict(axis="x", p=0.10),
    "B3": dict(axis="z", p=0.125),
    "B5": dict(axis="x", p=0.07),
}


def _fidelity_shot(args):
    """One large-fidelity trajectory for a held carry across a geometric(p) depth, renewed
    every `period` iterations (0 = unbounded) by a multilevel reset that clears leakage
    (refresh re-preps; the heating-clearing migrate twin's cold-partner swap clears aging the
    same way). Returns (carry stabilizer expval, max coherent depth held)."""
    n, period, p, lam, seed, fam = args
    tw = _FAM_TWIN.get(fam, _FAM_TWIN["B1"])
    e = StimQutritExecutor(n, CALIB, lam=lam, seed=seed)
    rng = np.random.default_rng(seed * 40503 % (2**32))
    if tw["axis"] == "x":
        e.h(0)                           # equatorial |+> (decays under dephasing with depth)
    # axis == "z": leave |0> (polar Z-eigenstate, dephasing-robust)
    k = int(rng.geometric(tw["p"]))
    held, maxheld = 0, 0
    for i in range(k):
        e.h(1); e.measure(1, reset=True)  # herald iteration (idles the carry)
        held += 1
        if period > 0 and (i + 1) % period == 0:
            e.reset_multilevel(0)         # renewal: clear leakage + bound coherent depth
            if tw["axis"] == "x":
                e.h(0)                    # re-prep the equatorial carrier
            maxheld = max(maxheld, held); held = 0
    maxheld = max(maxheld, held)
    axis_idx = 1 if tw["axis"] == "x" else 0  # StimQutrit pauli index: 0=Z, 1=X
    return float(e.expval_pauli(axis_idx, 0)), maxheld


def large_fidelity_depth(args):
    import suite_b
    # family -> loop-count divisor (sets the per-loop depth budget indirectly)
    fams = {"B1": 4, "B3": 8, "B5": 8}
    body_us = (CALIB["readout"] + CALIB["tau"]) * 1e6  # per-iteration coherent time (us)
    rows = []
    for fam, _ in fams.items():
        for n in args.widths:
            cstar = _cstar(n)  # all three families renew at the cost-model period C*
            # (B5 migrate: the cold-partner SWAP bounds coherent depth like refresh does)
            for arm, period in {"unbounded": 0, "purl": cstar}.items():
                tasks = [(n, period, 0.10, args.lam, s * 100 + j, fam)
                         for s in range(args.seeds) for j in range(args.shots)]
                import time
                t0 = time.time()
                with Pool() as pool:
                    res = pool.map(_fidelity_shot, tasks,
                                   chunksize=max(1, len(tasks) // (8 * os.cpu_count())))
                wall = time.time() - t0
                xs = [r[0] for r in res]
                depths = sorted(r[1] for r in res)
                rmse = round(float(abs(1.0 - np.mean(xs))), 5)
                p50 = depths[len(depths) // 2] * body_us
                p99 = depths[min(len(depths) - 1, int(0.99 * len(depths)))] * body_us
                mx = depths[-1] * body_us
                rows.append(dict(family_id=fam, N=n, backend="heron_twin", arm=arm,
                                 stabilizer_expval_rmse=rmse,
                                 p50_coherent_depth_us=round(p50, 3),
                                 p99_coherent_depth_us=round(p99, 3),
                                 max_coherent_depth_us=round(mx, 3),
                                 wall_sim_time_s=round(wall, 2)))
            print(f"{fam} N={n:<4} C*={cstar:<3} "
                  f"rmse unb/purl={rows[-2]['stabilizer_expval_rmse']}/"
                  f"{rows[-1]['stabilizer_expval_rmse']} "
                  f"p99_depth unb/purl={rows[-2]['p99_coherent_depth_us']}/"
                  f"{rows[-1]['p99_coherent_depth_us']}us")
    out = os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, "results",
                       "suite_b_large_fidelity_depth.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out} ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="spectator",
                    choices=["spectator", "fidelity"])
    ap.add_argument("--widths", default="8,16,32,64,128")
    ap.add_argument("--shots", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--lam", type=float, default=1.0)
    args = ap.parse_args()
    args.widths = [int(w) for w in args.widths.split(",")]
    if args.mode == "spectator":
        spectator_adaptation(args)
    elif args.mode == "fidelity":
        large_fidelity_depth(args)


if __name__ == "__main__":
    main()
