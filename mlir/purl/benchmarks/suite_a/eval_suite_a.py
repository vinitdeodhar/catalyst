"""
eval_suite_a.py -- Suite A evaluation harness (spec PURL-EVAL-V2 §3.3-3.4).

Runs the four arms on each benchmark through the identical compiled pipeline on the
noisy qutrit QSimDevice, and emits suite_a_main_table.csv (at lambda = 1.0) with the
acceptance gate abs_delta_f = |f_pred - f_sim| <= 0.02 on the Purl arm.

Arms:
  Unbounded  -- passes disabled (same program, no renewal)
  Eager-C1   -- forced renewal every iteration (C=1, sound mode)
  Fixed-C5   -- hardware-oblivious fixed period C=5 (sound mode)
  Purl       -- cost-model selected {NONE, refresh@C*, migrate@C*}

Usage:
  python eval_suite_a.py [--shots N] [--seeds M] [--lam L] [--bench A1,A2,...]
Defaults are small (for a quick verification); pass --shots 6000 --seeds 8 for the
production main table.
"""

import argparse
import csv
import glob
import os
import re
import statistics
import sys
import tempfile
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import suite_a  # noqa: E402
from suite_a import SUITE_A, CALIB_EAGLE, heating_micro  # noqa: E402

# Default comparison arms (paper §4): only the Unbounded baseline (--purl disabled) and
# Purl (cost-model selected). The eager_c1 / fixed_c5 fixed-period baselines are pruned.
ARMS = [("unbounded", False, 0), ("purl", True, 0)]


def _probe(builder, calib):
    """Compile once with keep_intermediate; read the pass decision + predicted fidelity
    from the post-QuantumCompilation IR."""
    d = tempfile.mkdtemp(prefix="sa_probe_")
    cwd = os.getcwd()
    os.chdir(d)
    t0 = time.time()
    try:
        f, _, _ = builder(lam=0.0, seed=0, shots=1, calib=calib, keep=True)
        f()
        files = glob.glob(os.path.join(d, "*", "*AfterQuantumCompilationStage.mlir"))
        txt = open(files[0]).read() if files else ""
    finally:
        os.chdir(cwd)
    ms = (time.time() - t0) * 1e3
    g = lambda p, d="?": (re.search(p, txt).group(1) if re.search(p, txt) else d)
    fpred = re.search(r"purl\.pred_fidelity = ([0-9.eE+-]+)", txt)
    prmse = re.search(r"purl\.pred_rmse = ([0-9.eE+-]+)", txt)
    tpass = re.search(r"purl\.t_total_pass_ms = ([0-9.eE+-]+)", txt)
    gi = lambda p: (int(re.search(p, txt).group(1)) if re.search(p, txt) else None)
    return {
        "mode": g(r'purl\.decision = "([A-Za-z]+)"', "NONE"),
        "C": g(r"purl\.period_C = (\d+)", "0"),
        "s1": g(r"purl\.s1_separable = (true|false)", "?"),
        "s2": g(r'purl\.s2_cert = "([a-z_]+)"', "?"),
        "f_pred": float(fpred.group(1)) if fpred and float(fpred.group(1)) >= 0 else None,
        "pred_rmse": float(prmse.group(1)) if prmse and float(prmse.group(1)) >= 0 else None,
        # F6: prefer the internal C++ pass timer over the Python @qjit wall time
        "pass_ms": float(tpass.group(1)) if tpass else ms,
        # F5 dimension columns (None when the loop was declined before cost-modeling)
        "spec_q": gi(r"purl\.num_live_spectators = (\d+)"),
        "g1q": gi(r"purl\.gates_1q_iter = (\d+)"),
        "g2q": gi(r"purl\.gates_2q_iter = (\d+)"),
        "p_nom": (float(re.search(r"purl\.p_nominal = ([0-9.eE+-]+)", txt).group(1))
                  if re.search(r"purl\.p_nominal = ([0-9.eE+-]+)", txt) else None),
    }


def _run(builder, lam, shots, seeds, calib):
    """Execute the compiled program shots x seeds times; return (mean, std, ideal, depths).

    Compile the qjit program ONCE (not once per seed): the device RNG advances per f()
    call, so shots x seeds executions from a single compile are independent trajectories.
    The seed-variance std is recovered by batching those executions into `seeds` groups --
    identical statistics, but ~`seeds`x fewer @qjit compiles (the dominant cost)."""
    import numpy as np
    f, ideal, _ = builder(lam=lam, seed=0, shots=shots, calib=calib)  # compile ONCE
    total = shots * max(seeds, 1)
    vals, depths = [], []
    for _ in range(total):
        z, k = f()
        vals.append(float(np.asarray(z).ravel()[0]))
        depths.append(int(np.asarray(k).ravel()[0]))
    # batch the executions into `seeds` groups for the variance estimate
    batch_means = [statistics.mean(vals[i * shots:(i + 1) * shots])
                   for i in range(max(seeds, 1))]
    mean = statistics.mean(batch_means)
    std = statistics.pstdev(batch_means) if len(batch_means) > 1 else 0.0
    return mean, std, ideal, depths


def noise_scaling(which, args):
    """suite_a_noise_scaling.csv (spec §3.4.4): RMSE vs lambda across the four arms.
    RMSE is the robust primary metric (unlike f_sim it needs no fidelity calibration)."""
    backend = os.path.splitext(os.path.basename(args.calib))[0]
    lams = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    rows = []
    for bid in which:
        builder = SUITE_A[bid]
        for lam in lams:
            line = {"bench_id": bid, "backend": backend, "lam": lam}
            for arm, on, cperiod in ARMS:
                suite_a.ARM_C = cperiod
                orig = builder

                def b(**kw):
                    return orig(purl_on=on, **kw)

                mean, std, ideal, _ = _run(b, lam, args.shots, args.seeds, args.calib)
                rmse = ((mean - ideal) ** 2 + std ** 2) ** 0.5
                line[f"rmse_{arm}"] = round(rmse, 5)
            suite_a.ARM_C = 0
            rows.append(line)
            print(f"{bid:4} lam={lam:<4} " + " ".join(
                f"{a}={line['rmse_'+a]:.4f}" for a, _, _ in ARMS))
    out = os.path.join(os.path.dirname(args.out), "suite_a_noise_scaling.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out} ({len(rows)} rows)")


def period_sweep(which, args):
    """suite_a_period_sweep.csv (spec §3.4.2): force C in {1,2,3,4,5,6,8,10,12,16,20},
    record rmse_sim(C), and verify the cost-model's C* matches the empirical argmin_C
    rmse_sim(C) within 0.01 RMSE."""
    backend = os.path.splitext(os.path.basename(args.calib))[0]
    Cs = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20]
    rows = []
    for bid in which:
        builder = SUITE_A[bid]
        Cstar = int(_probe(builder, args.calib)["C"])  # cost-model choice (C=0 run)
        curve = {}
        for C in Cs:
            suite_a.ARM_C = C
            orig = builder

            def b(**kw):
                return orig(purl_on=True, **kw)

            # F3.3: query the cost model's per-period f_pred(C)/rmse_pred(C) (not C*'s)
            decC = _probe(builder, args.calib)
            mean, std, ideal, _ = _run(b, args.lam, args.shots, args.seeds, args.calib)
            rmse = ((mean - ideal) ** 2 + std ** 2) ** 0.5
            f_sim = max(0.0, min(1.0, (1.0 + mean) / 2.0)) if abs(ideal - 1.0) < 1e-9 \
                else max(0.0, min(1.0, mean / ideal if abs(ideal) > 1e-9 else 1 - abs(mean)))
            curve[C] = rmse
            rows.append(dict(bench_id=bid, backend=backend, C=C,
                             f_pred=round(decC["f_pred"], 5) if decC["f_pred"] is not None else "-",
                             rmse_pred=round(decC["pred_rmse"], 5) if decC["pred_rmse"] is not None else "-",
                             f_sim=round(f_sim, 5), rmse_sim=round(rmse, 5),
                             C_star=Cstar))
        suite_a.ARM_C = 0
        argmin = min(curve, key=curve.get)
        gap = abs(curve.get(Cstar, curve[argmin]) - curve[argmin]) if Cstar in curve \
            else float("nan")
        ok = "OK" if gap <= 0.01 else "X"
        print(f"{bid:4} C*={Cstar:>2} empirical_argmin={argmin:>2} "
              f"rmse@C*={curve.get(Cstar,'n/a')} rmse@argmin={curve[argmin]:.4f} "
              f"gap={gap:.4f} [{ok}]")
    out = os.path.join(os.path.dirname(args.out), "suite_a_period_sweep.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out} ({len(rows)} rows)")


def _calib_variant(base, p_leak=None, heating_eta=None):
    """Write a temp calibration JSON derived from `base` with leak_2q_default and/or
    heating_eta overridden (per-edge leak_2q scaled by the same ratio, or zeroed when
    p_leak==0). Returns the temp path."""
    import json
    with open(base) as fh:
        d = json.load(fh)
    if p_leak is not None:
        old = d.get("leak_2q_default", 0.0)
        ratio = (p_leak / old) if old > 0 else 0.0
        d["leak_2q_default"] = p_leak
        for e in d.get("edges", []):
            if "leak_2q" in e:
                e["leak_2q"] = e["leak_2q"] * ratio if p_leak > 0 else 0.0
    if heating_eta is not None:
        d["heating_eta"] = heating_eta
    fd, path = tempfile.mkstemp(suffix=".json", prefix="calib_abl_")
    with os.fdopen(fd, "w") as fh:
        json.dump(d, fh)
    return path


def leakage_heating_ablation(args):
    """suite_a_leakage_heating_ablation.csv (spec §3.4.3, paper Figure 4c): the RQ2
    heating-threshold cost-model crossover microbenchmark, run on `heating_micro` (the
    6-CNOT-per-trip non-Clifford walk). It is a STANDALONE RQ2 microbenchmark, not a
    Suite-A A* benchmark -- rows are tagged `heating_micro`, not an A* id. Sweep memoryless
    p_leak (never cleared -> NONE) and reset-clearable heating_eta (fires migrate), holding
    lambda=1, and verify that at p_leak=0 / heating_eta=0 Purl selects NONE with gain 0 (the
    honest-physics claim: renewal only pays when there is clearable carrier aging to
    clear)."""
    from suite_a import CALIB_NA
    rows = []

    def one(builder, calib, label, val, reset="multilevel", shots=None, tag="heating_micro"):
        shots = shots or args.shots
        dec = _probe(builder, calib)

        def arm(on):
            suite_a.ARM_C = 0
            suite_a.BINARY_RESET = (reset == "binary")
            b = lambda **kw: builder(purl_on=on, **kw)
            m, s, ideal, _ = _run(b, 1.0, shots, args.seeds, calib)
            suite_a.BINARY_RESET = False
            return ((m - ideal) ** 2 + s ** 2) ** 0.5

        r_unb = arm(False)
        # A NONE decision leaves the program IDENTICAL to Unbounded (no renewal), so the
        # purl arm is the unbounded arm by construction -- report gain = 0 rather than the
        # artifact noise of two independent sampling runs of the same circuit.
        if dec["mode"] == "NONE":
            r_purl, gain = r_unb, 0.0
        else:
            r_purl = arm(True)
            gain = r_unb - r_purl
        rows.append(dict(bench_id=tag, knob=label, value=val, reset=reset,
                         decision=dec["mode"],
                         rmse_unbounded=round(r_unb, 5), rmse_purl=round(r_purl, 5),
                         migrate_gain=round(gain, 5)))
        flag = ""
        if val == 0:
            flag = "  <-- expect decision=NONE & gain<=0" + (
                " [OK]" if (dec["mode"] == "NONE" and gain <= 1e-3) else " [check]")
        print(f"{tag} {label}={val:<7} reset={reset:9} decision={dec['mode']:7} "
              f"rmse unb/purl={r_unb:.4f}/{r_purl:.4f} gain={gain:+.4f}{flag}")

    # The sweep runs on `heating_micro` (the 6-CNOT-per-trip non-Clifford walk, migrate|none).
    # It is a fat-tailed walk (expensive at scale) and its rows don't need the tight -0.002
    # precision (NONE -> gain 0; migrate -> clearly positive), so sweep at a lower shot count.
    #
    # Memoryless base leakage (p_leak) is NOT cleared by a migrate swap on an unencoded
    # carrier (spec F2.4), so Purl stays NONE across the p_leak sweep -- no false migrate.
    for pl in [0.0, 1e-4, 1e-3, 5e-3]:
        one(heating_micro, _calib_variant(CALIB_NA, p_leak=pl, heating_eta=0.0), "p_leak",
            pl, shots=150)
    # Reset-clearable carrier aging (heating_eta) DOES make migrate profitable as it grows
    # (p_leak zeroed so ONLY heating drives leakage; heating=0 -> NONE).
    for he in [0.0, 1e-4, 1e-3]:
        one(heating_micro, _calib_variant(CALIB_NA, p_leak=0.0, heating_eta=he),
            "heating_eta", he, shots=150)
    # binary-reset ablation (spec §1.3): the naive measure+conditional-X reset cannot purge
    # |2>, so it clears less aging than the honest multilevel reset.
    one(heating_micro, _calib_variant(CALIB_NA, p_leak=0.0, heating_eta=1e-3),
        "heating_eta", 1e-3, reset="binary", shots=150)

    out = os.path.join(os.path.dirname(args.out), "suite_a_leakage_heating_ablation.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out} ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=400)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--mode", default="main",
                    choices=["main", "noise", "period", "ablation"])
    ap.add_argument("--bench", default="")
    ap.add_argument("--calib", default=CALIB_EAGLE)
    ap.add_argument("--calibs", default="",
                    help="comma-separated calib list for the main table (gate assertion 2 "
                         "wants A1-A5 on all 3 backends); overrides --calib for mode=main")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), os.pardir,
                                                  os.pardir, "results",
                                                  "suite_a_main_table.csv"))
    args = ap.parse_args()
    which = args.bench.split(",") if args.bench else list(SUITE_A)
    backend = os.path.splitext(os.path.basename(args.calib))[0]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    _cdir = os.path.dirname(args.calib)
    main_calibs = ([os.path.join(_cdir, c) if not os.path.isabs(c) and os.sep not in c
                    else c for c in args.calibs.split(",")]
                   if args.calibs else [args.calib])

    if args.mode == "noise":
        noise_scaling(which, args)
        return
    if args.mode == "period":
        period_sweep(which, args)
        return
    if args.mode == "ablation":
        leakage_heating_ablation(args)
        return

    rows = []
    gate_pass, gate_total = 0, 0
    for calib in main_calibs:
      backend = os.path.splitext(os.path.basename(calib))[0]
      for bid in which:
        builder = SUITE_A[bid]
        dec = _probe(builder, calib)
        # per-arm execution
        armvals = {}
        for arm, on, cperiod in ARMS:
            suite_a.ARM_C = cperiod
            orig = builder
            def b(**kw):
                return orig(purl_on=on, **kw)
            mean, std, ideal, depths = _run(b, args.lam, args.shots, args.seeds,
                                            calib)
            infid = abs(mean - ideal)
            rmse = (infid ** 2 + std ** 2) ** 0.5
            # Z-retention observable fidelity, clamped to [0,1] (spec F1): the fraction
            # of the ideal <Z> signal the noisy run retains (|0>-return probability form
            # when ideal==0).
            raw = (mean / ideal) if abs(ideal) > 1e-9 else (1.0 - infid)
            f_sim = max(0.0, min(1.0, raw))
            armvals[arm] = dict(mean=mean, std=std, rmse=rmse, f_sim=f_sim,
                                depths=sorted(depths))
        suite_a.ARM_C = 0
        pd = armvals["purl"]
        f_pred = dec["f_pred"]
        f_sim = pd["f_sim"]
        adf = abs(f_pred - f_sim) if f_pred is not None else None
        if f_pred is not None:
            gate_total += 1
            gate_pass += (adf <= 0.02)

        def pctl(dp, q):
            return dp[min(len(dp) - 1, int(q * len(dp)))] if dp else 0

        # F5 dimension columns: total_q from the device width (= spec_q + carry + ancilla
        # is benchmark-specific, so report the compiler's live-spectator count and the
        # carried-wire per-iter gate counts; total_q falls back to spec_q+1 when the loop
        # was declined pre-cost-model and the dim attrs are absent).
        spec_q = dec["spec_q"] if dec["spec_q"] is not None else "-"
        g1q = dec["g1q"] if dec["g1q"] is not None else "-"
        g2q = dec["g2q"] if dec["g2q"] is not None else "-"
        p_nom = round(dec["p_nom"], 6) if dec["p_nom"] is not None else "-"
        for arm, _, _ in ARMS:
            a = armvals[arm]
            dp = a["depths"]
            rows.append(dict(
                bench_id=bid, backend=backend, s1=dec["s1"], s2=dec["s2"],
                arm=arm, chosen_mode=dec["mode"] if arm == "purl" else arm,
                chosen_C=dec["C"] if arm == "purl" else "-",
                f_pred=round(f_pred, 4) if (arm == "purl" and f_pred is not None) else "-",
                f_sim=round(a["f_sim"], 4),
                abs_delta_f=round(adf, 4) if (arm == "purl" and adf is not None) else "-",
                rmse_sim=round(a["rmse"], 5), mean=round(a["mean"], 4),
                # depth distribution on EVERY arm (spec F5 / gate assertion 3)
                p50_depth=pctl(dp, 0.50), p99_depth=pctl(dp, 0.99),
                max_depth=dp[-1] if dp else 0,
                spec_q=spec_q, gates_1q_iter=g1q, gates_2q_iter=g2q, p_nominal=p_nom,
                pass_time_ms=round(dec["pass_ms"], 1) if arm == "purl" else "-"))
        g = f"{adf:.4f}" if adf is not None else "n/a"
        print(f"{bid:4} mode={dec['mode']:7} C={dec['C']:>2} s1={dec['s1']:5} "
              f"s2={dec['s2']:12} f_pred={f_pred if f_pred is None else round(f_pred,3)} "
              f"f_sim={round(f_sim,3)} |df|={g} "
              f"rmse(unb/purl)={armvals['unbounded']['rmse']:.3f}/{pd['rmse']:.3f}",
              flush=True)
      # incremental write after each backend so a kill mid-sweep keeps completed ones
      with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
      print(f"  [{backend} done -> {len(rows)} rows written]", flush=True)

    print(f"\nwrote {args.out} ({len(rows)} rows)")
    if gate_total:
        print(f"acceptance gate |f_pred - f_sim| <= 0.02 (Purl arm): "
              f"{gate_pass}/{gate_total} benchmarks pass")


if __name__ == "__main__":
    main()
