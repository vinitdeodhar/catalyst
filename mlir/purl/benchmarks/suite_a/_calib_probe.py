"""Lean F2.1 calibration probe: for each benchmark, report f_pred (compiler),
f_sim (simulator Z-retention, purl arm), and the mean/median trip depth, so the
coefficient vs. depth-distribution sources of |f_pred - f_sim| can be separated."""
import warnings, os, sys, glob, re, tempfile, statistics
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import suite_a
from suite_a import CALIB_EAGLE

CALIB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(CALIB_EAGLE), "ibm_heron_r3_156q.json")
BENCH = sys.argv[2].split(",") if len(sys.argv) > 2 else ["A2", "A3", "A6", "A7", "A8"]
SHOTS = int(sys.argv[3]) if len(sys.argv) > 3 else 1200
SEEDS = int(sys.argv[4]) if len(sys.argv) > 4 else 3


def probe_pred(bid):
    d = tempfile.mkdtemp(); cwd = os.getcwd(); os.chdir(d)
    try:
        f, _, _ = suite_a.SUITE_A[bid](lam=0.0, seed=0, shots=1, calib=CALIB, keep=True)
        f()
        txt = open(glob.glob(os.path.join(d, "*", "*AfterQuantumCompilationStage.mlir"))[0]).read()
    finally:
        os.chdir(cwd)
    g = lambda p: (re.search(p, txt).group(1) if re.search(p, txt) else "?")
    return (re.search(r"decision = .([A-Za-z]+).", txt).group(1),
            g(r"pred_fidelity = ([0-9.eE+-]+)"), g(r"period_C = (\d+)"))


print(f"calib={os.path.basename(CALIB)} shots={SHOTS} seeds={SEEDS}")
for bid in BENCH:
    dec, fp, C = probe_pred(bid)
    suite_a.ARM_C = 0
    means, depths = [], []
    for s in range(SEEDS):
        f, ideal, _ = suite_a.SUITE_A[bid](lam=1.0, seed=s, shots=SHOTS, calib=CALIB, purl_on=True)
        vals = []
        for _ in range(SHOTS):
            z, k = f()
            vals.append(float(np.asarray(z).ravel()[0]))
            depths.append(int(np.asarray(k).ravel()[0]))
        means.append(statistics.mean(vals))
    mean = statistics.mean(means)
    fsim = max(0.0, min(1.0, mean / ideal if abs(ideal) > 1e-9 else 1 - abs(mean)))
    dp = sorted(depths)
    fpf = float(fp) if fp != "?" else float("nan")
    gap = abs(fpf - fsim)
    print(f"{bid} dec={dec:7} C={C} f_pred={fpf:.4f} f_sim={fsim:.4f} |df|={gap:.4f} "
          f"mean={mean:+.4f} ideal={ideal:+.4f} depth[mean={statistics.mean(depths):.1f} "
          f"p50={dp[len(dp)//2]} p99={dp[min(len(dp)-1,int(0.99*len(dp)))]}]"
          f"{'  <<<' if gap > 0.02 else ''}", flush=True)
