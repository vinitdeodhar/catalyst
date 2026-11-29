"""Re-probe each benchmark (compile-only, fast) with the current pass build and update the
purl-arm f_pred + abs_delta_f in suite_a_main_table.csv, keeping the existing f_sim (which
depends only on the simulator, not the cost model). Use after a cost-model-only change
(e.g. the reprep-gate-error term) to avoid re-running the whole simulator sweep."""
import csv, os, sys, glob, re, tempfile
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import suite_a
from suite_a import SUITE_A

CALDIR = os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, "calibrations")
BACKEND_CAL = {
    "ibm_eagle_r3_127q": "ibm_eagle_r3_127q.json",
    "ibm_heron_r3_156q": "ibm_heron_r3_156q.json",
    "neutral_atom_256q": "neutral_atom_256q.json",
}
MAIN = os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, "results",
                    "suite_a_main_table.csv")


def probe_fpred(bid, calib):
    d = tempfile.mkdtemp(prefix="patch_"); cwd = os.getcwd(); os.chdir(d)
    try:
        f, _, _ = SUITE_A[bid](lam=0.0, seed=0, shots=1, calib=calib, keep=True)
        f()
        files = glob.glob(os.path.join(d, "*", "*AfterQuantumCompilationStage.mlir"))
        txt = open(files[0]).read() if files else ""
    finally:
        os.chdir(cwd)
    m = re.search(r"purl\.pred_fidelity = ([0-9.eE+-]+)", txt)
    return float(m.group(1)) if m and float(m.group(1)) >= 0 else None


def main():
    rows = list(csv.DictReader(open(MAIN)))
    fields = list(rows[0].keys())
    cache = {}
    updated = 0
    for r in rows:
        if r.get("arm") != "purl":
            continue
        bid, bk = r["bench_id"], r["backend"]
        if r.get("f_pred") in (None, "", "-"):
            continue  # declined loops have no f_pred
        key = (bid, bk)
        if key not in cache:
            cache[key] = probe_fpred(bid, os.path.join(CALDIR, BACKEND_CAL[bk]))
        fp = cache[key]
        if fp is None:
            continue
        fsim = float(r["f_sim"])
        r["f_pred"] = round(fp, 4)
        r["abs_delta_f"] = round(abs(fp - fsim), 4)
        updated += 1
        print(f"  {bid:4} {bk:20} f_pred->{fp:.4f} |df|={abs(fp - fsim):.4f}", flush=True)
    with open(MAIN, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    print(f"\npatched {updated} purl rows in {MAIN}")


if __name__ == "__main__":
    main()
