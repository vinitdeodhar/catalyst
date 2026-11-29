"""
eval_suite_b.py -- Suite B Track B-Compile scalability harness (spec §4.3).

Generates the B1-B6 families at N in {64,128,256,512}, runs `--purl` (+ optional
--global-tableau baseline) over each exact non-Clifford MLIR module, and scrapes the
per-phase pass timing + decision breakdown into suite_b_compiler_scalability.csv.
Pure compiler measurement (no execution) -- fast even at N=512.
"""

import argparse
import csv
import os
import re
import subprocess

import suite_b

HERE = os.path.dirname(__file__)
QO = os.path.join(HERE, os.pardir, os.pardir, os.pardir, "build", "bin", "quantum-opt")
CAL = os.path.join(HERE, os.pardir, os.pardir, "calibrations", "ibm_eagle_r3_127q.json")


def run_pass(path, calib, global_tableau=False, encoded=False):
    opt = (f'calib={calib} p=0.1 shots=6000 carry-qubit=0 analyze-only=true'
           + (' encoded=true' if encoded else '')
           + (' global-tableau=true' if global_tableau else ''))
    out = subprocess.run([QO, f"--purl={opt}", path], capture_output=True, text=True)
    txt = out.stdout + out.stderr
    def num(k):
        m = re.search(rf"purl\.{k} = ([0-9.eE+-]+)", txt)
        return float(m.group(1)) if m else -1.0
    decs = re.findall(r'purl\.decision = "([A-Za-z]+)"', txt)
    return {
        "t_classify_ms": num("t_classify_ms"),
        "t_cert_slice_ms": num("t_cert_slice_ms"),
        "t_cert_global_ms": num("t_cert_global_ms"),
        "t_costmodel_ms": num("t_costmodel_ms"),
        "t_total_pass_ms": num("t_total_pass_ms"),
        "peak_rss_mb": num("peak_rss_mb"),
        "partner_contention_fallbacks": int(num("partner_contention_fallbacks")),
        "num_loops": len(decs),
        "refresh_chosen": decs.count("refresh"),
        "migrate_chosen": decs.count("migrate"),
        "none_chosen": decs.count("NONE"),
        "errors": txt.lower().count("error:"),
    }


CALDIR = os.path.join(HERE, os.pardir, os.pardir, "calibrations")
# spec F4: the scalability sweep must include the two 512Q backends (heavy-hex + neutral
# atom) so assertion 7 sees both and refresh/migrate fire across the coupling maps.
DEFAULT_CALIBS = ",".join(os.path.join(CALDIR, c) for c in (
    "ibm_heavy_hex_512q.json", "neutral_atom_512q.json", "ibm_eagle_r3_127q.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="64,128,256,512")
    ap.add_argument("--families", default="B1,B2,B3,B4,B5,B6")
    ap.add_argument("--calib", default=None, help="single calib (overrides --calibs)")
    ap.add_argument("--calibs", default=DEFAULT_CALIBS,
                    help="comma-separated calib list swept into one CSV")
    args = ap.parse_args()
    widths = [int(w) for w in args.widths.split(",")]
    fams = args.families.split(",")
    calibs = [args.calib] if args.calib else args.calibs.split(",")
    gen = os.path.join(HERE, "generated")
    os.makedirs(gen, exist_ok=True)

    rows = []
    for calib in calibs:
      for fam in fams:
        for n in widths:
            path = os.path.join(gen, f"{fam}_N{n}.mlir")
            with open(path, "w") as fh:
                fh.write(suite_b.FAMILIES[fam](n))
            # B5 is the error-DETECTED [4,1,2] patch grid: its carry is an encoded
            # logical wire, so a migrate swap clears per-gate leakage (spec F2.4) and
            # migrate becomes profitable where an unencoded carry would decline.
            enc = (fam == "B5")
            slice_r = run_pass(path, calib, global_tableau=False, encoded=enc)
            glob_r = run_pass(path, calib, global_tableau=True, encoded=enc)
            row = dict(family_id=fam, N=n,
                       backend=os.path.splitext(os.path.basename(calib))[0],
                       num_loops=slice_r["num_loops"],
                       refresh_chosen=slice_r["refresh_chosen"],
                       migrate_chosen=slice_r["migrate_chosen"],
                       none_chosen=slice_r["none_chosen"],
                       partner_contention_fallbacks=slice_r["partner_contention_fallbacks"],
                       t_classify_ms=round(slice_r["t_classify_ms"], 4),
                       t_cert_slice_ms=round(slice_r["t_cert_slice_ms"], 4),
                       t_cert_global_ms=round(glob_r["t_cert_global_ms"], 4),
                       t_costmodel_ms=round(slice_r["t_costmodel_ms"], 4),
                       t_total_pass_ms=round(slice_r["t_total_pass_ms"], 3),
                       peak_rss_mb=round(slice_r["peak_rss_mb"], 1),
                       errors=slice_r["errors"])
            rows.append(row)
            print(f"{fam} N={n:<4} loops={row['num_loops']:<3} "
                  f"ref/mig/none={row['refresh_chosen']}/{row['migrate_chosen']}/"
                  f"{row['none_chosen']} t_cert slice/global="
                  f"{row['t_cert_slice_ms']}/{row['t_cert_global_ms']}ms "
                  f"t_total={row['t_total_pass_ms']}ms rss={row['peak_rss_mb']}MB "
                  f"err={row['errors']}")

    out = os.path.join(HERE, os.pardir, os.pardir, "results",
                       "suite_b_compiler_scalability.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
