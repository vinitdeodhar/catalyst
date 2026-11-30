"""One-shot transform of the result CSVs for the paper-§4 Suite-A pruning: reduce Suite A
to the five contiguous benchmarks A1-A5 and decouple the heating microbenchmark.

  * suite_a_main_table.csv / suite_a_noise_scaling.csv:
      - drop ipe_proj (A4), qwalk (A6), restart_ghz (A8), rus_static_cap (A9)
      - renumber the survivors contiguously: A5 bell_rep -> A4, A7 rus_thin -> A5
        (A1/A2/A3 unchanged). Original per-backend row order already yields A1..A5.
  * suite_a_leakage_heating_ablation.csv:
      - retag bench_id A6 -> heating_micro (the RQ2 Figure-4c crossover microbenchmark is
        no longer a Suite-A A* benchmark).

The kept benchmarks' circuits are unchanged, so their simulated numbers are valid as-is --
no re-run needed for these CSVs."""
import csv
import os

RES = os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, "results")
DROP = {"A4", "A6", "A8", "A9"}
RENAME = {"A5": "A4", "A7": "A5"}


def prune_renumber(name):
    path = os.path.join(RES, name)
    rows = list(csv.DictReader(open(path)))
    fields = list(rows[0].keys())
    out = []
    for r in rows:
        if r["bench_id"] in DROP:
            continue
        r["bench_id"] = RENAME.get(r["bench_id"], r["bench_id"])
        out.append(r)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(out)
    print(f"  {name}: {len(rows)} -> {len(out)} rows")


def retag_ablation():
    path = os.path.join(RES, "suite_a_leakage_heating_ablation.csv")
    rows = list(csv.DictReader(open(path)))
    fields = list(rows[0].keys())
    for r in rows:
        if r["bench_id"] == "A6":
            r["bench_id"] = "heating_micro"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    print(f"  suite_a_leakage_heating_ablation.csv: bench_id A6 -> heating_micro "
          f"({len(rows)} rows)")


def main():
    prune_renumber("suite_a_main_table.csv")
    prune_renumber("suite_a_noise_scaling.csv")
    retag_ablation()
    print("done")


if __name__ == "__main__":
    main()
