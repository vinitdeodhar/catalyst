"""One-shot transform of the result CSVs for the paper-§4 artifact cleanup: drop the
removed encoded benchmarks (A7 lcu_encoded_412, B5 encoded_412_patch_grid), renumber the
rest sequentially (A8->A7, A9->A8, A10->A9; B6->B5), and prune the eager_c1/fixed_c5
baseline arms. The kept benchmarks' circuits are unchanged, so their simulated numbers are
valid as-is -- no re-run needed for these CSVs."""
import csv, os

RES = os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, "results")
A_REMOVE = {"A7"}                      # lcu_encoded_412
A_RENAME = {"A8": "A7", "A9": "A8", "A10": "A9"}
PRUNE_ARMS = {"eager_c1", "fixed_c5"}
PRUNE_COLS = {"rmse_eager_c1", "rmse_fixed_c5"}


def _renumber_a(bid):
    return A_RENAME.get(bid, bid)


def transform_rows(path, has_arm_rows=False, has_arm_cols=False, bench_key="bench_id"):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return
    fields = [f for f in rows[0].keys() if f not in PRUNE_COLS]
    out = []
    for r in rows:
        bid = r.get(bench_key, "")
        if bid in A_REMOVE:
            continue
        if has_arm_rows and r.get("arm") in PRUNE_ARMS:
            continue
        r = {k: v for k, v in r.items() if k not in PRUNE_COLS}
        if bench_key in r:
            r[bench_key] = _renumber_a(r[bench_key])
        out.append(r)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(out)
    print(f"  {os.path.basename(path)}: {len(rows)} -> {len(out)} rows, "
          f"{len(rows[0])} -> {len(fields)} cols")


def main():
    # main_table: arm rows (prune eager/fixed), remove A7, renumber
    transform_rows(os.path.join(RES, "suite_a_main_table.csv"), has_arm_rows=True)
    # noise_scaling: arm COLUMNS (drop rmse_eager_c1/fixed_c5), remove A7, renumber
    transform_rows(os.path.join(RES, "suite_a_noise_scaling.csv"), has_arm_cols=True)
    # spectator_adaptation: arm COLUMNS only (no bench_id / no A7)
    transform_rows(os.path.join(RES, "suite_b_spectator_adaptation.csv"), bench_key="_none")
    print("done")


if __name__ == "__main__":
    main()
