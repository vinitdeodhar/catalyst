"""
verify_results_md.py -- verify RESULTS.md embeds all 7 result CSVs verbatim.

For each expected CSV, extracts the fenced block under its `## <name>.csv` heading in
RESULTS.md and checks it matches the source CSV byte for byte. Exit 0 iff all match.

    python mlir/purl/results/verify_results_md.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CSVS = [
    "suite_a_main_table.csv",
    "suite_a_noise_scaling.csv",
    "suite_a_period_sweep.csv",
    "suite_a_leakage_heating_ablation.csv",
    "suite_b_compiler_scalability.csv",
    "suite_b_spectator_adaptation.csv",
    "suite_b_large_fidelity_depth.csv",
]


def extract_block(md_text, name):
    """Return the content of the fenced block following the `## <name>` heading."""
    lines = md_text.splitlines()
    heading = f"## {name}"
    for i, ln in enumerate(lines):
        if ln.strip() == heading:
            # find the opening fence after the heading
            j = i + 1
            while j < len(lines) and lines[j].strip() != "```":
                j += 1
            start = j + 1
            k = start
            while k < len(lines) and lines[k].strip() != "```":
                k += 1
            return "\n".join(lines[start:k])
    return None


def main():
    md_path = os.path.join(HERE, "RESULTS.md")
    if not os.path.isfile(md_path):
        print("FAIL: RESULTS.md not found")
        return 1
    md = open(md_path).read()
    ok = True
    for name in CSVS:
        src = open(os.path.join(HERE, name)).read().rstrip("\n")
        emb = extract_block(md, name)
        if emb is None:
            print(f"[MISSING] {name}: no `## {name}` block in RESULTS.md")
            ok = False
        elif emb.rstrip("\n") != src:
            print(f"[MISMATCH] {name}: embedded block differs from source CSV")
            ok = False
        else:
            print(f"[OK] {name}: {len(src.splitlines())} lines match verbatim")
    print("\nALL 7 CSVs VERBATIM" if ok else "\nVERIFICATION FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
