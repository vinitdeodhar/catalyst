# Repository rules

## Python dependencies
Any new Python package a tool needs MUST be declared in a `requirements.txt` — never
installed ad hoc (no bare `pip install <pkg>`). Add it to the nearest appropriate file:
- core build / toolchain deps → root `requirements.txt`
- Purl evaluation deps (`mlir/purl/**`) → `mlir/purl/requirements.txt`
- docs → `doc/requirements.txt`

Then install via `pip install -r <that file>`. This keeps the environment reproducible.

## RESULTS.md format (Purl eval)
`mlir/purl/results/RESULTS.md` is format-locked: it contains ONLY the result CSVs embedded
verbatim (byte-for-byte, under their `## <name>.csv` headings) plus the `## Suites run` and
`## Hardware` preamble. Nothing else — no analysis, commentary, caveats, known-gap notes,
pass/fail discussion, or per-benchmark explanation. Regenerate it with
`results/gen_results_md.py` and keep it passing `results/verify_results_md.py`. Any caveats,
known gaps, excluded rows, or methodology notes go in a SEPARATE doc under `doc/specs/`
(e.g. `PURL_EVAL_KNOWN_GAPS.md`), never in RESULTS.md.
