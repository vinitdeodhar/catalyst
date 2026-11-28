# Repository rules

## Python dependencies
Any new Python package a tool needs MUST be declared in a `requirements.txt` — never
installed ad hoc (no bare `pip install <pkg>`). Add it to the nearest appropriate file:
- core build / toolchain deps → root `requirements.txt`
- Purl evaluation deps (`mlir/purl/**`) → `mlir/purl/requirements.txt`
- docs → `doc/requirements.txt`

Then install via `pip install -r <that file>`. This keeps the environment reproducible.
