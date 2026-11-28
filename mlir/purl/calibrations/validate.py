"""
validate.py -- schema validator for PURL-EVAL-V2 calibration JSON (spec §2 / §4.1).

A standalone, dependency-free validator (no jsonschema needed) that enforces the
per-qubit + coupling-map contract the Purl pass and simulator rely on. Run
`python validate.py` to validate every *.json in this directory.
"""

import json
import os
import warnings

_HERE = os.path.dirname(__file__)

# top-level scalar fields -> (required, type, (lo, hi) range or None)
_SCALARS = {
    "n_qubits": (True, int, (1, None)),
    "gate_1q_time": (True, (int, float), (0.0, None)),
    "gate_2q_time": (True, (int, float), (0.0, None)),
    "readout_time": (True, (int, float), (0.0, None)),
    "tau": (True, (int, float), (0.0, None)),
    "p_prep": (True, (int, float), (0.0, 1.0)),
    "leak_2q_default": (True, (int, float), (0.0, 1.0)),
    "heating_eta": (True, (int, float), (0.0, 1.0)),
}
_QUBIT_FIELDS = {
    "T1": (0.0, None), "T2": (0.0, None),
    "gate_1q_err": (0.0, 1.0), "readout_err": (0.0, 1.0),
}


def _check_range(name, v, rng, where):
    if rng is None:
        return
    lo, hi = rng
    if lo is not None and v < lo:
        raise ValueError(f"{where}: {name}={v} below minimum {lo}")
    if hi is not None and v > hi:
        raise ValueError(f"{where}: {name}={v} above maximum {hi}")


def validate_calibration(data, name="<calib>", strict=True):
    """Raise ValueError on any schema violation; warn on soft issues (outliers).
    Returns the data on success."""
    # top-level scalars
    for field, (required, typ, rng) in _SCALARS.items():
        if field not in data:
            if required:
                raise ValueError(f"{name}: missing required field '{field}'")
            continue
        v = data[field]
        if not isinstance(v, typ):
            raise ValueError(f"{name}: field '{field}'={v!r} is not {typ}")
        _check_range(field, v, rng, name)

    n = data["n_qubits"]

    # per-qubit table
    qubits = data.get("qubits")
    if not isinstance(qubits, list) or len(qubits) != n:
        raise ValueError(f"{name}: 'qubits' must be a list of length n_qubits={n}")
    for i, q in enumerate(qubits):
        for f, rng in _QUBIT_FIELDS.items():
            if f not in q:
                raise ValueError(f"{name}: qubit {i} missing '{f}'")
            _check_range(f, q[f], rng, f"{name} qubit {i}")
        if q["T2"] > 2.0 * q["T1"] * (1.0 + 1e-9):  # T2 <= 2*T1 (physical bound; FP tol)
            raise ValueError(
                f"{name}: qubit {i} T2={q['T2']} exceeds 2*T1={2 * q['T1']}")

    # coupling map
    edges = data.get("edges")
    if not isinstance(edges, list):
        raise ValueError(f"{name}: 'edges' must be a list")
    dflt = data["leak_2q_default"]
    for j, e in enumerate(edges):
        pair = e.get("qubits")
        if not (isinstance(pair, list) and len(pair) == 2):
            raise ValueError(f"{name}: edge {j} 'qubits' must be a [i, j] pair")
        for qid in pair:
            if not 0 <= qid < n:
                raise ValueError(f"{name}: edge {j} references qubit {qid} out of "
                                 f"range [0,{n})")
        _check_range("gate_2q_err", e["gate_2q_err"], (0.0, 1.0), f"{name} edge {j}")
        if "leak_2q" in e:
            v = e["leak_2q"]
            _check_range("leak_2q", v, (0.0, 1.0), f"{name} edge {j}")
            if strict and dflt > 0 and (v > 10 * dflt or v < 0.1 * dflt):
                warnings.warn(f"{name}: edge {j} leak_2q={v} deviates >10x from "
                              f"leak_2q_default={dflt} (possible typo)")
    return data


def validate_file(path, strict=True):
    with open(path) as fh:
        data = json.load(fh)
    return validate_calibration(data, name=os.path.basename(path), strict=strict)


if __name__ == "__main__":
    files = sorted(f for f in os.listdir(_HERE) if f.endswith(".json"))
    if not files:
        print("no calibration JSON found; run generate.py first")
    for f in files:
        validate_file(os.path.join(_HERE, f))
        print(f"[OK] {f}")
