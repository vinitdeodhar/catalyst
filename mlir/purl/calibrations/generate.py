"""
generate.py -- PURL-EVAL-V2 hardware calibration profiles (spec §2).

Emits five schema-validated JSON calibrations into this directory, in the
per-qubit + coupling-map format the Purl pass (`Calib::load`) and the simulator
read:

  ibm_eagle_r3_127q.json    superconducting heavy-hex, 127Q (ECR 2q)
  ibm_heron_r3_156q.json    modern superconducting heavy-hex, 156Q (CZ 2q)
  neutral_atom_256q.json     Rydberg neutral-atom 2D grid, 256Q (16x16)
  neutral_atom_512q.json     Rydberg neutral-atom 2D grid, 512Q (16x32)
  ibm_heavy_hex_512q.json    tiled degree-3 heavy-hex, 512Q (Heron r3 dist.)

Every profile carries the leakage contract (`leak_2q_default` + optional per-edge
`leak_2q`, spec §4.1) and the Phase-4 `heating_eta` field (neutral-atom per-2Q-gate
heating cleared on a cold-partner migrate; 0 on transmons).

Run `python generate.py` to (re)write + validate all five.
"""

import json
import math
import os

_HERE = os.path.dirname(__file__)


# --- spec §2 median parameters (SI units: seconds; probabilities) -----------------

PROFILES = {
    "ibm_eagle_r3_127q": {
        "device": "IBM Eagle r3 (superconducting heavy-hex, 127Q, ECR 2q)",
        "n_qubits": 127, "topology": ("heavy_hex", None),
        "T1": 176e-6, "T2": 202e-6,
        "gate_1q_time": 32e-9, "gate_1q_err": 2.5e-4,
        "gate_2q_time": 560e-9, "gate_2q_err": 8.1e-3,
        "readout_time": 1.2e-6, "readout_err": 1.3e-2,
        "tau": 1.0e-6, "p_prep": 1.0e-3,
        "leak_2q_default": 1.0e-3, "heating_eta": 0.0,
        "partner_edge_leak": 1.0e-4,
    },
    "ibm_heron_r3_156q": {
        "device": "IBM Heron r3 (superconducting heavy-hex, 156Q, CZ 2q)",
        "n_qubits": 156, "topology": ("heavy_hex", None),
        "T1": 280e-6, "T2": 350e-6,
        "gate_1q_time": 32e-9, "gate_1q_err": 2.0e-4,
        "gate_2q_time": 68e-9, "gate_2q_err": 1.8e-3,
        "readout_time": 500e-9, "readout_err": 1.0e-2,
        "tau": 600e-9, "p_prep": 1.0e-3,
        "leak_2q_default": 8.0e-4, "heating_eta": 0.0,
        "partner_edge_leak": 1.0e-4,
    },
    "neutral_atom_256q": {
        "device": "Rydberg neutral-atom array (2D grid, 256Q)",
        "n_qubits": 256, "topology": ("grid", (16, 16)),
        "T1": 10.0, "T2": 1.0,
        "gate_1q_time": 1.0e-6, "gate_1q_err": 1.0e-3,
        "gate_2q_time": 400e-9, "gate_2q_err": 4.0e-3,
        "readout_time": 150e-6, "readout_err": 1.0e-2,
        "tau": 20e-6, "p_prep": 1.0e-3,
        "leak_2q_default": 1.0e-3, "heating_eta": 6.0e-4,
        "partner_edge_leak": 1.0e-4,
    },
    "neutral_atom_512q": {
        "device": "Rydberg neutral-atom array (2D grid, 512Q)",
        "n_qubits": 512, "topology": ("grid", (16, 32)),
        "T1": 10.0, "T2": 1.0,
        "gate_1q_time": 1.0e-6, "gate_1q_err": 1.0e-3,
        "gate_2q_time": 400e-9, "gate_2q_err": 4.0e-3,
        "readout_time": 150e-6, "readout_err": 1.0e-2,
        "tau": 20e-6, "p_prep": 1.0e-3,
        "leak_2q_default": 1.0e-3, "heating_eta": 6.0e-4,
        "partner_edge_leak": 1.0e-4,
    },
    "ibm_heavy_hex_512q": {
        "device": "Tiled degree-3 heavy-hex (512Q, Heron r3 distribution)",
        "n_qubits": 512, "topology": ("heavy_hex", None),
        "T1": 280e-6, "T2": 350e-6,
        "gate_1q_time": 32e-9, "gate_1q_err": 2.0e-4,
        "gate_2q_time": 68e-9, "gate_2q_err": 1.8e-3,
        "readout_time": 500e-9, "readout_err": 1.0e-2,
        "tau": 600e-9, "p_prep": 1.0e-3,
        "leak_2q_default": 8.0e-4, "heating_eta": 0.0,
        "partner_edge_leak": 1.0e-4,
    },
}


def _spread(median, idx, rel=0.35):
    """Deterministic log-normal-ish per-qubit variation around a median (seed=idx)."""
    u = math.sin(idx * 12.9898) * 43758.5453
    u = u - math.floor(u)
    return median * math.exp(rel * (2.0 * u - 1.0))


def _heavy_hex_edges(n, row_len=15):
    """Degree-3 heavy-hex-style coupling map with exactly `n` qubits: rows of `row_len`
    line qubits joined by bridge qubits every 4th column (the IBM brick pattern)."""
    edges = []
    n_rows = max(1, int(n * 0.83) // row_len)
    rows, q = [], 0
    for _ in range(n_rows):
        rows.append(list(range(q, q + row_len)))
        q += row_len
    for row in rows:
        for a, b in zip(row, row[1:]):
            edges.append([a, b])
    for r in range(n_rows - 1):
        top, bot = rows[r], rows[r + 1]
        for c in range(0, row_len, 4):
            if q >= n:
                break
            bridge = q
            q += 1
            edges.append([top[c], bridge])
            edges.append([bridge, bot[c]])
        if q >= n:
            break
    return edges


def _grid_edges(rows, cols):
    """Nearest-neighbour 2D grid coupling map (degree <= 4)."""
    edges = []
    def idx(r, c):
        return r * cols + c
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                edges.append([idx(r, c), idx(r, c + 1)])
            if r + 1 < rows:
                edges.append([idx(r, c), idx(r + 1, c)])
    return edges


def build(name, carry_qubit=0):
    p = PROFILES[name]
    n = p["n_qubits"]
    qubits = []
    for i in range(n):
        t1 = _spread(p["T1"], i)
        # enforce the physical bound T2 <= 2*T1 after the independent per-qubit spread
        # (1.999 leaves clear margin so 12-decimal rounding can't push T2 past 2*T1)
        t2 = min(_spread(p["T2"], i + 1), 1.999 * t1)
        qubits.append({
            "id": i,
            "T1": round(t1, 12),
            "T2": round(t2, 12),
            "gate_1q_err": round(_spread(p["gate_1q_err"], i + 2), 9),
            "readout_err": round(_spread(p["readout_err"], i + 3), 6),
        })

    kind, arg = p["topology"]
    raw = _grid_edges(*arg) if kind == "grid" else _heavy_hex_edges(n)
    edges = []
    for j, (a, b) in enumerate(raw):
        if a >= n or b >= n:
            continue
        e = {"qubits": [a, b],
             "gate_2q_err": round(_spread(p["gate_2q_err"], j + 100), 6)}
        # a clean cold-partner edge on the carry qubit (what-if lever) so migrate's
        # pair selection can pick a low-leakage SWAP edge.
        if a == carry_qubit or b == carry_qubit:
            e["leak_2q"] = p["partner_edge_leak"]
        edges.append(e)

    return {
        "device": p["device"],
        "n_qubits": n,
        "gate_1q_time": p["gate_1q_time"],
        "gate_2q_time": p["gate_2q_time"],
        "readout_time": p["readout_time"],
        "tau": p["tau"],
        "p_prep": p["p_prep"],
        "leak_2q_default": p["leak_2q_default"],
        "heating_eta": p["heating_eta"],
        "leak_source": "spec PURL-EVAL-V2 §2 representative medians (synthetic "
                       "leakage/heating: not vendor calibration)",
        "qubits": qubits,
        "edges": edges,
    }


def write(name, carry_qubit=0):
    data = build(name, carry_qubit=carry_qubit)
    path = os.path.join(_HERE, name + ".json")
    with open(path, "w") as fh:
        json.dump(data, fh, indent=1)
    return path, data


if __name__ == "__main__":
    from validate import validate_calibration  # noqa: E402
    for name in PROFILES:
        path, data = write(name)
        validate_calibration(data, name=name)
        print(f"[{name}] wrote {os.path.basename(path)}: {data['n_qubits']}Q, "
              f"{len(data['edges'])} edges, heating_eta={data['heating_eta']}, "
              f"leak_2q_default={data['leak_2q_default']}  [schema OK]")
