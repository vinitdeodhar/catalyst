# Purl "renew" cut — before/after MLIR examples

There is no literal `purl.renew` op or attribute. The cut that **renews the carried
state** is the **refresh** strategy (`purl.strategy = "refresh"`, `purl.cut =
"deterministic"`): every `C` iterations it measures + resets the carried wire and
**re-prepares the proven known state**. This doc shows real before → after MLIR for
that cut (and the analogous swap-based **migrate** cut for an *unknown* state, which
renews the *carrier* rather than the state). All "after" IR was produced by running
the actual pass — no hand-editing.

- Refresh reproduce: `quantum-opt --purl="calib=unit p=0.5 C=2" in.mlir`
- Migrate reproduce: `quantum-opt --purl="calib=migrate_calib.json p=0.5 shots=200000 carry-qubit=0" in.mlir`
  (`migrate_calib.json` = `mlir/test/Quantum/Purl/migrate_calib.json`)

---

## 1. Refresh ("renew the state") — proven known carry

A loop holding the **known** state `|+> = H|0>` (proven identity per iteration) with a
herald ancilla. The pass renews `|+>` every `C=2` iterations.

### Before

```mlir
func.func @renew() -> f64 {
  %true = arith.constant true
  %reg = quantum.alloc( 1) : !quantum.reg
  %q = quantum.extract %reg[ 0] : !quantum.reg -> !quantum.bit
  %psi = quantum.custom "Hadamard"() %q : !quantum.bit          // held known state |+>
  %res:2 = scf.while (%f = %true, %d = %psi) : (i1, !quantum.bit) -> (i1, !quantum.bit) {
    scf.condition(%f) %f, %d : i1, !quantum.bit
  } do {
  ^bb0(%fl: i1, %dq: !quantum.bit):
    %areg = quantum.alloc( 1) : !quantum.reg
    %a0 = quantum.extract %areg[ 0] : !quantum.reg -> !quantum.bit
    %a1 = quantum.custom "Hadamard"() %a0 : !quantum.bit         // herald coin (ancilla)
    %m, %a2 = quantum.measure %a1 : i1, !quantum.bit             // identity on the carry
    %areg1 = quantum.insert %areg[ 0], %a2 : !quantum.reg, !quantum.bit
    quantum.dealloc %areg1 : !quantum.reg
    scf.yield %m, %dq : i1, !quantum.bit
  }
  %obs = quantum.namedobs %res#1[ PauliX] : !quantum.obs
  %e = quantum.expval %obs : f64
  %r1 = quantum.insert %reg[ 0], %res#1 : !quantum.reg, !quantum.bit
  quantum.dealloc %r1 : !quantum.reg
  return %e : f64
}
```

### After (`--purl`)

The carry gains an **i32 counter**; every `C=2` iterations an `scf.if` fires a
`purl.qcut` whose region **re-prepares `|+>`** (`Hadamard`). Unweighted (γ=1); the
`quantum.expval` is left intact.

```mlir
%2:3 = scf.while (%arg0 = %true, %arg1 = %out_qubits, %arg2 = %c0_i32)
       : (i1, !quantum.bit, i32) -> (i1, !quantum.bit, i32) {
  scf.condition(%arg0) %arg0, %arg1, %arg2 : i1, !quantum.bit, i32
} do {
^bb0(%arg0: i1, %arg1: !quantum.bit, %arg2: i32):
  %6 = quantum.alloc( 1) : !quantum.reg
  %7 = quantum.extract %6[ 0] : !quantum.reg -> !quantum.bit
  %out_qubits_0 = quantum.custom "Hadamard"() %7 : !quantum.bit
  %mres, %out_qubit = quantum.measure %out_qubits_0 : i1, !quantum.bit
  %8 = quantum.insert %6[ 0], %out_qubit : !quantum.reg, !quantum.bit
  quantum.dealloc %8 : !quantum.reg
  %9  = arith.addi %arg2, %c1_i32 : i32          // counter++
  %10 = arith.remsi %9, %c2_i32 : i32            // every C=2 iterations
  %11 = arith.cmpi eq, %10, %c0_i32_1 : i32
  %12 = arith.andi %mres, %11 : i1               //   ... on a failing iteration
  %13 = scf.if %12 -> (!quantum.bit) {
    %out_qubit_2 = "purl.qcut"(%arg1) <{axis = #purl<pauli Z>,
        pauli_correction = #purl<pauli none>, strategy = #purl<strategy refresh>}> ({
    ^bb0(%arg3: !quantum.bit):
      %out_qubits_3 = quantum.custom "Hadamard"() %arg3 : !quantum.bit   // RENEW |+>
      purl.yield %out_qubits_3 : !quantum.bit
    }) : (!quantum.bit) -> !quantum.bit
    scf.yield %out_qubit_2 : !quantum.bit
  } else {
    scf.yield %arg1 : !quantum.bit
  }
  scf.yield %mres, %13, %9 : i1, !quantum.bit, i32
} attributes {purl.C = 2 : i64, purl.applied = true, purl.cut = "deterministic",
              purl.known_state = "identity", purl.strategy = "refresh",
              purl.window = array<i64: 1, 6>}
```

### After lowering (`--purl-lower-renew`)

`purl.qcut` (refresh) expands mechanically to **measure + reset + replay the prep
region** — literally renewing the wire to `|+>`:

```mlir
%13 = scf.if %12 -> (!quantum.bit) {
  %mres_2, %out_qubit_3 = quantum.measure %arg1 : i1, !quantum.bit   // measure (end segment)
  %14 = scf.if %mres_2 -> (!quantum.bit) {                           // reset to |0>
    %out_qubits_5 = quantum.custom "PauliX"() %out_qubit_3 : !quantum.bit
    scf.yield %out_qubits_5 : !quantum.bit
  } else { ... }
  // ... then replay the prep: Hadamard -> |+>   (renewed known state)
}
```

---

## 2. Migrate ("renew the carrier") — unknown carry, for contrast

Same loop shape but the carry is prepared with a **non-Clifford `T`** (so
`known_state = unknown`, refresh is unsound) and touched by a `CNOT` each iteration.
On a coupling-map calib with a cheap partner edge the pass selects **migrate**: it
threads a **partner qubit** and, every `C` iterations, **SWAPs the state onto the
fresh partner (three CNOTs)** and resets the abandoned wire — renewing the *carrier*
without measuring or knowing the state.

### Before

```mlir
func.func @renew_unknown() -> f64 {
  %true = arith.constant true
  %reg = quantum.alloc( 1) : !quantum.reg
  %q = quantum.extract %reg[ 0] : !quantum.reg -> !quantum.bit
  %psi = quantum.custom "T"() %q : !quantum.bit                 // non-Clifford -> unknown
  %res:2 = scf.while (%f = %true, %d = %psi) : (i1, !quantum.bit) -> (i1, !quantum.bit) {
    scf.condition(%f) %f, %d : i1, !quantum.bit
  } do {
  ^bb0(%fl: i1, %dq: !quantum.bit):
    %areg = quantum.alloc( 1) : !quantum.reg
    %a0 = quantum.extract %areg[ 0] : !quantum.reg -> !quantum.bit
    %a1 = quantum.custom "Hadamard"() %a0 : !quantum.bit
    %a2, %d1 = quantum.custom "CNOT"() %a1, %dq : !quantum.bit, !quantum.bit  // 2q touch on carry
    %m, %a3 = quantum.measure %a2 : i1, !quantum.bit
    %areg1 = quantum.insert %areg[ 0], %a3 : !quantum.reg, !quantum.bit
    quantum.dealloc %areg1 : !quantum.reg
    scf.yield %m, %d1 : i1, !quantum.bit
  }
  %obs = quantum.namedobs %res#1[ PauliZ] : !quantum.obs
  %e = quantum.expval %obs : f64
  %r1 = quantum.insert %reg[ 0], %res#1 : !quantum.reg, !quantum.bit
  quantum.dealloc %r1 : !quantum.reg
  return %e : f64
}
```

### After (`--purl`)

The carry gains an **i32 counter** *and* a **partner qubit** (`%3`, freshly
allocated). The `scf.if` SWAPs live↔partner via **three CNOTs** and resets the
swapped-out wire (measure + conditional `PauliX`); the two wires **ping-pong**.
Unweighted (γ=1). Attributes carry `purl.strategy = "migrate"`, `purl.cut = "swap"`,
`purl.pair = [0, 1]`.

```mlir
%2 = quantum.alloc( 1) : !quantum.reg
%3 = quantum.extract %2[ 0] : !quantum.reg -> !quantum.bit        // fresh partner qubit
%4:4 = scf.while (%arg0 = %true, %arg1 = %out_qubits, %arg2 = %c0_i32, %arg3 = %3)
       : (i1, !quantum.bit, i32, !quantum.bit) -> (i1, !quantum.bit, i32, !quantum.bit) {
  scf.condition(%arg0) %arg0, %arg1, %arg2, %arg3 : i1, !quantum.bit, i32, !quantum.bit
} do {
^bb0(%arg0: i1, %arg1: !quantum.bit, %arg2: i32, %arg3: !quantum.bit):
  // ... herald body (Hadamard, CNOT touch on %arg1, measure) ...
  %12 = arith.addi %arg2, %c1_i32 : i32          // counter++
  %13 = arith.remsi %12, %c1_i32_2 : i32         // every C=1
  %14 = arith.cmpi eq, %13, %c0_i32_3 : i32
  %15 = arith.andi %mres, %14 : i1
  %16:2 = scf.if %15 -> (!quantum.bit, !quantum.bit) {
    // SWAP(live, partner) = three CNOTs -> state moves onto the partner wire
    %a:2 = quantum.custom "CNOT"() %out_qubits_1#1, %arg3 : !quantum.bit, !quantum.bit
    %b:2 = quantum.custom "CNOT"() %a#1, %a#0 : !quantum.bit, !quantum.bit
    %c:2 = quantum.custom "CNOT"() %b#1, %b#0 : !quantum.bit, !quantum.bit
    // reset the swapped-out (abandoned) wire -> fresh partner (measure + cond. PauliX)
    %mres_7, %out_qubit_8 = quantum.measure %c#0 : i1, !quantum.bit
    %17 = scf.if %mres_7 -> (!quantum.bit) {
      %px = quantum.custom "PauliX"() %out_qubit_8 : !quantum.bit
      scf.yield %px : !quantum.bit
    } else { scf.yield %out_qubit_8 : !quantum.bit }
    scf.yield %c#1, %17 : !quantum.bit, !quantum.bit     // (new live = state, new partner = reset)
  } else {
    scf.yield %out_qubits_1#1, %arg3 : !quantum.bit, !quantum.bit
  }
  scf.yield %mres, %16#0, %12, %16#1 : i1, !quantum.bit, i32, !quantum.bit
} attributes {purl.C = 1 : i64, purl.applied = true, purl.cut = "swap",
              purl.cut_period = 1 : i64, purl.known_state = "none",
              purl.pair = array<i64: 0, 1>, purl.strategy = "migrate",
              purl.window = array<i64: 1, 306>}
// after the loop the partner register is inserted back + deallocated
```

---

## Summary

| | refresh ("renew state") | migrate ("renew carrier") |
|---|---|---|
| carried state | **proven known** (`identity`/`pauli`) | **unknown** (non-Clifford) |
| carry extension | +i32 counter | +i32 counter **+ partner qubit** |
| cut body | measure + reset + **re-prepare** known state | **3-CNOT SWAP** + reset abandoned wire |
| weights | none (γ=1) | none (γ=1) |
| `purl.cut` | `"deterministic"` | `"swap"` |
| extra attrs | — | `purl.pair = [k, k']` |
| expval | intact | intact |
