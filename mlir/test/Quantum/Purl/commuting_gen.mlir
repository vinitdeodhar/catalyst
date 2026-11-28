// RUN: quantum-opt --purl="calib=%S/backend_leaky.json p=0.12 shots=6000 carry-qubit=0 analyze-only=true" %s | FileCheck %s
//
// S2 commuting_gen tier (spec §3, Phase 2b / benchmark A2-A3). The carried data enters
// as a Z-eigenstate and each round applies a controlled-RZ with the data as TARGET
// (Z-diagonal, so it commutes with the Z observable) while the ancilla reads out the
// phase. The Clifford/Pauli-frame proof FAILS (RZ is non-Clifford), but because every
// gate on the data commutes with <Z> and the data entered as a Z-eigenstate, refresh
// (re-preparing the input eigenstate) still delivers the correct <Z>: s2_cert =
// "commuting_gen", decision = refresh.

// CHECK: purl.decision = "refresh"
// CHECK-SAME: purl.s2_cert = "commuting_gen"

func.func @ipe_ham() -> f64 {
  %true = arith.constant true
  %th = arith.constant 0.897 : f64
  %dreg = quantum.alloc( 1) : !quantum.reg
  %draw = quantum.extract %dreg[ 0] : !quantum.reg -> !quantum.bit
  %d0 = quantum.custom "PauliZ"() %draw : !quantum.bit     // Z-eigenstate prep (diagonal)
  %res:2 = scf.while (%fail = %true, %d = %d0) : (i1, !quantum.bit) -> (i1, !quantum.bit) {
    scf.condition(%fail) %fail, %d : i1, !quantum.bit
  } do {
  ^bb0(%f: i1, %dq: !quantum.bit):
    %areg = quantum.alloc( 1) : !quantum.reg
    %a0 = quantum.extract %areg[ 0] : !quantum.reg -> !quantum.bit
    %a1 = quantum.custom "Hadamard"() %a0 : !quantum.bit
    // controlled-RZ: data is the TARGET (Z-diagonal), ancilla the control + readout
    %dq1, %a2 = quantum.custom "RZ"(%th) %dq ctrls(%a1) ctrlvals(%true) : !quantum.bit ctrls !quantum.bit
    %a3 = quantum.custom "Hadamard"() %a2 : !quantum.bit
    %m, %a4 = quantum.measure %a3 : i1, !quantum.bit
    %areg1 = quantum.insert %areg[ 0], %a4 : !quantum.reg, !quantum.bit
    quantum.dealloc %areg1 : !quantum.reg
    scf.yield %m, %dq1 : i1, !quantum.bit
  }
  %obs = quantum.namedobs %res#1[ PauliZ] : !quantum.obs
  %e = quantum.expval %obs : f64
  %dreg1 = quantum.insert %dreg[ 0], %res#1 : !quantum.reg, !quantum.bit
  quantum.dealloc %dreg1 : !quantum.reg
  return %e : f64
}
