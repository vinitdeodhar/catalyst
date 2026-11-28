// RUN: quantum-opt --purl="calib=%S/backend_leaky.json p=0.12 shots=6000 carry-qubit=0 analyze-only=true" %s | FileCheck %s
//
// S2 commuting_gen on a REGISTER-THREADED carry (real Catalyst IR shape, Phase 2b /
// benchmarks A2-A3). The carried data lives in register slot 0: the body extracts it,
// applies a controlled-RZ with the data as TARGET (Z-diagonal, commutes with <Z>), and
// re-inserts it. The ancilla slot is measured + reset. Refresh is sound for <Z>
// (re-prepare the input eigenstate): s2_cert = "commuting_gen", decision = refresh.

// CHECK: purl.decision = "refresh"
// CHECK-SAME: purl.s2_cert = "commuting_gen"

func.func @ipe_ham_reg() -> f64 {
  %true = arith.constant true
  %th = arith.constant 0.897 : f64
  %reg = quantum.alloc( 2) : !quantum.reg
  %d0 = quantum.extract %reg[ 0] : !quantum.reg -> !quantum.bit
  %dz = quantum.custom "PauliZ"() %d0 : !quantum.bit         // Z-eigenstate prep
  %reg0 = quantum.insert %reg[ 0], %dz : !quantum.reg, !quantum.bit
  %res:2 = scf.while (%fail = %true, %r = %reg0) : (i1, !quantum.reg) -> (i1, !quantum.reg) {
    scf.condition(%fail) %fail, %r : i1, !quantum.reg
  } do {
  ^bb0(%f: i1, %rr: !quantum.reg):
    %a = quantum.extract %rr[ 1] : !quantum.reg -> !quantum.bit
    %ah = quantum.custom "Hadamard"() %a : !quantum.bit
    %d = quantum.extract %rr[ 0] : !quantum.reg -> !quantum.bit
    %o:2 = quantum.custom "CRZ"(%th) %ah, %d : !quantum.bit, !quantum.bit  // data = TARGET
    %ah2 = quantum.custom "Hadamard"() %o#0 : !quantum.bit
    %m, %a2 = quantum.measure %ah2 : i1, !quantum.bit
    %r1 = quantum.insert %rr[ 1], %a2 : !quantum.reg, !quantum.bit
    %r2 = quantum.insert %r1[ 0], %o#1 : !quantum.reg, !quantum.bit
    scf.yield %m, %r2 : i1, !quantum.reg
  }
  %dout = quantum.extract %res#1[ 0] : !quantum.reg -> !quantum.bit
  %obs = quantum.namedobs %dout[ PauliZ] : !quantum.obs
  %e = quantum.expval %obs : f64
  quantum.dealloc %res#1 : !quantum.reg
  return %e : f64
}
