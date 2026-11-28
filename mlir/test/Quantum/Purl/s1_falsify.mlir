// RUN: quantum-opt --purl="calib=unit p=0.625 analyze-only=true" %s | FileCheck %s
//
// S1 falsification (spec §3 / guardrail A5): the carried wire is one half of a Bell
// pair (prepared by a CNOT whose partner stays live), so it is NOT separable at the
// loop boundary. Even though the per-iteration frame is provable (the body leaves the
// carry untouched -> Clifford/identity), refresh would re-prepare a *separable* state
// and corrupt the entanglement. Purl marks s1_separable = false and blocks refresh;
// on this flat (unit) calibration there is no migrate partner either, so it declines.

// CHECK: purl.decision = "NONE"
// CHECK-SAME: purl.s1_separable = false
// CHECK-NOT: purl.strategy = "refresh"
// CHECK-NOT: purl.renew

func.func @bell() -> f64 {
  %true = arith.constant true
  %reg = quantum.alloc( 2) : !quantum.reg
  %a = quantum.extract %reg[ 0] : !quantum.reg -> !quantum.bit
  %bq = quantum.extract %reg[ 1] : !quantum.reg -> !quantum.bit
  %ah = quantum.custom "Hadamard"() %a : !quantum.bit
  %a2, %b2 = quantum.custom "CNOT"() %ah, %bq : !quantum.bit, !quantum.bit
  %res:2 = scf.while (%fail = %true, %d = %a2) : (i1, !quantum.bit) -> (i1, !quantum.bit) {
    scf.condition(%fail) %fail, %d : i1, !quantum.bit
  } do {
  ^bb0(%f: i1, %dq: !quantum.bit):
    %areg = quantum.alloc( 1) : !quantum.reg
    %c0 = quantum.extract %areg[ 0] : !quantum.reg -> !quantum.bit
    %c1 = quantum.custom "Hadamard"() %c0 : !quantum.bit
    %m, %c2 = quantum.measure %c1 : i1, !quantum.bit
    %areg1 = quantum.insert %areg[ 0], %c2 : !quantum.reg, !quantum.bit
    quantum.dealloc %areg1 : !quantum.reg
    scf.yield %m, %dq : i1, !quantum.bit
  }
  %obs = quantum.namedobs %res#1[ PauliZ] : !quantum.obs
  %e = quantum.expval %obs : f64
  %r0 = quantum.insert %reg[ 0], %res#1 : !quantum.reg, !quantum.bit
  %r1 = quantum.insert %r0[ 1], %b2 : !quantum.reg, !quantum.bit
  quantum.dealloc %r1 : !quantum.reg
  return %e : f64
}
