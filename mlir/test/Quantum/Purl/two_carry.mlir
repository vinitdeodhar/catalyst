// RUN: quantum-opt --purl="analyze-only=true" %s | FileCheck %s
//
// Two live qubits cross the carry un-measured. The joint multi-wire renewal rewrite
// is not yet implemented (Phase 2b), so Purl records the analysis (num_carry_slots =
// 2) and declines, rather than failing the pass.

// CHECK: purl.decision = "NONE"
// CHECK-SAME: purl.loop_kind = "carry"
// CHECK-SAME: purl.num_carry_slots = 2 : i32
// CHECK-NOT: purl.renew

func.func @two_carry() -> i1 {
  %true = arith.constant true
  %reg = quantum.alloc( 2) : !quantum.reg
  %p0 = quantum.extract %reg[ 0] : !quantum.reg -> !quantum.bit
  %q0 = quantum.extract %reg[ 1] : !quantum.reg -> !quantum.bit
  %res:3 = scf.while (%f = %true, %p = %p0, %q = %q0)
      : (i1, !quantum.bit, !quantum.bit) -> (i1, !quantum.bit, !quantum.bit) {
    scf.condition(%f) %f, %p, %q : i1, !quantum.bit, !quantum.bit
  } do {
  ^bb0(%fl: i1, %pp: !quantum.bit, %qq: !quantum.bit):
    %p1 = quantum.custom "Hadamard"() %pp : !quantum.bit
    %q1 = quantum.custom "T"() %qq : !quantum.bit
    scf.yield %fl, %p1, %q1 : i1, !quantum.bit, !quantum.bit
  }
  %r0 = quantum.insert %reg[ 0], %res#1 : !quantum.reg, !quantum.bit
  %r1 = quantum.insert %r0[ 1], %res#2 : !quantum.reg, !quantum.bit
  quantum.dealloc %r1 : !quantum.reg
  return %res#0 : i1
}
