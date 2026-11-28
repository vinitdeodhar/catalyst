// RUN: quantum-opt --purl="calib=unit p=0.625 analyze-only=true" %s | FileCheck %s
//
// Guardrail (spec §1.1 / A10): a carry loop whose continuation predicate carries a
// compile-time integer bound (`%fail AND i < 6`) is already coherent-depth bounded.
// Purl classifies it as loop_kind = "static_bounded" and declines -- no renewal.

// CHECK: purl.decision = "NONE"
// CHECK-SAME: purl.loop_kind = "static_bounded"
// CHECK-NOT: purl.renew

func.func @capped() -> f64 {
  %true = arith.constant true
  %c0 = arith.constant 0 : i32
  %c6 = arith.constant 6 : i32
  %dreg = quantum.alloc( 1) : !quantum.reg
  %draw = quantum.extract %dreg[ 0] : !quantum.reg -> !quantum.bit
  %d0 = quantum.custom "Hadamard"() %draw : !quantum.bit
  %res:3 = scf.while (%fail = %true, %d = %d0, %i = %c0)
      : (i1, !quantum.bit, i32) -> (i1, !quantum.bit, i32) {
    %lt = arith.cmpi slt, %i, %c6 : i32
    %cond = arith.andi %fail, %lt : i1
    scf.condition(%cond) %fail, %d, %i : i1, !quantum.bit, i32
  } do {
  ^bb0(%f: i1, %dq: !quantum.bit, %ii: i32):
    %one = arith.constant 1 : i32
    %inext = arith.addi %ii, %one : i32
    %areg = quantum.alloc( 1) : !quantum.reg
    %a0 = quantum.extract %areg[ 0] : !quantum.reg -> !quantum.bit
    %a1 = quantum.custom "Hadamard"() %a0 : !quantum.bit
    %m, %a2 = quantum.measure %a1 : i1, !quantum.bit
    %areg1 = quantum.insert %areg[ 0], %a2 : !quantum.reg, !quantum.bit
    quantum.dealloc %areg1 : !quantum.reg
    scf.yield %m, %dq, %inext : i1, !quantum.bit, i32
  }
  %obs = quantum.namedobs %res#1[ PauliZ] : !quantum.obs
  %e = quantum.expval %obs : f64
  %d1 = quantum.insert %dreg[ 0], %res#1 : !quantum.reg, !quantum.bit
  quantum.dealloc %d1 : !quantum.reg
  return %e : f64
}
