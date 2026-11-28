// RUN: quantum-opt --purl="calib=%S/backend_leaky.json p=0.625 shots=20000 carry-qubit=0 analyze-only=true" %s | FileCheck %s
//
// Phase-1 IR attribute contract (spec PURL-EVAL-V2 §1.2): --purl must stamp all 11
// canonical purl.* diagnostic attributes on every scf.while for automated CSV
// scraping. Here a held-magic-state RUS (provable identity carry) selects REFRESH;
// analyze-only leaves the loop in place so every attribute is observable on it.

// CHECK: scf.while
// CHECK-DAG: purl.active_pin = 0 : i32
// CHECK-DAG: purl.decision = "refresh"
// CHECK-DAG: purl.loop_kind = "carry"
// CHECK-DAG: purl.num_carry_slots = 1 : i32
// CHECK-DAG: purl.num_live_spectators = 0 : i32
// CHECK-DAG: purl.partner_pin = -1 : i32
// CHECK-DAG: purl.period_C = {{[0-9]+}} : i32
// CHECK-DAG: purl.pred_fidelity = {{0\.[0-9]+}} : f64
// CHECK-DAG: purl.pred_rmse = {{[0-9.e+-]+}} : f64
// CHECK-DAG: purl.s1_separable = true
// CHECK-DAG: purl.s2_cert = "clifford"

func.func @held_memory() -> f64 {
  %true = arith.constant true
  %dreg = quantum.alloc( 1) : !quantum.reg
  %draw = quantum.extract %dreg[ 0] : !quantum.reg -> !quantum.bit
  %p1 = quantum.custom "Hadamard"() %draw : !quantum.bit
  %p2 = quantum.custom "T"() %p1 : !quantum.bit
  %p3 = quantum.custom "Hadamard"() %p2 : !quantum.bit
  %p4 = quantum.custom "T"() %p3 : !quantum.bit
  %d0 = quantum.custom "Hadamard"() %p4 : !quantum.bit
  %res:2 = scf.while (%fail = %true, %d = %d0) : (i1, !quantum.bit) -> (i1, !quantum.bit) {
    scf.condition(%fail) %fail, %d : i1, !quantum.bit
  } do {
  ^bb0(%f: i1, %dq: !quantum.bit):
    %areg = quantum.alloc( 1) : !quantum.reg
    %a0 = quantum.extract %areg[ 0] : !quantum.reg -> !quantum.bit
    %a1 = quantum.custom "Hadamard"() %a0 : !quantum.bit
    %m, %a2 = quantum.measure %a1 : i1, !quantum.bit
    %ar = scf.if %m -> (!quantum.bit) {
      %ax = quantum.custom "PauliX"() %a2 : !quantum.bit
      scf.yield %ax : !quantum.bit
    } else {
      scf.yield %a2 : !quantum.bit
    }
    %areg1 = quantum.insert %areg[ 0], %ar : !quantum.reg, !quantum.bit
    quantum.dealloc %areg1 : !quantum.reg
    scf.yield %m, %dq : i1, !quantum.bit
  }
  %obs = quantum.namedobs %res#1[ PauliZ] : !quantum.obs
  %e = quantum.expval %obs : f64
  %dreg1 = quantum.insert %dreg[ 0], %res#1 : !quantum.reg, !quantum.bit
  quantum.dealloc %dreg1 : !quantum.reg
  return %e : f64
}
