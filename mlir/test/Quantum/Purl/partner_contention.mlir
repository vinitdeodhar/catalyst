// RUN: quantum-opt --purl="calib=%S/migrate_calib.json p=0.45 carry-qubit=0" %s | FileCheck %s
//
// Module-wide partner allocation (spec §4 / Phase 4). Two migrate-eligible loops want
// the same physical pair edge. The first claims it (migrate); the second finds no free
// partner -> contention fallback: it declines (decision NONE) and sets
// purl.partner_contention_fallback. The module tallies purl.partner_contention_fallbacks.

// CHECK: purl.partner_contention_fallbacks = 1 : i32

// first loop migrates
// CHECK: func.func @a
// CHECK: purl.strategy = "migrate"
// CHECK-NOT: purl.partner_contention_fallback

// second loop contends and falls back
// CHECK: func.func @b
// CHECK: purl.partner_contention_fallback = true
// CHECK-SAME: purl.strategy = "none"

func.func @a() -> f64 {
  %true = arith.constant true
  %ry = arith.constant 0.4 : f64
  %rz = arith.constant 0.7 : f64
  %th = arith.constant 1.1 : f64
  %dreg = quantum.alloc( 1) : !quantum.reg
  %draw = quantum.extract %dreg[ 0] : !quantum.reg -> !quantum.bit
  %pa = quantum.custom "RY"(%ry) %draw : !quantum.bit
  %d0 = quantum.custom "RZ"(%rz) %pa : !quantum.bit
  %res:2 = scf.while (%c = %true, %d = %d0) : (i1, !quantum.bit) -> (i1, !quantum.bit) {
    scf.condition(%c) %c, %d : i1, !quantum.bit
  } do {
  ^bb0(%cc: i1, %dq: !quantum.bit):
    %areg = quantum.alloc( 1) : !quantum.reg
    %a0 = quantum.extract %areg[ 0] : !quantum.reg -> !quantum.bit
    %a1 = quantum.custom "Hadamard"() %a0 : !quantum.bit
    %a2, %dq1 = quantum.custom "RZ"(%th) %a1 ctrls(%dq) ctrlvals(%true) : !quantum.bit ctrls !quantum.bit
    %m, %a3 = quantum.measure %a2 : i1, !quantum.bit
    %areg1 = quantum.insert %areg[ 0], %a3 : !quantum.reg, !quantum.bit
    quantum.dealloc %areg1 : !quantum.reg
    scf.yield %m, %dq1 : i1, !quantum.bit
  }
  %obs = quantum.namedobs %res#1[ PauliZ] : !quantum.obs
  %e = quantum.expval %obs : f64
  %d1 = quantum.insert %dreg[ 0], %res#1 : !quantum.reg, !quantum.bit
  quantum.dealloc %d1 : !quantum.reg
  return %e : f64
}

func.func @b() -> f64 {
  %true = arith.constant true
  %ry = arith.constant 0.4 : f64
  %rz = arith.constant 0.7 : f64
  %th = arith.constant 1.1 : f64
  %dreg = quantum.alloc( 1) : !quantum.reg
  %draw = quantum.extract %dreg[ 0] : !quantum.reg -> !quantum.bit
  %pa = quantum.custom "RY"(%ry) %draw : !quantum.bit
  %d0 = quantum.custom "RZ"(%rz) %pa : !quantum.bit
  %res:2 = scf.while (%c = %true, %d = %d0) : (i1, !quantum.bit) -> (i1, !quantum.bit) {
    scf.condition(%c) %c, %d : i1, !quantum.bit
  } do {
  ^bb0(%cc: i1, %dq: !quantum.bit):
    %areg = quantum.alloc( 1) : !quantum.reg
    %a0 = quantum.extract %areg[ 0] : !quantum.reg -> !quantum.bit
    %a1 = quantum.custom "Hadamard"() %a0 : !quantum.bit
    %a2, %dq1 = quantum.custom "RZ"(%th) %a1 ctrls(%dq) ctrlvals(%true) : !quantum.bit ctrls !quantum.bit
    %m, %a3 = quantum.measure %a2 : i1, !quantum.bit
    %areg1 = quantum.insert %areg[ 0], %a3 : !quantum.reg, !quantum.bit
    quantum.dealloc %areg1 : !quantum.reg
    scf.yield %m, %dq1 : i1, !quantum.bit
  }
  %obs = quantum.namedobs %res#1[ PauliZ] : !quantum.obs
  %e = quantum.expval %obs : f64
  %d1 = quantum.insert %dreg[ 0], %res#1 : !quantum.reg, !quantum.bit
  quantum.dealloc %d1 : !quantum.reg
  return %e : f64
}
