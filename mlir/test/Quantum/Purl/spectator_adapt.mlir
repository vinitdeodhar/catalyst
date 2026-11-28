// RUN: quantum-opt --purl="calib=%S/backend_leaky.json p=0.3 shots=20000 carry-qubit=0 analyze-only=true" %s | FileCheck %s
//
// Spectator adaptation (spec §1.3 / §4.3 B2 / Phase 4). The refresh cost model charges
// idle T1/T2 decoherence on the num_live_spectators wires during every renewal, so as
// spectators grow the optimum period C* rises (renew less often). @no_spec renews every
// iteration (C* = 1); @many_spec holds 12 spectators and pushes C* well above 1.

// CHECK: func.func @no_spec
// CHECK: purl.decision = "refresh"
// CHECK-SAME: purl.num_live_spectators = 0 : i32
// CHECK-SAME: purl.period_C = 1 : i32

// CHECK: func.func @many_spec
// CHECK: purl.decision = "refresh"
// CHECK-SAME: purl.num_live_spectators = 12 : i32
// C* pushed into double digits by the spectator-idle penalty
// CHECK-SAME: purl.period_C = {{[1-9][0-9]}} : i32

func.func @no_spec() -> f64 {
  %true = arith.constant true
  %dreg = quantum.alloc( 1) : !quantum.reg
  %draw = quantum.extract %dreg[ 0] : !quantum.reg -> !quantum.bit
  %p1 = quantum.custom "Hadamard"() %draw : !quantum.bit
  %p2 = quantum.custom "T"() %p1 : !quantum.bit
  %d0 = quantum.custom "Hadamard"() %p2 : !quantum.bit
  %res:2 = scf.while (%fail = %true, %d = %d0) : (i1, !quantum.bit) -> (i1, !quantum.bit) {
    scf.condition(%fail) %fail, %d : i1, !quantum.bit
  } do {
  ^bb0(%f: i1, %dq: !quantum.bit):
    %areg = quantum.alloc( 1) : !quantum.reg
    %a0 = quantum.extract %areg[ 0] : !quantum.reg -> !quantum.bit
    %a1 = quantum.custom "Hadamard"() %a0 : !quantum.bit
    %m, %a2 = quantum.measure %a1 : i1, !quantum.bit
    %areg1 = quantum.insert %areg[ 0], %a2 : !quantum.reg, !quantum.bit
    quantum.dealloc %areg1 : !quantum.reg
    scf.yield %m, %dq : i1, !quantum.bit
  }
  %obs = quantum.namedobs %res#1[ PauliZ] : !quantum.obs
  %e = quantum.expval %obs : f64
  %d1 = quantum.insert %dreg[ 0], %res#1 : !quantum.reg, !quantum.bit
  quantum.dealloc %d1 : !quantum.reg
  return %e : f64
}

func.func @many_spec() -> f64 {
  %true = arith.constant true
  %dreg = quantum.alloc( 1) : !quantum.reg
  %s1 = quantum.alloc( 1) : !quantum.reg
  %s2 = quantum.alloc( 1) : !quantum.reg
  %s3 = quantum.alloc( 1) : !quantum.reg
  %s4 = quantum.alloc( 1) : !quantum.reg
  %s5 = quantum.alloc( 1) : !quantum.reg
  %s6 = quantum.alloc( 1) : !quantum.reg
  %s7 = quantum.alloc( 1) : !quantum.reg
  %s8 = quantum.alloc( 1) : !quantum.reg
  %s9 = quantum.alloc( 1) : !quantum.reg
  %s10 = quantum.alloc( 1) : !quantum.reg
  %s11 = quantum.alloc( 1) : !quantum.reg
  %s12 = quantum.alloc( 1) : !quantum.reg
  %draw = quantum.extract %dreg[ 0] : !quantum.reg -> !quantum.bit
  %p1 = quantum.custom "Hadamard"() %draw : !quantum.bit
  %p2 = quantum.custom "T"() %p1 : !quantum.bit
  %d0 = quantum.custom "Hadamard"() %p2 : !quantum.bit
  %res:2 = scf.while (%fail = %true, %d = %d0) : (i1, !quantum.bit) -> (i1, !quantum.bit) {
    scf.condition(%fail) %fail, %d : i1, !quantum.bit
  } do {
  ^bb0(%f: i1, %dq: !quantum.bit):
    %areg = quantum.alloc( 1) : !quantum.reg
    %a0 = quantum.extract %areg[ 0] : !quantum.reg -> !quantum.bit
    %a1 = quantum.custom "Hadamard"() %a0 : !quantum.bit
    %m, %a2 = quantum.measure %a1 : i1, !quantum.bit
    %areg1 = quantum.insert %areg[ 0], %a2 : !quantum.reg, !quantum.bit
    quantum.dealloc %areg1 : !quantum.reg
    scf.yield %m, %dq : i1, !quantum.bit
  }
  %obs = quantum.namedobs %res#1[ PauliZ] : !quantum.obs
  %e = quantum.expval %obs : f64
  %d1 = quantum.insert %dreg[ 0], %res#1 : !quantum.reg, !quantum.bit
  quantum.dealloc %d1 : !quantum.reg
  quantum.dealloc %s1 : !quantum.reg
  quantum.dealloc %s2 : !quantum.reg
  quantum.dealloc %s3 : !quantum.reg
  quantum.dealloc %s4 : !quantum.reg
  quantum.dealloc %s5 : !quantum.reg
  quantum.dealloc %s6 : !quantum.reg
  quantum.dealloc %s7 : !quantum.reg
  quantum.dealloc %s8 : !quantum.reg
  quantum.dealloc %s9 : !quantum.reg
  quantum.dealloc %s10 : !quantum.reg
  quantum.dealloc %s11 : !quantum.reg
  quantum.dealloc %s12 : !quantum.reg
  return %e : f64
}
