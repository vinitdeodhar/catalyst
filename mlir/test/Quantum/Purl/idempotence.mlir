// RUN: quantum-opt --purl="calib=%S/migrate_calib.json p=0.45 carry-qubit=0" --purl="calib=%S/migrate_calib.json p=0.45 carry-qubit=0" %s | FileCheck %s
//
// Running the pass twice equals running it once: the purl.applied guard blocks a
// second carry extension, so the migrate carry stays 4-element (not 6) and a single
// migrate purl.renew survives.

// carry stays 4-element after a second run (no double extension)
// CHECK: scf.while ({{.*}}) : (i1, !quantum.bit, i32, !quantum.bit) -> (i1, !quantum.bit, i32, !quantum.bit)
// exactly one migrate renew survives (not two)
// CHECK: purl.renew
// CHECK-NOT: purl.renew
// CHECK: purl.applied

func.func @rus_program() -> f64 {
  %true = arith.constant true
  %dreg = quantum.alloc( 1) : !quantum.reg
  %draw = quantum.extract %dreg[ 0] : !quantum.reg -> !quantum.bit
  %d0 = quantum.custom "Hadamard"() %draw : !quantum.bit
  %res:2 = scf.while (%fail = %true, %d = %d0) : (i1, !quantum.bit) -> (i1, !quantum.bit) {
    scf.condition(%fail) %fail, %d : i1, !quantum.bit
  } do {
  ^bb0(%f: i1, %dq: !quantum.bit):
    %areg = quantum.alloc( 1) : !quantum.reg
    %a0 = quantum.extract %areg[ 0] : !quantum.reg -> !quantum.bit
    %a1 = quantum.custom "Hadamard"() %a0 : !quantum.bit
    %a2, %dq1 = quantum.custom "CNOT"() %a1, %dq : !quantum.bit, !quantum.bit
    %a3 = quantum.custom "Hadamard"() %a2 : !quantum.bit
    %m, %a4 = quantum.measure %a3 : i1, !quantum.bit
    %dq2 = scf.if %m -> (!quantum.bit) {
      %dz = quantum.custom "PauliZ"() %dq1 : !quantum.bit
      scf.yield %dz : !quantum.bit
    } else {
      scf.yield %dq1 : !quantum.bit
    }
    %areg1 = quantum.insert %areg[ 0], %a4 : !quantum.reg, !quantum.bit
    quantum.dealloc %areg1 : !quantum.reg
    scf.yield %m, %dq2 : i1, !quantum.bit
  }
  %obs = quantum.namedobs %res#1[ PauliZ] : !quantum.obs
  %e = quantum.expval %obs : f64
  %dreg1 = quantum.insert %dreg[ 0], %res#1 : !quantum.reg, !quantum.bit
  quantum.dealloc %dreg1 : !quantum.reg
  return %e : f64
}
