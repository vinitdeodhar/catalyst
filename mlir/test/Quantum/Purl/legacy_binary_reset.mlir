// RUN: quantum-opt --purl="calib=unit p=0.625 C=3" --purl-lower-renew %s | FileCheck %s --check-prefix=MULTI
// RUN: quantum-opt --purl="calib=unit p=0.625 C=3" --purl-lower-renew="legacy-binary-reset=true" %s | FileCheck %s --check-prefix=LEGACY
//
// Ablation (spec §1.3): by default the refresh reset lowers to the honest multilevel
// purge (PurlResetMultilevel), which clears |2> leakage. The --legacy-binary-reset
// flag instead emits the naive measure + conditional-X idiom, which cannot.

// MULTI: quantum.custom "PurlResetMultilevel"
// MULTI-NOT: quantum.custom "PurlResetMultilevel"

// LEGACY-NOT: quantum.custom "PurlResetMultilevel"
// the binary reset: measure then conditional X inside the cut guard
// LEGACY: scf.if
// LEGACY: quantum.measure
// LEGACY: quantum.custom "PauliX"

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
    %areg1 = quantum.insert %areg[ 0], %a2 : !quantum.reg, !quantum.bit
    quantum.dealloc %areg1 : !quantum.reg
    scf.yield %m, %dq : i1, !quantum.bit
  }
  %obs = quantum.namedobs %res#1[ PauliZ] : !quantum.obs
  %e = quantum.expval %obs : f64
  %dreg1 = quantum.insert %dreg[ 0], %res#1 : !quantum.reg, !quantum.bit
  quantum.dealloc %dreg1 : !quantum.reg
  return %e : f64
}
