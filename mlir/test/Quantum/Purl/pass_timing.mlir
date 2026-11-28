// RUN: quantum-opt --purl="calib=unit p=0.625 analyze-only=true" %s | FileCheck %s
// RUN: quantum-opt --purl="calib=unit p=0.625 analyze-only=true global-tableau=true" %s | FileCheck %s --check-prefix=GLOBAL
//
// Phase-10 pass-timing instrumentation (spec §4.1, for the Suite-B compiler-scalability
// CSV). --purl stamps per-phase wall-clock + peak RSS + the partner-contention tally on
// the module. --global-tableau=true additionally runs the naive O(N^2) whole-register
// certification baseline (t_cert_global_ms), to benchmark slice-local O(|S|^2) scaling.

// CHECK: module attributes
// CHECK-DAG: purl.t_classify_ms
// CHECK-DAG: purl.t_cert_slice_ms
// CHECK-DAG: purl.t_costmodel_ms
// CHECK-DAG: purl.t_total_pass_ms
// CHECK-DAG: purl.peak_rss_mb
// CHECK-DAG: purl.partner_contention_fallbacks

// the global-tableau baseline is instrumented too (same module attrs present)
// GLOBAL: module attributes
// GLOBAL-DAG: purl.t_cert_slice_ms
// GLOBAL-DAG: purl.t_cert_global_ms

func.func @held_memory() -> f64 {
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
