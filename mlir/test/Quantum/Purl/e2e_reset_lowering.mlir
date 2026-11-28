// RUN: quantum-opt --convert-quantum-to-llvm %s | FileCheck %s
//
// End-to-end lowering (spec §1.3 / Phase 3): the multilevel reset gate that
// --purl-lower-renew emits (quantum.custom "PurlResetMultilevel", a valid QIR
// identifier) must flow cleanly through the downstream Catalyst quantum->LLVM
// conversion to a QIR runtime call -- no special-casing, no legalization failure.
// The upstream half (--purl-lower-renew EMITS this op) is covered by refresh_lower /
// migrate_basic / legacy_binary_reset; this is the downstream half.

// the op lowers to an ordinary QIR gate call
// CHECK: llvm.func @__catalyst__qis__PurlResetMultilevel(!llvm.ptr, !llvm.ptr)
// CHECK: llvm.call @__catalyst__qis__PurlResetMultilevel
// CHECK-NOT: quantum.custom "PurlResetMultilevel"

func.func @e2e_reset() {
  %reg = quantum.alloc( 1) : !quantum.reg
  %q = quantum.extract %reg[ 0] : !quantum.reg -> !quantum.bit
  %q1 = quantum.custom "PurlResetMultilevel"() %q : !quantum.bit
  %r = quantum.insert %reg[ 0], %q1 : !quantum.reg, !quantum.bit
  quantum.dealloc %r : !quantum.reg
  return
}
