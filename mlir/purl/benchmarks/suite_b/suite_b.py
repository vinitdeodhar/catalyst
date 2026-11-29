"""
benchmarks/suite_b/suite_b.py -- Suite B parametric families (spec §4.2), B1-B6 x
N in {64,128,256,512}, emitted as exact non-Clifford Quantum-dialect MLIR for the
Track B-Compile scalability track (run `--purl` + `--purl-lower-renew` and scrape the
per-phase timing + decisions). Direct MLIR generation (not @qjit) keeps the 64-512
qubit modules tractable and gives exact control over the loop/spectator structure the
pass classifies.

Each family generator returns an MLIR module string. `write_all(outdir, widths)` writes
them to disk; the Phase-12 harness runs the pass over them.
"""

import os


# --- composable loop emitters (register-threaded, real Catalyst IR shape) ------------
# Each emits the body of a measurement-conditioned scf.while over a shared N-qubit
# register `%reg`, holding/using specific slots, and returns (mlir_text, result_ssa).

def _magic_prep(reg_ssa, slot, v):
    """H T H T H on register slot -> a held magic state (provable identity carry)."""
    return f"""  %d{v} = quantum.extract {reg_ssa}[ {slot}] : !quantum.reg -> !quantum.bit
  %d{v}a = quantum.custom "Hadamard"() %d{v} : !quantum.bit
  %d{v}b = quantum.custom "T"() %d{v}a : !quantum.bit
  %d{v}c = quantum.custom "Hadamard"() %d{v}b : !quantum.bit
  %r{v} = quantum.insert {reg_ssa}[ {slot}], %d{v}c : !quantum.reg, !quantum.bit
""", f"%r{v}"


def _reset(reg_ssa, slot, v):
    """The Catalyst measure(reset=True) idiom: conditional-X reset of slot `slot` keyed
    on %m{v} (the measurement result), behind a register round-trip. Recognized as a
    Reset slot by the pass. `reg_ssa` already holds the measured-out qubit at `slot`."""
    return f"""    %rz{v} = scf.if %m{v} -> (!quantum.reg) {{
      %ax{v} = quantum.extract {reg_ssa}[ {slot}] : !quantum.reg -> !quantum.bit
      %axx{v} = quantum.custom "PauliX"() %ax{v} : !quantum.bit
      %rp{v} = quantum.insert {reg_ssa}[ {slot}], %axx{v} : !quantum.reg, !quantum.bit
      scf.yield %rp{v} : !quantum.reg
    }} else {{
      scf.yield {reg_ssa} : !quantum.reg
    }}
""", f"%rz{v}"


def _rus_held_loop(reg_ssa, carry_slot, anc_slot, v):
    """A low-p RUS herald loop holding `carry_slot` (untouched) -> REFRESH. The herald
    coin lives in `anc_slot` (measured + reset each iteration)."""
    rtxt, rz = _reset(f"%ri{v}", anc_slot, v)
    return f"""  %res{v}:2 = scf.while (%f{v} = %true, %rr{v} = {reg_ssa}) : (i1, !quantum.reg) -> (i1, !quantum.reg) {{
    scf.condition(%f{v}) %f{v}, %rr{v} : i1, !quantum.reg
  }} do {{
  ^bb0(%fb{v}: i1, %rb{v}: !quantum.reg):
    %a{v} = quantum.extract %rb{v}[ {anc_slot}] : !quantum.reg -> !quantum.bit
    %ah{v} = quantum.custom "Hadamard"() %a{v} : !quantum.bit
    %m{v}, %ao{v} = quantum.measure %ah{v} : i1, !quantum.bit
    %ri{v} = quantum.insert %rb{v}[ {anc_slot}], %ao{v} : !quantum.reg, !quantum.bit
{rtxt}    scf.yield %m{v}, {rz} : i1, !quantum.reg
  }}
""", f"%res{v}#1"


def _migrate_loop(reg_ssa, carry_slot, anc_slot, v):
    """An unknown-state carry (non-Clifford T touch ON THE DATA) -> MIGRATE where a
    partner edge exists, else NONE. The carry is the TARGET of a CNOT sandwich with a
    non-Clifford T applied to the DATA between the CNOTs, so the per-iteration frame is
    non-Clifford (S2=false): the known-state proof fails and refresh is unsound, leaving
    migrate (cf. Suite-A A7). Putting the T on the ancilla instead would make the carry
    a net-identity (provably known) wire -> refresh, which is NOT what this family tests."""
    rtxt, rz = _reset(f"%rj{v}", anc_slot, v)
    return f"""  %res{v}:2 = scf.while (%f{v} = %true, %rr{v} = {reg_ssa}) : (i1, !quantum.reg) -> (i1, !quantum.reg) {{
    scf.condition(%f{v}) %f{v}, %rr{v} : i1, !quantum.reg
  }} do {{
  ^bb0(%fb{v}: i1, %rb{v}: !quantum.reg):
    %a{v} = quantum.extract %rb{v}[ {anc_slot}] : !quantum.reg -> !quantum.bit
    %ah{v} = quantum.custom "Hadamard"() %a{v} : !quantum.bit
    %d{v} = quantum.extract %rb{v}[ {carry_slot}] : !quantum.reg -> !quantum.bit
    %c1{v}, %d1{v} = quantum.custom "CNOT"() %ah{v}, %d{v} : !quantum.bit, !quantum.bit
    %td{v} = quantum.custom "T"() %d1{v} : !quantum.bit
    %c2{v}, %d2{v} = quantum.custom "CNOT"() %c1{v}, %td{v} : !quantum.bit, !quantum.bit
    %m{v}, %ao{v} = quantum.measure %c2{v} : i1, !quantum.bit
    %ri{v} = quantum.insert %rb{v}[ {anc_slot}], %ao{v} : !quantum.reg, !quantum.bit
    %rj{v} = quantum.insert %ri{v}[ {carry_slot}], %d2{v} : !quantum.reg, !quantum.bit
{rtxt}    scf.yield %m{v}, {rz} : i1, !quantum.reg
  }}
""", f"%res{v}#1"


def _restart_loop(reg_ssa, slot, v):
    """A restart-type coin loop (slot measured + reset every iteration) -> declined."""
    rtxt, rz = _reset(f"%ri{v}", slot, v)
    return f"""  %res{v}:2 = scf.while (%f{v} = %true, %rr{v} = {reg_ssa}) : (i1, !quantum.reg) -> (i1, !quantum.reg) {{
    scf.condition(%f{v}) %f{v}, %rr{v} : i1, !quantum.reg
  }} do {{
  ^bb0(%fb{v}: i1, %rb{v}: !quantum.reg):
    %a{v} = quantum.extract %rb{v}[ {slot}] : !quantum.reg -> !quantum.bit
    %ah{v} = quantum.custom "Hadamard"() %a{v} : !quantum.bit
    %m{v}, %ao{v} = quantum.measure %ah{v} : i1, !quantum.bit
    %ri{v} = quantum.insert %rb{v}[ {slot}], %ao{v} : !quantum.reg, !quantum.bit
{rtxt}    scf.yield %m{v}, {rz} : i1, !quantum.reg
  }}
""", f"%res{v}#1"


def _capped_loop(reg_ssa, carry_slot, anc_slot, cap, v):
    """A counter-capped RUS (%f AND i < cap) -> static_bounded, declined."""
    rtxt, rz = _reset(f"%ri{v}", anc_slot, v)
    return f"""  %c0{v} = arith.constant 0 : i32
  %cap{v} = arith.constant {cap} : i32
  %res{v}:3 = scf.while (%f{v} = %true, %rr{v} = {reg_ssa}, %i{v} = %c0{v}) : (i1, !quantum.reg, i32) -> (i1, !quantum.reg, i32) {{
    %lt{v} = arith.cmpi slt, %i{v}, %cap{v} : i32
    %cc{v} = arith.andi %f{v}, %lt{v} : i1
    scf.condition(%cc{v}) %f{v}, %rr{v}, %i{v} : i1, !quantum.reg, i32
  }} do {{
  ^bb0(%fb{v}: i1, %rb{v}: !quantum.reg, %ib{v}: i32):
    %one{v} = arith.constant 1 : i32
    %in{v} = arith.addi %ib{v}, %one{v} : i32
    %a{v} = quantum.extract %rb{v}[ {anc_slot}] : !quantum.reg -> !quantum.bit
    %ah{v} = quantum.custom "Hadamard"() %a{v} : !quantum.bit
    %m{v}, %ao{v} = quantum.measure %ah{v} : i1, !quantum.bit
    %ri{v} = quantum.insert %rb{v}[ {anc_slot}], %ao{v} : !quantum.reg, !quantum.bit
{rtxt}    scf.yield %m{v}, {rz}, %in{v} : i1, !quantum.reg, i32
  }}
""", f"%res{v}#1"


def _wrap(name, n, body, result_ssa, obs_slot):
    return f"""func.func @{name}() -> f64 {{
  %true = arith.constant true
  %reg = quantum.alloc( {n}) : !quantum.reg
{body}  %dout = quantum.extract {result_ssa}[ {obs_slot}] : !quantum.reg -> !quantum.bit
  %obs = quantum.namedobs %dout[ PauliZ] : !quantum.obs
  %e = quantum.expval %obs : f64
  quantum.dealloc {result_ssa} : !quantum.reg
  return %e : f64
}}
"""


# --- families -----------------------------------------------------------------------

def B2(n):
    """spectator_coupled_rus: ONE held-magic RUS carry (slot 0) + anc (slot 1) + N-2
    held spectators. The whole-module spectator idle shifts C* upward and ultimately to
    NONE as N grows (the §4.3 B2 headline)."""
    prep, r = _magic_prep("%reg", 0, 0)
    loop, res = _rus_held_loop(r, 0, 1, 0)
    return _wrap(f"B2_N{n}", n, prep + loop, res, 0)


def B1(n):
    """banked_rus_factory: N/4 held-magic RUS carry loops (each refreshable), threaded
    through the shared register. Multi-loop lowering throughput."""
    k = max(1, n // 4)
    body, cur = "", "%reg"
    for i in range(k):
        prep, cur = _magic_prep(cur, 2 * i, 10 * i + 1)
        loop, cur = _rus_held_loop(cur, 2 * i, 2 * i + 1, 10 * i + 1)
        body += prep + loop
    return _wrap(f"B1_N{n}", n, body, cur, 0)


def B6(n):
    """heterogeneous_mix: N/8 loops, 25% each refresh / migrate / restart / capped.
    Whole-program audit: the pass must decide each independently with zero false
    positives (refresh fires, migrate fires where a partner exists, restart/capped
    declined)."""
    k = max(4, (n // 8) // 1)
    k -= k % 4  # multiple of 4
    body, cur = "", "%reg"
    for i in range(k):
        kind = i % 4
        base = 4 * i
        if kind == 0:
            p, cur = _magic_prep(cur, base, 100 * i + 1)
            l, cur = _rus_held_loop(cur, base, base + 1, 100 * i + 1)
            body += p + l
        elif kind == 1:
            l, cur = _migrate_loop(cur, base, base + 1, 100 * i + 1)
            body += l
        elif kind == 2:
            l, cur = _restart_loop(cur, base, 100 * i + 1)
            body += l
        else:
            l, cur = _capped_loop(cur, base, base + 1, 6, 100 * i + 1)
            body += l
    return _wrap(f"B6_N{n}", n, body, cur, 0)


def _bell_prep(reg_ssa, a_slot, b_slot, v):
    """Entangle slots a_slot, b_slot into a Bell pair (H + CNOT) -> a_slot is a half-Bell
    carry (S1 = False)."""
    return f"""  %ba{v} = quantum.extract {reg_ssa}[ {a_slot}] : !quantum.reg -> !quantum.bit
  %bah{v} = quantum.custom "Hadamard"() %ba{v} : !quantum.bit
  %bb{v} = quantum.extract {reg_ssa}[ {b_slot}] : !quantum.reg -> !quantum.bit
  %bax{v}, %bbx{v} = quantum.custom "CNOT"() %bah{v}, %bb{v} : !quantum.bit, !quantum.bit
  %rba{v} = quantum.insert {reg_ssa}[ {a_slot}], %bax{v} : !quantum.reg, !quantum.bit
  %rbb{v} = quantum.insert %rba{v}[ {b_slot}], %bbx{v} : !quantum.reg, !quantum.bit
""", f"%rbb{v}"


def B3(n):
    """distributed_ipe_tiles: N/8 held-eigenstate IPE carry loops (refreshable) +
    eigenstate spectators. Slice-local O(|S|^2) vs global O(N^2) certification scaling."""
    k = max(1, n // 8)
    body, cur = "", "%reg"
    for i in range(k):
        prep, cur = _magic_prep(cur, 4 * i, 100 * i + 1)
        loop, cur = _rus_held_loop(cur, 4 * i, 4 * i + 1, 100 * i + 1)
        body += prep + loop
    return _wrap(f"B3_N{n}", n, body, cur, 0)


def B4(n):
    """heralded_repeater_spine: N/8 half-Bell carry links (S1 = False -> refresh blocked,
    migrate where a partner exists). Partner-pin topology contention."""
    k = max(1, n // 8)
    body, cur = "", "%reg"
    for i in range(k):
        prep, cur = _bell_prep(cur, 4 * i, 4 * i + 2, 100 * i + 1)
        loop, cur = _migrate_loop(cur, 4 * i, 4 * i + 1, 100 * i + 1)
        body += prep + loop
    return _wrap(f"B4_N{n}", n, body, cur, 0)


def B5(n):
    """encoded_412_patch_grid: N/8 unknown-state (non-Clifford) migrate loops + logical
    spectators. Large-scale transmon migrate + |2> leakage suppression."""
    k = max(1, n // 8)
    body, cur = "", "%reg"
    for i in range(k):
        loop, cur = _migrate_loop(cur, 4 * i, 4 * i + 1, 100 * i + 1)
        body += loop
    return _wrap(f"B5_N{n}", n, body, cur, 0)


FAMILIES = {"B1": B1, "B2": B2, "B3": B3, "B4": B4, "B5": B5, "B6": B6}
WIDTHS = [64, 128, 256, 512]


def write_all(outdir, widths=WIDTHS, families=None):
    os.makedirs(outdir, exist_ok=True)
    fams = families or list(FAMILIES)
    written = []
    for fam in fams:
        for n in widths:
            path = os.path.join(outdir, f"{fam}_N{n}.mlir")
            with open(path, "w") as fh:
                fh.write(FAMILIES[fam](n))
            written.append(path)
    return written


if __name__ == "__main__":
    here = os.path.dirname(__file__)
    out = os.path.join(here, "generated")
    for p in write_all(out, widths=[64, 128]):
        print("wrote", os.path.relpath(p, here))
