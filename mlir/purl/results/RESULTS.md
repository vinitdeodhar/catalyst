# PURL-EVAL-V2 Results

## Suites run

**Suite A** (small-scale exact-physics, 4-12 qubits), benchmarks A1-A10:
A1 rus_ps_entangle, A2 ipe_hamiltonian, A3 rodeo_eigen_scan, A4 ipe_project_sup,
A5 bell_repeater_s1, A6 qwalk_hit, A7 lcu_encoded_412, A8 rus_thin_tail,
A9 restart_ghz, A10 rus_static_cap.
Arms: Unbounded, Eager-C1, Fixed-C5, Purl.

**Suite B** (large-scale compiler + Clifford-twin, 64-512 qubits), families B1-B6 at
N in {64, 128, 256, 512}:
B1 banked_rus_factory, B2 spectator_coupled_rus, B3 distributed_ipe_tiles,
B4 heralded_repeater_spine, B5 encoded_412_patch_grid, B6 heterogeneous_mix.

## Hardware

Calibration profiles (mlir/purl/calibrations/): ibm_eagle_r3_127q, ibm_heron_r3_156q,
neutral_atom_256q, neutral_atom_512q, ibm_heavy_hex_512q. Noise is applied by the qutrit
trajectory simulator (Suite A, exact) and the stim Clifford-twin executor (Suite B).

- Suite A main_table: ibm_eagle_r3_127q, ibm_heron_r3_156q, neutral_atom_256q (all three)
- Suite A noise_scaling / period_sweep: ibm_heron_r3_156q
- Suite A leakage_heating_ablation: ibm_heron_r3_156q (p_leak sweep + binary-reset
  ablation), neutral_atom_256q (heating_eta sweep)
- Suite B compiler_scalability: ibm_heavy_hex_512q, neutral_atom_512q, ibm_eagle_r3_127q
- Suite B spectator_adaptation / large_fidelity_depth: ibm_heron_r3_156q Clifford twin
  (heron_twin)

## suite_a_main_table.csv

```
bench_id,backend,s1,s2,arm,chosen_mode,chosen_C,f_pred,f_sim,abs_delta_f,rmse_sim,mean,p50_depth,p99_depth,max_depth,spec_q,gates_1q_iter,gates_2q_iter,p_nominal,pass_time_ms
A1,ibm_eagle_r3_127q,true,clifford,unbounded,unbounded,-,-,1.0,-,0.03392,0.5339,6,36,60,0,0,0,0.009227,-
A1,ibm_eagle_r3_127q,true,clifford,eager_c1,eager_c1,-,-,0.9951,-,0.00245,0.4976,6,44,58,0,0,0,0.009227,-
A1,ibm_eagle_r3_127q,true,clifford,fixed_c5,fixed_c5,-,-,1.0,-,0.00632,0.5063,6,39,57,0,0,0,0.009227,-
A1,ibm_eagle_r3_127q,true,clifford,purl,refresh,1,0.9988,0.9945,0.0043,0.00279,0.4972,7,40,63,0,0,0,0.009227,268.3
A2,ibm_eagle_r3_127q,true,commuting_gen,unbounded,unbounded,-,-,0.9381,-,0.06191,0.9381,6,37,51,1,0,1,0.009227,-
A2,ibm_eagle_r3_127q,true,commuting_gen,eager_c1,eager_c1,-,-,0.9852,-,0.01483,0.9852,6,32,45,1,0,1,0.009227,-
A2,ibm_eagle_r3_127q,true,commuting_gen,fixed_c5,fixed_c5,-,-,0.9716,-,0.02839,0.9716,6,37,43,1,0,1,0.009227,-
A2,ibm_eagle_r3_127q,true,commuting_gen,purl,refresh,2,0.9855,0.9813,0.0042,0.01873,0.9813,6,34,46,1,0,1,0.009227,198.4
A3,ibm_eagle_r3_127q,true,commuting_gen,unbounded,unbounded,-,-,0.9418,-,0.0582,0.9418,5,27,30,1,0,1,0.009227,-
A3,ibm_eagle_r3_127q,true,commuting_gen,eager_c1,eager_c1,-,-,0.985,-,0.01501,0.985,5,28,39,1,0,1,0.009227,-
A3,ibm_eagle_r3_127q,true,commuting_gen,fixed_c5,fixed_c5,-,-,0.9722,-,0.02784,0.9722,5,37,45,1,0,1,0.009227,-
A3,ibm_eagle_r3_127q,true,commuting_gen,purl,refresh,2,0.9855,0.9812,0.0043,0.01887,0.9812,5,37,52,1,0,1,0.009227,205.6
A4,ibm_eagle_r3_127q,true,false,unbounded,unbounded,-,-,0.9854,-,0.01038,0.6968,5,38,43,0,0,1,0.009227,-
A4,ibm_eagle_r3_127q,true,false,eager_c1,eager_c1,-,-,0.9832,-,0.01192,0.6952,5,34,36,0,0,1,0.009227,-
A4,ibm_eagle_r3_127q,true,false,fixed_c5,fixed_c5,-,-,0.9847,-,0.011,0.6963,5,33,47,0,0,1,0.009227,-
A4,ibm_eagle_r3_127q,true,false,purl,NONE,0,0.9241,0.9829,0.0588,0.01208,0.695,5,33,56,0,0,1,0.009227,202.0
A5,ibm_eagle_r3_127q,true,clifford,unbounded,unbounded,-,-,0.9172,-,0.08276,0.0828,6,36,54,0,0,0,0.009227,-
A5,ibm_eagle_r3_127q,true,clifford,eager_c1,eager_c1,-,-,0.9174,-,0.08263,0.0826,7,36,48,0,0,0,0.009227,-
A5,ibm_eagle_r3_127q,true,clifford,fixed_c5,fixed_c5,-,-,0.9165,-,0.08353,0.0835,7,42,61,0,0,0,0.009227,-
A5,ibm_eagle_r3_127q,true,clifford,purl,NONE,0,0.9078,0.9182,0.0104,0.08182,0.0818,7,42,55,0,0,0,0.009227,193.1
A6,ibm_eagle_r3_127q,true,false,unbounded,unbounded,-,-,0.7677,-,0.21394,0.7071,1,203,453,0,0,6,0.009227,-
A6,ibm_eagle_r3_127q,true,false,eager_c1,eager_c1,-,-,0.7686,-,0.21316,0.7079,1,265,785,0,0,6,0.009227,-
A6,ibm_eagle_r3_127q,true,false,fixed_c5,fixed_c5,-,-,0.7662,-,0.21534,0.7057,1,209,1261,0,0,6,0.009227,-
A6,ibm_eagle_r3_127q,true,false,purl,NONE,0,0.7589,0.7652,0.0063,0.21626,0.7048,1,325,629,0,0,6,0.009227,203.2
A7,ibm_eagle_r3_127q,true,false,unbounded,unbounded,-,-,0.9598,-,0.03845,0.9169,1,7,9,0,1,2,0.009227,-
A7,ibm_eagle_r3_127q,true,false,eager_c1,eager_c1,-,-,0.9587,-,0.0395,0.9158,2,6,9,0,1,2,0.009227,-
A7,ibm_eagle_r3_127q,true,false,fixed_c5,fixed_c5,-,-,0.959,-,0.03917,0.9162,1,7,12,0,1,2,0.009227,-
A7,ibm_eagle_r3_127q,true,false,purl,NONE,0,0.9614,0.9581,0.0033,0.04004,0.9153,2,7,21,0,1,2,0.009227,197.6
A8,ibm_eagle_r3_127q,true,clifford,unbounded,unbounded,-,-,1.0,-,0.00542,0.5054,1,4,5,0,0,0,0.009227,-
A8,ibm_eagle_r3_127q,true,clifford,eager_c1,eager_c1,-,-,1.0,-,0.0045,0.5045,1,3,6,0,0,0,0.009227,-
A8,ibm_eagle_r3_127q,true,clifford,fixed_c5,fixed_c5,-,-,1.0,-,0.00532,0.5053,1,3,5,0,0,0,0.009227,-
A8,ibm_eagle_r3_127q,true,clifford,purl,refresh,1,0.9988,1.0,0.0012,0.00432,0.5043,1,4,5,0,0,0,0.009227,194.0
A9,ibm_eagle_r3_127q,true,false,unbounded,unbounded,-,-,0.9719,-,0.02815,0.9719,1,7,9,0,-,-,-,-
A9,ibm_eagle_r3_127q,true,false,eager_c1,eager_c1,-,-,0.9738,-,0.02621,0.9738,1,6,7,0,-,-,-,-
A9,ibm_eagle_r3_127q,true,false,fixed_c5,fixed_c5,-,-,0.9733,-,0.02669,0.9733,1,7,8,0,-,-,-,-
A9,ibm_eagle_r3_127q,true,false,purl,NONE,0,-,0.973,-,0.02703,0.973,1,6,9,0,-,-,-,188.7
A10,ibm_eagle_r3_127q,true,false,unbounded,unbounded,-,-,1.0,-,0.21225,0.7122,2,6,6,0,-,-,-,-
A10,ibm_eagle_r3_127q,true,false,eager_c1,eager_c1,-,-,1.0,-,0.21233,0.7123,1,6,6,0,-,-,-,-
A10,ibm_eagle_r3_127q,true,false,fixed_c5,fixed_c5,-,-,1.0,-,0.21227,0.7123,2,6,6,0,-,-,-,-
A10,ibm_eagle_r3_127q,true,false,purl,NONE,0,-,1.0,-,0.21233,0.7123,2,6,6,0,-,-,-,192.0
A1,ibm_heron_r3_156q,true,clifford,unbounded,unbounded,-,-,1.0,-,0.00723,0.5072,7,48,62,0,0,0,0.002628,-
A1,ibm_heron_r3_156q,true,clifford,eager_c1,eager_c1,-,-,0.9928,-,0.0036,0.4964,6,36,51,0,0,0,0.002628,-
A1,ibm_heron_r3_156q,true,clifford,fixed_c5,fixed_c5,-,-,0.9967,-,0.00167,0.4983,7,33,56,0,0,0,0.002628,-
A1,ibm_heron_r3_156q,true,clifford,purl,refresh,1,0.999,0.992,0.007,0.00399,0.496,7,37,55,0,0,0,0.002628,194.6
A2,ibm_heron_r3_156q,true,commuting_gen,unbounded,unbounded,-,-,0.9801,-,0.01991,0.9801,5,29,55,1,0,1,0.002628,-
A2,ibm_heron_r3_156q,true,commuting_gen,eager_c1,eager_c1,-,-,0.9913,-,0.00869,0.9913,6,29,43,1,0,1,0.002628,-
A2,ibm_heron_r3_156q,true,commuting_gen,fixed_c5,fixed_c5,-,-,0.9892,-,0.0108,0.9892,6,30,54,1,0,1,0.002628,-
A2,ibm_heron_r3_156q,true,commuting_gen,purl,refresh,2,0.9958,0.9909,0.0049,0.00912,0.9909,6,35,56,1,0,1,0.002628,195.2
A3,ibm_heron_r3_156q,true,commuting_gen,unbounded,unbounded,-,-,0.9808,-,0.01924,0.9808,6,35,48,1,0,1,0.002628,-
A3,ibm_heron_r3_156q,true,commuting_gen,eager_c1,eager_c1,-,-,0.9926,-,0.00741,0.9926,5,37,45,1,0,1,0.002628,-
A3,ibm_heron_r3_156q,true,commuting_gen,fixed_c5,fixed_c5,-,-,0.9898,-,0.01021,0.9898,5,32,47,1,0,1,0.002628,-
A3,ibm_heron_r3_156q,true,commuting_gen,purl,refresh,2,0.9958,0.992,0.0038,0.00805,0.992,5,38,49,1,0,1,0.002628,195.8
A4,ibm_heron_r3_156q,true,false,unbounded,unbounded,-,-,0.9918,-,0.00584,0.7013,6,36,45,0,0,1,0.002628,-
A4,ibm_heron_r3_156q,true,false,eager_c1,eager_c1,-,-,0.9913,-,0.00612,0.701,6,33,64,0,0,1,0.002628,-
A4,ibm_heron_r3_156q,true,false,fixed_c5,fixed_c5,-,-,0.9881,-,0.00841,0.6987,5,33,54,0,0,1,0.002628,-
A4,ibm_heron_r3_156q,true,false,purl,NONE,0,0.9775,0.9895,0.012,0.00746,0.6997,6,34,52,0,0,1,0.002628,203.5
A5,ibm_heron_r3_156q,true,clifford,unbounded,unbounded,-,-,0.9759,-,0.02414,0.0241,6,38,66,0,0,0,0.002628,-
A5,ibm_heron_r3_156q,true,clifford,eager_c1,eager_c1,-,-,0.9754,-,0.02458,0.0246,6,38,46,0,0,0,0.002628,-
A5,ibm_heron_r3_156q,true,clifford,fixed_c5,fixed_c5,-,-,0.9758,-,0.02417,0.0242,6,45,52,0,0,0,0.002628,-
A5,ibm_heron_r3_156q,true,clifford,purl,NONE,0,0.975,0.975,0.0,0.02495,0.025,6,43,66,0,0,0,0.002628,185.6
A6,ibm_heron_r3_156q,true,false,unbounded,unbounded,-,-,0.8665,-,0.12299,0.7981,1,165,481,0,0,6,0.002628,-
A6,ibm_heron_r3_156q,true,false,eager_c1,eager_c1,-,-,0.8671,-,0.1224,0.7987,1,201,251,0,0,6,0.002628,-
A6,ibm_heron_r3_156q,true,false,fixed_c5,fixed_c5,-,-,0.8689,-,0.12081,0.8003,1,187,619,0,0,6,0.002628,-
A6,ibm_heron_r3_156q,true,false,purl,NONE,0,0.8877,0.8678,0.0199,0.12181,0.7993,1,297,673,0,0,6,0.002628,205.2
A7,ibm_heron_r3_156q,true,false,unbounded,unbounded,-,-,0.9863,-,0.01306,0.9423,1,7,8,0,1,2,0.002628,-
A7,ibm_heron_r3_156q,true,false,eager_c1,eager_c1,-,-,0.9867,-,0.01271,0.9426,1,7,10,0,1,2,0.002628,-
A7,ibm_heron_r3_156q,true,false,fixed_c5,fixed_c5,-,-,0.9861,-,0.01331,0.942,2,8,11,0,1,2,0.002628,-
A7,ibm_heron_r3_156q,true,false,purl,NONE,0,0.9887,0.9857,0.003,0.01365,0.9417,1,7,11,0,1,2,0.002628,203.4
A8,ibm_heron_r3_156q,true,clifford,unbounded,unbounded,-,-,1.0,-,0.00112,0.5011,1,3,4,0,0,0,0.002628,-
A8,ibm_heron_r3_156q,true,clifford,eager_c1,eager_c1,-,-,1.0,-,0.00086,0.5009,1,3,6,0,0,0,0.002628,-
A8,ibm_heron_r3_156q,true,clifford,fixed_c5,fixed_c5,-,-,1.0,-,0.00122,0.5012,1,3,4,0,0,0,0.002628,-
A8,ibm_heron_r3_156q,true,clifford,purl,refresh,1,0.999,1.0,0.001,0.00091,0.5009,1,3,4,0,0,0,0.002628,198.8
A9,ibm_heron_r3_156q,true,false,unbounded,unbounded,-,-,0.9805,-,0.01946,0.9805,2,7,11,0,-,-,-,-
A9,ibm_heron_r3_156q,true,false,eager_c1,eager_c1,-,-,0.9788,-,0.02119,0.9788,2,8,12,0,-,-,-,-
A9,ibm_heron_r3_156q,true,false,fixed_c5,fixed_c5,-,-,0.979,-,0.02098,0.979,1,7,10,0,-,-,-,-
A9,ibm_heron_r3_156q,true,false,purl,NONE,0,-,0.979,-,0.02097,0.979,1,7,14,0,-,-,-,188.7
A10,ibm_heron_r3_156q,true,false,unbounded,unbounded,-,-,1.0,-,0.20832,0.7083,1,6,6,0,-,-,-,-
A10,ibm_heron_r3_156q,true,false,eager_c1,eager_c1,-,-,1.0,-,0.20817,0.7082,1,6,6,0,-,-,-,-
A10,ibm_heron_r3_156q,true,false,fixed_c5,fixed_c5,-,-,1.0,-,0.20832,0.7083,2,6,6,0,-,-,-,-
A10,ibm_heron_r3_156q,true,false,purl,NONE,0,-,1.0,-,0.20826,0.7083,2,6,6,0,-,-,-,189.1
A1,neutral_atom_256q,true,clifford,unbounded,unbounded,-,-,0.9797,-,0.01015,0.4898,6,47,67,0,0,0,0.005098,-
A1,neutral_atom_256q,true,clifford,eager_c1,eager_c1,-,-,0.9794,-,0.01029,0.4897,7,43,61,0,0,0,0.005098,-
A1,neutral_atom_256q,true,clifford,fixed_c5,fixed_c5,-,-,0.9786,-,0.01069,0.4893,6,38,51,0,0,0,0.005098,-
A1,neutral_atom_256q,true,clifford,purl,refresh,1,0.9951,0.9796,0.0155,0.01022,0.4898,6,41,51,0,0,0,0.005098,207.0
A2,neutral_atom_256q,true,commuting_gen,unbounded,unbounded,-,-,0.9615,-,0.03852,0.9615,6,31,47,1,0,1,0.005098,-
A2,neutral_atom_256q,true,commuting_gen,eager_c1,eager_c1,-,-,0.9854,-,0.01456,0.9854,5,35,55,1,0,1,0.005098,-
A2,neutral_atom_256q,true,commuting_gen,fixed_c5,fixed_c5,-,-,0.9802,-,0.01983,0.9802,5,33,50,1,0,1,0.005098,-
A2,neutral_atom_256q,true,commuting_gen,purl,refresh,1,0.9937,0.9862,0.0075,0.01376,0.9862,6,38,49,1,0,1,0.005098,201.0
A3,neutral_atom_256q,true,commuting_gen,unbounded,unbounded,-,-,0.9619,-,0.03806,0.9619,5,27,37,1,0,1,0.005098,-
A3,neutral_atom_256q,true,commuting_gen,eager_c1,eager_c1,-,-,0.9858,-,0.01422,0.9858,5,34,50,1,0,1,0.005098,-
A3,neutral_atom_256q,true,commuting_gen,fixed_c5,fixed_c5,-,-,0.9807,-,0.01926,0.9807,5,28,42,1,0,1,0.005098,-
A3,neutral_atom_256q,true,commuting_gen,purl,refresh,1,0.9937,0.9859,0.0078,0.01408,0.9859,5,37,49,1,0,1,0.005098,204.9
A4,neutral_atom_256q,true,false,unbounded,unbounded,-,-,0.9298,-,0.04966,0.6575,5,35,44,0,0,1,0.005098,-
A4,neutral_atom_256q,true,false,eager_c1,eager_c1,-,-,0.927,-,0.0516,0.6555,6,32,50,0,0,1,0.005098,-
A4,neutral_atom_256q,true,false,fixed_c5,fixed_c5,-,-,0.9274,-,0.05141,0.6557,6,29,43,0,0,1,0.005098,-
A4,neutral_atom_256q,true,false,purl,NONE,0,0.957,0.9289,0.0281,0.05037,0.6568,6,30,46,0,0,1,0.005098,208.9
A5,neutral_atom_256q,true,clifford,unbounded,unbounded,-,-,0.9992,-,0.00077,-0.0008,6,41,62,0,0,0,0.005098,-
A5,neutral_atom_256q,true,clifford,eager_c1,eager_c1,-,-,0.9992,-,0.00078,-0.0008,6,38,67,0,0,0,0.005098,-
A5,neutral_atom_256q,true,clifford,fixed_c5,fixed_c5,-,-,0.9991,-,0.00089,-0.0009,6,39,65,0,0,0,0.005098,-
A5,neutral_atom_256q,true,clifford,purl,NONE,0,0.9998,0.9994,0.0004,0.00062,-0.0006,7,37,49,0,0,0,0.005098,193.3
A6,neutral_atom_256q,true,false,unbounded,unbounded,-,-,0.6856,-,0.28957,0.6315,1,191,599,0,0,6,0.005098,-
A6,neutral_atom_256q,true,false,eager_c1,eager_c1,-,-,0.6847,-,0.29045,0.6306,1,243,553,0,0,6,0.005098,-
A6,neutral_atom_256q,true,false,fixed_c5,fixed_c5,-,-,0.7235,-,0.25472,0.6663,1,201,475,0,0,6,0.005098,-
A6,neutral_atom_256q,true,false,purl,migrate,10,0.8594,0.6983,0.1611,0.2779,0.6432,1,287,1083,0,0,6,0.005098,208.1
A7,neutral_atom_256q,true,false,unbounded,unbounded,-,-,0.966,-,0.03244,0.9229,2,7,8,0,1,2,0.005098,-
A7,neutral_atom_256q,true,false,eager_c1,eager_c1,-,-,0.9671,-,0.03146,0.9239,2,7,11,0,1,2,0.005098,-
A7,neutral_atom_256q,true,false,fixed_c5,fixed_c5,-,-,0.9665,-,0.03203,0.9233,2,7,12,0,1,2,0.005098,-
A7,neutral_atom_256q,true,false,purl,NONE,0,0.9769,0.9653,0.0116,0.03311,0.9222,2,7,10,0,1,2,0.005098,193.5
A8,neutral_atom_256q,true,clifford,unbounded,unbounded,-,-,0.995,-,0.00249,0.4975,1,4,5,0,0,0,0.005098,-
A8,neutral_atom_256q,true,clifford,eager_c1,eager_c1,-,-,0.9952,-,0.00241,0.4976,1,3,5,0,0,0,0.005098,-
A8,neutral_atom_256q,true,clifford,fixed_c5,fixed_c5,-,-,0.9949,-,0.00258,0.4974,1,3,4,0,0,0,0.005098,-
A8,neutral_atom_256q,true,clifford,purl,refresh,1,0.9951,0.995,0.0001,0.0025,0.4975,1,4,5,0,0,0,0.005098,197.6
A9,neutral_atom_256q,true,false,unbounded,unbounded,-,-,0.9792,-,0.02082,0.9792,2,7,10,0,-,-,-,-
A9,neutral_atom_256q,true,false,eager_c1,eager_c1,-,-,0.9786,-,0.02144,0.9786,2,7,12,0,-,-,-,-
A9,neutral_atom_256q,true,false,fixed_c5,fixed_c5,-,-,0.9793,-,0.0207,0.9793,2,7,10,0,-,-,-,-
A9,neutral_atom_256q,true,false,purl,NONE,0,-,0.9787,-,0.02131,0.9787,2,7,8,0,-,-,-,680.3
A10,neutral_atom_256q,true,false,unbounded,unbounded,-,-,1.0,-,0.20495,0.705,1,6,6,0,-,-,-,-
A10,neutral_atom_256q,true,false,eager_c1,eager_c1,-,-,1.0,-,0.20504,0.705,1,6,6,0,-,-,-,-
A10,neutral_atom_256q,true,false,fixed_c5,fixed_c5,-,-,1.0,-,0.20517,0.7052,2,6,6,0,-,-,-,-
A10,neutral_atom_256q,true,false,purl,NONE,0,-,1.0,-,0.20518,0.7052,2,6,6,0,-,-,-,188.5
```

## suite_a_noise_scaling.csv

```
bench_id,backend,lam,rmse_unbounded,rmse_eager_c1,rmse_fixed_c5,rmse_purl
A1,ibm_heron_r3_156q,0.0,0.0,0.0,0.0,0.0
A1,ibm_heron_r3_156q,0.25,0.00207,0.00109,0.00034,0.00085
A1,ibm_heron_r3_156q,0.5,0.00383,0.00184,0.00067,0.00197
A1,ibm_heron_r3_156q,1.0,0.00733,0.00384,0.00136,0.00383
A1,ibm_heron_r3_156q,2.0,0.01278,0.00796,0.00277,0.00792
A1,ibm_heron_r3_156q,4.0,0.01757,0.01549,0.00617,0.01535
A2,ibm_heron_r3_156q,0.0,0.0,0.0,0.0,0.0
A2,ibm_heron_r3_156q,0.25,0.00532,0.00205,0.00249,0.00219
A2,ibm_heron_r3_156q,0.5,0.01036,0.00435,0.00597,0.00448
A2,ibm_heron_r3_156q,1.0,0.0198,0.00808,0.01118,0.00839
A2,ibm_heron_r3_156q,2.0,0.03537,0.01441,0.02056,0.01642
A2,ibm_heron_r3_156q,4.0,0.05915,0.0239,0.03574,0.02682
A3,ibm_heron_r3_156q,0.0,0.0,0.0,0.0,0.0
A3,ibm_heron_r3_156q,0.25,0.00487,0.00251,0.00314,0.00237
A3,ibm_heron_r3_156q,0.5,0.00958,0.00472,0.00554,0.00415
A3,ibm_heron_r3_156q,1.0,0.01927,0.00856,0.01066,0.00804
A3,ibm_heron_r3_156q,2.0,0.03446,0.01369,0.01987,0.01597
A3,ibm_heron_r3_156q,4.0,0.05603,0.02344,0.03456,0.02615
A4,ibm_heron_r3_156q,0.0,0.00197,0.0004,0.00157,0.00118
A4,ibm_heron_r3_156q,0.25,0.00041,0.00156,0.00114,0.00284
A4,ibm_heron_r3_156q,0.5,0.00262,0.00508,0.00493,0.0033
A4,ibm_heron_r3_156q,1.0,0.00608,0.00581,0.00738,0.00752
A4,ibm_heron_r3_156q,2.0,0.01057,0.00986,0.0116,0.01205
A4,ibm_heron_r3_156q,4.0,0.0208,0.02067,0.02118,0.02232
A5,ibm_heron_r3_156q,0.0,0.0,0.0,0.0,0.0
A5,ibm_heron_r3_156q,0.25,0.00655,0.00647,0.00675,0.00683
A5,ibm_heron_r3_156q,0.5,0.0126,0.01315,0.01325,0.01312
A5,ibm_heron_r3_156q,1.0,0.02423,0.02488,0.0243,0.02479
A5,ibm_heron_r3_156q,2.0,0.04405,0.04314,0.04438,0.0432
A5,ibm_heron_r3_156q,4.0,0.07429,0.07266,0.07252,0.07202
A6,ibm_heron_r3_156q,0.0,0.0,0.0,0.0,0.0
A6,ibm_heron_r3_156q,0.25,0.04609,0.04521,0.04462,0.04574
A6,ibm_heron_r3_156q,0.5,0.07793,0.07724,0.07712,0.0769
A6,ibm_heron_r3_156q,1.0,0.12356,0.12478,0.12292,0.12129
A6,ibm_heron_r3_156q,2.0,0.18708,0.18345,0.18619,0.18668
A6,ibm_heron_r3_156q,4.0,0.26933,0.26872,0.26986,0.27122
A7,ibm_heron_r3_156q,0.0,0.0,0.0,0.0,0.0
A7,ibm_heron_r3_156q,0.25,0.00331,0.00357,0.00339,0.00333
A7,ibm_heron_r3_156q,0.5,0.00642,0.0072,0.00672,0.00674
A7,ibm_heron_r3_156q,1.0,0.01379,0.01306,0.01283,0.0134
A7,ibm_heron_r3_156q,2.0,0.02584,0.02517,0.0265,0.02532
A7,ibm_heron_r3_156q,4.0,0.05074,0.05085,0.05133,0.05072
A8,ibm_heron_r3_156q,0.0,0.0,0.0,0.0,0.0
A8,ibm_heron_r3_156q,0.25,0.00029,0.00023,0.00029,0.00016
A8,ibm_heron_r3_156q,0.5,0.00055,0.00046,0.00058,0.00039
A8,ibm_heron_r3_156q,1.0,0.00107,0.00094,0.0011,0.00099
A8,ibm_heron_r3_156q,2.0,0.00224,0.0017,0.00239,0.00169
A8,ibm_heron_r3_156q,4.0,0.00516,0.0034,0.00483,0.00348
A9,ibm_heron_r3_156q,0.0,0.0,0.0,0.0,0.0
A9,ibm_heron_r3_156q,0.25,0.00477,0.0051,0.00525,0.00549
A9,ibm_heron_r3_156q,0.5,0.011,0.01008,0.00998,0.00987
A9,ibm_heron_r3_156q,1.0,0.02047,0.02091,0.02057,0.02102
A9,ibm_heron_r3_156q,2.0,0.0412,0.04105,0.04287,0.04232
A9,ibm_heron_r3_156q,4.0,0.08165,0.08398,0.08364,0.08214
A10,ibm_heron_r3_156q,0.0,0.20711,0.20711,0.20711,0.20711
A10,ibm_heron_r3_156q,0.25,0.2074,0.2074,0.20734,0.20744
A10,ibm_heron_r3_156q,0.5,0.20765,0.20771,0.20773,0.20771
A10,ibm_heron_r3_156q,1.0,0.20828,0.20833,0.20839,0.20835
A10,ibm_heron_r3_156q,2.0,0.20945,0.20951,0.20966,0.20949
A10,ibm_heron_r3_156q,4.0,0.21176,0.21182,0.21196,0.21165
```

## suite_a_period_sweep.csv

```
bench_id,backend,C,f_pred,rmse_pred,f_sim,rmse_sim,C_star
A2,ibm_heron_r3_156q,1,0.99706,0.03556,0.99576,0.00848,2
A2,ibm_heron_r3_156q,2,0.99577,0.03053,0.99559,0.00882,2
A2,ibm_heron_r3_156q,3,0.99455,0.03196,0.99503,0.00994,2
A2,ibm_heron_r3_156q,4,0.99339,0.03487,0.99479,0.01042,2
A2,ibm_heron_r3_156q,5,0.99228,0.03828,0.99462,0.01076,2
A2,ibm_heron_r3_156q,6,0.99124,0.04186,0.99425,0.0115,2
A2,ibm_heron_r3_156q,8,0.98931,0.04897,0.99377,0.01247,2
A2,ibm_heron_r3_156q,10,0.9876,0.05565,0.99272,0.01456,2
A2,ibm_heron_r3_156q,12,0.98609,0.06173,0.99235,0.01531,2
A2,ibm_heron_r3_156q,16,0.98361,0.07198,0.99237,0.01527,2
A2,ibm_heron_r3_156q,20,0.98176,0.07983,0.99129,0.01742,2
A3,ibm_heron_r3_156q,1,0.99706,0.03482,0.99602,0.00797,2
A3,ibm_heron_r3_156q,2,0.99578,0.03028,0.99577,0.00847,2
A3,ibm_heron_r3_156q,3,0.99456,0.03189,0.99538,0.00923,2
A3,ibm_heron_r3_156q,4,0.99341,0.03489,0.99486,0.01029,2
A3,ibm_heron_r3_156q,5,0.99231,0.03835,0.99469,0.01061,2
A3,ibm_heron_r3_156q,6,0.99128,0.04196,0.99405,0.01191,2
A3,ibm_heron_r3_156q,8,0.98939,0.04906,0.99371,0.01258,2
A3,ibm_heron_r3_156q,10,0.98772,0.05569,0.99331,0.01338,2
A3,ibm_heron_r3_156q,12,0.98625,0.06167,0.99238,0.01523,2
A3,ibm_heron_r3_156q,16,0.98388,0.07163,0.99185,0.0163,2
A3,ibm_heron_r3_156q,20,0.98213,0.07913,0.99139,0.01722,2
```

## suite_a_leakage_heating_ablation.csv

```
bench_id,knob,value,reset,decision,rmse_unbounded,rmse_purl,migrate_gain
A7,p_leak,0.0,multilevel,NONE,0.00828,0.00828,0.0
A7,p_leak,0.0001,multilevel,NONE,0.00874,0.00874,0.0
A7,p_leak,0.0005,multilevel,NONE,0.01115,0.01115,0.0
A7,p_leak,0.001,multilevel,NONE,0.0142,0.0142,0.0
A7,p_leak,0.003,multilevel,NONE,0.02629,0.02629,0.0
A7,p_leak,0.005,multilevel,migrate,0.03862,0.03996,-0.00134
A6,heating_eta,0.0,multilevel,NONE,0.15395,0.15395,0.0
A6,heating_eta,0.0001,multilevel,NONE,0.19882,0.19882,0.0
A6,heating_eta,0.001,multilevel,migrate,0.3075,0.28592,0.02158
A7,p_leak,0.001,binary,NONE,0.01428,0.01428,0.0
A7,p_leak,0.005,binary,migrate,0.03872,0.04033,-0.00162
```

## suite_b_compiler_scalability.csv

```
family_id,N,backend,num_loops,refresh_chosen,migrate_chosen,none_chosen,partner_contention_fallbacks,t_classify_ms,t_cert_slice_ms,t_cert_global_ms,t_costmodel_ms,t_total_pass_ms,peak_rss_mb,errors
B1,64,ibm_heavy_hex_512q,16,15,0,1,0,0.0748,0.0258,0.0238,5.088,52.221,82.5,0
B1,256,ibm_heavy_hex_512q,64,63,0,1,0,0.3319,0.1402,0.7441,21.1953,210.862,83.9,0
B1,512,ibm_heavy_hex_512q,128,127,0,1,0,0.5054,0.2793,5.1866,38.1953,388.721,84.4,0
B2,64,ibm_heavy_hex_512q,1,1,0,0,0,0.0322,0.0093,0.0078,0.297,4.522,82.3,0
B2,256,ibm_heavy_hex_512q,1,1,0,0,0,0.0361,0.008,0.1067,0.2789,4.127,81.6,0
B2,512,ibm_heavy_hex_512q,1,1,0,0,0,0.0531,0.009,0.3963,0.3325,4.578,82.3,0
B3,64,ibm_heavy_hex_512q,8,7,0,1,0,0.032,0.0142,0.0158,2.2673,25.021,82.6,0
B3,256,ibm_heavy_hex_512q,32,31,0,1,0,0.2237,0.0637,0.4003,10.4752,99.988,83.5,0
B3,512,ibm_heavy_hex_512q,64,63,0,1,0,0.232,0.119,2.9332,19.3147,196.309,83.5,0
B4,64,ibm_heavy_hex_512q,8,0,0,8,0,0.0579,0.011,0.0162,1.2236,25.491,82.5,0
B4,256,ibm_heavy_hex_512q,32,0,0,32,0,0.2116,0.0266,0.3999,21.3307,115.249,82.9,0
B4,512,ibm_heavy_hex_512q,64,0,0,64,0,0.2693,0.0628,3.0272,9.5513,193.87,82.9,0
B5,64,ibm_heavy_hex_512q,8,0,1,7,7,0.0411,0.0111,0.0173,1.5309,26.84,82.3,0
B5,256,ibm_heavy_hex_512q,32,0,1,31,31,0.1931,0.0247,0.446,4.7753,91.995,83.0,0
B5,512,ibm_heavy_hex_512q,64,0,1,63,63,0.3833,0.06,2.9227,10.3983,197.992,82.9,0
B6,64,ibm_heavy_hex_512q,9,2,0,7,0,0.0353,0.0056,0.0103,0.8675,24.332,83.3,0
B6,256,ibm_heavy_hex_512q,33,8,0,25,0,0.1305,0.0225,0.2349,3.5027,89.39,83.1,0
B6,512,ibm_heavy_hex_512q,65,16,0,49,0,0.2349,0.0418,1.4487,8.7168,189.045,83.7,0
B1,64,neutral_atom_512q,16,15,0,1,0,0.0556,0.026,0.026,5.3307,57.525,82.5,0
B1,256,neutral_atom_512q,64,63,0,1,0,0.2391,0.1167,0.7218,21.0574,227.988,83.4,0
B1,512,neutral_atom_512q,128,127,0,1,0,0.502,0.2284,5.0113,40.3671,451.138,84.9,0
B2,64,neutral_atom_512q,1,1,0,0,0,0.0137,0.0081,0.0079,0.367,5.529,82.0,0
B2,256,neutral_atom_512q,1,1,0,0,0,0.0408,0.0086,0.0944,0.3204,5.762,82.5,0
B2,512,neutral_atom_512q,1,1,0,0,0,0.006,0.0071,0.4314,0.2778,4.416,82.0,0
B3,64,neutral_atom_512q,8,7,0,1,0,0.0384,0.0155,0.0152,2.3261,25.864,82.4,0
B3,256,neutral_atom_512q,32,31,0,1,0,0.144,0.0562,0.399,9.0762,99.076,82.8,0
B3,512,neutral_atom_512q,64,63,0,1,0,0.25,0.1033,2.5891,19.2086,203.274,83.4,0
B4,64,neutral_atom_512q,8,0,0,8,0,0.055,0.0113,0.0164,1.1254,24.716,83.3,0
B4,256,neutral_atom_512q,32,0,0,32,0,0.1481,0.0279,0.3971,4.7245,100.145,83.0,0
B4,512,neutral_atom_512q,64,0,0,64,0,0.2555,0.0422,2.8236,9.2142,192.935,83.3,0
B5,64,neutral_atom_512q,8,0,1,7,7,0.0568,0.0112,0.0151,1.0938,25.207,83.0,0
B5,256,neutral_atom_512q,32,0,1,31,31,0.1979,0.0288,0.417,5.2723,100.955,83.0,0
B5,512,neutral_atom_512q,64,0,1,63,63,0.2948,0.0508,2.8539,9.1833,199.303,83.1,0
B6,64,neutral_atom_512q,9,2,0,7,0,0.0693,0.0077,0.0103,0.9815,28.367,82.9,0
B6,256,neutral_atom_512q,33,8,0,25,0,0.1557,0.0237,0.2462,3.4732,98.2,82.8,0
B6,512,neutral_atom_512q,65,16,0,49,0,0.2394,0.0482,1.6082,8.1205,204.614,83.1,0
B1,64,ibm_eagle_r3_127q,16,15,0,1,0,0.0579,0.0223,0.0236,4.8865,16.836,77.8,0
B1,256,ibm_eagle_r3_127q,64,63,0,1,0,0.176,0.0786,0.7024,18.6048,61.083,78.3,0
B1,512,ibm_eagle_r3_127q,128,127,0,1,0,0.3466,0.1545,5.0101,39.5864,128.912,79.4,0
B2,64,ibm_eagle_r3_127q,1,1,0,0,0,0.0077,0.0079,0.0071,0.2793,1.478,77.0,0
B2,256,ibm_eagle_r3_127q,1,1,0,0,0,0.0135,0.0073,0.0972,0.278,1.426,77.0,0
B2,512,ibm_eagle_r3_127q,1,1,0,0,0,0.0164,0.0066,0.4039,0.2782,1.285,77.5,0
B3,64,ibm_eagle_r3_127q,8,7,0,1,0,0.0297,0.0113,0.0144,2.2743,8.186,77.8,0
B3,256,ibm_eagle_r3_127q,32,31,0,1,0,0.0867,0.0524,0.4005,9.2075,30.072,78.5,0
B3,512,ibm_eagle_r3_127q,64,63,0,1,0,0.1703,0.0906,2.7018,20.3309,67.624,78.4,0
B4,64,ibm_eagle_r3_127q,8,0,0,8,0,0.0308,0.0082,0.0147,1.625,7.609,77.5,0
B4,256,ibm_eagle_r3_127q,32,0,0,32,0,0.0971,0.0188,0.3971,4.5932,25.764,77.9,0
B4,512,ibm_eagle_r3_127q,64,0,0,64,0,0.1801,0.0359,2.7967,9.2674,51.911,78.0,0
B5,64,ibm_eagle_r3_127q,8,0,0,8,0,0.0299,0.0071,0.0141,1.1315,6.456,78.0,0
B5,256,ibm_eagle_r3_127q,32,0,0,32,0,0.1154,0.0193,0.3826,5.0278,26.131,78.2,0
B5,512,ibm_eagle_r3_127q,64,0,0,64,0,0.1742,0.0362,2.6793,9.8643,53.46,78.1,0
B6,64,ibm_eagle_r3_127q,9,2,0,7,0,0.022,0.0044,0.0102,0.8598,6.52,77.6,0
B6,256,ibm_eagle_r3_127q,33,8,0,25,0,0.0915,0.0163,0.229,3.4472,27.287,78.7,0
B6,512,ibm_eagle_r3_127q,65,16,0,49,0,0.1641,0.0316,1.6021,7.2455,47.411,79.0,0
```

## suite_b_spectator_adaptation.csv

```
N,M_spec,backend,p,chosen_C_purl,rmse_unbounded,rmse_eager_c1,rmse_fixed_c5,rmse_purl
8,6,heron_twin,0.1,12,0.02222,0.02639,0.025,0.025
16,14,heron_twin,0.1,18,0.01607,0.01905,0.01488,0.01488
32,30,heron_twin,0.1,29,0.01917,0.02139,0.02028,0.01917
64,62,heron_twin,0.1,50,0.02258,0.02298,0.02392,0.02272
128,126,heron_twin,0.1,0,0.02619,0.03056,0.02685,0.02619
```

## suite_b_large_fidelity_depth.csv

```
family_id,N,backend,arm,stabilizer_expval_rmse,p50_coherent_depth_us,p99_coherent_depth_us,max_coherent_depth_us,wall_sim_time_s
B1,256,heron_twin,unbounded,0.01333,7.7,53.9,66.0,0.34
B1,256,heron_twin,purl,0.0,1.1,1.1,1.1,0.46
B1,512,heron_twin,unbounded,0.0,7.7,53.9,66.0,0.64
B1,512,heron_twin,purl,0.0,1.1,1.1,1.1,0.95
B3,256,heron_twin,unbounded,0.01667,6.6,42.9,52.8,0.26
B3,256,heron_twin,purl,0.0,1.1,1.1,1.1,0.27
B3,512,heron_twin,unbounded,0.02333,6.6,42.9,52.8,0.49
B3,512,heron_twin,purl,0.0,1.1,1.1,1.1,0.51
B5,256,heron_twin,unbounded,0.01667,12.1,77.0,95.7,0.47
B5,256,heron_twin,purl,0.0,1.1,1.1,1.1,0.63
B5,512,heron_twin,unbounded,0.00333,12.1,77.0,95.7,0.86
B5,512,heron_twin,purl,0.0,1.1,1.1,1.1,1.29
```
