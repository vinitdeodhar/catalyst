# PURL-EVAL-V2 Results

## Suites run

**Suite A** (small-scale exact-physics, 4-12 qubits), benchmarks A1-A9:
A1 rus_ps_entangle, A2 ipe_hamiltonian, A3 rodeo_eigen_scan, A4 ipe_project_sup,
A5 bell_repeater_s1, A6 qwalk_hit, A7 rus_thin_tail, A8 restart_ghz,
A9 rus_static_cap.
Arms: Unbounded, Purl.

**Suite B** (large-scale compiler + Clifford-twin, 64-512 qubits), families B1-B5 at
N in {64, 128, 256, 512}:
B1 banked_rus_factory, B2 spectator_coupled_rus, B3 distributed_ipe_tiles,
B4 heralded_repeater_spine, B5 heterogeneous_mix.

## Hardware

Calibration profiles (mlir/purl/calibrations/): ibm_eagle_r3_127q, ibm_heron_r3_156q,
neutral_atom_256q, neutral_atom_512q, ibm_heavy_hex_512q. Noise is applied by the qutrit
trajectory simulator (Suite A, exact) and the stim Clifford-twin executor (Suite B).

- Suite A main_table: ibm_eagle_r3_127q, ibm_heron_r3_156q, neutral_atom_256q (all three)
- Suite A noise_scaling / period_sweep: ibm_heron_r3_156q
- Suite A leakage_heating_ablation: neutral_atom_256q (A6 qwalk; memoryless p_leak sweep
  stays NONE, reset-clearable heating_eta sweep fires migrate, binary-reset ablation)
- Suite B compiler_scalability: ibm_heavy_hex_512q, neutral_atom_512q, ibm_eagle_r3_127q
- Suite B spectator_adaptation / large_fidelity_depth: ibm_heron_r3_156q Clifford twin
  (heron_twin)

## suite_a_main_table.csv

```
bench_id,backend,s1,s2,arm,chosen_mode,chosen_C,f_pred,f_sim,abs_delta_f,rmse_sim,mean,p50_depth,p99_depth,max_depth,spec_q,gates_1q_iter,gates_2q_iter,p_nominal,pass_time_ms
A1,ibm_eagle_r3_127q,true,clifford,unbounded,unbounded,-,-,1.0,-,0.03392,0.5339,6,36,60,0,0,0,0.009227,-
A1,ibm_eagle_r3_127q,true,clifford,purl,refresh,1,0.9988,0.9945,0.0043,0.00279,0.4972,7,40,63,0,0,0,0.009227,268.3
A2,ibm_eagle_r3_127q,true,commuting_gen,unbounded,unbounded,-,-,0.9381,-,0.06191,0.9381,6,37,51,1,0,1,0.009227,-
A2,ibm_eagle_r3_127q,true,commuting_gen,purl,refresh,2,0.9855,0.9813,0.0042,0.01873,0.9813,6,34,46,1,0,1,0.009227,198.4
A3,ibm_eagle_r3_127q,true,commuting_gen,unbounded,unbounded,-,-,0.9418,-,0.0582,0.9418,5,27,30,1,0,1,0.009227,-
A3,ibm_eagle_r3_127q,true,commuting_gen,purl,refresh,2,0.9855,0.9812,0.0043,0.01887,0.9812,5,37,52,1,0,1,0.009227,205.6
A4,ibm_eagle_r3_127q,true,false,unbounded,unbounded,-,-,0.9854,-,0.01038,0.6968,5,38,43,0,0,1,0.009227,-
A4,ibm_eagle_r3_127q,true,false,purl,NONE,0,0.9241,0.9829,0.0588,0.01208,0.695,5,33,56,0,0,1,0.009227,202.0
A5,ibm_eagle_r3_127q,true,clifford,unbounded,unbounded,-,-,0.9172,-,0.08276,0.0828,6,36,54,0,0,0,0.009227,-
A5,ibm_eagle_r3_127q,true,clifford,purl,NONE,0,0.9078,0.9182,0.0104,0.08182,0.0818,7,42,55,0,0,0,0.009227,193.1
A6,ibm_eagle_r3_127q,true,false,unbounded,unbounded,-,-,0.7677,-,0.21394,0.7071,1,203,453,0,0,6,0.009227,-
A6,ibm_eagle_r3_127q,true,false,purl,NONE,0,0.7589,0.7652,0.0063,0.21626,0.7048,1,325,629,0,0,6,0.009227,203.2
A7,ibm_eagle_r3_127q,true,clifford,unbounded,unbounded,-,-,1.0,-,0.00542,0.5054,1,4,5,0,0,0,0.009227,-
A7,ibm_eagle_r3_127q,true,clifford,purl,refresh,1,0.9988,1.0,0.0012,0.00432,0.5043,1,4,5,0,0,0,0.009227,194.0
A8,ibm_eagle_r3_127q,true,false,unbounded,unbounded,-,-,0.9719,-,0.02815,0.9719,1,7,9,0,-,-,-,-
A8,ibm_eagle_r3_127q,true,false,purl,NONE,0,-,0.973,-,0.02703,0.973,1,6,9,0,-,-,-,188.7
A9,ibm_eagle_r3_127q,true,false,unbounded,unbounded,-,-,1.0,-,0.21225,0.7122,2,6,6,0,-,-,-,-
A9,ibm_eagle_r3_127q,true,false,purl,NONE,0,-,1.0,-,0.21233,0.7123,2,6,6,0,-,-,-,192.0
A1,ibm_heron_r3_156q,true,clifford,unbounded,unbounded,-,-,1.0,-,0.00723,0.5072,7,48,62,0,0,0,0.002628,-
A1,ibm_heron_r3_156q,true,clifford,purl,refresh,1,0.999,0.992,0.007,0.00399,0.496,7,37,55,0,0,0,0.002628,194.6
A2,ibm_heron_r3_156q,true,commuting_gen,unbounded,unbounded,-,-,0.9801,-,0.01991,0.9801,5,29,55,1,0,1,0.002628,-
A2,ibm_heron_r3_156q,true,commuting_gen,purl,refresh,2,0.9958,0.9909,0.0049,0.00912,0.9909,6,35,56,1,0,1,0.002628,195.2
A3,ibm_heron_r3_156q,true,commuting_gen,unbounded,unbounded,-,-,0.9808,-,0.01924,0.9808,6,35,48,1,0,1,0.002628,-
A3,ibm_heron_r3_156q,true,commuting_gen,purl,refresh,2,0.9958,0.992,0.0038,0.00805,0.992,5,38,49,1,0,1,0.002628,195.8
A4,ibm_heron_r3_156q,true,false,unbounded,unbounded,-,-,0.9918,-,0.00584,0.7013,6,36,45,0,0,1,0.002628,-
A4,ibm_heron_r3_156q,true,false,purl,NONE,0,0.9775,0.9895,0.012,0.00746,0.6997,6,34,52,0,0,1,0.002628,203.5
A5,ibm_heron_r3_156q,true,clifford,unbounded,unbounded,-,-,0.9759,-,0.02414,0.0241,6,38,66,0,0,0,0.002628,-
A5,ibm_heron_r3_156q,true,clifford,purl,NONE,0,0.975,0.975,0.0,0.02495,0.025,6,43,66,0,0,0,0.002628,185.6
A6,ibm_heron_r3_156q,true,false,unbounded,unbounded,-,-,0.8665,-,0.12299,0.7981,1,165,481,0,0,6,0.002628,-
A6,ibm_heron_r3_156q,true,false,purl,NONE,0,0.8877,0.8678,0.0199,0.12181,0.7993,1,297,673,0,0,6,0.002628,205.2
A7,ibm_heron_r3_156q,true,clifford,unbounded,unbounded,-,-,1.0,-,0.00112,0.5011,1,3,4,0,0,0,0.002628,-
A7,ibm_heron_r3_156q,true,clifford,purl,refresh,1,0.999,1.0,0.001,0.00091,0.5009,1,3,4,0,0,0,0.002628,198.8
A8,ibm_heron_r3_156q,true,false,unbounded,unbounded,-,-,0.9805,-,0.01946,0.9805,2,7,11,0,-,-,-,-
A8,ibm_heron_r3_156q,true,false,purl,NONE,0,-,0.979,-,0.02097,0.979,1,7,14,0,-,-,-,188.7
A9,ibm_heron_r3_156q,true,false,unbounded,unbounded,-,-,1.0,-,0.20832,0.7083,1,6,6,0,-,-,-,-
A9,ibm_heron_r3_156q,true,false,purl,NONE,0,-,1.0,-,0.20826,0.7083,2,6,6,0,-,-,-,189.1
A1,neutral_atom_256q,true,clifford,unbounded,unbounded,-,-,0.9797,-,0.01015,0.4898,6,47,67,0,0,0,0.005098,-
A1,neutral_atom_256q,true,clifford,purl,refresh,1,0.9951,0.9796,0.0155,0.01022,0.4898,6,41,51,0,0,0,0.005098,207.0
A2,neutral_atom_256q,true,commuting_gen,unbounded,unbounded,-,-,0.9615,-,0.03852,0.9615,6,31,47,1,0,1,0.005098,-
A2,neutral_atom_256q,true,commuting_gen,purl,refresh,1,0.9937,0.9862,0.0075,0.01376,0.9862,6,38,49,1,0,1,0.005098,201.0
A3,neutral_atom_256q,true,commuting_gen,unbounded,unbounded,-,-,0.9619,-,0.03806,0.9619,5,27,37,1,0,1,0.005098,-
A3,neutral_atom_256q,true,commuting_gen,purl,refresh,1,0.9937,0.9859,0.0078,0.01408,0.9859,5,37,49,1,0,1,0.005098,204.9
A4,neutral_atom_256q,true,false,unbounded,unbounded,-,-,0.9298,-,0.04966,0.6575,5,35,44,0,0,1,0.005098,-
A4,neutral_atom_256q,true,false,purl,NONE,0,0.957,0.9289,0.0281,0.05037,0.6568,6,30,46,0,0,1,0.005098,208.9
A5,neutral_atom_256q,true,clifford,unbounded,unbounded,-,-,0.9992,-,0.00077,-0.0008,6,41,62,0,0,0,0.005098,-
A5,neutral_atom_256q,true,clifford,purl,NONE,0,0.9998,0.9994,0.0004,0.00062,-0.0006,7,37,49,0,0,0,0.005098,193.3
A6,neutral_atom_256q,true,false,unbounded,unbounded,-,-,0.6856,-,0.28957,0.6315,1,191,599,0,0,6,0.005098,-
A6,neutral_atom_256q,true,false,purl,migrate,10,0.8594,0.6983,0.1611,0.2779,0.6432,1,287,1083,0,0,6,0.005098,208.1
A7,neutral_atom_256q,true,clifford,unbounded,unbounded,-,-,0.995,-,0.00249,0.4975,1,4,5,0,0,0,0.005098,-
A7,neutral_atom_256q,true,clifford,purl,refresh,1,0.9951,0.995,0.0001,0.0025,0.4975,1,4,5,0,0,0,0.005098,197.6
A8,neutral_atom_256q,true,false,unbounded,unbounded,-,-,0.9792,-,0.02082,0.9792,2,7,10,0,-,-,-,-
A8,neutral_atom_256q,true,false,purl,NONE,0,-,0.9787,-,0.02131,0.9787,2,7,8,0,-,-,-,680.3
A9,neutral_atom_256q,true,false,unbounded,unbounded,-,-,1.0,-,0.20495,0.705,1,6,6,0,-,-,-,-
A9,neutral_atom_256q,true,false,purl,NONE,0,-,1.0,-,0.20518,0.7052,2,6,6,0,-,-,-,188.5
```

## suite_a_noise_scaling.csv

```
bench_id,backend,lam,rmse_unbounded,rmse_purl
A1,ibm_heron_r3_156q,0.0,0.0,0.0
A1,ibm_heron_r3_156q,0.25,0.00207,0.00085
A1,ibm_heron_r3_156q,0.5,0.00383,0.00197
A1,ibm_heron_r3_156q,1.0,0.00733,0.00383
A1,ibm_heron_r3_156q,2.0,0.01278,0.00792
A1,ibm_heron_r3_156q,4.0,0.01757,0.01535
A2,ibm_heron_r3_156q,0.0,0.0,0.0
A2,ibm_heron_r3_156q,0.25,0.00532,0.00219
A2,ibm_heron_r3_156q,0.5,0.01036,0.00448
A2,ibm_heron_r3_156q,1.0,0.0198,0.00839
A2,ibm_heron_r3_156q,2.0,0.03537,0.01642
A2,ibm_heron_r3_156q,4.0,0.05915,0.02682
A3,ibm_heron_r3_156q,0.0,0.0,0.0
A3,ibm_heron_r3_156q,0.25,0.00487,0.00237
A3,ibm_heron_r3_156q,0.5,0.00958,0.00415
A3,ibm_heron_r3_156q,1.0,0.01927,0.00804
A3,ibm_heron_r3_156q,2.0,0.03446,0.01597
A3,ibm_heron_r3_156q,4.0,0.05603,0.02615
A4,ibm_heron_r3_156q,0.0,0.00197,0.00118
A4,ibm_heron_r3_156q,0.25,0.00041,0.00284
A4,ibm_heron_r3_156q,0.5,0.00262,0.0033
A4,ibm_heron_r3_156q,1.0,0.00608,0.00752
A4,ibm_heron_r3_156q,2.0,0.01057,0.01205
A4,ibm_heron_r3_156q,4.0,0.0208,0.02232
A5,ibm_heron_r3_156q,0.0,0.0,0.0
A5,ibm_heron_r3_156q,0.25,0.00655,0.00683
A5,ibm_heron_r3_156q,0.5,0.0126,0.01312
A5,ibm_heron_r3_156q,1.0,0.02423,0.02479
A5,ibm_heron_r3_156q,2.0,0.04405,0.0432
A5,ibm_heron_r3_156q,4.0,0.07429,0.07202
A6,ibm_heron_r3_156q,0.0,0.0,0.0
A6,ibm_heron_r3_156q,0.25,0.04609,0.04574
A6,ibm_heron_r3_156q,0.5,0.07793,0.0769
A6,ibm_heron_r3_156q,1.0,0.12356,0.12129
A6,ibm_heron_r3_156q,2.0,0.18708,0.18668
A6,ibm_heron_r3_156q,4.0,0.26933,0.27122
A7,ibm_heron_r3_156q,0.0,0.0,0.0
A7,ibm_heron_r3_156q,0.25,0.00029,0.00016
A7,ibm_heron_r3_156q,0.5,0.00055,0.00039
A7,ibm_heron_r3_156q,1.0,0.00107,0.00099
A7,ibm_heron_r3_156q,2.0,0.00224,0.00169
A7,ibm_heron_r3_156q,4.0,0.00516,0.00348
A8,ibm_heron_r3_156q,0.0,0.0,0.0
A8,ibm_heron_r3_156q,0.25,0.00477,0.00549
A8,ibm_heron_r3_156q,0.5,0.011,0.00987
A8,ibm_heron_r3_156q,1.0,0.02047,0.02102
A8,ibm_heron_r3_156q,2.0,0.0412,0.04232
A8,ibm_heron_r3_156q,4.0,0.08165,0.08214
A9,ibm_heron_r3_156q,0.0,0.20711,0.20711
A9,ibm_heron_r3_156q,0.25,0.2074,0.20744
A9,ibm_heron_r3_156q,0.5,0.20765,0.20771
A9,ibm_heron_r3_156q,1.0,0.20828,0.20835
A9,ibm_heron_r3_156q,2.0,0.20945,0.20949
A9,ibm_heron_r3_156q,4.0,0.21176,0.21165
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
A6,p_leak,0.0,multilevel,NONE,0.15366,0.15366,0.0
A6,p_leak,0.0001,multilevel,NONE,0.15302,0.15302,0.0
A6,p_leak,0.001,multilevel,NONE,0.18162,0.18162,0.0
A6,p_leak,0.005,multilevel,NONE,0.27243,0.27243,0.0
A6,heating_eta,0.0,multilevel,NONE,0.15254,0.15254,0.0
A6,heating_eta,0.0001,multilevel,NONE,0.19961,0.19961,0.0
A6,heating_eta,0.001,multilevel,migrate,0.31113,0.29273,0.01841
A6,heating_eta,0.001,binary,migrate,0.3055,0.30339,0.00211
```

## suite_b_compiler_scalability.csv

```
family_id,N,backend,num_loops,refresh_chosen,migrate_chosen,none_chosen,partner_contention_fallbacks,t_classify_ms,t_cert_slice_ms,t_cert_global_ms,t_costmodel_ms,t_total_pass_ms,peak_rss_mb,errors
B1,64,ibm_heavy_hex_512q,16,15,0,1,0,0.1077,0.0383,0.0255,4.4389,50.089,81.8,0
B1,256,ibm_heavy_hex_512q,64,63,0,1,0,0.3218,0.1319,0.765,18.4398,183.101,83.2,0
B1,512,ibm_heavy_hex_512q,128,127,0,1,0,0.561,0.2871,5.0283,41.9941,420.524,84.7,0
B2,64,ibm_heavy_hex_512q,1,1,0,0,0,0.0059,0.0071,0.0073,0.2781,4.294,82.5,0
B2,256,ibm_heavy_hex_512q,1,1,0,0,0,0.0068,0.0073,0.1032,0.2809,4.251,82.0,0
B2,512,ibm_heavy_hex_512q,1,1,0,0,0,0.0267,0.0063,0.4068,0.2787,3.96,82.3,0
B3,64,ibm_heavy_hex_512q,8,7,0,1,0,0.0365,0.0162,0.0152,2.4089,25.92,82.6,0
B3,256,ibm_heavy_hex_512q,32,31,0,1,0,0.1583,0.0671,0.4295,9.3622,94.573,83.5,0
B3,512,ibm_heavy_hex_512q,64,63,0,1,0,0.3621,0.1594,2.6698,19.3014,206.378,83.7,0
B4,64,ibm_heavy_hex_512q,8,0,0,8,0,0.0427,0.0105,0.0164,1.2135,22.883,83.2,0
B4,256,ibm_heavy_hex_512q,32,0,0,32,0,0.2205,0.0285,0.4019,4.7499,87.111,82.8,0
B4,512,ibm_heavy_hex_512q,64,0,0,64,0,0.3637,0.0531,2.6323,9.3944,181.645,83.2,0
B5,64,ibm_heavy_hex_512q,9,2,0,7,0,0.0941,0.0067,0.0108,0.8332,22.415,83.0,0
B5,256,ibm_heavy_hex_512q,33,8,0,25,0,0.1791,0.0263,0.2319,3.7125,90.133,82.6,0
B5,512,ibm_heavy_hex_512q,65,16,0,49,0,0.3208,0.1324,1.592,7.1289,169.86,83.5,0
B1,64,neutral_atom_512q,16,15,0,1,0,0.0876,0.0318,0.0262,4.544,53.725,82.8,0
B1,256,neutral_atom_512q,64,63,0,1,0,0.4181,0.1896,0.7192,19.5095,218.883,83.5,0
B1,512,neutral_atom_512q,128,127,0,1,0,0.6088,0.2855,5.0351,39.6655,447.136,84.8,0
B2,64,neutral_atom_512q,1,1,0,0,0,0.0073,0.0082,0.0076,0.3156,4.403,82.7,0
B2,256,neutral_atom_512q,1,1,0,0,0,0.0076,0.0076,0.0989,0.3189,5.431,82.2,0
B2,512,neutral_atom_512q,1,1,0,0,0,0.0265,0.0063,0.4056,0.2785,4.31,82.5,0
B3,64,neutral_atom_512q,8,7,0,1,0,0.0345,0.018,0.0159,2.2595,27.968,82.9,0
B3,256,neutral_atom_512q,32,31,0,1,0,0.1318,0.064,0.3902,9.5516,108.784,82.6,0
B3,512,neutral_atom_512q,64,63,0,1,0,0.3596,0.154,2.7356,19.6408,217.963,83.6,0
B4,64,neutral_atom_512q,8,0,1,7,7,0.0343,0.0096,0.0154,1.3153,27.282,82.8,0
B4,256,neutral_atom_512q,32,0,1,31,31,0.1764,0.0261,0.404,5.0394,99.347,83.4,0
B4,512,neutral_atom_512q,64,0,1,63,63,0.3009,0.0542,2.7783,9.5493,205.435,83.6,0
B5,64,neutral_atom_512q,9,2,1,6,1,0.0674,0.0058,0.011,0.9113,25.267,83.1,0
B5,256,neutral_atom_512q,33,8,1,24,7,0.1809,0.029,0.235,3.7732,104.371,83.5,0
B5,512,neutral_atom_512q,65,16,1,48,15,0.2741,0.0489,1.4818,7.3851,206.09,83.4,0
B1,64,ibm_eagle_r3_127q,16,15,0,1,0,0.0745,0.035,0.0236,6.0419,22.334,77.8,0
B1,256,ibm_eagle_r3_127q,64,63,0,1,0,0.2049,0.1285,0.744,21.3347,71.31,78.8,0
B1,512,ibm_eagle_r3_127q,128,127,0,1,0,0.3464,0.1835,4.9808,40.2615,138.187,79.2,0
B2,64,ibm_eagle_r3_127q,1,1,0,0,0,0.0109,0.0066,0.0072,0.2786,1.277,77.2,0
B2,256,ibm_eagle_r3_127q,1,1,0,0,0,0.0064,0.0064,0.0997,0.2788,1.476,76.8,0
B2,512,ibm_eagle_r3_127q,1,1,0,0,0,0.0099,0.0063,0.4337,0.278,1.599,77.2,0
B3,64,ibm_eagle_r3_127q,8,7,0,1,0,0.0288,0.0301,0.0155,2.278,8.177,78.5,0
B3,256,ibm_eagle_r3_127q,32,31,0,1,0,0.1017,0.0498,0.4062,11.0625,38.295,77.7,0
B3,512,ibm_eagle_r3_127q,64,63,0,1,0,0.1543,0.0857,2.6469,18.7952,65.207,78.2,0
B4,64,ibm_eagle_r3_127q,8,0,0,8,0,0.0268,0.0076,0.0144,1.5296,8.324,77.9,0
B4,256,ibm_eagle_r3_127q,32,0,0,32,0,0.1527,0.0444,0.4058,7.1238,37.073,77.9,0
B4,512,ibm_eagle_r3_127q,64,0,0,64,0,0.2103,0.0453,2.6628,11.6409,63.59,78.8,0
B5,64,ibm_eagle_r3_127q,9,2,0,7,0,0.0226,0.0044,0.0097,0.8596,6.253,77.8,0
B5,256,ibm_eagle_r3_127q,33,8,0,25,0,0.0926,0.0183,0.2497,3.5966,25.925,78.0,0
B5,512,ibm_eagle_r3_127q,65,16,0,49,0,0.1696,0.0316,1.5744,7.3435,50.956,78.3,0
```

## suite_b_spectator_adaptation.csv

```
N,M_spec,backend,p,chosen_C_purl,rmse_unbounded,rmse_purl
8,6,heron_twin,0.1,12,0.02222,0.025
16,14,heron_twin,0.1,18,0.01607,0.01488
32,30,heron_twin,0.1,29,0.01917,0.01917
64,62,heron_twin,0.1,50,0.02258,0.02272
128,126,heron_twin,0.1,0,0.02619,0.02619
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
