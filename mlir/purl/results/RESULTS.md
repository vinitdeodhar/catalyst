# PURL-EVAL-V2 Results

## Suites run

**Suite A** (small-scale exact-physics, 4-12 qubits), benchmarks A1-A5:
A1 rus_ps_entangle, A2 ipe_hamiltonian, A3 rodeo_eigen_scan, A4 bell_repeater_s1,
A5 rus_thin_tail.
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
- Suite A leakage_heating_ablation: neutral_atom_256q (heating_micro, the standalone RQ2
  Figure-4c crossover microbenchmark -- a 6-CNOT-per-trip non-Clifford walk, not a Suite-A
  A* benchmark; memoryless p_leak sweep stays NONE, reset-clearable heating_eta sweep fires
  migrate, binary-reset ablation)
- Suite B compiler_scalability: ibm_heavy_hex_512q, neutral_atom_512q, ibm_eagle_r3_127q
- Suite B spectator_adaptation / large_fidelity_depth: ibm_heron_r3_156q Clifford twin
  (heron_twin)

## suite_a_main_table.csv

```
bench_id,backend,s1,s2,arm,chosen_mode,chosen_C,f_pred,f_sim,abs_delta_f,rmse_sim,mean,p50_depth,p99_depth,max_depth,spec_q,gates_1q_iter,gates_2q_iter,p_nominal,pass_time_ms
A1,ibm_eagle_r3_127q,true,clifford,unbounded,unbounded,-,-,1.0,-,0.03334,0.5333,6,38,88,0,0,0,0.009227,-
A1,ibm_eagle_r3_127q,true,clifford,purl,refresh,1,0.9988,0.9944,0.0044,0.0028,0.4972,6,40,61,0,0,0,0.009227,259.1
A2,ibm_eagle_r3_127q,true,commuting_gen,unbounded,unbounded,-,-,0.9397,-,0.06027,0.9397,5,33,61,1,0,1,0.009227,-
A2,ibm_eagle_r3_127q,true,commuting_gen,purl,refresh,2,0.9855,0.9809,0.0046,0.0191,0.9809,5,31,52,1,0,1,0.009227,195.5
A3,ibm_eagle_r3_127q,true,commuting_gen,unbounded,unbounded,-,-,0.9417,-,0.0583,0.9417,5,30,51,1,0,1,0.009227,-
A3,ibm_eagle_r3_127q,true,commuting_gen,purl,refresh,2,0.9855,0.9817,0.0038,0.01832,0.9817,5,35,61,1,0,1,0.009227,306.0
A4,ibm_eagle_r3_127q,true,clifford,unbounded,unbounded,-,-,0.9172,-,0.08281,0.0828,6,41,86,0,0,0,0.009227,-
A4,ibm_eagle_r3_127q,true,clifford,purl,NONE,0,0.9078,0.9174,0.0096,0.08265,0.0826,6,38,75,0,0,0,0.009227,189.4
A5,ibm_eagle_r3_127q,true,clifford,unbounded,unbounded,-,-,1.0,-,0.00536,0.5054,1,3,6,0,0,0,0.009227,-
A5,ibm_eagle_r3_127q,true,clifford,purl,refresh,1,0.9988,1.0,0.0012,0.00436,0.5044,1,3,6,0,0,0,0.009227,189.4
A1,ibm_heron_r3_156q,true,clifford,unbounded,unbounded,-,-,1.0,-,0.0074,0.5074,7,40,60,0,0,0,0.002628,-
A1,ibm_heron_r3_156q,true,clifford,purl,refresh,1,0.999,0.9922,0.0068,0.00391,0.4961,6,37,56,0,0,0,0.002628,186.3
A2,ibm_heron_r3_156q,true,commuting_gen,unbounded,unbounded,-,-,0.9804,-,0.01957,0.9804,5,37,76,1,0,1,0.002628,-
A2,ibm_heron_r3_156q,true,commuting_gen,purl,refresh,2,0.9958,0.9914,0.0043,0.00856,0.9914,5,35,58,1,0,1,0.002628,195.8
A3,ibm_heron_r3_156q,true,commuting_gen,unbounded,unbounded,-,-,0.9805,-,0.01947,0.9805,5,34,52,1,0,1,0.002628,-
A3,ibm_heron_r3_156q,true,commuting_gen,purl,refresh,2,0.9958,0.9916,0.0041,0.00836,0.9916,5,29,53,1,0,1,0.002628,194.4
A4,ibm_heron_r3_156q,true,clifford,unbounded,unbounded,-,-,0.9752,-,0.02479,0.0248,7,40,71,0,0,0,0.002628,-
A4,ibm_heron_r3_156q,true,clifford,purl,NONE,0,0.975,0.9756,0.0007,0.02436,0.0244,6,43,63,0,0,0,0.002628,189.1
A5,ibm_heron_r3_156q,true,clifford,unbounded,unbounded,-,-,1.0,-,0.00113,0.5011,1,3,6,0,0,0,0.002628,-
A5,ibm_heron_r3_156q,true,clifford,purl,refresh,1,0.999,1.0,0.001,0.00086,0.5009,1,3,5,0,0,0,0.002628,192.8
A1,neutral_atom_256q,true,clifford,unbounded,unbounded,-,-,0.9795,-,0.01026,0.4897,6,39,63,0,0,0,0.005098,-
A1,neutral_atom_256q,true,clifford,purl,refresh,1,0.9951,0.9792,0.016,0.01043,0.4896,7,37,58,0,0,0,0.005098,182.7
A2,neutral_atom_256q,true,commuting_gen,unbounded,unbounded,-,-,0.9609,-,0.03907,0.9609,5,34,59,1,0,1,0.005098,-
A2,neutral_atom_256q,true,commuting_gen,purl,refresh,1,0.9937,0.9857,0.0079,0.01425,0.9857,5,34,53,1,0,1,0.005098,199.7
A3,neutral_atom_256q,true,commuting_gen,unbounded,unbounded,-,-,0.962,-,0.03804,0.962,5,33,50,1,0,1,0.005098,-
A3,neutral_atom_256q,true,commuting_gen,purl,refresh,1,0.9937,0.9861,0.0076,0.01392,0.9861,5,30,62,1,0,1,0.005098,486.6
A4,neutral_atom_256q,true,clifford,unbounded,unbounded,-,-,0.9992,-,0.0008,-0.0008,6,36,57,0,0,0,0.005098,-
A4,neutral_atom_256q,true,clifford,purl,NONE,0,0.9998,0.9992,0.0006,0.00085,-0.0008,6,36,69,0,0,0,0.005098,188.8
A5,neutral_atom_256q,true,clifford,unbounded,unbounded,-,-,0.9951,-,0.00244,0.4976,1,3,6,0,0,0,0.005098,-
A5,neutral_atom_256q,true,clifford,purl,refresh,1,0.9951,0.9951,0.0,0.00245,0.4976,1,3,6,0,0,0,0.005098,188.4
```

## suite_a_noise_scaling.csv

```
bench_id,backend,lam,rmse_unbounded,rmse_purl
A1,ibm_heron_r3_156q,0.0,0.0,0.0
A1,ibm_heron_r3_156q,0.25,0.00205,0.00109
A1,ibm_heron_r3_156q,0.5,0.00391,0.00178
A1,ibm_heron_r3_156q,1.0,0.00717,0.00421
A1,ibm_heron_r3_156q,2.0,0.01165,0.00739
A1,ibm_heron_r3_156q,4.0,0.01691,0.01518
A2,ibm_heron_r3_156q,0.0,0.0,0.0
A2,ibm_heron_r3_156q,0.25,0.00532,0.00211
A2,ibm_heron_r3_156q,0.5,0.0103,0.00459
A2,ibm_heron_r3_156q,1.0,0.01966,0.00862
A2,ibm_heron_r3_156q,2.0,0.03611,0.01444
A2,ibm_heron_r3_156q,4.0,0.05645,0.02635
A3,ibm_heron_r3_156q,0.0,0.0,0.0
A3,ibm_heron_r3_156q,0.25,0.00517,0.00222
A3,ibm_heron_r3_156q,0.5,0.01044,0.00421
A3,ibm_heron_r3_156q,1.0,0.01882,0.00786
A3,ibm_heron_r3_156q,2.0,0.03366,0.01536
A3,ibm_heron_r3_156q,4.0,0.05658,0.02674
A4,ibm_heron_r3_156q,0.0,0.0,0.0
A4,ibm_heron_r3_156q,0.25,0.00681,0.00639
A4,ibm_heron_r3_156q,0.5,0.01259,0.01318
A4,ibm_heron_r3_156q,1.0,0.02471,0.02497
A4,ibm_heron_r3_156q,2.0,0.04422,0.0451
A4,ibm_heron_r3_156q,4.0,0.07313,0.07343
A5,ibm_heron_r3_156q,0.0,0.0,0.0
A5,ibm_heron_r3_156q,0.25,0.00023,0.0002
A5,ibm_heron_r3_156q,0.5,0.00046,0.00056
A5,ibm_heron_r3_156q,1.0,0.00121,0.00092
A5,ibm_heron_r3_156q,2.0,0.00223,0.00172
A5,ibm_heron_r3_156q,4.0,0.0047,0.00349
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
heating_micro,p_leak,0.0,multilevel,NONE,0.15366,0.15366,0.0
heating_micro,p_leak,0.0001,multilevel,NONE,0.15302,0.15302,0.0
heating_micro,p_leak,0.001,multilevel,NONE,0.18162,0.18162,0.0
heating_micro,p_leak,0.005,multilevel,NONE,0.27243,0.27243,0.0
heating_micro,heating_eta,0.0,multilevel,NONE,0.15254,0.15254,0.0
heating_micro,heating_eta,0.0001,multilevel,NONE,0.19961,0.19961,0.0
heating_micro,heating_eta,0.001,multilevel,migrate,0.31113,0.29273,0.01841
heating_micro,heating_eta,0.001,binary,migrate,0.3055,0.30339,0.00211
```

## suite_b_compiler_scalability.csv

```
family_id,N,backend,num_loops,refresh_chosen,migrate_chosen,none_chosen,partner_contention_fallbacks,t_classify_ms,t_cert_slice_ms,t_cert_global_ms,t_costmodel_ms,t_total_pass_ms,peak_rss_mb,errors
B1,64,ibm_heavy_hex_512q,16,15,0,1,0,0.0626,0.0328,0.0277,4.4325,49.795,81.7,0
B1,256,ibm_heavy_hex_512q,64,63,0,1,0,0.2831,0.1254,0.6969,18.8686,181.646,83.6,0
B1,512,ibm_heavy_hex_512q,128,127,0,1,0,0.5904,0.2741,5.0727,37.6092,384.0,83.9,0
B2,64,ibm_heavy_hex_512q,1,1,0,0,0,0.029,0.0077,0.0073,0.3213,4.181,82.3,0
B2,256,ibm_heavy_hex_512q,1,1,0,0,0,0.0054,0.0082,0.0987,0.292,3.76,82.2,0
B2,512,ibm_heavy_hex_512q,1,1,0,0,0,0.0061,0.0072,0.4061,0.3001,4.114,82.5,0
B3,64,ibm_heavy_hex_512q,8,7,0,1,0,0.0671,0.0145,0.0149,2.1266,23.1,82.8,0
B3,256,ibm_heavy_hex_512q,32,31,0,1,0,0.134,0.0799,0.397,9.6387,90.198,83.4,0
B3,512,ibm_heavy_hex_512q,64,63,0,1,0,0.2489,0.1443,2.6213,18.9682,184.848,83.2,0
B4,64,ibm_heavy_hex_512q,8,0,0,8,0,0.0715,0.0139,0.0157,1.1318,22.557,82.7,0
B4,256,ibm_heavy_hex_512q,32,0,0,32,0,0.1427,0.0274,0.4159,4.5504,89.618,83.0,0
B4,512,ibm_heavy_hex_512q,64,0,0,64,0,0.2634,0.0499,2.7659,9.433,170.106,83.8,0
B5,64,ibm_heavy_hex_512q,9,2,0,7,0,0.0342,0.006,0.0095,0.9356,23.423,83.0,0
B5,256,ibm_heavy_hex_512q,33,8,0,25,0,0.1242,0.0268,0.2824,3.4273,83.463,83.2,0
B5,512,ibm_heavy_hex_512q,65,16,0,49,0,0.2578,0.0501,1.4916,7.3725,164.986,83.4,0
B1,64,neutral_atom_512q,16,15,0,1,0,0.0945,0.027,0.0247,4.4882,51.324,83.4,0
B1,256,neutral_atom_512q,64,63,0,1,0,0.2802,0.1372,0.8833,19.3856,204.859,84.0,0
B1,512,neutral_atom_512q,128,127,0,1,0,0.6518,0.3139,5.0947,38.3635,410.763,84.8,0
B2,64,neutral_atom_512q,1,1,0,0,0,0.0154,0.0087,0.0074,0.3004,5.05,82.0,0
B2,256,neutral_atom_512q,1,1,0,0,0,0.0063,0.0074,0.099,0.316,4.419,82.7,0
B2,512,neutral_atom_512q,1,1,0,0,0,0.0063,0.0076,0.4039,0.2834,4.389,82.5,0
B3,64,neutral_atom_512q,8,7,0,1,0,0.0395,0.0158,0.0158,2.1432,25.365,83.5,0
B3,256,neutral_atom_512q,32,31,0,1,0,0.2869,0.0687,0.3992,9.343,102.633,83.5,0
B3,512,neutral_atom_512q,64,63,0,1,0,0.3408,0.132,2.7007,19.2727,209.224,83.8,0
B4,64,neutral_atom_512q,8,0,1,7,7,0.036,0.0099,0.0173,1.132,24.988,82.8,0
B4,256,neutral_atom_512q,32,0,1,31,31,0.2052,0.0293,0.4343,5.0127,100.205,83.6,0
B4,512,neutral_atom_512q,64,0,1,63,63,0.3103,0.0528,2.7125,9.7265,197.61,83.7,0
B5,64,neutral_atom_512q,9,2,1,6,1,0.1184,0.0068,0.011,0.8529,24.217,83.3,0
B5,256,neutral_atom_512q,33,8,1,24,7,0.186,0.0271,0.2341,3.6374,95.632,83.5,0
B5,512,neutral_atom_512q,65,16,1,48,15,0.2882,0.0516,1.5215,7.1675,189.418,83.6,0
B1,64,ibm_eagle_r3_127q,16,15,0,1,0,0.0491,0.0193,0.0232,4.5526,15.193,77.6,0
B1,256,ibm_eagle_r3_127q,64,63,0,1,0,0.1874,0.0836,0.7602,19.3186,64.088,78.9,0
B1,512,ibm_eagle_r3_127q,128,127,0,1,0,0.3545,0.1719,4.9868,38.1017,127.12,79.9,0
B2,64,ibm_eagle_r3_127q,1,1,0,0,0,0.0047,0.0071,0.0075,0.2665,1.445,77.2,0
B2,256,ibm_eagle_r3_127q,1,1,0,0,0,0.0052,0.0079,0.0941,0.2785,1.332,77.0,0
B2,512,ibm_eagle_r3_127q,1,1,0,0,0,0.0101,0.0076,0.3909,0.271,1.367,77.5,0
B3,64,ibm_eagle_r3_127q,8,7,0,1,0,0.0333,0.0111,0.0151,2.1097,7.584,77.9,0
B3,256,ibm_eagle_r3_127q,32,31,0,1,0,0.0893,0.0463,0.4004,9.0281,30.309,78.2,0
B3,512,ibm_eagle_r3_127q,64,63,0,1,0,0.1681,0.0824,2.648,19.1079,62.774,79.0,0
B4,64,ibm_eagle_r3_127q,8,0,0,8,0,0.0275,0.0219,0.0148,1.1057,6.578,78.2,0
B4,256,ibm_eagle_r3_127q,32,0,0,32,0,0.1013,0.0212,0.414,4.816,26.076,78.5,0
B4,512,ibm_eagle_r3_127q,64,0,0,64,0,0.2341,0.041,2.7793,9.3845,53.639,78.7,0
B5,64,ibm_eagle_r3_127q,9,2,0,7,0,0.0491,0.0083,0.0104,0.8894,7.94,78.5,0
B5,256,ibm_eagle_r3_127q,33,8,0,25,0,0.0844,0.0184,0.2358,3.5535,24.931,78.5,0
B5,512,ibm_eagle_r3_127q,65,16,0,49,0,0.1894,0.0335,1.4661,6.7813,48.762,78.8,0
```

## suite_b_spectator_adaptation.csv

```
N,M_spec,backend,p,chosen_C_purl,rmse_unbounded,rmse_purl
8,6,heron_twin,0.1,1,0.02167,0.02583
16,14,heron_twin,0.1,1,0.01536,0.01893
32,30,heron_twin,0.1,1,0.018,0.01967
64,62,heron_twin,0.1,1,0.0229,0.02476
128,126,heron_twin,0.1,1,0.0275,0.03167
```

## suite_b_large_fidelity_depth.csv

```
family_id,N,backend,arm,stabilizer_expval_rmse,p50_coherent_depth_us,p99_coherent_depth_us,max_coherent_depth_us,wall_sim_time_s
B1,256,heron_twin,unbounded,0.02,7.7,59.4,66.0,0.24
B1,256,heron_twin,purl,0.0,1.1,1.1,1.1,0.34
B1,512,heron_twin,unbounded,0.0,7.7,59.4,66.0,0.44
B1,512,heron_twin,purl,0.0,1.1,1.1,1.1,0.67
B3,256,heron_twin,unbounded,0.025,6.6,47.3,52.8,0.19
B3,256,heron_twin,purl,0.0,1.1,1.1,1.1,0.19
B3,512,heron_twin,unbounded,0.025,6.6,47.3,52.8,0.35
B3,512,heron_twin,purl,0.0,1.1,1.1,1.1,0.35
B5,256,heron_twin,unbounded,0.02,12.1,85.8,95.7,0.31
B5,256,heron_twin,purl,0.0,1.1,1.1,1.1,0.46
B5,512,heron_twin,unbounded,0.005,12.1,85.8,95.7,0.62
B5,512,heron_twin,purl,0.0,1.1,1.1,1.1,0.91
```
