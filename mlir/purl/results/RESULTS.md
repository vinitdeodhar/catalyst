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
neutral_atom_256q, neutral_atom_512q, ibm_heavy_hex_512q.

- Suite A main_table / noise_scaling / period_sweep: ibm_eagle_r3_127q
- Suite A leakage_heating_ablation: ibm_heron_r3_156q (p_leak sweep), neutral_atom_256q (heating_eta sweep)
- Suite B compiler_scalability: ibm_eagle_r3_127q
- Suite B spectator_adaptation / large_fidelity_depth: ibm_heron_r3_156q Clifford twin (heron_twin)

## suite_a_main_table.csv

```
bench_id,backend,s1,s2,arm,chosen_mode,chosen_C,f_pred,f_sim,abs_delta_f,rmse_sim,mean,p50_depth,p99_depth,pass_time_ms
A1,ibm_eagle_r3_127q,true,clifford,unbounded,unbounded,-,-,1.0539,-,0.0283,0.5269,-,-,-
A1,ibm_eagle_r3_127q,true,clifford,eager_c1,eager_c1,-,-,1.0539,-,0.0283,0.5269,-,-,-
A1,ibm_eagle_r3_127q,true,clifford,fixed_c5,fixed_c5,-,-,1.0084,-,0.00479,0.5042,-,-,-
A1,ibm_eagle_r3_127q,true,clifford,purl,refresh,7,0.9543,1.0363,0.082,0.01815,0.5182,18,18,326.0
A2,ibm_eagle_r3_127q,true,commuting_gen,unbounded,unbounded,-,-,0.9333,-,0.0718,0.9333,-,-,-
A2,ibm_eagle_r3_127q,true,commuting_gen,eager_c1,eager_c1,-,-,0.9933,-,0.00667,0.9933,-,-,-
A2,ibm_eagle_r3_127q,true,commuting_gen,fixed_c5,fixed_c5,-,-,0.9867,-,0.01491,0.9867,-,-,-
A2,ibm_eagle_r3_127q,true,commuting_gen,purl,refresh,3,0.9419,0.9833,0.0414,0.01944,0.9833,6,6,229.1
A4,ibm_eagle_r3_127q,true,false,unbounded,unbounded,-,-,0.9917,-,0.01399,0.7012,-,-,-
A4,ibm_eagle_r3_127q,true,false,eager_c1,eager_c1,-,-,0.9917,-,0.01399,0.7012,-,-,-
A4,ibm_eagle_r3_127q,true,false,fixed_c5,fixed_c5,-,-,0.9917,-,0.01399,0.7012,-,-,-
A4,ibm_eagle_r3_127q,true,false,purl,NONE,0,0.9844,0.9917,0.0073,0.01399,0.7012,2,2,237.2
A9,ibm_eagle_r3_127q,true,false,unbounded,unbounded,-,-,0.9667,-,0.03887,0.9667,-,-,-
A9,ibm_eagle_r3_127q,true,false,eager_c1,eager_c1,-,-,0.9667,-,0.03887,0.9667,-,-,-
A9,ibm_eagle_r3_127q,true,false,fixed_c5,fixed_c5,-,-,0.9667,-,0.03887,0.9667,-,-,-
A9,ibm_eagle_r3_127q,true,false,purl,NONE,0,-,0.9667,-,0.03887,0.9667,2,2,228.5
```

## suite_a_noise_scaling.csv

```
bench_id,backend,lam,rmse_unbounded,rmse_eager_c1,rmse_fixed_c5,rmse_purl
A2,ibm_eagle_r3_127q,0.0,0.0,0.0,0.0,0.0
A2,ibm_eagle_r3_127q,0.25,0.03622,0.008,0.008,0.02332
A2,ibm_eagle_r3_127q,0.5,0.02828,0.01131,0.01131,0.01789
A2,ibm_eagle_r3_127q,1.0,0.0841,0.008,0.01789,0.01265
A2,ibm_eagle_r3_127q,2.0,0.09732,0.02884,0.05824,0.04418
A2,ibm_eagle_r3_127q,4.0,0.13351,0.0645,0.10984,0.09139
A4,ibm_eagle_r3_127q,0.0,0.03621,0.03621,0.03621,0.03621
A4,ibm_eagle_r3_127q,0.25,0.03523,0.03523,0.03523,0.03523
A4,ibm_eagle_r3_127q,0.5,0.01912,0.01912,0.01912,0.01912
A4,ibm_eagle_r3_127q,1.0,0.00722,0.00722,0.00722,0.00722
A4,ibm_eagle_r3_127q,2.0,0.00754,0.00754,0.00754,0.00754
A4,ibm_eagle_r3_127q,4.0,0.01007,0.01007,0.01007,0.01007
```

## suite_a_period_sweep.csv

```
bench_id,backend,C,f_pred,rmse_sim,C_star
A2,ibm_eagle_r3_127q,1,0.9418949904360341,0.00667,3
A2,ibm_eagle_r3_127q,2,0.9418949904360341,0.02309,3
A2,ibm_eagle_r3_127q,3,0.9418949904360341,0.01633,3
A2,ibm_eagle_r3_127q,4,0.9418949904360341,0.02073,3
A2,ibm_eagle_r3_127q,5,0.9418949904360341,0.02956,3
A2,ibm_eagle_r3_127q,6,0.9418949904360341,0.04269,3
A2,ibm_eagle_r3_127q,8,0.9418949904360341,0.03127,3
A2,ibm_eagle_r3_127q,10,0.9418949904360341,0.03507,3
A2,ibm_eagle_r3_127q,12,0.9418949904360341,0.04745,3
A2,ibm_eagle_r3_127q,16,0.9418949904360341,0.06074,3
A2,ibm_eagle_r3_127q,20,0.9418949904360341,0.05063,3
```

## suite_a_leakage_heating_ablation.csv

```
bench_id,knob,value,decision,rmse_unbounded,rmse_purl,migrate_gain
A7,p_leak,0.0,NONE,0.00024,0.00024,0.0
A7,p_leak,0.0001,NONE,0.01991,0.01991,0.0
A7,p_leak,0.0005,migrate,0.01991,0.02234,-0.00243
A7,p_leak,0.001,migrate,0.02229,0.02402,-0.00174
A7,p_leak,0.003,migrate,0.04848,0.02229,0.02619
A7,p_leak,0.005,migrate,0.07011,0.03482,0.03529
A6,heating_eta,0.0,migrate,0.19044,0.19817,-0.00773
A6,heating_eta,0.0001,migrate,0.23321,0.15474,0.07847
A6,heating_eta,0.0003,migrate,0.2166,0.25015,-0.03355
A6,heating_eta,0.0006,migrate,0.25793,0.30689,-0.04897
A6,heating_eta,0.001,migrate,0.33362,0.26465,0.06897
```

## suite_b_compiler_scalability.csv

```
family_id,N,backend,num_loops,refresh_chosen,migrate_chosen,none_chosen,partner_contention_fallbacks,t_classify_ms,t_cert_slice_ms,t_cert_global_ms,t_costmodel_ms,t_total_pass_ms,peak_rss_mb,errors
B1,64,ibm_eagle_r3_127q,16,0,0,16,0,0.2301,0.0098,0.002,6.0112,87.061,80.2,0
B1,128,ibm_eagle_r3_127q,32,0,0,32,0,0.2056,0.013,0.0109,0.8251,43.077,81.0,0
B1,256,ibm_eagle_r3_127q,64,0,0,64,0,0.3396,0.0183,0.0099,0.6483,102.672,81.1,0
B1,512,ibm_eagle_r3_127q,128,0,0,128,0,5.294,0.0105,0.1747,0.8255,559.826,80.9,0
B2,64,ibm_eagle_r3_127q,1,1,0,0,0,0.0147,0.0192,0.0035,1.3848,8.778,80.8,0
B2,128,ibm_eagle_r3_127q,1,0,0,1,0,0.0742,0.0263,0.0084,3.0184,11.962,79.9,0
B2,256,ibm_eagle_r3_127q,1,0,0,1,0,0.0432,0.0216,0.028,1.2349,5.069,80.6,0
B2,512,ibm_eagle_r3_127q,1,0,0,1,0,0.0254,0.0181,0.1135,1.2432,4.385,80.0,0
B3,64,ibm_eagle_r3_127q,8,0,0,8,0,0.0654,0.0106,0.0019,0.8871,18.682,79.8,0
B3,128,ibm_eagle_r3_127q,16,0,0,16,0,0.2115,0.0103,0.0097,0.8585,58.33,80.5,0
B3,256,ibm_eagle_r3_127q,32,0,0,32,0,0.1972,0.0088,0.0391,0.6567,46.264,80.8,0
B3,512,ibm_eagle_r3_127q,64,0,0,64,0,1.1931,0.0087,0.0276,0.4112,278.479,80.4,0
B4,64,ibm_eagle_r3_127q,8,0,0,8,0,0.1198,0.0345,0.016,11.0138,53.925,81.2,0
B4,128,ibm_eagle_r3_127q,16,0,0,16,0,6.1926,0.0687,0.0962,10.5229,67.333,80.7,0
B4,256,ibm_eagle_r3_127q,32,0,0,32,0,0.5466,0.0867,0.2602,174.3288,423.734,81.5,0
B4,512,ibm_eagle_r3_127q,64,0,0,64,0,0.6646,0.1466,3.3633,63.8106,231.031,81.2,0
B5,64,ibm_eagle_r3_127q,8,0,0,8,0,0.0705,0.0194,0.0226,5.8712,19.331,80.5,0
B5,128,ibm_eagle_r3_127q,16,0,0,16,0,0.2962,0.0612,0.1212,21.4661,117.778,80.9,0
B5,256,ibm_eagle_r3_127q,32,0,0,32,0,0.3206,0.0554,0.1507,27.4764,103.123,80.4,0
B5,512,ibm_eagle_r3_127q,64,0,0,64,0,0.6411,0.1209,2.4654,67.8276,220.721,80.8,0
B6,64,ibm_eagle_r3_127q,9,0,0,9,0,0.0657,0.004,0.0029,1.6975,14.121,81.2,0
B6,128,ibm_eagle_r3_127q,17,0,0,17,0,0.0741,0.0049,0.0145,2.0703,21.115,81.1,0
B6,256,ibm_eagle_r3_127q,33,0,0,33,0,0.1626,0.009,0.0788,3.9521,61.235,80.5,0
B6,512,ibm_eagle_r3_127q,65,0,0,65,0,0.6417,0.0402,0.2564,18.8098,193.973,82.0,0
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
B1,64,heron_twin,unbounded,0.02,8.8,59.4,66.0,0.37
B1,64,heron_twin,purl,0.02,8.8,55.0,55.0,0.36
B1,256,heron_twin,unbounded,0.02667,8.8,59.4,66.0,0.69
B1,256,heron_twin,purl,0.02667,8.8,59.4,66.0,0.75
B3,64,heron_twin,unbounded,0.02,8.8,59.4,66.0,0.78
B3,64,heron_twin,purl,0.02,8.8,55.0,55.0,0.29
B3,256,heron_twin,unbounded,0.02667,8.8,59.4,66.0,0.76
B3,256,heron_twin,purl,0.02667,8.8,59.4,66.0,0.62
B5,64,heron_twin,unbounded,0.02,8.8,59.4,66.0,0.37
B5,64,heron_twin,purl,0.02,8.8,59.4,66.0,0.3
B5,256,heron_twin,unbounded,0.02667,8.8,59.4,66.0,0.67
B5,256,heron_twin,purl,0.02667,8.8,59.4,66.0,0.64
```
