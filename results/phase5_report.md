# Phase 5: representative-cycle Transformer (HOIP HSE band gap)

207 runs; splits and metrics as in phase 4.


## r2

| method | group mean | group std | random mean | random std | loo_Sn mean | loo_Sn std |
|---|---|---|---|---|---|---|
| cds | 0.966 | 0.006 | 0.973 | 0.003 | 0.715 | 0.015 |
| ctf_geo | 0.960 | 0.014 | 0.969 | 0.006 | 0.746 | 0.035 |
| gbm_chem+geo+ph | 0.958 | 0.013 | 0.973 | 0.003 | 0.718 | 0.000 |
| gbm_chem+ph | 0.954 | 0.013 | 0.970 | 0.005 | 0.707 | 0.000 |
| gbm_chem+cyc | 0.954 | 0.009 | 0.965 | 0.006 | 0.688 | 0.000 |
| gbm_chem+geo+cyc | 0.951 | 0.012 | 0.966 | 0.005 | 0.708 | 0.000 |
| ctf | 0.951 | 0.015 | 0.963 | 0.009 | 0.691 | 0.017 |
| ctf_nob | 0.951 | 0.015 | 0.962 | 0.007 | 0.696 | 0.005 |
| gbm_chem+geo | 0.950 | 0.013 | 0.965 | 0.005 | 0.758 | 0.000 |

## r2_poly

| method | group mean | group std | random mean | random std | loo_Sn mean | loo_Sn std |
|---|---|---|---|---|---|---|
| cds | 0.849 | 0.040 | 0.870 | 0.025 | 0.850 | 0.009 |
| ctf_geo | 0.844 | 0.035 | 0.859 | 0.026 | 0.843 | 0.019 |
| gbm_chem+geo+ph | 0.840 | 0.035 | 0.876 | 0.023 | 0.844 | 0.000 |
| gbm_chem+ph | 0.826 | 0.035 | 0.863 | 0.033 | 0.845 | 0.000 |
| gbm_chem+geo+cyc | 0.814 | 0.042 | 0.839 | 0.031 | 0.834 | 0.000 |
| gbm_chem+cyc | 0.813 | 0.038 | 0.835 | 0.037 | 0.836 | 0.000 |
| ctf | 0.811 | 0.050 | 0.843 | 0.034 | 0.828 | 0.028 |
| ctf_nob | 0.810 | 0.043 | 0.838 | 0.037 | 0.828 | 0.022 |
| gbm_chem+geo | 0.789 | 0.051 | 0.821 | 0.044 | 0.796 | 0.000 |

## mae

| method | group mean | group std | random mean | random std | loo_Sn mean | loo_Sn std |
|---|---|---|---|---|---|---|
| cds | 0.139 | 0.013 | 0.134 | 0.005 | 0.477 | 0.011 |
| ctf_geo | 0.144 | 0.020 | 0.133 | 0.007 | 0.418 | 0.043 |
| gbm_chem+geo+ph | 0.152 | 0.014 | 0.127 | 0.006 | 0.472 | 0.000 |
| gbm_chem+cyc | 0.162 | 0.010 | 0.146 | 0.008 | 0.493 | 0.000 |
| gbm_chem+ph | 0.163 | 0.011 | 0.133 | 0.009 | 0.478 | 0.000 |
| gbm_chem+geo | 0.164 | 0.014 | 0.138 | 0.005 | 0.413 | 0.000 |
| ctf | 0.164 | 0.017 | 0.150 | 0.010 | 0.481 | 0.012 |
| ctf_nob | 0.165 | 0.017 | 0.152 | 0.012 | 0.478 | 0.006 |
| gbm_chem+geo+cyc | 0.166 | 0.012 | 0.145 | 0.006 | 0.472 | 0.000 |

## Paired tests (Wilcoxon, two-sided)

| question | a | b | split | metric | n | diff | p |
|---|---|---|---|---|---|---|---|
| spatial relations (distance-biased attention) | ctf | ctf_nob | group | r2 | 10 | 0.000 | 0.846 |
| spatial relations (distance-biased attention) | ctf | ctf_nob | group | r2_poly | 10 | 0.001 | 0.922 |
| spatial relations (distance-biased attention) | ctf | ctf_nob | random | r2 | 10 | 0.001 | 0.492 |
| spatial relations (distance-biased attention) | ctf | ctf_nob | random | r2_poly | 10 | 0.005 | 0.557 |
| attention vs DeepSets | ctf | cds | group | r2 | 10 | -0.015 | 0.002 |
| attention vs DeepSets | ctf | cds | group | r2_poly | 10 | -0.038 | 0.002 |
| attention vs DeepSets | ctf | cds | random | r2 | 10 | -0.010 | 0.002 |
| attention vs DeepSets | ctf | cds | random | r2_poly | 10 | -0.027 | 0.010 |
| Transformer vs GBM on the same cycle information | ctf | gbm_chem+cyc | group | r2 | 10 | -0.002 | 0.432 |
| Transformer vs GBM on the same cycle information | ctf | gbm_chem+cyc | group | r2_poly | 10 | -0.002 | 0.770 |
| Transformer vs GBM on the same cycle information | ctf | gbm_chem+cyc | random | r2 | 10 | -0.002 | 0.625 |
| Transformer vs GBM on the same cycle information | ctf | gbm_chem+cyc | random | r2_poly | 10 | 0.008 | 0.625 |
| cycle Transformer vs PH summaries (phase-4 GBM) | ctf | gbm_chem+ph | group | r2 | 10 | -0.003 | 0.770 |
| cycle Transformer vs PH summaries (phase-4 GBM) | ctf | gbm_chem+ph | group | r2_poly | 10 | -0.015 | 0.131 |
| cycle Transformer vs PH summaries (phase-4 GBM) | ctf | gbm_chem+ph | random | r2 | 10 | -0.007 | 0.006 |
| cycle Transformer vs PH summaries (phase-4 GBM) | ctf | gbm_chem+ph | random | r2_poly | 10 | -0.020 | 0.027 |
| cycle descriptors vs PH summaries (both GBM) | gbm_chem+cyc | gbm_chem+ph | group | r2 | 10 | -0.000 | 0.322 |
| cycle descriptors vs PH summaries (both GBM) | gbm_chem+cyc | gbm_chem+ph | group | r2_poly | 10 | -0.013 | 0.131 |
| cycle descriptors vs PH summaries (both GBM) | gbm_chem+cyc | gbm_chem+ph | random | r2 | 10 | -0.005 | 0.004 |
| cycle descriptors vs PH summaries (both GBM) | gbm_chem+cyc | gbm_chem+ph | random | r2_poly | 10 | -0.028 | 0.010 |
| cycle Transformer beyond geometry | ctf_geo | gbm_chem+geo | group | r2 | 10 | 0.010 | 0.010 |
| cycle Transformer beyond geometry | ctf_geo | gbm_chem+geo | group | r2_poly | 10 | 0.055 | 0.002 |
| cycle Transformer beyond geometry | ctf_geo | gbm_chem+geo | random | r2 | 10 | 0.004 | 0.084 |
| cycle Transformer beyond geometry | ctf_geo | gbm_chem+geo | random | r2_poly | 10 | 0.038 | 0.020 |
| best Transformer vs phase-4 best | ctf_geo | gbm_chem+geo+ph | group | r2 | 10 | 0.002 | 0.922 |
| best Transformer vs phase-4 best | ctf_geo | gbm_chem+geo+ph | group | r2_poly | 10 | 0.004 | 0.557 |
| best Transformer vs phase-4 best | ctf_geo | gbm_chem+geo+ph | random | r2 | 10 | -0.004 | 0.037 |
| best Transformer vs phase-4 best | ctf_geo | gbm_chem+geo+ph | random | r2_poly | 10 | -0.017 | 0.037 |
| cycle descriptors vs PH summaries, with geometry | gbm_chem+geo+cyc | gbm_chem+geo+ph | group | r2 | 10 | -0.007 | 0.006 |
| cycle descriptors vs PH summaries, with geometry | gbm_chem+geo+cyc | gbm_chem+geo+ph | group | r2_poly | 10 | -0.027 | 0.010 |
| cycle descriptors vs PH summaries, with geometry | gbm_chem+geo+cyc | gbm_chem+geo+ph | random | r2 | 10 | -0.007 | 0.002 |
| cycle descriptors vs PH summaries, with geometry | gbm_chem+geo+cyc | gbm_chem+geo+ph | random | r2_poly | 10 | -0.037 | 0.002 |

## ctf: occlusion (drop in polymorph R2; 'relations' = distances shuffled), 20 runs

| ctf: occluded part | mean | std | p (>0) |
|---|---|---|---|
| B_H1 | 0.129 | 0.061 | 0.000 |
| org_H1 | 0.030 | 0.015 | 0.000 |
| BX_H1 | 0.029 | 0.024 | 0.000 |
| X_H2 | 0.023 | 0.014 | 0.000 |
| all_H1 | 0.022 | 0.020 | 0.000 |
| X_H1 | 0.018 | 0.019 | 0.000 |
| all_H2 | 0.016 | 0.011 | 0.000 |
| org_H2 | 0.005 | 0.006 | 0.000 |
| B_H2 | 0.004 | 0.007 | 0.006 |
| BX_H2 | 0.003 | 0.009 | 0.076 |
| relations_r2 | -0.000 | 0.000 | 0.985 |
| relations_r2_poly | -0.000 | 0.002 | 0.701 |

CLS attention mass (last layer, heads averaged): all_H1 0.162, composition 0.155, X_H1 0.152, BX_H1 0.114, org_H1 0.096, all_H2 0.096, B_H1 0.071, X_H2 0.051, BX_H2 0.033, org_H2 0.031, B_H2 0.014

### ctf: strongest cycle-to-cycle attention (lift = mean attention / overall mean)

| pair | dist_A | attention | count | lift |
|---|---|---|---|---|
| org_H2->org_H1 | 4-6 | 0.038 | 720 | 1.422 |
| X_H2->org_H1 | 4-6 | 0.036 | 2550 | 1.373 |
| X_H1->org_H1 | 4-6 | 0.033 | 4382 | 1.258 |
| BX_H1->org_H1 | 4-6 | 0.032 | 6353 | 1.216 |
| B_H2->org_H2 | 2-4 | 0.031 | 2913 | 1.185 |
| X_H1->org_H2 | <2 | 0.031 | 19652 | 1.177 |
| B_H1->org_H1 | 4-6 | 0.031 | 2879 | 1.174 |
| BX_H2->org_H1 | <2 | 0.031 | 7606 | 1.171 |
| BX_H2->org_H1 | 4-6 | 0.031 | 973 | 1.160 |
| all_H2->org_H1 | 4-6 | 0.031 | 3648 | 1.157 |
| all_H1->org_H1 | 4-6 | 0.031 | 2712 | 1.153 |
| X_H2->org_H2 | <2 | 0.030 | 4328 | 1.147 |
| all_H1->org_H2 | <2 | 0.030 | 15021 | 1.144 |
| BX_H2->org_H2 | 2-4 | 0.030 | 4854 | 1.143 |
| all_H1->org_H2 | 2-4 | 0.030 | 17328 | 1.139 |

Mean attention by inter-cycle distance: <2 A 0.0263, 2-4 A 0.0262, 4-6 A 0.0270

## ctf_geo: occlusion (drop in polymorph R2; 'relations' = distances shuffled), 20 runs

| ctf_geo: occluded part | mean | std | p (>0) |
|---|---|---|---|
| B_H1 | 0.028 | 0.032 | 0.000 |
| X_H1 | 0.021 | 0.019 | 0.000 |
| all_H1 | 0.015 | 0.021 | 0.001 |
| X_H2 | 0.015 | 0.019 | 0.000 |
| org_H1 | 0.014 | 0.012 | 0.000 |
| BX_H1 | 0.013 | 0.012 | 0.000 |
| all_H2 | 0.009 | 0.010 | 0.002 |
| org_H2 | 0.002 | 0.003 | 0.009 |
| B_H2 | 0.001 | 0.004 | 0.083 |
| BX_H2 | 0.000 | 0.002 | 0.294 |
| relations_r2_poly | 0.000 | 0.002 | 0.869 |
| relations_r2 | 0.000 | 0.000 | 0.546 |

CLS attention mass (last layer, heads averaged): composition 0.174, all_H1 0.169, X_H1 0.151, BX_H1 0.110, all_H2 0.099, org_H1 0.082, B_H1 0.070, X_H2 0.047, BX_H2 0.031, org_H2 0.026, B_H2 0.015

### ctf_geo: strongest cycle-to-cycle attention (lift = mean attention / overall mean)

| pair | dist_A | attention | count | lift |
|---|---|---|---|---|
| org_H2->org_H1 | 4-6 | 0.032 | 720 | 1.235 |
| B_H1->all_H1 | 4-6 | 0.029 | 1651 | 1.124 |
| BX_H1->all_H1 | 4-6 | 0.029 | 5779 | 1.122 |
| all_H1->all_H1 | 4-6 | 0.029 | 5552 | 1.121 |
| B_H1->BX_H2 | 4-6 | 0.029 | 551 | 1.117 |
| org_H2->all_H1 | 2-4 | 0.029 | 17328 | 1.114 |
| all_H2->all_H1 | 4-6 | 0.029 | 5709 | 1.112 |
| X_H2->all_H1 | 2-4 | 0.028 | 33592 | 1.105 |
| X_H1->all_H1 | 4-6 | 0.028 | 5685 | 1.103 |
| org_H1->all_H1 | 2-4 | 0.028 | 51873 | 1.101 |
| BX_H1->all_H1 | 2-4 | 0.028 | 72609 | 1.101 |
| X_H1->all_H1 | 2-4 | 0.028 | 94257 | 1.098 |
| org_H1->all_H1 | 4-6 | 0.028 | 2712 | 1.097 |
| BX_H2->all_H1 | 2-4 | 0.028 | 18889 | 1.094 |
| BX_H2->all_H1 | 4-6 | 0.028 | 1362 | 1.092 |

Mean attention by inter-cycle distance: <2 A 0.0252, 2-4 A 0.0256, 4-6 A 0.0264
