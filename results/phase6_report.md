# Phase 6: additivity over topological cycles and the distilled law (HOIP HSE gap)

Models: add_nc = g(composition) + sum over cycle groups of the mean per-cycle contribution phi(cycle); add = phi also sees composition; add_pair = add + a pairwise term over cycles closer than 6 A; cds = phase-5 non-additive DeepSets (mean+max pooling, nonlinear head).


## r2

| method | group mean | group std | random mean | random std | loo_Sn mean | loo_Sn std |
|---|---|---|---|---|---|---|
| cds | 0.966 | 0.006 | 0.973 | 0.003 | 0.715 | 0.015 |
| add_pair | 0.963 | 0.010 | 0.969 | 0.004 | 0.448 | 0.503 |
| add | 0.959 | 0.009 | 0.967 | 0.006 | 0.396 | 0.512 |
| gbm_chem+geo+ph | 0.958 | 0.013 | 0.973 | 0.003 | 0.718 | 0.000 |
| add_nc | 0.953 | 0.009 | 0.962 | 0.005 | 0.682 | 0.027 |
| gbm_chem+geo | 0.950 | 0.013 | 0.965 | 0.005 | 0.758 | 0.000 |

## r2_poly

| method | group mean | group std | random mean | random std | loo_Sn mean | loo_Sn std |
|---|---|---|---|---|---|---|
| cds | 0.849 | 0.040 | 0.870 | 0.025 | 0.850 | 0.009 |
| add_pair | 0.841 | 0.039 | 0.849 | 0.032 | 0.807 | 0.059 |
| gbm_chem+geo+ph | 0.840 | 0.035 | 0.876 | 0.023 | 0.844 | 0.000 |
| add | 0.818 | 0.039 | 0.842 | 0.021 | 0.793 | 0.040 |
| gbm_chem+geo | 0.789 | 0.051 | 0.821 | 0.044 | 0.796 | 0.000 |
| add_nc | 0.785 | 0.039 | 0.820 | 0.025 | 0.779 | 0.053 |

## Paired tests (Wilcoxon, two-sided)

| question | a | b | split | metric | n | diff | p |
|---|---|---|---|---|---|---|---|
| fully separable vs non-additive | add_nc | cds | group | r2 | 10 | -0.013 | 0.002 |
| fully separable vs non-additive | add_nc | cds | group | r2_poly | 10 | -0.064 | 0.002 |
| fully separable vs non-additive | add_nc | cds | random | r2 | 10 | -0.011 | 0.002 |
| fully separable vs non-additive | add_nc | cds | random | r2_poly | 10 | -0.050 | 0.002 |
| additive (composition-aware) vs non-additive | add | cds | group | r2 | 10 | -0.007 | 0.004 |
| additive (composition-aware) vs non-additive | add | cds | group | r2_poly | 10 | -0.031 | 0.004 |
| additive (composition-aware) vs non-additive | add | cds | random | r2 | 10 | -0.006 | 0.002 |
| additive (composition-aware) vs non-additive | add | cds | random | r2_poly | 10 | -0.029 | 0.002 |
| pairwise coupling added | add_pair | add | group | r2 | 10 | 0.005 | 0.006 |
| pairwise coupling added | add_pair | add | group | r2_poly | 10 | 0.024 | 0.002 |
| pairwise coupling added | add_pair | add | random | r2 | 10 | 0.002 | 0.010 |
| pairwise coupling added | add_pair | add | random | r2_poly | 10 | 0.008 | 0.131 |
| contributions depend on composition | add | add_nc | group | r2 | 10 | 0.006 | 0.004 |
| contributions depend on composition | add | add_nc | group | r2_poly | 10 | 0.033 | 0.002 |
| contributions depend on composition | add | add_nc | random | r2 | 10 | 0.005 | 0.004 |
| contributions depend on composition | add | add_nc | random | r2_poly | 10 | 0.022 | 0.004 |
| separable cycle model vs phase-4 best | add_nc | gbm_chem+geo+ph | group | r2 | 10 | -0.005 | 0.049 |
| separable cycle model vs phase-4 best | add_nc | gbm_chem+geo+ph | group | r2_poly | 10 | -0.056 | 0.002 |
| separable cycle model vs phase-4 best | add_nc | gbm_chem+geo+ph | random | r2 | 10 | -0.012 | 0.002 |
| separable cycle model vs phase-4 best | add_nc | gbm_chem+geo+ph | random | r2_poly | 10 | -0.056 | 0.002 |

Pair term in add_pair: standard deviation across test structures 0.455 eV (share of prediction variance 0.197).

add_nc: spread (sd across test structures, eV) of each group's mean contribution: B_H1 0.196, org_H1 0.133, org_H2 0.093, all_H1 0.091, X_H2 0.085, B_H2 0.069, BX_H2 0.059, all_H2 0.058, BX_H1 0.053, X_H1 0.031; composition term g: 0.642.

## Distilled laws (5 group splits)

| seed | nn_r2 | nn_poly | nn_3groups_r2 | nn_3groups_poly | law_r2 | law_poly | comp_only_r2 | comp_only_poly |
|---|---|---|---|---|---|---|---|---|
| 0.000 | 0.964 | 0.802 | 0.943 | 0.731 | 0.861 | 0.613 | 0.663 | -0.060 |
| 1.000 | 0.959 | 0.740 | 0.924 | 0.633 | 0.849 | 0.554 | 0.557 | -0.047 |
| 2.000 | 0.944 | 0.849 | 0.923 | 0.810 | 0.761 | 0.710 | 0.475 | -0.043 |
| 3.000 | 0.944 | 0.717 | 0.916 | 0.618 | 0.886 | 0.643 | 0.787 | -0.038 |
| 4.000 | 0.945 | 0.755 | 0.916 | 0.602 | 0.722 | 0.331 | 0.474 | -0.032 |

Mean: nn_r2 0.951, nn_poly 0.772, nn_3groups_r2 0.924, nn_3groups_poly 0.679, law_r2 0.816, law_poly 0.570, comp_only_r2 0.591, comp_only_poly -0.044

### split 0

gap = -0.681 + 1.019*g(composition) + 1.837*<phi_B_H1> + 0.266*<phi_org_H1> + 3.656*<phi_org_H2>

- B_H1: `-pers/2.2759047 + edge_ratio/death - 0.19211787` (fit R2 to the network's contribution 0.83, complexity 9, units ok)

- org_H1: `pers*(-0.09208371)*death - 1*(-0.2541269)` (fit R2 to the network's contribution 0.57, complexity 7, units ok)

- org_H2: `1.5742552 - log(death)` (fit R2 to the network's contribution 0.59, complexity 4, units X)

- composition: `sqrt(7.487654 + vol_fu/Z_X)` (fit R2 to the network's contribution 0.72, complexity 6)

### split 1

gap = -0.426 + 0.879*g(composition) + 1.827*<phi_B_H1> + 0.576*<phi_org_H1> + 5.218*<phi_all_H1>

- B_H1: `-0.35066596/edge_ratio + 5.36098342737749*(sqrt(pers) - pers)/death` (fit R2 to the network's contribution 0.84, complexity 12, units ok)

- org_H1: `-0.2733413*pers + 0.2609838*log(edge_mean)/d_H` (fit R2 to the network's contribution 0.49, complexity 10, units X)

- all_H1: `1.6964017 - sqrt(death + f_N)` (fit R2 to the network's contribution 0.44, complexity 6, units X)

- composition: `sqrt(5.205463 + vol_fu/Z_X)` (fit R2 to the network's contribution 0.75, complexity 6)

### split 2

gap = 0.394 + 0.777*g(composition) + 1.448*<phi_B_H1> + 0.638*<phi_org_H1> + 5.248*<phi_all_H1>

- B_H1: `(-2.218764*pers + sqrt(edge_ratio))/bridge_BX` (fit R2 to the network's contribution 0.78, complexity 8, units ok)

- org_H1: `-0.2902209*pers + 0.2902209*log(edge_mean)/d_H` (fit R2 to the network's contribution 0.49, complexity 8, units X)

- all_H1: `1.5510684 - sqrt(death)` (fit R2 to the network's contribution 0.27, complexity 4, units ok)

- composition: `sqrt(vol_fu/Z_X) + 0.90802115` (fit R2 to the network's contribution 0.75, complexity 6)

### split 3

gap = -1.459 + 1.370*g(composition) + 1.955*<phi_B_H1> + 0.153*<phi_org_H1> + 0.654*<phi_org_H2>

- B_H1: `-pers*pers/bridge_BX + edge_ratio/8.399413` (fit R2 to the network's contribution 0.87, complexity 9, units ok)

- org_H1: `(1.0910033 - pers)*0.20123258` (fit R2 to the network's contribution 0.34, complexity 5, units ok)

- org_H2: `-0.24759352*pers + 0.24759352*f_N + 0.24759352*sqrt(f_C)/edge_ratio` (fit R2 to the network's contribution 0.77, complexity 10, units ok)

- composition: `0.60689265*EN_X + 0.60689265*sqrt(vol_fu/Z_X)` (fit R2 to the network's contribution 0.80, complexity 8)

### split 4

gap = -0.066 + 0.975*g(composition) + 1.125*<phi_B_H1> + 0.214*<phi_org_H1> + 5.932*<phi_org_H2>

- B_H1: `pers*(-0.7817168)/edge_ratio + d_C*0.023526473` (fit R2 to the network's contribution 0.77, complexity 9, units ok)

- org_H1: `-0.25654173*pers + 0.32849696/d_H` (fit R2 to the network's contribution 0.48, complexity 7, units ok)

- org_H2: `-0.51894283 + 2.8000498/(death + pers)` (fit R2 to the network's contribution 0.50, complexity 7, units ok)

- composition: `sqrt(vol_fu/Z_X) + 0.88367444` (fit R2 to the network's contribution 0.82, complexity 6)

**Variance of each part across training structures (eV^2, mean of splits):** composition 0.4354, B_H1 0.0401, org_H1 0.0179, org_H2 0.0102, all_H1 0.0086, X_H2 0.0080, B_H2 0.0053, all_H2 0.0038, BX_H2 0.0036, BX_H1 0.0030, X_H1 0.0011

**Groups chosen for distillation (of 5 splits):** B_H1 5, org_H1 5, org_H2 3, all_H1 2
