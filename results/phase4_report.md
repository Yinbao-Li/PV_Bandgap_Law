# Phase 4: crystal-structure persistent homology + Transformer (HOIP HSE band gap)

282 runs. group = 20 % of formulas held out (10 seeds; PySR 5); random = 20 % of rows; loo_Sn = all Sn compounds held out (deterministic GBM rows repeat). Polymorph R2 removes each formula's test mean from y and prediction: it measures ranking of structures with identical composition.


## r2

| method | group mean | group std | random mean | random std | loo_Sn mean | loo_Sn std |
|---|---|---|---|---|---|---|
| gbm_chem+geo+ph | 0.958 | 0.013 | 0.973 | 0.003 | 0.718 | 0.000 |
| gbm_chem+ph | 0.954 | 0.013 | 0.970 | 0.005 | 0.707 | 0.000 |
| gbm_chem+geo | 0.950 | 0.013 | 0.965 | 0.005 | 0.758 | 0.000 |
| ds_both | 0.947 | 0.010 | 0.953 | 0.009 | 0.652 | 0.099 |
| tf_both | 0.942 | 0.013 | 0.952 | 0.016 | 0.692 | 0.049 |
| gbm_chem+rdf | 0.941 | 0.017 | 0.964 | 0.003 | 0.705 | 0.000 |
| gbm_geo | 0.887 | 0.042 | 0.929 | 0.010 | 0.649 | 0.000 |
| gbm_ph | 0.879 | 0.034 | 0.923 | 0.009 | 0.691 | 0.000 |
| pysr_chem+geo | 0.863 | 0.034 | 0.888 | 0.014 | 0.589 | 0.001 |
| pysr_chem+ph | 0.837 | 0.064 | 0.843 | 0.037 | 0.585 | 0.016 |
| tf_ph | 0.831 | 0.037 | 0.882 | 0.013 | 0.688 | 0.027 |
| pysr_chem+geo+ph | 0.817 | 0.040 | 0.876 | 0.012 | 0.558 | 0.000 |
| gbm_chem | 0.786 | 0.063 | 0.833 | 0.015 | 0.544 | 0.000 |
| pysr_chem | 0.702 | 0.096 | 0.764 | 0.023 | 0.508 | 0.001 |

## r2_poly

| method | group mean | group std | random mean | random std | loo_Sn mean | loo_Sn std |
|---|---|---|---|---|---|---|
| gbm_chem+geo+ph | 0.840 | 0.035 | 0.876 | 0.023 | 0.844 | 0.000 |
| gbm_chem+ph | 0.826 | 0.035 | 0.863 | 0.033 | 0.845 | 0.000 |
| gbm_chem+geo | 0.789 | 0.051 | 0.821 | 0.044 | 0.796 | 0.000 |
| tf_both | 0.776 | 0.036 | 0.788 | 0.026 | 0.780 | 0.061 |
| gbm_chem+rdf | 0.769 | 0.045 | 0.825 | 0.042 | 0.788 | 0.000 |
| gbm_ph | 0.767 | 0.050 | 0.787 | 0.046 | 0.810 | 0.000 |
| ds_both | 0.764 | 0.030 | 0.779 | 0.043 | 0.744 | 0.012 |
| tf_ph | 0.681 | 0.051 | 0.692 | 0.065 | 0.771 | 0.006 |
| gbm_geo | 0.628 | 0.064 | 0.674 | 0.073 | 0.647 | 0.000 |
| pysr_chem+geo | 0.554 | 0.067 | 0.497 | 0.059 | 0.486 | 0.000 |
| pysr_chem+ph | 0.541 | 0.141 | 0.500 | 0.055 | 0.527 | 0.022 |
| pysr_chem+geo+ph | 0.405 | 0.238 | 0.545 | 0.072 | 0.338 | 0.000 |
| pysr_chem | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| gbm_chem | -0.019 | 0.066 | 0.091 | 0.089 | 0.017 | 0.000 |

## mae

| method | group mean | group std | random mean | random std | loo_Sn mean | loo_Sn std |
|---|---|---|---|---|---|---|
| gbm_chem+geo+ph | 0.152 | 0.014 | 0.127 | 0.006 | 0.472 | 0.000 |
| gbm_chem+ph | 0.163 | 0.011 | 0.133 | 0.009 | 0.478 | 0.000 |
| gbm_chem+geo | 0.164 | 0.014 | 0.138 | 0.005 | 0.413 | 0.000 |
| ds_both | 0.174 | 0.009 | 0.172 | 0.011 | 0.515 | 0.082 |
| gbm_chem+rdf | 0.179 | 0.016 | 0.143 | 0.003 | 0.459 | 0.000 |
| tf_both | 0.181 | 0.014 | 0.169 | 0.020 | 0.474 | 0.023 |
| gbm_geo | 0.248 | 0.018 | 0.204 | 0.009 | 0.482 | 0.000 |
| pysr_chem+geo | 0.274 | 0.023 | 0.278 | 0.014 | 0.492 | 0.002 |
| gbm_ph | 0.279 | 0.025 | 0.228 | 0.006 | 0.482 | 0.000 |
| pysr_chem+ph | 0.291 | 0.041 | 0.329 | 0.044 | 0.515 | 0.007 |
| tf_ph | 0.326 | 0.031 | 0.292 | 0.015 | 0.465 | 0.021 |
| pysr_chem+geo+ph | 0.336 | 0.047 | 0.307 | 0.018 | 0.529 | 0.000 |
| gbm_chem | 0.372 | 0.020 | 0.343 | 0.008 | 0.530 | 0.000 |
| pysr_chem | 0.440 | 0.042 | 0.430 | 0.018 | 0.530 | 0.001 |

## Paired tests (same split and seed; Wilcoxon, two-sided)

| question | a | b | split | metric | n | diff | p |
|---|---|---|---|---|---|---|---|
| PH adds to composition | gbm_chem+ph | gbm_chem | group | r2 | 10 | 0.168 | 0.002 |
| PH adds to composition | gbm_chem+ph | gbm_chem | group | r2_poly | 10 | 0.845 | 0.002 |
| PH adds to composition | gbm_chem+ph | gbm_chem | random | r2 | 10 | 0.137 | 0.002 |
| PH adds to composition | gbm_chem+ph | gbm_chem | random | r2_poly | 10 | 0.772 | 0.002 |
| geometry adds to composition | gbm_chem+geo | gbm_chem | group | r2 | 10 | 0.164 | 0.002 |
| geometry adds to composition | gbm_chem+geo | gbm_chem | group | r2_poly | 10 | 0.808 | 0.002 |
| geometry adds to composition | gbm_chem+geo | gbm_chem | random | r2 | 10 | 0.132 | 0.002 |
| geometry adds to composition | gbm_chem+geo | gbm_chem | random | r2_poly | 10 | 0.730 | 0.002 |
| PH vs hand-made geometry | gbm_chem+ph | gbm_chem+geo | group | r2 | 10 | 0.004 | 0.084 |
| PH vs hand-made geometry | gbm_chem+ph | gbm_chem+geo | group | r2_poly | 10 | 0.037 | 0.002 |
| PH vs hand-made geometry | gbm_chem+ph | gbm_chem+geo | random | r2 | 10 | 0.005 | 0.020 |
| PH vs hand-made geometry | gbm_chem+ph | gbm_chem+geo | random | r2_poly | 10 | 0.042 | 0.027 |
| PH vs RDF | gbm_chem+ph | gbm_chem+rdf | group | r2 | 10 | 0.013 | 0.002 |
| PH vs RDF | gbm_chem+ph | gbm_chem+rdf | group | r2_poly | 10 | 0.057 | 0.004 |
| PH vs RDF | gbm_chem+ph | gbm_chem+rdf | random | r2 | 10 | 0.006 | 0.002 |
| PH vs RDF | gbm_chem+ph | gbm_chem+rdf | random | r2_poly | 10 | 0.038 | 0.010 |
| PH adds beyond geometry | gbm_chem+geo+ph | gbm_chem+geo | group | r2 | 10 | 0.008 | 0.006 |
| PH adds beyond geometry | gbm_chem+geo+ph | gbm_chem+geo | group | r2_poly | 10 | 0.051 | 0.002 |
| PH adds beyond geometry | gbm_chem+geo+ph | gbm_chem+geo | random | r2 | 10 | 0.008 | 0.002 |
| PH adds beyond geometry | gbm_chem+geo+ph | gbm_chem+geo | random | r2_poly | 10 | 0.055 | 0.006 |
| attention vs no attention | tf_both | ds_both | group | r2 | 10 | -0.006 | 0.002 |
| attention vs no attention | tf_both | ds_both | group | r2_poly | 10 | 0.012 | 0.049 |
| attention vs no attention | tf_both | ds_both | random | r2 | 10 | -0.001 | 0.770 |
| attention vs no attention | tf_both | ds_both | random | r2_poly | 10 | 0.009 | 0.625 |
| Transformer vs GBM on same information | tf_both | gbm_chem+ph | group | r2 | 10 | -0.012 | 0.004 |
| Transformer vs GBM on same information | tf_both | gbm_chem+ph | group | r2_poly | 10 | -0.051 | 0.002 |
| Transformer vs GBM on same information | tf_both | gbm_chem+ph | random | r2 | 10 | -0.018 | 0.002 |
| Transformer vs GBM on same information | tf_both | gbm_chem+ph | random | r2_poly | 10 | -0.075 | 0.002 |
| Transformer vs GBM, PH only | tf_ph | gbm_ph | group | r2 | 10 | -0.049 | 0.002 |
| Transformer vs GBM, PH only | tf_ph | gbm_ph | group | r2_poly | 10 | -0.086 | 0.002 |
| Transformer vs GBM, PH only | tf_ph | gbm_ph | random | r2 | 10 | -0.042 | 0.002 |
| Transformer vs GBM, PH only | tf_ph | gbm_ph | random | r2_poly | 10 | -0.095 | 0.002 |
| PySR: PH adds to composition | pysr_chem+ph | pysr_chem | group | r2 | 5 | 0.135 | 0.062 |
| PySR: PH adds to composition | pysr_chem+ph | pysr_chem | group | r2_poly | 5 | 0.541 | 0.062 |
| PySR: PH adds to composition | pysr_chem+ph | pysr_chem | random | r2 | 5 | 0.079 | 0.062 |
| PySR: PH adds to composition | pysr_chem+ph | pysr_chem | random | r2_poly | 5 | 0.500 | 0.062 |
| PySR: PH adds beyond geometry | pysr_chem+geo+ph | pysr_chem+geo | group | r2 | 5 | -0.047 | 0.062 |
| PySR: PH adds beyond geometry | pysr_chem+geo+ph | pysr_chem+geo | group | r2_poly | 5 | -0.149 | 0.125 |
| PySR: PH adds beyond geometry | pysr_chem+geo+ph | pysr_chem+geo | random | r2 | 5 | -0.013 | 0.312 |
| PySR: PH adds beyond geometry | pysr_chem+geo+ph | pysr_chem+geo | random | r2_poly | 5 | 0.048 | 0.188 |
| PySR: PH vs geometry | pysr_chem+ph | pysr_chem+geo | group | r2 | 5 | -0.026 | 0.188 |
| PySR: PH vs geometry | pysr_chem+ph | pysr_chem+geo | group | r2_poly | 5 | -0.013 | 1.000 |
| PySR: PH vs geometry | pysr_chem+ph | pysr_chem+geo | random | r2 | 5 | -0.045 | 0.062 |
| PySR: PH vs geometry | pysr_chem+ph | pysr_chem+geo | random | r2_poly | 5 | 0.003 | 1.000 |

## Transformer occlusion importance (drop in test R2 when a token group is masked)

| occluded group (tf_both) | mean | std |
|---|---|---|
| chem | 0.767 | 0.147 |
| all_PH | 0.605 | 0.472 |
| B_H1 | 0.135 | 0.123 |
| X_H2 | 0.024 | 0.025 |
| org_H2 | 0.018 | 0.020 |
| all_H1 | 0.013 | 0.030 |
| B_H2 | 0.008 | 0.007 |
| X_H1 | 0.006 | 0.015 |
| X_H0 | 0.005 | 0.013 |
| org_H0 | 0.003 | 0.005 |
| all_H2 | 0.002 | 0.005 |
| BX_H2 | 0.002 | 0.004 |
| org_H1 | 0.002 | 0.004 |
| B_H0 | 0.002 | 0.004 |
| BX_H1 | 0.001 | 0.002 |
| BX_H0 | 0.001 | 0.003 |
| all_H0 | 0.000 | 0.002 |

## PySR formulas (group and loo_Sn splits)

- **pysr_chem** group s0: R2 0.734, poly 0.000, complexity 4.0: `EN_X*log(EN_X)`
- **pysr_chem** group s1: R2 0.794, poly 0.000, complexity 5.0: `10.517364 - 20.833666/EN_X`
- **pysr_chem** group s2: R2 0.573, poly 0.000, complexity 4.0: `11.576505/log(Z_X)`
- **pysr_chem** group s3: R2 0.778, poly 0.000, complexity 4.0: `11.569405/log(Z_X)`
- **pysr_chem** group s4: R2 0.631, poly 0.000, complexity 4.0: `EN_X*log(EN_X)`
- **pysr_chem** loo_Sn s0: R2 0.506, poly 0.000, complexity 4.0: `12.05931/log(Z_X)`
- **pysr_chem** loo_Sn s1: R2 0.509, poly 0.000, complexity 5.0: `11.211907 - 22.40857/EN_X`
- **pysr_chem** loo_Sn s2: R2 0.509, poly 0.000, complexity 5.0: `-1*(-11.211907) - 22.40857/EN_X`
- **pysr_chem+geo** group s0: R2 0.891, poly 0.554, complexity 12.0: `EN_X + EN_B + BX_offc - 0.72643036*sqrt(BXB_mean)/EN_X`
- **pysr_chem+geo** group s1: R2 0.880, poly 0.457, complexity 12.0: `1.4163821*EN_X + EN_X/density + 1.4163821*EN_B - log(BXB_min)`
- **pysr_chem+geo** group s2: R2 0.824, poly 0.643, complexity 12.0: `2.35274232822487*EN_B + 2.35274232822487*BX_offc - 7.81317823679467*log(BB_min)/EN_X`
- **pysr_chem+geo** group s3: R2 0.892, poly 0.578, complexity 10.0: `1.65285130900039*EN_X + EN_B + BX_offc - log(BXB_min)`
- **pysr_chem+geo** group s4: R2 0.829, poly 0.538, complexity 11.0: `EN_X + (-BX_min + EN_B)*BXB_min*0.013590182 + 1.546395`
- **pysr_chem+geo** loo_Sn s0: R2 0.590, poly 0.486, complexity 9.0: `11.247715 + (BXB_mean*(-0.028736087) - 18.702785)/EN_X`
- **pysr_chem+geo** loo_Sn s1: R2 0.587, poly 0.485, complexity 8.0: `11.213742 - sqrt(BXB_min + 384.29965)/EN_X`
- **pysr_chem+geo** loo_Sn s2: R2 0.590, poly 0.485, complexity 8.0: `11.118874 - 4.5458684*log(BXB_mean)/EN_X`
- **pysr_chem+geo+ph** group s0: R2 0.777, poly 0.000, complexity 5.0: `10.755596 - 21.461746/EN_X`
- **pysr_chem+geo+ph** group s1: R2 0.868, poly 0.491, complexity 9.0: `5.3986692 + (EN_B - BX_min)*10.787796/B_H0_dmax`
- **pysr_chem+geo+ph** group s2: R2 0.788, poly 0.599, complexity 16.0: `EN_B*log(BXB_min + 49.416283)/BX_min + EN_X + log(B_H0_dmax) - log(BXB_min)`
- **pysr_chem+geo+ph** group s3: R2 0.851, poly 0.535, complexity 9.0: `EN_B*all_H1_bmean*(EN_X - BX_H2_pmax)/BX_min`
- **pysr_chem+geo+ph** group s4: R2 0.800, poly 0.401, complexity 13.0: `-BX_min - BX_min + EN_B + EN_B + EN_X + B_H0_dmax/2.031748`
- **pysr_chem+geo+ph** loo_Sn s0: R2 0.558, poly 0.338, complexity 7.0: `EN_X*2.392653 + X_H1_pmax - 4.745648`
- **pysr_chem+geo+ph** loo_Sn s1: R2 0.558, poly 0.338, complexity 7.0: `-(-2.3926482)*EN_X + X_H1_pmax - 4.745634`
- **pysr_chem+geo+ph** loo_Sn s2: R2 0.558, poly 0.338, complexity 7.0: `EN_X*2.3925593 + X_H1_pmax - 4.7453465`
- **pysr_chem+ph** group s0: R2 0.872, poly 0.534, complexity 14.0: `EN_B - 2.390259*X_H0_dmean + log(EN_X + BX_H1_bmax - 4.0788207) + 6.3909907`
- **pysr_chem+ph** group s1: R2 0.865, poly 0.569, complexity 11.0: `EN_B - BX_H2_pmax - all_H1_bmean*(all_H1_dmean - EN_X - 0.25588283)`
- **pysr_chem+ph** group s2: R2 0.830, poly 0.717, complexity 21.0: `all_H1_bmean*(EN_X + (EN_B - 3*X_H0_dmean + BX_H1_bmax)/log(B_H0_dmax))/sqrt(BX_H1_bmax) + 1.5040828`
- **pysr_chem+ph** group s3: R2 0.888, poly 0.563, complexity 17.0: `EN_X + EN_B + X_H0_dmean*(-X_H0_dmean + sqrt(B_H0_dmax)) - X_H0_dmean + all_H1_bmean/sqrt(X_H2_sum)`
- **pysr_chem+ph** group s4: R2 0.730, poly 0.323, complexity 16.0: `EN_X + X_H0_dmean*(EN_B/X_H2_sum + log(EN_B*BX_H1_bmax) - 4.29338) + 5.831064`
- **pysr_chem+ph** loo_Sn s0: R2 0.585, poly 0.553, complexity 13.0: `EN_X*(4.0788865 - 1.9632851/all_H1_bmean) - B_H1_pmax/X_H1_pmax - 4.64086`
- **pysr_chem+ph** loo_Sn s1: R2 0.602, poly 0.515, complexity 13.0: `(EN_X - 1.5730252 + (-all_H1_dmean + X_H1_pmax)/B_H0_dmax)*all_H1_bmean*1.7204585`
- **pysr_chem+ph** loo_Sn s2: R2 0.569, poly 0.513, complexity 7.0: `EN_X*1.9034674 - X_H2_pmax - 1.4610066`

Fraction of PySR formulas using a PH variable, by method: pysr_chem 0.00, pysr_chem+geo 0.00, pysr_chem+geo+ph 0.92, pysr_chem+ph 1.00
