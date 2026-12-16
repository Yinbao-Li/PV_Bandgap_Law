# Phase 4b: interpretability audit of crystal-PH models (HOIP)


## A1 Importance stability (GBM chem+geo+ph, 20 group splits, permutation importance)

| feature | top10_freq | mean_imp | sd_imp |
|---|---|---|---|
| EN_B | 1.000 | 0.105 | 0.028 |
| BX_min | 1.000 | 0.069 | 0.042 |
| EN_X | 1.000 | 0.077 | 0.070 |
| X_H0_dmean | 0.950 | 0.024 | 0.015 |
| NX_mean | 0.950 | 0.047 | 0.019 |
| org_H0_sum | 0.850 | 0.024 | 0.015 |
| all_H1_dmean | 0.800 | 0.030 | 0.035 |
| B_H0_dmax | 0.700 | 0.011 | 0.007 |
| BX_H2_pmax | 0.500 | 0.008 | 0.005 |
| org_H2_dmax | 0.400 | 0.010 | 0.010 |
| all_H1_bmean | 0.400 | 0.009 | 0.012 |
| nH | 0.350 | 0.006 | 0.003 |
| all_H0_n | 0.250 | 0.009 | 0.022 |
| BXB_min | 0.200 | 0.006 | 0.004 |
| BXB_mean | 0.150 | 0.005 | 0.002 |

Features in the top 10 in at least 80 % of splits: 7; PH among them: 3.

## A2 How much of each PH feature is geometry

R2 of predicting the PH summary out-of-fold (by formula) from the 14 geometric descriptors, or from geometry + composition; best single geometric partner by |Spearman|.

| PH feature (top-10 by importance) | r2_from_geo | r2_from_chem_geo | best_geo | spearman |
|---|---|---|---|---|
| all_H1_dmean | 0.967 | 0.990 | HX_mean | 0.910 |
| X_H0_dmean | 0.978 | 0.989 | HX_mean | 0.907 |
| org_H0_sum | 0.861 | 0.974 | BX_min | 0.761 |
| B_H0_dmax | 0.875 | 0.935 | BXB_min | 0.715 |
| org_H2_dmax | 0.466 | 0.478 | NX_min | 0.486 |
| all_H1_bmean | 0.940 | 0.978 | HX_mean | 0.902 |
| all_H0_n | 0.957 | 0.991 | NX_min | 0.853 |
| BX_H2_pmax | 0.889 | 0.916 | BB_min | 0.784 |
| X_H2_sum | 0.602 | 0.729 | BX_max | 0.542 |
| BX_H1_bmax | 0.686 | 0.803 | BXB_mean | 0.621 |

All 90 PH summaries: median R2 from geometry 0.80, from geometry + composition 0.87; share with R2 < 0.5 from geometry + composition: 0.06.

## A3 Does the non-geometric part of PH still help?

PH_resid = PH minus its out-of-fold prediction from composition + geometry (no target used).

| set | r2 | r2_poly |
|---|---|---|
| chem+geo | 0.950 | 0.789 |
| chem+geo+ph | 0.958 | 0.840 |
| chem+geo+ph_resid | 0.948 | 0.816 |

- r2: chem+geo+PH_resid minus chem+geo = -0.001, Wilcoxon p = 0.77 (6/10 splits positive)

- r2_poly: chem+geo+PH_resid minus chem+geo = +0.026, Wilcoxon p = 0.0371 (7/10 splits positive)

## A4 Representative cycles: which atoms the topological features are

Most persistent B-sublattice loop (B_H1): birth radius = half the B-B distance of its birth edge (median ratio BB/2/birth = 1.000); the two B atoms share a bridging X (B-X <= 1.25 x longest B-X bond) in 68% of structures, i.e. the loop is the corner-sharing B-X-B ring of the octahedral network.

| cycle_quantity | compared_with | spearman |
|---|---|---|
| BH1_birth | BB_min | -0.110 |
| BH1_bridge_angle | BXB_mean | 0.722 |
| BH1_bridge_angle | BXB_min | 0.634 |
| BH1_death | BB_min | 0.219 |
| BH1_death | gap_hse | -0.368 |
| BH1_bridge_angle | gap_hse | -0.363 |
| XH2_death | NX_mean | 0.593 |
| XH2_N_dist | gap_hse | -0.134 |
| XH2_death | gap_hse | -0.532 |

Most persistent X-sublattice cavity (X_H2): its centre lies 2.05 A (median) from the nearest N and 3.80 A from the nearest metal; an organic heavy atom is within 1.5 A of the centre in 80% of structures, i.e. the cavity is the A-site pocket holding the cation.

Within a formula (polymorphs only, 141 formulas): median Spearman(B_H1 bridge angle, gap) = -0.62; negative in 85% of formulas.

## A5 PySR stability over 20 bootstrap fits per feature set (+ A6 units)

| feature set | r2 | r2_sd | r2_poly | complexity | units_strict | units_loose |
|---|---|---|---|---|---|---|
| chem+geo | 0.858 | 0.028 | 0.440 | 11.550 | 0.500 | 0.900 |
| chem+geo+ph | 0.839 | 0.042 | 0.402 | 10.000 | 0.100 | 0.800 |
| chem+ph | 0.832 | 0.046 | 0.474 | 11.850 | 0.000 | 0.700 |

**chem+geo** variable frequency (of 20): EN_B 1.00, EN_X 0.90, BXB_min 0.55, BX_offc 0.55, BX_min 0.40, BXB_mean 0.35, BB_min 0.10, density 0.10, Z_X 0.05

  most common variable sets: [BXB_min + BX_offc + EN_B + EN_X] x5; [BXB_mean + BX_offc + EN_B + EN_X] x3; [BXB_mean + BX_min + EN_B + EN_X] x3

  - R2 0.903 poly 0.657 c=9 units ok: `EN_X + BX_offc*2.4473896 - BB_min/EN_B`

  - R2 0.897 poly 0.527 c=11 units ok: `BX_offc + (EN_B + 4.271614)*log(EN_X) - log(BXB_min)`

  - R2 0.895 poly 0.556 c=12 units ok: `10.06271 + (EN_B + BX_offc - 7.3007145)*log(BXB_mean)/EN_X`

**chem+geo+ph** variable frequency (of 20): EN_B 0.85, BX_min 0.80, EN_X 0.70, B_H0_dmax 0.40, X_H0_dmean 0.20, BX_H2_pmax 0.15, X_H2_pmax 0.10, BX_H1_bmax 0.10, B_H1_pmax 0.10, BXB_mean 0.05

  most common variable sets: [BX_min + B_H0_dmax + EN_B + EN_X] x4; [BX_min + B_H0_dmax + EN_B] x2; [EN_X] x2

  - R2 0.925 poly 0.598 c=15 units X: `EN_X + 1.6217374 - 16.109245/(B_H0_dmax - (-EN_B + BX_min)) + 15.723823/B_H0_dmax`

  - R2 0.891 poly 0.695 c=17 units ok: `BX_H1_bmax*X_H0_dmean*(EN_X - 5.4288664)/((EN_B*(BX_H1_bmax - X_H0_dmean/B_H0_dmax))) + 6.8582706`

  - R2 0.864 poly 0.577 c=10 units ok: `-X_H0_dmean*BX_min + 2.2405915*EN_B + 2.2405915*sqrt(B_H0_dmax)`

**chem+ph** variable frequency (of 20): EN_X 0.75, EN_B 0.65, X_H0_dmean 0.55, BX_H1_bmax 0.45, BX_H2_pmax 0.40, all_H1_dmean 0.20, B_H0_dmax 0.15, nH 0.15, X_H2_sum 0.10, org_H2_pmax 0.05

  most common variable sets: [BX_H2_pmax + EN_X] x6; [BX_H1_bmax + EN_B + X_H0_dmean + all_H1_dmean] x2; [BX_H1_bmax + EN_B + EN_X + X_H0_dmean] x2

  - R2 0.915 poly 0.618 c=12 units X: `EN_B - BX_H2_pmax + log(org_H0_sum) - 4.2333217*X_H0_dmean/EN_X`

  - R2 0.888 poly 0.484 c=14 units X: `5.908505 + (X_H0_dmean*(EN_B - 2.7341192*X_H0_dmean) + log(nH))/BX_H1_bmax`

  - R2 0.887 poly 0.623 c=13 units ok: `EN_B + X_H0_dmean*(-3.5445719) - (-0.13273156)*nH - BX_H2_pmax + 7.9924235`
