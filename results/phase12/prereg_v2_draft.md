# v2 pre-registration — DRAFT (not frozen; sealed QE gaps unread)

Basis: phase 12 rework on 4 dev datasets (HOIP-HSE, JARVIS-OptB88vdW, MP-PBE, Alexandria-PBE),
`results/phase12/rework.txt`, `w_sensitivity.txt`.

## Sealed test set
Self-computed: 237 MACE-relaxed polymorphs, 27 formulas (A∈{Cs,Rb,K}, B∈{Ge,Sn,Pb}, X∈{Cl,Br,I}),
QE-PBE gaps (SSSP 1.3, even Γ mesh 0.25 Å⁻¹), no SOC. ids sha256 2b6e26f2…, CIFs fcd76f24….
Structures with failed/unconverged QE are dropped; formulas with < 2 remaining polymorphs dropped.

## Fitting (frozen before unsealing)
Formula-centred features and gaps; no intercept; all 4 dev datasets pooled with dataset-equal
weights; feature NaN filled with pooled dev median. Coefficients written to JSON with sha256.

## Laws
| id | terms | role |
|---|---|---|
| P1 | W + BX_offc | primary |
| P2 | W | secondary (one term) |
| C1 | BX_offc + BXB_mean | comparator (geometry) |
| C2 | BX_offc + BB_min | comparator (old L0) |
| C3 | p + BX_offc + BB_min | old topological law L1 |
| C4 | W + BX_offc + p_shape | P1 + topology |
| C5 | p | topology alone |

W = (bridges/6)·cos²θ_BXB·(d_BX/3 Å)⁻², 0 without bridges (textbook tight-binding form, m=2, n=2;
not tuned — the tuned best m=4, n=0 is reported as sensitivity only).

## Hypotheses and decision rules (formula bootstrap, 2000 resamples)
- **H1 transfer.** P1 polymorph R² on sealed: success if 95% CI lower bound > 0.20.
- **H2 direction.** Within-formula Spearman(W, gap) < 0 in more formulas than chance (one-sided binomial p < 0.05).
- **H3 slope universality.** Sealed-only OLS slope of W (single term) lies inside the dev random-effects 95% prediction interval [−1.19, −0.79] eV.
- **H4 topology increment.** ΔR²(C3−C2) and ΔR²(C4−P1): "no material gain" if 90% CI inside ±0.05; "gain" if 95% CI lower bound > 0; "loss" if 95% CI upper bound < 0.
- Secondary (descriptive, no decision): full W sensitivity grid, connectivity regimes (fixed-3D vs mixed-dimension formulas), scale-free r².

## Dev evidence behind the choice (dev-only)
- W slope: −0.89/−1.05/−1.05/−1.11 eV per unit (HOIP/JARVIS/MP/Alex), τ = 0.08, I² = 0.37; ⟨p⟩ slope I² = 0.94, PI reaches −0.08.
- LODO worst-case R²: P1 0.484, P2 0.454, C1 0.365, C2 0.189, C3 0.208, C5 −0.149.
- Topology increment in dev: +0.01–0.04 on HOIP/JARVIS/MP, −0.03 to −0.12 on Alexandria.

## Known limitations to state
MACE (not DFT) structures; PBE without SOC; 27 formulas; 169/237 from rattled restarts.
