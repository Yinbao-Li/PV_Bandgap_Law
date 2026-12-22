# Band-gap laws for halide-perovskite polymorphs: a ring-topology term, and what transfers

One composition of a halide perovskite (ABX₃, B = Ge/Sn/Pb, X = Cl/Br/I) can crystallise in
several polymorphs, and their band gaps can differ by more than 1 eV. Composition-based
models cannot see this difference. This repository holds the code, features and results of a
two-stage study of compact, interpretable laws for it.

| | Question | Data | Manuscript |
|---|---|---|---|
| [**Part I**](#part-i--an-interpretable-topological-law) | Which structural feature carries the polymorph gap in hybrid perovskites? | HOIP (1,346 hybrid perovskites, HSE) | *An interpretable topological law for the band gaps of hybrid-perovskite polymorphs* |
| [**Part II**](#part-ii--a-topological-law-that-failed-its-own-test-and-the-physical-law-that-took-its-place) | Which effects transfer across datasets, functionals and chemistries? | HOIP, JARVIS, Materials Project, Alexandria, 235 new polymorphs, oxides | in preparation |

---

## Part I · An interpretable topological law

We use persistent homology to ask **which** structural feature carries the polymorph band
gap in hybrid organic–inorganic perovskites, and reduce the answer to one variable.
Everything in this part uses the HOIP dataset (1,346 structures, 192 formulas, 16 organic
cations, HSE06 gaps). Scores are polymorph R²: the R² after subtracting each formula's mean gap.

**1. The informative topology is the B–X–B ring.** On held-out formulas, gradient boosting on
composition alone scores about 0. Persistent-homology descriptors raise this to 0.83, against
0.79 for 14 hand-crafted geometric descriptors. When one group of loops at a time is hidden from
a cycle model, hiding the B–X–B rings of the octahedral network costs four times more accuracy
than hiding any other group.

**2. A law with one structural variable.** Symbolic distillation of an additive cycle model leads to

```math
E_g \approx -2.70 + 0.485\sqrt{V_{\mathrm{fu}}/Z_X} + 1.28\,\chi_X + 0.81\,\chi_B - 1.05\,\langle p\rangle
```

Here ⟨p⟩ is the mean persistence (Å) of the B–X–B rings, V<sub>fu</sub> the volume per formula
unit, Z<sub>X</sub> the halogen atomic number and χ the electronegativity. Within a formula, the
gap falls by 1.19 eV per Å of ring persistence. Persistent rings are straight-bridged and open.

<p align="center"><img src="figures/letter/fig1.png" width="92%" alt="Persistent homology adds polymorph information; the gap falls with ring persistence; the ring law compared with the best geometric laws"></p>

**3. One ring variable does the work of two geometric ones.** We searched every one-, two- and
three-term law built from the 14 geometric descriptors and their logarithms. Ten splits were used
to select the laws and 50 fresh splits to score them. All laws share the same composition terms.

| Structural terms | Polymorph R² (50 splits) | Ring law better in |
|---|---|---|
| Best single geometric term | 0.476 | **50 / 50** (true for each of the 28 candidates) |
| Best two geometric terms | 0.568 | 22 / 50 (tie, p = 0.11) |
| Best three geometric terms | 0.577 | 15 / 50 (ring slightly worse, p < 0.001) |
| **Ring persistence alone** | **0.560** | – |
| Best three geometric terms + ring | **0.599** | – |

Adding the ring to the best three-term law helps in all 50 splits and in all 7 halide and metal
families. For unseen organic cations the gain is small and not significant (+0.009, p = 0.13).

**4. Validation on unseen chemistry.** Whole families are withheld and the coefficients refitted
on the rest. Values are median polymorph R².

| Held out | Best single geometric term | Best two geometric terms | Ring law |
|---|---|---|---|
| Formulas (50 splits) | 0.48 | 0.57 | **0.56** |
| One halide (4 folds) | 0.51 | 0.63 | **0.60** |
| One metal (3 folds) | 0.47 | 0.58 | **0.56** |
| One organic cation (16 folds) | 0.54 | 0.58 | **0.60** |

**5. What it does: choosing which polymorphs to calculate.** For 141 unseen formulas with at least
four polymorphs, computing only the three top-ranked candidates finds the true lowest-gap
structure in **75 %** of formulas, against 40 % for a random choice, 66 % for the best single
geometric term and 77 % for the best two. For naming the lowest-gap structure outright, the
two-term geometric law is better (38 % against 29 %).

<p align="center"><img src="figures/letter/fig2.png" width="92%" alt="Polymorph R2 for unseen formulas, halides, metals and cations; predicted against HSE06 gap deviations; excess gap against number of candidates calculated"></p>

**Scope and limits.** The law is established for hybrid (organic A-site) ABX₃ perovskites with
HSE06 gaps, inside the structural space of HOIP. It fails when fluorides are held out (−0.31), as
do all the laws tested, and for butylammonium (−0.33). It predicts gap differences between
polymorphs better than absolute gaps, which are badly offset when Pb is held out. Black-box
models are more accurate. Part II tests what happens outside this scope.

> **Changed from the first version of this page.** Part I used to lead with a seven-term law and
> compared it with one hand-picked geometric law. The systematic search above is a stricter
> comparison, and it replaces that claim. The earlier outputs remain in `results/phase6/` and
> `results/phase15/`.

**Reproduce Part I** (needs only this repository, under a minute):

```bash
python scripts/letter_numbers.py           # search, held-out tests, short lists -> results/phase15/letter/
python figures/letter/make_letter_figs.py  # Figures 1-2 of Part I               -> figures/letter/
```

---

## Part II · A topological law that failed its own test, and the physical law that took its place

Part I shows a ring-topology term that works inside one dataset. Part II asks whether it,
or anything else, transfers to other datasets, other functionals and other chemistries.
Every decisive test was fixed in advance, with checksums, before the gaps were opened.

<p align="center">
  <img src="figures/bandwidth_law.gif" width="92%" alt="Animation: tilting, stretching and cutting the B-X-B bridges lowers W and, by the frozen law, widens the gap">
</p>

<p align="center">
  <a href="https://yinbao-li.github.io/PV_Bandgap_Law/"><b>▶ Try it yourself: interactive explorer</b></a>
  &nbsp;·&nbsp; drag θ, d and z, and hover over all 2,541 structures
</p>

### The story in four acts

#### 1. A topological law (on one dataset)
This is Part I: on HOIP, the persistence of B–X–B rings, ⟨p⟩, predicts gap differences
between polymorphs, and beats every single hand-crafted geometric descriptor in **50 of 50** data splits.

#### 2. …which failed a sealed test
Before reading a single band gap, we **pre-registered** the test on 698 Alexandria structures
and fixed the laws, coefficients and pass criteria with SHA-256 checksums. On unsealing, the
topological law did no better than geometry (R² 0.11 vs 0.12). Ring persistence alone scored
**R² = −0.25**.

<p align="center"><img src="figures/fig3.png" width="92%" alt="Sealed-test failure of ring persistence and dataset heterogeneity of each effect"></p>

#### 3. Diagnosis: only one effect is shared across datasets
We fitted a random-effects (DerSimonian–Laird) meta-analysis across four datasets computed
with three density functionals: HSE, OptB88vdW and PBE. Ring persistence turned out to be
dataset-specific (I² = 0.94). Only a tight-binding **bandwidth term** had the same slope everywhere:

```math
W = \frac{z}{6}\,\cos^{2}\theta_{\mathrm{BXB}}\left(\frac{d_{\mathrm{BX}}}{3\,\mathrm{\mathring{A}}}\right)^{-2},
\qquad
\Delta E_{g} \approx -1.0\,\mathrm{eV}\times\Delta W
```

Here *z* is the number of B–X–B bridges per B site (0–6), θ<sub>BXB</sub> is the bridge
angle and d<sub>BX</sub> is the B–X bond length. For polymorphs of one composition, the pooled slope is **−0.99 eV**
(95 % prediction interval −1.19 to −0.79, I² = 0.37).

<p align="center">
  <img src="figures/fig4.png" width="92%" alt="The bandwidth term W has a slope of about -1 eV in five datasets, including a sealed set of 235 new polymorphs">
</p>

#### 4. A second pre-registered test, which it passed
We generated **235 new polymorphs** (27 formulas) with MACE relaxations and computed their gaps
with Quantum ESPRESSO PBE. The gaps stayed sealed until the bandwidth law was frozen. The three
hypotheses about the bandwidth law (H1–H3) all passed, and the fourth, about topology, settled
the old question:

| Hypothesis (frozen before unsealing) | Result |
|---|---|
| H1 · polymorph R² of the frozen W + off-centring law, 95 % CI lower bound > 0.20 | **0.416** [0.223, 0.567] |
| H2 · W anti-correlates with the gap within formulas (binomial p < 0.05) | **26 / 27** formulas, p = 2 × 10⁻⁷ |
| H3 · slope inside the development prediction interval [−1.18, −0.80] | **−1.00 eV** [−1.14, −0.86] |
| H4 · does adding a topological term help? | no: ΔR² = −0.13 [−0.17, −0.09], topology *hurts* |

**Beyond the test:**

| Check | Finding |
|---|---|
| Spin–orbit coupling (33 structures) | SOC and scalar-relativistic gap differences correlate at r = 0.991; W slope −1.81 vs −1.75 eV |
| Oxide perovskites ABO₃ (245 structures, pre-registered) | 4/4 hypotheses pass; W reaches leave-one-formula-out R² = 0.45, while ⟨p⟩ reaches −0.01 |
| Measured polymorph pairs | CsPbI₃ γ→δ: predicted +0.77 eV, measured +0.95 eV · CsSnI₃ B-γ→Y: +0.85 vs +1.22 eV |

**The lesson:** a descriptor that wins inside one dataset can still be learning that dataset.
Tests that are fixed in advance and run across datasets separate transferable physics from
dataset-specific signal.

---

---

## Repository map

| Folder | Contents |
|---|---|
| `topo_sr/` | Python package: persistent homology, cycle tokens, geometry, models, QE drivers |
| `scripts/` | Every analysis step, named by study phase (table below) |
| `scripts/data/` | Fetchers for the public datasets |
| `scripts/setup/` | Pseudopotential download, PySR check |
| `figures/` | Part II figure scripts and figures (main Figs 2–6, Supplementary Figs S1–S4, animation) |
| `figures/letter/` | Part I figure script and Figures 1–2 |
| `docs/` | Interactive explorer (GitHub Pages), its data export and the animation script |
| `data/processed/` | Feature tables for every dataset (`unified_*.csv`), HOIP PH/cycle tensors |
| `data/raw/selfcalc_sealed/` | Our 235 polymorphs: CIFs, MACE references, QE-PBE and PBE+SOC gaps |
| `data/raw/*_sealed/` | Targets of the Alexandria halide and oxide test sets |
| `data/literature/` | Measured polymorph gaps for the experimental check |
| `results/phaseN/` | Outputs of each phase, including the frozen pre-registrations |

| Phase | What it does | Main scripts |
|---|---|---|
| 4–6 | **Part I.** Persistent homology and cycle models on HOIP; symbolic distillation | `featurize_ph.py`, `featurize_cycles.py`, `run_phase4.py`…`run_phase6.py`, `consensus_law.py`, `confirm_law.py` |
| 7–8 | First external checks (JARVIS), alignment audits, ring definitions | `jarvis_test.py`, `align_audit.py`, `ringdef_test.py`, `scalefree_test.py` |
| 9 | Cross-dataset development, **pre-registration 1** and the sealed Alexandria test | `dev_cross.py`, `final_prereg.py`, `final_test.py` |
| 10 | Diagnosis of the failure | `diagnose.py`, `channel_test.py` |
| 11 | New sealed set: generation, deduplication, QE-PBE gaps | `gen_sealed.py`, `seal_selfcalc.py`, `qe_calibrate.py`, `qe_sealed_batch.py` |
| 12 | Hierarchical statistics, W sensitivity, **pre-registration 2** | `rework_stats.py`, `rework_wsens.py`, `freeze_prereg_v2.py` |
| 13 | **Sealed test 2** | `final_test_v2.py` (+ `make_dryrun_gaps.py` for the dry run) |
| 14 | Model ceiling, SOC, oxides, measured gaps | `rework_v3.py`, `ceiling_v3.py`, `qe_soc_batch.py`, `soc_analysis.py`, `oxide_test.py`, `exp_check.py` |
| 15 | **Part I.** Geometric-law search, unseen chemistry, polymorph short lists | `letter_numbers.py` (earlier: `confirm_law_cation.py`, `demo_polymorph_ranking.py`) |

## Quick start

```bash
git clone https://github.com/Yinbao-Li/PV_Bandgap_Law.git
cd PV_Bandgap_Law
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Re-run Part II's decisive test.** This needs only the files in this repository:

```bash
python scripts/final_test_v2.py      # sealed test 2 -> results/phase13/final_test_v2.{txt,json}
python scripts/oxide_test.py         # oxide test    -> results/phase14/oxide_test.txt
```

Both scripts first check that they themselves and their sealed inputs still match the
SHA-256 values frozen in the pre-registration. If anything has changed, they stop with an
error instead of reporting a result.

**Verify the pre-registrations yourself:**

```bash
sha256sum results/phase12/preregistration_v2.json   # compare with results/phase12/preregistration_v2.sha256
sha256sum scripts/final_test_v2.py                  # = "analysis_script_sha256" in preregistration_v2.json
sha256sum results/phase14/oxide_prereg.json         # compare with results/phase14/oxide_prereg.sha256
```

On Windows PowerShell use `Get-FileHash <file>` instead of `sha256sum` (it prints the hash in upper case).

> ⚠️ Do **not** re-run `freeze_prereg_v2.py` or `oxide_test.py --freeze`. They would overwrite
> the frozen records. The repository stores files byte-for-byte (see `.gitattributes`) so that
> the checksums still match after a clone on any operating system.

**Other analyses and figures** (development statistics, figures):

```bash
python scripts/rework_stats.py       # hierarchical slopes, LODO, TOST -> results/phase12/
python scripts/rework_v3.py          # five-dataset development        -> results/phase14/
python scripts/soc_analysis.py       # SOC robustness                  -> results/phase14/soc_analysis.txt
python figures/make_figs.py          # main-text Figs 2-6
```

The figures use Arial when its `.ttf` files are placed in `figures/fonts/`. Arial is not
redistributed here; without it, matplotlib falls back to its default font.

**Starting from raw structures.** Persistent homology, new DFT calculations and refetching
the public datasets need the optional stack: `pymatgen`, `ase`, `gudhi`, `torch`, `pysr`,
`mace-torch` and Quantum ESPRESSO 6.7+. They also need the raw data, fetched with
`scripts/data/*.py`; HOIP has to be downloaded by hand from Dryad. Pseudopotentials are not
included either: get SSSP-efficiency into `data/pseudo/`, and run
`python scripts/setup/get_fr_pseudo.py` for the fully relativistic PseudoDojo set used for SOC.

## Data sources and licences

The derived feature tables in `data/` come from the public datasets below. Please cite them
if you reuse the tables.

| Dataset | Functional | Use here | Licence |
|---|---|---|---|
| HOIP, Kim *et al.*, *Sci. Data* **4**, 170057 (2017) | HSE | development | CC0 (Dryad) |
| JARVIS-DFT, Choudhary *et al.*, *npj Comput. Mater.* **6**, 173 (2020) | OptB88vdW | development | NIST public data |
| Materials Project via Matbench `mp_gap`, Dunn *et al.* (2020) | PBE | development | CC BY 4.0 |
| Alexandria, Schmidt *et al.* (2022–2024) | PBE | sealed test 1, development, oxides | CC BY 4.0 |
| New polymorphs (this work) | PBE, PBE+SOC (QE) | sealed test 2 | CC BY 4.0 |

## Status and citation

Both manuscripts are in preparation. Until they are published, please cite the repository:

```bibtex
@misc{li2026pvbandgaplaw,
  author       = {Li, Yinbao},
  title        = {PV\_Bandgap\_Law: pre-registered tests of topological and bandwidth band-gap laws for halide perovskites},
  year         = {2026},
  howpublished = {\url{https://github.com/Yinbao-Li/PV_Bandgap_Law}}
}
```

Code is released under the [MIT licence](LICENSE). Data produced in this work is released
under CC BY 4.0. Third-party data keeps its original licence, listed above.
