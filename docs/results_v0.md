# First results (v0, December 2026)

Reproduce with `PYTHONPATH=src python scripts/run_baselines.py` (seed 0). The numbers come from `results/`.
These are working notes for the team, to be rewritten in our own words before any report.

## 1. Data actually gathered

| Class | Theoretical entries (groups) | Experimental spectra (groups) |
|---|---|---|
| graphene (C) | 3 (only one, `mc_577`, is graphene; the other two are other carbon structures) | 0 |
| h-BN (BN) | 3 (one 2-atom h-BN, two other BN structures) | 0 |
| MoS₂ | 2 | **553 (2 devices)** |
| WS₂, MoSe₂, WSe₂ | 2 each | 0 |
| graphite | 0 (bulk, not in a 2D database) | 0 |
| other materials | 3,487 | 0 |

The experimental stream covers one material only, and the theoretical stream has 2-3 entries per core
class, often different polymorphs under the same formula.

## 2. Computed vs measured frequencies (`results/computed_vs_measured_modes.csv`)

| Material | Computed strong modes (cm⁻¹) | Typical measured (cm⁻¹) |
|---|---|---|
| graphene | G 1443 | 1582 (**−9 %**) |
| h-BN | 1356 | 1366 |
| MoS₂ | 361/366 (E′), 396 (A1′), 277 | 385, 405 |
| WS₂ | 340, 403 | 356, 418 |
| MoSe₂ | 233, 275 | 242, 287 |
| WSe₂ | 236-239 | 250 |

The offset depends on the mode (MoS₂: −6 % for E′, −2 % for A1′), so no single correction factor fixes it.
Relative intensities also differ: computed E′ is weak, while measured E′ ≈ A1′. The C2DB spectrum of
MoS₂ shown in our Cahier v2 (384/408 cm⁻¹) is much closer to experiment. The database choice matters.

## 3. Group 3-fold CV on computed spectra (unseen material entries)

Each computed entry → 40 synthetic spectra (target classes) or 2 (300 random "other" entries).
1,160 spectra, 314 groups. All copies of an entry stay in the same fold.

| Model | macro-F1 | macro-F1 (6 target classes only) | accuracy |
|---|---|---|---|
| majority | 0.10 | 0.00 | 0.52 |
| Random Forest | 0.22 | 0.14 | 0.56 |
| KNN (PCA 40, cosine) | 0.31 | 0.25 | 0.54 |
| **SVM RBF (PCA 60)** | **0.33** | 0.28 | 0.53 |

Error analysis (SVM confusion matrix, `results/figures/confusion_theoretical.png`):
- graphene F1 0.74, MoSe₂ 0.44, WSe₂ 0.42; MoS₂, WS₂ and h-BN ≈ 0.
- h-BN is predicted as graphene: both computed spectra have a single strong peak at 1356 vs 1443 cm⁻¹.
- Most TMD test entries go to "other": a model trained on one polymorph does not recognise another
  polymorph with the same formula. With 2 entries per class, "unseen entry" means "unseen structure".

## 4. Transfer: trained on computed spectra, tested on measured MoS₂ (553 spectra, 2 devices)

| Model | predicted MoS₂ |
|---|---|
| majority, Random Forest | 0 % |
| SVM | 20 % |
| **KNN** | **70 %** |

This is fragile. With a weaker ALS baseline (the stiffness wasn't adapted to the 0.3 cm⁻¹ grid), KNN
fell to 21 %. Preprocessing choices change the transfer result a lot.

Library matching (cosine against all 3,501 computed spectra, frequency scale 0.96-1.08): MoS₂ is
**never in the top 5** (60 queries). Materials with many peaks in the 350-420 cm⁻¹ window score higher.
Matching against the full library is not usable with this database as it stands.

## 5. Robustness (held-out computed entries, `results/figures/robustness_theoretical.png`)

- Intensity scaling (×0.01 to ×100): no effect, because normalisation removes it.
- Shift: KNN macro-F1 drops from 0.41 to 0.26 at ±5 cm⁻¹ and to 0.20 at ±20 cm⁻¹.
- Noise: SVM holds up to 5 % noise (0.38) and collapses at 10-20 %. KNN degrades from 2 % noise.

## 6. What this suggests (to discuss with Dr Ayari)

1. Use C2DB (polarisation-resolved, closer to experiment for MoS₂) or her own calculations as the main
   theoretical source. Ask which code/functional her calculations use.
2. We need experimental spectra for every class (graphene with D band, h-BN, WS₂, WSe₂, MoSe₂). Use
   digitized figures, flagged as such, and ask her for measured spectra.
3. Agree on what a "class" is: formula (all polymorphs) or a specific phase (2H monolayer)? Our
   current labels mix phases.
4. Agree on what a "group" is for computed data: one entry, or one database?
5. Mode-dependent frequency offsets mean a single scale factor doesn't help. Should we learn a
   correction from experimental data, or rely on peak-position features with tolerances?
6. Carbon indicator: works on synthetic spectra (I(D)/I(G) = 0.81 recovered for an input of 0.8). We
   need real graphene spectra at a known laser wavelength.
