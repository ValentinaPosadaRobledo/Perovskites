<!--
Borrador del artículo (F6.2): sección de Métodos, en inglés. Fuentes: docs/preregistro.md
(fijado antes de entrenar) e informes de results/ (F1–F4). Citas con claves de
paper/references.bib ([@clave]); todas están en el .bib desde el 2026-12-01.
Cifras sin redondeo libre: cada una sale de un informe o de un summary.csv versionado.
-->

# 2 Methods

All analysis rules — the positive-label definition, partition schemes, operating point,
hypotheses H1–H3 with their margins, and statistical tests — were fixed in a preregistration
before any PU model was trained (decision rules on 13 November 2026, before data download;
remaining parameters on 13–14 November, before training). Deviations are listed in
Section 2.9.

## 2.1 Data and labels

**Source.** We queried the Materials Project (MP) [@jain2013materials] database
version 2026.09.28 for all ordered, stoichiometric ABO₃ oxides (anonymous formula ABC₃ with O
on the 3-fold site), excluding deprecated entries and GNoME-only candidates, which yielded
2,563 entries. Thermodynamic quantities were taken from a single functional (GGA/GGA+U, via
the MP `thermo` endpoint); r2SCAN was used only in a sensitivity analysis. Package versions,
query parameters and SHA-256 hashes of every raw file are recorded in `data/MANIFEST.json`.

**Perovskite identification by connectivity.** An entry is classified as a perovskite if its
BO₆ octahedra share only corners, every bridging O links exactly two B cations, the minimum
B–O–B angle is ≥ 135°, and the A site has a CrystalNN [@pan2021crystalnn; @ong2013pymatgen]
coordination number of 8–12 (for lone-pair A cations — Bi, Pb, Sn, Sb, Tl, Hg — at least 8 O
within 3.3 Å suffices). Polyanionic compounds are excluded and hexagonal 2H/4H/6H polytypes are
classified separately. Of 2,563 entries, 1,244 were perovskites (329 experimental), 255
borderline, 63 hexagonal polytypes, 390 polyanions and 611 non-perovskites. Connectivity
largely agreed with structural similarity to the cubic prototype (1,164 of 1,244 perovskites
matched it), but the two criteria disagree on distorted and borderline cases, which is why
connectivity is the primary criterion. One author reviewed 59 borderline cases by hand;
agreement with the automated rule on the 42 decisive cases was 42/42 (Clopper–Pearson 95 % CI
0.92–1.00).

**Composition-level labels.** Labels are assigned per reduced composition. A composition is
**positive** (P) if at least one of its perovskite polymorphs has an experimental record
(`theoretical == False` in MP, cross-checked against its ICSD identifiers);
**synthesised non-perovskite** if it is experimentally known only in non-perovskite
structures; and **unlabelled** (U) otherwise. Synthesised non-perovskites are neither P nor
U; they are used only for the formability check (Section 2.7). Twenty-five compositions
synthesised without firm perovskite evidence were labelled *ambiguous* and excluded from P and
U (included as P in a sensitivity analysis). The final PU set contains 1,050 compositions
(226 P, 824 U; labelled prevalence 21.5 %). Two sensitivity flags are kept rather than
removed: high-pressure or metastable phases, and ambiguous oxidation states.

**Frozen external test set.** Before any modelling, we froze a group-defined holdout: every
composition whose B element belongs to a reserved set (Mn; Mo, Pd, Zr; Np, Th; Bi, Ge),
chosen with a fixed seed by stratifying on B-element family to cover ~10–15 % of the
positives. The holdout contains 126 compositions (33 P, 14.6 % of the positives); its
canonical SHA-256 is recorded in the preregistration. All training, tuning and cross-validation
use the remaining **train pool of 924 compositions (193 P, 731 U)**. The holdout is read only
through a guarded loader, and a static test forbids any training module from referencing it.

## 2.2 Features

**`pre_dft`** (composition only): the full MAGPIE set [@ward2016magpie] (elemental
property statistics, stoichiometry, valence-orbital and ionic features) plus the Goldschmidt
tolerance factor t and the octahedral factor μ, computed with the oxidation-state assignment
and Shannon radii [@shannon1976radii] of Bartel et al. [@bartel2019tolerance]. The tolerance factor τ of the same
work is **not** included in the main family, because τ was fitted on a table that contains 152
of our 193 positives; it is added in a sensitivity analysis. t and μ are undefined for 287 U
(and no P) that admit no charge-balanced assignment; they are median-imputed with a missing-value
indicator inside the pipeline.

**`post_dft`**: `pre_dft` plus the energy above hull and formation energy of the
lowest-energy *perovskite* polymorph of each composition (GGA/GGA+U), defined only for the 780
compositions of the train pool that have such a polymorph (193 P, 587 U). Because the MP convex
hull is partly defined by ICSD-derived phases and hypothetical entries are often unrelaxed
prototypes, `post_dft` is reported as a hull-informed upper bound, not as a deployable
synthesisability model. A feature audit confirmed that no feature is derived from the label or
from post-synthesis information.

## 2.3 Baselines

All baselines are evaluated on the same folds: τ < 4.18 [@bartel2019tolerance] (an external
threshold; *in-sample* on the compounds of its training table); the Goldschmidt window
0.825 < t < 1.059 (Bartel's optimised window; 0.8 < t < 1.0 as sensitivity); E_hull ≤ 0.05
eV/atom of the perovskite polymorph; a logistic model on E_hull alone; a logistic model on the
space group and crystal system of the same MP entry used by `post_dft` (the structure-provenance
control); charge neutrality with ICSD-observed oxidation states; and a random classifier.

## 2.4 PU model

We use PU bagging [@mordelet2014bagging]: each of 20 bags contains all positives of the training
fold and an equal number of unlabelled compositions drawn with replacement; the score of a new
composition is the mean predicted probability over bags. The base learner — random forest (25
trees) or gradient boosting (50 trees, learning rate 0.1) — and its hyperparameters are chosen
in the inner loop (Section 2.5) from a fixed budget of 15 configurations per seed, sampled
without replacement from a joint grid. All preprocessing (median imputation with indicators,
removal of constant columns) is fitted inside a scikit-learn [@pedregosa2011sklearn] `Pipeline` on the training fold
only. With 20 bags the ranking of scores matches that of 100 bags (Spearman 0.996–0.998).

**Class prior.** The prior π is estimated with Elkan–Noto [@elkan2008learning] and TIcE
[@bekker2018tice], with variants as sensitivity. It is reported for context only: none of our
metrics require π, and all estimators assume SCAR, which does not hold here.

## 2.5 Partition schemes, nested cross-validation and seeds

We evaluate seven schemes, always reported separately together with their group-size
distributions:

| Scheme | Definition | Folds (seed 0) | Role |
|---|---|---|---|
| `random` | 5-fold random over compositions | 5 | leakage reference |
| `group_system` | GroupKFold by A–B system | 5 | diagnostic |
| `loeo_A` | leave one A element out | 69 (38 without positives) | confirmatory |
| `loeo_B` | leave one B element out (B with < 5 positives merged by family) | 16 | confirmatory |
| `family` | leave one B family out (3d; 4d/5d; 4f/5f; main group) | 4 | confirmatory |
| `cluster` | LOCO-CV, k-means (k = 5) on standardised MAGPIE [@meredig2018] | 5 | confirmatory |
| `temporal` | positives first characterised from 2009 onwards held out | 1 | extension |

In ABO₃ every A–B chemical system contains exactly one composition, so `group_system` is
identical to `random` by construction. We used our own implementation rather than MatFold
[@witman2025matfold] because the latter offers no A-/B-site, B-family, k-means or temporal
splits and assumes one structure per entry, whereas our labels are per composition.

**Do the group schemes extrapolate?** Following Li et al. [@li2025ood], for each test
composition we computed the distance to its nearest training composition in standardised
MAGPIE space (PCA to 95 % variance, fitted on the training fold); a group is *extrapolative* if
its median distance exceeds the 95th percentile of distances under `random`. Only `cluster`
places all its positives in extrapolative groups; `loeo_A` (0 %), `loeo_B` (12 %) and `family`
(25 %) are, by the preregistered rule, schemes of *weak extrapolation*. The conclusion holds
without PCA.

**Nested cross-validation and operating point.** In each outer fold, a 3-fold stratified
inner loop produces out-of-fold scores for every training composition. For each candidate
configuration the threshold t* is the 10th percentile of the inner out-of-fold scores of the
positives (nominal recall 0.90); the configuration with the lowest inner P(ŷ = 1) at t* is
selected, refitted on the whole outer training fold, and t* is applied unchanged to the outer
test fold.

**Seeds.** Ten seeds (0–9). From each seed, `numpy.random.SeedSequence(seed).spawn(3)` gives
independent streams for fold assignment, PU sampling and model initialisation; every task
extends the spawn key with (scheme, fold, candidate), so results do not depend on execution
order. In leave-one-group-out schemes folds are deterministic and seeds affect only bagging and
models. Every run records its commit, configuration hash, package versions, lock-file hash and
timings, and refuses to run on a dirty working tree.

## 2.6 Metrics

The primary metric is the **true-positive rate (TPR) on held-out positives at the operating
point**, micro-aggregated over folds, reported together with P(ŷ = 1 | U) as a control.
Comparisons between models with thresholds of different origin are made at **equal
P(ŷ = 1)** in each test fold: the comparator is thresholded to match the reference's
positive-prediction rate, with tied blocks of scores entering fractionally (the expected value
under random tie-breaking). Secondary metrics are the TPR at fixed P(ŷ = 1) ∈ {0.05, 0.10,
0.20}, full TPR–P(ŷ = 1) curves, and the Lee–Liu score [@lee2003weighted] used only to rank
configurations, since it assumes SCAR. Accuracy, F1 and ROC-AUC computed with U as negatives
are reported only as lower bounds.

## 2.7 Hypotheses and statistical tests

The unit of analysis is the positive composition. For each positive c, h_M,e(c) is the fraction
of the ten seeds in which model M recovers c under scheme e; the mean of h over positives equals
the micro-aggregated TPR. All contrasts are paired by composition. The four confirmatory schemes
are `loeo_A`, `loeo_B`, `family` and `cluster`; both margins are δ₁ = δ₂ = 0.05 in absolute TPR.

- **H1 (partition effect).** ΔTPR_g = mean_c[h_random(c) − h_g(c)] for the PU `pre_dft`
  model. A scheme meets the criterion if its two-sided bootstrap p-value, Holm-adjusted over the
  four schemes [@holm1979simple], is < 0.05 **and** ΔTPR_g ≥ δ₁. H1 holds globally if all
  four schemes meet it (intersection–union).
- **H2 (non-inferiority to τ).** Δ_g = mean_c[h_PU,g(c) − h_τ,g(c)] at τ's own P(ŷ = 1), over
  positives with τ defined. Non-inferiority in a scheme if the one-sided p-value of
  H₀: Δ_g ≤ −δ₂, Holm-adjusted, is < 0.025; globally if it holds in all four. The main analysis
  includes the compounds of τ's training table, where τ is *in-sample* (favouring τ); a
  sensitivity analysis excludes them.
- **H3 (graph versus composition).** See Section 2.8.

**Hierarchical bootstrap.** B = 10,000 resamples with percentile intervals: chemical units
are resampled with replacement (the A element in `loeo_A`, the B element otherwise, stratified
by family in `family`), then positives within each selected unit. Each hypothesis × scheme has
its own random stream derived from a dedicated bootstrap seed. A bootstrap p-value of 0 is
reported as < 1/B. A preregistered power calculation (before data) gave 0.71–0.95 power to
detect a true drop of 0.10 and moderate power for H2; inconclusive results are reported as
such, not as inferiority or equivalence.

**Secondary comparisons.** Within `random` and `cluster` (repeated CV with random folds), the
PU `pre_dft` model is compared with each baseline on the TPR at P(ŷ = 1) = 0.10 per fold, over
the compositions scored by both models, with the Nadeau–Bengio corrected resampled t-test
[@nadeau2003inference] and Holm within each scheme. The pairs and metric were fixed after
seeing the cross-validation results but before computing these tests (Section 2.9).

**Formability check.** Synthesised non-perovskite ABO₃ oxides (our labelling plus the
negatives of Bartel et al. [@bartel2019tolerance]; 73 in the main set after removing conflicts
and reserved B elements; polyanions reported apart) are true negatives for the narrower
question of perovskite *formability*. We report the false-positive rate of each model on them
and the ROC-AUC between known perovskites and these negatives.

**External validation.** The frozen test set is evaluated once and descriptively; H1–H3 are
not re-decided on it, since with 33 positives the 95 % interval of a TPR near 0.8 is about ±0.14.
Before unlocking it, the final model of each seed was fitted on the whole train pool with the
same inner loop (configuration and threshold at nominal recall 0.90), and the thresholds,
selected configurations and model hashes were committed. The test compositions were then
scored with those models and thresholds, unchanged. We report the micro-aggregated TPR and
P(ŷ = 1 | U) (mean and SD over seeds), 95 % intervals from a hierarchical bootstrap over the
eight reserved B elements (stratified by family; B = 10,000), the TPR per B element, TPR–P(ŷ = 1)
curves for all models, and the PU-versus-τ difference at τ's P(ŷ = 1). The `post_dft` model and
the DFT-based baselines are applied only to test compositions with an MP perovskite entry; the
graph model is not evaluated on this set. The preregistered expectation, not a decision rule,
was a TPR comparable to the cross-validated `loeo_B` (0.847) and `family` (0.689) values.

**Sensitivity analyses.** Fourteen preregistered analyses, ten of them as separate runs with
all seeds and compared with the main analysis paired by composition: without high-pressure or
metastable phases; without ambiguous oxidation states; r2SCAN instead of GGA/GGA+U (descriptive,
173 compositions); B–O–B ≥ 140°; small `loeo_B` groups unmerged; nominal recall 0.80 and 0.95;
only charge-balanceable U; sites A/B assigned by size; ambiguous compositions as P; and `pre_dft`
plus τ (evaluated in full and only outside τ's training table). The remaining ones (class-prior
methods, formability check, H2 without Bartel's compounds, S1 without PCA) are part of the
analyses above.

**Interpretability.** For the final PU `pre_dft` model of each seed (trained on the whole train
pool with the same protocol), we computed exact path-dependent TreeSHAP [@lundberg2020trees] on the raw output of each bag and averaged over bags, checking additivity
(base value + Σ SHAP reproduces the averaged output to < 3 × 10⁻¹⁵). Importances are reported
per feature and per group (the six statistics of a MAGPIE elemental property together; t, μ and
the missing-value indicator separately), with stability across seeds measured by Spearman
correlation of rankings over the 45 seed pairs and by top-k overlap.

## 2.8 Graph model (H3)

We re-evaluate the crystal-graph model of Gu et al. [@gu2022perovskite] in an isolated
environment, with their code. Its published inference was reproduced exactly with the released
weights (scores within 10⁻⁶; ensemble TPR 0.957 on their split), and deduplicating their random
split by composition changed the TPR by only +0.004 [−0.001, +0.010] (S2), so leakage between
polymorphs does not explain their result.

**Training protocol (fixed before training any graph model on the train pool).** The same
architecture and hyperparameters as Gu et al. — a graph convolutional network with 64 atom
features and one convolution, on graphs built with their code (7 Å neighbour radius), Adam with
learning rate 10⁻³, batch size 512 and 50 epochs, keeping the epoch with the best validation
ROC-AUC — trained **from scratch**, without their weights pretrained on MP data, so that no DFT
information enters a comparison with a composition-only model. Each outer fold uses PU bagging with
20 bags, as the composition model: all training positives and the same number of unlabelled
compositions drawn with replacement, with 10 % of each class held out for validation; the test
score is the mean over bags. There is no inner loop: H3 compares models at the composition
model's P(ŷ = 1) in each fold (Section 2.6), so only test scores are needed. Seeds follow the
same `SeedSequence` scheme, so A and S3 share the same random draws.

**Structures.** (A, confirmatory) the lowest-energy perovskite MP entry of each composition — the
entry used by `post_dft` and the symmetry-only baseline — available for 780 compositions (193 P,
587 U); 49 of the 990 outer folds contain no such composition in test and are skipped. (S3,
exploratory) an ideal cubic Pm-3m prototype for all 924 compositions, with A at (0, 0, 0), B at
(½, ½, ½), O on the face centres and a = 2(r_B + 1.40 Å) from the Shannon radius of B used by t;
where t is undefined (343 compositions, 342 of them U), a is the train-pool median (4.08 Å). S3
removes the provenance of the structure: every composition gets an equally idealised geometry.

**Execution.** All runs used one NVIDIA RTX 4090 with PyTorch 2.15.0 in deterministic mode
(`torch.use_deterministic_algorithms`), 10 seeds, 941 folds for A and 990 for S3, in 5.6 h. Without
deterministic mode two runs of the same fold differed by up to 0.027 in score; with it they are
identical. Across devices, scores differ by up to 0.006 between two GPUs and 0.024 between GPU and
CPU, so the device is recorded with the run.

**Analysis.** For each positive c, D(c) = [h_graph,random(c) − h_PU,random(c)] −
[h_graph,g(c) − h_PU,g(c)], with the graph thresholded at the composition model's P(ŷ = 1) in each
fold and the composition model restricted to the same compositions. D > 0 means that the graph's
advantage shrinks when extrapolating. As for H1 and H2, we use the hierarchical bootstrap and Holm
over the four confirmatory schemes; a scheme meets the criterion if D > 0 with Holm-adjusted
p < 0.05. **Provenance control:** the same contrast is computed for the symmetry-only baseline, and
the preregistered rule states that if, under `random`, that baseline reaches ≥ 50 % of the graph's
advantage over the composition model, the graph's advantage is interpreted as possibly due to
structural provenance. S3 is reported with the same contrast and intervals, without a decision or
Holm correction.

## 2.9 Deviations from the preregistration

- 20 bags instead of 50 (computational cost; decided before analysing PU results; 20 vs 50
  bags changed the TPR by +0.001 on 100 outer folds).
- The preregistration is frozen after the cross-validation results and before opening the
  holdout; the confirmatory rules (Sections 2.6–2.7) are dated in the version history before
  data download and did not change. The protocol of the external evaluation (Section 2.7) was
  specified on 7 December 2026, after the cross-validation results and before unlocking the
  test set.
- The preregistration was planned for deposit on OSF. It was instead frozen as a git
  tag and public GitHub release (`preregistro-v1`, 10 December 2026, 01:57 UTC) of the project
  repository, before the test set was unlocked; the frozen text and its PDF are archived with
  the code in the project repository.
- On 10 December 2026, before the external evaluation, a file-inspection command printed the
  header and two rows of the frozen test-set file (two unlabelled compositions with B = Mn and
  Pd). The final models, thresholds and hashes had already been committed and were not changed;
  the exposure is recorded in the preregistration's deviation log.
- Exploratory control S3 for H3 and the graph-model protocol (from scratch, no inner loop, 20
  bags) were added before training any graph model on the train pool.
- Pairs and metric of the Nadeau–Bengio comparisons were specified after seeing F3.3 and before
  computing them.
- SHAP: path-dependent instead of interventional TreeSHAP, because the latter is not additive
  for gradient-boosting bags.

<!--
Referencias añadidas a paper/references.bib el 2026-12-01 (Crossref; Holm y scikit-learn sin DOI,
volumen y páginas por confirmar). Clopper–Pearson se cita como método estándar, sin referencia.
-->
