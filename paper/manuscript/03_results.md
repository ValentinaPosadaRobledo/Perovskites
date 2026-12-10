<!--
Borrador del artículo (F6.2): sección de Resultados, en inglés. Cada cifra sale de results/:
f3_3_pu/summary.csv, f4_2_stats/{informe.md,h1.csv,h2_*.csv,nadeau_bengio.csv},
f3_6_sensibilidad/informe.md, f3_4_formability/summary.csv, f3_2_prior/summary.csv,
f2_4_baselines/summary.csv, f4_3_shap/<corrida>/summary_*.csv y, para §3.7,
f4_1_holdout/<corrida>/{summary,curve,tpr_by_element,vs_tau}.csv (corrida única del 2026-12-10).
Figuras y tablas: paper/.
-->

# 3 Results

Sections 3.1–3.6 are cross-validated on the train pool (924 compositions, 193 P) with ten
seeds; the confirmatory decisions on H1–H3 are taken there. Section 3.7 reports the single,
descriptive evaluation on the frozen external test set, run once after the preregistration was
frozen.

## 3.1 How much does a random split overestimate performance? (H1)

At the preregistered operating point (nominal recall 0.90 calibrated in the inner loop), the
composition-only PU model recovers 0.895 ± 0.015 of the held-out positives under `random`, with
P(ŷ = 1 | U) = 0.171 (Fig. 1). The same model, with the same threshold rule, recovers 0.852 under
`loeo_A`, 0.847 under `loeo_B`, 0.770 under `cluster` and 0.689 under `family`, while P(ŷ = 1 | U)
stays between 0.150 and 0.190. The inner-loop threshold therefore degrades mainly when a whole
B-element family or a MAGPIE cluster is unseen.

The confirmatory test (Fig. 2a) supports the partition effect in two of the four schemes. The
drop is relevant in `family` (ΔTPR = 0.206, 95 % CI [0.139, 0.273], Holm-adjusted p < 10⁻⁴) and
in `cluster` (0.125 [0.074, 0.173], p < 10⁻⁴), but not in `loeo_A` (0.044 [−0.003, 0.102];
Holm p = 0.082) or `loeo_B` (0.049 [0.002, 0.101]; Holm p = 0.082), whose point estimates fall
just below δ₁ = 0.05. **H1 therefore does not hold across all four schemes**; it is supported
for the two schemes that remove an entire chemical family or cluster. This partial null is
consistent with the extrapolation analysis (Section 2.5): leave-one-element-out schemes keep test
compositions close to the training set in feature space, whereas `cluster` is the only scheme
whose positives all fall in extrapolative groups.

The hull-informed `post_dft` model degrades less (descriptive drops of 0.008, 0.016, 0.053 and
0.113 for `loeo_A`, `loeo_B`, `family` and `cluster`), as expected for a model that sees the
energy above hull of each composition's own perovskite polymorph.

**Robustness.** In every sensitivity run that reports the drop (Fig. 3), it exceeds δ₁ in
`family` and `cluster`. In `loeo_A`, on the same positives as the main analysis, it stays below
δ₁ in every run; it exceeds δ₁ only on the subset of 41 positives outside τ's training table, in
both the main (0.095) and the sensitivity model (0.071), and when the 24 ambiguous compositions are
added as positives (0.061 over 217 P). The size of the drop depends on the operating point: at nominal recall 0.80 the `family`
drop grows to 0.304, and at 0.95 it shrinks to 0.115 (still above δ₁). Replacing GGA/GGA+U by
r2SCAN energies in `post_dft` changes the TPR at fixed P(ŷ = 1) by at most 0.003.

## 3.2 Is the composition model non-inferior to the tolerance factor τ? (H2)

τ < 4.18 recovers 0.922 of the positives, but at a high positive-prediction rate (P(ŷ = 1 | U) =
0.415). At τ's own P(ŷ = 1) in each fold, the PU model is non-inferior to τ only under `loeo_A`
(Δ = +0.018 [−0.019, +0.056]; Holm p = 0.0008). Under `loeo_B` (−0.005 [−0.049, +0.045];
p = 0.071), `family` (−0.056 [−0.135, +0.031]; p = 0.82) and `cluster` (−0.042 [−0.095, +0.014];
p = 0.82) the result is inconclusive (Fig. 2b). **Non-inferiority is not established across the
four schemes.** Following the preregistration, inconclusive results are not read as inferiority
or equivalence.

The main analysis favours τ, which is *in-sample* on the 152 positives that belong to its
training table. On the 41 positives outside that table, the PU model remains non-inferior under
`loeo_A` (+0.024 [0.000, +0.102]), but trails τ under `family` (−0.178 [−0.336, −0.003]) and
`cluster` (−0.118 [−0.219, +0.003]). The comparison at τ's operating point is, however, specific
to a high P(ŷ = 1). At low, screening-relevant rates (P(ŷ = 1) between 0.05 and 0.20, same
compositions), the PU model ranks positives above τ in every scheme (Fig. 4).

**Secondary comparisons with all baselines** (TPR at P(ŷ = 1) = 0.10, Nadeau–Bengio corrected
t-test, Holm within scheme; Table 1). Under `random` the PU model outperforms the energy-above-hull
model (+0.067, Holm p = 0.006), the symmetry-only model (+0.071, p = 0.0009), τ (+0.120,
p = 0.0002), the Goldschmidt window (+0.113, p < 10⁻⁴) and charge neutrality (+0.288, p < 10⁻⁴),
and is indistinguishable from the hull-informed `post_dft` model (−0.015, p = 0.16). Under
`cluster`, no difference survives the Holm correction: the closest are τ (+0.089, Holm p = 0.19)
and charge neutrality (+0.244, p = 0.052). The standard error triples relative to `random`
because `cluster` folds range from 5 to 373 compositions.

## 3.3 Structure, graph models and provenance (H3)

With the MP perovskite structures (criterion A), the graph model recovers 0.935 of the positives
under `random` at the composition model's P(ŷ = 1), an advantage of +0.040 over it (Fig. 5a). The
advantage does **not** shrink when extrapolating: it falls to +0.005 under `loeo_A` and −0.019
under `loeo_B`, but rises to +0.054 under `family` and +0.065 under `cluster`. The confirmatory
contrast is accordingly not met in any scheme (Fig. 5b): D = +0.035 [−0.009, +0.087] under
`loeo_A` (Holm p = 0.35), +0.059 [+0.008, +0.119] under `loeo_B` (p = 0.10), −0.014
[−0.100, +0.070] under `family` (p = 0.73) and −0.025 [−0.073, +0.030] under `cluster` (p = 0.70).
**H3 does not hold in any of the four schemes.**

**Provenance control.** Under `random`, the symmetry-only baseline has no advantage over the
composition model (−0.003; ratio to the graph's advantage −0.07), so the preregistered provenance
rule is not triggered. Structure alone is nonetheless informative: the symmetry-only baseline,
which sees only the space group and crystal system, already reaches TPR 0.896 under `random` at
P(ŷ = 1 | U) = 0.126, matching the energy-above-hull model (0.895 at 0.154), and under `family` and
`cluster` it also gains over the composition model (+0.030 and +0.045), much like the graph.

**Without provenance (S3, exploratory).** When every composition is given an ideal cubic
prototype, the graph model is below the composition model in every scheme: −0.048 under `random`,
−0.140 under `loeo_B`, −0.263 under `family` and −0.167 under `cluster`. Its disadvantage grows
when extrapolating (D = +0.092 [+0.029, +0.149], +0.215 [+0.081, +0.334] and +0.119
[+0.065, +0.179] for `loeo_B`, `family` and `cluster`). Read together with the symmetry baseline,
this suggests that the graph's edge with MP structures rests largely on distinguishing relaxed,
tilted experimental structures from idealised hypothetical ones rather than on transferable
chemistry. This interpretation is exploratory: the preregistered rule looks only at `random`,
where the symmetry baseline shows no advantage, and does not capture it.

In Gu et al.'s own data the situation differs: a symmetry-only baseline reaches TPR 0.30–0.39 and
an element-only baseline 0.81 at their P(ŷ = 1 | U), against 0.957 for their graph model. There,
much of the separation comes from the chemistry with which P and U were assembled (61 % of their
positives have X ≠ O, F, against 9 % of the unlabelled).

## 3.4 Formability is not synthesisability

On 73 synthesised non-perovskite ABO₃ oxides — true negatives for the narrower question of
perovskite formability — the PU model, scored out of fold under `family`, has a false-positive
rate of 0.308 [0.296, 0.321] and separates known perovskites from these negatives with ROC-AUC
0.750 (Table 2). τ achieves a lower FPR (0.288) and higher AUC (0.872), but it was fitted on part
of these compounds: its FPR is 0.188 on those in its training table and 0.556 on the rest. The
Goldschmidt window (FPR 0.394, AUC 0.782) is intermediate, and charge neutrality does not
discriminate (FPR 0.944, AUC 0.515). Most confusions are hexagonal polytypes and chain structures
with large A cations.

## 3.5 Class prior

The class prior among the unlabelled is π_U = 0.167 by Elkan–Noto (c = 0.613) and 0.104 by TIcE
(c = 0.719), with variants spanning 0.09–0.18 (Table 3), i.e. between 65 and 134 hidden perovskite
formers among the 731 unlabelled compositions. Because SCAR does not hold, these values are
descriptive and none of our metrics depend on them.

## 3.6 What does the composition model use?

For the final model of each seed — gradient boosting was selected in all ten — two groups carry
38 % of the mean absolute SHAP value (Fig. 6, Table 4): the indicator that t and μ are undefined
(20 %), which marks compositions without a charge-balanced assignment (287 U, no P), and the
Goldschmidt tolerance factor t (18 %; mean SHAP +0.61 log-odds on P and −0.49 on U). With the
"compound possible" ionic feature (7 %), about 27 % of the importance encodes charge balance,
which is composition-derived and available before synthesis. The ranking is stable across seeds:
the mean Spearman correlation over the 45 seed pairs is 0.95 for groups (minimum 0.90) and 0.94 for
features, and the four leading groups and features are the same in all ten seeds. Below them the
ranking of individual MAGPIE statistics varies (top-10 Jaccard 0.73), as expected for correlated
features, which is why we summarise by group.

Adding τ as a feature (sensitivity 14) raises the TPR on all positives by +0.045 under `family`
and +0.033 under `cluster`, partly *in-sample*. On the 41 positives outside τ's training table
the gain persists (+0.056 and +0.049) at unchanged P(ŷ = 1 | U): τ carries chemical information
that MAGPIE, t and μ do not capture when extrapolating to new families.

## 3.7 External validation on held-out B elements

The frozen test set (126 compositions, 33 P and 93 U, with B ∈ {Mn, Mo, Pd, Zr, Np, Th, Bi, Ge})
was scored once with the final models of each seed, the thresholds fixed in the inner loop and no
refitting. Following the preregistration, this evaluation is descriptive: it does not re-decide
H1–H3. Intervals are from a hierarchical bootstrap over B elements.

At the preregistered operating point, the composition-only PU model recovers 0.885 ± 0.019 of
the held-out positives (95 % CI [0.826, 0.946]) at P(ŷ = 1 | U) = 0.201; the hull-informed model
recovers 0.897 at 0.127. The preregistered expectation was a TPR comparable to the
cross-validated `family` (0.689) and `loeo_B` (0.847) values. The interval overlaps that range,
but the point estimate lies above it. Two factors explain much of the gap. Half of the held-out
positives are manganites (16 of 33), all recovered, a family whose A-site analogues are well
represented in the train pool. The threshold is also somewhat more permissive on this set
(P(ŷ = 1 | U) = 0.201, against 0.150–0.171 in cross-validation).

As in cross-validation, TPR alone does not rank models: τ < 4.18 recovers all 31 positives on
which it is defined, but at P(ŷ = 1 | U) = 0.394, and random scoring reaches 0.882 by flagging
89 % of the unlabelled. At equal P(ŷ = 1) (Fig. 7a), the PU model has the highest TPR up to
P(ŷ = 1) = 0.30: at 0.20 it recovers 0.673 of the positives, against 0.482 for the
energy-above-hull model, 0.465 for τ, 0.470 for the symmetry-only model and 0.223 for random
scoring. At τ's own positive rate, the preregistered comparison gives Δ = −0.013 [−0.039, 0.000]
on 31 positives, within δ₂. Both models are nearly saturated at that rate; the result is
consistent with non-inferiority but is not a test of H2, which was decided in cross-validation.

The failures are concentrated in two B elements (Fig. 7b). Neither of the two Bi-site
perovskites — Bi⁵⁺ or mixed-valence compounds without an analogue in the train pool — is recovered
by any composition-based model, and τ is undefined for them; only the hull-based baselines flag
them. Of the four Ge-site perovskites, the PU model recovers 0.55 on average and τ all four. All
other elements (Mn, Zr, Mo, Np, Pd, Th) are fully recovered, although four of them have a single
positive.

Of the 93 held-out unlabelled compositions, 14 exceed the threshold in all ten seeds; the
highest-ranked are NdZrO₃, CdZrO₃, NaMoO₃, KNpO₃, EuMoO₃ and PbMoO₃. The full ranking is
kept in the project repository as a list of candidates, not as predictions validated by the test set.

<!--
Figuras y tablas (paper/figures, paper/tables; versiones _es para la tesis), numeradas por orden de
primera cita (fijado el 2026-12-10):
Fig. 1 fig_tpr_by_scheme · Fig. 2 fig_h1_h2_confirmatory · Fig. 3 fig_sensitivity_h1 ·
Fig. 4 fig_tpr_at_fixed_ppr · Fig. 5 fig_h3_graph · Fig. 6 fig_shap_groups · Fig. 7 fig_holdout ·
Fig. S1 fig_h2_delta_tau (complemento de la Fig. 4, material suplementario) ·
Tabla 1 tab_nadeau_bengio · Tabla 2 tab_formability · Tabla 3 tab_prior · Tabla 4 tab_shap_features.
-->
