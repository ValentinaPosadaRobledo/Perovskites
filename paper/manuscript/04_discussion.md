<!--
Borrador del artículo (F6.2): Discusión y conclusiones, en inglés. Cada cifra procede de
03_results.md o de los informes de results/ (f3_3_pu, f4_1_holdout, f4_2_stats, f4_4_ranking,
f3_5_gu). Las desviaciones del preregistro están en 02_methods.md §2.9.
-->

# 4 Discussion

## 4.1 Where a random split misleads, and where it does not

The headline result is not a uniform overestimate. Under the preregistered operating point, a
random split overstates the recovery of unseen positives by about 0.21 when an entire B-element
family is held out and by 0.13 for a MAGPIE cluster, but by less than δ₁ = 0.05 when a single A
or B element is held out. The partial null for H1 is informative rather than a failure of the
design. In ABO₃ oxides, removing one element leaves its chemical neighbours — the other
lanthanides on the A site, the other 3d metals on the B site — in the training set, and the
distance analysis shows that leave-one-element-out schemes place few or no positives in
extrapolative groups. They test interpolation between close analogues, just as Li et al.
[@li2025ood] found for many out-of-distribution benchmarks. Only the cluster scheme places all
its positives in extrapolative groups, and only the family and cluster schemes reveal the loss.

Two practical consequences follow. First, a group split is not automatically an extrapolation
test: the claim should be checked with a distance criterion, as here, before it is made. Second,
the operating point matters. The threshold calibrated in the inner loop at nominal recall 0.90
holds under `random` and leave-one-element-out, but its realised recall falls to 0.69 on unseen
families while the positive rate on the unlabelled set barely moves. A practitioner who fixes a
threshold on random cross-validation and applies it to new chemistry will recover fewer
synthesisable compositions than expected, without any warning sign in P(ŷ = 1 | U).

The external test set adds a caution of a different kind. Defined by eight reserved B elements,
it behaves more like the element-wise schemes than like the family scheme: the TPR (0.885) lies
above the preregistered expectation, largely because half of its positives are manganites with
many A-site analogues in training. Its two failures are instructive. No composition model
recovers the two Bi-site perovskites, whose Bi⁵⁺ or mixed-valence chemistry has no counterpart
in the train pool; and only about half of the Ge-site perovskites are recovered, all of which
τ flags. A single held-out
TPR averages over chemically very different groups and can hide such failures; per-group
reporting, with the number of positives in each group, should accompany it.

## 4.2 Simple descriptors are strong, but must be compared fairly

At its own threshold, τ recovers 0.92 of the cross-validated positives and all held-out
positives on which it is defined. This is mostly a consequence of its operating point: τ < 4.18
flags about 40 % of the unlabelled compositions as perovskite formers, roughly twice the rate of
the PU model. At τ's positive rate, the composition-only PU model is non-inferior to τ only
under leave-one-A-element-out; the other schemes are inconclusive, and outside τ's own training
table the PU model trails τ when whole families are held out. At low, screening-relevant
positive rates (5–20 %), the PU model ranks positives above τ in every scheme and on the
external test set (0.67 against 0.47 at P(ŷ = 1) = 0.20). Adding τ as a feature improves the
PU model under `family` and `cluster` even outside τ's training table. τ thus carries chemical
information that composition statistics do not, but by itself it is a coarse screen.

Comparisons with τ in the literature have used different subsets and thresholds
[@gu2022perovskite]. Our results show why this matters: the sign of the comparison depends on
the positive rate at which it is made, and on whether the compounds τ was fitted on are included.
Comparisons should be made at equal P(ŷ = 1), on the same compositions, and with τ's
*in-sample* compounds marked.

The same applies to the hull. The hull-informed model is close to the composition model at low
positive rates and degrades less when extrapolating, but its advantage is not a clean
measurement of synthesisability. The Materials Project hull is partly defined by the
experimental phases themselves, and hypothetical entries are often unrelaxed prototypes. We
therefore report it as an upper bound informed by the hull, next to a hull-only baseline that
already reaches a TPR of 0.895 under `random`.

## 4.3 Structural provenance

The most consequential control in this study is the simplest. A baseline that sees only the
space group and crystal system of the Materials Project structure recovers as many positives as
the energy above hull (0.896 against 0.895 under `random`) at a lower positive rate. Experimental
structures are relaxed, tilted and of lower symmetry; hypothetical ones are often ideal cubic
prototypes. Structure provenance alone, independently of the chemistry, therefore separates
positives from unlabelled compounds. The graph model's advantage over the composition model
did not shrink when extrapolating (H3 not supported in any scheme), and the symmetry baseline
gains over the composition model in the same schemes as the graph. With idealised prototypes
for every composition (S3), the graph falls below the composition model in all schemes. The
preregistered provenance rule, which looks only at the random split, did not trigger. Taken
together, however, these controls suggest that much of the graph's edge with database structures
rests on recognising the provenance of the structure rather than on transferable chemistry.

This is not a criticism of graph models as such, but of how they are evaluated. A structure
model can only predict the synthesisability of a hypothetical compound from a structure that
someone has proposed, and that structure will usually be a prototype. Structure-based
synthesisability models should be evaluated with a symmetry-only baseline and with prototype
inputs for all compounds, as Davariashtiyani et al. [@davariashtiyani2024bias] argued for data
assembled from mixed sources. In Gu et al.'s own perovskite data, a different shortcut operates:
61 % of their positives have an anion other than O or F, against 9 % of the unlabelled, so the
chemistry with which P and U were assembled already separates them.

## 4.4 What the composition model learns, and how to use its ranking

About a quarter of the composition model's importance encodes charge balance, and the
Goldschmidt tolerance factor is the single most informative feature. These are composition
properties available before synthesis, audited for leakage, and chemically sensible: a
composition without a charge-balanced assignment is rarely a known perovskite. They also mean
that the model largely rediscovers classical formability rules, refined by elemental
statistics. Formability and synthesisability are not the same: on 73 synthesised
non-perovskite ABO₃ oxides, a third are scored as perovskites, mostly hexagonal polytypes and
chain structures with large A cations.

The ranking of unlabelled candidates should be read with its uncertainty. The global order is
stable between seeds (Spearman ≥ 0.82), but two seeds share on average only half of their top 20
candidates, and the top of the ranking changes when the score comes from models that did not
see the candidate's B family. A list of "best candidates" without rank intervals over-interprets
the model; we release the ranks of every seed.

## 4.5 Recommendations

For evaluations of synthesisability models we recommend:

1. Assign labels and splits at the composition level, so that polymorphs never straddle a split.
2. Report at least one split that removes whole chemical families or clusters, together with a
   distance-based check that it extrapolates; report group sizes and positives per group.
3. Compare models at equal P(ŷ = 1) on the same compositions, and always report P(ŷ = 1 | U).
4. Include simple baselines (τ, E_hull, symmetry only, charge balance) and mark *in-sample*
   compounds of fitted descriptors.
5. For structure-based models, add a symmetry-only baseline and an evaluation with prototype
   structures for every compound.
6. Calibrate the operating point inside the training folds and report its realised recall under
   extrapolation.
7. Preregister the hypotheses, margins and splits, and freeze an external test set by groups.

## 4.6 Limitations

- **SCAR does not hold.** Which perovskites have been synthesised depends on chemistry, cost,
  toxicity and fashion. The class prior (0.09–0.18) is therefore descriptive, the Lee–Liu score
  is used only to rank configurations, and metrics computed with U as negatives are lower bounds.
- **Label noise.** Labels rely on the experimental flag of the Materials Project and its ICSD
  identifiers, which inherit misassignments; we found entries with inverted A/B roles, and
  borderline structures required manual review.
- **Coverage.** The Materials Project favours ordered, stoichiometric phases. Solid solutions
  and doped perovskites, which dominate applications, are outside the label space.
- **Hull circularity and provenance.** Both limit the interpretation of `post_dft` and of the
  graph model, as discussed above.
- **Small external test set.** 33 positives in eight B elements, four of them with a single
  positive, give wide intervals and no power to re-test H1–H3; the external evaluation is
  descriptive by design.
- **One database version and one functional** (GGA/GGA+U), with r2SCAN only as a sensitivity
  analysis.
- **Deviations from the preregistration** (Section 2.9). The most important are that it was
  frozen after the cross-validation results — although the confirmatory rules predate the data —
  and that it was frozen as a public git release instead of an OSF deposit.

## 5 Conclusions

A random split overestimates the ability of PU models to recognise synthesisable ABO₃ oxide
perovskites in new chemistry, but only when the held-out chemistry is genuinely new — whole
B-element families or clusters — and not when single elements with close analogues are held
out. A composition-only PU model is as good as, or better than, the tolerance factor at the
positive rates relevant for screening, but not uniformly non-inferior at τ's own high rate. A
crystal-graph model's advantage does not shrink under extrapolation, but controls indicate that
much of it reflects the provenance of the input structures. None of these conclusions would
follow from random cross-validation alone. Evaluations of synthesisability models should use
composition-level labels, extrapolation-checked group splits, comparisons at equal positive
rates, and provenance controls for structure-based models.

## Use of AI assistants

The authors used Claude Code (Anthropic), an AI coding assistant, to help write and test the
analysis code, draft documentation and text, and check the reported numbers against the result
files. All analysis decisions, the preregistration, the interpretation of the results and the
final text were made, reviewed and approved by the authors, who take full responsibility for the
content. The assistant is not an author. The code, derived data, results and frozen
preregistration are in the project repository (https://github.com/ValentinaPosadaRobledo/perovskites);
structures derived from the ICSD are not redistributed.
