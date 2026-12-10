<!--
Borrador del artículo (F6.2): Introducción, en inglés. Fuentes: docs/revision_literatura.md
(citas verificadas, F0.5), docs/preregistro.md (H1–H3, márgenes) y los resultados de
03_results.md. Citas con claves de paper/references.bib ([@clave], estilo numérico de la RSC).
-->

# 1 Introduction

Perovskite oxides ABO₃ are among the most studied structural families in solid-state
chemistry. A small B cation in corner-sharing BO₆ octahedra and a larger A cation in the
cavities they leave accommodate a wide range of element combinations, and with them
ferroelectric, magnetic, catalytic and ion-conducting properties. Computational databases such
as the Materials Project [@jain2013materials] list thousands of ABO₃ compositions, most of them
hypothetical: of the 2,563 ordered ABO₃ oxide entries in the version used here, only 329 are
experimentally reported perovskite structures, covering 226 compositions. Computing a compound is cheap; making it is not. A reliable
estimate of which hypothetical compositions can be synthesised as perovskites would direct
experimental effort to the most promising candidates.

Thermodynamic stability, usually measured by the energy above the convex hull (E_hull), is a
common proxy for synthesisability, but an imperfect one: metastable compounds are made and some
stable ones never are. Machine-learning models therefore try to learn synthesisability from the
compounds that have already been made. Since only positive examples are known — what has not
been synthesised may simply not have been attempted — the natural framework is
positive–unlabelled (PU) learning, in which unlabelled compounds are not treated as negatives
[@elkan2008learning; @mordelet2014bagging]. PU models have been applied to MXenes
[@frey2019mxenes], to inorganic crystals in general [@jang2020structure; @sun2025cpul;
@aydin2026tree], to stoichiometries and compositions without structure
[@jang2024stoichiometry; @antoniuk2023synthnn; @zhu2023synthesizability], to oxides
[@amariamir2025syncotrain; @chung2025solidstate] and to perovskites
[@gu2022perovskite; @desai2025bridging].

How these models are evaluated matters as much as how they are built. Most report their
performance on a random subset of the positives. Gu et al. [@gu2022perovskite], for example,
report a true-positive rate (TPR) of 0.957 for perovskites on a single random 10 % of the
synthesised crystals, and the closest work on oxides, Chung et al. [@chung2025solidstate], uses
repeated random cross-validation. A random split answers whether a model interpolates within
known chemistry. The question a screening study asks is different: will the model recognise a
synthesisable perovskite in chemistry that is under-represented in its training data? Random
splits are known to overestimate performance in that setting. Leave-one-cluster-out
cross-validation [@meredig2018] and MatFold [@witman2025matfold] showed it for property
regression, and Li et al. [@li2025ood] found that many "out-of-distribution" tests still
interpolate. Synthesisability studies have used temporal splits
[@jang2020structure; @antoniuk2023synthnn; @zhu2023synthesizability] and, in one case, a single
held-out element [@sun2025cpul], but none has evaluated oxide perovskites under systematic
chemical extrapolation.

Three further issues complicate the comparison of PU models. First, the TPR alone does not rank
them: any model reaches a high TPR by flagging more compounds as synthesisable, and published
models tend to overpredict synthesis [@schlesinger2026thermodynamic]. Models must be compared at
the same positive-prediction rate P(ŷ = 1), and that rate on the unlabelled set must be
reported. Second, simple descriptors are strong baselines. The tolerance factor τ of Bartel et
al. [@bartel2019tolerance] classifies perovskite formability with 92 % accuracy, but it was
fitted on many of the compounds on which models are later compared with it, and comparisons
with it have used different subsets and thresholds [@gu2022perovskite]. Third, structure-based
models can exploit the provenance of their input: experimental structures in the databases are
relaxed and distorted, whereas hypothetical ones are often idealised prototypes, and data
assembled from mixed sources induce biases that models learn [@davariashtiyani2024bias].

Here we evaluate, under a preregistered protocol, how well PU synthesisability models for ABO₃
oxide perovskites generalise to new chemistry. We do not propose a new algorithm. Our
contributions are:

1. **Labels at the composition level, with perovskites identified by connectivity.** A
   composition is positive if it has an experimentally reported polymorph with corner-sharing
   BO₆ octahedra; compositions synthesised only in other structures are kept apart, and
   polymorphs of the same composition never straddle a split.
2. **Systematic group splits.** Leave-one-A-element-out, leave-one-B-element-out,
   leave-one-B-family-out and leave-one-cluster-out cross-validation, reported separately and
   with a quantitative check of how far each scheme actually extrapolates, plus a frozen external
   test set defined by reserved B elements.
3. **Comparisons at equal P(ŷ = 1)** with τ and with E_hull, symmetry-only and
   charge-balance baselines, under a preregistered non-inferiority margin.
4. **A re-evaluation of the crystal-graph model of Gu et al.** under the same splits, with a
   symmetry-only baseline and idealised prototypes as controls for structural provenance.
5. **A preregistration** of the labels, splits, operating point, hypotheses, margins and tests,
   fixed before training, with every deviation reported.

The three hypotheses are: H1, that a random split overestimates the TPR by at least δ₁ = 0.05
relative to each group scheme; H2, that a composition-only PU model is non-inferior to τ (margin
δ₂ = 0.05) at τ's own P(ŷ = 1); and H3, that the advantage of a graph model over the composition
model shrinks when extrapolating. We report the outcome of each, including the partial and full
null results.
