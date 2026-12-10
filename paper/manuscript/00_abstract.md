<!--
Borrador del artículo (F6.2): título y resumen, en inglés (≤ 200 palabras).
-->

# How well do positive–unlabelled synthesisability models for ABO₃ oxide perovskites generalise to new chemistry? A preregistered evaluation

**Authors:** Valentina Posada Robledo, María Paula Rodas Villada and Delany Ramírez del Río

## Abstract

Positive–unlabelled (PU) models of synthesisability are usually evaluated on random splits,
which say little about new chemistry. We evaluated PU models for ABO₃ oxide perovskites under a
preregistered protocol: composition-level labels with perovskites identified by octahedral
connectivity, leave-one-element, leave-one-family and leave-one-cluster splits, comparisons at
equal positive-prediction rate, and a frozen test set of reserved B elements. A random split
overestimated the recovery of unseen positives by 0.21 for held-out B families and 0.13 for
held-out clusters, but by less than the 0.05 margin for single held-out elements, which barely
extrapolate. A composition-only model was non-inferior to the tolerance factor τ at τ's
operating point in only one of four schemes, yet ranked positives better at low,
screening-relevant rates, also on the external test set (TPR 0.67 versus 0.47 at 20 % positive
rate). A crystal-graph model kept its advantage under extrapolation, but a symmetry-only
baseline and idealised prototypes indicate that much of it reflects structure provenance. We
recommend extrapolation-checked group splits, comparisons at equal positive rate and provenance
controls for structure-based models.
