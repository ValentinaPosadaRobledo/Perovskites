<!--
Borrador del artículo (F6.2/F6.3): disponibilidad de datos y código, contribuciones,
conflictos de interés y declaración de uso de IA. Marcadores [POR COMPLETAR] = datos que solo
pueden dar las autoras (contribuciones, financiación).
Sin archivo en Zenodo ni otro repositorio de datos: decisión de la autora del 2026-12-10 (bitácora).
Política de la RSC: la IA no puede figurar como autora; su uso se declara en Métodos o en
Agradecimientos, y los autores responden del contenido.
-->

# Data availability

The code, configuration files, derived data and results are available at
https://github.com/ValentinaPosadaRobledo/perovskites. The repository contains:

- the source package, experiment configurations (`configs/`), the lock file of the Python
  environment and the scripts that regenerate every figure and table from `results/`;
- composition-level labels, flags and features of the 1,050 compositions, the composition lists
  of the train pool and of the frozen external test set (with its SHA-256), and the raw
  per-seed, per-fold outputs of every experiment, each with its run metadata (commit,
  configuration hash, package versions);
- the frozen preregistration (`docs/preregistro.md` and its PDF, git tag `preregistro-v1`,
  10 December 2026) and its deviation log.

Raw Materials Project data can be downloaded with the included script; the database version and
the SHA-256 of every raw file are recorded in `data/MANIFEST.json`. Crystal structures derived
from the ICSD are not redistributed; only identifiers and derived features are. The data of Gu
et al. and of Bartel et al. are available from their original publications.

# Author contributions

Valentina Posada Robledo and María Paula Rodas Villada: conceptualisation, methodology, data
curation, software, formal analysis, visualisation, writing — original draft. Delany Ramírez del
Río: supervision, methodology, writing — review and editing. [POR CONFIRMAR por las autoras]

# Conflicts of interest

There are no conflicts to declare.

# Use of AI assistants

The authors used Claude Code (Anthropic), an AI coding assistant, to help write and test the
analysis code, draft documentation and text, and check the consistency of reported numbers
against the result files. All analysis decisions, the preregistration, the interpretation of
the results and the final text were made, reviewed and approved by the authors, who take full
responsibility for the content. The assistant is not an author.

# Acknowledgements

[POR COMPLETAR: financiación y agradecimientos.]
