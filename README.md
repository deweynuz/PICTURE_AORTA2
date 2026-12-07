# PICTURE AORTA — creatinine trajectory classes and KDIGO 2026 renal categories after aortic surgery

Analysis code of the study: *do unsupervised classes of postoperative serum creatinine trajectories recover the
KDIGO 2026 renal categories after aortic surgery?*

- **Derivation**: PICTURE AORTA registry (Hôpital Européen Georges-Pompidou, AP-HP, Paris).
- **Validation**: MIMIC-IV v3.1, eICU-CRD v2.0, AmsterdamUMCdb, SICdb v1.0.8.
- **Model**: latent growth mixture model (R `lcmm::hlme`) of log(creatinine / baseline) from day 0 to day 10,
  natural cubic spline of time (3 df), random intercept and slope; number of classes = lowest BIC among eligible
  solutions.
- **Comparison**: trajectory classes against the six KDIGO 2026 categories (adjusted Rand index, normalised mutual
  information, boundary-by-boundary analysis).

**This repository contains code only. It holds no patient data, no identifier and no result computed on patients.**
The statistical analysis plan is in `SAP_article2.md`; the definitions of the renal categories are in
`preparation/definitions/DEFINITIONS_v2.md`.

## Contents

| Path | Role |
|---|---|
| `run_article2.py` | single entry point (`prepare`, `export`, `analysis`, `tests`) |
| `config.py` | all analysis settings (time window, minimum number of values, seed, method) |
| `preparation/` | raw databases → population, KDIGO 2026 categories, creatinine trajectories |
| `preparation/definitions/` | KDIGO 2026 definitions engine (baseline, onset, course, resolution) and its tests |
| `steps/s1_export.py` | freezes the analysis set sent to R (no identifier, no KDIGO variable) |
| `r/fit_models.R` | fits the latent growth mixture models, K = 1 to 6 |
| `r/bootstrap_internal.R` | internal validation: bootstrap re-fits of the retained model |
| `steps/s2` … `s6` | selection of K, classes, validation, concordance with KDIGO 2026, phenotype and outcomes |
| `steps/s7_manuscript.py` | tables and figures of the manuscript and its supplement |
| `steps/s9_internal.py`, `steps/s10_further.py` | bootstrap stability; boundary analysis and Figure 3 |
| `tests/` | unit tests and a synthetic data generator |

`r/predict_early.R` and `steps/s8_early.py` (classification from days 0–3) are kept but disabled
(`config.EARLY = False`); they are not part of the article.

## Requirements

- Python ≥ 3.11: `pip install -r requirements.txt`
- R ≥ 4.3 with `lcmm` (2.2.2 used): `Rscript -e 'install.packages("lcmm")'`

## Check that it runs (synthetic data, no patient)

```
python3 run_article2.py tests
python3 tests/make_synthetic.py /tmp/fake_prep
export A2_PREP_DIR=/tmp/fake_prep
python3 run_article2.py export
A2_REP=4 A2_MAXITER=8 A2_KMAX=4 Rscript r/fit_models.R      # reduced settings, a few minutes
python3 run_article2.py analysis
```

The data are random: the outputs in `results/` only show that the chain runs. The tests of the definitions engine
that need the prepared tables are skipped when these are absent. The bootstrap step is optional here; `analysis`
skips it with a message when `r/bootstrap_internal.R` has not been run.

## Reproduce the study

```
python3 run_article2.py prepare      # raw databases -> preparation/prepared/
python3 run_article2.py export       # -> exchange/
Rscript r/fit_models.R               # 100 starts x 50 iterations, hours
Rscript r/bootstrap_internal.R       # 200 bootstrap samples, hours
python3 run_article2.py analysis     # -> results/, results/manuscript/
```

Details, settings and the Windows launcher are in `RUN_GUIDE.md`. The deviations from the analysis plan are
listed in section "Deviations" of `SAP_article2.md`; the internal working change log is not part of this repository.

## Data

The source data are not distributed here and must be obtained by each user.

- **PICTURE AORTA**: hospital registry; not public. Access is subject to the approvals of the institution.
- **MIMIC-IV, eICU-CRD, SICdb**: PhysioNet, credentialed access and data use agreement.
- **AmsterdamUMCdb**: access request to Amsterdam UMC.

Set the environment variable `A2_WORK_ROOT` to the folder that contains the data folders, laid out as described
in `RUN_GUIDE.md`. `preparation/prepared/`, `preparation/cache/`, `exchange/` and `results/` are written locally
and are excluded from version control (`.gitignore`).

## Licence

No licence has been chosen yet.
