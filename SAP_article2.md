# PICTURE AORTA — Article 2: statistical analysis plan

Version of 15 November 2026, **validated by Louis Boutin before any model was fitted on patient data**.
Implemented by `pipeline_article_2/`. Any later deviation is listed in `CHANGELOG.md` and in the report.

## 1. Question

Does unsupervised clustering of serum creatinine trajectories over the first 10 days after aortic surgery
identify the clinical renal classification given by the KDIGO 2026 definitions?

Steps: (1) derivation / validation; (2) optimal number of clusters; (3) concordance between each cluster model
and the KDIGO definitions, and between the two models; (4) phenotyping of the clusters.

## 2. Decisions (Louis, 14–15 November 2026)

- Same definitions and population as article 1: KDIGO 2026, six categories (no AKI, transient, persistent
  resolved, persistent unresolved, recurrent, secondary), five cohorts.
- Two latent-class methods: LGMM is the main method, LCMM is reported in the supplement (20 November).
- Derivation: PICTURE AORTA. Validation: MIMIC-IV, eICU-CRD, SICdb, AmsterdamUMCdb, pooled.
- Patients with RRT are kept; their creatinine is censored from RRT start, as in article 1.
- Number of classes: eligibility rule, then lowest BIC (section 5; the elbow, first planned, is supplementary).
- Concordance is judged against the six categories.
- Table 1 describes the population. No analysis of the prognostic value added by the classes over the KDIGO label.

## 3. Data

Built by the pipeline's own preparation layer (`preparation/`, a copy of the article 1 preparation code:
same population, KDIGO 2026 engine and main scenario); md5 of the prepared tables recorded in
`exchange/EXPORT_MANIFEST.json`, which also holds the counts of the analysis set.

- Outcome: log(creatinine / KDIGO 2026 baseline) (see Deviations). Every value between day 0 and day 10.5 after ICU arrival, before RRT
  start, in continuous time.
- Inclusion: at least 2 such values.

## 4. Models (R package `lcmm`)

| | LGMM | LCMM |
|---|---|---|
| Function | `hlme()` | `lcmm()` |
| Outcome distribution | Gaussian | spline link, 5 knots at quantiles, for the right-skewed ratio |

Common structure: natural cubic spline of time with 3 degrees of freedom, internal knots at the tertiles of the
derivation measurement times (fixed once, reused in validation); class-specific mean curve; random intercept and
slope; class-specific variance; no covariate, no KDIGO variable, no KDIGO threshold.

## 5. Number of classes

K = 1 to 6, 100 random starts × 50 iterations, fixed seed, every fit saved.

1. **Eligible K**: model converged; smallest class ≥ 5 % of patients; mean posterior probability of assignment
   ≥ 0.70 in every class.
2. **K retained (main analysis, since 20 November 2026)**: the lowest BIC among eligible K.
   Supplementary: the elbow of the BIC curve (on the curve from K = 1 to the K of minimal BIC, both axes rescaled
   to 0–1, the K furthest below the straight line joining the two ends).
3. The eligible K with the lowest BIC, entropy and class sizes are reported for every K.

Each method has its own K. Classes are ordered (predicted ratio at day 7, then peak) and named from the shape of
their mean curve before any crossing with KDIGO.

## 6. Validation

- **Derivation model applied** unchanged to the validation patients: class proportions, mean posterior
  probabilities (overall and by cohort), observed creatinine by class in both sets.
- **Independent re-run** of section 5 on the validation set: K retained, distance between its mean curves and the
  derivation curves (classes matched by the Hungarian algorithm), agreement between the two partitions of the
  validation patients.

## 7. Concordance

- Each method against KDIGO 2026: cross-table class × category, adjusted Rand index and normalised mutual
  information with bootstrap 95 % CI (1,000 resamples of patients), share of each category in its main class,
  alluvial figure. Reported in derivation and in validation (derivation model applied).
- LGMM against LCMM: cross-table, adjusted Rand index, normalised mutual information.

## 8. Tables and phenotyping

- Table 1: population, derivation and validation.
- Classes: shape descriptors (peak and its day, ratio at day 0, 2, 7, 10, fraction recovered); baseline
  characteristics by class; in-hospital death (Wilson 95 % CI), RRT and lengths of stay by class, in all patients
  and in the day-6.5 landmark population of article 1. Patients are assigned to their most probable class.

## 9. Known limits before fitting

1. Recurrent and secondary AKI are smaller than the minimum class size in the derivation set: the models cannot
   return them as classes, so perfect concordance with six categories is impossible by construction.
2. Validation data are sparse: in eICU, SICdb and Amsterdam most patients have no creatinine after day 6.5.
3. Censoring at RRT is informative.
4. The baseline is the nadir in about half of the patients: their ratio is ≥ 1 by construction.

## Deviations from the plan

1. **16 November 2026 — outcome modelled as log(creatinine / baseline)** instead of the raw ratio (decision of
   Louis). Reason: on the raw ratio, the first full run could not fit any model with K ≥ 2 in the validation set
   ("Infinite parameters", "leading minor of order 1 is not positive"), LCMM did not converge in derivation, and one
   validation patient (ratio up to 16.6) had no computable class. Extreme trajectories make the mixture likelihood
   numerically zero; the error was reproduced on synthetic data and disappears on the log scale. No patient and no
   value is removed or altered. Predicted curves are reported back on the ratio scale (geometric means). The
   derivation LGMM result obtained on the raw ratio (K = 3 retained) is kept aside in
   `exchange/r_out_raw_ratio_2026-11-16/` and is not used.
2. **19–20 November 2026 — number of classes and main method** (decisions of Louis). The elbow rule retained 2
   classes for both methods; Louis judged it too few. As there is no pre-registered protocol, the paper uses the
   standard rule (lowest BIC among eligible K: 4 LGMM classes) and LGMM as main method; LCMM and the 2-class
   solution are reported in the supplement. These choices were made after the first results were seen and are
   stated as such.
