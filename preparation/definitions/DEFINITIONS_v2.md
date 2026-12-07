# PICTURE AORTA — Article 1: definitions as implemented (`DefinitionConfig.main()`)

Generated 2026-11-14 by `analysis/article1/a5_docs_export.py` from `prepared/pop_all.pkl` (N = 2991; PICTURE AORTA creatinine = union of the two EDS extractions). Every parameter is read from the configuration object; every count is computed.

| Block | Rule | Definition (parameter) | Source | Patients concerned |
|---|---|---|---|---|
| Population | Index time t0 | Post-operative ICU admission, all cohorts (PA: arrival in the post-operative unit; fallback surgery start + duration, then median delay) | Decision 2026-10-23 | t0 source PA: icu_arrival 401 / d_bloc+median_delay 173 / d_bloc+bloc_tps 65 |
| Population | Inclusion | ≥ 2 creatinine values between t0 and t0 + 10.5 d (`inclusion_rule = min2_d0_d10`) | Decision 2026-11-05 (no exclusion of patients without creatinine after 48 h) | PICTURE AORTA 40, MIMIC-IV 39, eICU 207, Amsterdam 159, SICdb 102 ; total 547 have no creatinine after 48 h and are classified on their last value |
| Population | Exclusion | Chronic dialysis before surgery (PICTURE AORTA only; variable absent elsewhere) | Decision 2026-11-05 | see funnel_logs/funnel_pa.json |
| Creatinine | Cleaning | 1 mg/dL = 88.42 µmol/L; 10–2,000 µmol/L; same-timestamp values averaged; trajectory t0 → t0 + 10.5 d; PA pre-operative recovery-room value never in the post-operative trajectory | Decision 2026-10-23 | 24,427 values, 7 per patient (median) |
| Baseline | KDIGO 2026 hierarchy | 1 outpatient median 7–365 d before admission; 2 admission value (7 d before admission → surgery start) if eGFR CKD-EPI 2021 ≥ 75 or known CKD; 3 lowest value of the stay (7 d before admission → t0 + 10.5 d) excluding values from RRT start; 4 back-calculation for eGFR 75 | KDIGO 2026 Figure 1; decision 2026-10-27 | nadir 1424 / admission 1026 / remote 388 / backcalc 153 ; AKI suspected at admission (eGFR < 75) 996 |
| AKI | Criterion (Table 1) | Rise ≥ 26.5 µmol/L vs the minimum of the preceding 48 h (continuous time, missing values ignored) or ≥ 1.5 × baseline; evaluated at every value from t0 to t0 + 10.5 d | KDIGO 2026 Table 1 | PICTURE AORTA 355, MIMIC-IV 376, eICU 318, Amsterdam 162, SICdb 181 ; total 1392 with AKI; first criterion rel 895 / abs 471 / rrt 26 |
| AKI | Stages (Table 6) | C1 criterion; C2 ≥ 2.0 ×; C3 ≥ 3.0 × or ≥ 353.6 µmol/L with a 48-h rise ≥ 26.5, or RRT | KDIGO 2026 Table 6 | C0 1599 / C1 699 / C2 266 / C3 427 |
| AKI | Episodes and resolution (Table 10) | Episode = from the first value meeting the criterion to resolution = first value < 1.2 × baseline with the criterion not met, before 10.5 d; no partial resolution | KDIGO 2026 Table 10; decision 2026-11-05 (evening) | PICTURE AORTA 193, MIMIC-IV 244, eICU 172, Amsterdam 58, SICdb 92 ; total 759 resolved; median time to resolution 2.6 d |
| AKI | Recurrence (PP 1.5.1) | Criterion met again after a resolution = new episode; recurrent AKI = ≥ 2 episodes | KDIGO 2026 PP 1.5.1; decision 2026-11-05 (evening) | PICTURE AORTA 20, MIMIC-IV 70, eICU 30, Amsterdam 5, SICdb 12 ; total 137 |
| Axis 1 | Onset | Primary if first criterion < 6.5 d after t0; secondary if ≥ 6.5 d (resolution not assessable) | Decision 2026-11-05 | none 1599 / primary 1354 / secondary 38 |
| Axis 2 | Duration (Table 7) | Transient if resolved ≤ 48 h after onset; persistent otherwise; an unresolved AKI is persistent (`censored_duration_rule = persistent`); censoring reason recorded | KDIGO 2026 Table 7; decision 2026-11-05 (evening) | persistent 1094 / transient 298 ; censored 626 (discharge 276 / rrt 275 / death 73 / no_sample 2) |
| Axis 3 | Resolution status | Resolved / unresolved (reason: still elevated with follow-up ≥ 6.5 d, exit before 6.5 d with elevated creatinine, death, RRT) / not assessable (secondary) | Decision 2026-11-05 | rrt 270 / exit_before_d7 131 / still_elevated 122 / death 72 |
| RRT | Censoring | Values from the recorded RRT start removed from every calculation; undated RRT (`rrt_undated_rule = max_scr`): start = time of the highest creatinine, which is kept; patient = C3, persistent, unresolved | Decision 2026-11-05 | max_scr 155 / recorded 138 ; censored values 2259 |
| Grid | state5 (hierarchical) | No AKI; secondary AKI; recurrent AKI; persistent unresolved AKI; persistent resolved AKI; transient AKI | Decision 2026-11-05 | NoAKI 1599 / AKI_transient 234 / AKI_persistent_resolved 388 / AKI_unresolved 595 / AKI_recurrent 137 / AKI_secondary 38 |
| Analysis | Landmark | Patients alive and still hospitalised at 6.5 d for the prognostic comparisons; deaths before 6.5 d described by maximal stage | Plan 2026-11-04 | 1658 patients |

## Configuration object

```
name = 'main'
eval_window_days = (6.5, 10.5)
time_axis = 'elapsed'
eval_window_pod = (7, 10)
abs_criterion_umol = 26.5
abs_window_hours = 48.0
abs_reference = 'prior_min_in_window'
rel_criterion = 1.5
stage2_ratio = 2.0
stage3_ratio = 3.0
stage3_abs_umol = 353.6
stage3_abs_requires_rise = True
secondary_from_d = 6.5
transient_max_h = 48.0
censored_duration_rule = 'persistent'
resolution_ratio = 1.2
resolution_deadline_d = 10.5
rrt_rule_v2 = 'censor'
rrt_undated_rule = 'max_scr'
inclusion_rule = 'min2_d0_d10'
early_death_rule = 'keep'
```
