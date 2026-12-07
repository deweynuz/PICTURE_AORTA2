#!/usr/bin/env python3
"""
s5_sicdb.py — SICdb v1.0.8 (Salzburg) cohort extraction (pipeline_article1).

Cohort (unchanged from v1): ICD10Main I71.*, SurgicalAdmissionType ≠ No Surgery,
first admission per patient.

Time origin in SICdb: Offsets are seconds from the PRIMARY MetaVision admission of
the case, which includes any preceding surgery (documentation, cases.csv); the
actual ICU admission is at ICUOffset. v1 used Offset 0 (often the start of the
operation) as t0. No clock time is available.

pipeline_article1 changes (see ../CHANGELOG_v2.md):
  • t0 = ICU admission (ICUOffset) — t0_src = 'icu_offset'.
  • Creatinine from cache/sicdb_creatinine.csv (LaboratoryID 339/367/368/369);
    cleaned.
  • Baseline: KDIGO 2026 hierarchy (common.kdigo2026_baseline; decision 2026-10-27):
    remote 7–365 d before admission → admission value if eGFR ≥ 75 → nadir of the
    stay excluding RRT → CKD-EPI back-calculation (eGFR 75).
  • RRT: HoursOfCRRT > 0 (not dated).
  • In-hospital death (HospitalDischargeType = death or DischargeState = deceased);
    death_d from OffsetOfDeath, discharge_d from HospitalDischargeDay (day precision),
    both relative to t0.
  • pod: not available (no clock time).
  • Classification by the definitions engine.
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import (finalize_cohort, FunnelLogger, mgdl_to_umol, clean_scr,
                    kdigo2026_baseline, TRAJ_MAX_D)
from paths import RAW, PREPARED_DIR, FUNNEL_DIR, CACHE_DIR, COHORT_LABELS

RAWDIR = RAW['sicdb']
fl = FunnelLogger('sicdb', out_dir=FUNNEL_DIR)
CREAT_LAB_IDS = {339, 367, 368, 369}
NO_SURGERY_CODE = 3127
SURGERY_CODES = {3125, 3126}   # d_references : 3125 Urgent Surgery, 3126 Elective Surgery (3124 Unknown, 3127 No Surgery exclus)
SEX_FEMALE = 736
DEATH_DISCHARGE_TYPE = 3130
DECEASED_STATE = 2215
URGENT_ADMISSION = 3137
S_PER_DAY = 86400.0

print("=" * 70)
print("  s5_sicdb.py — SICdb v1.0.8 (pipeline_article1)")
print("=" * 70)

cases = pd.read_csv(f"{RAWDIR}/cases.csv.gz")
n_total = len(cases)
fl.step("Total database (N screened, ICU cases)", n_total, n_total)
icd = cases['ICD10Main'].astype(str).str.upper().str.replace('.', '', regex=False)
aortic = cases[icd.str.startswith('I71')].copy()
fl.step("Aortic pathology identification (ICD10Main I71.*)", n_total, len(aortic))
n_before = len(aortic)
aortic = aortic[aortic['SurgicalAdmissionType'].isin(SURGERY_CODES)].copy()
fl.step("Surgical admission (SurgicalAdmissionType = Elective or Urgent Surgery)", n_before, len(aortic),
        note="decision 2026-11-10: 'No Surgery' and 'Unknown' surgical admission types excluded")
n_before = len(aortic)
aortic = aortic.sort_values('OffsetAfterFirstAdmission').drop_duplicates('PatientID', keep='first').copy()
fl.step("First qualifying admission per patient", n_before, len(aortic))
target_cases = set(aortic['CaseID'])

num = lambda c: pd.to_numeric(aortic[c], errors='coerce')
icu_off_d = num('ICUOffset').fillna(0).values / S_PER_DAY

pat = pd.DataFrame()
pat['patient_id'] = aortic['CaseID'].astype(str).values
pat['age_num'] = aortic['AgeOnAdmission'].values
pat['female'] = (aortic['Sex'] == SEX_FEMALE).astype(float).values
pat['weight_kg'] = (aortic['WeightOnAdmission'] / 1000.0).replace(0, np.nan).values
pat['emergency'] = (aortic['AdmissionUrgency'] == URGENT_ADMISSION).astype(float).values
pat['dissection'] = icd.loc[aortic.index].str.startswith('I710').astype(float).values
pat['cpb'] = aortic['HeartSurgeryCPBTime'].notna().astype(float).values
pat['cpb_hours'] = (num('HeartSurgeryCPBTime') / 60.0).values
pat['rrt'] = (num('HoursOfCRRT').fillna(0) > 0).astype(int).values
pat['rrt_start_d'] = np.nan
died = ((aortic['HospitalDischargeType'] == DEATH_DISCHARGE_TYPE) |
        (aortic['DischargeState'] == DECEASED_STATE)).values
pat['mort_inhospital'] = died.astype(float)
pat['los_hospital'] = num('HospitalStayDays').values
pat['los_icu'] = ((num('TimeOfStay') / S_PER_DAY) - icu_off_d).values
disch_d = num('HospitalDischargeDay').values - icu_off_d
death_d = num('OffsetOfDeath').values / S_PER_DAY - icu_off_d
pat['death_d'] = np.where(died, np.where(np.isnan(death_d), disch_d, death_d), np.nan)
pat['discharge_d'] = np.where(~died, disch_d, np.nan)
pat['ckd'] = np.nan
pat['vasopressor'] = np.nan
pat['ventilation'] = np.nan
pat['t0_src'] = 'icu_offset'
pat['_icu_off_d'] = icu_off_d
pat['_hadm_d'] = (num('HospitalDischargeDay') - num('HospitalStayDays')).values - icu_off_d
surg_start = num('HeartSurgeryBeginOffset').fillna(0).values / S_PER_DAY
pat['_surg_d'] = surg_start - icu_off_d

# ── Serum creatinine (cache) ─────────────────────────────────────────────────
cr = pd.read_csv(os.path.join(CACHE_DIR, 'sicdb_creatinine.csv'),
                 usecols=['CaseID', 'LaboratoryID', 'Offset', 'LaboratoryValue'])
cr = cr[cr['LaboratoryID'].isin(CREAT_LAB_IDS) & cr['CaseID'].isin(target_cases)].copy()
cr['scr_umol'] = mgdl_to_umol(pd.to_numeric(cr['LaboratoryValue'], errors='coerce'))
cr['patient_id'] = cr['CaseID'].astype(str)
pi = pat.set_index('patient_id')
cr['dt_d'] = cr['Offset'] / S_PER_DAY - cr['patient_id'].map(pi['_icu_off_d'])
cr = clean_scr(cr[['patient_id', 'dt_d', 'scr_umol']])

# ── Baseline ─────────────────────────────────────────────────────────────────
cr['_hadm_d'] = cr['patient_id'].map(pi['_hadm_d']).fillna(cr['patient_id'].map(pi['_surg_d']))
cr['_surg_d'] = cr['patient_id'].map(pi['_surg_d'])
_info = pd.DataFrame({'age_num': pi['age_num'], 'female': pi['female'],
                      '_adm_d': pi['_hadm_d'].fillna(pi['_surg_d']), '_surg_d': pi['_surg_d'],
                      'rrt': pi['rrt'], 'rrt_start_d': pi['rrt_start_d']}, index=pi.index)
_bl = kdigo2026_baseline(cr[['patient_id', 'dt_d', 'scr_umol']], _info, traj_max_d=TRAJ_MAX_D)
for _c in ['baseline_scr_umol', 'baseline_src', 'bl_remote', 'bl_admission', 'adm_egfr',
           'bl_nadir', 'bl_backcalc', 'aki_suspected_at_admission']:
    pat[_c] = pat['patient_id'].map(_bl[_c])
print("  baseline_src:", pat['baseline_src'].value_counts().to_dict())
print("  AKI suspected at admission (eGFR < 75):", int(pat['aki_suspected_at_admission'].fillna(False).sum()))
print("  ICUOffset (h) median:", round(float(np.median(icu_off_d) * 24), 1))
n_before = len(pat)
pat = pat[pat['baseline_scr_umol'].notna()].copy()
fl.step("Baseline serum creatinine available", n_before, len(pat))

traj = cr[cr['patient_id'].isin(pat['patient_id']) & cr['dt_d'].between(0, TRAJ_MAX_D)].copy()
counts = traj[traj['dt_d'] <= 10].groupby('patient_id').size()
keep = set(counts[counts >= 2].index)
n_before = len(pat)
pat = pat[pat['patient_id'].isin(keep)].copy()
fl.step(">=2 sCr measurements in D0-D10 window", n_before, len(pat))

pop, traj_out = finalize_cohort(pat, traj[['patient_id', 'dt_d', 'scr_umol']], COHORT_LABELS['sicdb'])
fl.step("Final included population", len(pat), len(pop))
fl.save()
pop.to_pickle(f"{PREPARED_DIR}/pop_sicdb.pkl")
traj_out.to_pickle(f"{PREPARED_DIR}/traj_sicdb.pkl")
print(f"\n  Final N={len(pop)} | state5: {pop['state5'].value_counts().to_dict()}")
print("Done.")
