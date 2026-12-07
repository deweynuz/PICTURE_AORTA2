#!/usr/bin/env python3
"""
s2_eicu.py — eICU-CRD v2.0 cohort extraction (pipeline_article1).

Cohort (unchanged from v1): APACHE-IV aortic aneurysm/dissection admission diagnosis,
unit admission from OR / Recovery Room / PACU, first qualifying stay per patient.

pipeline_article1 changes (see ../CHANGELOG_v2.md):
  • t0 = ICU (unit) admission, offsets in minutes (unchanged) — t0_src = 'unit_admit'.
  • Creatinine read from cache/eicu_creatinine.csv; cleaned.
  • Baseline: KDIGO 2026 hierarchy (common.kdigo2026_baseline; decision 2026-10-27):
    remote 7–365 d before admission → admission value if eGFR ≥ 75 → nadir of the
    stay excluding RRT → CKD-EPI back-calculation (eGFR 75).
  • RRT from treatment.csv with its offset → rrt_start_d.
  • death_d / discharge_d from hospitaldischargeoffset (days from t0).
  • pod: POD0 = calendar day of the ICU admission (unitadmittime24) — sensitivity.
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

RAWDIR = RAW['eicu']
fl = FunnelLogger('eicu', out_dir=FUNNEL_DIR)
AORTIC_DX = {
    'Aneurysm, abdominal aortic', 'Aneurysm, dissecting aortic', 'Aneurysm, thoracic aortic',
    'Aneurysm, thoracic aortic; with dissection', 'Aneurysm, abdominal aortic; with dissection',
    'Aneurysm, abdominal aortic; with rupture', 'Aneurysm, thoracic aortic; with rupture',
}
SURGICAL_SOURCES = {'Operating Room', 'Recovery Room', 'PACU'}

print("=" * 70)
print("  s2_eicu.py — eICU-CRD v2.0 (pipeline_article1)")
print("=" * 70)

pat_raw = pd.read_csv(f"{RAWDIR}/patient.csv.gz",
    usecols=['patientunitstayid', 'uniquepid', 'gender', 'age', 'admissionweight',
             'hospitaldischargestatus', 'unitadmitsource', 'apacheadmissiondx',
             'hospitaladmitoffset', 'hospitaldischargeoffset', 'unitdischargeoffset',
             'unitadmittime24'])
n_total = len(pat_raw)
fl.step("Total database (N screened, ICU unit stays)", n_total, n_total)
aortic = pat_raw[pat_raw['apacheadmissiondx'].isin(AORTIC_DX)].copy()
fl.step("Aortic pathology identification (APACHE-IV aortic aneurysm/dissection dx)", n_total, len(aortic),
        note="thoracic/abdominal aortic aneurysm or dissection; valve/CABG/intracranial excluded")
n_before = len(aortic)
aortic = aortic[aortic['unitadmitsource'].isin(SURGICAL_SOURCES)].copy()
fl.step("Surgical admission (unit source OR / Recovery Room / PACU)", n_before, len(aortic))
n_before = len(aortic)
aortic = aortic.sort_values('patientunitstayid').drop_duplicates('uniquepid', keep='first').copy()
fl.step("First qualifying ICU stay per patient", n_before, len(aortic))
target = set(aortic['patientunitstayid'])

# ── RRT (treatment table, dated) ─────────────────────────────────────────────
tr = pd.read_csv(f"{RAWDIR}/treatment.csv.gz", usecols=['patientunitstayid', 'treatmentoffset', 'treatmentstring'])
tr = tr[tr['patientunitstayid'].isin(target)]
tr = tr[tr['treatmentstring'].str.contains('dialysis|C V V H|CVVH|ultrafiltration', case=False, na=False)]
rrt_start = (tr.groupby('patientunitstayid')['treatmentoffset'].min() / 1440.0)


def parse_age(a):
    if pd.isna(a):
        return np.nan
    s = str(a).strip()
    if s.startswith('>'):
        return 90.0
    try:
        return float(s)
    except ValueError:
        return np.nan


dxs = aortic['apacheadmissiondx'].astype(str)
pat = pd.DataFrame()
pat['patient_id'] = aortic['patientunitstayid'].astype(str).values
pat['_uid'] = aortic['patientunitstayid'].values
pat['age_num'] = aortic['age'].map(parse_age).values
pat['female'] = (aortic['gender'] == 'Female').astype(float).values
pat['weight_kg'] = pd.to_numeric(aortic['admissionweight'], errors='coerce').values
pat['dissection'] = dxs.str.contains('dissect', case=False).astype(float).values
pat['emergency'] = dxs.str.contains('rupture|dissect', case=False).astype(float).values
pat['cpb'] = np.nan
pat['cpb_hours'] = np.nan
pat['rrt'] = aortic['patientunitstayid'].isin(rrt_start.index).astype(int).values
pat['rrt_start_d'] = aortic['patientunitstayid'].map(rrt_start).values
died = (aortic['hospitaldischargestatus'] == 'Expired').values
pat['mort_inhospital'] = died.astype(float)
pat['los_icu'] = (pd.to_numeric(aortic['unitdischargeoffset'], errors='coerce') / 1440.0).values
hosp_end_d = pd.to_numeric(aortic['hospitaldischargeoffset'], errors='coerce').values / 1440.0
pat['los_hospital'] = hosp_end_d - pd.to_numeric(aortic['hospitaladmitoffset'], errors='coerce').values / 1440.0
pat['death_d'] = np.where(died, hosp_end_d, np.nan)
pat['discharge_d'] = np.where(~died, hosp_end_d, np.nan)
pat['ckd'] = np.nan
pat['vasopressor'] = np.nan
pat['ventilation'] = np.nan
pat['t0_src'] = 'unit_admit'
pat['_hadm_d'] = pd.to_numeric(aortic['hospitaladmitoffset'], errors='coerce').values / 1440.0
pat['_adm_clock_d'] = (pd.to_timedelta(aortic['unitadmittime24'].astype(str), errors='coerce')
                       .dt.total_seconds() / 86400).values

# ── Serum creatinine (cache) ─────────────────────────────────────────────────
cr = pd.read_csv(os.path.join(CACHE_DIR, 'eicu_creatinine.csv'),
                 usecols=['patientunitstayid', 'labresultoffset', 'labname', 'labresult'])
cr = cr[(cr['labname'] == 'creatinine') & cr['patientunitstayid'].isin(target)].copy()
cr['scr_umol'] = mgdl_to_umol(pd.to_numeric(cr['labresult'], errors='coerce'))
cr['dt_d'] = pd.to_numeric(cr['labresultoffset'], errors='coerce') / 1440.0
cr['patient_id'] = cr['patientunitstayid'].astype(str)
cr = clean_scr(cr[['patient_id', 'dt_d', 'scr_umol']])

# ── Baseline ─────────────────────────────────────────────────────────────────
pi = pat.set_index('patient_id')
cr['_hadm_d'] = cr['patient_id'].map(pi['_hadm_d'])
_info = pd.DataFrame({'age_num': pi['age_num'], 'female': pi['female'],
                      '_adm_d': pi['_hadm_d'], '_surg_d': np.nan,
                      'rrt': pi['rrt'], 'rrt_start_d': pi['rrt_start_d']}, index=pi.index)
_bl = kdigo2026_baseline(cr[['patient_id', 'dt_d', 'scr_umol']], _info, traj_max_d=TRAJ_MAX_D)
for _c in ['baseline_scr_umol', 'baseline_src', 'bl_remote', 'bl_admission', 'adm_egfr',
           'bl_nadir', 'bl_backcalc', 'aki_suspected_at_admission']:
    pat[_c] = pat['patient_id'].map(_bl[_c])
print("  baseline_src:", pat['baseline_src'].value_counts().to_dict())
print("  AKI suspected at admission (eGFR < 75):", int(pat['aki_suspected_at_admission'].fillna(False).sum()))
n_before = len(pat)
pat = pat[pat['baseline_scr_umol'].notna()].copy()
fl.step("Baseline serum creatinine available", n_before, len(pat))

# ── Trajectory + calendar day (POD0 = ICU admission day) ────────────────────
traj = cr[cr['patient_id'].isin(pat['patient_id']) & cr['dt_d'].between(0, TRAJ_MAX_D)].copy()
clock = traj['patient_id'].map(pat.set_index('patient_id')['_adm_clock_d'])
traj['pod'] = np.floor(clock + traj['dt_d'])
counts = traj[traj['dt_d'] <= 10].groupby('patient_id').size()
keep = set(counts[counts >= 2].index)
n_before = len(pat)
pat = pat[pat['patient_id'].isin(keep)].copy()
fl.step(">=2 sCr measurements in D0-D10 window", n_before, len(pat))

pop, traj_out = finalize_cohort(pat, traj[['patient_id', 'dt_d', 'scr_umol', 'pod']], COHORT_LABELS['eicu'])
fl.step("Final included population", len(pat), len(pop))
fl.save()
pop.to_pickle(f"{PREPARED_DIR}/pop_eicu.pkl")
traj_out.to_pickle(f"{PREPARED_DIR}/traj_eicu.pkl")
print(f"\n  Final N={len(pop)} | state5: {pop['state5'].value_counts().to_dict()}")
print(f"  RRT {int(pop['rrt'].sum())} (dated {int(pop['rrt_start_d'].notna().sum())})")
print("Done.")
