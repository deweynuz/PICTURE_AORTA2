#!/usr/bin/env python3
"""
s1_mimic.py — MIMIC-IV v3.1 cohort extraction (pipeline_article1).

Cohort (unchanged from v1): acute aortic pathology (ICD-9 441.* / ICD-10 I71.*)
with surgical repair of the aorta in the same hospitalisation (ICD-10-PCS thoracic
or abdominal aorta, Replacement/Restriction/Repair/Supplement, coronary codes
excluded); first qualifying admission per patient; ICU stay required.

pipeline_article1 changes (see ../CHANGELOG_v2.md):
  • t0 = first ICU admission of the stay (unchanged) — t0_src = 'icu_intime'.
  • Creatinine read from cache/mimic_creatinine.csv (grep of labevents on itemids
    50912/52546); cleaned (NaN, 10–2 000 µmol/L, same-time duplicates averaged).
  • Baseline: KDIGO 2026 hierarchy (common.kdigo2026_baseline; decision 2026-10-27):
    remote 7–365 d before admission → admission value if eGFR ≥ 75 → nadir of the
    stay excluding RRT → CKD-EPI back-calculation (eGFR 75).
  • RRT: ICD-10-PCS 5A1D70Z/80Z/90Z OR ICU procedureevents (dialysis items);
    rrt_start_d = first procedureevents start (days from t0) when available.
  • death_d / discharge_d from deathtime / dischtime (days from t0).
  • pod = calendar day of the sample − calendar day of the aortic procedure
    (procedures_icd.chartdate) — sensitivity analysis only.
  • Classification by the definitions engine (common.finalize_cohort).
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import (finalize_cohort, FunnelLogger, mgdl_to_umol, clean_scr,
                    kdigo2026_baseline, TRAJ_MAX_D)
from paths import RAW, PREPARED_DIR, FUNNEL_DIR, CACHE_DIR, COHORT_LABELS

RAWDIR = RAW['mimic']
fl = FunnelLogger('mimic', out_dir=FUNNEL_DIR)
CREAT_ITEMIDS = {50912, 52546}
RRT_PCS = {'5A1D70Z', '5A1D80Z', '5A1D90Z'}
RRT_ITEMIDS = {225441, 225802, 225803, 225805, 225809, 225955}   # icu/d_items, procedureevents

print("=" * 70)
print("  s1_mimic.py — MIMIC-IV v3.1 (pipeline_article1)")
print("=" * 70)

# ── Aortic-surgery procedure codes ───────────────────────────────────────────
d_proc = pd.read_csv(f"{RAWDIR}/hosp/d_icd_procedures.csv.gz")
m_body = d_proc['long_title'].str.contains('Thoracic Aorta|Abdominal Aorta', case=False, na=False)
m_cor = d_proc['long_title'].str.contains('Coronary Artery', case=False, na=False)
cand = d_proc[m_body & ~m_cor].copy()
cand['keep'] = cand['long_title'].str.contains('Replacement|Restriction|Repair|Supplement', case=False, na=False)
aortic_codes = set(cand.loc[cand['keep'], 'icd_code'].astype(str))

# ── Diagnosis ∩ procedure ────────────────────────────────────────────────────
diag = pd.read_csv(f"{RAWDIR}/hosp/diagnoses_icd.csv.gz")
n_total = diag['hadm_id'].nunique()
fl.step("Total database (N screened, hospitalizations)", n_total, n_total)
clean = diag['icd_code'].astype(str).str.replace('.', '', regex=False)
hadm_diag = set(diag.loc[clean.str.startswith('I71') |
                         diag['icd_code'].astype(str).str.startswith('441'), 'hadm_id'])
fl.step("Aortic pathology identification (ICD-9 441.*/ICD-10 I71.*)", n_total, len(hadm_diag))

proc = pd.read_csv(f"{RAWDIR}/hosp/procedures_icd.csv.gz")
proc['icd_code'] = proc['icd_code'].astype(str)
aproc = proc[proc['icd_code'].isin(aortic_codes)]
hadm_proc = set(aproc['hadm_id'])
target_hadm = hadm_diag & hadm_proc
fl.step("Surgical repair (thoracic/abdominal aortic PCS, same admission)", len(hadm_diag), len(target_hadm))

# ── Demographics, ICU stay, first admission per patient ─────────────────────
adm = pd.read_csv(f"{RAWDIR}/hosp/admissions.csv.gz")
adm = adm[adm['hadm_id'].isin(target_hadm)].copy()
for c in ['admittime', 'dischtime', 'deathtime']:
    adm[c] = pd.to_datetime(adm[c], errors='coerce')
adm = adm.merge(pd.read_csv(f"{RAWDIR}/hosp/patients.csv.gz"), on='subject_id', how='left')
icu = pd.read_csv(f"{RAWDIR}/icu/icustays.csv.gz")
icu = icu[icu['hadm_id'].isin(target_hadm)].copy()
icu['intime'] = pd.to_datetime(icu['intime'], errors='coerce')
icu_first = icu.sort_values('intime').drop_duplicates('hadm_id', keep='first')
adm = adm.merge(icu_first[['hadm_id', 'stay_id', 'intime', 'los']], on='hadm_id', how='inner')
fl.step("ICU admission present (t0 = ICU admission)", len(target_hadm), len(adm))
n_before = len(adm)
adm = adm.sort_values('admittime').drop_duplicates('subject_id', keep='first').copy()
fl.step("First qualifying admission per patient", n_before, len(adm))

# Surgery date (for calendar post-operative day): aortic procedure date of the stay,
# the latest one on or before the ICU admission date, else the earliest.
aproc = aproc[aproc['hadm_id'].isin(adm['hadm_id'])].copy()
aproc['chartdate'] = pd.to_datetime(aproc['chartdate'], errors='coerce')
aproc = aproc.merge(adm[['hadm_id', 'intime']], on='hadm_id')
before = aproc[aproc['chartdate'] <= aproc['intime'].dt.normalize()]
surg = before.sort_values('chartdate').groupby('hadm_id')['chartdate'].last()
surg = surg.combine_first(aproc.sort_values('chartdate').groupby('hadm_id')['chartdate'].first())

pat = pd.DataFrame()
pat['patient_id'] = adm['subject_id'].astype(str).values
pat['_subject'] = adm['subject_id'].values
pat['_hadm'] = adm['hadm_id'].values
pat['age_num'] = (adm['anchor_age'] + (adm['admittime'].dt.year - adm['anchor_year'])).values
pat['female'] = (adm['gender'] == 'F').astype(float).values
pat['weight_kg'] = np.nan
pat['emergency'] = adm['admission_type'].isin(['URGENT', 'EW EMER.', 'DIRECT EMER.']).astype(float).values
pat['dissection'] = np.nan
pat['cpb'] = np.nan
pat['cpb_hours'] = np.nan
pat['mort_inhospital'] = adm['hospital_expire_flag'].astype(float).values
pat['los_icu'] = pd.to_numeric(adm['los'], errors='coerce').values
pat['los_hospital'] = ((adm['dischtime'] - adm['admittime']).dt.total_seconds() / 86400).values
pat['ckd'] = np.nan
pat['vasopressor'] = np.nan
pat['ventilation'] = np.nan
pat['t0_src'] = 'icu_intime'
t0 = adm.set_index('subject_id')['intime']
died = adm['hospital_expire_flag'].values == 1
death_ts = adm['deathtime'].fillna(adm['dischtime'])
pat['death_d'] = np.where(died, ((death_ts - adm['intime']).dt.total_seconds() / 86400).values, np.nan)
pat['discharge_d'] = np.where(~died, ((adm['dischtime'] - adm['intime']).dt.total_seconds() / 86400).values, np.nan)
pat['_adm_d'] = ((adm['admittime'] - adm['intime']).dt.total_seconds() / 86400).values
pat['_surg_date'] = adm['hadm_id'].map(surg).values

# ── RRT (PCS of the stay OR ICU procedureevents, with start time) ───────────
rrt_hadm = set(proc.loc[proc['icd_code'].isin(RRT_PCS), 'hadm_id'])
pe = pd.read_csv(f"{RAWDIR}/icu/procedureevents.csv.gz", usecols=['hadm_id', 'itemid', 'starttime'])
pe = pe[pe['itemid'].isin(RRT_ITEMIDS) & pe['hadm_id'].isin(adm['hadm_id'])].copy()
pe['starttime'] = pd.to_datetime(pe['starttime'], errors='coerce')
pe = pe.merge(adm[['hadm_id', 'intime']], on='hadm_id')
pe['d'] = (pe['starttime'] - pe['intime']).dt.total_seconds() / 86400
rrt_start = pe.groupby('hadm_id')['d'].min()
pat['rrt'] = pat['_hadm'].map(lambda h: int(h in rrt_hadm or h in rrt_start.index))
pat['rrt_start_d'] = pat['_hadm'].map(rrt_start)

# ── Serum creatinine (cache) ─────────────────────────────────────────────────
cache = os.path.join(CACHE_DIR, 'mimic_creatinine.csv')
cr = pd.read_csv(cache, usecols=['subject_id', 'itemid', 'charttime', 'valuenum'])
cr = cr[cr['itemid'].isin(CREAT_ITEMIDS) & cr['subject_id'].isin(set(adm['subject_id']))].copy()
cr['charttime'] = pd.to_datetime(cr['charttime'], errors='coerce')
cr['scr_umol'] = mgdl_to_umol(pd.to_numeric(cr['valuenum'], errors='coerce'))
cr['patient_id'] = cr['subject_id'].astype(str)
cr['dt_d'] = (cr['charttime'] - cr['subject_id'].map(t0)).dt.total_seconds() / 86400
cr['_date'] = cr['charttime'].dt.normalize()
cr = clean_scr(cr[['patient_id', 'dt_d', 'scr_umol', '_date']])

# ── Baseline ─────────────────────────────────────────────────────────────────
pi = pat.set_index('patient_id')
cr['_adm_d'] = cr['patient_id'].map(pi['_adm_d'])
_info = pd.DataFrame({'age_num': pi['age_num'], 'female': pi['female'],
                      '_adm_d': pi['_adm_d'], '_surg_d': np.nan,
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

# ── Trajectory + calendar post-operative day ────────────────────────────────
traj = cr[cr['patient_id'].isin(pat['patient_id']) & cr['dt_d'].between(0, TRAJ_MAX_D)].copy()
sd = traj['patient_id'].map(pat.set_index('patient_id')['_surg_date'])
traj['pod'] = (traj['_date'] - pd.to_datetime(sd)).dt.days
counts = traj[traj['dt_d'] <= 10].groupby('patient_id').size()
keep = set(counts[counts >= 2].index)
n_before = len(pat)
pat = pat[pat['patient_id'].isin(keep)].copy()
fl.step(">=2 sCr measurements in D0-D10 window", n_before, len(pat))

pop, traj_out = finalize_cohort(pat, traj[['patient_id', 'dt_d', 'scr_umol', 'pod']], COHORT_LABELS['mimic'])
fl.step("Final included population", len(pat), len(pop))
fl.save()
pop.to_pickle(f"{PREPARED_DIR}/pop_mimic.pkl")
traj_out.to_pickle(f"{PREPARED_DIR}/traj_mimic.pkl")
print(f"\n  Final N={len(pop)} | state5: {pop['state5'].value_counts().to_dict()}")
print(f"  RRT {int(pop['rrt'].sum())} (dated {int(pop['rrt_start_d'].notna().sum())})")
print("Done.")
