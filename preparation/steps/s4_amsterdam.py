#!/usr/bin/env python3
"""
s4_amsterdam.py — AmsterdamUMCdb v1.0.2 cohort extraction (pipeline_article1).

Cohort (unchanged from v1): aortic surgery from the bedside surgical classification
(listitems) — cardiac branch 'D_Thoraxchirurgie_Aorta chirurgie' and vascular branch
'D/DMC_Algemene chirurgie_Vaatchirurgie' = 'Thoraco-abdominale aorta vervanging';
first admission per patient (admissioncount = 1, admittedat = 0).

All times are milliseconds relative to the first ICU admission; there is no clock
time and no hospital-level data (ICU only).

pipeline_article1 changes (see ../CHANGELOG_v2.md):
  • t0 = ICU admission (admittedat) — t0_src = 'icu_admit'; times made explicitly
    relative to admittedat.
  • listitems pre-filtered once (grep) to cache/amsterdam_listitems_aortic.csv;
    creatinine from cache/amsterdam_creatinine.csv (v1 cache); cleaned.
  • Baseline: KDIGO 2026 hierarchy (common.kdigo2026_baseline; decision 2026-10-27):
    remote 7–365 d before admission → admission value if eGFR ≥ 75 → nadir of the
    stay excluding RRT → CKD-EPI back-calculation (eGFR 75).
  • RRT (new): processitems 'CVVH' / 'Hemodialyse', dated → rrt_start_d
    (v1 had rrt = 0 hard-coded).
  • Mortality: ICU death (destination = 'Overleden'). v1 used dateofdeath, which
    also records deaths after discharge. death_d / discharge_d relative to t0
    (discharge = ICU discharge).
  • pod: not available (no clock time).
  • Classification by the definitions engine.
"""
import os, sys, subprocess
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import (finalize_cohort, FunnelLogger, clean_scr, kdigo2026_baseline, TRAJ_MAX_D)
from paths import RAW, PREPARED_DIR, FUNNEL_DIR, CACHE_DIR, COHORT_LABELS

RAWDIR = RAW['amsterdam']
fl = FunnelLogger('amsterdam', out_dir=FUNNEL_DIR)
CARDIAC_ITEM = 'D_Thoraxchirurgie_Aorta chirurgie'
VASC_ITEMS = {'D_Algemene chirurgie_Vaatchirurgie', 'DMC_Algemene chirurgie_Vaatchirurgie'}
VASC_AORTIC_VALUE = 'Thoraco-abdominale aorta vervanging'
SCR_ITEMS = {'Kreatinine (bloed)', 'A_Serum_Kreatinine'}
RRT_ITEMS = {'CVVH', 'Hemodialyse'}
MS_PER_DAY = 86_400_000

print("=" * 70)
print("  s4_amsterdam.py — AmsterdamUMCdb (pipeline_article1)")
print("=" * 70)

# ── Aortic-surgery admissions (pre-filtered listitems) ──────────────────────
lcache = os.path.join(CACHE_DIR, 'amsterdam_listitems_aortic.csv')
if not os.path.exists(lcache):
    with open(lcache, 'wb') as out:
        subprocess.run(['head', '-1', f"{RAWDIR}/listitems.csv"], stdout=out, check=True)
        subprocess.run(['grep', '-E', 'Aorta chirurgie|Thoraco-abdominale aorta vervanging',
                        f"{RAWDIR}/listitems.csv"], stdout=out, env={**os.environ, 'LC_ALL': 'C'})
li = pd.read_csv(lcache, encoding='latin-1', usecols=['admissionid', 'item', 'value'])
card = set(li.loc[li['item'] == CARDIAC_ITEM, 'admissionid'])
vasc = set(li.loc[li['item'].isin(VASC_ITEMS) & (li['value'] == VASC_AORTIC_VALUE), 'admissionid'])
target_adm = card | vasc

adm = pd.read_csv(f"{RAWDIR}/admissions.csv", encoding='latin-1')
n_total = adm['admissionid'].nunique()
fl.step("Total database (N screened, admissions)", n_total, n_total)
fl.step("Aortic surgery identification (cardiac + vascular branch)", n_total, len(target_adm),
        note=f"cardiac {len(card)} + vascular-only {len(vasc - card)}")
a = adm[adm['admissionid'].isin(target_adm)].copy()
n_before = len(a)
a = a.sort_values('admissionid').drop_duplicates('patientid', keep='first').copy()
fl.step("First qualifying admission per patient", n_before, len(a))
target_adm = set(a['admissionid'])


def grp_mid(s):
    """'60-69' -> 65 ; '80+' -> 85 ; '159-' -> 155 ; NaN -> NaN."""
    s = str(s)
    if s in ('nan', ''):
        return np.nan
    if s.endswith('+'):
        return float(s[:-1]) + 5
    if s.endswith('-'):
        return float(s[:-1]) - 5
    if '-' in s:
        lo, hi = s.split('-')
        return (float(lo) + float(hi)) / 2
    try:
        return float(s)
    except ValueError:
        return np.nan


# ── RRT (processitems, dated) ────────────────────────────────────────────────
pr = pd.read_csv(f"{RAWDIR}/processitems.csv", encoding='latin-1', usecols=['admissionid', 'item', 'start'])
pr = pr[pr['item'].isin(RRT_ITEMS) & pr['admissionid'].isin(target_adm)]
admitted = a.set_index('admissionid')['admittedat']
rrt_start = ((pr['start'] - pr['admissionid'].map(admitted)) / MS_PER_DAY).groupby(pr['admissionid']).min()

pat = pd.DataFrame()
pat['patient_id'] = a['admissionid'].astype(str).values
pat['_adm'] = a['admissionid'].values
pat['age_num'] = a['agegroup'].map(grp_mid).values
pat['female'] = (a['gender'] == 'Vrouw').astype(float).values
pat['weight_kg'] = a['weightgroup'].map(grp_mid).values
pat['emergency'] = (pd.to_numeric(a['urgency'], errors='coerce') == 1).astype(float).values
pat['dissection'] = np.nan
pat['cpb'] = np.nan
pat['cpb_hours'] = np.nan
pat['rrt'] = a['admissionid'].isin(rrt_start.index).astype(int).values
pat['rrt_start_d'] = a['admissionid'].map(rrt_start).values
icu_death = (a['destination'].astype(str) == 'Overleden').values
pat['mort_inhospital'] = icu_death.astype(float)          # ICU mortality (see docstring)
pat['mort_any_registry'] = a['dateofdeath'].notna().astype(float).values
pat['los_icu'] = (pd.to_numeric(a['lengthofstay'], errors='coerce') / 24.0).values
pat['los_hospital'] = np.nan
end_d = ((a['dischargedat'] - a['admittedat']) / MS_PER_DAY).values
death_d = ((a['dateofdeath'] - a['admittedat']) / MS_PER_DAY).values
pat['death_d'] = np.where(icu_death, np.where(np.isnan(death_d), end_d, death_d), np.nan)
pat['discharge_d'] = np.where(~icu_death, end_d, np.nan)
pat['ckd'] = np.nan
pat['vasopressor'] = np.nan
pat['ventilation'] = np.nan
pat['t0_src'] = 'icu_admit'

# ── Serum creatinine (cache, µmol/L) ─────────────────────────────────────────
cr = pd.read_csv(os.path.join(CACHE_DIR, 'amsterdam_creatinine.csv'))
cr = cr[cr['item'].isin(SCR_ITEMS) & cr['admissionid'].isin(target_adm)].copy()
cr['scr_umol'] = pd.to_numeric(cr['value'], errors='coerce')
cr['patient_id'] = cr['admissionid'].astype(str)
cr['dt_d'] = (pd.to_numeric(cr['measuredat'], errors='coerce') - cr['admissionid'].map(admitted)) / MS_PER_DAY
cr = clean_scr(cr[['patient_id', 'dt_d', 'scr_umol']])

# ── Baseline ─────────────────────────────────────────────────────────────────
pi = pat.set_index('patient_id')
_info = pd.DataFrame({'age_num': pi['age_num'], 'female': pi['female'],
                      '_adm_d': 0.0, '_surg_d': np.nan,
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

traj = cr[cr['patient_id'].isin(pat['patient_id']) & cr['dt_d'].between(0, TRAJ_MAX_D)].copy()
counts = traj[traj['dt_d'] <= 10].groupby('patient_id').size()
keep = set(counts[counts >= 2].index)
n_before = len(pat)
pat = pat[pat['patient_id'].isin(keep)].copy()
fl.step(">=2 sCr measurements in D0-D10 window", n_before, len(pat))

pop, traj_out = finalize_cohort(pat, traj[['patient_id', 'dt_d', 'scr_umol']], COHORT_LABELS['amsterdam'])
fl.step("Final included population", len(pat), len(pop))
fl.save()
pop.to_pickle(f"{PREPARED_DIR}/pop_amsterdam.pkl")
traj_out.to_pickle(f"{PREPARED_DIR}/traj_amsterdam.pkl")
print(f"\n  Final N={len(pop)} | state5: {pop['state5'].value_counts().to_dict()}")
print(f"  RRT {int(pop['rrt'].sum())} | ICU death {int(pop['mort_inhospital'].sum())}")
print("Done.")
