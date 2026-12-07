#!/usr/bin/env python3
"""
00_extract_pa.py  (pipeline v2)
================================
Prepare PICTURE AORTA (derivation cohort) for the manuscript pipeline.
Starts entirely from raw sources — no intermediate pickle dependency.

Cohort definition (same standard applied to all cohorts in pipeline v2):
  Patients with an ACUTE AORTIC PATHOLOGY (aneurysm or dissection) who
  underwent SURGICAL REPAIR of the aorta — cardiac surgery (ascending/arch,
  e.g. Bentall) or vascular surgery (descending/thoraco-abdominal/abdominal,
  open or endovascular). PICTURE AORTA / SOS AORTE is a dedicated aortic
  pathology registry: every recorded operation (d_bloc not null, on a
  patient with AAPath=1) is by construction a cardiac- or vascular-surgery
  repair of the aorta, so no separate procedure-code filter is needed here
  (unlike the 5 external general-ICU cohorts, which require explicit
  procedure identification — see raw_extract/0X_extract_*.py).

Raw inputs
----------
  base.xlsx           — REDCap full export (SOS AORTE, 4 events, all patients)
  NIP_lookup.xlsx      — IPP <-> NIP mapping (HEGP i2b2)
  final_sCr.csv        — i2b2 serum creatinine measurements (umol/L)

Outputs
-------
  prepared/pop_pa.pkl   — standardised patient-level table
  prepared/traj_pa.pkl  — creatinine trajectory D0-D10
  funnel_logs/funnel_pa.json — exact, code-computed inclusion/exclusion funnel

Clinical definitions (KDIGO staging, AKD, clinical category, baseline sCr
back-calculation) are imported from common/kdigo.py — the single source of
truth shared by every cohort script in pipeline v2.
"""

import os, sys, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
PIPELINE_ROOT = os.path.dirname(HERE)
sys.path.insert(0, PIPELINE_ROOT)
from common import (
    ckdepi_2021, ckdepi_inverse, FunnelLogger,
)
from paths import RAW, PREPARED_DIR, FUNNEL_DIR

RAW_DIR = RAW['pa']
OUT = PREPARED_DIR

fl = FunnelLogger('pa', out_dir=FUNNEL_DIR)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

# i2b2 concept codes for serum creatinine
SCR_CODES = ['BIO:20104', 'BIO:16153', 'BIO:1006']

print("=" * 70)
print("  00_extract_pa.py — PICTURE AORTA cohort extraction (from raw)")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — Load raw data
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Section 1: Loading raw data ──────────────────────────────────────")

print("  Reading base.xlsx …")
raw = pd.read_excel(os.path.join(RAW_DIR, 'base.xlsx'))
print(f"    Rows: {len(raw):,}  |  Events: {raw['redcap_event_name'].value_counts().to_dict()}")

print("  Reading NIP_lookup.xlsx …")
# NIP_lookup maps REDCap IPP → hospital identifier; used only as backup for
# patients whose IPP does NOT directly appear in final_sCr.csv.
# For most patients the IPP is the same identifier as the NIP used in i2b2.
nip_lkp = pd.read_excel(os.path.join(RAW_DIR, 'NIP_lookup.xlsx'))[['IPP_redcap', 'NIP', 'DANS_I2B2']].copy()
nip_lkp['NIP_hosp'] = nip_lkp['NIP'].astype('Int64').astype(str)
nip_lkp = nip_lkp.rename(columns={'IPP_redcap': 'ipp'})

print("  Reading final_sCr.csv …")
scr_i2b2 = pd.read_csv(os.path.join(RAW_DIR, 'final_sCr.csv'), index_col=0)
scr_i2b2['start_date'] = pd.to_datetime(scr_i2b2['start_date'], utc=True)
scr_i2b2['NIP']        = scr_i2b2['NIP'].astype(str)
scr_i2b2 = scr_i2b2[scr_i2b2['concept_cd'].isin(SCR_CODES)].copy()
print(f"    {len(scr_i2b2):,} measurements  |  {scr_i2b2['NIP'].nunique()} patients")
scr_i2b2['scr_file'] = 'final_sCr'

# pipeline_article1 (2026-11-05): union with the EDS re-extraction Scrv2/04_creatinine_plasmatique.csv
# (Louis's own i2b2 module, IPP -> patient_num). Each file holds patients the other lacks, so both
# are kept; duplicates (same patient, timestamp, value to 0.1 µmol/L) are dropped. NIP := IPP_redcap
# (= the REDCap `ipp`, the key used below). Timestamps are local time in both files.
SCR_V2 = os.path.join(RAW_DIR, 'Scrv2', '04_creatinine_plasmatique.csv')
if os.path.exists(SCR_V2):
    print("  Reading Scrv2/04_creatinine_plasmatique.csv …")
    _n = pd.read_csv(SCR_V2, low_memory=False)
    _n = _n[(_n['type'] == 'creatinine') & _n['concept_cd'].isin(SCR_CODES)]
    _n = pd.DataFrame({'patient_enc': _n['patient_enc'].values, 'encounter_enc': _n['encounter_enc'].values,
                       'concept_cd': _n['concept_cd'].values,
                       'start_date': pd.to_datetime(_n['start_date'], utc=True).values,
                       'nval_num': _n['nval_num'].values, 'units_cd': _n['units_cd'].values,
                       'NIP': _n['IPP_redcap'].astype(str).values, 'scr_file': 'Scrv2'})
    _p_old, _p_new = set(scr_i2b2['NIP']), set(_n['NIP'])
    scr_i2b2 = pd.concat([scr_i2b2, _n], ignore_index=True)
    scr_i2b2['start_date'] = pd.to_datetime(scr_i2b2['start_date'], utc=True)
    scr_i2b2['_r'] = scr_i2b2['nval_num'].round(1)
    _before = len(scr_i2b2)
    scr_i2b2 = (scr_i2b2.sort_values('scr_file')
                .drop_duplicates(['NIP', 'start_date', '_r']).drop(columns='_r').reset_index(drop=True))
    print(f"    union: {len(scr_i2b2):,} measurements ({_before - len(scr_i2b2):,} duplicates dropped)  |  "
          f"{scr_i2b2['NIP'].nunique()} patients (final_sCr only {len(_p_old - _p_new)}, Scrv2 only {len(_p_new - _p_old)}, both {len(_p_old & _p_new)})")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — Parse REDCap events → patient-level table
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Section 2: REDCap event parsing ──────────────────────────────────")

# ── Event: prise_en_charge (clinical data + creatinine + outcomes) ────────────
PEC_COLS = [
    'ipp',
    # Demographics & anthropometrics
    'poids', 'taille', 'bmi',
    # Comorbidities
    'coronarien', 'bpco', 'bpco_level', 'sas', 'irc', 'dyalise',
    'diab', 'hta', 'tabac', 'tabac_paquet', 'dyslip', 'aomi',
    'steno_carot', 'steno_type___1', 'steno_type___2', 'steno_type___3',
    'avc', 'acfa', 'thrombo', 'cancer', 'cancer_type', 'patho_pred',
    'malad_tiss_autre', 'toxique', 'valvulopath_ao',
    'type_valv_ao___1', 'type_valv_ao___2',
    # Aortic pathology fields
    'da', 'da_type', 'aa',
    'aa_type___1', 'aa_type___2', 'aa_type___3', 'aa_type___4', 'aa_type___9',
    'diag_ao___1', 'diag_ao___2', 'diag_ao___3', 'diag_ao___4',
    'diag_ao___5', 'diag_ao___6', 'diag_ao___7', 'diag_ao___8', 'diag_ao___9',
    'dissec_lesion___1', 'dissec_lesion___2', 'dissec_lesion___3',
    'presentation___1', 'presentation___2', 'presentation___3',
    # Family history, surgical/medical history, medications
    'asa',
    'av_chir', 'ac_chir',
    'statine', 'iec_ara2', 'inhib_calc', 'betabloq', 'diuret',
    'metformine', 'ado', 'cortico',
    'aap___1', 'aap___2', 'aap___3', 'aap___4', 'aap___5',
    'avk', 'naco', 'naco_type', 'hepar', 'hepar_type',
    # Pre-hospital / arrival
    'dh_appel', 'dh_pec', 'dh_arriv', 'd_symp',
    'entree', 'entree_service', 'unite_type',
    'fc_ph', 'pas_ph', 'pad_ph', 'pam_ph',
    # Diagnosis / surgery
    'diag', 'urg_interv', 'interv', 'interv_type', 'interv_loc', 'd_bloc',
    # Creatinine (REDCap-entered, µmol/L)
    'creat_sspi', 'creat_rea_j0', 'creat_j1', 'creat_j2', 'creat_j7',
    # Haemoglobin at ICU arrival (g/dL) — article 1 exploratory profile (2026-11-12)
    'hb_rea_j0',
    # CPB (CEC)
    'cec', 'cec_temps',
    # Surgery duration and post-op unit arrival (t0, pipeline_article1)
    'bloc_tps', 'service_j0', 'date_service', 'h_service',
    # ICU / hospitalisation outcomes
    'hospit_rea',       # binary: admitted to ICU/REA
    'rea_hospit_nb',    # number of ICU stays
    'rea_tps',          # ICU LOS in days  ← key variable
    'cathecol_rea',     # days on vasopressors
    'cathecol_rea_fin', # date of vasopressor weaning
    'ventil_rea',       # days on mechanical ventilation
    'eer_rea',          # RRT during ICU stay (binary)
    'eer_rea_j',        # days of RRT
    'eer_rea_sortie',   # discharged from ICU on RRT
    # Renal complications (REDCap-coded)
    'cp_renale___1', 'cp_renale___2', 'cp_renale___3',
    # Outcomes
    'dcd_hospit', 'd_hospit_fin',
]

# Only keep columns that exist in the export
PEC_COLS = [c for c in PEC_COLS if c in raw.columns]

pec = (raw[raw['redcap_event_name'] == 'prise_en_charge_so_arm_1'][PEC_COLS]
       .drop_duplicates(subset='ipp')
       .reset_index(drop=True))

# ── Event: identite (demographics) ───────────────────────────────────────────
ID_COLS = [c for c in ['ipp', 'sexe', 'ddn', 'name1', 'name2', 'prenom'] if c in raw.columns]
identite = (raw[raw['redcap_event_name'] == 'identite_arm_1'][ID_COLS]
            .drop_duplicates(subset='ipp')
            .reset_index(drop=True))

# ── Event: fin_suivi (long-term follow-up) ────────────────────────────────────
FS_COLS = [c for c in ['ipp', 'etat_suivi', 'dcd_date', 'dcd_cause', 'dcd_loc'] if c in raw.columns]
fin_suivi = (raw[raw['redcap_event_name'].isin(['fin_suivi_arm_1', 'fin_du_suivi_arm_1'])][FS_COLS]
             .drop_duplicates(subset='ipp')
             .reset_index(drop=True))

# ── Merge to patient-level ────────────────────────────────────────────────────
df = (pec
      .merge(identite,  on='ipp', how='left')
      .merge(fin_suivi, on='ipp', how='left'))

# NIP for i2b2 creatinine matching:
# The IPP field in REDCap directly matches the NIP column in final_sCr.csv
# (verified: old-style and new-style identifiers both appear in the same format
#  in both REDCap ipp and final_sCr NIP).
# The NIP_lookup hospital NIP is a different namespace — not used for i2b2 matching.
df['NIP'] = df['ipp'].astype(str)

# Add DANS_I2B2 flag from lookup (informational only)
df = df.merge(nip_lkp[['ipp', 'DANS_I2B2']], on='ipp', how='left')

print(f"  Patient-level table: N={len(df)}")

# ── Parse datetime columns ────────────────────────────────────────────────────
for col in ['dh_arriv', 'dh_appel', 'dh_pec', 'd_bloc', 'ddn',
            'dcd_date', 'cathecol_rea_fin', 'date_service', 'd_hospit_fin']:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors='coerce', utc=True)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — Derived variables: pathology classification + surgical flags
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Section 3: Aortic pathology classification ───────────────────────")

# DTA = type A dissection (without intramural haematoma or penetrating ulcer)
df['DTA'] = np.where(
    (df['diag_ao___1'] == 1) &
    ((df['dissec_lesion___2'] != 1) | (df['dissec_lesion___3'] != 1)),
    1, 0)

# DTB = type B dissection (without intramural haematoma or penetrating ulcer)
df['DTB'] = np.where(
    (df['diag_ao___2'] == 1) &
    ((df['dissec_lesion___2'] != 1) | (df['dissec_lesion___3'] != 1)),
    1, 0)

# Intramural haematoma and penetrating aortic ulcer
df['homeAo'] = np.where(df['dissec_lesion___3'] == 1, 1, 0)
df['ulcAo']  = np.where(df['dissec_lesion___2'] == 1, 1, 0)

# Rupture
df['rupture'] = np.where(df['diag_ao___7'] == 1, 1, 0)

# Symptomatic aortic aneurysm (not incidental/asymptomatic)
df['AAo_sympto'] = np.where(
    ((df['diag_ao___9'] == 1) | (df['diag_ao___3'] == 1) | (df['diag_ao___4'] == 1) |
     (df['diag_ao___5'] == 1) | (df['diag_ao___6'] == 1)) &
    (df['presentation___3'] != 1),   # presentation___3 = asymptomatic
    1, 0)

# AAPath = any acute aortic pathology
df['AAPath'] = np.where(
    (df['DTA'] == 1) | (df['DTB'] == 1) | (df['homeAo'] == 1) |
    (df['ulcAo'] == 1) | (df['rupture'] == 1) | (df['AAo_sympto'] == 1),
    1, 0)

# dissection flag (DTA or DTB)
df['dissection'] = ((df['DTA'] == 1) | (df['DTB'] == 1)).astype(int)

# Operated = surgery date recorded
df['opere']     = np.where(df['d_bloc'].notna(), 1, 0)
df['opere_24h'] = np.where(
    df[['dh_arriv', 'd_bloc']].notna().all(axis=1),
    np.where(
        (df['d_bloc'] >= df['dh_arriv']) &
        (df['d_bloc'] <= df['dh_arriv'] + pd.Timedelta(hours=24)),
        1, 0),
    np.nan)

# Emergency surgery — REDCap field urg_interv: 1 = programmé ; 2 = urgent ; 3 = très urgent ; 4 = sauvetage.
# Décision de Louis (2026-11-14) : urgent = codes 2, 3, 4 et valeur manquante ; programmé = code 1.
df['emergency'] = (pd.to_numeric(df['urg_interv'], errors='coerce') != 1).astype(float)

# CPB (CEC)
df['cpb']       = pd.to_numeric(df.get('cec',      pd.Series(np.nan, index=df.index)), errors='coerce')
df['cpb_min']   = pd.to_numeric(df.get('cec_temps', pd.Series(np.nan, index=df.index)), errors='coerce')
df['cpb_hours'] = (df['cpb_min'] / 60).where(df['cpb_min'].notna())

# Age at admission (dh_arriv – ddn, years)
df['age'] = ((df['dh_arriv'] - df['ddn']).dt.total_seconds() / (365.25 * 86400)).round(1)
df['sexe_bin'] = (pd.to_numeric(df['sexe'], errors='coerce') == 2)   # True = female

for v in ['DTA','DTB','homeAo','ulcAo','rupture','AAo_sympto','AAPath','opere']:
    n = int(df[v].sum())
    print(f"  {v}: {n} ({100*n/len(df):.1f}%)")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — Comorbidities + renal flags
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Section 4: Comorbidities ─────────────────────────────────────────")

def _as01(s):
    return (pd.to_numeric(s, errors='coerce').fillna(0) > 0).astype('int64')

def any1(df, cols):
    existing = [c for c in cols if c in df.columns]
    if not existing:
        return pd.Series(np.nan, index=df.index, dtype='float')
    return (_as01(df[existing].max(axis=1)) > 0).astype('int64')

# HTA: 1=absent, 2=treated, 3=untreated → binary >1
df['hta_bin'] = (pd.to_numeric(df['hta'], errors='coerce') > 1).astype('int64')

cv_cols = ['coronarien', 'hta_bin', 'dyslip', 'diab', 'aomi',
           'steno_carot', 'avc', 'acfa', 'valvulopath_ao']
existing_cv = [c for c in cv_cols if c in df.columns]
df['cv_comorbidity_any']   = any1(df, cv_cols)
df['cv_comorbidity_count'] = (
    pd.concat([_as01(df[c]) for c in existing_cv], axis=1).sum(axis=1).clip(upper=5))

# Renal complications (REDCap-coded: 1=AKI no RRT, 2=AKI+RRT, 3=other)
df['aki_no_rrt']             = any1(df, ['cp_renale___1'])
df['aki_with_rrt']           = any1(df, ['cp_renale___2'])
df['renal_comp_other']       = any1(df, ['cp_renale___3'])
df['renal_complication_any'] = any1(df, ['cp_renale___1', 'cp_renale___2', 'cp_renale___3'])

# RRT during ICU stay (eer_rea = Epuration Extra-Rénale)
df['rrt_rea'] = _as01(df.get('eer_rea', pd.Series(0, index=df.index)))

# CKD
df['ckd_baseline']          = _as01(df.get('irc',    pd.Series(0, index=df.index)))
df['ckd_dialysis_baseline'] = _as01(df.get('dyalise', pd.Series(0, index=df.index)))

print(f"  HTA: {df['hta_bin'].sum()}  |  Diabetes: {_as01(df.get('diab', pd.Series())).sum()}")
print(f"  CKD: {df['ckd_baseline'].sum()}  |  CKD on dialysis: {df['ckd_dialysis_baseline'].sum()}")
print(f"  RRT (eer_rea): {df['rrt_rea'].sum()}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — Inclusion filters
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Section 5: Inclusion filters ─────────────────────────────────────")

n_total = len(df)
fl.step("Total database (N screened)", n_total, n_total)

# 5a. Acute aortic pathology only
n_before = len(df)
df = df[df['AAPath'] == 1].copy()
fl.step("Aortic pathology identification (AAPath=1)", n_before, len(df),
        note="clinical adjudication: dissection, IMH, PAU, symptomatic aneurysm, or rupture")

# 5b. Operated patients only (d_bloc not null = surgical date recorded) —
# SOS AORTE is a dedicated aortic-pathology surgery registry: every
# recorded operation is by construction a cardiac- or vascular-surgery
# repair of the aorta (Bentall/ascending-arch replacement = cardiac;
# descending/thoraco-abdominal/abdominal open or endovascular repair =
# vascular). No separate procedure-code filter is required, unlike the
# 5 external general-ICU cohorts.
n_before = len(df)
df = df[df['opere'] == 1].copy()
fl.step("Surgical repair performed (cardiac or vascular; d_bloc recorded)", n_before, len(df))

# 5c. Chronic dialysis before surgery excluded (decision 2026-11-05; variable available in
# SOS AORTE only — declared limitation for the external cohorts)
n_before = len(df)
df = df[df['ckd_dialysis_baseline'] != 1].copy()
fl.step("No chronic dialysis before surgery", n_before, len(df), note="REDCap `dyalise` = 1 excluded")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — t0, baseline serum creatinine            [pipeline_article1, 2026-10-23]
# ─────────────────────────────────────────────────────────────────────────────
# Changes since the first version of the pipeline:
#   • t0 = arrival in the post-operative unit (date_service + h_service), as in
#     the ICU cohorts; fallback d_bloc + bloc_tps (min); fallback d_bloc + median
#     observed delay. d_bloc = START of surgery.
#   • Baseline: SSPI is the PRE-operative holding area (SSPI -> bloc -> ICU), so
#     creat_sspi is a pre-op value. Cascade: i2b2 remote pre-admission (median)
#     -> i2b2 first pre-op value (arrival .. d_bloc) -> creat_sspi.
print("\n── Section 6: t0 and baseline creatinine ────────────────────────────")

df = df.drop_duplicates(subset='NIP').copy()

# ── 6a. t0 ───────────────────────────────────────────────────────────────────
T0_MAX_DELAY_H = 48.0   # plausibility window for (t0 - d_bloc)

def _icu_arrival(r):
    d, h = r.get('date_service'), r.get('h_service')
    if pd.isna(d) or h is None or (isinstance(h, float) and np.isnan(h)):
        return pd.NaT
    try:
        if isinstance(h, str):
            h = pd.to_datetime(h).time()
        return pd.Timestamp.combine(pd.Timestamp(d).date(), h).tz_localize('UTC')
    except Exception:
        return pd.NaT

df['icu_in'] = df.apply(_icu_arrival, axis=1)
delay_icu = (df['icu_in'] - df['d_bloc']).dt.total_seconds() / 3600
ok_icu = delay_icu.gt(0) & delay_icu.le(T0_MAX_DELAY_H)
bloc_min = pd.to_numeric(df.get('bloc_tps'), errors='coerce')
ok_dur = bloc_min.gt(0) & bloc_min.le(T0_MAX_DELAY_H * 60)
MEDIAN_DELAY_H = float(delay_icu[ok_icu].median())

df['t0'] = df['d_bloc'] + pd.to_timedelta(MEDIAN_DELAY_H, unit='h')
df['t0_src'] = 'd_bloc+median_delay'
df.loc[ok_dur, 't0'] = df.loc[ok_dur, 'd_bloc'] + pd.to_timedelta(bloc_min[ok_dur], unit='m')
df.loc[ok_dur, 't0_src'] = 'd_bloc+bloc_tps'
df.loc[ok_icu, 't0'] = df.loc[ok_icu, 'icu_in']
df.loc[ok_icu, 't0_src'] = 'icu_arrival'
df['t0_delay_h'] = (df['t0'] - df['d_bloc']).dt.total_seconds() / 3600
print(f"  t0 source: {df['t0_src'].value_counts().to_dict()}  "
      f"(median d_bloc→ICU delay {MEDIAN_DELAY_H:.1f} h)")

# ── 6b. i2b2 creatinine: clean once (dedup identical timestamps, drop NaN) ──
scr_c = scr_i2b2.dropna(subset=['nval_num']).copy()
scr_c = (scr_c.groupby(['NIP', 'start_date'], as_index=False)['nval_num'].mean())
scr_c = scr_c[scr_c['nval_num'].between(10, 2000)]
scr_m = scr_c.merge(df[['NIP', 'dh_arriv', 'd_bloc', 't0']], on='NIP', how='inner')
scr_m['h_arriv'] = (scr_m['start_date'] - scr_m['dh_arriv']).dt.total_seconds() / 3600
scr_m['h_bloc']  = (scr_m['start_date'] - scr_m['d_bloc']).dt.total_seconds() / 3600
scr_m['h_t0']    = (scr_m['start_date'] - scr_m['t0']).dt.total_seconds() / 3600

age_map    = df.set_index('NIP')['age'].to_dict()
female_map = df.set_index('NIP')['sexe_bin'].to_dict()
ckd_map    = df.set_index('NIP')['ckd_baseline'].to_dict()

# ── 6c. baseline — KDIGO 2026 hierarchy (decision 2026-10-27) ───────────────
# common.kdigo2026_baseline: remote 7–365 d before arrival (median, no back-calc)
# → admission value (first i2b2 value from 7 d before arrival to the incision, else
# REDCap creat_sspi) if CKD-EPI eGFR ≥ 75 or known CKD → nadir of the stay excluding
# RRT (not usable when RRT occurred: eer_rea is not dated) → back-calculation eGFR 75.
from common import kdigo2026_baseline, TRAJ_MAX_D
df['_creat_sspi_num'] = pd.to_numeric(df['creat_sspi'], errors='coerce')
_di = df.set_index('NIP')
_cr = pd.DataFrame({'patient_id': scr_m['NIP'], 'dt_d': scr_m['h_t0'] / 24, 'scr_umol': scr_m['nval_num']})
_info = pd.DataFrame({
    'age_num': _di['age'], 'female': _di['sexe_bin'].astype(float),
    '_adm_d': (_di['dh_arriv'] - _di['t0']).dt.total_seconds() / 86400,
    '_surg_d': -_di['t0_delay_h'] / 24,
    'rrt': _di['rrt_rea'], 'rrt_start_d': np.nan}, index=_di.index)
_bl = kdigo2026_baseline(_cr, _info, ckd_map=ckd_map,
                         extra_admission=_di['_creat_sspi_num'], traj_max_d=TRAJ_MAX_D)
for _c in ['baseline_scr_umol', 'baseline_src', 'bl_remote', 'bl_admission', 'adm_egfr',
           'bl_nadir', 'bl_backcalc', 'aki_suspected_at_admission']:
    df[_c] = df['NIP'].map(_bl[_c])
print("  AKI suspected at admission (eGFR < 75):", int(df['aki_suspected_at_admission'].fillna(False).sum()))
print("  Baseline sCr source breakdown:")
for src, n in df['baseline_src'].value_counts().items():
    print(f"    {src:<35s}  N={n}")

n_before = len(df)
df = df[df['baseline_scr_umol'].notna()].copy()
fl.step("Baseline serum creatinine available", n_before, len(df))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — Post-operative creatinine trajectory (D0–D10 from t0)
#             i2b2 (time-stamped) + REDCap values NOT already present in i2b2
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Section 7: Post-operative creatinine trajectory ──────────────────")
bl_map = df.set_index('NIP')['baseline_scr_umol'].to_dict()

# ── 7a. i2b2 measurements relative to t0 ────────────────────────────────────
traj_i2b2 = (scr_m[scr_m['NIP'].isin(df['NIP']) & scr_m['h_t0'].between(0, 11 * 24)]
             [['NIP', 'h_t0', 'nval_num']]
             .rename(columns={'h_t0': 'dt_postop_h', 'nval_num': 'scr_umol'}))
traj_i2b2['source'] = 'i2b2'

# ── 7b. REDCap post-op values: drop those already in i2b2, re-time the rest ──
# Search windows (hours after d_bloc) used to recognise the same sample in i2b2,
# and the time assigned (hours after d_bloc, or t0) when it is not found.
# Real timing verified on i2b2 matches 2026-10-23: rea_j0 ≈ +8 h, j1 ≈ +25 h,
# j2 ≈ +49 h, j7 ≈ +168 h after d_bloc.
RC_POSTOP = {
    #  column        (window lo, hi) h after d_bloc   assigned time if unmatched
    'creat_rea_j0': ((0, 36),    't0'),
    'creat_j1':     ((6, 48),    24.0),
    'creat_j2':     ((24, 72),   48.0),
    'creat_j7':     ((120, 216), 168.0),
}
MATCH_TOL_UMOL = 0.5
rc_rows, rc_report = [], {}
dfi = df.set_index('NIP')
for col, ((lo, hi), assigned) in RC_POSTOP.items():
    if col not in df.columns:
        continue
    v = df[['NIP', col]].copy()
    v['val'] = pd.to_numeric(v[col], errors='coerce')
    v = v.dropna(subset=['val'])
    cand = scr_m.merge(v[['NIP', 'val']], on='NIP')
    hit = cand[cand['h_bloc'].between(lo, hi) & ((cand['nval_num'] - cand['val']).abs() < MATCH_TOL_UMOL)]
    matched = set(hit['NIP'])
    keep = v[~v['NIP'].isin(matched)].copy()
    if assigned == 't0':
        keep['dt_postop_h'] = 0.0
    else:
        keep['dt_postop_h'] = assigned - keep['NIP'].map(dfi['t0_delay_h'])
    keep = keep[keep['dt_postop_h'].between(0, 11 * 24)]
    rc_report[col] = dict(n=len(v), duplicate_of_i2b2=len(matched & set(v['NIP'])), kept=len(keep))
    keep['source'] = 'redcap_' + col
    rc_rows.append(keep.rename(columns={'val': 'scr_umol'})[['NIP', 'dt_postop_h', 'scr_umol', 'source']])
print("  REDCap post-op values (duplicates of i2b2 removed):")
for k, r in rc_report.items():
    print(f"    {k:<14s} n={r['n']}  duplicate_of_i2b2={r['duplicate_of_i2b2']}  kept={r['kept']}")
traj_rc = pd.concat(rc_rows, ignore_index=True) if rc_rows else pd.DataFrame(
    columns=['NIP', 'dt_postop_h', 'scr_umol', 'source'])

# ── 7c. Combine, compute scr_norm ────────────────────────────────────────────
traj_raw = pd.concat([traj_i2b2, traj_rc], ignore_index=True)
traj_raw['scr_umol'] = pd.to_numeric(traj_raw['scr_umol'], errors='coerce')
traj_raw = traj_raw[traj_raw['scr_umol'].between(10, 2000)].copy()
traj_raw['dt_d'] = traj_raw['dt_postop_h'] / 24

# Calendar post-operative day (decided 2026-10-23): POD0 = calendar day of the
# surgery (d_bloc). i2b2 and REDCap times are local clock times (i2b2 labels
# them +00:00; sampling peaks at 06:00 and 08:00), so dates are taken as is.
_t0  = traj_raw['NIP'].map(df.set_index('NIP')['t0'])
_bl0 = traj_raw['NIP'].map(df.set_index('NIP')['d_bloc']).dt.normalize()
_ts  = _t0 + pd.to_timedelta(traj_raw['dt_postop_h'], unit='h')
traj_raw['pod'] = (_ts.dt.normalize() - _bl0).dt.days
# Keep D0–D10 after t0 (elapsed, for LCMM) OR up to the end of POD10 (calendar)
traj_raw = traj_raw[(traj_raw['dt_d'] <= 10) | (traj_raw['pod'] <= 10)].copy()
traj_raw['baseline_scr'] = traj_raw['NIP'].map(bl_map)
traj_raw = traj_raw[traj_raw['baseline_scr'].notna() & (traj_raw['baseline_scr'] > 0)]
traj_raw['scr_norm']   = traj_raw['scr_umol'] / traj_raw['baseline_scr']
traj_raw['scr_norm_c'] = traj_raw['scr_norm'].clip(0.3, 5.0)

# ── 7d. Require ≥ 2 measurements D0–D10 (inclusion criterion) ────────────────
meas_per_pt = traj_raw.groupby('NIP').size()
valid_nips  = set(meas_per_pt[meas_per_pt >= 2].index)

n_before = len(df)
_n0 = int((~df['NIP'].isin(meas_per_pt.index)).sum())
_n1 = int(df['NIP'].isin(meas_per_pt[meas_per_pt == 1].index).sum())
_in_i2b2 = int(df['NIP'].isin(set(traj_raw.loc[traj_raw['source'] == 'i2b2', 'NIP'])).sum()) if 'source' in traj_raw else -1
df    = df[df['NIP'].isin(valid_nips)].copy()
fl.step("≥2 sCr measurements in D0–D10 window", n_before, len(df),
        note=f"i2b2 + REDCap values absent from i2b2; t0 = post-op unit arrival; excluded: {_n0} with no post-op sCr, "
             f"{_n1} with one; patients with any i2b2 post-op sCr before this step: {_in_i2b2}")

# ── 7e. Build final trajectory for included patients only ─────────────────────
traj = (traj_raw[traj_raw['NIP'].isin(valid_nips)]
        [['NIP', 'dt_d', 'pod', 'scr_umol', 'scr_norm', 'scr_norm_c', 'source']]
        .sort_values(['NIP', 'dt_d'])
        .reset_index(drop=True))

traj['patient_id'] = traj['NIP']
traj['cohort']     = 'PICTURE AORTA'

print(f"  Trajectory: {len(traj):,} measurements  |  {traj['NIP'].nunique()} patients")
print(f"    by source: {traj['source'].value_counts().to_dict()}")
# ─────────────────────────────────────────────────────────────────────────────
# SECTIONS 8–10 — Renal classification by the definitions engine  [pipeline_article1]
# ─────────────────────────────────────────────────────────────────────────────
# v1 staged/classified here with a local copy of the rules; v2 uses the single
# definitions engine (common.apply_definitions → definitions/, DefinitionConfig.v2:
# AKI D0–D7, AKD evaluation 6.5–10.5 days after t0).
print("\n── Sections 8–10: renal classification (definitions engine) ─────────")
from common import apply_definitions, ARTICLE1_POP_COLUMNS
_end_d   = (pd.to_datetime(df.get('d_hospit_fin'), errors='coerce', utc=True) - df['t0']).dt.total_seconds() / 86400
_death_d = (pd.to_datetime(df.get('dcd_date'), errors='coerce', utc=True) - df['t0']).dt.total_seconds() / 86400
_died    = pd.to_numeric(df.get('dcd_hospit'), errors='coerce') == 1
df['death_d']     = np.where(_died, _death_d.fillna(_end_d), np.nan)
df['discharge_d'] = np.where(~_died & _end_d.notna(), _end_d, np.nan)
df['rrt_start_d'] = np.nan                       # eer_rea is not dated in SOS AORTE

_pat = pd.DataFrame({
    'patient_id': df['NIP'].astype(str).values,
    'baseline_scr_umol': df['baseline_scr_umol'].values,
    'rrt': df['rrt_rea'].values,
    'rrt_start_d': df['rrt_start_d'].values,
    'death_d': df['death_d'].values,
    'discharge_d': df['discharge_d'].values,
    'mort_inhospital': pd.to_numeric(df.get('dcd_hospit'), errors='coerce').values,
})
_pat, _traj_cls = apply_definitions(
    _pat, traj.drop(columns=['patient_id']).rename(columns={'NIP': 'patient_id'})[['patient_id', 'dt_d', 'scr_umol', 'pod', 'source']],
    'PICTURE AORTA')
_pat = _pat.set_index('patient_id')
for c in ['aki', 'eval_available', 'eval_source', 'last_known_d', 'resolution', 'event_source',
          'rrt_timing_known', 'max_scr_norm',
          'aki_duration_h', 'aki_course', 'aki_duration_censored', 'rrt_start_d_eff'] + ARTICLE1_POP_COLUMNS:
    df[c] = df['NIP'].astype(str).map(_pat[c]).values
traj = (_traj_cls.rename(columns={'patient_id': 'NIP'})
        .assign(patient_id=lambda d: d['NIP'], scr_norm_c=lambda d: d['scr_norm'].clip(0.3, 5.0)))
traj['cohort'] = 'PICTURE AORTA'
print(f"  state5: {df['state5'].value_counts().to_dict()}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 11 — Assemble standardised pop_pa table
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Section 11: Assembling standardised population table ─────────────")

pop = pd.DataFrame()
pop['patient_id'] = df['NIP'].values
pop['cohort']     = 'PICTURE AORTA'

# ── Demographics ──────────────────────────────────────────────────────────────
pop['age_num']   = df['age'].values
pop['female']    = df['sexe_bin'].astype(float).values
pop['weight_kg'] = pd.to_numeric(df.get('poids', pd.Series(np.nan)), errors='coerce').values

# ── Pathology ─────────────────────────────────────────────────────────────────
pop['emergency']   = df['emergency'].values
pop['dissection']  = df['dissection'].values
pop['DTA']         = df['DTA'].values
pop['DTB']         = df['DTB'].values
pop['AAPath']      = df['AAPath'].values

# ── Surgery ───────────────────────────────────────────────────────────────────
pop['cpb']        = df['cpb'].values           # 1=yes, 0=no
pop['cpb_hours']  = df['cpb_hours'].values     # hours on bypass

# ── Renal — baseline ─────────────────────────────────────────────────────────
pop['baseline_scr'] = (df['baseline_scr_umol'] / 88.42).round(3).values   # µmol/L → mg/dL
pop['baseline_src'] = df['baseline_src'].values

# ── Renal — AKI outcomes ──────────────────────────────────────────────────────
pop['kdigo_uo']      = np.nan                  # urine output KDIGO not captured in SOS AORTE
pop['aki']           = df['aki'].values
pop['aki_scr_only']  = df['aki'].values        # sCr-only AKI (no UO data)
pop['aki_uo_only']   = np.nan
pop['max_scr_norm']  = df['NIP'].map(
    traj.groupby('NIP')['scr_norm'].max()).values

# ── Treatments (ICU) ──────────────────────────────────────────────────────────
pop['rrt']            = df['rrt_rea'].values
pop['rrt_days']       = pd.to_numeric(df.get('eer_rea_j', pd.Series(np.nan)), errors='coerce').values
# cathecol_rea = number of days on vasopressors (continuous in REDCap)
# → recode as binary (used / not used) to match external cohorts
# → keep raw days as vasopressor_days for descriptive analyses
_vaso_days = pd.to_numeric(df.get('cathecol_rea', pd.Series(np.nan, index=df.index)), errors='coerce')
pop['vasopressor']      = np.where(_vaso_days.notna(), (_vaso_days > 0).astype(float), np.nan)
pop['vasopressor_days'] = _vaso_days.values
pop['ventilation']    = (~df.get('ventil_rea', pd.Series(np.nan)).isna()).astype(float).where(
    df.get('ventil_rea', pd.Series(np.nan)).notna(), np.nan).values   # binary presence
pop['vent_hours']     = (pd.to_numeric(df.get('ventil_rea', pd.Series(np.nan)), errors='coerce') * 24).values

# ── Outcomes ──────────────────────────────────────────────────────────────────
pop['mort_icu']        = np.nan   # ICU death not separately recorded in SOS AORTE
pop['mort_inhospital'] = pd.to_numeric(df.get('dcd_hospit', pd.Series(np.nan)), errors='coerce').values
pop['mort_30d']        = np.nan   # 30-day mortality not directly in SOS AORTE

# ── Length of stay ────────────────────────────────────────────────────────────
# Hospital LOS: d_hospit_fin - d_bloc (in days)
hosp_los = (pd.to_datetime(df.get('d_hospit_fin'), errors='coerce', utc=True)
            - df['d_bloc']).dt.total_seconds() / 86400
# Use pre-computed days_to_disc if available, else computed diff
pop['los_hospital'] = hosp_los.clip(0, 365).values

# ── Timing relative to t0 (pipeline_article1): t0 source, death / discharge ───────
# d_hospit_fin and dcd_date are DATES (day precision, 00:00 UTC).
pop['t0_src']     = df['t0_src'].values
pop['t0_delay_h'] = df['t0_delay_h'].values
pop['death_d']     = df['death_d'].values
pop['discharge_d'] = df['discharge_d'].values
pop['rrt_start_d'] = df['rrt_start_d'].values
pop['baseline_scr_umol'] = df['baseline_scr_umol'].values
for _c in ['eval_available', 'eval_source', 'last_known_d', 'resolution', 'event_source',
           'aki_duration_h', 'aki_course', 'aki_duration_censored', 'rrt_timing_known', 'bl_remote', 'bl_admission', 'adm_egfr', 'bl_nadir', 'bl_backcalc',
           'aki_suspected_at_admission', 'rrt_start_d_eff'] + ARTICLE1_POP_COLUMNS:
    pop[_c] = df[_c].values

# ICU LOS: rea_tps (directly recorded in REDCap, field 708)
pop['los_icu'] = pd.to_numeric(df.get('rea_tps', pd.Series(np.nan)), errors='coerce').values
pop['icu_stays_n'] = pd.to_numeric(df.get('rea_hospit_nb', pd.Series(np.nan)), errors='coerce').values

# ── Comorbidities (for Table 1) ───────────────────────────────────────────────
pop['hta']                  = df['hta_bin'].values
pop['diabetes']             = _as01(df.get('diab', pd.Series())).values
pop['ckd']                  = df['ckd_baseline'].values
pop['ckd_dialysis']         = df['ckd_dialysis_baseline'].values
pop['cv_comorbidity_any']   = df['cv_comorbidity_any'].values
pop['cv_comorbidity_count'] = df['cv_comorbidity_count'].values
# ── Article 1 exploratory profile (2026-11-12) — codebook: interv_type 1 open / 2 open + endovascular /
#    3 endovascular ; interv_loc 1 thoracic / 2 thoraco-abdominal / 3 abdominal aorta
pop['coronary']   = _as01(df.get('coronarien', pd.Series(np.nan, index=df.index))).values
pop['copd']       = _as01(df.get('bpco', pd.Series(np.nan, index=df.index))).values
pop['valvular']   = _as01(df.get('valvulopath_ao', pd.Series(np.nan, index=df.index))).values   # aortic valve disease
pop['af']         = _as01(df.get('acfa', pd.Series(np.nan, index=df.index))).values             # atrial fibrillation
pop['surg_type']  = pd.to_numeric(df.get('interv_type'), errors='coerce').values
pop['surg_site']  = pd.to_numeric(df.get('interv_loc'), errors='coerce').values
pop['hb_icu']     = pd.to_numeric(df.get('hb_rea_j0'), errors='coerce').values

# Reset index
pop = pop.reset_index(drop=True)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 12 — Summary statistics
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Section 12: Summary ──────────────────────────────────────────────")
print(f"  Final population: N={len(pop)}")
print(f"  Columns: {list(pop.columns)}")
print()
print(f"  Female: {pop['female'].mean()*100:.1f}%")
print(f"  Age: median={pop['age_num'].median():.1f} "
      f"[{pop['age_num'].quantile(.25):.1f}–{pop['age_num'].quantile(.75):.1f}]")
print()
print(f"  AKI: {pop['aki'].sum()} ({pop['aki'].mean()*100:.1f}%)")
print()
print(f"  KDIGO 2026 maximal stage:")
for s_ in [0, 1, 2, 3]:
    print(f"    C{s_}: {int((pop['stage_c_max'] == s_).sum())}")
print()
print(f"  Categories: {pop['state5'].value_counts().to_dict()}")
print()
print(f"  Mortality (in-hospital): {pop['mort_inhospital'].mean()*100:.1f}%")
print(f"  RRT: {pop['rrt'].mean()*100:.1f}%")
print()
print(f"  ICU LOS (rea_tps): "
      f"median={pop['los_icu'].median():.1f} d  "
      f"[{pop['los_icu'].quantile(.25):.1f}–{pop['los_icu'].quantile(.75):.1f}]  "
      f"(N available={pop['los_icu'].notna().sum()})")
print(f"  Hospital LOS: "
      f"median={pop['los_hospital'].median():.1f} d  "
      f"[{pop['los_hospital'].quantile(.25):.1f}–{pop['los_hospital'].quantile(.75):.1f}]")
print(f"  CPB performed: {int(pop['cpb'].fillna(0).sum())}  "
      f"| Duration median {pop['cpb_hours'].median():.1f} h  "
      f"(N={pop['cpb_hours'].notna().sum()})")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 13 — Save
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Section 13: Saving ───────────────────────────────────────────────")

pop.to_pickle(f'{OUT}/pop_pa.pkl')
traj.to_pickle(f'{OUT}/traj_pa.pkl')

print(f"  ✓ {OUT}/pop_pa.pkl   ({len(pop)} patients, {len(pop.columns)} columns)")
print(f"  ✓ {OUT}/traj_pa.pkl  ({len(traj):,} measurements)")

fl.step("Final included population", n_before=fl.steps[-1]['n_after'], n_after=len(pop))
fl.save()
print()
print("Done.")
