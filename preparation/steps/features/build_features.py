#!/usr/bin/env python3
"""
steps/features/build_features.py — variables cliniques supplémentaires pour le profil exploratoire des catégories
(article 1, demande de Louis du 2026-11-12) : type de chirurgie, comorbidités, biologie à l'admission en réanimation.
Patients = prepared/pop_all.pkl ; sélection de l'hospitalisation / opération index identique à steps/s1–s5.
Sortie : prepared/features_all.pkl (une ligne par patient). Aucune variable n'entre dans la classification.

  thoracic       chirurgie impliquant l'aorte thoracique (thoracique ou thoraco-abdominale) vs abdominale seule
  endovascular   réparation endovasculaire seule (PICTURE AORTA, MIMIC-IV)
  htn, diabetes, ckd_hx, heart_failure, copd, coronary   antécédents (codes CIM, pastHistory eICU, registre PA)
  hb, plt, bili  première valeur entre l'admission en réanimation (t0) et t0 + 24 h ; g/dL, 10⁹/L, µmol/L
Caches lus : cache/mimic_labs_features.csv (steps/features/mimic_labs.sh) et cache/amsterdam_labs_features.csv
(steps/features/amsterdam_labs.py, ≈ 150 s), à régénérer si la population change.
Cohortes sans la source : NaN (Amsterdam et SICdb : pas de comorbidités ; PA : plaquettes et bilirubine absentes).
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from paths import RAW, CACHE_DIR, PREPARED_DIR  # noqa: E402

MGDL_BILI = 17.1
ICD10 = {'htn': ('I10', 'I11', 'I12', 'I13', 'I15'), 'diabetes': ('E10', 'E11', 'E12', 'E13', 'E14'),
         'ckd_hx': ('N18', 'I12', 'I13'), 'heart_failure': ('I50', 'I110', 'I130', 'I132'),
         'copd': ('J43', 'J44'), 'coronary': ('I20', 'I21', 'I22', 'I23', 'I24', 'I25'),
         'valvular': ('I05', 'I06', 'I07', 'I08', 'I34', 'I35', 'I36', 'I37', 'Q23'), 'af': ('I48',)}
ICD9 = {'htn': ('401', '402', '403', '404', '405'), 'diabetes': ('250',), 'ckd_hx': ('585', '403', '404'),
        'heart_failure': ('428',), 'copd': ('491', '492', '496'), 'coronary': ('410', '411', '412', '413', '414'),
        'valvular': ('394', '395', '396', '397', '424', '7463', '7464', '7465', '7466'), 'af': ('42731',)}
FEAT = ['thoracic', 'endovascular', 'cpb', 'vasopressor', 'ckd_egfr', 'htn', 'diabetes', 'ckd_hx', 'heart_failure', 'copd', 'coronary',
        'valvular', 'af', 'heart_disease', 'hb', 'bili']   # plaquettes retirées (Louis, 18 nov.)
VASO_SICDB = [1562, 1502, 1550, 1593, 1618, 1483]   # norépinéphrine, épinéphrine, vasopressine, phényléphrine, dopamine, terlipressine
CPB_MIMIC = {'3961', '5A1221Z', '5A1221J'}          # circulation extracorporelle (CIM-9-CM 39.61 ; CIM-10-PCS 5A1221*)
COMORB = ['htn', 'diabetes', 'ckd_hx', 'heart_failure', 'copd', 'coronary', 'valvular', 'af']

pop = pd.read_pickle(os.path.join(PREPARED_DIR, 'pop_all.pkl'))
pop['patient_id'] = pop['patient_id'].astype(str)
ids = {c: set(pop.loc[pop['cohort'] == c, 'patient_id']) for c in pop['cohort'].unique()}
parts = []


def comorb_from_codes(codes, ver):
    out = {}
    for k in ICD10:
        pref = ICD10[k] if ver == 10 else ICD9[k]
        out[k] = int(any(str(c).startswith(pref) for c in codes))
    return out


def first_in_window(df, key, t, v, lo, hi):
    d = df[(df[t] >= lo) & (df[t] <= hi)].sort_values(t)
    return d.drop_duplicates(key).set_index(key)[v]


# ── PICTURE AORTA (registre) ────────────────────────────────────────────────
pa = pop[pop['cohort'] == 'PICTURE AORTA'].set_index('patient_id')
f = pd.DataFrame(index=pa.index)
f['thoracic'] = pa['surg_site'].map({1: 1, 2: 1, 3: 0})
f['endovascular'] = pa['surg_type'].map({1: 0, 2: 0, 3: 1})
# CEC (définition de Louis, 18 nov.) : chirurgie ouverte ou ouverte + endovasculaire ET aorte thoracique ou thoraco-abdominale
f['cpb'] = np.where(pa['surg_type'].isna() | pa['surg_site'].isna(), np.nan,
                    (pa['surg_type'].isin([1, 2]) & pa['surg_site'].isin([1, 2])).astype(float))
f['vasopressor'] = pa['vasopressor']
f['htn'], f['diabetes'], f['ckd_hx'] = pa['hta'], pa['diabetes'], pa['ckd']
f['coronary'], f['copd'], f['heart_failure'] = pa['coronary'], pa['copd'], np.nan
f['valvular'], f['af'] = pa['valvular'], pa['af']
f['hb'], f['plt'], f['bili'] = pa['hb_icu'], np.nan, np.nan
f['cohort'] = 'PICTURE AORTA'; parts.append(f)

# ── MIMIC-IV (sélection = s1_mimic / ts_codes) ──────────────────────────────
R = RAW['mimic']
d_proc = pd.read_csv(f"{R}/hosp/d_icd_procedures.csv.gz", dtype={'icd_code': str})
m = d_proc['long_title'].str.contains('Thoracic Aorta|Abdominal Aorta', case=False, na=False) & \
    ~d_proc['long_title'].str.contains('Coronary Artery', case=False, na=False) & \
    d_proc['long_title'].str.contains('Replacement|Restriction|Repair|Supplement', case=False, na=False)
title = dict(zip(d_proc['icd_code'], d_proc['long_title']))
aortic_codes = set(d_proc.loc[m, 'icd_code'])
diag = pd.read_csv(f"{R}/hosp/diagnoses_icd.csv.gz", dtype={'icd_code': str})
diag['clean'] = diag['icd_code'].str.replace('.', '', regex=False)
dsel = diag[diag['clean'].str.startswith('I71') | diag['icd_code'].str.startswith('441')]
proc = pd.read_csv(f"{R}/hosp/procedures_icd.csv.gz", dtype={'icd_code': str})
psel = proc[proc['icd_code'].isin(aortic_codes)]
target = set(dsel['hadm_id']) & set(psel['hadm_id'])
adm = pd.read_csv(f"{R}/hosp/admissions.csv.gz", usecols=['subject_id', 'hadm_id', 'admittime'])
adm = adm[adm['hadm_id'].isin(target)]
icu = pd.read_csv(f"{R}/icu/icustays.csv.gz", usecols=['hadm_id', 'intime'])
icu['intime'] = pd.to_datetime(icu['intime'])
icu1 = icu.sort_values('intime').drop_duplicates('hadm_id')
adm = adm.merge(icu1, on='hadm_id')
adm['admittime'] = pd.to_datetime(adm['admittime'])
adm = adm.sort_values('admittime').drop_duplicates('subject_id')
adm = adm[adm['subject_id'].astype(str).isin(ids['MIMIC-IV'])]
assert len(adm) == len(ids['MIMIC-IV'])
f = pd.DataFrame(index=adm['subject_id'].astype(str).values)
hsub = dict(zip(adm['hadm_id'], adm['subject_id'].astype(str)))
pp = psel[psel['hadm_id'].isin(hsub)].copy()
pp['sid'] = pp['hadm_id'].map(hsub)


def mimic_site(g):
    th, ab, endo = False, False, []
    for c, v in zip(g['icd_code'], g['icd_version']):
        if v == 10:
            th |= c[:2] in ('02', 'X2') and c[3] in 'WX'
            ab |= c[:2] in ('04', 'X2') and c[3] == '0'
            endo.append(c[4] in '34')
        else:
            t = str(title.get(c, '')).lower()
            th |= 'thoracic' in t; ab |= 'abdominal' in t
            endo.append('endovascular' in t)
    return pd.Series({'thoracic': 1 if th else (0 if ab else np.nan), 'endovascular': int(all(endo)) if endo else np.nan})


f = f.join(pp.groupby('sid')[['icd_code', 'icd_version']].apply(mimic_site))
_cpb = set(proc.loc[proc['hadm_id'].isin(hsub) & proc['icd_code'].isin(CPB_MIMIC), 'hadm_id'].map(hsub))
f['cpb'] = [1.0 if s in _cpb else 0.0 for s in f.index]   # code de CEC dans l'hospitalisation index
# Vasopresseurs : perfusion débutée entre l'admission en réanimation et J10 (cache/mimic_vasopressors.csv, mimic_vaso.sh)
_mv = pd.read_csv(os.path.join(CACHE_DIR, 'mimic_vasopressors.csv'), parse_dates=['starttime'])
_mv['sid'] = _mv['subject_id'].astype(str)
_mv['h'] = (_mv['starttime'] - _mv['sid'].map(dict(zip(adm['subject_id'].astype(str), adm['intime'])))).dt.total_seconds() / 3600
_mvs = set(_mv.loc[(_mv['h'] >= -1) & (_mv['h'] <= 240), 'sid'])
f['vasopressor'] = [1.0 if s in _mvs else 0.0 for s in f.index]
dd = diag[diag['hadm_id'].isin(hsub)].copy()
dd['sid'] = dd['hadm_id'].map(hsub)
cm = {s: comorb_from_codes(list(g.loc[g['icd_version'] == 10, 'clean']), 10) for s, g in dd.groupby('sid')}
cm9 = {s: comorb_from_codes(list(g.loc[g['icd_version'] == 9, 'clean']), 9) for s, g in dd.groupby('sid')}
cmb = pd.DataFrame({s: {k: max(cm[s][k], cm9[s][k]) for k in ICD10} for s in cm}).T
f = f.join(cmb)
f['af'] = np.nan   # MIMIC-IV : codes de toute l'hospitalisation, FA post-opératoire indiscernable d'une FA antérieure
lab = pd.read_csv(os.path.join(CACHE_DIR, 'mimic_labs_features.csv'), parse_dates=['charttime'])
lab['sid'] = lab['subject_id'].astype(str)
lab['h'] = (lab['charttime'] - lab['sid'].map(dict(zip(adm['subject_id'].astype(str), adm['intime'])))).dt.total_seconds() / 3600
for k, it, mult in [('hb', 51222, 1), ('plt', 51265, 1), ('bili', 50885, MGDL_BILI)]:
    f[k] = first_in_window(lab[lab['itemid'] == it].dropna(subset=['valuenum']), 'sid', 'h', 'valuenum', 0, 24) * mult
f['cohort'] = 'MIMIC-IV'; parts.append(f)

# ── eICU-CRD ────────────────────────────────────────────────────────────────
E = RAW['eicu']
pt = pd.read_csv(f"{E}/patient.csv.gz", usecols=['patientunitstayid', 'apacheadmissiondx'])
pt['sid'] = pt['patientunitstayid'].astype(str)
pt = pt[pt['sid'].isin(ids['eICU'])].set_index('sid')
f = pd.DataFrame(index=pt.index)
dx = pt['apacheadmissiondx'].str.lower()
f['thoracic'] = np.where(dx.str.contains('thoracic'), 1, np.where(dx.str.contains('abdominal'), 0, np.nan))
f['endovascular'] = np.nan
# eICU (règles validées par Louis, 18 nov.) — voie d'abord et CEC déduites des diagnostics structurés (table diagnosis) :
#   endovasculaire = 1 si « stent graft » ou « s/p interventional vascular procedure » ; = 0 si « open procedure »,
#   pontage aorto-bifémoral, laparotomie, ou chirurgie de l'aorte proximale documentée ; sinon inconnue.
#   CEC = 0 si aorte abdominale ou endoprothèse ; = 1 si aorte thoracique ET chirurgie proximale documentée (aorte
#   ascendante, crosse, type A, sternotomie, geste valvulaire ou pontage coronaire récent) ; sinon inconnue.
_dg = pd.read_csv(f"{E}/diagnosis.csv.gz", usecols=['patientunitstayid', 'diagnosisstring'])
_dg['sid'] = _dg['patientunitstayid'].astype(str)
_dg = _dg[_dg['sid'].isin(ids['eICU'])]
_ds = _dg['diagnosisstring'].str.lower()
_has = lambda pat: set(_dg.loc[_ds.str.contains(pat), 'sid'])  # noqa: E731
_stent = _has(r'stent graft|s/p interventional vascular procedure')
_openp = _has(r'open procedure|s/p aortobifemoral bypass|s/p exploratory laparotomy')
_prox = _has(r'ascending|type a|\|arch|s/p sternotomy|cardiac surgery\|valve|s/p cabg < 7|due to cardio-pulmonary bypass')
_th = dict(zip(f.index, f['thoracic']))
f['endovascular'] = [1.0 if (s in _stent and s not in _openp and s not in _prox) else (0.0 if (s in _openp or s in _prox) else np.nan)
                     for s in f.index]
f['cpb'] = [1.0 if (_th[s] == 1 and s in _prox) else (0.0 if (_th[s] == 0 or (s in _stent and s not in _prox)) else np.nan)
            for s in f.index]
# Vasopresseurs : perfusion continue entre l'admission en réanimation et J10 (infusionDrug). Un patient sans ligne de
# vasopresseur est compté 0 seulement si son hôpital renseigne infusionDrug ; sinon inconnu.
_inf = pd.read_csv(f"{E}/infusionDrug.csv.gz", usecols=['patientunitstayid', 'drugname', 'infusionoffset'])
_hosp = pd.read_csv(f"{E}/patient.csv.gz", usecols=['patientunitstayid', 'hospitalid'])
_hmap = dict(zip(_hosp['patientunitstayid'], _hosp['hospitalid']))
_hosp_ok = set(_inf['patientunitstayid'].map(_hmap).dropna())
_inf['sid'] = _inf['patientunitstayid'].astype(str)
_inf = _inf[_inf['sid'].isin(ids['eICU']) & (_inf['infusionoffset'] >= 0) & (_inf['infusionoffset'] <= 10 * 1440)]
_vp = set(_inf.loc[_inf['drugname'].str.lower().str.contains(
    'norepi|levophed|epinephrine|adrenalin|vasopressin|dopamine|phenylephrine|neo-syn|neosyn', na=False), 'sid'])
f['vasopressor'] = [1.0 if s in _vp else (0.0 if _hmap.get(int(s)) in _hosp_ok else np.nan) for s in f.index]
ph = pd.read_csv(f"{E}/pastHistory.csv.gz", usecols=['patientunitstayid', 'pasthistorypath'])
ph['sid'] = ph['patientunitstayid'].astype(str)
ph = ph[ph['sid'].isin(ids['eICU'])]
p = ph['pasthistorypath'].str.lower()
rules = {'htn': p.str.contains('hypertension'), 'diabetes': p.str.contains('diabetes'),
         'ckd_hx': p.str.contains('renal insufficiency|renal failure'),
         'heart_failure': p.str.contains('congestive heart failure'), 'copd': p.str.contains('copd'),
         'coronary': p.str.contains('myocardial infarction|angina|cabg|coronary|procedural coronary'),
         'valvular': p.str.contains('valve disease|valve replacement|valvular'), 'af': p.str.contains('atrial fibrillation')}
has = set(ph['sid'])
for k, msk in rules.items():
    pos = set(ph.loc[msk, 'sid'])
    f[k] = [1 if s in pos else (0 if s in has else np.nan) for s in f.index]
lb = pd.read_csv(f"{E}/lab.csv.gz", usecols=['patientunitstayid', 'labresultoffset', 'labname', 'labresult'])
lb = lb[lb['labname'].isin(['Hgb', 'platelets x 1000', 'total bilirubin'])]
lb['sid'] = lb['patientunitstayid'].astype(str)
lb = lb[lb['sid'].isin(ids['eICU'])].dropna(subset=['labresult'])
lb['h'] = lb['labresultoffset'] / 60
for k, n, mult in [('hb', 'Hgb', 1), ('plt', 'platelets x 1000', 1), ('bili', 'total bilirubin', MGDL_BILI)]:
    f[k] = first_in_window(lb[lb['labname'] == n], 'sid', 'h', 'labresult', 0, 24) * mult
f['cohort'] = 'eICU'; parts.append(f)

# ── AmsterdamUMCdb ──────────────────────────────────────────────────────────
A = RAW['amsterdam']
ad = pd.read_csv(f"{A}/admissions.csv", usecols=['admissionid', 'admittedat'])
ad['sid'] = ad['admissionid'].astype(str)
ad = ad[ad['sid'].isin(ids['Amsterdam'])].set_index('sid')
f = pd.DataFrame(index=ad.index)
f['thoracic'] = 1   # chirurgie cardiothoracique de l'aorte ou remplacement thoraco-abdominal
# Voie d'abord d'après la classification chirurgicale (cache/amsterdam_listitems_aortic.csv) : endovasculaire si
# « Endovasculaire stent plaatsing » ; ouverte si un remplacement est nommé ; sinon inconnue.
# CEC : même règle que PICTURE AORTA (ouverte ET thoracique ou thoraco-abdominale), toutes les chirurgies étant thoraciques ici.
_li = pd.read_csv(os.path.join(CACHE_DIR, 'amsterdam_listitems_aortic.csv'), usecols=['admissionid', 'value'])
_li['sid'] = _li['admissionid'].astype(str)
_endo = set(_li.loc[_li['value'] == 'Endovasculaire stent plaatsing', 'sid'])
_open = set(_li.loc[_li['value'].isin(['Bentall', 'Aorta-ascendens vervanging', 'Aorta-boog vervanging', 'Aorta-wortel vervanging',
                                       'Aorta-descendens vervanging', 'Thoraco-abdominale aorta vervanging']), 'sid'])
f['endovascular'] = [1.0 if (s in _endo and s not in _open) else (0.0 if s in _open else np.nan) for s in f.index]
f['cpb'] = 1 - f['endovascular']
# Vasopresseurs : perfusion continue débutée entre l'admission et J10 (cache/amsterdam_vasopressors.csv, amsterdam_vaso.py)
_av = pd.read_csv(os.path.join(CACHE_DIR, 'amsterdam_vasopressors.csv'))
_av['sid'] = _av['admissionid'].astype(str)
_av['h'] = (_av['start'] - _av['sid'].map(ad['admittedat'])) / 3.6e6
_avs = set(_av.loc[(_av['iscontinuous'] == 1) & (_av['h'] >= -1) & (_av['h'] <= 240), 'sid'])
f['vasopressor'] = [1.0 if s in _avs else 0.0 for s in f.index]
for k in COMORB:
    f[k] = np.nan
lb = pd.read_csv(os.path.join(CACHE_DIR, 'amsterdam_labs_features.csv'), usecols=['admissionid', 'itemid', 'value', 'measuredat'])
lb['sid'] = lb['admissionid'].astype(str)
lb['value'] = pd.to_numeric(lb['value'], errors='coerce')
lb['h'] = (lb['measuredat'] - lb['sid'].map(ad['admittedat'])) / 3.6e6
for k, it, mult in [('hb', 9960, 1.611), ('plt', 9964, 1), ('bili', 9945, 1)]:
    f[k] = first_in_window(lb[lb['itemid'] == it].dropna(subset=['value']), 'sid', 'h', 'value', 0, 24) * mult
f['cohort'] = 'Amsterdam'; parts.append(f)

# ── SICdb ───────────────────────────────────────────────────────────────────
S = RAW['sicdb']
cs = pd.read_csv(f"{S}/cases.csv.gz", usecols=['CaseID', 'ICD10Main', 'HeartSurgeryCPBTime'])
cs['sid'] = cs['CaseID'].astype(str)
cs = cs[cs['sid'].isin(ids['SICdb'])].set_index('sid')
code = cs['ICD10Main'].astype(str).str.upper().str.replace('.', '', regex=False).str[:4]
th = code.map({'I711': 1, 'I712': 1, 'I715': 1, 'I716': 1, 'I713': 0, 'I714': 0})
th = th.where(th.notna(), np.where(cs['HeartSurgeryCPBTime'].fillna(0) > 0, 1, np.nan))
f = pd.DataFrame(index=cs.index)
f['thoracic'] = th
f['cpb'] = (cs['HeartSurgeryCPBTime'].fillna(0) > 0).astype(float)
f['endovascular'] = np.nan   # SICdb : voie d'abord non renseignée (seuls les patients sous CEC seraient classés, tous « ouverts »)
# Vasopresseurs : perfusion continue entre l'admission en réanimation et J10
_md = pd.read_csv(f"{S}/medication.csv.gz", usecols=['CaseID', 'DrugID', 'Offset', 'OffsetDrugEnd', 'IsSingleDose'])
_md['sid'] = _md['CaseID'].astype(str)
_md = _md[_md['sid'].isin(ids['SICdb']) & _md['DrugID'].isin(VASO_SICDB) & (_md['IsSingleDose'] == 0)]
_t0 = pd.read_csv(f"{S}/cases.csv.gz", usecols=['CaseID', 'ICUOffset']).assign(sid=lambda d: d['CaseID'].astype(str)).set_index('sid')['ICUOffset']
_md['t0'] = _md['sid'].map(_t0)
_md = _md[(_md['OffsetDrugEnd'] >= _md['t0']) & (_md['Offset'] <= _md['t0'] + 10 * 86400)]
_vs = set(_md['sid'])
f['vasopressor'] = [1.0 if s in _vs else 0.0 for s in f.index]
for k in COMORB:
    f[k] = np.nan
ref = pd.read_csv(f"{S}/d_references.csv.gz", usecols=['ReferenceGlobalID', 'ReferenceValue', 'ReferenceUnit'])
name = dict(zip(ref['ReferenceGlobalID'], ref['ReferenceValue']))
bil_ids = [i for i, v in name.items() if str(v).startswith('Bilirubin') and 'direkt' not in str(v).lower() and 'Laboratory' or False]
lab_ids = {'hb': [289], 'plt': [314], 'bili': [i for i in bil_ids if 'gesamt' in str(name[i]).lower() or str(name[i]).strip() == 'Bilirubin (ZL)']}
lb = pd.read_csv(f"{S}/laboratory.csv.gz", usecols=['CaseID', 'LaboratoryID', 'Offset', 'LaboratoryValue'])
lb['sid'] = lb['CaseID'].astype(str)
lb = lb[lb['sid'].isin(ids['SICdb'])].dropna(subset=['LaboratoryValue'])
lb['h'] = lb['Offset'] / 3600
units = dict(zip(ref['ReferenceGlobalID'], ref['ReferenceUnit']))
for k, its in lab_ids.items():
    mult = MGDL_BILI if (k == 'bili' and its and str(units.get(its[0], '')).lower().startswith('mg')) else 1
    f[k] = first_in_window(lb[lb['LaboratoryID'].isin(its)], 'sid', 'h', 'LaboratoryValue', 0, 24) * mult
# SICdb « ProcessedFields » préopératoires (data_ref) : diabète, HTA, maladie pulmonaire, dysfonction rénale ; NYHA ≥ 2
dr = pd.read_csv(f"{S}/data_ref.csv.gz", usecols=['CaseID', 'FieldID', 'RefID'])
dr['sid'] = dr['CaseID'].astype(str)
dr = dr[dr['sid'].isin(ids['SICdb'])]
dr['field'], dr['ref'] = dr['FieldID'].map(name), dr['RefID'].map(name).astype(str)
for k, fld in [('diabetes', 'PreconditionDiabetes'), ('htn', 'PreconditionArtHypertension'),
               ('copd', 'PreconditionLungDisease'), ('ckd_hx', 'PreconditionRenalDysfunction')]:
    v = dr[dr['field'] == fld].drop_duplicates('sid').set_index('sid')['ref'].map({'Yes': 1, 'No': 0})
    f[k] = v.reindex(f.index)
ny = pd.to_numeric(dr[dr['field'] == 'NYHA'].drop_duplicates('sid').set_index('sid')['ref'], errors='coerce')
# NYHA renseigné chez 29 % seulement (surtout chirurgie cardiaque) : non utilisé ; pas de cardiopathie dans SICdb
print('SICdb bilirubin items:', {i: (name[i], units.get(i)) for i in lab_ids['bili']})
f['cohort'] = 'SICdb'; parts.append(f)

out = pd.concat(parts)
# Maladie rénale chronique recalculée dans les cinq cohortes (Louis, 18 nov.) : eGFR de base (CKD-EPI 2021) < 60 mL/min/1,73 m²
from definitions.baseline import ckdepi_2021  # noqa: E402
_p = pop.set_index(['cohort', 'patient_id'])
_eg = pd.Series([ckdepi_2021(b, a, bool(x)) for b, a, x in zip(_p['baseline_scr_umol'], _p['age_num'], _p['female'].fillna(0))], index=_p.index)
out['ckd_egfr'] = [np.nan if pd.isna(_eg.get((c, i), np.nan)) else float(_eg[(c, i)] < 60) for c, i in zip(out['cohort'], out.index)]
card = out[['coronary', 'valvular', 'af', 'heart_failure']]
out['heart_disease'] = card.max(axis=1).where(card.notna().any(axis=1))
out.index.name = 'patient_id'
out = out.reset_index()[['cohort', 'patient_id'] + FEAT]
assert len(out) == len(pop) and not out.duplicated(['cohort', 'patient_id']).any(), (len(out), len(pop))
out.to_pickle(os.path.join(PREPARED_DIR, 'features_all.pkl'))
summ = out.groupby('cohort')[FEAT].agg(lambda s: f"{s.notna().mean() * 100:.0f}% | {s.mean():.2f}")
print(summ.T.to_string())
