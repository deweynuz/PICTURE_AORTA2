#!/usr/bin/env python3
"""
s6_phenotype.py — Table 1 (description of the population) and phenotype of the latent classes.

  T1  population: derivation and validation (characteristics, creatinine sampling, KDIGO 2026 categories, outcomes)
  T2  baseline characteristics by class     (derivation: own model; validation: derivation model applied)
  T3  outcomes by class: all patients and landmark (alive and in hospital at day 6.5, as in article 1),
      in-hospital death with Wilson 95 % CI
Patients are assigned to their most probable class. A variable absent from a set is shown as "—".

Output: results/phenotype/T1_population.*, T2_characteristics_<set>_<method>.*, T3_outcomes_<set>_<method>.*
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import C, load_pop, load_traj, save, wilson  # noqa: E402

# (label, column, kind)  kind: c = continuous, median [IQR] ; b = binary, n (%)
BASE = [('Age, years', 'age_num', 'c'), ('Female', 'female', 'b'), ('Weight, kg', 'weight_kg', 'c'),
        ('Emergency surgery', 'emergency', 'b'), ('Aortic dissection', 'dissection', 'b'),
        ('Cardiopulmonary bypass', 'cpb', 'b'), ('Baseline creatinine, µmol/L', 'baseline_scr_umol', 'c'),
        ('Baseline from nadir', 'bl_from_nadir', 'b'), ('AKI suspected at admission', 'aki_suspected_at_admission', 'b'), ('eGFR at admission, mL/min/1.73 m²', 'adm_egfr', 'c'),
        ('Hypertension', 'htn', 'b'), ('Diabetes', 'diabetes', 'b'),
        ('Chronic kidney disease (baseline eGFR < 60)', 'ckd_egfr', 'b'),
        ('Coronary artery disease', 'coronary', 'b'), ('COPD', 'copd', 'b'),
        ('Creatinine values, day 0–10.5', 'n_meas', 'c'), ('Creatinine measured after day 6.5', 'meas_after_lm', 'b')]
OUTC = [('Renal replacement therapy', 'rrt', 'b'), ('In-hospital death', 'mort_inhospital', 'b'),
        ('ICU stay, days', 'los_icu', 'c'), ('Hospital stay, days', 'los_hospital', 'c')]


def cell(x, kind):
    x = pd.to_numeric(x, errors='coerce').dropna()
    if len(x) == 0:
        return '—'
    if kind == 'c':
        q = x.quantile([.25, .5, .75])
        return f"{q[.5]:.1f} [{q[.25]:.1f}–{q[.75]:.1f}]"
    return f"{int(x.sum())} ({100 * x.mean():.1f})"


def pval(df, col, kind, by):
    g = [pd.to_numeric(d[col], errors='coerce').dropna() for _, d in df.groupby(by)]
    g = [x for x in g if len(x)]
    if len(g) < 2:
        return '—'
    try:
        if kind == 'c':
            p = stats.kruskal(*g).pvalue
        else:
            t = np.array([[x.sum(), len(x) - x.sum()] for x in g])
            if (t.sum(axis=0) == 0).any():
                return '—'
            p = stats.chi2_contingency(t)[1]
    except ValueError:
        return '—'
    return '< 0.001' if p < 0.001 else f"{p:.3f}"


def table(df, by, specs, with_p=True, total=None):
    groups = list(df.groupby(by, sort=True))
    cols = {str(g): d for g, d in groups}
    if total:
        cols[total] = df
    rows = {'N': {k: str(len(d)) for k, d in cols.items()}}
    for lab, col, kind in specs:
        if col not in df:
            continue
        name = lab + (', median [IQR]' if kind == 'c' else ', n (%)')
        rows[name] = {k: cell(d[col], kind) for k, d in cols.items()}
        if with_p:
            rows[name]['P'] = pval(df, col, kind, by)
    out = pd.DataFrame(rows).T
    if with_p:
        out['P'] = out['P'].fillna('')
    out.index.name = 'Characteristic'
    return out


def landmark_mask(p):
    return ((p['death_d'].isna() | (p['death_d'] >= C.LANDMARK)) & (p['discharge_d'].isna() | (p['discharge_d'] >= C.LANDMARK)))


def outcomes(df, by):
    rows = {}
    for scope, d in [('All patients', df), (f'Landmark day {C.LANDMARK}', df[landmark_mask(df)])]:
        for g, x in d.groupby(by, sort=True):
            r = rows.setdefault(str(g), {})
            m = pd.to_numeric(x['mort_inhospital'], errors='coerce').dropna()
            lo, hi = wilson(m.sum(), len(m))
            r[f'{scope} — N'] = str(len(x))
            r[f'{scope} — In-hospital death, n/N (%; 95% CI)'] = (
                '—' if len(m) == 0 else f"{int(m.sum())}/{len(m)} ({100 * m.mean():.1f}; {100 * lo:.1f}–{100 * hi:.1f})")
            if scope == 'All patients':
                r['All patients — RRT, n (%)'] = cell(x['rrt'], 'b')
                r['All patients — Death before day 6.5, n (%)'] = cell((x['death_d'] < C.LANDMARK).astype(float), 'b')
            r[f'{scope} — ICU stay, days, median [IQR]'] = cell(x['los_icu'], 'c')
            r[f'{scope} — Hospital stay, days, median [IQR]'] = cell(x['los_hospital'], 'c')
    out = pd.DataFrame(rows)
    out.index.name = 'Outcome'
    return out


FEATURES = ['htn', 'diabetes', 'ckd_egfr', 'coronary', 'copd']   # harmonised as in article 1 (build_features.py)


def add_features(pop):
    """Comorbidities harmonised over the five cohorts by preparation/steps/features/build_features.py
    (prepared/features_all.pkl). Absent from a cohort = missing (AmsterdamUMCdb: no comorbidity recorded)."""
    f = pd.read_pickle(os.path.join(os.path.dirname(C.POP), 'features_all.pkl'))
    f['patient_id'] = f['patient_id'].astype(str)
    pop = pop.drop(columns=[c for c in FEATURES if c in pop])   # registry-only versions replaced by the harmonised ones
    return pop.merge(f[['cohort', 'patient_id'] + FEATURES], on=['cohort', 'patient_id'], how='left', validate='1:1')


def main():
    pop = add_features(load_pop())
    traj = load_traj()
    pop['bl_from_nadir'] = (pop['baseline_src'] == 'nadir').astype(float)
    last = traj.groupby('uid')['dt_d'].max()
    pop['meas_after_lm'] = (pop['uid'].map(last) >= C.LANDMARK).astype(float)

    # T1 — description of the population
    pop['Set'] = pop['set'].map({'derivation': 'Derivation', 'validation': 'Validation'})
    t1 = table(pop, 'Set', BASE, with_p=False)
    for s in C.STATE5_ORDER:
        pop['_s'] = (pop['state5'] == s).astype(float)
        t1.loc[f'KDIGO 2026 — {C.STATE5_LAB[s]}, n (%)'] = {k: cell(d['_s'], 'b') for k, d in pop.groupby('Set')}
    t1o = table(pop, 'Set', OUTC, with_p=False).drop(index='N')
    t1 = pd.concat([t1, t1o])
    # number of patients in whom each comorbidity is recorded (footnote of Table 1)
    for col in FEATURES:
        t1.loc[f'  recorded: {col}'] = {k: str(int(d[col].notna().sum())) for k, d in pop.groupby('Set')}
    t1.index.name = 'Characteristic'
    save(t1[['Derivation', 'Validation']], 'phenotype', 'T1_population')

    # T2 / T3 — by class
    A = pd.read_csv(os.path.join(C.RES, 'classes', 'assignments.csv'))
    desc = pd.read_csv(os.path.join(C.RES, 'classes', 'class_descriptors.csv'))
    for s, src in [('derivation', 'own'), ('validation', 'frozen')]:
        for m in C.METHODS:
            a = A[(A['set'] == s) & (A['source'] == src) & (A['method'] == m)]
            if a.empty:
                continue
            names = desc[(desc['set'] == s) & (desc['source'] == src) & (desc['method'] == m)].set_index('class')['name']
            d = pop.merge(a[['uid', 'class']], on='uid')
            d['Class'] = d['class'].map(lambda c: f"C{c}")
            t2 = table(d, 'Class', BASE)
            t3 = outcomes(d, 'Class')
            legend = pd.DataFrame({'Class': [f'C{c}' for c in names.index], 'Shape': names.values})
            save(t2, 'phenotype', f'T2_characteristics_{s}_{m}')
            save(t3, 'phenotype', f'T3_outcomes_{s}_{m}')
            save(legend, 'phenotype', f'class_legend_{s}_{m}', index=False)
    print(t1[['Derivation', 'Validation']].to_string())


if __name__ == '__main__':
    main()
