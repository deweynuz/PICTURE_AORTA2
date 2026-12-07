#!/usr/bin/env python3
"""
s6_harmonize.py — combine the six standardised cohorts into the analysis-ready
tables and build the inclusion/exclusion summary directly from the funnel logs
(so every number in the flowchart / Table S1-S2 is computed, never hand-typed).

Inputs  : prepared/pop_<cohort>.pkl, prepared/traj_<cohort>.pkl,
          funnel_logs/funnel_<cohort>.json   (for whichever cohorts have run)
Outputs : prepared/pop_all.pkl, prepared/traj_all.pkl
          prepared/cohort_summary.csv   (one row per cohort: N, AKI, AKD, …)
          prepared/inclusion_funnel.csv  (every funnel step, all cohorts)
"""
import os, sys, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paths import PREPARED_DIR, FUNNEL_DIR, COHORT_ORDER, COHORT_LABELS

print("=" * 70)
print("  s6_harmonize.py — combine cohorts + build inclusion summary")
print("=" * 70)

pops, trajs, summary, funnel_rows = [], [], [], []
for c in COHORT_ORDER:
    pkl = os.path.join(PREPARED_DIR, f"pop_{c}.pkl")
    tpk = os.path.join(PREPARED_DIR, f"traj_{c}.pkl")
    if not os.path.exists(pkl):
        print(f"  [skip] {c}: pop_{c}.pkl not found (step not run yet)")
        continue
    pop = pd.read_pickle(pkl)
    pops.append(pop)
    if os.path.exists(tpk):
        trajs.append(pd.read_pickle(tpk))

    row = {
        'cohort': COHORT_LABELS[c],
        'N': len(pop),
        'age_median': round(pop['age_num'].median(), 1),
        'female_pct': round(pop['female'].mean() * 100, 1),
        'AKI_n': int((pop['onset_type'] != 'none').sum()),
        'AKI_pct': round((pop['onset_type'] != 'none').mean() * 100, 1),
        'mortality_pct': round(pop['mort_inhospital'].mean() * 100, 1)
                          if pop['mort_inhospital'].notna().any() else np.nan,
    }
    for s5 in ['NoAKI', 'AKI_transient', 'AKI_persistent_resolved', 'AKI_unresolved', 'AKI_recurrent', 'AKI_secondary']:
        row[s5] = int((pop['state5'] == s5).sum())          # KDIGO 2026 grid (article 1)
    summary.append(row)

    fj = os.path.join(FUNNEL_DIR, f"funnel_{c}.json")
    if os.path.exists(fj):
        steps = json.load(open(fj))['steps']
        for i, s in enumerate(steps):
            funnel_rows.append({'cohort': COHORT_LABELS[c], 'order': i,
                                'step': s['label'], 'n_after': s['n_after'],
                                'n_excluded': s['n_excluded'], 'note': s['note']})

if not pops:
    print("\n  No cohorts prepared yet — run the step scripts first.")
    sys.exit(0)

pop_all = pd.concat(pops, ignore_index=True)
pop_all.to_pickle(os.path.join(PREPARED_DIR, 'pop_all.pkl'))
if trajs:
    traj_all = pd.concat(trajs, ignore_index=True)
    traj_all.to_pickle(os.path.join(PREPARED_DIR, 'traj_all.pkl'))

summ = pd.DataFrame(summary)
summ.to_csv(os.path.join(PREPARED_DIR, 'cohort_summary.csv'), index=False)
pd.DataFrame(funnel_rows).to_csv(os.path.join(PREPARED_DIR, 'inclusion_funnel.csv'), index=False)

print(f"\n  Combined population: {len(pop_all)} patients across {len(pops)} cohorts")
print("\n  Cohort summary:")
print(summ.to_string(index=False))
print("\n  ✓ prepared/pop_all.pkl, traj_all.pkl, cohort_summary.csv, inclusion_funnel.csv")
print("Done.")
