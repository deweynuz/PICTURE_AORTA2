#!/usr/bin/env python3
"""
s1_export.py — freeze the article 2 analysis set from preparation/prepared/ (pop_all.pkl, traj_all.pkl).

Population and definitions: KDIGO 2026 engine of preparation/ (same code and main scenario as article 1). Kept: creatinine values between day 0 and
day 10.5 after ICU arrival, before RRT start; patients with at least MIN_MEAS such values.
Derivation = PICTURE AORTA; validation = the other cohorts.

Written to exchange/:
  traj_for_R.csv   uid, set, dt_d, scr_norm      (the ONLY file R reads: no identifier, no KDIGO variable)
  knots.csv        internal knots of the time spline = tertiles of the derivation measurement times
  key.csv          uid <-> cohort, patient_id, set  (stays on the Mac)
  excluded.csv     patients of the population not entering the models, with their KDIGO category
  EXPORT_MANIFEST.json   md5 of inputs and outputs, counts
"""
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import C, md5  # noqa: E402

R_COLUMNS = ['uid', 'set', 'dt_d', 'scr_norm']


def build(pop, traj):
    pop = pop.copy()
    traj = traj.copy()
    pop['patient_id'] = pop['patient_id'].astype(str)
    traj['patient_id'] = traj['patient_id'].astype(str)
    t = traj[(traj['dt_d'] >= 0) & (traj['dt_d'] <= C.T_MAX) & (~traj['rrt_censored'].astype(bool))
             & traj['scr_norm'].notna()]
    t = t.merge(pop[['cohort', 'patient_id']], on=['cohort', 'patient_id'], how='inner')
    n = t.groupby(['cohort', 'patient_id']).size().rename('n_meas').reset_index()
    key = pop[['cohort', 'patient_id', 'state5', 'rrt']].merge(n, how='left').fillna({'n_meas': 0})
    key['set'] = np.where(key['cohort'] == C.DERIV_COHORT, 'derivation', 'validation')
    excluded = key[key['n_meas'] < C.MIN_MEAS].copy()
    key = key[key['n_meas'] >= C.MIN_MEAS].sort_values(['set', 'cohort', 'patient_id']).reset_index(drop=True)
    key['uid'] = np.arange(1, len(key) + 1)
    t = t.merge(key[['cohort', 'patient_id', 'uid', 'set']], on=['cohort', 'patient_id'], how='inner')
    t = t.sort_values(['uid', 'dt_d'])[R_COLUMNS].reset_index(drop=True)
    q = t.loc[t['set'] == 'derivation', 'dt_d'].quantile([1 / 3, 2 / 3]).round(4).tolist()
    knots = pd.DataFrame({'knot': ['internal1', 'internal2', 'boundary_low', 'boundary_high'],
                          'value': [q[0], q[1], 0.0, C.T_MAX]})
    return t, key[['uid', 'cohort', 'patient_id', 'set', 'n_meas']], excluded, knots


def main():
    os.makedirs(C.EXCH, exist_ok=True)
    pop = pd.read_pickle(C.POP)
    traj = pd.read_pickle(C.TRAJ)
    t, key, excluded, knots = build(pop, traj)
    files = {'traj_for_R.csv': t, 'key.csv': key, 'knots.csv': knots,
             'excluded.csv': excluded[['cohort', 'patient_id', 'state5', 'rrt', 'n_meas']]}
    for name, df in files.items():
        df.to_csv(os.path.join(C.EXCH, name), index=False)
    man = {
        'created': datetime.now().isoformat(timespec='seconds'),
        'inputs_md5': {'pop_all.pkl': md5(C.POP), 'traj_all.pkl': md5(C.TRAJ)},
        'outputs_md5': {n: md5(os.path.join(C.EXCH, n)) for n in files},
        'n_population': int(len(pop)),
        'n_included': {s: int((key['set'] == s).sum()) for s in C.SETS},
        'n_obs': {s: int((t['set'] == s).sum()) for s in C.SETS},
        'n_by_cohort': {k: int(v) for k, v in key.groupby('cohort').size().items()},
        'n_excluded': int(len(excluded)),
        'excluded_with_rrt': int((excluded['rrt'] == 1).sum()),
        'knots': dict(zip(knots['knot'], knots['value'])),
        't_max': C.T_MAX, 'min_meas': C.MIN_MEAS,
    }
    with open(os.path.join(C.EXCH, 'EXPORT_MANIFEST.json'), 'w', encoding='utf-8') as f:
        json.dump(man, f, indent=2)
    print(json.dumps({k: man[k] for k in ['n_population', 'n_included', 'n_obs', 'n_excluded', 'knots']}, indent=2))


if __name__ == '__main__':
    main()
