#!/usr/bin/env python3
"""
make_synthetic.py — build a FAKE 'prepared/' folder (random data, no patient) so the whole article 2
chain can be dry-run:  python3 tests/make_synthetic.py /tmp/fake_prep ; A2_PREP_DIR=/tmp/fake_prep python3 run_article2.py export
"""
import os
import sys

import numpy as np
import pandas as pd

STATES = ['NoAKI', 'AKI_transient', 'AKI_persistent_resolved', 'AKI_unresolved', 'AKI_recurrent', 'AKI_secondary']


def curve(shape, t):
    if shape == 0:
        return 1 + 0 * t
    if shape == 1:
        return 1 + 0.9 * np.exp(-((t - 1.5) / 1.5) ** 2)
    if shape == 2:
        return 1 + 1.5 * (1 - np.exp(-t / 1.5))
    return 1 + 0.12 * t


def main(out, n_per=(260, 300, 320, 180, 200), seed=1):
    rng = np.random.default_rng(seed)
    cohorts = ['PICTURE AORTA', 'MIMIC-IV', 'eICU', 'Amsterdam', 'SICdb']
    pops, trajs = [], []
    for ci, (coh, n) in enumerate(zip(cohorts, n_per)):
        for i in range(n):
            pid = f'{ci}{i:05d}'
            shape = rng.choice(4, p=[.5, .2, .2, .1])
            dense = coh in ('PICTURE AORTA', 'MIMIC-IV')
            m = rng.integers(5, 12) if dense else rng.integers(2, 7)
            t = np.sort(rng.uniform(0, 10.5 if dense else 5, m))
            y = (curve(shape, t) + rng.normal(0, 0.15)) * np.exp(rng.normal(0, 0.07, m))
            rrt = int(shape == 2 and rng.random() < 0.4)
            cens = (t > 3) if rrt else np.zeros(m, bool)
            state = STATES[[0, 1, 3, 2][shape]] if rng.random() < 0.8 else rng.choice(STATES)
            death = rng.random() < [0.03, 0.03, 0.25, 0.08][shape]
            death_d = rng.uniform(1, 30) if death else np.nan
            pops.append(dict(
                patient_id=pid, cohort=coh, age_num=rng.normal(65, 12), female=int(rng.random() < .3),
                weight_kg=rng.normal(78, 15) if coh != 'MIMIC-IV' else np.nan, emergency=float(rng.random() < .5),
                dissection=float(rng.random() < .4) if coh in ('PICTURE AORTA', 'eICU', 'SICdb') else np.nan,
                cpb=float(rng.random() < .5) if coh in ('PICTURE AORTA', 'SICdb') else np.nan,
                baseline_scr_umol=rng.normal(85, 20), baseline_src=rng.choice(['nadir', 'admission', 'remote']),
                adm_egfr=rng.normal(75, 20), hta=float(rng.random() < .6) if coh == 'PICTURE AORTA' else np.nan,
                diabetes=float(rng.random() < .15) if coh == 'PICTURE AORTA' else np.nan,
                ckd=float(rng.random() < .1) if coh == 'PICTURE AORTA' else np.nan,
                coronary=float(rng.random() < .2) if coh == 'PICTURE AORTA' else np.nan,
                copd=float(rng.random() < .1) if coh == 'PICTURE AORTA' else np.nan,
                rrt=rrt, mort_inhospital=float(death), death_d=death_d,
                discharge_d=np.nan if death else rng.uniform(3, 40), los_icu=rng.gamma(2, 3),
                los_hospital=rng.gamma(3, 5) if coh != 'Amsterdam' else np.nan, state5=state,
                max_scr_norm=float(y.max()),
                time_to_resolution_h=rng.uniform(6, 200) if state in ('AKI_transient', 'AKI_persistent_resolved') else np.nan))
            trajs.append(pd.DataFrame(dict(patient_id=pid, cohort=coh, dt_d=t, scr_norm=y, rrt_censored=cens)))
    ext = pops[-1].copy()
    ext.update(patient_id='EXTREME', rrt=0, state5='AKI_unresolved', max_scr_norm=16.6, time_to_resolution_h=np.nan)
    pops.append(ext)
    trajs.append(pd.DataFrame(dict(patient_id='EXTREME', cohort=ext['cohort'], dt_d=np.linspace(0.3, 10, 12),
                                   scr_norm=[1.4, 2, 5, 12, 16.6, 15, 9, 4, 2.5, 2, 1.8, 1.6], rrt_censored=False)))
    os.makedirs(os.path.join(out, 'prepared'), exist_ok=True)
    pd.DataFrame(pops).to_pickle(os.path.join(out, 'prepared', 'pop_all.pkl'))
    pp = pd.DataFrame(pops)   # harmonised comorbidities, as written by preparation/steps/features/build_features.py
    feat = pp[['cohort', 'patient_id', 'hta', 'diabetes', 'coronary', 'copd']].rename(columns={'hta': 'htn'})
    feat['ckd_egfr'] = (pp['adm_egfr'] < 60).astype(float)
    feat.to_pickle(os.path.join(out, 'prepared', 'features_all.pkl'))
    pd.concat(trajs, ignore_index=True).to_pickle(os.path.join(out, 'prepared', 'traj_all.pkl'))
    # fake selection funnel (read by the flow chart, Figure S1)
    fun = []
    for coh, g in pp.groupby('cohort'):
        n = len(g)
        fun += [dict(cohort=coh, order=0, step='Total database', n_after=n * 20, n_excluded=np.nan, note=''),
                dict(cohort=coh, order=1, step='Baseline serum creatinine available', n_after=n + 40, n_excluded=n * 19 - 40, note=''),
                dict(cohort=coh, order=2, step='>=2 sCr day 0-10', n_after=n, n_excluded=40, note='')]
    pd.DataFrame(fun).to_csv(os.path.join(out, 'prepared', 'inclusion_funnel.csv'), index=False)
    print('synthetic prepared/ folder written under', out)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '/tmp/fake_prep')
