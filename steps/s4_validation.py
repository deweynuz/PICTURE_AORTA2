#!/usr/bin/env python3
"""
s4_validation.py — does the derivation solution hold in the validation set?

 A. Frozen model: the derivation model applied unchanged to the validation patients — class proportions and mean
    posterior probability (APPA), overall and by cohort; observed creatinine by class in both sets.
 B. Independent re-run: the validation set selects its own K; its mean curves are matched to the derivation
    curves (Hungarian algorithm on the mean absolute distance between curves); agreement between the frozen and
    the re-fitted partitions of the same validation patients (adjusted Rand index, normalised mutual information).

Output: results/validation/V1_*, V2_*, F2_observed_trajectories.(png|pdf)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import C, load_key, load_traj, out_dir, save  # noqa: E402


def match_curves(a, b):
    """a, b: curves (class, dt_d, pred) on the same grid. Returns list of (class_a, class_b, mean abs distance)."""
    A = a.pivot(index='class', columns='dt_d', values='pred')
    B = b.pivot(index='class', columns='dt_d', values='pred')[A.columns]
    D = np.abs(A.values[:, None, :] - B.values[None, :, :]).mean(axis=2)
    ia, ib = linear_sum_assignment(D)
    return [(int(A.index[i]), int(B.index[j]), float(D[i, j])) for i, j in zip(ia, ib)], D


def observed(traj, a):
    """Observed creatinine ratio by class and day (day d = [d, d+1)): median, quartiles, patients contributing."""
    t = traj.merge(a[['uid', 'class']], on='uid')
    t['day'] = np.floor(t['dt_d']).clip(upper=10).astype(int)
    per = t.groupby(['class', 'day', 'uid'])['scr_norm'].mean().reset_index()     # one value per patient-day
    g = per.groupby(['class', 'day'])['scr_norm']
    return pd.DataFrame({'median': g.median(), 'q1': g.quantile(.25), 'q3': g.quantile(.75), 'n': g.size()}).reset_index()


def figure(obs, curves, desc, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pal = ['#2a78d6', '#1baf7a', '#eda100', '#eb6834', '#e34948', '#4a3aa8']
    cols = [('derivation', 'own', 'Derivation'), ('validation', 'frozen', 'Validation (derivation model applied)')]
    fig, axes = plt.subplots(len(C.METHODS), 2, figsize=(11.5, 4.2 * len(C.METHODS)), squeeze=False, sharey='row')
    for i, m in enumerate(C.METHODS):
        cv = curves[(curves['set'] == 'derivation') & (curves['method'] == m)]
        for j, (s, src, lab) in enumerate(cols):
            ax = axes[i, j]
            o = obs[(obs['set'] == s) & (obs['source'] == src) & (obs['method'] == m)]
            ds = desc[(desc['set'] == s) & (desc['source'] == src) & (desc['method'] == m)]
            for _, r in ds.iterrows():
                col = pal[(int(r['class']) - 1) % len(pal)]
                oc = o[(o['class'] == r['class']) & (o['n'] >= 5)]
                ax.plot(oc['day'] + 0.5, oc['median'], '-o', color=col, lw=1.8, ms=4,
                        label=f"C{int(r['class'])} — n = {int(r['n'])} ({r['pct']:.0f} %)")
                ax.fill_between(oc['day'] + 0.5, oc['q1'], oc['q3'], color=col, alpha=0.12, lw=0)
                c = cv[cv['class'] == r['class']].sort_values('dt_d')
                ax.plot(c['dt_d'], c['pred'], color=col, lw=1, ls='--')
            ax.axhline(1, color='grey', lw=0.8, ls=':')
            ax.set_title(f"{C.METHOD_LAB[m]} — {lab}", fontsize=10)
            ax.set_xlabel('Days after ICU arrival')
            ax.legend(fontsize=7, frameon=False)
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(alpha=0.25)
        axes[i, 0].set_ylabel('Serum creatinine / baseline')
    fig.suptitle('Observed creatinine by class: median and quartiles per day (points with ≥ 5 patients);\n'
                 'dashed: curve predicted by the derivation model', fontsize=10)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(path + '.' + ext, dpi=200)
    plt.close(fig)


def main():
    cl = os.path.join(C.RES, 'classes')
    A = pd.read_csv(os.path.join(cl, 'assignments.csv'))
    curves = pd.read_csv(os.path.join(cl, 'curves.csv'))
    desc = pd.read_csv(os.path.join(cl, 'class_descriptors.csv'))
    key, traj = load_key(), load_traj()
    A = A.merge(key[['uid', 'cohort']], on='uid')
    o = out_dir('validation')

    # A. frozen model
    rows, bycoh, obs, obs_coh = [], [], [], []
    for m in C.METHODS:
        d = desc[desc['method'] == m]
        dv = d[(d['set'] == 'derivation')].set_index('class')
        fz = d[(d['set'] == 'validation') & (d['source'] == 'frozen')].set_index('class')
        for c in dv.index:
            f = fz.loc[c] if c in fz.index else None
            rows.append({'Method': C.METHOD_LAB[m], 'Class': dv.loc[c, 'name'],
                         'Derivation, n (%)': f"{int(dv.loc[c, 'n'])} ({dv.loc[c, 'pct']:.1f})",
                         'Derivation, APPA': f"{dv.loc[c, 'appa']:.2f}",
                         'Validation, n (%)': '—' if f is None else f"{int(f['n'])} ({f['pct']:.1f})",
                         'Validation, APPA': '—' if f is None or f['n'] == 0 else f"{f['appa']:.2f}"})
        a = A[(A['method'] == m) & (A['source'].isin(['own', 'frozen']))]
        if len(a):
            t = pd.crosstab(a['cohort'], a['class'])
            pc = (100 * t.div(t.sum(axis=1), axis=0)).round(1)
            t2 = t.astype(str) + ' (' + pc.astype(str) + ')'
            t2.columns = [f'C{c}, n (%)' for c in t2.columns]
            t2.insert(0, 'APPA', a.groupby('cohort')['prob'].mean().round(2))
            t2.insert(0, 'Method', C.METHOD_LAB[m])
            bycoh.append(t2.reset_index())
        for s, src in [('derivation', 'own'), ('validation', 'frozen')]:
            a2 = A[(A['method'] == m) & (A['set'] == s) & (A['source'] == src)]
            if len(a2):
                obs.append(observed(traj, a2).assign(set=s, source=src, method=m))
        # the same, by external cohort (Figure S2: derivation model applied to each validation database)
        a3 = A[(A['method'] == m) & (A['set'] == 'validation') & (A['source'] == 'frozen')]
        for coh, g in a3.groupby('cohort'):
            obs_coh.append(observed(traj, g).assign(set='validation', source='frozen', method=m, cohort=coh))
    save(pd.DataFrame(rows), 'validation', 'V1_frozen_model_classes', index=False)
    if bycoh:
        save(pd.concat(bycoh, ignore_index=True), 'validation', 'V1b_frozen_model_by_cohort', index=False)
    if obs_coh:
        pd.concat(obs_coh, ignore_index=True).to_csv(os.path.join(o, 'observed_by_class_day_cohort.csv'), index=False)
    if obs:
        obs = pd.concat(obs, ignore_index=True)
        obs.to_csv(os.path.join(o, 'observed_by_class_day.csv'), index=False)
        figure(obs, curves, desc, os.path.join(o, 'F2_observed_trajectories'))

    # B. independent re-run
    rows, pairs = [], []
    for m in C.METHODS:
        cd = curves[(curves['set'] == 'derivation') & (curves['method'] == m)]
        cvv = curves[(curves['set'] == 'validation') & (curves['source'] == 'refit') & (curves['method'] == m)]
        if cd.empty or cvv.empty:
            continue
        kd, kv = cd['class'].nunique(), cvv['class'].nunique()
        mt, _ = match_curves(cd, cvv)
        nd = desc[(desc['set'] == 'derivation') & (desc['method'] == m)].set_index('class')['name']
        nv = desc[(desc['set'] == 'validation') & (desc['source'] == 'refit') & (desc['method'] == m)].set_index('class')['name']
        for a_, b_, dist in mt:
            pairs.append({'Method': C.METHOD_LAB[m], 'Derivation class': nd[a_], 'Matched validation class': nv[b_],
                          'Mean absolute distance between curves': round(dist, 3)})
        fz = A[(A['method'] == m) & (A['source'] == 'frozen')].set_index('uid')['class']
        rf = A[(A['method'] == m) & (A['source'] == 'refit')].set_index('uid')['class']
        common = fz.index.intersection(rf.index)
        ari = adjusted_rand_score(fz[common], rf[common]) if len(common) else np.nan
        nmi = normalized_mutual_info_score(fz[common], rf[common]) if len(common) else np.nan
        rows.append({'Method': C.METHOD_LAB[m], 'K, derivation': kd, 'K, validation re-run': kv,
                     'Same K': 'yes' if kd == kv else 'no',
                     'Unmatched classes': abs(kd - kv),
                     'Largest distance between matched curves': round(max(x[2] for x in mt), 3),
                     'Frozen vs re-fitted partition, ARI': round(ari, 3),
                     'Frozen vs re-fitted partition, NMI': round(nmi, 3)})
    save(pd.DataFrame(rows), 'validation', 'V2_rerun_summary', index=False)
    save(pd.DataFrame(pairs), 'validation', 'V2b_rerun_matched_curves', index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
