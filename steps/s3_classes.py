#!/usr/bin/env python3
"""
s3_classes.py — order, describe and name the classes from the SHAPE of their mean curve, before any crossing with
KDIGO, then write one assignment table for all later steps.

Order: predicted ratio at day 7 ascending, then peak. Names are built from shape descriptors only (amplitude,
time of peak, fraction of the rise recovered by day 10); none of the cut-offs is a KDIGO threshold.

Sources of assignment
  derivation / own     derivation model, derivation patients
  validation / frozen  derivation model applied unchanged to the validation patients (same class order and names)
  validation / refit   model re-selected and re-fitted on the validation patients (its own order and names)

Output: results/classes/class_descriptors.(csv|md), assignments.csv, curves.csv, F1_mean_trajectories.(png|pdf)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import C, load_curves, load_pprob, out_dir, save  # noqa: E402

FLAT_AMPLITUDE = 0.15        # peak below 1.15 x baseline on the mean curve: "stable"
EARLY_PEAK_D = 3.0
END_D = 10.0


def describe(cv):
    """cv: curve of one class (dt_d, pred). Returns shape descriptors."""
    cv = cv.sort_values('dt_d')
    t, y = cv['dt_d'].values, cv['pred'].values
    at = lambda d: float(np.interp(d, t, y))  # noqa: E731
    ip = int(np.argmax(y))
    peak, t_peak = float(y[ip]), float(t[ip])
    amp = peak - 1
    rec = (peak - at(END_D)) / amp if amp > 0 else np.nan
    return dict(ratio_d0=at(0), peak=peak, peak_day=t_peak, ratio_d2=at(2), ratio_d7=at(7), ratio_d10=at(END_D),
                recovery_fraction=rec)


def name_of(d):
    if d['peak'] - 1 < FLAT_AMPLITUDE:
        return 'Stable'
    if d['peak_day'] >= END_D - 1:
        return f"Progressive rise (×{d['ratio_d10']:.1f} at day 10)"
    r = d['recovery_fraction']
    if d['peak_day'] < 0.5:              # highest at ICU arrival: not a peak
        return (f"Initial elevation (×{d['peak']:.1f}), decline" if r >= 1 / 3
                else f"Sustained elevation (×{d['peak']:.1f})")
    when = 'Early peak' if d['peak_day'] <= EARLY_PEAK_D else 'Late peak'
    rec = 'recovery' if r >= 2 / 3 else ('partial recovery' if r >= 1 / 3 else 'no recovery')
    return f"{when} (×{d['peak']:.1f}, day {d['peak_day']:.1f}), {rec}"


def order_classes(curves):
    """curves: dt_d, class, pred. Returns DataFrame class_r -> class (1..K ordered) with descriptors and name."""
    rows = []
    for c, cv in curves.groupby('class'):
        rows.append(dict(class_r=int(c), **describe(cv)))
    d = pd.DataFrame(rows).sort_values(['ratio_d7', 'peak', 'class_r']).reset_index(drop=True)
    d['class'] = np.arange(1, len(d) + 1)
    d['name'] = [f"C{c} — {name_of(r)}" for c, r in zip(d['class'], d.to_dict('records'))]
    return d


def assign(pp, order, k):
    """Reorder posterior probabilities and return uid, class (ordered), prob (of the assigned class)."""
    pp = pp[pp['class'].notna()].copy()            # a patient whose posterior could not be computed stays unclassified
    pp['class'] = pp['class'].astype(int)
    m = dict(zip(order['class_r'], order['class']))
    P = pp[[f'prob{j}' for j in range(1, k + 1)]].values if k > 1 else np.ones((len(pp), 1))
    return pd.DataFrame({'uid': pp['uid'].values, 'class': pp['class'].map(m).values,
                         'prob': P[np.arange(len(pp)), pp['class'].values - 1]})


def figure(curves, desc, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pal = ['#2a78d6', '#1baf7a', '#eda100', '#eb6834', '#e34948', '#4a3aa8']
    panels = [(s, src, m) for (s, src) in [('derivation', 'own'), ('validation', 'refit')] for m in C.METHODS]
    panels = [p for p in panels if ((curves['set'] == p[0]) & (curves['source'] == p[1]) & (curves['method'] == p[2])).any()]
    if not panels:
        return
    ncol = len(C.METHODS)
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 4.3 * nrow), squeeze=False, sharey=True)
    for ax in axes.ravel():
        ax.set_visible(False)
    for ax, (s, src, m) in zip(axes.ravel(), panels):
        ax.set_visible(True)
        cv = curves[(curves['set'] == s) & (curves['source'] == src) & (curves['method'] == m)]
        ds = desc[(desc['set'] == s) & (desc['source'] == src) & (desc['method'] == m)]
        for _, r in ds.iterrows():
            c = cv[cv['class'] == r['class']].sort_values('dt_d')
            col = pal[(int(r['class']) - 1) % len(pal)]
            ax.plot(c['dt_d'], c['pred'], color=col, lw=2, label=f"{r['name']} — n = {int(r['n'])} ({r['pct']:.0f} %)")
            if c['lower'].notna().all():
                ax.fill_between(c['dt_d'], c['lower'], c['upper'], color=col, alpha=0.15, lw=0)
        ax.axhline(1, color='grey', lw=0.8, ls=':')
        ax.set_title(f"{C.METHOD_LAB[m]} — {s} (K = {len(ds)})", fontsize=10)
        ax.set_xlabel('Days after ICU arrival')
        ax.legend(fontsize=7, frameon=False, loc='upper right')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=0.25)
    for ax in axes[:, 0]:
        ax.set_ylabel('Serum creatinine / baseline')
    fig.suptitle('Predicted trajectory of each latent class (geometric mean, 95 % CI)', fontsize=11)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(path + '.' + ext, dpi=200)
    plt.close(fig)


def main():
    with open(os.path.join(C.RES, 'selection', 'selected_k.json'), encoding='utf-8') as f:
        chosen = json.load(f)
    desc, assigns, curves, unclassified = [], [], [], []
    for m in C.METHODS:
        for s, src in [('derivation', 'own'), ('validation', 'refit')]:
            k = chosen.get(f'{s}|{m}', {}).get('K_selected')
            if not k:
                continue
            cv = load_curves(s, m, k)
            od = order_classes(cv)
            raw = [(s, src, load_pprob(s, m, k))]
            if s == 'derivation' and k > 1:
                raw.append(('validation', 'frozen', load_pprob(s, m, k, frozen=True)))
            jobs = []
            for s2, src2, pp in raw:
                unclassified.append(dict(set=s2, source=src2, method=m, K=k, n_unclassified=int(pp['class'].isna().sum())))
                jobs.append((s2, src2, assign(pp, od, k)))
            for s2, src2, a2 in jobs:
                a2 = a2.assign(set=s2, source=src2, method=m, K=k)
                assigns.append(a2)
                n = a2.groupby('class').size()
                appa = a2.groupby('class')['prob'].mean()
                d2 = od.assign(set=s2, source=src2, method=m, K=k)
                d2['n'] = d2['class'].map(n).fillna(0).astype(int)
                d2['pct'] = 100 * d2['n'] / len(a2)
                d2['appa'] = d2['class'].map(appa)
                desc.append(d2)
            cv2 = cv.rename(columns={'class': 'class_r'}).merge(od[['class_r', 'class']], on='class_r')
            curves.append(cv2.assign(set=s, source=src, method=m, K=k))
    desc = pd.concat(desc, ignore_index=True)
    assigns = pd.concat(assigns, ignore_index=True)
    curves = pd.concat(curves, ignore_index=True)
    o = out_dir('classes')
    assigns[['uid', 'set', 'source', 'method', 'K', 'class', 'prob']].to_csv(os.path.join(o, 'assignments.csv'), index=False)
    curves[['set', 'source', 'method', 'K', 'class', 'dt_d', 'pred', 'lower', 'upper']].to_csv(os.path.join(o, 'curves.csv'), index=False)
    show = desc[['set', 'source', 'method', 'K', 'class', 'name', 'n', 'pct', 'appa', 'ratio_d0', 'peak', 'peak_day',
                 'ratio_d2', 'ratio_d7', 'ratio_d10', 'recovery_fraction']].copy()
    for c in ['pct', 'peak_day']:
        show[c] = show[c].round(1)
    for c in ['appa', 'ratio_d0', 'peak', 'ratio_d2', 'ratio_d7', 'ratio_d10', 'recovery_fraction']:
        show[c] = show[c].round(2)
    save(show, 'classes', 'class_descriptors', index=False)
    save(pd.DataFrame(unclassified), 'classes', 'unclassified', index=False)
    figure(curves, desc, os.path.join(o, 'F1_mean_trajectories'))
    print(show[['set', 'source', 'method', 'class', 'name', 'n', 'pct', 'appa']].to_string(index=False))


if __name__ == '__main__':
    main()
