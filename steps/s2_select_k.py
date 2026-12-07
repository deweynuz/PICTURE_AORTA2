#!/usr/bin/env python3
"""
s2_select_k.py — number of classes, per set (derivation, validation) and method (LGMM, LCMM).

  eligible K : model converged, smallest class >= MIN_CLASS_PCT % of patients, every class APPA >= MIN_APPA
  main analysis (A2_KMODE=bic)   : K = lowest BIC among eligible K
  supplementary (A2_KMODE=elbow) : K = elbow of the BIC curve if eligible, otherwise the largest eligible K below it
Elbow = on the BIC curve from K = 1 to the K of minimal BIC, both axes rescaled to [0, 1], the K furthest below
the straight line joining the two ends.

Output: <results>/selection/model_selection.(csv|md), selected_k.json, FS1_model_selection.(png|pdf)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import C, out_dir, save  # noqa: E402


def elbow_k(ks, bic):
    ks = np.asarray(ks, float)
    bic = np.asarray(bic, float)
    i = int(np.argmin(bic))
    ks, bic = ks[:i + 1], bic[:i + 1]
    if len(ks) <= 2:
        return int(ks[-1])
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (bic - bic[-1]) / (bic[0] - bic[-1])
    d = 1 - x - y                       # > 0 : below the chord
    j = int(np.argmax(d))
    return int(ks[j]) if d[j] > 1e-9 else int(ks[-1])


def select_k(df):
    """df: rows of one (set, method) with K, conv, BIC, pct_min, appa_min. Returns the decision as a dict."""
    d = df[df['conv'] == 1].sort_values('K')
    if d.empty:
        return dict(K_selected=None, K_elbow=None, K_min_bic_eligible=None, eligible=[], note='no converged model')
    elig = d[(d['K'] == 1) | ((d['pct_min'] >= C.MIN_CLASS_PCT) & (d['appa_min'] >= C.MIN_APPA))]
    eligible = [int(k) for k in elig['K']]
    k_elbow = elbow_k(d['K'].values, d['BIC'].values)
    k_minbic = int(elig.loc[elig['BIC'].idxmin(), 'K']) if len(elig) else None
    if k_elbow in eligible:
        k_sel, note = k_elbow, 'elbow of the BIC curve, eligible'
    else:
        below = [k for k in eligible if k < k_elbow]
        k_sel = max(below) if below else k_minbic
        note = f'elbow K={k_elbow} not eligible (class size or APPA): largest eligible K below it'
    return dict(K_selected=k_sel, K_elbow=k_elbow, K_min_bic_eligible=k_minbic, eligible=eligible, note=note)


def figure(sel, chosen, path):
    """One panel per set (main method): BIC relative to K = 1 on the left axis; relative entropy and smallest class
    on a shared right axis in % (entropy x 100); dashed line = 5 % minimum class size; circled = K retained."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    m = C.MAIN_METHOD
    c_bic, c_ent, c_min = '#2a78d6', '#1baf7a', '#eb6834'
    fig, axes = plt.subplots(1, len(C.SETS), figsize=(5.6 * len(C.SETS), 4.6), squeeze=False)
    for j, s in enumerate(C.SETS):
        ax = axes[0, j]
        d = sel[(sel['set'] == s) & (sel['method'] == m) & (sel['conv'] == 1)].sort_values('K')
        if d.empty:
            continue
        ks = chosen.get(f'{s}|{m}', {}).get('K_selected')
        rel = d['BIC'] - d['BIC'].iloc[0]
        ax.plot(d['K'], rel, '-o', color=c_bic, lw=2.2, ms=5)
        ax.set_ylabel('BIC − BIC(K = 1)', color=c_bic)
        ax.tick_params(axis='y', colors=c_bic)
        ax2 = ax.twinx()
        ent = 100 * d['entropy']
        ax2.plot(d['K'], ent, '--s', color=c_ent, lw=1.6, ms=4)
        ax2.plot(d['K'], d['pct_min'], ':^', color=c_min, lw=1.8, ms=5)
        ax2.axhline(C.MIN_CLASS_PCT, ls='--', lw=0.8, color='grey')
        ax2.set_ylim(0, 105)
        ax2.set_ylabel('Relative entropy × 100 / smallest class, %')
        if ks is not None and ks in set(d['K']):
            ax.axvline(ks, color='#52514e', lw=0.8, alpha=0.5)
            ax.plot([ks], [rel[d['K'] == ks].iloc[0]], 'o', ms=13, mfc='none', mec=c_bic, mew=2)
        ax.set_title(s.capitalize(), fontsize=11)
        ax.set_xlabel('Number of classes (K)')
        ax.set_xticks(C.K_RANGE)
        ax.grid(alpha=0.25)
        ax.spines[['top']].set_visible(False); ax2.spines[['top']].set_visible(False)
    fig.legend([Line2D([], [], color=c_bic, marker='o', lw=2.2), Line2D([], [], color=c_ent, marker='s', ls='--'),
                Line2D([], [], color=c_min, marker='^', ls=':'), Line2D([], [], color='grey', ls='--', lw=0.8)],
               ['BIC relative to one class (left axis)', 'Relative entropy × 100 (right axis)',
                'Smallest class, % of patients (right axis)', 'Minimum class size, 5 %'],
               loc='lower center', ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(f'Model selection ({C.METHOD_LAB[m]}) — circled: number of classes retained (lowest BIC among eligible K)',
                 fontsize=10.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(path + '.' + ext, dpi=200)
    plt.close(fig)


def main():
    sel = pd.read_csv(os.path.join(C.R_OUT, 'model_selection.csv'))
    chosen = {}
    sel['eligible'] = False
    sel['selected'] = False
    for (s, m), d in sel.groupby(['set', 'method']):
        r = select_k(d)
        if C.K_MODE == 'bic':           # main analysis (decision of Louis, 19-20 Nov 2026)
            r['K_selected'] = r['K_min_bic_eligible']
            r['note'] = 'lowest BIC among eligible K'
        chosen[f'{s}|{m}'] = r
        sel.loc[d.index, 'eligible'] = d['K'].isin(r['eligible'])
        sel.loc[d.index, 'selected'] = d['K'] == r['K_selected']
    o = out_dir('selection')
    with open(os.path.join(o, 'selected_k.json'), 'w', encoding='utf-8') as f:
        json.dump(chosen, f, indent=2)
    show = sel[['set', 'method', 'K', 'conv', 'loglik', 'npm', 'BIC', 'AIC', 'entropy', 'pct_min', 'appa_min',
                'class_n', 'eligible', 'selected', 'minutes', 'rep', 'maxiter', 'seed']].copy()
    for c in ['loglik', 'BIC', 'AIC']:
        show[c] = show[c].round(1)
    for c in ['entropy', 'appa_min']:
        show[c] = show[c].round(3)
    show['pct_min'] = show['pct_min'].round(1)
    save(show, 'selection', 'model_selection', index=False)
    figure(sel, chosen, os.path.join(o, 'FS1_model_selection'))
    for k, r in chosen.items():
        print(f"{k}: K = {r['K_selected']} (elbow {r['K_elbow']}, lowest eligible BIC {r['K_min_bic_eligible']}) — {r['note']}")
    return chosen


if __name__ == '__main__':
    main()
