#!/usr/bin/env python3
"""
s9_internal.py — internal validation of the main model in the derivation set (bootstrap of patients).

Reads exchange/r_out/bootstrap/ (written by r/bootstrap_internal.R): for each bootstrap sample b, the class given
to every ORIGINAL derivation patient by the model re-fitted on sample b. Compares each bootstrap partition with the
original partition (results/classes/assignments.csv, derivation, own model):
  - adjusted Rand index (ARI) and proportion of patients in the same class after matching the classes
    (Hungarian algorithm on the cross-table);
  - per class: Jaccard similarity with its matched bootstrap class (Hennig's cluster-wise stability;
    mean > 0.75 = stable, 0.60–0.75 = pattern, < 0.60 = unstable);
  - share of samples whose solution keeps every class >= 5 % of patients (eligibility rule of the main analysis).
Summaries: median and 2.5th–97.5th percentiles over the samples.

Output: results/internal/I1_bootstrap_summary.*, I2_class_stability.*, I_per_sample.csv
Skipped (with a message) when r/bootstrap_internal.R has not been run.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import C, out_dir, save  # noqa: E402

BO = os.path.join(C.R_OUT, 'bootstrap')


def q(x):
    x = pd.Series(x).dropna()
    return f"{x.median():.2f} ({x.quantile(.025):.2f}–{x.quantile(.975):.2f})" if len(x) else '—'


def main():
    files = sorted(glob.glob(os.path.join(BO, 'boot_[0-9]*.csv')))
    if not files:
        print('s9_internal: no bootstrap output (run  Rscript r/bootstrap_internal.R  first) — skipped')
        return
    A = pd.read_csv(os.path.join(C.RES, 'classes', 'assignments.csv'))
    a = A[(A['set'] == 'derivation') & (A['source'] == 'own') & (A['method'] == C.MAIN_METHOD)]
    orig = a.set_index('uid')['class']
    desc = pd.read_csv(os.path.join(C.RES, 'classes', 'class_descriptors.csv'))
    names = desc[(desc['set'] == 'derivation') & (desc['source'] == 'own') & (desc['method'] == C.MAIN_METHOD)] \
        .set_index('class')['name'].to_dict()
    names.update(C.CLASS_LABELS.get((C.MAIN_METHOD, len(names)), {}))   # clinical names of the manuscript
    classes = sorted(orig.unique())
    summ = pd.read_csv(os.path.join(BO, 'boot_summary.csv')).drop_duplicates('b', keep='last').set_index('b')

    rows, jac = [], {c: [] for c in classes}
    for f in files:
        b = int(os.path.basename(f)[5:8])
        bc = pd.read_csv(f).set_index('uid')['class'].reindex(orig.index)
        ok = bc.notna()
        o, x = orig[ok], bc[ok].astype(int)
        t = pd.crosstab(o, x)
        r, c = linear_sum_assignment(-t.values)
        match = {t.index[i]: t.columns[j] for i, j in zip(r, c)}
        same = sum(t.values[i, j] for i, j in zip(r, c)) / ok.sum()
        for k in classes:
            A_ = set(o.index[o == k])
            B_ = set(x.index[x == match[k]]) if k in match else set()
            jac[k].append(len(A_ & B_) / len(A_ | B_) if A_ | B_ else np.nan)
        rows.append(dict(b=b, ari=adjusted_rand_score(o, x), same_class=same,
                         pct_min=summ['pct_min'].get(b, np.nan), entropy=summ['entropy'].get(b, np.nan)))
    per = pd.DataFrame(rows)
    o_dir = out_dir('internal')
    per.to_csv(os.path.join(o_dir, 'I_per_sample.csv'), index=False)

    n_fail = int((summ['conv'] == 0).sum()) if 'conv' in summ else 0
    s1 = pd.DataFrame({'Value': {
        'Bootstrap samples with a converged model': f"{len(per)} of {len(per) + n_fail}",
        'Adjusted Rand index with the original partition, median (2.5th–97.5th percentile)': q(per['ari']),
        'Patients in the same class after matching, median (2.5th–97.5th percentile)': q(per['same_class']),
        'Relative entropy, median (2.5th–97.5th percentile)': q(per['entropy']),
        'Samples with every class ≥ 5 % of patients, n (%)':
            f"{int((per['pct_min'] >= C.MIN_CLASS_PCT).sum())} ({100 * (per['pct_min'] >= C.MIN_CLASS_PCT).mean():.1f})",
    }})
    s1.index.name = 'Internal validation (bootstrap of the derivation patients)'
    save(s1, 'internal', 'I1_bootstrap_summary')

    def verdict(m):
        return 'stable' if m > 0.75 else ('pattern' if m >= 0.60 else 'unstable')
    s2 = pd.DataFrame([{'Class': names.get(k, f'Class {k}'), 'Patients, n': int((orig == k).sum()),
                        'Jaccard, mean': f"{np.nanmean(jac[k]):.2f}",
                        'Jaccard, median (2.5th–97.5th percentile)': q(jac[k]),
                        'Samples with Jaccard > 0.75, %': f"{100 * np.mean(np.array(jac[k]) > 0.75):.0f}",
                        'Reading': verdict(np.nanmean(jac[k]))} for k in classes]).set_index('Class')
    save(s2, 'internal', 'I2_class_stability')
    print(s1.to_string()); print(s2.to_string())


if __name__ == '__main__':
    main()
