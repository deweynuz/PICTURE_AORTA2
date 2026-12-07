#!/usr/bin/env python3
"""
s5_concordance.py — do the latent classes recover the KDIGO 2026 categories of article 1, and do the two methods
agree with each other?

For derivation (own model) and validation (derivation model applied), each method:
  cross-table class x KDIGO category (counts, % of the class, % of the category),
  adjusted Rand index and normalised mutual information with bootstrap 95 % CI (patients resampled),
  for each KDIGO category, the share of its patients in its main class.
Same measures for LGMM against LCMM. The validation re-fit is reported as a supplementary line.

Output: results/concordance/C1_*, C2_*, C3_*, F3_alluvial_kdigo_classes.(png|pdf)
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import C, load_pop, md_table, out_dir, save  # noqa: E402

VIEWS = [('derivation', 'own', 'Derivation'), ('validation', 'frozen', 'Validation, derivation model applied'),
         ('validation', 'refit', 'Validation, re-fitted model (supplementary)')]


def agreement(x, y, n_boot=None, seed=None):
    n_boot = C.N_BOOT if n_boot is None else n_boot
    x, y = np.asarray(x), np.asarray(y)
    rng = np.random.default_rng(C.SEED if seed is None else seed)
    ari, nmi = adjusted_rand_score(x, y), normalized_mutual_info_score(x, y)
    b = np.empty((n_boot, 2))
    for i in range(n_boot):
        ix = rng.integers(0, len(x), len(x))
        b[i] = adjusted_rand_score(x[ix], y[ix]), normalized_mutual_info_score(x[ix], y[ix])
    lo, hi = np.percentile(b, [2.5, 97.5], axis=0) if n_boot else (np.full(2, np.nan), np.full(2, np.nan))
    return dict(ari=ari, ari_lo=lo[0], ari_hi=hi[0], nmi=nmi, nmi_lo=lo[1], nmi_hi=hi[1])


def fmt(v, lo, hi):
    return f"{v:.2f} ({lo:.2f}–{hi:.2f})"


def cross(a, names):
    t = pd.crosstab(a['class'], a['state5']).reindex(columns=C.STATE5_ORDER, fill_value=0)
    row = (100 * t.div(t.sum(axis=1), axis=0)).round(1)
    col = (100 * t.div(t.sum(axis=0).replace(0, np.nan), axis=1)).round(1)
    out = t.astype(str) + ' (' + row.astype(str) + ' / ' + col.fillna(0).astype(str) + ')'
    out.columns = [C.STATE5_LAB[c] for c in out.columns]
    out.insert(0, 'N', t.sum(axis=1))
    out.index = [names.get(c, f'C{c}') for c in out.index]
    out.loc['All'] = [int(t.values.sum())] + [str(int(v)) for v in t.sum(axis=0)]
    out.index.name = 'Class — n (% of the class / % of the category)'
    return out, t


def recovered(t, names):
    rows = []
    for s in t.columns:
        n = int(t[s].sum())
        if n == 0:
            continue
        c = t[s].idxmax()
        rows.append({'KDIGO category': C.STATE5_LAB[s], 'N': n, 'Main class': names.get(c, f'C{c}'),
                     'Share in main class, %': round(100 * t.loc[c, s] / n, 1)})
    return rows


def _labels(ax, x, ha, items, fs):
    """One-line labels at the centre of each block, pushed apart so that they never overlap."""
    fig = ax.figure
    h_in = max(ax.get_position().height * fig.get_size_inches()[1], 1e-6)
    gap = 1.04 * (fs * 1.35 / 72) / h_in          # one text line, in data units (ylim spans 1.04)
    ys = [y for y, _ in items]
    for i in range(1, len(ys)):                   # push down
        ys[i] = max(ys[i], ys[i - 1] + gap)
    if ys and ys[-1] > 1.0:                       # then pull back up from the bottom
        ys[-1] = 1.0
        for i in range(len(ys) - 2, -1, -1):
            ys[i] = min(ys[i], ys[i + 1] - gap)
    for (y0, txt), y in zip(items, ys):
        ax.text(x, y, txt, ha=ha, va='center', fontsize=fs)


def alluvial(ax, left, right, left_lab, right_lab, pal, color_by='left', fs=7):
    """Two-column alluvial plot: left categories -> right categories (both pandas Series aligned on patients)."""
    import matplotlib.patches as mp
    from matplotlib.path import Path
    t = pd.crosstab(left, right)
    n, gap = t.values.sum(), 0.02
    def stack(tot):
        y, pos = 0.0, {}
        scale = (1 - gap * (len(tot) - 1)) / n
        for k_, v in tot.items():
            pos[k_] = (y, y + v * scale)
            y += v * scale + gap
        return pos, scale
    lp, sc = stack(t.sum(axis=1))
    rp, _ = stack(t.sum(axis=0))
    lo = {k_: v[0] for k_, v in lp.items()}
    ro = {k_: v[0] for k_, v in rp.items()}
    for i, li in enumerate(t.index):
        for rj in t.columns:
            v = t.loc[li, rj] * sc
            if v == 0:
                continue
            y0, y1 = lo[li], ro[rj]
            verts = [(0.12, y0), (0.5, y0), (0.5, y1), (0.88, y1), (0.88, y1 + v), (0.5, y1 + v), (0.5, y0 + v),
                     (0.12, y0 + v), (0.12, y0)]
            codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4,
                     Path.CURVE4, Path.CLOSEPOLY]
            fcol = pal[i % len(pal)] if color_by == 'left' else pal[(int(rj) - 1) % len(pal)]
            ax.add_patch(mp.PathPatch(Path(verts, codes), fc=fcol, ec='none', alpha=0.45))
            lo[li] += v
            ro[rj] += v
    for i, (k_, (a, b)) in enumerate(lp.items()):
        ax.add_patch(mp.Rectangle((0.09, a), 0.03, b - a, fc=pal[i % len(pal)] if color_by == 'left' else '#52514e', ec='none'))
    _labels(ax, 0.08, 'right', [((a + b) / 2, f"{left_lab.get(k_, k_)} ({int(t.sum(axis=1)[k_])})") for k_, (a, b) in lp.items()], fs)
    for k_, (a, b) in rp.items():
        ax.add_patch(mp.Rectangle((0.88, a), 0.03, b - a, fc='#52514e' if color_by == 'left' else pal[(int(k_) - 1) % len(pal)], ec='none'))
    _labels(ax, 0.92, 'left', [((a + b) / 2, f"{right_lab.get(k_, k_)} ({int(t.sum(axis=0)[k_])})") for k_, (a, b) in rp.items()], fs)
    ax.set_xlim(-0.35 - 0.06 * max(fs - 7, 0), 1.45 + 0.08 * max(fs - 7, 0))
    ax.set_ylim(1.02, -0.02)
    ax.axis('off')


def main():
    cl = os.path.join(C.RES, 'classes')
    A = pd.read_csv(os.path.join(cl, 'assignments.csv'))
    desc = pd.read_csv(os.path.join(cl, 'class_descriptors.csv'))
    pop = load_pop()[['uid', 'state5']]
    A = A.merge(pop, on='uid', validate='m:1')
    o = out_dir('concordance')
    summ, rec, md = [], [], []
    for s, src, lab in VIEWS:
        for m in C.METHODS:
            a = A[(A['set'] == s) & (A['source'] == src) & (A['method'] == m)]
            if a.empty:
                continue
            names = desc[(desc['set'] == s) & (desc['source'] == src) & (desc['method'] == m)].set_index('class')['name'].to_dict()
            x, t = cross(a, names)
            tag = f"{s}_{src}_{m}"
            x.to_csv(os.path.join(o, f'C1_crosstab_{tag}.csv'))
            md.append(f"### {lab} — {C.METHOD_LAB[m]} (K = {a['class'].nunique()}, N = {len(a)})\n\n" + md_table(x))
            g = agreement(a['class'], a['state5'])
            summ.append({'Population': lab, 'Comparison': f"{C.METHOD_LAB[m]} vs KDIGO 2026", 'N': len(a),
                         'Classes': a['class'].nunique(), 'ARI (95 % CI)': fmt(g['ari'], g['ari_lo'], g['ari_hi']),
                         'NMI (95 % CI)': fmt(g['nmi'], g['nmi_lo'], g['nmi_hi'])})
            for r in recovered(t, names):
                rec.append({'Population': lab, 'Method': C.METHOD_LAB[m], **r})
        if all(((A['set'] == s) & (A['source'] == src) & (A['method'] == m)).any() for m in C.METHODS) and len(C.METHODS) == 2:
            w = A[(A['set'] == s) & (A['source'] == src)].pivot(index='uid', columns='method', values='class').dropna()
            g = agreement(w[C.METHODS[0]], w[C.METHODS[1]])
            summ.append({'Population': lab, 'Comparison': 'LGMM vs LCMM', 'N': len(w), 'Classes': '—',
                         'ARI (95 % CI)': fmt(g['ari'], g['ari_lo'], g['ari_hi']),
                         'NMI (95 % CI)': fmt(g['nmi'], g['nmi_lo'], g['nmi_hi'])})
            t2 = pd.crosstab(w[C.METHODS[0]], w[C.METHODS[1]])
            t2.index = [f'LGMM C{c}' for c in t2.index]
            t2.columns = [f'LCMM C{c}' for c in t2.columns]
            t2.to_csv(os.path.join(o, f'C3_lgmm_vs_lcmm_{s}_{src}.csv'))
            md.append(f"### {lab} — LGMM vs LCMM (N = {len(w)})\n\n" + md_table(t2))
    save(pd.DataFrame(summ), 'concordance', 'C2_agreement_summary', index=False)
    save(pd.DataFrame(rec), 'concordance', 'C2b_category_recovery', index=False)
    with open(os.path.join(o, 'C1_crosstabs.md'), 'w', encoding='utf-8') as f:
        f.write('\n\n'.join(md) + '\n')
    figure(A, os.path.join(o, 'F3_alluvial_kdigo_classes'))
    print(pd.DataFrame(summ).to_string(index=False))


def figure(A, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pal = ['#2a78d6', '#1baf7a', '#eda100', '#eb6834', '#e34948', '#4a3aa8']
    views = [v for v in VIEWS[:2]]
    fig, axes = plt.subplots(len(views), len(C.METHODS), figsize=(7.2 * len(C.METHODS), 5.2 * len(views)), squeeze=False)
    for i, (s, src, lab) in enumerate(views):
        for j, m in enumerate(C.METHODS):
            ax = axes[i, j]
            a = A[(A['set'] == s) & (A['source'] == src) & (A['method'] == m)]
            if a.empty:
                ax.axis('off')
                continue
            left = pd.Categorical(a['state5'], categories=C.STATE5_ORDER, ordered=True)
            left = pd.Series(left).cat.remove_unused_categories()
            right = pd.Series(a['class'].values)
            alluvial(ax, left, right, C.STATE5_LAB, {c: f'C{c}' for c in right.unique()}, pal)
            ax.set_title(f"{lab} — KDIGO 2026 category → {C.METHOD_LAB[m]} class", fontsize=9)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(path + '.' + ext, dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()
