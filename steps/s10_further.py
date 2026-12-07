"""Article 2 — further analyses (post hoc, exploratory). Table 3 and Figure 3 of the manuscript since 1 Dec 2026;
run by run_article2.py after s7_manuscript.

  python3 steps/s10_further.py

F1  Which KDIGO 2026 boundary do the trajectory classes recover?
    Each boundary is a two-group question, compared with the best two-group merge of the classes
    (merge chosen in derivation, applied unchanged in validation):
      AKI vs no AKI                          all patients
      transient vs persistent (48 h)         single-episode AKI (transient, persistent resolved, unresolved)
      resolved vs unresolved                 single-episode AKI
F2  Ceiling of the ARI: 4 classes against 6 categories can never reach 1.
      ceiling        best ARI any 4-group merge of the 6 categories can reach against the 6 categories
      best fusion    ARI of the classes against the best merge of the categories into <= 4 groups
F3  Mechanism figure: patients without AKI and with persistent unresolved AKI, as two bands, by peak creatinine
    (x), coloured by trajectory class (left) and by KDIGO 2026 category (right). Resolved AKI is not drawn.

Reads results/classes/assignments.csv and the prepared population; writes results/further/.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, cohen_kappa_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import C, load_pop, md_table  # noqa: E402

MAIN = C.MAIN_METHOD
OUT = os.path.join(C.RES_MAIN, 'further')
PAL = ['#2a78d6', '#1baf7a', '#eda100', '#e34948']
KPAL = {'NoAKI': '#b8b6ae', 'AKI_transient': '#6bb7e8', 'AKI_persistent_resolved': '#1baf7a',
        'AKI_unresolved': '#e34948', 'AKI_recurrent': '#4a3aa8', 'AKI_secondary': '#eb6834'}
VIEWS = [('derivation', 'own', 'Derivation (PICTURE AORTA)'), ('validation', 'frozen', 'Validation (4 ICU databases)')]
SINGLE = ['AKI_transient', 'AKI_persistent_resolved', 'AKI_unresolved']
BOUNDARIES = [
    ('AKI vs no AKI', None, lambda s: s != 'NoAKI', 'AKI', 'No AKI'),
    ('Transient vs persistent (48 h)', SINGLE, lambda s: s != 'AKI_transient', 'Persistent', 'Transient'),
    ('Resolved vs unresolved', SINGLE, lambda s: s == 'AKI_unresolved', 'Unresolved', 'Resolved'),
]


def boot_ci(f, x, y, n=None, seed=None):
    n = C.N_BOOT if n is None else n
    rng = np.random.default_rng(C.SEED if seed is None else seed)
    x, y = np.asarray(x), np.asarray(y)
    v = [f(x[i], y[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(n))]
    return np.percentile(v, [2.5, 97.5])


def subsets(classes):
    """Every way to split the classes into two non-empty sides (the 'positive' side is returned)."""
    cl = sorted(classes)
    for r in range(1, len(cl)):
        for pos in itertools.combinations(cl, r):
            yield frozenset(pos)


def partitions(items, kmax):
    """Every partition of items into at most kmax non-empty groups, as a dict item -> group index."""
    items = list(items)

    def rec(i, groups):
        if i == len(items):
            yield {it: g for g, grp in enumerate(groups) for it in grp}
            return
        for g in range(len(groups)):
            groups[g].append(items[i])
            yield from rec(i + 1, groups)
            groups[g].pop()
        if len(groups) < kmax:
            groups.append([items[i]])
            yield from rec(i + 1, groups)
            groups.pop()
    yield from rec(0, [])


def main():
    os.makedirs(OUT, exist_ok=True)
    A = pd.read_csv(os.path.join(C.RES_MAIN, 'classes', 'assignments.csv'))
    A = A[A['method'] == MAIN]
    pop = load_pop()
    pop['state5'] = pop['state5'].astype(str)
    K = int(A.loc[(A['set'] == 'derivation') & (A['source'] == 'own'), 'class'].nunique())
    names = C.CLASS_LABELS.get((MAIN, K), {c: f'C{c}' for c in range(1, K + 1)})
    D = {}
    for s, src, lab in VIEWS:
        D[s] = A[(A['set'] == s) & (A['source'] == src)].merge(
            pop[['uid', 'state5', 'max_scr_norm', 'time_to_resolution_h']], on='uid', validate='1:1')

    # ── F1: boundary by boundary ──────────────────────────────────────────────────────────────────────────
    rows = []
    for name, keep, posf, plab, nlab in BOUNDARIES:
        d = D['derivation'] if keep is None else D['derivation'][D['derivation']['state5'].isin(keep)]
        y = posf(d['state5']).astype(int).values
        best = max(subsets(d['class'].unique()),
                   key=lambda S: adjusted_rand_score(y, d['class'].isin(S).astype(int)))
        if (d['class'].isin(best).astype(int).values == y).mean() < 0.5:        # orient the merge towards 'positive'
            best = frozenset(set(d['class'].unique()) - best)
        for s, src, lab in VIEWS:
            v = D[s] if keep is None else D[s][D[s]['state5'].isin(keep)]
            y = posf(v['state5']).astype(int).values
            p = v['class'].isin(best).astype(int).values
            ari = adjusted_rand_score(y, p)
            lo, hi = boot_ci(adjusted_rand_score, y, p)
            rows.append({'Boundary': name, 'Set': lab, 'N': len(v),
                         'KDIGO groups, n': f"{plab} {int(y.sum())} / {nlab} {int((1 - y).sum())}",
                         'Classes on the first side': ', '.join(names[c] for c in sorted(best)),
                         'Sensitivity, %': round(100 * p[y == 1].mean(), 1),
                         'Specificity, %': round(100 * (1 - p[y == 0]).mean(), 1),
                         'Balanced accuracy': round(balanced_accuracy_score(y, p), 2),
                         'Kappa': round(cohen_kappa_score(y, p), 2),
                         'ARI (95 % CI)': f"{ari:.2f} ({lo:.2f}–{hi:.2f})"})
    f1 = pd.DataFrame(rows)
    f1.to_csv(os.path.join(OUT, 'F1_boundaries.csv'), index=False)

    # ── F2: ceiling of the ARI and best fusion of the categories ──────────────────────────────────────────
    d = D['derivation']
    parts = list(partitions(C.STATE5_ORDER, K))
    fus = max(parts, key=lambda m: adjusted_rand_score(d['class'], d['state5'].map(m)))
    rows2 = []
    for s, src, lab in VIEWS:
        v = D[s]
        obs = adjusted_rand_score(v['class'], v['state5'])
        ceil_map = max(parts, key=lambda m: adjusted_rand_score(v['state5'], v['state5'].map(m)))
        ceil = adjusted_rand_score(v['state5'], v['state5'].map(ceil_map))
        bf = adjusted_rand_score(v['class'], v['state5'].map(fus))
        lo, hi = boot_ci(adjusted_rand_score, v['class'].values, v['state5'].map(fus).values)
        rows2.append({'Set': lab, 'N': len(v), 'Observed ARI (classes vs 6 categories)': round(obs, 2),
                      f'Ceiling with {K} groups': round(ceil, 2), 'Observed / ceiling, %': round(100 * obs / ceil),
                      'ARI after best fusion (95 % CI)': f"{bf:.2f} ({lo:.2f}–{hi:.2f})"})
    f2 = pd.DataFrame(rows2)
    f2.to_csv(os.path.join(OUT, 'F2_ari_ceiling.csv'), index=False)
    groups = {}
    for k_, g in fus.items():
        groups.setdefault(g, []).append(C.STATE5_LAB[k_])
    fus_txt = ' | '.join(' + '.join(v) for v in groups.values())

    # ── F3: peak (x) by time to resolution (y) ────────────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    rng = np.random.default_rng(C.SEED)
    BANDS = [('AKI_unresolved', 'Persistent\nunresolved AKI', 1.0), ('NoAKI', 'No AKI', 0.0)]
    SINGLE_RES = ['AKI_transient', 'AKI_persistent_resolved']
    fig, axes = plt.subplots(2, 2, figsize=(15, 7.8), sharex=True, sharey='row')
    eta, bands, resolved = [], [], []
    for r, (s, src, lab) in enumerate(VIEWS):
        v = D[s].copy()
        lx = np.log(v['max_scr_norm'].clip(lower=0.1))
        e = {'Set': lab}
        for key, col in (('trajectory classes', 'class'), ('KDIGO 2026 categories', 'state5')):
            g = lx.groupby(v[col].values)
            e[f'Peak explained by {key}, %'] = round(100 * (g.transform('mean') - lx.mean()).pow(2).sum() / (lx - lx.mean()).pow(2).sum())
        eta.append(e)
        for k_, blab, _ in BANDS:                          # classes inside each band, with their peak
            w = v[v['state5'] == k_]
            for c in sorted(names):
                q = w.loc[w['class'] == c, 'max_scr_norm']
                bands.append({'Set': lab, 'Band': blab.replace('\n', ' '), 'Class': names[c], 'n': len(q),
                              '% of the band': round(100 * len(q) / max(len(w), 1), 1),
                              'Peak, x baseline, median [Q1-Q3]': (f"{q.median():.1f} [{q.quantile(.25):.1f}-{q.quantile(.75):.1f}]" if len(q) else '')})
        w = v[v['state5'].isin(SINGLE_RES)]                # resolved AKI (not drawn): stable class by peak
        for lo_, hi_, t in ((0, 2, 'Peak < 2 x baseline'), (2, np.inf, 'Peak >= 2 x baseline')):
            q = w[(w['max_scr_norm'] >= lo_) & (w['max_scr_norm'] < hi_)]
            resolved.append({'Set': lab, 'Resolved AKI (transient or persistent resolved)': t, 'n': len(q),
                             'In the stable class, %': round(100 * (q['class'] == 1).mean(), 1) if len(q) else np.nan})
        b = v[v['state5'].isin([k_ for k_, _, _ in BANDS])].copy()
        b['x'] = b['max_scr_norm'].clip(0.7, 12)
        b['y'] = b['state5'].map({k_: y for k_, _, y in BANDS}).astype(float) + rng.uniform(-0.36, 0.36, len(b))
        b = b.sample(frac=1, random_state=C.SEED)           # so that no group is drawn on top of the others
        nb = {k_: int((b['state5'] == k_).sum()) for k_, _, _ in BANDS}
        for c_, (ax, col) in enumerate(zip(axes[r], ('class', 'state5'))):
            colors = b[col].map({c: PAL[c - 1] for c in names} if col == 'class' else KPAL)
            ax.scatter(b['x'], b['y'], c=colors, s=22 if s == 'derivation' else 11, alpha=0.65, lw=0)
            ax.set_xscale('log')
            ax.set_xticks([1, 1.5, 2, 3, 5, 10])
            ax.set_xticklabels(['1', '1.5', '2', '3', '5', '10'], fontsize=12)
            ax.set_yticks([y for _, _, y in BANDS])
            ax.set_yticklabels([f"{bl}\n(n = {nb[k_]:,})" for k_, bl, _ in BANDS], fontsize=12)
            ax.axvline(1.5, color='#52514e', lw=0.9, ls='--')
            ax.axhline(0.5, color='#e9e7df', lw=3)
            ax.set_ylim(-0.5, 1.5)
            ax.set_xlim(0.7, 12.5)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            ax.set_title(f"{'ABCD'[2 * r + c_]}. {lab.split(' (')[0]}, by "
                         + ('trajectory class' if col == 'class' else 'KDIGO 2026 category'),
                         fontsize=13, loc='left', fontweight='bold')
            if r == 1:
                ax.set_xlabel('Peak creatinine, day 0–10 (× baseline, log scale)', fontsize=12)
            if r == 0 and c_ == 0:
                ax.text(1.53, 1.47, '1.5 ×', ha='left', va='top', fontsize=10, color='#52514e')
    h1 = [Line2D([], [], marker='o', ls='', color=PAL[c - 1], label=names[c], ms=8) for c in sorted(names)]
    h2 = [Line2D([], [], marker='o', ls='', color=KPAL[k_], label=C.STATE5_LAB[k_], ms=8) for k_, _, _ in BANDS[::-1]]
    fig.legend(handles=h1, loc='lower center', bbox_to_anchor=(0.31, -0.005), ncol=2, frameon=False, fontsize=11,
               title='Trajectory class (LGMM)', title_fontsize=11)
    fig.legend(handles=h2, loc='lower center', bbox_to_anchor=(0.78, 0.012), ncol=2, frameon=False, fontsize=11,
               title='KDIGO 2026 category', title_fontsize=11)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'F3_peak_bands.{ext}'), dpi=200, bbox_inches='tight')
    plt.close(fig)
    f3b, f3c = pd.DataFrame(bands), pd.DataFrame(resolved)
    f3b.to_csv(os.path.join(OUT, 'F3_classes_within_bands.csv'), index=False)
    f3c.to_csv(os.path.join(OUT, 'F3_resolved_stable_by_peak.csv'), index=False)
    f3 = pd.DataFrame(eta)
    f3.to_csv(os.path.join(OUT, 'F3_peak_explained.csv'), index=False)

    with open(os.path.join(OUT, 'FURTHER.md'), 'w', encoding='utf-8') as fh:
        fh.write('# Article 2 — further analyses (exploratory, not in the manuscript)\n\n'
                 '## F1. KDIGO 2026 boundaries against the trajectory classes\n\n' + md_table(f1, index=False)
                 + '\n\n## F2. Ceiling of the ARI\n\n' + md_table(f2, index=False)
                 + f'\n\nBest fusion of the categories (chosen in derivation): {fus_txt}\n'
                 + '\n\n## F3. Share of the variance of the log peak explained\n\n' + md_table(f3, index=False)
                 + '\n\n## F3. Classes within the two bands of the figure\n\n' + md_table(f3b, index=False)
                 + '\n\n## F3. Resolved AKI (not drawn): share in the stable class by peak\n\n' + md_table(f3c, index=False) + '\n')
    # manuscript items (integrated in the article on 1 Dec 2026): Table 3 and Figure 3
    import shutil
    os.makedirs(C.MANUSCRIPT, exist_ok=True)
    f1.to_csv(os.path.join(C.MANUSCRIPT, 'Table3_kdigo_boundaries.csv'), index=False)
    with open(os.path.join(C.MANUSCRIPT, 'Table3_kdigo_boundaries.md'), 'w', encoding='utf-8') as fh:
        fh.write('**Table 3. KDIGO 2026 boundaries against the trajectory classes**\n\n' + md_table(f1, index=False) + '\n')
    for ext in ('png', 'pdf'):
        shutil.copy(os.path.join(OUT, f'F3_peak_bands.{ext}'), os.path.join(C.MANUSCRIPT, f'Figure3_peak_bands.{ext}'))
    print(open(os.path.join(OUT, 'FURTHER.md'), encoding='utf-8').read())


if __name__ == '__main__':
    main()
