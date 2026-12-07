#!/usr/bin/env python3
"""
s7_manuscript.py — the items of the article 2 manuscript, assembled from the analysis outputs (no new statistics).

Main analysis: LGMM, K = lowest BIC among eligible K (results/). LCMM and the elbow solution were removed from the
article (Louis, 27 Nov 2026). Every number is read from the output files.

Output: results/manuscript/
  Table1_population                      population, derivation and validation
  supplement/FigureS1_flowchart          flow chart of patient selection by cohort
  Figure1_trajectories                   A derivation: predicted curves + observed medians; B validation: model applied
  Figure2_alluvial                       KDIGO 2026 category -> trajectory class, derivation and validation
  Table2_phenotype_outcomes              baseline characteristics and outcomes by class
  supplement/TableS1..S8, FigureS1..S4   flow chart, model selection, classes and alluvials by external cohort
  numbers.json                           numbers quoted in the text
  MANUSCRIPT_ITEMS.md                    index of the items with draft legends
"""
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import C, load_key, load_pop, md_table  # noqa: E402

MAIN, SUPP = C.MAIN_METHOD, C.SUPP_METHOD
OUT = C.MANUSCRIPT
SUP = os.path.join(OUT, 'supplement')
R, RE = C.RES_MAIN, C.RES_ELBOW
PAL = ['#2a78d6', '#1baf7a', '#eda100', '#e34948', '#4a3aa8', '#eb6834']
COH = ['PICTURE AORTA', 'MIMIC-IV', 'eICU', 'Amsterdam', 'SICdb']
SET_LAB = {'derivation': 'Derivation (PICTURE AORTA)', 'validation': 'Validation (4 ICU databases)'}


def rd(*p, **kw):
    return pd.read_csv(os.path.join(*p), **kw)


def save(df, folder, name, index=True, title=None):
    os.makedirs(folder, exist_ok=True)
    df.to_csv(os.path.join(folder, name + '.csv'), index=index)
    with open(os.path.join(folder, name + '.md'), 'w', encoding='utf-8') as f:
        f.write((f'**{title}**\n\n' if title else '') + md_table(df, index=index) + '\n')


def savefig(fig, folder, name):
    os.makedirs(folder, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(folder, f'{name}.{ext}'), dpi=300, bbox_inches='tight')


def flowchart(fl, folder, name):
    """Figure S1: flow chart of patient selection, one column per cohort, then derivation and validation sets."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    def n(c, start):
        r = fl[(fl['cohort'] == c) & fl['step'].astype(str).str.startswith(start)]
        return int(r['n_after'].iloc[0])

    lab = {'PICTURE AORTA': 'PICTURE AORTA', 'MIMIC-IV': 'MIMIC-IV v3.1', 'eICU': 'eICU-CRD v2.0',
           'Amsterdam': 'AmsterdamUMCdb', 'SICdb': 'SICdb v1.0.8'}
    unit = {'PICTURE AORTA': 'registry patients', 'MIMIC-IV': 'hospital admissions', 'eICU': 'ICU stays',
            'Amsterdam': 'ICU admissions', 'SICdb': 'ICU cases'}
    fig, ax = plt.subplots(figsize=(13, 8.2))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')
    W, H = 16.5, 7.2
    xs = [10 + 20 * i for i in range(5)]
    ys = [92, 74, 56, 38]
    exy = [83, 65, 47]
    ink, grey, ex = '#2b2b2b', '#f4f3f0', '#fbebeb'

    def box(x, y, txt, w=W, h=H, fc=grey, bold=False, fs=8.2):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.3,rounding_size=0.8',
                                    fc=fc, ec=ink, lw=0.8))
        ax.text(x, y, txt, ha='center', va='center', fontsize=fs, color=ink, fontweight='bold' if bold else 'normal')

    def arrow(x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=0.8, color=ink))

    tot = {}
    for c, x in zip(COH, xs):
        s0, s1, s2, s3 = (n(c, 'Total database'), n(c, 'Baseline serum creatinine'),
                          n(c, '>=2 sCr') if (fl['step'].astype(str).str.startswith('>=2 sCr') & (fl['cohort'] == c)).any()
                          else n(c, '≥2 sCr'), n(c, '≥ 2 creatinine values'))
        tot[c] = s3
        ax.text(x, 99, lab[c], ha='center', va='center', fontsize=9.5, fontweight='bold', color=ink)
        box(x, ys[0], f'{s0:,} {unit[c]}\nscreened')
        box(x, ys[1], f'{s1:,}\naortic surgery, first stay,\nno chronic dialysis')
        box(x, ys[2], f'{s2:,}\n≥ 2 creatinine values\nday 0–10')
        box(x, ys[3], f'{s3:,}\n≥ 2 values before RRT\n(analysed)', bold=True)
        for i, (d, why) in enumerate([(s0 - s1, 'not eligible*'), (s1 - s2, '< 2 values'), (s2 - s3, '< 2 before RRT')]):
            arrow(x, ys[i] - H / 2 - 0.3, x, ys[i + 1] + H / 2 + 0.3)
            ax.text(x + 0.8, exy[i], f'− {d:,} {why}', ha='left', va='center', fontsize=7.2, color='#9b2c2c')
    der, val = tot[COH[0]], sum(tot[c] for c in COH[1:])
    box(xs[0], 16, f'Derivation set\nN = {der:,}', w=W, h=8, fc='#e7f1fb', bold=True, fs=9)
    box((xs[1] + xs[4]) / 2, 16, f'Validation set (pooled)\nN = {val:,}', w=xs[4] - xs[1] + W, h=8, fc='#e5f4e4', bold=True, fs=9)
    arrow(xs[0], ys[3] - H / 2 - 0.3, xs[0], 20.3)
    for x in xs[1:]:
        arrow(x, ys[3] - H / 2 - 0.3, x, 20.3)
    ax.text(50, 4.5, f'Total analysed N = {der + val:,}.  * No aortic pathology or aortic surgery, no ICU stay or non-surgical admission, '
            'repeat stay, chronic dialysis (criteria by database in Methods). RRT, renal replacement therapy.',
            ha='center', va='center', fontsize=7.4, color='#52514e', wrap=True)
    savefig(fig, folder, name)
    plt.close(fig)


def shape_ok(d):
    """True if the LGMM classes have the shapes their clinical names describe."""
    d = d.set_index('class')
    try:
        return (d.loc[1, 'peak'] < 1.5 and 1.6 <= d.loc[2, 'peak'] < 3 and d.loc[2, 'peak_day'] >= 1
                and d.loc[3, 'ratio_d0'] >= 1.7 and d.loc[3, 'peak_day'] < 0.5 and d.loc[4, 'peak'] >= 3)
    except KeyError:
        return False


def class_names(desc, method, k):
    d = desc[(desc['set'] == 'derivation') & (desc['method'] == method)]
    lab = C.CLASS_LABELS.get((method, k))
    if lab and shape_ok(d):
        return {c: f'C{c} {lab[c]}' for c in d['class']}
    if lab:
        print(f"  ! classes of {method} K={k} do not have the expected shapes: automatic names kept")
    return {c: n for c, n in zip(d['class'], d['name'])}


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from s5_concordance import alluvial

    os.makedirs(SUP, exist_ok=True)
    sel = json.load(open(os.path.join(R, 'selection', 'selected_k.json'), encoding='utf-8'))
    K = sel[f'derivation|{MAIN}']['K_selected']
    A = rd(R, 'classes', 'assignments.csv')
    desc = rd(R, 'classes', 'class_descriptors.csv')
    curves = rd(R, 'classes', 'curves.csv')
    obs = rd(R, 'validation', 'observed_by_class_day.csv')
    pop = load_pop()
    names = class_names(desc, MAIN, K)
    short = {c: n.split(' ', 1)[1] if n.startswith('C') else n for c, n in names.items()}
    num = {'K_main': K, 'method_main': MAIN}

    # ── Table 1 ────────────────────────────────────────────────────────────────────────────────────────────
    t1 = rd(R, 'phenotype', 'T1_population.csv', index_col=0)
    t1 = t1.loc[~t1.index.str.startswith('  recorded'), ['Derivation', 'Validation']]   # no pooled column
    t1.columns = ['Derivation (PICTURE AORTA)', 'Validation (4 ICU databases)']
    save(t1, OUT, 'Table1_population', title='Table 1. Characteristics of the population')

    # ── Figure 1 ───────────────────────────────────────────────────────────────────────────────────────────
    views = [('derivation', 'own', 'A. Derivation (PICTURE AORTA)'),
             ('validation', 'frozen', 'B. Validation (4 ICU databases), derivation model applied')]   # Figure 1, Table 2-3
    # two panels (A derivation, B validation) drawn identically: predicted curve of the derivation model with its
    # 95 % band (line), observed median and IQR per day of the patients of that set (points); one colour per class
    cv = curves[(curves['set'] == 'derivation') & (curves['method'] == MAIN)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, (s, src, title) in zip(axes, views):
        d = desc[(desc['set'] == s) & (desc['source'] == src) & (desc['method'] == MAIN)]
        o = obs[(obs['set'] == s) & (obs['source'] == src) & (obs['method'] == MAIN)]
        for _, r in d.iterrows():
            c, col = int(r['class']), PAL[(int(r['class']) - 1) % len(PAL)]
            k_ = cv[cv['class'] == c].sort_values('dt_d')
            ax.fill_between(k_['dt_d'], k_['lower'], k_['upper'], color=col, alpha=0.15, lw=0)
            ax.plot(k_['dt_d'], k_['pred'], color=col, lw=2.2)
            oc = o[(o['class'] == c) & (o['n'] >= 5)]
            ax.errorbar(oc['day'] + 0.5, oc['median'], yerr=[oc['median'] - oc['q1'], oc['q3'] - oc['median']],
                        fmt='o', ms=4, color=col, elinewidth=0.8, capsize=0, alpha=0.9,
                        label=f"{names[c]}: {int(r['n'])} ({r['pct']:.0f} %)")
        ax.axhline(1, color='grey', lw=0.8, ls=':')
        ax.set_title(title, fontsize=10, loc='left')
        ax.set_xlabel('Days after ICU arrival')
        ax.set_xticks(range(0, 11, 2))
        ax.legend(fontsize=7.5, frameon=False, loc='upper right')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel('Serum creatinine / baseline')
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    g = '#52514e'
    fig.legend([Line2D([], [], color=g, lw=2.2), Patch(fc=g, alpha=0.15, lw=0),
                Line2D([], [], color=g, marker='o', ls='-', lw=0.8, ms=4)],
               ['Line: mean trajectory predicted by the model fitted on PICTURE AORTA (same model in A and B)',
                'Band: 95 % confidence interval of the prediction',
                'Point and bar: observed median and interquartile range per day, patients of the panel'],
               loc='lower center', ncol=1, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    savefig(fig, OUT, 'Figure1_trajectories')
    plt.close(fig)

    # ── Figure S3: Figure 1B for each external cohort (same derivation model, observed values of the cohort) ──
    obc_p = os.path.join(R, 'validation', 'observed_by_class_day_cohort.csv')
    if os.path.exists(obc_p):
        obc = pd.read_csv(obc_p)
        obc = obc[obc['method'] == MAIN]
        Av = A[(A['set'] == 'validation') & (A['source'] == 'frozen') & (A['method'] == MAIN)]
        if 'cohort' not in Av:
            Av = Av.merge(load_key()[['uid', 'cohort']], on='uid', how='left')
        coh_lab = {'MIMIC-IV': 'MIMIC-IV', 'eICU': 'eICU-CRD', 'Amsterdam': 'AmsterdamUMCdb', 'SICdb': 'SICdb'}
        fig, axes = plt.subplots(2, 2, figsize=(13, 9.4), sharey=True, sharex=True)
        for ax, (lt, coh) in zip(axes.ravel(), zip('ABCD', COH[1:])):
            o = obc[obc['cohort'] == coh]
            n_c = Av[Av['cohort'] == coh]['class'].value_counts()
            ntot = int(n_c.sum())
            for c in sorted(names):
                col = PAL[(c - 1) % len(PAL)]
                k_ = cv[cv['class'] == c].sort_values('dt_d')
                ax.fill_between(k_['dt_d'], k_['lower'], k_['upper'], color=col, alpha=0.15, lw=0)
                ax.plot(k_['dt_d'], k_['pred'], color=col, lw=2.2)
                oc = o[(o['class'] == c) & (o['n'] >= 5)]
                n = int(n_c.get(c, 0))
                ax.errorbar(oc['day'] + 0.5, oc['median'], yerr=[oc['median'] - oc['q1'], oc['q3'] - oc['median']],
                            fmt='o', ms=4, color=col, elinewidth=0.8, capsize=0, alpha=0.9,
                            label=f"{names[c]}: {n} ({100 * n / ntot:.0f} %)")
            ax.axhline(1, color='grey', lw=0.8, ls=':')
            ax.set_title(f'{lt}. {coh_lab.get(coh, coh)} (n = {ntot:,})', fontsize=10, loc='left')
            ax.set_xticks(range(0, 11, 2))
            ax.legend(fontsize=7.5, frameon=False, loc='upper right')
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(alpha=0.25)
        for ax in axes[1]:
            ax.set_xlabel('Days after ICU arrival')
        for ax in axes[:, 0]:
            ax.set_ylabel('Serum creatinine / baseline')
        g = '#52514e'
        fig.legend([Line2D([], [], color=g, lw=2.2), Patch(fc=g, alpha=0.15, lw=0),
                    Line2D([], [], color=g, marker='o', ls='-', lw=0.8, ms=4)],
                   ['Line: mean trajectory predicted by the model fitted on PICTURE AORTA (same model in every panel)',
                    'Band: 95 % confidence interval of the prediction',
                    'Point and bar: observed median and interquartile range per day, patients of the cohort (days with at least five patients)'],
                   loc='lower center', ncol=1, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.005))
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        savefig(fig, SUP, 'FigureS3_trajectories_by_cohort')
        plt.close(fig)

    # ── Figure 2 ───────────────────────────────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    for ax, (s, src, title) in zip(axes, views):
        a = A[(A['set'] == s) & (A['source'] == src) & (A['method'] == MAIN)].merge(pop[['uid', 'state5']], on='uid')
        right = pd.Series(pd.Categorical(a['state5'], categories=C.STATE5_ORDER, ordered=True)).cat.remove_unused_categories()
        left = pd.Series(pd.Categorical(a['class'].values, categories=sorted(a['class'].unique()), ordered=True))
        alluvial(ax, left, right, short, C.STATE5_LAB, PAL, color_by='left', fs=11)
        ax.set_title(title.replace(', derivation model applied', ''), fontsize=13, loc='left', fontweight='bold')
    fig.text(0.25, 0.01, 'Trajectory class (LGMM)  →  KDIGO 2026 category', ha='center', fontsize=12)
    fig.text(0.75, 0.01, 'Trajectory class (LGMM)  →  KDIGO 2026 category', ha='center', fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    savefig(fig, OUT, 'Figure2_alluvial')
    plt.close(fig)

    # ── Figure S4: Figure 2B for each external cohort ──
    av = A[(A['set'] == 'validation') & (A['source'] == 'frozen') & (A['method'] == MAIN)].merge(pop[['uid', 'state5']], on='uid')
    if 'cohort' not in av:
        av = av.merge(load_key()[['uid', 'cohort']], on='uid', how='left')
    coh_lab = {'MIMIC-IV': 'MIMIC-IV', 'eICU': 'eICU-CRD', 'Amsterdam': 'AmsterdamUMCdb', 'SICdb': 'SICdb'}
    fig, axes = plt.subplots(2, 2, figsize=(15, 13))
    num['ari_kdigo_by_cohort'] = {}
    for ax, (lt, coh) in zip(axes.ravel(), zip('ABCD', COH[1:])):
        a = av[av['cohort'] == coh]
        right = pd.Series(pd.Categorical(a['state5'], categories=C.STATE5_ORDER, ordered=True)).cat.remove_unused_categories()
        left = pd.Series(pd.Categorical(a['class'].values, categories=sorted(a['class'].unique()), ordered=True))
        alluvial(ax, left, right, short, C.STATE5_LAB, PAL, color_by='left', fs=11)
        ari = adjusted_rand_score(a['state5'], a['class'])
        num['ari_kdigo_by_cohort'][coh] = round(float(ari), 3)
        ax.set_title(f'{lt}. {coh_lab.get(coh, coh)} (n = {len(a):,}; ARI {ari:.2f})', fontsize=13, loc='left', fontweight='bold')
    fig.text(0.5, 0.01, 'Trajectory class (LGMM, derivation model applied)  →  KDIGO 2026 category', ha='center', fontsize=12)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    savefig(fig, SUP, 'FigureS4_alluvial_by_cohort')
    plt.close(fig)

    # ── Table S5 (was Table 2) ────────────────────────────────────────────────────────────────────────────────────────────
    blocks, agr = [], {}
    for s, src, _ in views:
        a = A[(A['set'] == s) & (A['source'] == src) & (A['method'] == MAIN)].merge(pop[['uid', 'state5']], on='uid')
        t = pd.crosstab(a['state5'], a['class']).reindex(index=C.STATE5_ORDER, fill_value=0)
        pc = 100 * t.div(t.sum(axis=1).replace(0, np.nan), axis=0)
        cell = t.astype(str) + ' (' + pc.round(1).astype(str) + ')'
        cell.columns = pd.MultiIndex.from_tuples([(SET_LAB[s], short[c]) for c in t.columns])
        cell.insert(0, (SET_LAB[s], 'N'), t.sum(axis=1))
        blocks.append(cell)
        ari = adjusted_rand_score(a['state5'], a['class'])
        nmi = normalized_mutual_info_score(a['state5'], a['class'])
        agr[s] = (ari, nmi)
        num[f'{s}_n'] = int(len(a))
        num[f'{s}_class_n'] = {short[c]: int(v) for c, v in a['class'].value_counts().sort_index().items()}
        num[f'{s}_kdigo_row_pct'] = {C.STATE5_LAB[k]: {short[c]: round(float(pc.loc[k, c]), 1) for c in t.columns}
                                     for k in t.index if t.loc[k].sum()}
        num[f'{s}_class_composition_pct'] = {
            short[c]: {C.STATE5_LAB[k]: round(float(100 * t.loc[k, c] / t[c].sum()), 1) for k in t.index}
            for c in t.columns}
    t2 = pd.concat(blocks, axis=1)
    t2.index = [C.STATE5_LAB[i] for i in t2.index]
    t2.columns = [f'{a} — {b}' for a, b in t2.columns]
    ag = rd(R, 'concordance', 'C2_agreement_summary.csv')
    ag = ag[ag['Comparison'] == f'{C.METHOD_LAB[MAIN]} vs KDIGO 2026']
    for _, r in ag.iterrows():
        num[f"ari_nmi_{'derivation' if r['Population'] == 'Derivation' else 'validation_frozen' if 'applied' in r['Population'] else 'validation_refit'}"] = \
            {'ARI': r['ARI (95 % CI)'], 'NMI': r['NMI (95 % CI)']}
    t2.index.name = 'KDIGO 2026 category — n (% of the category)'
    save(t2, SUP, 'TableS5_kdigo_vs_classes',
         title='Table S5. Distribution of each KDIGO 2026 category across the trajectory classes')
    with open(os.path.join(SUP, 'TableS5_kdigo_vs_classes.md'), 'a', encoding='utf-8') as f:
        f.write('\nAgreement between classes and KDIGO 2026 categories (95 % bootstrap CI):\n\n'
                + md_table(ag[['Population', 'ARI (95 % CI)', 'NMI (95 % CI)']], index=False) + '\n')

    # ── Table 2 ────────────────────────────────────────────────────────────────────────────────────────────
    from scipy import stats
    parts, s7parts = [], []
    S7_ROWS = ('Weight', 'Hypertension', 'Diabetes', 'Chronic kidney disease', 'Coronary artery disease', 'COPD')
    tr = pd.read_pickle(C.TRAJ)[['cohort', 'patient_id', 'dt_d', 'scr_norm']]
    tr['patient_id'] = tr['patient_id'].astype(str)
    tr = tr[tr['dt_d'] >= 0].sort_values('dt_d').groupby(['cohort', 'patient_id'], as_index=False).first()
    tr = tr.merge(pop[['uid', 'cohort', 'patient_id', 'baseline_scr_umol']].astype({'patient_id': str}), on=['cohort', 'patient_id'])
    first_scr = (tr['scr_norm'] * tr['baseline_scr_umol']).set_axis(tr['uid'])
    for s, src, _ in views:
        ch = rd(R, 'phenotype', f'T2_characteristics_{s}_{MAIN}.csv', index_col=0)
        oc = rd(R, 'phenotype', f'T3_outcomes_{s}_{MAIN}.csv', index_col=0)
        oc['P'] = ''
        # first creatinine after surgery (µmol/L), by class
        cl = A[(A['set'] == s) & (A['source'] == src) & (A['method'] == MAIN)][['uid', 'class']]
        g = [first_scr.reindex(cl.loc[cl['class'] == int(c[1:]), 'uid']).dropna() for c in oc.columns if c.startswith('C')]
        fr = {c: f"{x.median():.0f} [{x.quantile(.25):.0f}–{x.quantile(.75):.0f}]" for c, x in zip([c for c in oc.columns if c.startswith('C')], g)}
        pk = stats.kruskal(*g).pvalue
        fr['P'] = '< 0.001' if pk < 0.001 else f'{pk:.3f}'
        ch.loc['First creatinine after surgery, µmol/L, median [IQR]'] = pd.Series(fr)
        num[f'{s}_first_scr_umol'] = {short[int(c[1:])]: v for c, v in fr.items() if c != 'P'}
        # weight and comorbidities go to Table S7; the landmark lengths of stay stay in phenotype/T3
        s7 = ch.loc[[i for i in ch.index if i.startswith(S7_ROWS)]].copy()
        ch = ch.drop(index=s7.index)
        oc = oc.drop(index=[i for i in oc.index if i.startswith('Landmark') and 'stay' in i])
        s7.columns = [f"{SET_LAB[s].split(' (')[0]} — {short[int(c[1:])]}" if c.startswith('C') else
                      f"{SET_LAB[s].split(' (')[0]} — P" for c in s7.columns]
        s7parts.append(s7)
        both = pd.concat([ch, oc])
        both.columns = [f"{SET_LAB[s].split(' (')[0]} — {short[int(c[1:])]}" if c.startswith('C') else
                        f"{SET_LAB[s].split(' (')[0]} — P" for c in both.columns]
        parts.append(both)
        o3 = oc.drop(columns='P')
        num[f'{s}_mortality'] = {short[int(c[1:])]: o3.loc['All patients — In-hospital death, n/N (%; 95% CI)', c]
                                 for c in o3.columns}
        num[f'{s}_mortality_landmark'] = {short[int(c[1:])]: o3.loc[f'Landmark day {C.LANDMARK} — In-hospital death, n/N (%; 95% CI)', c]
                                          for c in o3.columns}
        num[f'{s}_rrt'] = {short[int(c[1:])]: o3.loc['All patients — RRT, n (%)', c] for c in o3.columns}
    t3 = pd.concat(parts, axis=1).fillna('—')
    t3.index.name = 'Characteristic'
    save(t3, OUT, 'Table2_phenotype_outcomes', title='Table 2. Characteristics and outcomes by trajectory class')
    t7 = pd.concat(s7parts, axis=1).fillna('—')
    t7.index.name = 'Characteristic'
    save(t7, SUP, 'TableS7_weight_comorbidities', title='Table S7. Weight and comorbidities by trajectory class')

    # ── Supplement ─────────────────────────────────────────────────────────────────────────────────────────
    # S1 flow
    fl = rd(C.PREP, 'prepared', 'inclusion_funnel.csv')
    man = json.load(open(os.path.join(C.EXCH, 'EXPORT_MANIFEST.json'), encoding='utf-8'))
    key = load_key()
    last = pd.DataFrame({'cohort': key.groupby('cohort').size().index, 'order': 99,
                         'step': f'≥ {C.MIN_MEAS} creatinine values day 0–{C.T_MAX} before RRT (article 2)',
                         'n_after': key.groupby('cohort').size().values})
    fl = pd.concat([fl, last], ignore_index=True)
    fl['cohort'] = pd.Categorical(fl['cohort'], categories=COH, ordered=True)
    fl = fl.sort_values(['cohort', 'order'])
    fl['n_excluded'] = fl['n_excluded'].astype('Int64')
    save(fl[['cohort', 'step', 'n_after', 'n_excluded', 'note']], SUP, 'selection_by_cohort', index=False,
         title='Selection of patients by cohort (audit file behind Figure S1; not a manuscript table)')
    flowchart(fl, SUP, 'FigureS1_flowchart')
    # S1 baseline creatinine: source in the KDIGO 2026 hierarchy, by cohort and set
    bk = load_pop().merge(load_key()[['uid', 'cohort', 'set']], on='uid', suffixes=('_pop', ''))
    src_lab = [('remote', 'Outpatient median, 7–365 days before admission'),
               ('admission', 'Admission value (eGFR ≥ 75)'),
               ('nadir', 'Lowest value of the stay'),
               ('backcalc', 'Back-calculated (eGFR 75)')]
    cols = [(c, bk[bk['cohort'] == c]) for c in COH] + [('Derivation', bk[bk['set'] == 'derivation']),
                                                          ('Validation', bk[bk['set'] == 'validation'])]
    rows = {'N': {c: f'{len(x):,}' for c, x in cols}}
    for k_, lab in src_lab:
        rows[f'{lab}, n (%)'] = {c: f"{int((x['baseline_src'] == k_).sum())} ({100 * (x['baseline_src'] == k_).mean():.1f})"
                                 for c, x in cols}
    def _miqr(v):
        q = pd.to_numeric(v, errors='coerce').dropna().quantile([.25, .5, .75])
        return f"{q[.5]:.0f} [{q[.25]:.0f}–{q[.75]:.0f}]"
    rows['Baseline creatinine, µmol/L, median [IQR]'] = {c: _miqr(x['baseline_scr_umol']) for c, x in cols}
    tb = pd.DataFrame(rows).T
    tb.index.name = 'Baseline'
    save(tb, SUP, 'TableS1_baseline_source',
         title='Table S1. Source of the baseline creatinine in the KDIGO 2026 hierarchy, by cohort')
    # S2 model selection
    ms = rd(R, 'selection', 'model_selection.csv')
    ms = ms[['set', 'method', 'K', 'conv', 'loglik', 'npm', 'BIC', 'entropy', 'pct_min', 'appa_min', 'class_n', 'eligible', 'selected']]
    ms['method'] = ms['method'].map(C.METHOD_LAB)
    save(ms, SUP, 'model_selection', index=False,
         title='Model selection (audit file behind Figure S2; not a manuscript table). Model fit for 1 to 6 classes (eligible: smallest class ≥ 5 % and APPA ≥ 0.70 in every class; selected: lowest BIC among eligible K)')
    for ext in ('png', 'pdf'):
        shutil.copy(os.path.join(R, 'selection', f'FS1_model_selection.{ext}'), os.path.join(SUP, f'FigureS2_model_selection.{ext}'))
    # S3 class descriptors
    d3 = desc[(desc['method'] == MAIN) & (desc['source'].isin(['own', 'frozen']))].copy()
    d3['class'] = d3['class'].map(short)
    d3 = d3[['set', 'class', 'n', 'pct', 'appa', 'ratio_d0', 'peak', 'peak_day', 'ratio_d2', 'ratio_d7', 'ratio_d10', 'recovery_fraction']]
    save(d3, SUP, 'TableS2_class_shape_quality', index=False,
         title=f'Table S2. Shape of the {C.METHOD_LAB[MAIN]} classes (predicted curve, ratio to baseline) and mean posterior probability (APPA)')
    # S4 by cohort
    bc = rd(R, 'validation', 'V1b_frozen_model_by_cohort.csv')
    bc = bc[bc['Method'] == C.METHOD_LAB[MAIN]].drop(columns='Method').dropna(axis=1, how='all')
    bc = bc.set_index('cohort').loc[[c for c in COH if c in set(bc['cohort'])]].reset_index()
    bc.columns = [short.get(int(c[1:].split(',')[0]), c) + ', n (%)' if c.startswith('C') else c for c in bc.columns]
    save(bc, SUP, 'TableS4_classes_by_cohort', index=False,
         title=f'Table S4. {C.METHOD_LAB[MAIN]} classes by cohort (derivation model applied to every cohort)')
    # S5 independent re-run
    v2 = rd(R, 'validation', 'V2_rerun_summary.csv')
    v2b = rd(R, 'validation', 'V2b_rerun_matched_curves.csv')
    save(v2, SUP, 'TableS3_stability', index=False,
         title='Table S3. Stability of the classification: independent re-run in the validation set and bootstrap of the derivation patients')
    with open(os.path.join(SUP, 'TableS3_stability.md'), 'a', encoding='utf-8') as f:
        f.write('\nMatching of the re-fitted classes to the derivation classes:\n\n' + md_table(v2b, index=False) + '\n')
    i1p = os.path.join(R, 'internal', 'I1_bootstrap_summary.csv')   # internal validation (s9), if run
    if os.path.exists(i1p):
        i1, i2 = pd.read_csv(i1p), pd.read_csv(os.path.join(R, 'internal', 'I2_class_stability.csv'))
        with open(os.path.join(SUP, 'TableS3_stability.md'), 'a', encoding='utf-8') as f:
            f.write('\nInternal validation, bootstrap of the derivation patients (model re-fitted in each sample, '
                    'original patients re-classified):\n\n' + md_table(i1, index=False) + '\n\n'
                    + 'Stability of each class (Jaccard similarity with the matched bootstrap class):\n\n'
                    + md_table(i2, index=False) + '\n')
        num['internal_bootstrap'] = {'summary': i1.set_index(i1.columns[0])['Value'].to_dict(),
                                     'jaccard_mean': i2.set_index('Class')['Jaccard, mean'].to_dict()}
    rr = v2[v2['Method'] == C.METHOD_LAB[MAIN]].iloc[0]
    num['rerun_main'] = {'K_validation': int(rr['K, validation re-run']), 'ARI_frozen_vs_refit': float(rr['Frozen vs re-fitted partition, ARI'])}
    # S6 per-class KDIGO composition (other reading of Table S5)
    comp = pd.DataFrame(num['derivation_class_composition_pct']).T
    compv = pd.DataFrame(num['validation_class_composition_pct']).T
    comp.index = [f'Derivation — {i}' for i in comp.index]
    compv.index = [f'Validation — {i}' for i in compv.index]
    save(pd.concat([comp, compv]), SUP, 'TableS6_class_composition',
         title='Table S6. KDIGO 2026 composition of each trajectory class, % of the class')

    sel_main = ms[(ms['method'] == C.METHOD_LAB[MAIN]) & (ms['selected'])]
    num['fit_main'] = {r['set']: {'entropy': r['entropy'], 'appa_min': r['appa_min'], 'pct_min': r['pct_min']}
                       for _, r in sel_main.iterrows()}
    num['n_population'] = man['n_population']
    num['n_included'] = man['n_included']
    num['n_obs'] = man['n_obs']
    num['n_excluded'] = man['n_excluded']
    with open(os.path.join(OUT, 'numbers.json'), 'w', encoding='utf-8') as f:
        json.dump(num, f, indent=2, ensure_ascii=False)

    idx = [f"# Article 2 — manuscript items\n\nMain analysis: {C.METHOD_LAB[MAIN]}, K = {K} (lowest BIC among eligible K). "
           f"Classes: " + '; '.join(names[c] for c in sorted(names)) + '.\n',
           '| Item | File | Draft legend |', '|---|---|---|',
           '| Table 1 | Table1_population | Characteristics of the derivation and validation populations. |',
           f'| Figure 1 | Figure1_trajectories | Creatinine trajectory classes ({C.METHOD_LAB[MAIN]}, {K} classes). A, derivation: predicted geometric mean ratio to baseline with 95 % CI (lines) and observed median and interquartile range per day (points, days with ≥ 5 patients). B, validation: observed values of the external patients classified by the derivation model (points) and derivation curves (dashed). |',
           '| Figure 2 | Figure2_alluvial | Correspondence between trajectory classes (left) and KDIGO 2026 categories (right). |',
           '| Table S5 | supplement/TableS5_kdigo_vs_classes | Distribution of each KDIGO 2026 category across the trajectory classes; adjusted Rand index and normalised mutual information. |',
           '| Table 2 | Table2_phenotype_outcomes | Baseline characteristics and outcomes by trajectory class (landmark: alive and in hospital at day 6.5). |',
           '| Figure S1 | supplement/FigureS1_flowchart | Flow chart of patient selection by cohort. |',
           '| Table S1 | supplement/TableS1_baseline_source | Source of the baseline creatinine by cohort. |',
           '| Figure S2 | supplement/FigureS2_model_selection | Choice of the number of classes. |',
           '| Table S2 | supplement/TableS2_class_shape_quality | Shape descriptors and classification quality. |',
           '| Table S3 | supplement/TableS3_stability | Independent re-run in the validation set and bootstrap. |',
           '| Table S4 | supplement/TableS4_classes_by_cohort | Classes by cohort. |',
           '| Table S6 | supplement/TableS6_class_composition | KDIGO composition of each class. |',
           '| Table S7 | supplement/TableS7_weight_comorbidities | Weight and comorbidities by trajectory class. |']
    with open(os.path.join(OUT, 'MANUSCRIPT_ITEMS.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(idx) + '\n')
    print(f"manuscript items written to {OUT}; classes: " + '; '.join(names[c] for c in sorted(names)))


if __name__ == '__main__':
    main()
