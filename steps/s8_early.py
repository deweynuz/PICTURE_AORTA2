#!/usr/bin/env python3
"""
s8_early.py — can the 10-day renal trajectory be anticipated from the creatinine of days 0-3?

Early class  : the derivation model of the main analysis applied to the values of day 0 to EARLY_DAY only
               (r/predict_early.R; no new fit).
Final class  : the class of the main analysis, from all values day 0-10.5 (derivation: own model; validation:
               derivation model applied).
Comparator   : the KDIGO 2026 creatinine stage reached by EARLY_DAY, from the same values (C0 no criterion; C1
               criterion met; C2 >= 2 x baseline; C3 >= 3 x baseline, >= 353.6 umol/L with a rise, or RRT started).

Reported for all patients and for those with at least one value after EARLY_DAY (for the others the early and
full data are the same values). Output: results/early/ and results/manuscript/Table3_early_classification,
supplement/TableS8_kdigo_stage_day3.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, cohen_kappa_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import C, load_curves, load_pop, load_traj, md_table, out_dir, save  # noqa: E402
from s3_classes import order_classes  # noqa: E402

EARLY_DAY = float(os.environ.get('A2_EARLY_DAY', '3'))
NAMES = None


def kdigo_stage_by(traj, pop, day):
    """KDIGO 2026 creatinine stage reached by `day` (same rules as the definitions engine, creatinine only)."""
    t = traj[traj['dt_d'] <= day].merge(pop[['uid', 'baseline_scr_umol']], on='uid').sort_values(['uid', 'dt_d'])
    t['umol'] = t['scr_norm'] * t['baseline_scr_umol']
    st = {}
    for uid, d in t.groupby('uid'):
        tt, r, u = d['dt_d'].values, d['scr_norm'].values, d['umol'].values
        rise = np.zeros(len(d), bool)
        for i in range(len(d)):
            prev = (tt < tt[i]) & (tt >= tt[i] - 2.0)
            rise[i] = prev.any() and (u[i] - u[prev].min() >= 26.5)
        crit = (r >= 1.5) | rise
        s = 0
        if crit.any():
            s = 1
            if (r >= 2.0).any():
                s = 2
            if (r >= 3.0).any() or ((u >= 353.6) & rise).any():
                s = 3
        st[uid] = s
    out = pd.Series(st, name='stage_d3')
    rrt = pop.set_index('uid')['rrt_start_d_eff']
    out[rrt.reindex(out.index).le(day).fillna(False).values] = 3     # RRT started by `day` = C3
    return out


def summary(df, a, b):
    ok = (df[a] == df[b])
    return {'Patients': len(df), 'Same class, n (%)': f"{int(ok.sum())} ({100 * ok.mean():.1f})",
            "Cohen's kappa": f"{cohen_kappa_score(df[a], df[b]):.2f}", 'ARI': f"{adjusted_rand_score(df[a], df[b]):.2f}"}


def main():
    sel = json.load(open(os.path.join(C.RES, 'selection', 'selected_k.json'), encoding='utf-8'))
    m = C.MAIN_METHOD
    k = sel[f'derivation|{m}']['K_selected']
    f = os.path.join(C.R_OUT, f'early_{m}_K{k}_D{EARLY_DAY:g}.csv')
    if not os.path.exists(f):
        sys.exit(f"{f} not found: run  Rscript r/predict_early.R {m} {k}  first")
    od = order_classes(load_curves('derivation', m, k))
    remap = dict(zip(od['class_r'], od['class']))
    early = pd.read_csv(f)
    early = early[early['class'].notna()].copy()
    early['early'] = early['class'].astype(int).map(remap)
    lab = C.CLASS_LABELS.get((m, k), {c: f'C{c}' for c in od['class']})
    A = pd.read_csv(os.path.join(C.RES, 'classes', 'assignments.csv'))
    A = A[(A['method'] == m) & (((A['set'] == 'derivation') & (A['source'] == 'own')) |
                                ((A['set'] == 'validation') & (A['source'] == 'frozen')))]
    d = early[['uid', 'set', 'n_early', 'early']].merge(A[['uid', 'class']].rename(columns={'class': 'final'}), on='uid')
    traj, pop = load_traj(), load_pop()
    last = traj.groupby('uid')['dt_d'].max()
    d['after'] = d['uid'].map(last) > EARLY_DAY
    st = kdigo_stage_by(traj, pop, EARLY_DAY)
    d['stage_d3'] = d['uid'].map(st).fillna(0).astype(int)
    o = out_dir('early')
    d.to_csv(os.path.join(o, 'early_vs_final.csv'), index=False)

    rows, num, blocks = [], {'early_day': EARLY_DAY}, []
    for s in C.SETS:
        for sub in ['all patients', f'with values after day {EARLY_DAY:g}']:
            x = d[d['set'] == s] if sub == 'all patients' else d[(d['set'] == s) & d['after']]
            r = {'Set': s.capitalize(), 'Population': sub, **summary(x, 'final', 'early')}
            rows.append(r)
            num[f'{s}_{"all" if sub == "all patients" else "after"}'] = r
        # confusion among patients followed beyond the early window
        x = d[(d['set'] == s) & d['after']]
        t = pd.crosstab(x['final'], x['early']).reindex(index=sorted(lab), columns=sorted(lab), fill_value=0)
        rec = 100 * np.diag(t.values) / t.sum(axis=1).replace(0, np.nan).values
        ppv = 100 * np.diag(t.values) / t.sum(axis=0).replace(0, np.nan).values
        cell = t.astype(str)
        cell.columns = [f'Early: {lab[c]}' for c in t.columns]
        cell.insert(0, 'N', t.sum(axis=1).values)
        cell['Correctly anticipated, %'] = np.round(rec, 1)
        cell.index = [f'{s.capitalize()} — final: {lab[c]}' for c in t.index]
        ppvrow = pd.DataFrame([[''] + [f'PPV {v:.1f} %' for v in ppv] + ['']], columns=cell.columns,
                              index=[f'{s.capitalize()} — share of early class confirmed'])
        blocks.append(pd.concat([cell, ppvrow]))
        num[f'{s}_recall_pct'] = {lab[c]: round(float(v), 1) for c, v in zip(t.index, rec)}
        num[f'{s}_ppv_pct'] = {lab[c]: round(float(v), 1) for c, v in zip(t.columns, ppv)}
        # comparator: KDIGO stage by day 3
        ts = pd.crosstab(x['stage_d3'], x['final']).reindex(index=[0, 1, 2, 3], columns=sorted(lab), fill_value=0)
        tsp = (100 * ts.div(ts.sum(axis=1).replace(0, np.nan), axis=0)).round(1)
        tsc = ts.astype(str) + ' (' + tsp.astype(str) + ')'
        tsc.columns = [f'Final: {lab[c]}' for c in ts.columns]
        tsc.insert(0, 'N', ts.sum(axis=1).values)
        tsc.index = [f'{s.capitalize()} — KDIGO stage C{i} by day {EARLY_DAY:g}' for i in ts.index]
        blocks_s = tsc
        save(blocks_s, 'early', f'kdigo_stage_d3_vs_final_{s}')
        num[f'{s}_stage_agreement'] = summary(x.assign(st=x['stage_d3']), 'final', 'st')['ARI']
        sev = max(lab)
        num[f'{s}_severe'] = {'early_class_sens': round(float(100 * ((x['early'] == sev) & (x['final'] == sev)).sum() / max(1, (x['final'] == sev).sum())), 1),
                              'early_class_ppv': round(float(100 * ((x['early'] == sev) & (x['final'] == sev)).sum() / max(1, (x['early'] == sev).sum())), 1),
                              'stage3_sens': round(float(100 * ((x['stage_d3'] == 3) & (x['final'] == sev)).sum() / max(1, (x['final'] == sev).sum())), 1),
                              'stage3_ppv': round(float(100 * ((x['stage_d3'] == 3) & (x['final'] == sev)).sum() / max(1, (x['stage_d3'] == 3).sum())), 1)}
    summ = pd.DataFrame(rows)
    save(summ, 'early', 'agreement_early_vs_final', index=False)
    conf = pd.concat(blocks)
    conf.index.name = 'Final class (day 0–10.5) — n'
    save(conf, 'early', 'confusion_early_vs_final')
    # manuscript items
    man, sup = C.MANUSCRIPT, os.path.join(C.MANUSCRIPT, 'supplement')
    os.makedirs(sup, exist_ok=True)
    with open(os.path.join(man, 'Table3_early_classification.md'), 'w', encoding='utf-8') as fh:
        fh.write(f'**Table 3. Trajectory class anticipated from the creatinine of day 0 to {EARLY_DAY:g} '
                 f'(derivation model applied to these values only) against the class from day 0 to 10.5**\n\n'
                 + md_table(summ, index=False) + '\n\nPatients with at least one value after day '
                 f'{EARLY_DAY:g}, n:\n\n' + md_table(conf) + '\n')
    summ.to_csv(os.path.join(man, 'Table3_early_classification.csv'), index=False)
    conf.to_csv(os.path.join(man, 'Table3b_early_confusion.csv'))
    s10 = pd.concat([pd.read_csv(os.path.join(C.RES, 'early', f'kdigo_stage_d3_vs_final_{s}.csv'), index_col=0) for s in C.SETS])
    s10.index.name = f'KDIGO 2026 creatinine stage reached by day {EARLY_DAY:g} — n (% of the stage)'
    with open(os.path.join(sup, 'TableS8_kdigo_stage_day3.md'), 'w', encoding='utf-8') as fh:
        fh.write(f'**Table S8. KDIGO 2026 creatinine stage reached by day {EARLY_DAY:g} and final trajectory class** '
                 f'(patients with at least one value after day {EARLY_DAY:g})\n\n' + md_table(s10) + '\n')
    s10.to_csv(os.path.join(sup, 'TableS8_kdigo_stage_day3.csv'))
    with open(os.path.join(man, 'numbers_early.json'), 'w', encoding='utf-8') as fh:
        json.dump(num, fh, indent=2, ensure_ascii=False)
    print(summ.to_string(index=False))
    print(json.dumps({k_: v for k_, v in num.items() if 'severe' in k_ or 'recall' in k_ or 'ppv' in k_ or 'stage_agreement' in k_}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
