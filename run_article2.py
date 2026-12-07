#!/usr/bin/env python3
"""
run_article2.py — single entry point of the article 2 pipeline.

  python3 run_article2.py prepare    1. raw databases -> population, KDIGO 2026 categories, trajectories
                                        (preparation/run_all.py, then the tests of the definitions engine)
  python3 run_article2.py export     2. freeze the analysis set                                  -> exchange/
  Rscript r/fit_models.R             3. fit the latent-class models (on the Mac, hours)          -> exchange/r_out/
  Rscript r/bootstrap_internal.R     3b. internal validation: bootstrap re-fits (hours)           -> exchange/r_out/bootstrap/
  python3 run_article2.py analysis   4. K selection, classes, validation, concordance, phenotype -> results/
  python3 run_article2.py tests      unit tests (article 2 steps and definitions engine)

The pipeline is self-contained: it needs the raw databases and nothing from any other pipeline folder.
"""
import json
import os
import subprocess
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'steps'))
import config as C  # noqa: E402

ANALYSIS = ['s2_select_k', 's3_classes', 's4_validation', 's5_concordance', 's6_phenotype']


def run(step):
    print(f"\n──── {step} " + '─' * (60 - len(step)))
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'steps', step + '.py')])
    if r.returncode != 0:
        sys.exit(f"{step} failed")


def read(folder, name):
    p = os.path.join(C.RES, folder, name + '.md')
    return open(p, encoding='utf-8').read() if os.path.exists(p) else '_not produced_\n'


def report():
    """Everything below is read from the output files; no number is typed by hand."""
    man = json.load(open(os.path.join(C.EXCH, 'EXPORT_MANIFEST.json'), encoding='utf-8'))
    sel = json.load(open(os.path.join(C.RES, 'selection', 'selected_k.json'), encoding='utf-8'))
    kind = ('Main analysis: number of classes = lowest BIC among eligible K. Manuscript items: manuscript/.'
            if C.K_MODE == 'bic' else
            'SUPPLEMENTARY analysis: number of classes = elbow of the BIC curve. The main analysis is in ../ARTICLE2_REPORT.md.')
    L = [f"# Article 2 — results report\n\n**{kind}**\n\nGenerated {datetime.now():%Y-%m-%d %H:%M} by `run_article2.py analysis`. "
         f"Export of {man['created']}.\n",
         "## 1. Analysis set\n",
         f"- Population: {man['n_population']} patients; included in the models: "
         f"{man['n_included']['derivation']} derivation, {man['n_included']['validation']} validation "
         f"({man['n_obs']['derivation']} and {man['n_obs']['validation']} creatinine values).",
         f"- Not included (fewer than {man['min_meas']} creatinine values before RRT): {man['n_excluded']}, "
         f"of whom {man['excluded_with_rrt']} with RRT.",
         f"- Knots of the time spline (days): {man['knots']['internal1']} and {man['knots']['internal2']}.\n",
         "## 2. Number of classes\n"]
    for k, r in sel.items():
        s, m = k.split('|')
        L.append(f"- {s}, {C.METHOD_LAB[m]}: **K = {r['K_selected']}** (elbow K = {r['K_elbow']}; lowest BIC among "
                 f"eligible K = {r['K_min_bic_eligible']}; eligible K: {r['eligible']}). {r['note']}.")
    L += ['', read('selection', 'model_selection'), '![](selection/FS1_model_selection.png)\n',
          "## 3. Classes (ordered and named from the shape of the mean curve)\n", read('classes', 'class_descriptors'),
          "Patients whose class could not be computed (posterior probability not computable):\n", read('classes', 'unclassified'),
          '![](classes/F1_mean_trajectories.png)\n',
          "## 4. Validation\n", "### Derivation model applied to the validation patients\n",
          read('validation', 'V1_frozen_model_classes'), read('validation', 'V1b_frozen_model_by_cohort'),
          '![](validation/F2_observed_trajectories.png)\n', "### Independent re-run on the validation set\n",
          read('validation', 'V2_rerun_summary'), read('validation', 'V2b_rerun_matched_curves'),
          "## 5. Concordance with KDIGO 2026 and between methods\n", read('concordance', 'C2_agreement_summary'),
          "### Share of each KDIGO category found in its main class\n", read('concordance', 'C2b_category_recovery'),
          "### Cross-tables\n", read('concordance', 'C1_crosstabs'), '![](concordance/F3_alluvial_kdigo_classes.png)\n',
          "## 6. Table 1 — population\n", read('phenotype', 'T1_population'),
          "## 7. Phenotype of the classes\n"]
    for s in ['derivation', 'validation']:
        for m in C.METHODS:
            if os.path.exists(os.path.join(C.RES, 'phenotype', f'T2_characteristics_{s}_{m}.md')):
                L += [f"### {s.capitalize()} — {C.METHOD_LAB[m]}\n", read('phenotype', f'class_legend_{s}_{m}'),
                      read('phenotype', f'T2_characteristics_{s}_{m}'), read('phenotype', f'T3_outcomes_{s}_{m}')]
    with open(os.path.join(C.RES, 'ARTICLE2_REPORT.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\nreport:', os.path.join(C.RES, 'ARTICLE2_REPORT.md'))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'prepare':
        prep = os.path.join(ROOT, 'preparation')
        for label, c in [('cohorts', [sys.executable, 'run_all.py'] + sys.argv[2:]),
                         ('tests of the definitions engine', [sys.executable, '-m', 'pytest', '-q', 'tests'])]:
            print(f"\n──── prepare: {label} " + '─' * 30, flush=True)
            if subprocess.run(c, cwd=prep).returncode != 0:
                sys.exit(f"prepare failed ({label})")
        if not os.path.exists(C.POP):
            sys.exit("preparation/prepared/pop_all.pkl was not produced")
        print("\nNext:  python3 run_article2.py export")
    elif cmd == 'export':
        if not os.path.exists(C.POP):
            sys.exit("preparation/prepared/pop_all.pkl not found: run  python3 run_article2.py prepare  first")
        run('s1_export')
        print("\nNext, in the Terminal of the Mac:  Rscript r/fit_models.R   (see RUN_GUIDE.md)")
    elif cmd == 'analysis':
        if not os.path.exists(os.path.join(C.R_OUT, 'model_selection.csv')):
            sys.exit("exchange/r_out/model_selection.csv not found: run  Rscript r/fit_models.R  first")
        man = json.load(open(os.path.join(C.EXCH, 'EXPORT_MANIFEST.json'), encoding='utf-8'))
        sys.path.insert(0, os.path.join(ROOT, 'steps'))
        from common import md5
        for name, h in man['inputs_md5'].items():
            if md5(os.path.join(C.PREP, 'prepared', name)) != h:
                sys.exit(f"preparation/prepared/{name} changed since the export: the fitted models no longer "
                         f"match the population. Re-run export and the R fits (after emptying exchange/r_out).")
        for mode in ('bic',):       # main analysis only (elbow solution removed from the article, 27 Nov 2026)
            os.environ['A2_KMODE'] = mode
            C.K_MODE = mode
            C.RES = C.RES_MAIN if mode == 'bic' else C.RES_ELBOW
            print(f"\n==== analysis: {'main (K = lowest BIC among eligible K)' if mode == 'bic' else 'supplementary (K = elbow of the BIC curve)'}")
            for s in ANALYSIS:
                run(s)
            report()
        os.environ['A2_KMODE'] = 'bic'
        # internal validation (bootstrap of the derivation patients): needs  Rscript r/bootstrap_internal.R  (hours);
        # skipped with a message when the bootstrap folder is absent
        run('s9_internal')
        run('s7_manuscript')
        run('s10_further')   # Table 3 and Figure 3: KDIGO boundaries one at a time, ARI ceiling, peak by duration
        # early classification (day 0-3): the derivation model applied to the first days only (seconds, no new fit)
        # disabled since 1 Dec 2026 (C.EARLY = False): not part of the article any more
        import shutil
        sel = json.load(open(os.path.join(C.RES_MAIN, 'selection', 'selected_k.json'), encoding='utf-8'))
        k = sel[f'derivation|{C.MAIN_METHOD}']['K_selected']
        rs = shutil.which('Rscript')
        if not C.EARLY:
            print('early classification (day 0-3) disabled (config.EARLY = False)')
        elif rs:
            print("\n──── predict_early.R " + '─' * 40)
            if subprocess.run([rs, os.path.join(ROOT, 'r', 'predict_early.R'), C.MAIN_METHOD, str(k)],
                              env={**os.environ, 'A2_ROOT': ROOT}).returncode != 0:
                sys.exit('predict_early.R failed')
            run('s8_early')
        else:
            print('Rscript not found: early classification (s8) skipped')
    elif cmd == 'tests':
        a = subprocess.run([sys.executable, '-m', 'pytest', '-q', os.path.join(ROOT, 'tests')]).returncode
        b = subprocess.run([sys.executable, '-m', 'pytest', '-q', 'tests'], cwd=os.path.join(ROOT, 'preparation')).returncode
        sys.exit(a or b)
    else:
        print(__doc__)


if __name__ == '__main__':
    main()
