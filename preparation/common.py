#!/usr/bin/env python3
"""
common.py — SINGLE SOURCE OF TRUTH for every clinical definition in the
6-cohort PICTURE AORTA pipeline. Each cohort step imports these functions
instead of re-implementing them, so a definition change happens in ONE place
and every cohort recomputes consistently.

Contents
  • Unit helpers (mg/dL <-> µmol/L)
  • CKD-EPI 2021 (race-free) eGFR + baseline-creatinine back-calculation
  • KDIGO AKI staging (serum-creatinine criterion, D0-D7)
  • AKD (KDIGO 2017) and the 3-level clinical category
  • FunnelLogger — records every inclusion/exclusion step to JSON so the
    flowchart / inclusion tables are computed, never hand-typed
  • stream_filter_gzip — fast (isal) single-pass filter of huge .csv.gz lab
    files, with a small cached output so re-runs are instant

Internal computation always uses serum creatinine in µmol/L. Each cohort step
converts its raw units (usually mg/dL for US databases) at ingestion.
"""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # for `definitions`

# ── Constants (identical across all cohorts) ────────────────────────────────
UMOL_PER_MGDL   = 88.42
EGFR_CUTOFF     = 75.0     # eGFR < 75 with no known CKD -> probable AKI on arrival
EGFR_ASSUMED    = 75.0     # target eGFR for back-calculation

# ICD codes defining acute aortic pathology (aneurysm / dissection)
AORTIC_ICD10_PREFIX = "I71"
AORTIC_ICD9_PREFIX  = "441"


def mgdl_to_umol(x):
    return x * UMOL_PER_MGDL


def umol_to_mgdl(x):
    return x / UMOL_PER_MGDL


# ── CKD-EPI 2021 (race-free) + back-calculation ───────────────────────────────
# Moved to definitions/baseline.py on 2026-11-05 (every definition lives in definitions/);
# re-exported here so that the steps keep importing them from common.
from definitions.baseline import (ckdepi_2021, ckdepi_inverse,  # noqa: E402,F401
                                  kdigo2026_baseline, select_baseline,
                                  EGFR_CUTOFF as _EGFR_CUTOFF, EGFR_ASSUMED as _EGFR_ASSUMED)
assert _EGFR_CUTOFF == EGFR_CUTOFF and _EGFR_ASSUMED == EGFR_ASSUMED


# ── Shared downstream finalisation (used by all 5 external cohorts) ───────────
# Given a per-patient table with a baseline creatinine + a long D0-D10 sCr
# trajectory, compute KDIGO staging, AKD, NNR, clinical category, MAKE and
# assemble the standardised `pop` table with the exact same columns/semantics
# as the PICTURE AORTA derivation cohort. This is the single place the shared
# clinical logic lives, so the 5 external cohorts never re-implement it.
STANDARD_POP_COLUMNS = [
    'patient_id', 'cohort', 'age_num', 'female', 'weight_kg',
    'emergency', 'dissection', 'cpb', 'cpb_hours',
    'baseline_scr', 'baseline_src',
    'aki', 'max_scr_norm',
    'rrt', 'vasopressor', 'ventilation',
    'mort_inhospital', 'los_hospital', 'los_icu',
    'ckd',
]


def clean_scr(cr: pd.DataFrame, id_col='patient_id', time_col='dt_d', value_col='scr_umol') -> pd.DataFrame:
    """pipeline_article1 hygiene of a long creatinine table: drop NaN, keep 10–2 000 µmol/L,
    average values sharing the same (patient, timestamp)."""
    c = cr.dropna(subset=[value_col, time_col])
    c = c[c[value_col].between(10, 2000)]
    keep = [k for k in c.columns if k not in (value_col,)]
    agg = {value_col: 'mean'}
    for k in keep:
        if k not in (id_col, time_col):
            agg[k] = 'first'
    return c.groupby([id_col, time_col], as_index=False).agg(agg)


def first_in(cr: pd.DataFrame, lo, hi, id_col='patient_id', t_col='dt_d', v_col='scr_umol',
             lo_inclusive=True, hi_inclusive=False):
    """First value per patient with lo <= t < hi (lo/hi scalars or per-row Series)."""
    lo_ok = (cr[t_col] >= lo) if lo_inclusive else (cr[t_col] > lo)
    hi_ok = (cr[t_col] <= hi) if hi_inclusive else (cr[t_col] < hi)
    return cr[lo_ok & hi_ok].sort_values(t_col).groupby(id_col)[v_col].first()


def median_in(cr: pd.DataFrame, lo, hi, id_col='patient_id', t_col='dt_d', v_col='scr_umol'):
    return cr[(cr[t_col] >= lo) & (cr[t_col] <= hi)].groupby(id_col)[v_col].median()


TRAJ_MAX_D = 10.5   # trajectory kept up to the end of the AKD evaluation window


def apply_definitions(pat: pd.DataFrame, traj: pd.DataFrame, cohort_label: str, cfg=None):
    """pipeline_article1: renal classification by the definitions engine (single source of
    truth, definitions/). Adds `aki`, `max_scr_norm`, the KDIGO 2026 columns
    (state5, axes, episodes, RRT) and eval_available / event_source.
    pat  : patient_id, baseline_scr_umol, rrt [, rrt_start_d, death_d, discharge_d,
           mort_inhospital, los_hospital, los_icu]
    traj : patient_id, dt_d, scr_umol [, pod]  (already cleaned, dt_d from t0)"""
    from definitions.config import DefinitionConfig
    from definitions.engine import classify_all
    cfg = cfg or DefinitionConfig.main()

    pat = pat.copy()
    pat['patient_id'] = pat['patient_id'].astype(str)
    bl = pat.set_index('patient_id')['baseline_scr_umol']
    t = traj.copy()
    t['patient_id'] = t['patient_id'].astype(str)
    t = t[t['patient_id'].isin(bl.index) & t['dt_d'].between(0, TRAJ_MAX_D)]
    t['baseline_scr'] = t['patient_id'].map(bl)
    t = t[t['baseline_scr'].notna() & (t['baseline_scr'] > 0)]
    t['scr_norm'] = t['scr_umol'] / t['baseline_scr']
    t['cohort'] = cohort_label
    if 'pod' not in t:
        t['pod'] = np.nan

    pop_in = pat.copy()
    pop_in['cohort'] = cohort_label
    for c in ('mort_inhospital', 'los_hospital', 'los_icu', 'death_d', 'discharge_d', 'rrt_start_d'):
        if c not in pop_in:
            pop_in[c] = np.nan
    res = classify_all(t, pop_in, cfg).set_index('patient_id')

    m = lambda col: pat['patient_id'].map(res[col])
    pat['aki'] = m('aki_any').astype(int)
    pat['eval_available'] = m('eval_available')
    pat['event_source'] = m('event_source')
    pat['rrt_timing_known'] = m('rrt_timing_known')
    pat['eval_source'] = m('eval_source')
    pat['last_known_d'] = m('last_known_d')
    pat['resolution'] = m('resolution')
    pat['aki_duration_h'] = m('aki_duration_h')
    pat['aki_course'] = m('aki_course')
    pat['aki_duration_censored'] = m('aki_duration_censored')
    for c in ARTICLE1_POP_COLUMNS:                      # article 1 v2 (state5, axes, épisodes, EER)
        pat[c] = m(c)
    pat['rrt_start_d_eff'] = m('rrt_start_d')           # début d'EER effectif (enregistré ou sCr max)

    pat['max_scr_norm'] = pat['patient_id'].map(t.groupby('patient_id')['scr_norm'].max())

    keep = ['patient_id', 'dt_d', 'scr_umol', 'scr_norm', 'pod'] + (['source'] if 'source' in t else [])
    traj_out = t[keep].sort_values(['patient_id', 'dt_d']).reset_index(drop=True)
    traj_out['cohort'] = cohort_label
    # créatinines censurées par l'EER (à partir de la date enregistrée ; strictement après la sCr
    # maximale quand l'EER n'est pas datée) : exclues des définitions
    start = traj_out['patient_id'].map(pat.set_index('patient_id')['rrt_start_d_eff'])
    src = traj_out['patient_id'].map(pat.set_index('patient_id')['rrt_start_src'])
    traj_out['rrt_censored'] = np.where(src == 'recorded', traj_out['dt_d'] >= start,
                                        np.where(src == 'max_scr', traj_out['dt_d'] > start, False))
    return pat, traj_out


ARTICLE1_POP_COLUMNS = ['scenario', 'state5', 'state_detail', 'onset_type', 'onset_d', 'first_criterion',
                        'aki_duration_observed_h', 'censor_reason', 'n_episodes', 'recurrent_aki',
                        'resolution_d', 'time_to_resolution_h', 'resolution_censored', 'unresolved_reason',
                        'transient_unresolved', 'stage_c_max', 'stage_c_max_d7', 'rrt_start_src',
                        'scr_censored_n', 'early_death', 'incl_followup_48h']


V2_EXTRA_COLUMNS = ['eval_available', 'eval_source', 'last_known_d', 'resolution',
                    'aki_duration_h', 'aki_course', 'aki_duration_censored',
                    'event_source', 't0_src', 'death_d', 'discharge_d', 'rrt_start_d', 'rrt_timing_known',
                    'bl_remote', 'bl_admission', 'adm_egfr', 'bl_nadir', 'bl_backcalc',
                    'aki_suspected_at_admission', 'rrt_start_d_eff'] + ARTICLE1_POP_COLUMNS


def finalize_cohort(pat: pd.DataFrame, traj: pd.DataFrame, cohort_label: str, cfg=None):
    """pipeline_article1 shared finalisation for the 5 external cohorts: classification by
    the definitions engine (apply_definitions) + standardised `pop` table.
    pat  : one row per patient — patient_id, age_num, female, baseline_scr_umol, rrt,
           and optionally weight_kg, emergency, dissection, cpb, cpb_hours,
           ventilation, vasopressor, mort_inhospital, los_hospital, los_icu, ckd,
           baseline_src, t0_src, death_d, discharge_d, rrt_start_d
    traj : cleaned long trajectory — patient_id, dt_d (days from t0), scr_umol [, pod]
    Returns (pop, traj_out)."""
    pat, traj_out = apply_definitions(pat, traj, cohort_label, cfg)

    def col(name, default=np.nan):
        return pat[name] if name in pat.columns else pd.Series(default, index=pat.index)

    pop = pd.DataFrame({'patient_id': pat['patient_id'].values})
    pop['cohort'] = cohort_label
    for c in ['age_num', 'female', 'weight_kg', 'emergency', 'dissection', 'cpb', 'cpb_hours']:
        pop[c] = col(c).values
    pop['baseline_scr'] = (pat['baseline_scr_umol'] / UMOL_PER_MGDL).round(3).values
    pop['baseline_scr_umol'] = pat['baseline_scr_umol'].values
    pop['baseline_src'] = col('baseline_src', 'measured').values
    for c in ['aki', 'max_scr_norm']:
        pop[c] = pat[c].values
    pop['rrt'] = col('rrt', 0).values
    for c in ['vasopressor', 'ventilation', 'mort_inhospital']:
        pop[c] = col(c).values
    pop['los_hospital'] = col('los_hospital').values
    pop['los_icu'] = col('los_icu').values
    pop['ckd'] = col('ckd', np.nan).values
    for c in V2_EXTRA_COLUMNS:
        pop[c] = col(c).values
    return pop[STANDARD_POP_COLUMNS + ['baseline_scr_umol'] + V2_EXTRA_COLUMNS], traj_out


# ── Funnel logger ─────────────────────────────────────────────────────────────
class FunnelLogger:
    """Records each inclusion/exclusion step to funnel_logs/funnel_<cohort>.json
    so the screening flowchart and inclusion tables are always computed."""

    def __init__(self, cohort: str, out_dir: str):
        self.cohort = cohort
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.steps = []
        self._start = datetime.now().isoformat()

    def step(self, label, n_before, n_after, note=""):
        e = {"label": label, "n_before": int(n_before), "n_after": int(n_after),
             "n_excluded": int(n_before - n_after), "note": note}
        self.steps.append(e)
        print(f"  [{self.cohort}] {label}: {n_before:,} -> {n_after:,} "
              f"(excluded {e['n_excluded']:,})" + (f"  [{note}]" if note else ""))
        return e

    def save(self):
        path = os.path.join(self.out_dir, f"funnel_{self.cohort}.json")
        json.dump({"cohort": self.cohort, "generated_at": self._start,
                   "steps": self.steps}, open(path, "w"), indent=2)
        print(f"  funnel log -> {path}")
        return path


# ── Fast gzip lab filter (handles the multi-GB .csv.gz files) ─────────────────
def stream_filter_gzip(gz_path, cache_path, line_predicate_substrings,
                        header_out=True, force=False):
    """Single-pass filter of a huge gzip CSV, keeping only lines that contain
    ANY of the given fixed substrings (bytes). Uses isal for fast decompression
    when available and pipes through `grep -F` for C-speed filtering. Result is
    cached to cache_path; subsequent calls just reuse the cache.

    line_predicate_substrings: list[str] e.g. [',50912,', ',52546,'].
    Returns cache_path. Small output (only matching lines) so it's safe to keep.
    """
    if os.path.exists(cache_path) and not force:
        return cache_path

    import subprocess
    try:
        from isal import igzip as _gz
    except ImportError:
        import gzip as _gz  # falls back; slower but works on any machine

    grep_args = ['grep', '-F']
    for s in line_predicate_substrings:
        grep_args += ['-e', s]

    tmp_out = cache_path + '.tmp'
    with open(tmp_out, 'wb') as out_f:
        grep = subprocess.Popen(grep_args, stdin=subprocess.PIPE, stdout=out_f)
        # write header first if requested (grep would drop it)
        with _gz.open(gz_path, 'rb') as f:
            first = f.readline()
            if header_out:
                out_f.flush()
            # feed header through grep too only if it matches; simpler: write
            # header separately to a side file is unneeded — callers pass
            # header_cols explicitly. We just stream the body through grep.
            grep.stdin.write(first)  # header rarely matches predicate; ok either way
            while True:
                block = f.read(64 * 1024 * 1024)
                if not block:
                    break
                grep.stdin.write(block)
        grep.stdin.close()
        grep.wait()
    os.replace(tmp_out, cache_path)
    return cache_path
