"""
definitions/baseline.py — créatinine de base : hiérarchie KDIGO 2026 (Figure 1),
identique pour toutes les cohortes (décision de Louis, 2026-10-27 ; PROMPT §4.1).

  1. remote    : médiane des sCr 7–365 j avant l'admission hospitalière, sans rétro-calcul.
  2. admission : 1re sCr de 7 j avant l'admission jusqu'au début de la chirurgie (t0 si
                 inconnu ; PA : creat_sspi à défaut d'i2b2) ; retenue seulement si le DFG
                 CKD-EPI 2021 est ≥ 75 ou s'il y a une IRC connue. Un DFG < 75 fait suspecter
                 une IRA à l'admission → étape 3.
  3. nadir     : sCr la plus basse de 7 j avant l'admission à t0 + 10,5 j, hors valeurs à
                 partir du début de l'EER ; inutilisable si l'EER existe mais n'est pas datée.
  4. backcalc  : rétro-calcul CKD-EPI 2021 sans race pour un DFG de 75 (Brent, 0,1–60 mg/dL).

Code déplacé à l'identique depuis common.py (2026-11-05) ; common.py ré-exporte ces
fonctions. Ce module n'importe ni common.py ni paths.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import UMOL_PER_MGDL, TRAJ_MAX_D

EGFR_CUTOFF = 75.0     # DFG < 75 sans IRC connue → IRA suspectée à l'admission
EGFR_ASSUMED = 75.0    # DFG cible du rétro-calcul
BASELINE_CANDIDATE_COLUMNS = ['bl_remote', 'bl_admission', 'adm_egfr', 'bl_nadir', 'bl_backcalc']


# ── CKD-EPI 2021 (sans race) + rétro-calcul ─────────────────────────────────────
def ckdepi_2021(scr_umol, age, female: bool) -> float:
    """eGFR (mL/min/1.73 m²) à partir de la sCr en µmol/L — CKD-EPI 2021 sans race."""
    if pd.isna(scr_umol) or scr_umol <= 0 or pd.isna(age) or age <= 0:
        return np.nan
    scr_mg = scr_umol / UMOL_PER_MGDL
    kappa = 0.7 if female else 0.9
    alpha = -0.241 if female else -0.302
    sf = 1.012 if female else 1.0
    r = scr_mg / kappa
    return 142 * min(r, 1.0) ** alpha * max(r, 1.0) ** -1.200 * 0.9938 ** age * sf


def ckdepi_inverse(egfr_target: float, age: float, female: bool) -> float:
    """sCr (µmol/L) telle que CKD-EPI 2021 = egfr_target (Brent, 0,1–60 mg/dL)."""
    if pd.isna(age) or age <= 0 or pd.isna(egfr_target) or egfr_target <= 0:
        return np.nan
    from scipy.optimize import brentq   # import paresseux : le moteur n'en dépend pas
    try:
        scr_mg = brentq(lambda s: ckdepi_2021(s * UMOL_PER_MGDL, age, female) - egfr_target,
                        0.1, 60.0, xtol=1e-6)
        return scr_mg * UMOL_PER_MGDL
    except Exception:
        return np.nan


# ── Hiérarchie KDIGO 2026 ───────────────────────────────────────────────────────
def kdigo2026_baseline(cr: pd.DataFrame, info: pd.DataFrame, ckd_map: dict = None,
                       extra_admission: pd.Series = None, traj_max_d: float = TRAJ_MAX_D) -> pd.DataFrame:
    """cr   : créatinine nettoyée — patient_id, dt_d (jours depuis t0, pré-op négatif), scr_umol
    info : indexée par patient_id — age_num, female, _adm_d (admission hospitalière, jours
           depuis t0), _surg_d (début de chirurgie, jours depuis t0 ; NaN → 0), rrt, rrt_start_d
    extra_admission : valeur d'admission de repli par patient (PA : creat_sspi)
    Renvoie un DataFrame indexé par patient_id : baseline_scr_umol, baseline_src
    (remote / admission / nadir / backcalc / missing), les candidats (bl_remote, bl_admission,
    adm_egfr, bl_nadir, bl_backcalc) et aki_suspected_at_admission, pour que les scénarios
    de sensibilité soient des sélections de colonnes (`select_baseline`)."""
    ckd_map = ckd_map or {}
    c = cr[cr['patient_id'].isin(info.index)].copy()
    adm = c['patient_id'].map(info['_adm_d'])
    surg = c['patient_id'].map(info['_surg_d'].fillna(0.0))
    remote = c[(c['dt_d'] >= adm - 365) & (c['dt_d'] <= adm - 7)].groupby('patient_id')['scr_umol'].median()
    admv = (c[(c['dt_d'] > adm - 7) & (c['dt_d'] < surg)]
            .sort_values('dt_d').groupby('patient_id')['scr_umol'].first())
    if extra_admission is not None:
        admv = admv.combine_first(extra_admission.dropna()[extra_admission.dropna() > 0])
    rrt_start = c['patient_id'].map(info['rrt_start_d'])
    in_stay = (c['dt_d'] > adm - 7) & (c['dt_d'] <= traj_max_d) & ~(c['dt_d'] >= rrt_start)
    nadir = c[in_stay].groupby('patient_id')['scr_umol'].min()
    undated_rrt = (info['rrt'].fillna(0) == 1) & info['rrt_start_d'].isna()

    out = pd.DataFrame(index=info.index)
    out['bl_remote'] = remote
    out['bl_admission'] = admv
    out['adm_egfr'] = [ckdepi_2021(admv.get(pid, np.nan), info.at[pid, 'age_num'], bool(info.at[pid, 'female']))
                       for pid in info.index]
    out['bl_nadir'] = nadir.where(~undated_rrt.reindex(nadir.index, fill_value=False))
    out['bl_backcalc'] = [ckdepi_inverse(EGFR_ASSUMED, info.at[pid, 'age_num'], bool(info.at[pid, 'female']))
                          for pid in info.index]
    ckd = pd.Series({pid: bool(ckd_map.get(pid, False)) for pid in info.index})
    adm_ok = out['bl_admission'].notna() & ((out['adm_egfr'] >= EGFR_CUTOFF) | ckd)

    out['baseline_scr_umol'] = np.nan
    out['baseline_src'] = 'missing'
    for col, lab, cond in [('bl_backcalc', 'backcalc', out['bl_backcalc'].notna()),
                           ('bl_nadir', 'nadir', out['bl_nadir'].notna()),
                           ('bl_admission', 'admission', adm_ok),
                           ('bl_remote', 'remote', out['bl_remote'].notna() & (out['bl_remote'] > 0))]:
        out.loc[cond, 'baseline_scr_umol'] = out.loc[cond, col]   # les règles suivantes priment
        out.loc[cond, 'baseline_src'] = lab
    out['aki_suspected_at_admission'] = out['bl_admission'].notna() & ~adm_ok
    return out


def select_baseline(cand: pd.DataFrame, rule: str = 'main', ckd: pd.Series = None):
    """Scénarios de baseline (§8) comme sélections de colonnes sur les candidats de
    `kdigo2026_baseline` (une ligne par patient). Renvoie (baseline_umol, source).
      main           : hiérarchie complète (= baseline_scr_umol / baseline_src) ;
      no_nadir       : remote → admission quel que soit le DFG → backcalc ;
      measured_only  : remote → admission (DFG ≥ 75 ou IRC) ; sinon NaN (patient exclu)."""
    if rule == 'main':
        return cand['baseline_scr_umol'].copy(), cand['baseline_src'].copy()
    ckd = ckd.reindex(cand.index).fillna(False).astype(bool) if ckd is not None \
        else pd.Series(False, index=cand.index)
    bl = pd.Series(np.nan, index=cand.index, dtype=float)
    src = pd.Series('missing', index=cand.index, dtype=object)
    if rule == 'no_nadir':
        steps = [('bl_backcalc', 'backcalc', cand['bl_backcalc'].notna()),
                 ('bl_admission', 'admission', cand['bl_admission'].notna())]
    elif rule == 'measured_only':
        steps = [('bl_admission', 'admission',
                  cand['bl_admission'].notna() & ((cand['adm_egfr'] >= EGFR_CUTOFF) | ckd))]
    else:
        raise ValueError(rule)
    steps.append(('bl_remote', 'remote', cand['bl_remote'].notna() & (cand['bl_remote'] > 0)))
    for col, lab, cond in steps:
        bl.loc[cond] = cand.loc[cond, col]
        src.loc[cond] = lab
    return bl, src
