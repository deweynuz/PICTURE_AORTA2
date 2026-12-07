"""
definitions/engine.py — moteur de définitions rénales de l'article 1 (KDIGO 2026).

``classify_all`` applique à chaque patient les définitions KDIGO 2026 telles qu'écrites
(``DefinitionConfig.main()``) : critère d'AKI et stades à tout instant de J0 à J10,5, épisodes,
début primaire ou secondaire, durée transitoire ou persistante, résolution, récurrence, et la
grille à six catégories ``state5``.

Le moteur travaille en temps continu (`dt_d`, jours depuis t0). Il lit les DataFrames qu'on lui
passe et n'écrit rien. Aucune règle de classification ne vit ailleurs (steps/ préparent les
données et appellent ``classify_all``).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

from .config import DefinitionConfig, TRAJ_MAX_D

KDIGO2026_FIELDS = ['aki_duration_h', 'aki_course', 'resolution', 'state5']

# Colonnes de l'article 1 (PROMPT_article1_v2 §3.7)
ARTICLE1_FIELDS = ['scenario', 'onset_type', 'onset_d', 'first_criterion',
                   'aki_duration_observed_h', 'censor_reason',
                   'n_episodes', 'recurrent_aki', 'resolution_d', 'time_to_resolution_h',
                   'resolution_censored', 'unresolved_reason', 'transient_unresolved',
                   'state_detail', 'stage_c_max_d7', 'rrt_start_src', 'scr_censored_n',
                   'early_death', 'pod_available', 'n_meas_d0_d10', 'has_scr_after_48h',
                   'incl_min2_d0_d10', 'incl_followup_48h', 'included', 'episodes']

OUTPUT_COLUMNS = [
    'patient_id', 'cohort', 'time_axis_used',
    'baseline_umol', 'n_meas',
    'stage_c_max', 'stage_any', 'aki', 'aki_any', 'aki_onset_d',
    'aki_criterion_first', 'peak_ratio_staging', 'peak_ratio_d',
    'eval_n', 'eval_ratio', 'eval_abs_rise_umol', 'eval_available',
    'event_source', 'death_d', 'discharge_d',
    'rrt_any', 'rrt_start_d', 'rrt_timing_known',
    'eval_source', 'last_known_d',
] + KDIGO2026_FIELDS + ['aki_duration_censored'] + ARTICLE1_FIELDS


# ── Règles élémentaires ─────────────────────────────────────────────────────────
def in_window(dt: np.ndarray, window) -> np.ndarray:
    """R-S1 / R-E1 : bornes incluses (équivalent de pandas `between`)."""
    lo, hi = window
    return (dt >= lo) & (dt <= hi)


def rise_48h_prior_min(dt_d: np.ndarray, scr: np.ndarray, hours: float,
                       nan_poisons: bool) -> np.ndarray:
    """§4.2 / R-S3 / R-S6 : rise(i) = scr(i) − min(scr(j)) pour t(i) − 48 h ≤ t(j) < t(i)
    (temps continu). Avec `nan_poisons`, un NaN dans l'ensemble rend la hausse
    NaN ; sinon les valeurs manquantes sont ignorées dans le minimum glissant (§4.2)."""
    dt = dt_d * 24.0                      # même arithmétique que common.py l. 97
    n = len(dt)
    out = np.full(n, np.nan)
    for i in range(n):
        prev = scr[(dt >= dt[i] - hours) & (dt < dt[i])]
        if not nan_poisons:
            prev = prev[~np.isnan(prev)]
        if len(prev):
            out[i] = scr[i] - prev.min()
    return out


def stage_per_measurement(ratio: np.ndarray, scr: np.ndarray, rise: np.ndarray,
                          cfg: DefinitionConfig):
    """§4.2 (stades C1–C3), R-S2, R-S4, R-S5.
    Renvoie (stade, critère relatif rempli, critère absolu rempli)."""
    with np.errstate(invalid='ignore'):
        rel = ratio >= cfg.rel_criterion
        absc = rise >= cfg.abs_criterion_umol
        stage = np.zeros(len(ratio), dtype=float)
        stage[rel | absc] = 1
        stage[ratio >= cfg.stage2_ratio] = 2
        s3_abs = scr >= cfg.stage3_abs_umol
        if cfg.stage3_abs_requires_rise:
            s3_abs = s3_abs & absc
        stage[(ratio >= cfg.stage3_ratio) | s3_abs] = 3
    return stage, rel, absc


def eval_availability(eval_n: int, death_d, discharge_d, eval_start: float) -> str:
    """Motif de l'absence de mesure dans la fenêtre d'évaluation."""
    if eval_n >= 1:
        return 'yes'
    if death_d is not None and not _isnan(death_d) and death_d < eval_start:
        return 'no_death_before'
    if discharge_d is not None and not _isnan(discharge_d) and discharge_d < eval_start:
        return 'no_discharge_before'
    return 'no_sample'


def _eval_start_elapsed(dt_d, pod, pod_start) -> float:
    """Début de la fenêtre d'évaluation exprimé en jours depuis t0 quand l'axe est le
    POD : approximé par l'instant de la 1re mesure de POD ≥ pod_start, sinon par
    pod_start (borne prudente, utilisée seulement pour eval_available et les décès)."""
    k = np.where(pod >= pod_start)[0]
    return float(dt_d[k[0]]) if len(k) else float(pod_start)


def _isnan(x) -> bool:
    try:
        return math.isnan(x)
    except TypeError:
        return x is None


def _num(x) -> float:
    """None / NaN → NaN, sinon float."""
    return np.nan if x is None or _isnan(x) else float(x)


def inclusion_flags(dt_d: np.ndarray, scr: np.ndarray, death_d) -> dict:
    """§4.7 — les deux critères d'inclusion, calculés pour tout patient :
      min2_d0_d10   : ≥ 2 sCr valides entre t0 et t0 + 10,5 j ;
      followup_48h  : ≥ 1 sCr ≥ 48 h après t0, ou décès ≤ 48 h."""
    valid = ~np.isnan(scr)
    n = int((valid & (dt_d >= 0) & (dt_d <= TRAJ_MAX_D)).sum())
    after48 = bool((valid & (dt_d >= 2.0)).any())
    dd = _num(death_d)
    return dict(n_meas_d0_d10=n, has_scr_after_48h=after48,
                incl_min2_d0_d10=n >= 2,
                incl_followup_48h=after48 or (not math.isnan(dd) and dd <= 2.0))


# ── Classification d'un patient (KDIGO 2026) ───────────────────────────────────
def _episodes(dt_d, active, ratio, valid, cfg: DefinitionConfig):
    """Découpe la trajectoire en épisodes d'AKI (PP 1.1.1, 1.4.1, 1.5.1).
    Un épisode commence au premier prélèvement où le critère est actif, et se termine à la
    RÉSOLUTION : premier prélèvement avec ratio < resolution_ratio et critère inactif. Un
    critère à nouveau actif après une résolution ouvre un nouvel épisode (récurrence).
    Chaque épisode : onset_i, inactive_i (1er prélèvement inactif : fin de la hausse, Table 7),
    resolved_i (ou None)."""
    eps, cur = [], None
    for i in np.flatnonzero(valid):
        if cur is None:
            if active[i]:
                cur = dict(onset_i=int(i), inactive_i=None, resolved_i=None)
        else:
            if not active[i] and cur['inactive_i'] is None:
                cur['inactive_i'] = int(i)
            if not active[i] and ratio[i] < cfg.resolution_ratio \
                    and dt_d[i] <= cfg.resolution_deadline_d:
                cur['resolved_i'] = int(i)
                eps.append(cur)
                cur = None
    if cur is not None:
        eps.append(cur)
    return eps


def _classify_kdigo2026(dt_d, scr, ratio, baseline_umol, events, cfg: DefinitionConfig,
                        pod=None) -> dict:
    """PROMPT_article1_v2 §3. Temps continu ; durées de prélèvement à prélèvement (bornes
    hautes, déclarées). L'axe POD (`time_axis = 'pod'`) ne sert qu'à la borne
    primaire/secondaire (F3/F10)."""
    order = np.argsort(dt_d, kind='mergesort')
    dt_d, scr, ratio = dt_d[order], scr[order], ratio[order]
    n = len(dt_d)
    valid = ~np.isnan(ratio) & ~np.isnan(scr)
    pod_available = bool(pod is not None and len(pod) and not np.isnan(np.asarray(pod, float)).all())
    if cfg.time_axis == 'pod' and pod_available:
        axis, axis_used = np.asarray(pod, float)[order], 'pod'
        secondary_from = float(cfg.eval_window_pod[0])
    else:
        axis, axis_used = dt_d, 'elapsed' if cfg.time_axis == 'elapsed' else 'pod_fallback_elapsed'
        secondary_from = cfg.secondary_from_d

    rrt_any = bool(events.get('rrt_any', False))
    rrt_start_d, rrt_start_src = _num(events.get('rrt_start_d')), None
    death_d, discharge_d = _num(events.get('death_d')), _num(events.get('discharge_d'))
    died = not math.isnan(death_d)
    exit_d = death_d if died else discharge_d          # fin d'observation clinique (NaN si inconnue)

    # ── EER : censure (F7) ──────────────────────────────────────────────────────
    censored = np.zeros(n, dtype=bool)
    if rrt_any:
        if not math.isnan(rrt_start_d):
            rrt_start_src = 'recorded'
            censored = valid & (dt_d >= rrt_start_d)
        elif cfg.rrt_undated_rule == 'max_scr' and valid.any():
            k = int(np.flatnonzero(valid)[np.nanargmax(scr[valid])])
            rrt_start_d, rrt_start_src = float(dt_d[k]), 'max_scr'
            censored = valid & (dt_d > rrt_start_d)      # la sCr maximale est conservée
        else:
            rrt_start_src = 'undated_uncensored'
    use = valid & ~censored
    scr_censored_n = int(censored.sum())

    # ── Critère d'AKI (Table 1) et stades (Table 6) sur les valeurs utilisables ─────
    scr_u = np.where(use, scr, np.nan)
    if cfg.abs_reference == 'baseline':                   # F2 : hausse mesurée vs baseline
        rise = scr_u - baseline_umol
    else:
        rise = rise_48h_prior_min(dt_d, scr_u, cfg.abs_window_hours or 48.0, nan_poisons=False)
    stage, rel, absc = stage_per_measurement(np.where(use, ratio, np.nan), scr_u, rise, cfg)
    active = (stage >= 1) & use
    stage_c_max = int(stage[use].max()) if use.any() else 0
    stage_c_max_d7 = int(stage[use & (dt_d <= 7.0)].max()) if (use & (dt_d <= 7.0)).any() else 0
    if rrt_any:
        stage_c_max = 3                                   # initiation of RRT = C3

    # ── Épisodes ────────────────────────────────────────────────────────────────
    eps = _episodes(dt_d, active, ratio, use, cfg)
    first_criterion = None
    if eps:
        k = eps[0]['onset_i']
        onset_d, onset_axis = float(dt_d[k]), float(axis[k])
        first_criterion = 'rel' if rel[k] else 'abs'
    elif rrt_any:                                         # EER sans critère créatinine
        onset_d = rrt_start_d
        onset_axis = onset_d if axis_used != 'pod' else (np.floor(onset_d) if not math.isnan(onset_d) else np.nan)
        first_criterion = 'rrt'
        eps = [dict(onset_i=None, inactive_i=None, resolved_i=None)]
    else:
        onset_d, onset_axis = np.nan, np.nan
    if rrt_any and eps and eps[-1]['resolved_i'] is not None and not math.isnan(rrt_start_d) \
            and dt_d[eps[-1]['resolved_i']] < rrt_start_d:
        # résolution puis EER sans nouveau critère observé : l'EER ouvre un nouvel épisode
        eps.append(dict(onset_i=None, inactive_i=None, resolved_i=None))

    has_aki = first_criterion is not None
    if not has_aki:
        onset_type = 'none'
    elif math.isnan(onset_d):
        onset_type = 'primary'                            # EER non datée, non censurée : convention
    elif onset_axis < secondary_from:
        onset_type = 'primary'
    else:
        onset_type = 'secondary'

    # ── Axe 2 : durée du premier épisode (Table 7) ──────────────────────────────
    aki_duration_h, aki_course, dur_censored, censor_reason, obs_h = np.nan, np.nan, np.nan, None, np.nan
    if has_aki:
        e0 = eps[0]
        last_use = int(np.flatnonzero(use)[-1]) if use.any() else None
        if e0['onset_i'] is None:                          # épisode EER pur
            aki_course, dur_censored, censor_reason = 'persistent', True, 'rrt'
        elif e0['resolved_i'] is not None:
            # décision de Louis (2026-11-05 soir) : l'AKI est en cours tant que la sCr n'est pas revenue
            # < 1,2 × ; durée = délai jusqu'à la résolution ; transitoire si ≤ 48 h
            aki_duration_h = float((dt_d[e0['resolved_i']] - dt_d[e0['onset_i']]) * 24.0)
            dur_censored = False
            aki_course = 'transient' if aki_duration_h <= cfg.transient_max_h else 'persistent'
        else:
            dur_censored = True
            t_last = float(dt_d[last_use])
            if rrt_any:
                censor_reason = 'rrt'
            elif died:
                censor_reason = 'death'
            elif not math.isnan(discharge_d):
                censor_reason = 'discharge'
            else:
                censor_reason = 'no_sample'
            t_end = t_last                                 # durée observée : jusqu'à la sortie / au décès
            if cfg.censored_duration_rule != 'observed_to_last_sample' and not math.isnan(exit_d) and exit_d > t_last:
                t_end = exit_d
            obs_h = float((t_end - dt_d[e0['onset_i']]) * 24.0)
            aki_duration_h = obs_h
            if cfg.censored_duration_rule == 'persistent' or rrt_any or died:
                aki_course = 'persistent'                  # non résolue = persistante (décision 2026-11-05 soir)
            else:                                          # F6 : alternatives par la durée observée
                aki_course = 'transient' if obs_h <= cfg.transient_max_h else 'persistent'
        if rrt_any:
            aki_course = 'persistent'

    # ── Axe 3 : résolution du premier épisode (Table 10, complète seulement) ────
    resolution, resolution_d, ttr_h, res_censored, unresolved_reason = np.nan, np.nan, np.nan, np.nan, None
    if has_aki:
        e0 = eps[0]
        if onset_type == 'secondary':
            resolution = 'not_applicable'
        elif e0['resolved_i'] is not None:
            resolution = 'resolved'
            resolution_d = float(dt_d[e0['resolved_i']])
            ttr_h = float((resolution_d - dt_d[e0['onset_i']]) * 24.0)
            res_censored = False
        else:
            resolution = 'unresolved'
            t_last = float(dt_d[np.flatnonzero(use)[-1]]) if use.any() else np.nan
            if rrt_any:
                unresolved_reason, res_censored = 'rrt', False
            elif died:
                unresolved_reason, res_censored = 'death', False
            elif t_last < secondary_from:
                unresolved_reason, res_censored = 'exit_before_d7', True     # sortie / fin de suivi avant J7
            else:
                unresolved_reason, res_censored = 'still_elevated', False
    n_episodes = len(eps)
    recurrent = n_episodes >= 2
    transient_unresolved = bool(has_aki and aki_course == 'transient' and resolution == 'unresolved')

    # ── Grille principale state5 (hiérarchie) et grille fine ─────────────────────
    if not has_aki:
        state5, state_detail = 'NoAKI', 'NoAKI'
    elif onset_type == 'secondary':
        state5 = 'AKI_secondary'
        state_detail = f'secondary_{aki_course}'
    elif recurrent:
        state5 = 'AKI_recurrent'
        state_detail = f'recurrent_{n_episodes}ep_{aki_course}'
    elif resolution == 'unresolved':
        state5 = 'AKI_unresolved'
        state_detail = f'primary_{aki_course}_unresolved_{unresolved_reason}'
    elif aki_course == 'transient':
        state5, state_detail = 'AKI_transient', 'primary_transient_resolved'
    else:
        state5, state_detail = 'AKI_persistent_resolved', 'primary_persistent_resolved'
    if dur_censored is True and censor_reason not in (None, 'rrt'):
        state_detail += '_censored'

    # Fenêtre de fin de première semaine (description du prélèvement, pas une règle de classement)
    we = use & in_window(axis if axis_used == 'pod' else dt_d, cfg.eval_window_pod if axis_used == 'pod' else cfg.eval_window_days)
    eval_n = int(we.sum())
    eval_ratio, eval_scr = (float(ratio[np.flatnonzero(we)[-1]]), float(scr[np.flatnonzero(we)[-1]])) if eval_n else (np.nan, np.nan)
    last_known_d = float(dt_d[np.flatnonzero(use)[-1]]) if use.any() else np.nan
    if not eval_n and use.any():
        k = int(np.flatnonzero(use)[-1])
        eval_ratio, eval_scr = float(ratio[k]), float(scr[k])
    eval_source = 'window' if eval_n else ('last_known' if use.any() else None)
    eval_start = cfg.eval_window_days[0] if axis_used != 'pod' else _eval_start_elapsed(dt_d, axis, cfg.eval_window_pod[0])
    early_death = bool(died and death_d < eval_start)
    stage_any = stage_c_max
    if use.any():
        kp = int(np.flatnonzero(use)[np.nanargmax(ratio[use])])
        peak_ratio, peak_d = float(ratio[kp]), float(dt_d[kp])
    else:
        peak_ratio, peak_d = np.nan, np.nan

    out = dict(
        time_axis_used=axis_used, baseline_umol=float(baseline_umol),
        n_meas=int(valid.sum()),
        stage_c_max=stage_c_max, stage_any=int(stage_any), aki=bool(first_criterion in ('rel', 'abs')),
        aki_any=has_aki, aki_onset_d=onset_d,
        aki_criterion_first=first_criterion, peak_ratio_staging=peak_ratio, peak_ratio_d=peak_d,
        eval_n=eval_n, eval_ratio=eval_ratio,
        eval_abs_rise_umol=eval_scr - baseline_umol if not math.isnan(eval_scr) else np.nan,
        eval_available=eval_availability(eval_n, death_d, discharge_d, eval_start),
        death_d=death_d, discharge_d=discharge_d,
        rrt_any=rrt_any, rrt_start_d=rrt_start_d, rrt_timing_known=rrt_start_src == 'recorded',
        eval_source=eval_source, last_known_d=last_known_d,
        aki_duration_h=aki_duration_h, aki_course=aki_course, resolution=resolution,
        state5=state5, aki_duration_censored=dur_censored,
        scenario=cfg.name, onset_type=onset_type, onset_d=onset_d, first_criterion=first_criterion,
        aki_duration_observed_h=obs_h, censor_reason=censor_reason,
        n_episodes=n_episodes, recurrent_aki=recurrent, resolution_d=resolution_d,
        time_to_resolution_h=ttr_h, resolution_censored=res_censored, unresolved_reason=unresolved_reason,
        transient_unresolved=transient_unresolved, state_detail=state_detail,
        stage_c_max_d7=stage_c_max_d7, rrt_start_src=rrt_start_src, scr_censored_n=scr_censored_n,
        early_death=early_death, pod_available=pod_available,
        episodes=[(float(dt_d[e['onset_i']]) if e['onset_i'] is not None else np.nan,
                   float(dt_d[e['resolved_i']]) if e['resolved_i'] is not None else np.nan) for e in eps],
    )
    out.update(inclusion_flags(dt_d, scr, death_d))
    out['included'] = bool(out['incl_min2_d0_d10'] if cfg.inclusion_rule == 'min2_d0_d10'
                           else out['incl_followup_48h'])
    return out


def _classify_arrays(dt_d, scr, ratio, baseline_umol, events, cfg: DefinitionConfig,
                     pod=None) -> dict:
    return _classify_kdigo2026(dt_d, scr, ratio, baseline_umol, events, cfg, pod=pod)


def classify_patient(traj: pd.DataFrame, baseline_umol: float, events: dict,
                     cfg: DefinitionConfig = DefinitionConfig.main()) -> dict:
    """traj : colonnes `dt_d`, `scr_umol` (et facultativement `scr_norm`, utilisé tel
    quel s'il est présent).
    events : rrt_any, rrt_start_d, death_d, discharge_d (jours depuis t0 ou None)."""
    dt = traj['dt_d'].to_numpy(dtype=float)
    scr = traj['scr_umol'].to_numpy(dtype=float)
    ratio = (traj['scr_norm'].to_numpy(dtype=float) if 'scr_norm' in traj
             else scr / baseline_umol)
    pod = traj['pod'].to_numpy(dtype=float) if 'pod' in traj else None
    return _classify_arrays(dt, scr, ratio, float(baseline_umol), events, cfg, pod=pod)


# ── Événements et baseline à partir des tables préparées ────────────────────────
def build_events(pop: pd.DataFrame, cfg: DefinitionConfig) -> pd.DataFrame:
    """Dates de décès / sortie / début d'EER relatives à t0, fournies par les steps
    (death_d, discharge_d, rrt_start_d)."""
    ev = pd.DataFrame({'cohort': pop['cohort'].values, 'patient_id': pop['patient_id'].astype(str).values})
    ev['rrt_any'] = (pop['rrt'].fillna(0) == 1).values
    for c in ('death_d', 'discharge_d', 'rrt_start_d'):
        ev[c] = pd.to_numeric(pop[c], errors='coerce').values if c in pop else np.nan
    ev['event_source'] = np.where(ev['death_d'].notna() | ev['discharge_d'].notna(), 'exact', 'none')
    return ev


def baseline_from_traj(traj: pd.DataFrame) -> pd.Series:
    """R-B0 : baseline exacte (µmol/L) = scr_umol / scr_norm, constante par patient."""
    t = traj[traj['scr_norm'].notna() & (traj['scr_norm'] != 0)]
    return (t['scr_umol'] / t['scr_norm']).groupby([t['cohort'], t['patient_id'].astype(str)]).first()


def classify_all(traj_all: pd.DataFrame, pop_all: pd.DataFrame,
                 cfg: DefinitionConfig = DefinitionConfig.main()) -> pd.DataFrame:
    """Applique classify_patient à tous les patients de pop_all (une ligne par patient)."""
    cols = ['cohort', 'patient_id', 'dt_d', 'scr_umol', 'scr_norm'] + (['pod'] if 'pod' in traj_all else [])
    traj = traj_all[cols].copy()
    if 'pod' not in traj:
        traj['pod'] = np.nan
    traj['patient_id'] = traj['patient_id'].astype(str)
    traj = traj.sort_values(['cohort', 'patient_id', 'dt_d'], kind='mergesort').reset_index(drop=True)

    bl = baseline_from_traj(traj)
    ev = build_events(pop_all, cfg).set_index(['cohort', 'patient_id'])

    keys = traj[['cohort', 'patient_id']].to_numpy()
    dt = traj['dt_d'].to_numpy(float)
    scr = traj['scr_umol'].to_numpy(float)
    rat = traj['scr_norm'].to_numpy(float)
    podv = traj['pod'].to_numpy(float)
    change = np.r_[True, (keys[1:] != keys[:-1]).any(axis=1)]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], len(traj)]
    slices = {(keys[s][0], keys[s][1]): (s, e) for s, e in zip(starts, ends)}

    rows = []
    for c, pid in zip(pop_all['cohort'].values, pop_all['patient_id'].astype(str).values):
        e = ev.loc[(c, pid)]
        rs = e['rrt_start_d']
        events = dict(rrt_any=bool(e['rrt_any']), rrt_start_d=None if pd.isna(rs) else float(rs),
                      death_d=e['death_d'], discharge_d=e['discharge_d'])
        if (c, pid) in slices:
            s, f = slices[(c, pid)]
            b = float(bl.get((c, pid), np.nan))
            r = _classify_arrays(dt[s:f], scr[s:f], rat[s:f], b, events, cfg, pod=podv[s:f])
        else:   # aucun patient de ce type dans les données actuelles (diagnostics)
            r = _classify_arrays(np.array([]), np.array([]), np.array([]), np.nan, events, cfg)
        r.update(patient_id=pid, cohort=c, event_source=e['event_source'])
        rows.append(r)
    return pd.DataFrame(rows)[OUTPUT_COLUMNS]
