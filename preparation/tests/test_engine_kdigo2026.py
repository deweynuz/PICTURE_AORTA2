"""Tests unitaires du schéma KDIGO 2026 — article 1 v2 (PROMPT_article1_v2 §3–4) sur patients
fictifs : un test par règle (début, durée, censure, résolution < 1,2, récurrence, EER censurée,
dialyse, inclusion) et par degré de liberté du moteur.
Exécution : python -m pytest tests/   (depuis pipeline_article1/)"""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from definitions.config import DefinitionConfig  # noqa: E402
from definitions.engine import classify_patient  # noqa: E402

MAIN = DefinitionConfig.main()
NO_EVENTS = dict(rrt_any=False, rrt_start_d=None, death_d=None, discharge_d=None)


def pt(days, scr):
    return pd.DataFrame({'dt_d': np.asarray(days, float), 'scr_umol': np.asarray(scr, float)})


def run(days, scr, bl=100.0, cfg=MAIN, **ev):
    e = dict(NO_EVENTS)
    e.update(ev)
    return classify_patient(pt(days, scr), bl, e, cfg)


def isnan(x):
    return isinstance(x, float) and math.isnan(x)


# ── Pas d'AKI ──────────────────────────────────────────────────────────────────
def test_no_aki_flat():
    r = run([0.5, 1, 2, 4, 8, 9], [100, 105, 98, 102, 101, 99])
    assert r['onset_type'] == 'none' and r['state5'] == 'NoAKI' and r['state_detail'] == 'NoAKI'
    assert r['n_episodes'] == 0 and isnan(r['aki_course']) and isnan(r['resolution'])
    assert r['stage_c_max'] == 0


# ── Axe 1 : début ──────────────────────────────────────────────────────────────
def test_primary_onset_by_absolute_criterion():
    # +40 µmol/L en 12 h (ratio 1,4 < 1,5) → critère absolu (Table 1)
    r = run([0.5, 1, 2, 3, 7.5], [100, 140, 150, 120, 105])
    assert r['onset_type'] == 'primary' and r['onset_d'] == 1.0 and r['first_criterion'] == 'abs'


def test_secondary_onset_boundary_6_5():
    r = run([0.5, 3, 6.5, 9], [100, 100, 160, 170])
    assert r['onset_type'] == 'secondary' and r['state5'] == 'AKI_secondary'
    assert r['resolution'] == 'not_applicable' and r['state_detail'] == 'secondary_persistent_censored'
    assert r['aki_duration_observed_h'] == 60.0 and r['censor_reason'] == 'no_sample'
    r2 = run([0.5, 3, 6.4, 9], [100, 100, 160, 170])
    assert r2['onset_type'] == 'primary'
    r3 = run([0.5, 3, 6.5, 9], [100, 100, 160, 170], cfg=MAIN.with_(secondary_from_d=7.0))   # F10
    assert r3['onset_type'] == 'primary'


# ── Axe 2 : durée (Table 7) ────────────────────────────────────────────────────
def test_duration_is_time_to_resolution():
    r = run([0.5, 1, 2, 3, 7.5], [100, 140, 150, 120, 105])
    # critère inactif dès J3 (1,2 ×) mais résolution (< 1,2 ×) seulement à J7,5 → persistante
    assert r['resolution'] == 'resolved' and r['resolution_d'] == 7.5 and r['time_to_resolution_h'] == 6.5 * 24
    assert r['aki_course'] == 'persistent' and r['aki_duration_h'] == 6.5 * 24 and r['aki_duration_censored'] is False
    assert r['state5'] == 'AKI_persistent_resolved' and r['state_detail'] == 'primary_persistent_resolved'


def test_transient_resolved_within_48h():
    r = run([0.5, 1, 2.5, 8], [100, 160, 110, 100])
    assert r['aki_course'] == 'transient' and r['aki_duration_h'] == 36.0
    assert r['state5'] == 'AKI_transient' and r['state_detail'] == 'primary_transient_resolved'


def test_persistent_resolved():
    r = run([0.5, 1, 2, 3.5, 4, 8], [100, 160, 160, 160, 120, 100])
    assert r['aki_course'] == 'persistent' and r['aki_duration_h'] == 168.0
    assert r['resolution'] == 'resolved' and r['resolution_d'] == 8.0
    assert r['state5'] == 'AKI_persistent_resolved'


def test_transient_boundary_48h():
    assert run([0.5, 1, 3.0, 8], [100, 160, 110, 100])['aki_course'] == 'transient'
    assert run([0.5, 1, 3.01, 8], [100, 160, 110, 100])['aki_course'] == 'persistent'


def test_unresolved_at_discharge_is_persistent():
    # AKI non résolue à la sortie (2,5 j, 36 h après le début) → persistante (décision 2026-11-05 soir)
    r = run([0.5, 1, 2], [100, 160, 165], discharge_d=2.5)
    assert r['aki_duration_censored'] is True and r['censor_reason'] == 'discharge'
    assert r['aki_duration_observed_h'] == 36.0 and r['aki_course'] == 'persistent'
    assert r['resolution'] == 'unresolved' and r['unresolved_reason'] == 'exit_before_d7'
    assert r['state5'] == 'AKI_unresolved' and r['transient_unresolved'] is False
    assert r['state_detail'] == 'primary_persistent_unresolved_exit_before_d7_censored'
    # F6 : durée observée jusqu'à la sortie (36 h) → transitoire ; jusqu'au dernier prélèvement (24 h) → transitoire
    assert run([0.5, 1, 2], [100, 160, 165], discharge_d=2.5,
               cfg=MAIN.with_(censored_duration_rule='observed_to_exit'))['aki_course'] == 'transient'
    assert run([0.5, 1, 2], [100, 160, 165], discharge_d=3.5,
               cfg=MAIN.with_(censored_duration_rule='observed_to_exit'))['aki_course'] == 'persistent'
    assert run([0.5, 1, 2], [100, 160, 165], discharge_d=3.5,
               cfg=MAIN.with_(censored_duration_rule='observed_to_last_sample'))['aki_course'] == 'transient'


def test_death_with_active_criterion_is_persistent_unresolved():
    r = run([0.5, 1, 2], [100, 160, 170], death_d=2.2)
    assert r['aki_course'] == 'persistent' and r['censor_reason'] == 'death'
    assert r['resolution'] == 'unresolved' and r['unresolved_reason'] == 'death'
    assert r['state5'] == 'AKI_unresolved' and r['early_death'] is True


# ── Axe 3 : résolution (Table 10, < 1,2 seulement) ─────────────────────────────
def test_resolution_is_first_value_below_1_2():
    r = run([0.5, 1, 2, 4, 6, 9], [100, 170, 140, 125, 115, 130])
    assert r['resolution'] == 'resolved' and r['resolution_d'] == 6.0      # 1,15 à J6, pas 1,25 à J4
    assert r['aki_course'] == 'persistent' and r['aki_duration_h'] == 120.0


def test_no_partial_resolution_plateau_is_unresolved():
    days, scr = [0.5, 1, 2.6, 4, 8, 10], [100, 170, 130, 130, 130, 125]
    r = run(days, scr)
    assert r['resolution'] == 'unresolved' and r['unresolved_reason'] == 'still_elevated'
    assert r['resolution_censored'] is False and r['state5'] == 'AKI_unresolved'
    assert r['aki_course'] == 'persistent' and r['transient_unresolved'] is False  # plateau 1,3 = AKI en cours
    # F4 : seuil 1,5 → résolu dès J2,6
    r2 = run(days, scr, cfg=MAIN.with_(resolution_ratio=1.5))
    assert r2['resolution'] == 'resolved' and r2['resolution_d'] == 2.6 and r2['state5'] == 'AKI_transient'


def test_resolution_deadline():
    r = run([0.5, 1, 2, 4, 8, 10], [100, 170, 160, 150, 140, 110])
    assert r['resolution'] == 'resolved' and r['resolution_d'] == 10.0
    r2 = run([0.5, 1, 2, 4, 8, 10], [100, 170, 160, 150, 140, 110], cfg=MAIN.with_(resolution_deadline_d=7.0))
    assert r2['resolution'] == 'unresolved'


def test_resolution_requires_inactive_criterion():
    # baseline 300 : ratio < 1,2 mais hausse ≥ 26,5 µmol/L en 48 h → pas de résolution à J1,5
    r = run([0.5, 1, 1.5, 4], [100, 130, 150, 100], bl=300.0)
    assert r['onset_d'] == 1.0 and r['resolution_d'] == 4.0


# ── Récurrence (PP 1.5.1) ──────────────────────────────────────────────────────
def test_recurrent_aki():
    r = run([0.5, 1, 2, 4, 5, 8], [100, 160, 110, 160, 110, 100])
    assert r['n_episodes'] == 2 and r['recurrent_aki'] is True and r['state5'] == 'AKI_recurrent'
    assert r['resolution'] == 'resolved' and r['resolution_d'] == 2.0      # premier épisode
    assert r['state_detail'] == 'recurrent_2ep_transient'
    assert r['episodes'] == [(1.0, 2.0), (4.0, 5.0)]


def test_reactivation_without_resolution_is_one_episode():
    # redescend à 1,3 (pas < 1,2) puis remonte : un seul épisode, non résolu
    r = run([0.5, 1, 2, 4, 5], [100, 160, 130, 160, 170])
    assert r['n_episodes'] == 1 and r['recurrent_aki'] is False and r['resolution'] == 'unresolved'


# ── EER (F7) ───────────────────────────────────────────────────────────────────
def test_rrt_dated_censors_and_is_c3_persistent_unresolved():
    r = run([0.5, 1, 2, 3, 8], [100, 160, 250, 120, 100], rrt_any=True, rrt_start_d=2.5)
    assert r['scr_censored_n'] == 2 and r['rrt_start_src'] == 'recorded' and r['rrt_timing_known'] is True
    assert r['stage_c_max'] == 3 and r['aki_course'] == 'persistent' and r['censor_reason'] == 'rrt'
    assert r['resolution'] == 'unresolved' and r['unresolved_reason'] == 'rrt'
    assert r['state5'] == 'AKI_unresolved' and r['n_episodes'] == 1


def test_rrt_undated_starts_at_max_scr():
    r = run([0.5, 1, 2, 3, 8], [100, 160, 250, 120, 100], rrt_any=True, rrt_start_d=None)
    assert r['rrt_start_src'] == 'max_scr' and r['rrt_start_d'] == 2.0 and r['scr_censored_n'] == 2
    assert r['state5'] == 'AKI_unresolved' and r['stage_c_max'] == 3
    # alternative F7 : non censurée → résolution observée à J8
    r2 = run([0.5, 1, 2, 3, 8], [100, 160, 250, 120, 100], rrt_any=True, rrt_start_d=None,
             cfg=MAIN.with_(rrt_undated_rule='uncensored'))
    assert r2['scr_censored_n'] == 0 and r2['rrt_start_src'] == 'undated_uncensored'


def test_rrt_without_creatinine_criterion():
    r = run([0.5, 1, 2, 8], [100, 102, 99, 100], rrt_any=True, rrt_start_d=1.0)
    assert r['first_criterion'] == 'rrt' and r['onset_type'] == 'primary' and r['aki'] is False
    assert r['state5'] == 'AKI_unresolved' and r['aki_course'] == 'persistent'


def test_rrt_after_resolution_is_recurrence():
    r = run([0.5, 1, 2, 4, 5], [100, 160, 110, 300, 350], rrt_any=True, rrt_start_d=4.5)
    assert r['n_episodes'] == 2 and r['state5'] == 'AKI_recurrent'


# ── Critère (Table 1) et stades (Table 6) ──────────────────────────────────────
def test_missing_values_ignored_in_rolling_min():
    r = run([0.5, 1, 1.5], [100, np.nan, 140])
    assert r['onset_type'] == 'primary' and r['first_criterion'] == 'abs' and r['n_meas'] == 2


def test_stages():
    assert run([0.5, 1, 8], [100, 200, 100])['stage_c_max'] == 2
    assert run([0.5, 1], [300, 360], bl=300.0)['stage_c_max'] == 3        # ≥ 353,6 avec hausse
    assert run([0.5, 1], [360, 361], bl=300.0)['stage_c_max'] == 0        # sans hausse, ratio 1,2
    assert run([0.5, 1, 8], [100, 160, 100])['stage_c_max_d7'] == 1


def test_F2_absolute_criterion_vs_baseline():
    # +30 µmol/L sur 3 jours : pas de hausse 48 h, mais ≥ 26,5 vs baseline
    days, scr = [0.5, 1, 2, 3], [100, 110, 120, 130]
    assert run(days, scr)['onset_type'] == 'none'
    assert run(days, scr, cfg=MAIN.with_(abs_window_hours=None, abs_reference='baseline'))['onset_d'] == 3.0
    assert run([0.5, 1], [100, 140], cfg=MAIN.with_(abs_criterion_umol=float('inf')))['onset_type'] == 'none'


# ── Inclusion (F9) ─────────────────────────────────────────────────────────────
def test_inclusion_flags():
    r = run([0.5, 1], [100, 100])
    assert r['incl_min2_d0_d10'] is True and r['incl_followup_48h'] is False and r['included'] is True
    assert run([0.5, 1], [100, 100], death_d=1.5)['incl_followup_48h'] is True
    assert run([0.5], [100])['incl_min2_d0_d10'] is False
    assert run([0.5, 1], [100, 100], cfg=MAIN.with_(inclusion_rule='followup_48h'))['included'] is False


def test_scenario_name():
    r = run([0.5, 1], [100, 100])
    assert r['scenario'] == 'main' and r['pod_available'] is False
