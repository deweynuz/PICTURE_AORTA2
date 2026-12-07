"""Invariants du schéma KDIGO 2026 — article 1 v2 (DefinitionConfig.main()) sur les vraies
données (prepared/pop_all.pkl + traj_all.pkl) — PROMPT_article1_v2 §4. Les effectifs
notables sont affichés, jamais masqués."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from definitions.config import (DefinitionConfig, TRAJ_PKL, POP_PKL, STATE5_ORDER,  # noqa: E402
                                ONSET_ORDER, COURSE_ORDER, RESOLUTION_ORDER)
from definitions.engine import classify_all  # noqa: E402


@pytest.fixture(scope='module')
def res():
    if not (os.path.exists(TRAJ_PKL) and os.path.exists(POP_PKL)):
        pytest.skip('needs preparation/prepared/ (run  python3 run_article2.py prepare  on the source data)')
    traj, pop = pd.read_pickle(TRAJ_PKL), pd.read_pickle(POP_PKL)
    return classify_all(traj, pop, DefinitionConfig.main())


def test_one_row_per_patient_and_valid_domains(res):
    assert not res.duplicated(['cohort', 'patient_id']).any()
    assert res['state5'].isin(STATE5_ORDER).all()
    assert res['onset_type'].isin(ONSET_ORDER).all()
    has = res['onset_type'] != 'none'
    assert res.loc[has, 'aki_course'].isin(COURSE_ORDER).all() and res.loc[~has, 'aki_course'].isna().all()
    assert res.loc[has, 'resolution'].isin(RESOLUTION_ORDER).all() and res.loc[~has, 'resolution'].isna().all()


def test_no_aki_iff_no_criterion_and_no_rrt(res):
    none = res['onset_type'] == 'none'
    assert (none == ((res['stage_c_max'] == 0) & ~res['rrt_any'])).all()
    assert (res.loc[none, 'n_episodes'] == 0).all() and (res.loc[~none, 'n_episodes'] >= 1).all()


def test_secondary_iff_onset_after_6_5(res):
    sec = res['onset_type'] == 'secondary'
    assert (res.loc[sec, 'onset_d'] >= 6.5).all() and (res.loc[res['onset_type'] == 'primary', 'onset_d'] < 6.5).all()
    assert ((res['state5'] == 'AKI_secondary') == sec).all()
    assert (res.loc[sec, 'resolution'] == 'not_applicable').all()


def test_transient_duration(res):
    t = res['aki_course'] == 'transient'
    assert (res.loc[t, 'aki_duration_h'] <= 48).all()
    nc = (res['aki_course'] == 'persistent') & (res['aki_duration_censored'] == False) & ~res['rrt_any']  # noqa: E712
    assert (res.loc[nc, 'aki_duration_h'] > 48).all()
    assert (res.loc[t, 'rrt_any'] == False).all()  # noqa: E712
    cens = res[res['aki_duration_censored'] == True]  # noqa: E712
    print(f"\n  durées censurées : {len(cens)} ({cens['censor_reason'].value_counts().to_dict()})")


def test_unresolved_rules(res):
    u = res[res['resolution'] == 'unresolved']
    assert u['resolution_d'].isna().all()
    assert (u.loc[u['rrt_any'], 'unresolved_reason'] == 'rrt').all()
    assert (u.loc[u['death_d'].notna() & ~u['rrt_any'], 'unresolved_reason'] == 'death').all()
    r = res[res['resolution'] == 'resolved']
    assert (r['resolution_d'] <= 10.5).all() and (r['time_to_resolution_h'] >= 0).all()
    print(f"\n  non résolues : {len(u)} ({u['unresolved_reason'].value_counts().to_dict()})")


def test_rrt_rules(res):
    r = res[res['rrt_any']]
    assert (r['stage_c_max'] == 3).all() and (r['aki_course'] == 'persistent').all()
    assert r['state5'].isin(['AKI_unresolved', 'AKI_recurrent', 'AKI_secondary']).all()
    assert (r['rrt_start_src'].isin(['recorded', 'max_scr'])).all()
    # aucune créatinine à partir de l'EER datée n'est utilisée : la dernière valeur utilisée précède l'EER
    rec = r[(r['rrt_start_src'] == 'recorded') & r['last_known_d'].notna()]
    assert (rec['last_known_d'] < rec['rrt_start_d']).all()
    print(f"\n  EER datée avant toute créatinine (rien d'utilisable) : "
          f"{int(((r['rrt_start_src'] == 'recorded') & r['last_known_d'].isna()).sum())}")
    print(f"\n  EER : {len(r)} ; valeurs censurées au total : {int(r['scr_censored_n'].sum())}")


def test_state5_hierarchy(res):
    aki = res[res['onset_type'] == 'primary']
    rec = aki['n_episodes'] >= 2
    assert ((aki['state5'] == 'AKI_recurrent') == rec).all()
    unres = ~rec & (aki['resolution'] == 'unresolved')
    assert ((aki['state5'] == 'AKI_unresolved') == unres).all()
    tr = ~rec & ~unres & (aki['aki_course'] == 'transient')
    assert ((aki['state5'] == 'AKI_transient') == tr).all()
    assert ((aki['state5'] == 'AKI_persistent_resolved') == (~rec & ~unres & ~tr)).all()


def test_inclusion_flags_on_real_data(res):
    assert res['incl_min2_d0_d10'].all() and res['included'].all()
    print(f"\n  sans créatinine ≥ 48 h (F9) : {int((~res['incl_followup_48h']).sum())}")
