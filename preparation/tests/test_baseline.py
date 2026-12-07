"""Tests unitaires de la hiérarchie de baseline KDIGO 2026 (definitions/baseline.py) —
les quatre étapes, l'exclusion du nadir post-EER, l'EER non datée, et les scénarios
de sélection (no_nadir, measured_only)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from definitions.baseline import (kdigo2026_baseline, select_baseline, ckdepi_2021,  # noqa: E402
                                  ckdepi_inverse, EGFR_CUTOFF)


def _cr(rows):
    return pd.DataFrame(rows, columns=['patient_id', 'dt_d', 'scr_umol'])


@pytest.fixture(scope='module')
def result():
    # admission hospitalière 2 j avant t0, chirurgie à t0 ; homme de 50 ans
    cr = _cr([
        ('remote', -100, 80), ('remote', -50, 90), ('remote', -1, 200), ('remote', 2, 150),
        ('adm_ok', -1, 90), ('adm_ok', 2, 150), ('adm_ok', 4, 160),
        ('adm_low', -1, 180), ('adm_low', 2, 120), ('adm_low', 4, 130),
        ('rrt_undated', -1, 180), ('rrt_undated', 2, 120),
        ('rrt_dated', -1, 180), ('rrt_dated', 2, 120), ('rrt_dated', 4, 60),
        ('nadir_only', 1, 150), ('nadir_only', 3, 140),
        ('nothing', 20, 100),                       # hors trajectoire (> 10,5 j)
    ])
    pids = ['remote', 'adm_ok', 'adm_low', 'rrt_undated', 'rrt_dated', 'nadir_only', 'nothing']
    info = pd.DataFrame({'age_num': 50.0, 'female': False, '_adm_d': -2.0, '_surg_d': 0.0,
                         'rrt': [0, 0, 0, 1, 1, 0, 0],
                         'rrt_start_d': [np.nan, np.nan, np.nan, np.nan, 3.0, np.nan, np.nan]},
                        index=pd.Index(pids, name='patient_id'))
    return kdigo2026_baseline(cr, info)


def test_step1_remote_median_without_backcalc(result):
    r = result.loc['remote']
    assert r['baseline_src'] == 'remote' and r['baseline_scr_umol'] == 85.0
    assert r['bl_admission'] == 200.0            # candidat conservé


def test_step2_admission_requires_egfr_75(result):
    ok = result.loc['adm_ok']
    assert ckdepi_2021(90.0, 50, False) >= EGFR_CUTOFF
    assert ok['baseline_src'] == 'admission' and ok['baseline_scr_umol'] == 90.0
    assert not ok['aki_suspected_at_admission']
    low = result.loc['adm_low']
    assert ckdepi_2021(180.0, 50, False) < EGFR_CUTOFF
    assert low['aki_suspected_at_admission'] and low['baseline_src'] == 'nadir'


def test_step3_nadir_of_stay(result):
    assert result.loc['adm_low', 'baseline_scr_umol'] == 120.0
    assert result.loc['nadir_only', 'baseline_src'] == 'nadir'
    assert result.loc['nadir_only', 'baseline_scr_umol'] == 140.0


def test_step3_nadir_excludes_values_from_rrt_start(result):
    r = result.loc['rrt_dated']
    assert r['bl_nadir'] == 120.0 and r['baseline_src'] == 'nadir'   # 60 µmol/L à J4 (post-EER) exclu


def test_step3_nadir_unusable_when_rrt_undated(result):
    r = result.loc['rrt_undated']
    assert np.isnan(r['bl_nadir']) and r['baseline_src'] == 'backcalc'


def test_step4_backcalc_egfr_75(result):
    r = result.loc['nothing']
    assert r['baseline_src'] == 'backcalc'
    assert abs(ckdepi_2021(r['baseline_scr_umol'], 50, False) - 75.0) < 1e-3
    assert abs(r['baseline_scr_umol'] - ckdepi_inverse(75.0, 50, False)) < 1e-9


def test_known_ckd_keeps_admission_value():
    cr = _cr([('ckd', -1, 180), ('ckd', 2, 120)])
    info = pd.DataFrame({'age_num': [50.0], 'female': [False], '_adm_d': [-2.0], '_surg_d': [0.0],
                         'rrt': [0], 'rrt_start_d': [np.nan]}, index=pd.Index(['ckd'], name='patient_id'))
    out = kdigo2026_baseline(cr, info, ckd_map={'ckd': True})
    assert out.loc['ckd', 'baseline_src'] == 'admission' and out.loc['ckd', 'baseline_scr_umol'] == 180.0


def test_select_baseline_scenarios(result):
    bl, src = select_baseline(result, 'main')
    assert (bl == result['baseline_scr_umol']).all() and (src == result['baseline_src']).all()
    bl, src = select_baseline(result, 'no_nadir')
    assert src['adm_low'] == 'admission' and bl['adm_low'] == 180.0
    assert src['rrt_undated'] == 'admission' and src['nadir_only'] == 'backcalc' and src['remote'] == 'remote'
    bl, src = select_baseline(result, 'measured_only')
    assert src['remote'] == 'remote' and src['adm_ok'] == 'admission'
    assert src['adm_low'] == 'missing' and np.isnan(bl['adm_low']) and src['nadir_only'] == 'missing'
