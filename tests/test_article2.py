"""Unit tests of the article 2 pipeline (no patient data needed)."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'steps'))
sys.path.insert(0, os.path.join(ROOT, 'tests'))
import s1_export  # noqa: E402
import s2_select_k as s2  # noqa: E402
import s3_classes as s3  # noqa: E402
import s4_validation as s4  # noqa: E402
import s5_concordance as s5  # noqa: E402
import s6_phenotype as s6  # noqa: E402
from common import C, wilson  # noqa: E402


def sel(bic, pct=None, appa=None, conv=None):
    n = len(bic)
    return pd.DataFrame({'K': range(1, n + 1), 'BIC': bic, 'conv': conv or [1] * n,
                         'pct_min': pct or [100] + [20] * (n - 1), 'appa_min': appa or [1] + [0.9] * (n - 1)})


def test_elbow_on_a_clear_bend():
    assert s2.elbow_k([1, 2, 3, 4, 5, 6], [1000, 600, 400, 390, 385, 382]) == 3


def test_elbow_is_never_beyond_the_minimum_bic():
    assert s2.elbow_k([1, 2, 3, 4, 5, 6], [1000, 600, 400, 420, 450, 500]) <= 3


def test_no_elbow_on_a_straight_line_gives_minimum_bic():
    assert s2.elbow_k([1, 2, 3, 4], [400, 300, 200, 100]) == 4


def test_bic_minimal_at_one_class():
    assert s2.select_k(sel([100, 120, 130]))['K_selected'] == 1


def test_selection_takes_the_elbow_when_eligible():
    r = s2.select_k(sel([1000, 600, 400, 390, 385, 382]))
    assert r['K_selected'] == 3 and r['K_elbow'] == 3 and r['K_min_bic_eligible'] == 6


def test_selection_steps_down_when_elbow_class_too_small():
    r = s2.select_k(sel([1000, 600, 400, 390, 385, 382], pct=[100, 30, 3, 3, 3, 3]))
    assert r['K_selected'] == 2 and 3 not in r['eligible']


def test_selection_steps_down_when_appa_too_low():
    r = s2.select_k(sel([1000, 600, 400, 390], appa=[1, 0.9, 0.65, 0.9]))
    assert r['K_selected'] == 2


def test_selection_ignores_non_converged_models():
    r = s2.select_k(sel([1000, 600, 100, 390], conv=[1, 1, 2, 1]))
    assert 3 not in r['eligible'] and r['K_selected'] in (2, 4)


def curves(shapes):
    t = np.arange(0, 10.75, 0.25)
    return pd.concat([pd.DataFrame({'dt_d': t, 'class': i + 1, 'pred': f(t)}) for i, f in enumerate(shapes)])


SHAPES = [lambda t: 1 + 1.5 * (1 - np.exp(-t / 1.5)),            # rise without recovery
          lambda t: 1 + 0 * t,                                     # stable
          lambda t: 1 + 0.9 * np.exp(-((t - 1.5) / 1.5) ** 2)]     # early peak with recovery


def test_classes_are_ordered_by_day7_ratio_and_named_from_shape():
    od = s3.order_classes(curves(SHAPES))
    assert list(od['class_r']) == [2, 3, 1] and list(od['class']) == [1, 2, 3]
    assert 'Stable' in od['name'].iloc[0] and 'Early peak' in od['name'].iloc[1] and 'recovery' in od['name'].iloc[1]
    assert 'Progressive rise' in od['name'].iloc[2]
    again = s3.order_classes(curves(SHAPES).sample(frac=1, random_state=3))
    assert list(again['class_r']) == list(od['class_r'])


def test_assignment_follows_the_new_order():
    od = s3.order_classes(curves(SHAPES))
    pp = pd.DataFrame({'uid': [1, 2], 'class': [1, 2], 'prob1': [.9, .1], 'prob2': [.05, .8], 'prob3': [.05, .1]})
    a = s3.assign(pp, od, 3)
    assert list(a['class']) == [3, 1] and np.allclose(a['prob'], [.9, .8])


def test_hungarian_matching_pairs_identical_curves():
    a = curves(SHAPES)
    b = curves([SHAPES[2], SHAPES[0], SHAPES[1]])
    pairs, _ = s4.match_curves(a, b)
    assert {(x, y) for x, y, _ in pairs} == {(1, 2), (2, 3), (3, 1)} and max(d for *_, d in pairs) < 1e-12


def test_agreement_is_one_for_identical_partitions_and_near_zero_for_random():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 3, 400)
    g = s5.agreement(x, (x + 1) % 3, n_boot=50)
    assert abs(g['ari'] - 1) < 1e-12 and abs(g['nmi'] - 1) < 1e-12
    g = s5.agreement(x, rng.integers(0, 4, 400), n_boot=50)
    assert abs(g['ari']) < 0.05 and g['ari_lo'] <= g['ari'] <= g['ari_hi']


def test_wilson_interval():
    lo, hi = wilson(10, 100)
    assert abs(lo - 0.0552) < 1e-3 and abs(hi - 0.1744) < 1e-3


def test_landmark_keeps_patients_alive_and_in_hospital_at_day_6_5():
    p = pd.DataFrame({'death_d': [np.nan, 3, 8, np.nan], 'discharge_d': [np.nan, np.nan, np.nan, 4]})
    assert list(s6.landmark_mask(p)) == [True, False, True, False]


def test_export_sends_no_identifier_and_no_kdigo_variable_to_r(tmp_path):
    import make_synthetic
    make_synthetic.main(str(tmp_path), n_per=(40, 30, 30, 20, 20))
    pop = pd.read_pickle(tmp_path / 'prepared' / 'pop_all.pkl')
    traj = pd.read_pickle(tmp_path / 'prepared' / 'traj_all.pkl')
    t, key, excluded, knots = s1_export.build(pop, traj)
    assert list(t.columns) == ['uid', 'set', 'dt_d', 'scr_norm']
    assert t.groupby('uid').size().min() >= C.MIN_MEAS and t['dt_d'].between(0, C.T_MAX).all()
    assert len(key) + len(excluded) == len(pop) and key['uid'].is_unique
    assert set(key.loc[key['set'] == 'derivation', 'cohort']) == {C.DERIV_COHORT}
    # creatinine values after RRT start never reach the model
    full = traj.merge(key, on=['cohort', 'patient_id'])
    assert len(t) == int(((~full['rrt_censored']) & full['dt_d'].between(0, C.T_MAX)).sum())
    # knots come from the derivation measurement times only
    q = t.loc[t['set'] == 'derivation', 'dt_d'].quantile([1 / 3, 2 / 3]).round(4).tolist()
    assert list(knots['value'][:2]) == q


def test_clinical_names_only_when_shapes_match():
    import s7_manuscript as s7
    good = pd.DataFrame({'class': [1, 2, 3, 4], 'peak': [1.2, 2.1, 2.0, 3.9], 'peak_day': [0, 2.0, 0, 2.8],
                         'ratio_d0': [1.2, 1.5, 2.0, 1.5]})
    assert s7.shape_ok(good)
    bad = good.copy(); bad.loc[3, 'peak'] = 2.5          # no severe class any more
    assert not s7.shape_ok(bad)
