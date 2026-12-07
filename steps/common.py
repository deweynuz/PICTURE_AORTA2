"""Shared helpers for the article 2 analysis steps."""
import hashlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def out_dir(*parts):
    d = os.path.join(C.RES, *parts)
    os.makedirs(d, exist_ok=True)
    return d


def md_table(df, index=True):
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    rows = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in d.iterrows():
        rows.append('| ' + ' | '.join('—' if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r.values) + ' |')
    return '\n'.join(rows)


def save(df, folder, name, index=True):
    d = out_dir(folder)
    df.to_csv(os.path.join(d, name + '.csv'), index=index)
    with open(os.path.join(d, name + '.md'), 'w', encoding='utf-8') as f:
        f.write(md_table(df, index=index) + '\n')


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0, c - h), min(1, c + h))


def load_key():
    return pd.read_csv(os.path.join(C.EXCH, 'key.csv'), dtype={'patient_id': str})


def load_pop():
    """Population (preparation/prepared) joined to the article 2 key (uid, set). One row per included patient."""
    pop = pd.read_pickle(C.POP)
    pop['patient_id'] = pop['patient_id'].astype(str)
    return load_key().merge(pop, on=['cohort', 'patient_id'], how='left', validate='1:1')


def load_traj():
    return pd.read_csv(os.path.join(C.EXCH, 'traj_for_R.csv'))


def r_file(kind, *parts):
    return os.path.join(C.R_OUT, kind + '_' + '_'.join(str(p) for p in parts) + '.csv')


def load_pprob(set_, method, k, frozen=False):
    """Posterior probabilities written by R. frozen=True: derivation model applied to the validation patients."""
    f = r_file('frozen', method, f'K{k}') if frozen else r_file('pprob', set_, method, f'K{k}')
    return pd.read_csv(f)


def load_curves(set_, method, k):
    return pd.read_csv(r_file('curves', set_, method, f'K{k}'))
