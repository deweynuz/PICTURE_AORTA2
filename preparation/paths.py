#!/usr/bin/env python3
"""
config.py — single place that defines where the raw data lives and where the
pipeline writes its outputs.

The pipeline READS the raw databases in place (never modifies them) and
WRITES everything (caches, prepared tables, funnel logs) inside this pipeline/
folder only. Nothing is ever written into the raw data folders.

Path resolution is portable: each cohort's raw directory is resolved by trying
a list of candidate locations. Set the environment variable A2_WORK_ROOT to the
folder that contains the raw data folders (see README.md, Data).
"""
import os

# ── This pipeline folder (all outputs go under here) ──────────────────────────
PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR    = os.path.join(PIPELINE_DIR, 'cache')
PREPARED_DIR = os.path.join(PIPELINE_DIR, 'prepared')
FUNNEL_DIR   = os.path.join(PIPELINE_DIR, 'funnel_logs')
RESULTS_DIR  = os.path.join(PIPELINE_DIR, 'results')          # figures + analysis tables
for _d in (CACHE_DIR, PREPARED_DIR, FUNNEL_DIR, RESULTS_DIR):
    os.makedirs(_d, exist_ok=True)

# ── Candidate roots that contain the data folders ─────────────────────────
_WORK_ROOTS = []
# 1. explicit setting (any machine):  A2_WORK_ROOT = the folder that contains AKI_AORTA, MIMICIV, eICU, AMSTERDAM, SICdb
if os.environ.get("A2_WORK_ROOT"):
    _WORK_ROOTS.append(os.environ["A2_WORK_ROOT"])
# 2. default tree: <root>/AKI_AORTA/PICTURE AORTA/<this repository>/preparation -> <root> is 4 levels up
_WORK_ROOTS.append(os.path.abspath(os.path.join(PIPELINE_DIR, *[os.pardir] * 4)))


def _resolve(*relative_candidates):
    """Return the first existing absolute path built from any work root × any
    relative candidate. Raises if none found so failures are loud, not silent."""
    tried = []
    for root in _WORK_ROOTS:
        for rel in relative_candidates:
            p = os.path.join(root, rel)
            tried.append(p)
            if os.path.exists(p):
                return p
    raise FileNotFoundError(
        "Could not locate raw data. Tried:\n  " + "\n  ".join(tried))


# ── Per-cohort raw directories ────────────────────────────────────────────────
# Each value is the directory that directly contains that cohort's raw files.
class _LazyRaw(dict):
    """pipeline_article1: resolve a cohort's raw directory only when it is used, so a
    machine that holds only some of the databases can still run the steps
    it has (the error stays loud for the cohort actually requested)."""
    _CANDIDATES = {
        'pa':        ("AKI_AORTA/PICTURE AORTA", "PICTURE AORTA"),
        'mimic':     ("MIMICIV/physionet.org/files/mimiciv/3.1",),
        'eicu':      ("eICU/physionet.org/files/eicu-crd/2.0",),
        'sicdb':     ("SICdb/physionet.org/files/sicdb/1.0.8",),
        'amsterdam': ("AMSTERDAM",),
    }

    def __missing__(self, key):
        p = _resolve(*self._CANDIDATES[key])
        self[key] = p
        return p


RAW = _LazyRaw()

# Human-readable cohort labels + display order (derivation first)
COHORT_LABELS = {
    'pa':        'PICTURE AORTA',
    'mimic':     'MIMIC-IV',
    'eicu':      'eICU',
    'amsterdam': 'Amsterdam',
    'sicdb':     'SICdb',
}
COHORT_ORDER = ['pa', 'mimic', 'eicu', 'amsterdam', 'sicdb']


if __name__ == '__main__':
    print("Pipeline dir:", PIPELINE_DIR)
    print("\nResolved raw data directories:")
    for k in COHORT_ORDER:
        print(f"  {k:10s} -> {RAW[k]}")
