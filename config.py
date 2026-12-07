"""pipeline_article_2 — constants and paths. Nothing here is a result; every number in the outputs is computed."""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
# Preparation layer of THIS pipeline: raw databases -> population, KDIGO 2026 categories, trajectories.
# (A2_PREP_DIR is only for the dry run on synthetic data, see tests/make_synthetic.py.)
PREP = os.environ.get('A2_PREP_DIR', os.path.join(ROOT, 'preparation'))
POP = os.path.join(PREP, 'prepared', 'pop_all.pkl')
TRAJ = os.path.join(PREP, 'prepared', 'traj_all.pkl')

EXCH = os.path.join(ROOT, 'exchange')          # Python <-> R exchange folder
R_OUT = os.path.join(EXCH, 'r_out')            # written by r/fit_models.R
# Number of classes (decision of Louis, 19-20 Nov 2026):
#   A2_KMODE=bic (default, main analysis): K = lowest BIC among eligible K          -> results/
#   A2_KMODE=elbow (supplementary): K = elbow of the BIC curve among eligible K      -> results/supplementary_K_elbow/
K_MODE = os.environ.get('A2_KMODE', 'bic')
assert K_MODE in ('bic', 'elbow'), K_MODE
RES_MAIN = os.path.join(ROOT, 'results')
RES_ELBOW = os.path.join(RES_MAIN, 'supplementary_K_elbow')
RES = RES_MAIN if K_MODE == 'bic' else RES_ELBOW
MANUSCRIPT = os.path.join(RES_MAIN, 'manuscript')

# Main method of the paper and supplementary method (decision of Louis, 20 Nov 2026)
MAIN_METHOD, SUPP_METHOD = 'lgmm', 'lcmm'
# Clinical names of the main-analysis classes. Used only if the classes have the expected shapes (checked in
# s7_manuscript.py); otherwise the automatic shape names are kept and a warning is printed.
CLASS_LABELS = {('lgmm', 4): {1: 'Stable', 2: 'Moderate early peak', 3: 'Elevated at ICU arrival', 4: 'Severe early peak'}}

DERIV_COHORT = 'PICTURE AORTA'                 # derivation; every other cohort = validation
SETS = ['derivation', 'validation']
METHODS = ['lgmm']   # LCMM removed from the article (Louis, 27 Nov 2026); fits kept in exchange/r_out, not analysed
EARLY = False   # day 0-3 early classification (predict_early.R + s8) removed from the article (Louis, 1 Dec 2026); code kept
METHOD_LAB = {'lgmm': 'LGMM', 'lcmm': 'LCMM'}
T_MAX = 10.5                                   # days after ICU arrival
MIN_MEAS = 2                                   # creatinine values before RRT needed to enter the models
K_RANGE = list(range(1, 7))
MIN_CLASS_PCT = 5.0                            # smallest class, % of patients
MIN_APPA = 0.70                                # mean posterior probability of assignment, every class
LANDMARK = 6.5
N_BOOT = 1000
SEED = 20261115

STATE5_ORDER = ['NoAKI', 'AKI_transient', 'AKI_persistent_resolved', 'AKI_unresolved', 'AKI_recurrent',
                'AKI_secondary']
STATE5_LAB = {'NoAKI': 'No AKI', 'AKI_transient': 'Transient AKI', 'AKI_persistent_resolved': 'Persistent, resolved',
              'AKI_unresolved': 'Persistent, unresolved', 'AKI_recurrent': 'Recurrent AKI',
              'AKI_secondary': 'Secondary AKI'}
