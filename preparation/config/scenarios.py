"""
config/scenarios.py — scénarios de l'article 1 v2 : les degrés de liberté F1–F10 de l'atlas de
fragilité (PROMPT_article1_v2 §5.1). Chaque scénario hérite de ``main`` et ne change qu'un
paramètre du moteur, ou déclare un filtre de population / une sélection de baseline appliqués
en aval (analysis/), le moteur ne connaissant que la configuration des définitions.

    from config.scenarios import SCENARIOS, FREEDOMS
    cfg = SCENARIOS['F4_res_1_5'].cfg
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Optional

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from definitions.config import DefinitionConfig  # noqa: E402

MAIN = DefinitionConfig.main()


@dataclass(frozen=True)
class Scenario:
    name: str
    freedom: str                              # F1..F10, P2..P3 ou 'main'
    cfg: DefinitionConfig
    description: str
    population: Optional[str] = None          # filtre appliqué en aval (analysis/article1/_population.py)
    baseline: str = 'main'                    # 'main' | 'no_nadir' | 'measured_only' | 'backcalc_all'
    cohorts_excluded: tuple = field(default_factory=tuple)


def _s(name, freedom, description, population=None, baseline='main', cohorts_excluded=(), **cfg_kw):
    return Scenario(name=name, freedom=freedom, cfg=MAIN.with_(name=name, **cfg_kw),
                    description=description, population=population, baseline=baseline,
                    cohorts_excluded=tuple(cohorts_excluded))


FREEDOMS = {
    'F1': "baseline (hiérarchie KDIGO 2026)",
    'F2': "critère absolu (hausse ≥ 26,5 µmol/L)",
    'F3': "fenêtre / axe de temps",
    'F4': "seuil et horizon de résolution",
    'F5': "patients sans créatinine après J7",
    'F6': "durée censurée (AKI active à la dernière mesure)",
    'F7': "EER",
    'F8': "décès avant J7",
    'F9': "inclusion",
    'F10': "borne primaire / secondaire",
}

SCENARIOS = {s.name: s for s in [
    _s('main', 'main', "toutes les règles du §3 (décisions du 2026-11-05)"),
    # F1 — baseline (sélection de colonne, appliquée par la couche d'analyse)
    _s('F1_no_nadir', 'F1', "ambulatoire → admission quel que soit le DFG → rétro-calcul", baseline='no_nadir'),
    _s('F1_measured_only', 'F1', "étapes 1–2 seulement, autres patients exclus", baseline='measured_only'),
    _s('F1_backcalc_all', 'F1', "rétro-calcul CKD-EPI (DFG 75) pour tous", baseline='backcalc_all'),
    # F2 — critère absolu
    _s('F2_abs_vs_baseline', 'F2', "hausse ≥ 26,5 µmol/L mesurée vs baseline (pas de minimum glissant)",
       abs_window_hours=None, abs_reference='baseline'),
    _s('F2_rel_only', 'F2', "critère relatif seul (≥ 1,5 ×)", abs_criterion_umol=float('inf')),
    # F3 — axe de temps
    _s('F3_pod', 'F3', "jours post-opératoires calendaires (PA, MIMIC-IV, eICU)",
       time_axis='pod', cohorts_excluded=('Amsterdam', 'SICdb')),
    # F4 — résolution
    _s('F4_res_1_5', 'F4', "résolution = première sCr < 1,5 ×", resolution_ratio=1.5),
    _s('F4_res_1_1', 'F4', "résolution = première sCr < 1,1 ×", resolution_ratio=1.1),
    _s('F4_deadline_7', 'F4', "résolution observée avant 7,0 j seulement", resolution_deadline_d=7.0),
    # F5 — sans créatinine dans la fenêtre J7 (filtre)
    _s('F5_strict_window', 'F5', "patients sans sCr entre 6,5 et 10,5 j exclus", population='strict_window'),
    # F6 — durée censurée
    _s('F6_observed_to_exit', 'F6', "AKI non résolue classée par la durée observée jusqu'à la sortie",
       censored_duration_rule='observed_to_exit'),
    _s('F6_last_sample', 'F6', "AKI non résolue classée par la durée observée jusqu'au dernier prélèvement",
       censored_duration_rule='observed_to_last_sample'),
    _s('F6_exclude', 'F6', "AKI censurées exclues", population='exclude_censored_duration',
       censored_duration_rule='exclude'),
    # F7 — EER
    _s('F7_rrt_exclude', 'F7', "patients dialysés exclus", population='exclude_rrt', rrt_rule_v2='exclude'),
    _s('F7_undated_uncensored', 'F7', "EER non datée : trajectoire non censurée", rrt_undated_rule='uncensored'),
    _s('F7_undated_exclude', 'F7', "EER non datée : patients exclus", population='exclude_rrt_undated',
       rrt_undated_rule='exclude'),
    _s('F7_dated_cohorts', 'F7', "cohortes avec EER datée seulement",
       cohorts_excluded=('PICTURE AORTA', 'SICdb')),
    # F8 — décès avant J7
    _s('F8_exclude_early_deaths', 'F8', "décès avant 6,5 j exclus", population='exclude_early_deaths',
       early_death_rule='exclude'),
    # F9 — inclusion
    _s('F9_followup_48h', 'F9', "≥ 1 sCr après 48 h ou décès < 48 h", population='followup_48h',
       inclusion_rule='followup_48h'),
    # F10 — borne primaire / secondaire
    _s('F10_secondary_7', 'F10', "secondaire si début ≥ 7,0 j", secondary_from_d=7.0),
    _s('F10_secondary_5', 'F10', "secondaire si début ≥ 5,0 j", secondary_from_d=5.0),
    # P — composition de la population (case mix) : pas un choix de définition, un sous-groupe
    # (P1 « sans PICTURE AORTA » retiré le 14 nov. 2026 : redondant avec P3 depuis la correction de l'urgence)
    _s('P2_emergency_only', 'P2', "chirurgie en urgence seulement", population='emergency_only'),
    _s('P3_elective_only', 'P3', "chirurgie programmée seulement", population='elective_only'),
]}

ONE_AT_A_TIME = [k for k, v in SCENARIOS.items() if v.freedom.startswith('F')]
CASE_MIX = [k for k, v in SCENARIOS.items() if v.freedom.startswith('P')]
