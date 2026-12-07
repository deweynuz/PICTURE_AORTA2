"""
definitions/config.py — paramètres des définitions rénales de l'article 1 (KDIGO 2026).

``DefinitionConfig.main()`` est la règle principale (décisions de Louis du 2026-11-05). Les autres
valeurs des paramètres ne servent qu'aux scénarios de ``config/scenarios.py``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace, asdict
from typing import Literal, Optional, Tuple

# ── Chemins (lecture seule de prepared/, écriture dans results/_engine_check/) ──
DEFINITIONS_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.path.dirname(DEFINITIONS_DIR)
PREPARED_DIR = os.path.join(PIPELINE_DIR, 'prepared')
CHECK_DIR = os.path.join(PIPELINE_DIR, 'results', '_engine_check')
TRAJ_PKL = os.path.join(PREPARED_DIR, 'traj_all.pkl')
POP_PKL = os.path.join(PREPARED_DIR, 'pop_all.pkl')

# ── Constantes ──────────────────────────────────────────────────────────────────
UMOL_PER_MGDL = 88.42
TRAJ_MAX_D = 10.5          # trajectoire conservée de t0 à t0 + 10,5 j

# Grille principale de l'article 1 v2 (PROMPT_article1_v2 §3.6, décisions du 2026-11-05)
STATE5_ORDER = ['NoAKI', 'AKI_transient', 'AKI_persistent_resolved', 'AKI_unresolved',
                'AKI_recurrent', 'AKI_secondary']
ONSET_ORDER = ['none', 'primary', 'secondary']
COURSE_ORDER = ['transient', 'persistent']
RESOLUTION_ORDER = ['resolved', 'unresolved', 'not_applicable']


@dataclass(frozen=True)
class DefinitionConfig:
    name: str = "main"

    # Fenêtre de fin de première semaine (jours continus, bornes incluses) : décrit la disponibilité
    # d'un prélèvement (eval_n, eval_available) ; n'entre pas dans le classement
    eval_window_days: Tuple[float, float] = (6.5, 10.5)
    # Axe de temps de la borne primaire / secondaire (F3) :
    #   "elapsed" = jours écoulés depuis t0 ;
    #   "pod"     = jours post-opératoires calendaires (colonne `pod` de la trajectoire)
    time_axis: Literal["elapsed", "pod"] = "elapsed"
    eval_window_pod: Tuple[int, int] = (7, 10)

    # Critère d'AKI et stades (KDIGO 2026, Tables 1 et 6)
    abs_criterion_umol: float = 26.5
    abs_window_hours: Optional[float] = 48.0   # minimum glissant des 48 h précédentes
    abs_reference: Literal["prior_min_in_window", "baseline"] = "prior_min_in_window"
    rel_criterion: float = 1.5
    stage2_ratio: float = 2.0
    stage3_ratio: float = 3.0
    stage3_abs_umol: float = 353.6
    stage3_abs_requires_rise: bool = True

    # ── KDIGO 2026 / article 1 v2 (PROMPT_article1_v2 §3 ; décisions du 2026-11-05) ────
    # Axe 1 : début primaire si premier critère < secondary_from_d, secondaire sinon (F10)
    secondary_from_d: float = 6.5
    # Axe 2 (Table 7) : durée = délai du début à la résolution (< 1,2 ×) ; transitoire si ≤ 48 h,
    # persistante sinon ; une AKI non résolue est persistante (décision du 2026-11-05 soir)
    transient_max_h: float = 48.0
    # Durée censurée (AKI non résolue à la dernière mesure) : persistante (défaut) ; alternatives F6 :
    # classée par la durée observée jusqu'à la sortie / au décès ou jusqu'au dernier prélèvement
    censored_duration_rule: Literal["persistent", "observed_to_exit", "observed_to_last_sample",
                                    "exclude"] = "persistent"
    # Axe 3 (Table 10) : résolution = PREMIÈRE créatinine < resolution_ratio × baseline, critère
    # inactif, observée avant resolution_deadline_d (F4) ; pas de résolution partielle
    resolution_ratio: float = 1.2
    resolution_deadline_d: float = 10.5
    # Récurrence (PP 1.5.1) : nouvel épisode = critère à nouveau actif après une résolution
    # EER (F7) : créatinines censurées à partir de rrt_start_d (datée : ≥ ; non datée : instant
    # de la créatinine maximale, qui est conservée, censure strictement après)
    rrt_rule_v2: Literal["censor", "exclude"] = "censor"
    rrt_undated_rule: Literal["max_scr", "uncensored", "exclude"] = "max_scr"
    # Inclusion (F9)
    inclusion_rule: Literal["min2_d0_d10", "followup_48h"] = "min2_d0_d10"
    # Décès avant J7 (F8) : gardés ; l'exclusion est un filtre de population
    early_death_rule: Literal["keep", "exclude"] = "keep"

    @classmethod
    def main(cls) -> "DefinitionConfig":
        """Règle principale de l'article 1 v2 (décisions de Louis du 2026-11-05) : KDIGO 2026 tel
        qu'écrit — critère d'AKI (Table 1) à tout instant de J0 à J10,5 ; épisodes ; début
        primaire < 6,5 j / secondaire ≥ 6,5 j ; durée transitoire ≤ 48 h / persistante (Table 7),
        censurée → durée observée jusqu'à la sortie ; résolution = première sCr < 1,2 × (Table 10,
        complète seulement) ; récurrence = critère actif après résolution (PP 1.5.1) ; EER censurée
        à sa date (ou à la sCr maximale si non datée), C3, persistante, non résolue."""
        return cls()

    def with_(self, **kw) -> "DefinitionConfig":
        return replace(self, **kw)

    def as_dict(self) -> dict:
        return asdict(self)
