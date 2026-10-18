"""Co-influence de traitements : mesurer et localiser l'interaction en uplift.

Le paquet estime l'interaction additive entre deux traitements binaires lorsque
les groupes observés ne décrivent pas la même population, situation courante dès
que des règles de ciblage déterminent qui reçoit quoi.

Organisation
------------
``config``
    Paramètres, vocabulaire, couleurs.
``criterion``
    Le critère bayésien de longueur de description, sans dépendance aux données.
``dgp``
    Génération synthétique à vérité connue.
``estimators``
    Contraste naïf, homogénéisation, doublement robuste, discrétisation MODL,
    CO-MODL.
``evaluation``
    Métriques globales et locales.
``pipeline``
    Orchestration d'un scénario et d'une campagne.
``viz``
    Figures de diagnostic et de résultats.

Prise en main
-------------
>>> import numpy as np
>>> from coinfluence.dgp import make_scenario, true_global_delta
>>> from coinfluence.estimators import estimate_naive
>>> rng = np.random.default_rng(0)
>>> lambdas = {c: 0.8 for c in ["00", "10", "01", "11"]}
>>> truth, pi, rho, df = make_scenario(0.1, lambdas, rng, n=20000, I=10)
>>> abs(true_global_delta(truth, rho, 10) - 0.1) < 1e-9
True
"""

__version__ = "1.0.0"

from . import config
from .config import (
    SimConfig, CO_TREATMENTS, REF_CELL, ESTIMAND_REFERENCE, METHODS,
    LOCAL_METHODS,
)

__all__ = [
    "__version__", "config", "SimConfig", "CO_TREATMENTS", "REF_CELL",
    "ESTIMAND_REFERENCE",
    "METHODS", "LOCAL_METHODS",
]