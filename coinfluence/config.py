"""Configuration centralisée de la simulation.

Ce module rassemble tous les paramètres qui étaient auparavant des constantes
globales dispersées en tête du script monolithique. Deux modes d'usage
coexistent :

1. **Constantes de module** (``I``, ``N``, ``ETA``...) — pour un usage simple et
   pour la compatibilité avec le code historique.
2. **Dataclass :class:`SimConfig`** — pour passer explicitement une
   configuration à une fonction, ce qui rend les expériences reproductibles et
   permet d'en faire tourner plusieurs en parallèle sans effet de bord.

Exemples
--------
>>> from coinfluence.config import SimConfig, CO_TREATMENTS
>>> cfg = SimConfig(n_zones=10, n_individuals=50_000, eta=3)
>>> cfg.n_zones
10
>>> CO_TREATMENTS
['00', '10', '01', '11']

Modifier un paramètre pour toute une session :

>>> from coinfluence import config
>>> config.N = 200_000
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "CO_TREATMENTS",
    "CELLS",
    "REF_CELL",
    "ESTIMAND_REFERENCE",
    "MARGINS",
    "COLORS",
    "METHODS",
    "METHOD_PRIORS",
    "METHOD_LABELS",
    "LOCAL_METHODS",
    "SimConfig",
    "DEFAULT_CONFIG",
]

# ---------------------------------------------------------------------------
# Vocabulaire
# ---------------------------------------------------------------------------

#: Les quatre co-traitements, dans l'ordre canonique.
#: ``'ab'`` signifie « traitement A reçu = a, traitement B reçu = b ».
CO_TREATMENTS: list[str] = ["00", "10", "01", "11"]
CELLS: list[str] = CO_TREATMENTS

#: Co-traitement servant de population de référence pour l'estimande.
REF_CELL: str = "11"

# ``cell`` preserves the historical REF_CELL target; ``uniform_x`` targets
# the uniform distribution over X in [0, 1].
ESTIMAND_REFERENCE: str = "cell"

#: Tailles relatives des quatre co-traitements dans la population générée.
MARGINS: dict[str, float] = {"00": 0.25, "10": 0.25, "01": 0.25, "11": 0.25}

# ---------------------------------------------------------------------------
# Méthodes
# ---------------------------------------------------------------------------

#: Estimateurs entrant dans la comparaison globale.
#:
#: ``grouping_comodl`` et ``grouping_comodl_stirling`` sont la **même** méthode
#: sous deux priors de groupement différents. Les nommer séparément lève
#: l'ambiguïté sur la variante employée : une courbe étiquetée
#: ``grouping_comodl`` est sous prior d'intervalles, jamais sous Stirling.
METHODS: list[str] = ["naive", "dr", "homo", "simple_comodl", "grouping_comodl"]

#: Prior de groupement associé à chaque méthode CO-MODL. Toute méthode absente
#: de ce dictionnaire n'est pas une variante de CO-MODL.
METHOD_PRIORS: dict[str, str] = {
    "grouping_comodl": "interval",
    "grouping_comodl_stirling": "stirling",
}

#: Étiquettes , à employer dans les légendes et les tableaux plutôt que
#: les identifiants de code.
METHOD_LABELS: dict[str, str] = {
    "naive": "contraste naïf",
    "homo": "homogénéisation",
    "dr": "doublement robuste",
    "simple_comodl": "discrétisation MODL",
    "grouping_comodl": "CO-MODL (prior d'intervalles)",
    "grouping_comodl_stirling": "CO-MODL (prior de Stirling)",
    "dr_local": "doublement robuste local",
    "naif": "référence sans partition",
}

#: Estimateurs évalués localement. ``naif`` est la référence sans partition
#: (contraste global étalé sur toutes les zones) ; ``dr_local`` réévalue le
#: doublement robuste région par région sans réajuster les modèles.
LOCAL_METHODS: list[str] = [
    "grouping_comodl",
    "simple_comodl",
    "dr_local",
    "naif",
]

#: Couleurs des méthodes. Mutuellement distinguables, sans trois bleus.
COLORS: dict[str, str] = {
    "naive": "#d62728",
    "homo": "#2ca02c",
    "dr": "#1f77b4",
    "simple_comodl": "#ff7f0e",
    "grouping_comodl": "#9467bd",
    "grouping_comodl_stirling": "#8c564b",
    "dr_local": "#17becf",
    "naif": "#7f7f7f",
}

# ---------------------------------------------------------------------------
# Constantes de module (usage historique)
# ---------------------------------------------------------------------------

I = 10                    #: nombre de zones génératrices
N = 100_000               #: taille de population par réplication
S = 20                    #: réplications par configuration
B = 10                    #: rééchantillonnages bootstrap
CI_MODE = "normal"        #: l'intervalle de confiance est calculé directement en percentile ou en utilisant l'approcimation normale 
                          #"normal" (approximation) ou "percentile"
ALPHA = 0.2               #: concentration Dirichlet du biais
ETA = 3                   #: orientation du biais vers la réponse (0 = non orienté)
Q_MIN_REL = 0.05          #: plancher garanti q_ab(z) >= Q_MIN_REL / I (0 = aucun plancher)

MU_00 = 0.3
MU_10 = 0.3
MU_01 = 0.3
MU_11 = MU_10 + MU_01 - MU_00

POLY_DEGREE = 4           #: degré maximal des polynômes de Legendre
FINE_GRID = 20            #: points par zone pour les moyennes de surface

DELTAS = [0.0, 0.1]
LAMBDA_00_LIST = [0, 0.5, 1]
LAMBDA_10_LIST = [0, 0.5, 1]
LAMBDA_01_LIST = [0, 0.5, 1]
LAMBDA_11_LIST = [0, 0.5, 1]

LAMBDA_SWITCH = 0.2       #: seuil de commutation du doublement robuste
MIN_PER_CELL = 0
N_WORKERS = 22

PI_ZERO = 0.33            #: proportion de zones à interaction forcée nulle
X_CATEGORICAL = False     #: X pris au centre de zone plutôt qu'uniforme
ZONE_SCRAMBLE = False     #: mode diagnostic à zones permutées

#: Prior de groupement par défaut, quand aucun n'est fourni explicitement.
#: ``True``  → prior d'intervalles, fusions restreintes aux paires adjacentes
#:             et raffinement préservant la contiguïté (X numérique, ordonnée) ;
#: ``False`` → prior catégoriel de Stirling, fusions et mouvements libres
#:             (X catégorielle, sans ordre naturel).
#:
#: Préférer ``METHOD_PRIORS`` et l'argument ``prior_mode`` : ce drapeau global
#: rend la variante employée invisible dans les résultats.
COVARIATE_CONTINUOUS = True

#: Multi-départs et passes de post-optimisation de l'agglomération.
#: Ces paramètres s'appliquent à :func:`~coinfluence.estimators.comodl.agglomerate`,
#: donc aux deux priors. Sous prior d'intervalles la fusion gloutonne est
#: déterministe et ``AGGLO_N_STARTS`` est ramené à 1 en interne.
#: Mettre ``AGGLO_SPLIT_PASSES = 0`` désactive la post-optimisation.
AGGLO_N_STARTS = 5
AGGLO_SPLIT_PASSES = 3

#: Répertoire temporaire de Khiops. À adapter à la machine d'exécution ;
#: laisser ``None`` pour ne pas y toucher.
KHIOPS_TMP_DIR: str | None = None


# ---------------------------------------------------------------------------
# Configuration explicite
# ---------------------------------------------------------------------------

@dataclass
class SimConfig:
    """Paramètres d'une expérience de simulation.

    Regrouper les paramètres dans un objet plutôt que dans des variables
    globales permet de lancer plusieurs configurations dans la même session, et
    rend explicite dans la signature des fonctions ce dont elles dépendent.

    Attributes
    ----------
    n_zones : int
        Nombre de zones génératrices ``I``. La grille est régulière sur [0, 1].
    n_individuals : int
        Taille de la population simulée par réplication.
    n_replications : int
        Nombre de réplications indépendantes par configuration.
    n_bootstrap : int
        Nombre de rééchantillonnages bootstrap. Mettre ``0`` ou ``1`` désactive
        les intervalles de confiance et l'évaluation locale du signe.
    ci_mode : {'normal', 'percentile'}
        Construction de l'intervalle de confiance bootstrap.
    alpha : float
        Concentration de la loi de Dirichlet générant le biais.
    eta : float
        Exposant orientant le biais vers les zones de forte réponse. À ``0``, le
        biais est aléatoire et non dirigé ; le biais du contraste naïf n'est
        alors plus systématiquement signé.
    mu : dict of str to float
        Niveaux moyens des quatre surfaces de réponse.
    poly_degree : int
        Degré maximal des polynômes de Legendre décalés.
    ref_cell : str
        Co-traitement définissant la population de référence.
    estimand_reference : {'cell', 'uniform_x'}
        Population cible de l'estimande. ``cell`` conserve ``ref_cell`` ;
        ``uniform_x`` cible la loi uniforme sur [0, 1].
    lambda_switch : float
        Seuil de propension en deçà duquel la correction IPW est désactivée.
    pi_zero : float
        Proportion de zones où l'interaction est forcée à zéro.
    covariate_continuous : bool
        Prior de groupement de CO-MODL. Voir :data:`COVARIATE_CONTINUOUS`.
    x_categorical : bool
        Si vrai, X prend la valeur du centre de sa zone au lieu d'être tirée
        uniformément à l'intérieur.
    zone_scramble : bool
        Mode diagnostic permutant les zones, pour vérifier qu'aucune méthode
        n'exploite l'ordre de X là où elle ne le devrait pas.
    n_workers : int
        Processus parallèles pour les campagnes d'expériences.
    khiops_tmp_dir : str or None
        Répertoire temporaire imposé à Khiops.

    Examples
    --------
    >>> cfg = SimConfig(n_individuals=10_000, n_replications=5)
    >>> cfg.n_individuals
    10000
    >>> cfg.mu["11"] == cfg.mu["10"] + cfg.mu["01"] - cfg.mu["00"]
    True
    """

    n_zones: int = I
    n_individuals: int = N
    n_replications: int = S
    n_bootstrap: int = B
    ci_mode: str = CI_MODE
    alpha: float = ALPHA
    eta: float = ETA
    mu: dict[str, float] = field(
        default_factory=lambda: {
            "00": MU_00, "10": MU_10, "01": MU_01, "11": MU_11,
        }
    )
    poly_degree: int = POLY_DEGREE
    fine_grid: int = FINE_GRID
    ref_cell: str = REF_CELL
    estimand_reference: str = ESTIMAND_REFERENCE
    margins: dict[str, float] = field(default_factory=lambda: dict(MARGINS))
    lambda_switch: float = LAMBDA_SWITCH
    pi_zero: float = PI_ZERO
    covariate_continuous: bool = COVARIATE_CONTINUOUS
    x_categorical: bool = X_CATEGORICAL
    zone_scramble: bool = ZONE_SCRAMBLE
    n_workers: int = N_WORKERS
    khiops_tmp_dir: str | None = KHIOPS_TMP_DIR

    def __post_init__(self) -> None:
        if self.ci_mode not in ("normal", "percentile"):
            raise ValueError(
                f"ci_mode doit valoir 'normal' ou 'percentile', reçu "
                f"{self.ci_mode!r}"
            )
        if self.ref_cell not in CO_TREATMENTS:
            raise ValueError(
                f"ref_cell doit être l'un de {CO_TREATMENTS}, reçu "
                f"{self.ref_cell!r}"
            )
        if self.estimand_reference not in ("cell", "uniform_x"):
            raise ValueError(
                "estimand_reference doit valoir 'cell' ou 'uniform_x', reçu "
                f"{self.estimand_reference!r}"
            )
        if not 0.0 <= self.pi_zero < 1.0:
            raise ValueError(f"pi_zero doit être dans [0, 1[, reçu {self.pi_zero}")

    def describe(self) -> str:
        """Résumé lisible de la configuration, utile en tête de sortie.

        Returns
        -------
        str
            Une ligne récapitulant les paramètres structurants.

        Examples
        --------
        >>> print(SimConfig(n_zones=5).describe())  # doctest: +ELLIPSIS
        I=5 zones | N=... | S=... | B=... | eta=... | ref=C11 | prior=intervalles
        """
        prior = "intervalles" if self.covariate_continuous else "Stirling"
        return (
            f"I={self.n_zones} zones | N={self.n_individuals:,} | "
            f"S={self.n_replications} | B={self.n_bootstrap} | "
            f"eta={self.eta} | ref="
            f"{'uniforme sur X' if self.estimand_reference == 'uniform_x' else f'C{self.ref_cell}'} | "
            f"prior={prior}"
        )


#: Configuration par défaut, construite à partir des constantes de module.
DEFAULT_CONFIG = SimConfig()