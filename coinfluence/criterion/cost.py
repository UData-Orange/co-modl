"""Critère de longueur de description de CO-MODL.

Ce module implémente le cœur mathématique de la méthode : le coût
d'un modèle décrivant une table d'effectifs par co-traitement.

"""

from __future__ import annotations

import math
from typing import Sequence

from .partitions import PARTITIONS, STIRLING_4, CELL_NAME

__all__ = [
    "CountTable",
    "log_factorial",
    "log_binom",
    "criterion_partition",
    "is_partition_supported",
    "best_partition",
    "partition_cost",
    "delta_pooled",
    "merge_counts",
    "subtract_counts",
    "empty_counts",
    "log_stirling2_table",
    "log_interval_prior",
]

#: Type d'une table d'effectifs : ``{valeur de Y: {nom de co-traitement: n}}``.
CountTable = dict


def log_factorial(n: float) -> float:
    """Logarithme de la factorielle, par la fonction gamma.

    Passe par ``lgamma`` pour rester exact sur de grands effectifs, là où
    ``log(factorial(n))`` déborderait.

    Parameters
    ----------
    n : float
        Entier positif ou nul.

    Returns
    -------
    float
        ``log(n!)``.

    Examples
    --------
    >>> round(log_factorial(5), 6) == round(math.log(120), 6)
    True
    >>> log_factorial(0)
    0.0
    """
    return math.lgamma(n + 1)


def log_binom(n: float, k: float) -> float:
    """Logarithme du coefficient binomial, avec bornage de ``k``.

    ``k`` est arrondi puis ramené dans ``[0, n]``, ce qui évite les ``nan`` sur
    les appels limites du prior d'intervalle.

    Parameters
    ----------
    n : float
        Effectif total.
    k : float
        Nombre de succès.

    Returns
    -------
    float
        ``log(C(n, k))``.

    Examples
    --------
    >>> round(log_binom(5, 2), 6) == round(math.log(10), 6)
    True
    >>> log_binom(5, -1) == log_binom(5, 0)
    True
    """
    k = int(round(k))
    k = min(max(k, 0), int(round(n)))
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def empty_counts() -> CountTable:
    """Table d'effectifs vide, tous co-traitements à zéro.

    Returns
    -------
    dict
        La table neutre pour :func:`merge_counts`.

    Examples
    --------
    >>> t = empty_counts()
    >>> t[0]["C00"], t[1]["C11"]
    (0, 0)
    """
    names = list(CELL_NAME.values())
    return {y: {name: 0 for name in names} for y in (0, 1)}


def criterion_partition(
    counts: CountTable, partition: Sequence[set[str]]
) -> float:
    """Coût en nats d'une partition des co-traitements sur une table donnée.

    Calcule le contenu du crochet du critère global : le prior sur le nombre de
    blocs, le prior sur la partition sachant ce nombre, puis pour chaque bloc le
    code de Bernoulli exact.

    Parameters
    ----------
    counts : dict
        Table d'effectifs ``{y: {nom: n}}``.
    partition : sequence of set of str
        La partition à évaluer.

    Returns
    -------
    float
        Le coût, en nats. Plus il est faible, mieux la partition décrit les
        données au regard de sa complexité.

    Examples
    --------
    >>> counts = {0: {"C00": 50, "C01": 50, "C10": 50, "C11": 50},
    ...           1: {"C00": 50, "C01": 50, "C10": 50, "C11": 50}}
    >>> trivial = criterion_partition(counts, [{"C00", "C01", "C10", "C11"}])
    >>> full = criterion_partition(
    ...     counts, [{"C00"}, {"C01"}, {"C10"}, {"C11"}])
    >>> trivial < full   # sans signal, la partition triviale est moins chère
    True
    """
    crit = math.log(4.0) + math.log(STIRLING_4[len(partition)])
    for block in partition:
        n1 = sum(counts[1].get(name, 0) for name in block)
        n0 = sum(counts[0].get(name, 0) for name in block)
        n = n0 + n1
        crit += (
            math.log(n + 1)
            + log_factorial(n) - log_factorial(n0) - log_factorial(n1)
        )
    return crit


def is_partition_supported(
    counts: CountTable, partition: Sequence[set[str]]
) -> bool:
    """Vérifie qu'aucun bloc de la partition n'est vide sur cette table.

    Un bloc sans aucune observation n'a pas de taux estimable ; la partition
    correspondante est écartée de la comparaison plutôt que de produire une
    division par zéro.

    Parameters
    ----------
    counts : dict
        Table d'effectifs.
    partition : sequence of set of str
        La partition à tester.

    Returns
    -------
    bool
        ``True`` si tous les blocs sont peuplés.

    Examples
    --------
    >>> counts = {0: {"C00": 10, "C01": 0, "C10": 5, "C11": 5},
    ...           1: {"C00": 2, "C01": 0, "C10": 1, "C11": 1}}
    >>> is_partition_supported(counts, [{"C01"}, {"C00", "C10", "C11"}])
    False
    >>> is_partition_supported(counts, [{"C00", "C01"}, {"C10", "C11"}])
    True
    """
    for block in partition:
        n = sum(
            counts[0].get(name, 0) + counts[1].get(name, 0) for name in block
        )
        if n == 0:
            return False
    return True


def best_partition(counts: CountTable) -> list[set[str]]:
    """Partition de coût minimal parmi les quinze, sur une table donnée.

    L'énumération est exhaustive : c'est le seul niveau du modèle où aucune
    heuristique n'intervient. Les partitions comportant un bloc vide sont
    écartées.

    Parameters
    ----------
    counts : dict
        Table d'effectifs.

    Returns
    -------
    list of set of str
        La partition retenue. Si aucune partition n'est supportée — cas d'une
        table entièrement vide — la partition triviale est retournée par défaut.

    Examples
    --------
    >>> counts = {0: {"C00": 100, "C01": 100, "C10": 100, "C11": 100},
    ...           1: {"C00": 100, "C01": 100, "C10": 100, "C11": 100}}
    >>> len(best_partition(counts))   # aucun signal : un seul bloc
    1
    """
    candidates = [
        (n_blocks, part) for n_blocks, part in PARTITIONS
        if is_partition_supported(counts, part)
    ]
    if not candidates:
        return PARTITIONS[0][1]
    return min(
        candidates, key=lambda item: criterion_partition(counts, item[1])
    )[1]


def partition_cost(counts: CountTable) -> float:
    """Coût de la meilleure partition sur une table, noté ``cm(h)`` dans l'article.

    C'est la quantité minimisée localement lors de l'agglomération : le coût
    d'une partie de la partition de X est le coût de sa meilleure partition de
    co-traitements.

    Parameters
    ----------
    counts : dict
        Table d'effectifs de la partie.

    Returns
    -------
    float
        Le coût en nats.

    Examples
    --------
    >>> counts = {0: {"C00": 10, "C01": 10, "C10": 10, "C11": 10},
    ...           1: {"C00": 10, "C01": 10, "C10": 10, "C11": 10}}
    >>> partition_cost(counts) > 0
    True
    """
    return criterion_partition(counts, best_partition(counts))


def delta_pooled(
    counts: CountTable, partition: Sequence[set[str]]
) -> float | None:
    """Interaction additive recomposée sur les taux poolés d'une partition.

    Chaque co-traitement reçoit le taux de son bloc, puis la double différence
    ``p11 - p10 - p01 + p00`` est appliquée à ces taux poolés.

    Parameters
    ----------
    counts : dict
        Table d'effectifs.
    partition : sequence of set of str
        La partition retenue.

    Returns
    -------
    float or None
        L'interaction estimée, ou ``None`` si un bloc est vide et que son taux
        n'est donc pas défini.

    Examples
    --------
    >>> counts = {0: {"C00": 90, "C01": 80, "C10": 80, "C11": 60},
    ...           1: {"C00": 10, "C01": 20, "C10": 20, "C11": 40}}
    >>> full = [{"C00"}, {"C01"}, {"C10"}, {"C11"}]
    >>> round(delta_pooled(counts, full), 3)
    0.1
    >>> delta_pooled(counts, [{"C00", "C01", "C10", "C11"}])
    0.0
    """
    rate: dict[str, float | None] = {}
    for block in partition:
        n1 = sum(counts[1].get(name, 0) for name in block)
        n0 = sum(counts[0].get(name, 0) for name in block)
        n = n0 + n1
        value = (n1 / n) if n > 0 else None
        for name in block:
            rate[name] = value

    if any(rate.get(name) is None for name in CELL_NAME.values()):
        return None

    return rate["C11"] - rate["C10"] - rate["C01"] + rate["C00"]


def merge_counts(left: CountTable, right: CountTable) -> CountTable:
    """Somme terme à terme de deux tables d'effectifs.

    C'est l'opération de fusion de deux parties de la partition de X : les
    effectifs sont mis en commun avant de rechercher la meilleure partition de
    co-traitements sur la table résultante.

    Parameters
    ----------
    left, right : dict
        Les deux tables à fusionner.

    Returns
    -------
    dict
        La table fusionnée.

    Examples
    --------
    >>> a = {0: {"C00": 1, "C01": 2, "C10": 3, "C11": 4},
    ...      1: {"C00": 5, "C01": 6, "C10": 7, "C11": 8}}
    >>> merge_counts(a, a)[0]["C00"]
    2
    """
    names = list(CELL_NAME.values())
    return {
        y: {
            name: left[y].get(name, 0) + right[y].get(name, 0)
            for name in names
        }
        for y in (0, 1)
    }


def subtract_counts(total: CountTable, part: CountTable) -> CountTable:
    """Différence terme à terme de deux tables d'effectifs.

    Utilisée par la passe de raffinement, pour retirer une partie élémentaire
    de son groupe sans recalculer la table entière.

    Parameters
    ----------
    total : dict
        La table du groupe complet.
    part : dict
        La table de l'élément à retirer.

    Returns
    -------
    dict
        La table restante.

    Examples
    --------
    >>> a = {0: {"C00": 5, "C01": 5, "C10": 5, "C11": 5},
    ...      1: {"C00": 5, "C01": 5, "C10": 5, "C11": 5}}
    >>> b = {0: {"C00": 2, "C01": 0, "C10": 0, "C11": 0},
    ...      1: {"C00": 0, "C01": 0, "C10": 0, "C11": 0}}
    >>> subtract_counts(a, b)[0]["C00"]
    3
    """
    names = list(CELL_NAME.values())
    return {
        y: {
            name: total[y].get(name, 0) - part[y].get(name, 0)
            for name in names
        }
        for y in (0, 1)
    }


def log_stirling2_table(n_parts: int) -> list[list[float]]:
    """Table des log-nombres de Stirling de seconde espèce, jusqu'à ``n_parts``.

    C'est le prior de groupement *catégoriel* : toutes les partitions des
    ``R`` parties élémentaires en ``k`` groupes non vides sont équiprobables,
    et leur nombre est le nombre de Stirling ``B(R, k)``.

    Le calcul est fait en log-espace par la récurrence
    ``S(n, k) = k S(n-1, k) + S(n-1, k-1)``, avec une addition stabilisée par
    factorisation du maximum : pour ``R`` de l'ordre de la centaine, les valeurs
    brutes dépasseraient largement la capacité des flottants.

    Parameters
    ----------
    n_parts : int
        Nombre de parties élémentaires ``R``.

    Returns
    -------
    list of list of float
        Table ``logS`` telle que ``logS[n][k] = log S(n, k)``, avec
        ``-inf`` pour les cases impossibles.

    Examples
    --------
    >>> t = log_stirling2_table(4)
    >>> round(math.exp(t[4][2]))
    7
    >>> round(sum(math.exp(t[4][k]) for k in range(1, 5)))
    15
    """
    neg_inf = float("-inf")
    log_s = [[neg_inf] * (n_parts + 1) for _ in range(n_parts + 1)]
    log_s[0][0] = 0.0
    for n in range(1, n_parts + 1):
        for k in range(1, n + 1):
            a = (
                math.log(k) + log_s[n - 1][k]
                if log_s[n - 1][k] != neg_inf else neg_inf
            )
            b = log_s[n - 1][k - 1]
            if a == neg_inf:
                log_s[n][k] = b
            elif b == neg_inf:
                log_s[n][k] = a
            else:
                m = max(a, b)
                log_s[n][k] = m + math.log(math.exp(a - m) + math.exp(b - m))
    return log_s


def log_interval_prior(n_parts: int) -> list[float | None]:
    """Prior de groupement *ordonné*, pour une covariable numérique.

    Lorsque X est numérique, les parties élémentaires issues de la
    discrétisation sont ordonnées, et un groupe n'a de sens que s'il forme une
    suite contiguë. Le nombre de découpages de ``R`` éléments ordonnés en ``m``
    blocs contigus non vides est le nombre de compositions de ``R`` en ``m``
    parts positives, soit ``C(R-1, m-1)``.

    Ce prior remplace ``log B(R, m)`` dans le critère et attribue une
    probabilité a priori nettement plus élevée aux regroupements contigus. Il
    est nettement moins pénalisant qu'un prior de Stirling : à ``R = 20``, il y
    a environ ``5.8e12`` partitions de Stirling en 4 groupes contre seulement
    ``969`` compositions contiguës.

    Parameters
    ----------
    n_parts : int
        Nombre de parties élémentaires ``R``.

    Returns
    -------
    list of float or None
        Liste indexée par le nombre de groupes ``m``, l'indice 0 valant
        ``None`` pour préserver l'indexation à partir de 1.

    Examples
    --------
    >>> p = log_interval_prior(5)
    >>> round(math.exp(p[2]))
    4
    >>> p[0] is None
    True
    """
    return [None] + [
        log_binom(n_parts - 1, m - 1) for m in range(1, n_parts + 1)
    ]