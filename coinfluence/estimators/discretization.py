"""Discrétisation MODL et estimateur par partition simple.

Khiops est requis : la discrétisation supervisée qu'il fournit est le point de
départ de toute la chaîne, et les parties élémentaires qu'elle produit sont le
grain le plus fin sur lequel CO-MODL travaille ensuite.

:func:`true_zone_cuts` fournit un découpage régulier, utilisé pour l'évaluation
« si la discrétisation était parfaite ». Ce n'est pas un remplacement en usage
réel : c'est un dispositif de comparaison qui suppose les vraies zones connues,
ce qui n'est jamais le cas sur données réelles.

La discrétisation est apprise par le moteur supervisé de Khiops, qui requiert
une variable de classe. On utilise la combinaison à huit classes du
co-traitement et de l'issue, ``(ab, Y)`` : les points de coupure sont ainsi
placés là où le comportement conjoint change, et non simplement là où la réponse
marginale varie.

L'estimateur ``simple_comodl`` applique ensuite le contraste brut dans chaque
partie élémentaire, puis agrège en pondérant par l'effectif du co-traitement de
référence. L'intuition est que dans une partie où les profils sont homogènes, le
contraste naïf redevient approximativement valide.

Cette méthode ne regroupe jamais rien. C'est précisément ce qui la distingue de
``grouping_comodl`` et ce qui explique leur divergence sous fort biais : quand
les parties deviennent creuses, un contraste par partie dégénère en bruit.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from khiops.sklearn import KhiopsEncoder
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="khiops")

from .. import config
from .naive import (
    compute_delta_add, ref_count, weighted_mean_by_ref, uniform_interval_mass,
    cell_means, deltas_with_imputation,
)

__all__ = [
    "modl_target",
    "modl_cuts",
    "iter_regions",
    "labels_from_cuts",
    "estimate_simple_comodl",
    "true_zone_cuts",
    "counts_from_subframe",
]


def modl_target(df) -> np.ndarray:
    """Cible à huit classes pour la discrétisation : co-traitement croisé issue.

    Parameters
    ----------
    df : pandas.DataFrame
        Colonnes ``cell`` et ``Y``.

    Returns
    -------
    ndarray of str
        Les étiquettes ``'ab_y'``.

    Examples
    --------
    >>> import pandas as pd
    >>> modl_target(pd.DataFrame({"cell": ["00", "11"], "Y": [0, 1]})).tolist()
    ['00_0', '11_1']
    """
    return (df["cell"].astype(str) + "_" + df["Y"].astype(str)).values


def modl_cuts(df, target=None) -> dict:
    """Points de coupure de X, appris par discrétisation supervisée Khiops.

    Parameters
    ----------
    df : pandas.DataFrame
        Doit comporter une colonne ``X``.
    target : array_like, optional
        Cible de discrétisation. Par défaut :func:`modl_target`.

    Returns
    -------
    dict
        ``{"X": [borne_0, ..., borne_R]}``, bornes triées incluant 0 et 1.

    Notes
    -----
    Le découpage est volontairement fin : c'est le niveau de regroupement de
    CO-MODL qui se charge de remonter à la bonne granularité. Le nombre de
    parties élémentaires plafonne néanmoins la résolution atteignable, aucune
    fusion ultérieure ne pouvant récupérer une distinction non faite ici.

    En exécution parallèle, renseigner :data:`coinfluence.config.KHIOPS_TMP_DIR`
    avant tout appel : sans cela les processus se disputent le répertoire
    temporaire par défaut, ce qui provoque des collisions de fichiers.
    """
    if target is None:
        target = modl_target(df)

    # Un processus Khiops par appel : le parallélisme est déjà porté par les workers.
    os.environ["KHIOPS_PROC_NUMBER"] = "1"
    encoder = KhiopsEncoder(
        transform_type_numerical="part_label",
        informative_features_only=False,
        categorical_target=True,
    )
    encoder.fit(df[["X"]], target)
    encoded = encoder.transform(df[["X"]])

    bounds = {0.0, 1.0}
    for label in pd.Series(encoded[:, 0]).unique():
        cleaned = (
            str(label).replace("[", "").replace("]", "").replace(";", ",")
        )
        for part in cleaned.split(","):
            part = part.strip()
            if part not in ["-inf", "+inf", ""]:
                bounds.add(float(part))
    return {"X": sorted(bounds)}


def true_zone_cuts(I: int) -> dict:
    """Coupures correspondant aux vraies zones génératrices.

    Permet de réutiliser tel quel tout le code fondé sur les coupures, en
    substituant la grille vraie aux parties Khiops. C'est l'évaluation « si la
    discrétisation était parfaite », qui sépare l'erreur due au découpage de
    l'erreur due à l'estimation.

    Parameters
    ----------
    I : int
        Nombre de zones.

    Returns
    -------
    dict
        Coupures régulières sur [0, 1].

    Examples
    --------
    >>> true_zone_cuts(4)["X"]
    [0.0, 0.25, 0.5, 0.75, 1.0]
    """
    return {"X": list(np.linspace(0.0, 1.0, I + 1))}


def iter_regions(df, cuts):
    """Itère sur les sous-ensembles définis par les coupures.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    cuts : dict
        Les coupures.

    Yields
    ------
    pandas.DataFrame
        Le sous-ensemble de chaque partie élémentaire.
    """
    for lo, hi in zip(cuts["X"][:-1], cuts["X"][1:]):
        yield df[(df["X"] >= lo) & (df["X"] < hi)]


def labels_from_cuts(df, cuts) -> np.ndarray:
    """Étiquette de partie élémentaire pour chaque individu.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    cuts : dict
        Les coupures.

    Returns
    -------
    ndarray of int
        Indices de partie, ``-1`` pour les individus hors bornes.
    """
    edges = np.asarray(cuts["X"], float)
    idx = np.searchsorted(edges, df["X"].values, side="right") - 1
    n_regions = len(edges) - 1
    ok = (idx >= 0) & (idx < n_regions)
    labels = np.full(len(df), -1, dtype=int)
    labels[ok] = idx[ok]
    return labels


def counts_from_subframe(df_sub) -> dict:
    """Table d'effectifs par co-traitement et par valeur de l'issue.

    C'est le format d'entrée du critère CO-MODL.

    Parameters
    ----------
    df_sub : pandas.DataFrame
        Sous-ensemble comportant ``cell`` et ``Y``.

    Returns
    -------
    dict
        ``{0: {nom: n}, 1: {nom: n}}``.

    Examples
    --------
    >>> import pandas as pd
    >>> sub = pd.DataFrame({"cell": ["00", "00", "11"], "Y": [0, 1, 1]})
    >>> counts_from_subframe(sub)[1]["C00"]
    1
    """
    from ..criterion.partitions import CO_TREATMENTS_INTERNAL, CELL_NAME

    counts = {0: {}, 1: {}}
    for ab in CO_TREATMENTS_INTERNAL:
        sub = df_sub[df_sub["cell"] == ab]
        n1 = int(sub["Y"].sum())
        n = len(sub)
        counts[1][CELL_NAME[ab]] = n1
        counts[0][CELL_NAME[ab]] = n - n1
    return counts


def estimate_simple_comodl(df, cuts) -> float:
    """Estimateur par discrétisation seule, sans regroupement.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    cuts : dict
        Les coupures de discrétisation.

    Returns
    -------
    float
        L'interaction estimée, ou ``nan``.

    Notes
    -----
    Sous la référence ``uniform_x``, la moyenne de ``Y`` d'un co-traitement
    absent d'une partie est remplacée par sa moyenne sur les parties où il est
    présent (pondérée par la masse uniforme des parties).
    """
    if config.ESTIMAND_REFERENCE == "uniform_x":
        regions = list(iter_regions(df, cuts))
        masses = [uniform_interval_mass(cuts, k) for k in range(len(regions))]
        deltas = deltas_with_imputation(
            [cell_means(r) for r in regions], masses
        )
        if not np.all(np.isfinite(deltas)) or not np.isclose(sum(masses), 1.0):
            return np.nan
        return float(np.dot(deltas, masses) / sum(masses))

    deltas, weights = [], []
    for region in iter_regions(df, cuts):
        if len(region) == 0:
            continue
        delta = compute_delta_add(region)
        if delta is not None and not np.isnan(delta):
            deltas.append(delta)
            weights.append(ref_count(region))
    return weighted_mean_by_ref(deltas, weights)