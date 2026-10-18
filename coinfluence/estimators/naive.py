"""Contraste naïf et utilitaires de contraste.

Le contraste naïf applique la double différence aux moyennes empiriques des
quatre co-traitements, sans aucune correction du décalage de covariable. C'est
l'estimateur que toutes les autres méthodes cherchent à corriger, et il sert de
référence basse dans toutes les expériences.

Sa faiblesse n'est pas une question de précision. Comme le montre l'exemple à
deux profils du rapport, un biais de composition peut lui faire produire des
conclusions de signe opposé à partir de données où l'interaction vraie est
nulle partout.

Exemples
--------
>>> import pandas as pd
>>> df = pd.DataFrame({
...     "cell": ["00"] * 10 + ["10"] * 10 + ["01"] * 10 + ["11"] * 10,
...     "Y": [1] * 5 + [0] * 5 + [1] * 5 + [0] * 5
...          + [1] * 5 + [0] * 5 + [1] * 8 + [0] * 2})
>>> round(estimate_naive(df), 4)
0.3
"""

from __future__ import annotations

import numpy as np

from .. import config

__all__ = [
    "compute_delta_add",
    "cell_means",
    "deltas_with_imputation",
    "estimate_naive",
    "weighted_mean_by_ref",
    "ref_count",
]


def ref_count(df_sub, ref=None) -> int:
    """Effectif du co-traitement de référence dans un sous-ensemble.

    Sert de poids d'agrégation : chaque partie contribue à l'estimande
    proportionnellement à sa masse dans la population de référence.

    Parameters
    ----------
    df_sub : pandas.DataFrame
        Sous-ensemble comportant une colonne ``cell``.
    ref : str, optional
        Co-traitement de référence.

    Returns
    -------
    int
        L'effectif.
    """
    if ref is None:
        ref = config.REF_CELL
    return int((df_sub["cell"] == ref).sum())


def compute_delta_add(df, weight_col=None):
    """Contraste additif sur les quatre co-traitements.

    Parameters
    ----------
    df : pandas.DataFrame
        Colonnes ``cell`` et ``Y``.
    weight_col : str, optional
        Colonne de poids individuels. Si absente, moyenne non pondérée.

    Returns
    -------
    float or None
        L'interaction ``p11 - p10 - p01 + p00``, ou ``None`` si un
        co-traitement est absent — auquel cas la double différence n'a pas ses
        quatre termes et rien n'est estimable.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({"cell": ["00", "10", "01"], "Y": [1, 0, 0]})
    >>> compute_delta_add(df) is None   # C11 absent
    True
    """
    p = {}
    for ab in config.CO_TREATMENTS:
        sub = df[df["cell"] == ab]
        if len(sub) == 0:
            return None
        if weight_col is None:
            p[ab] = sub["Y"].mean()
        else:
            w = sub[weight_col].values
            if w.sum() <= 0:
                return None
            p[ab] = np.dot(w, sub["Y"].values) / w.sum()
    return p["11"] - p["10"] - p["01"] + p["00"]


def cell_means(df_sub) -> np.ndarray:
    """Moyenne de ``Y`` par co-traitement (ordre ``CO_TREATMENTS``), ``nan`` si vide."""
    return np.array([
        df_sub.loc[df_sub["cell"] == ab, "Y"].mean()
        if (df_sub["cell"] == ab).any() else np.nan
        for ab in config.CO_TREATMENTS
    ])


def deltas_with_imputation(means, weights) -> np.ndarray:
    """Interaction par partie, avec imputation des cellules vides.

    Une moyenne manquante (cellule vide) est remplacée par la moyenne du même
    co-traitement sur les parties où il est présent, pondérée par ``weights``.

    Parameters
    ----------
    means : array_like, shape (n_parties, 4)
        Moyennes de ``Y`` par partie et co-traitement, ``nan`` si vide.
    weights : array_like, shape (n_parties,)
        Masse de chaque partie.

    Returns
    -------
    ndarray
        Une interaction par partie ; ``nan`` si un co-traitement est vide
        partout.

    Examples
    --------
    >>> m = [[0.2, 0.2, 0.2, 0.5], [0.4, 0.4, 0.4, np.nan]]
    >>> np.round(deltas_with_imputation(m, [1, 1]), 4).tolist()
    [0.3, 0.1]
    """
    means = np.asarray(means, dtype=float).reshape(-1, len(config.CO_TREATMENTS))
    w = np.asarray(weights, dtype=float)[:, None]
    present = ~np.isnan(means)
    num = np.where(present, means, 0.0) * w
    den = present * w
    fill = np.full(means.shape[1], np.nan)
    np.divide(num.sum(axis=0), den.sum(axis=0), out=fill,
              where=den.sum(axis=0) > 0)
    full = np.where(present, means, fill)
    i00, i10, i01, i11 = (config.CO_TREATMENTS.index(ab)
                          for ab in ("00", "10", "01", "11"))
    return full[:, i11] - full[:, i10] - full[:, i01] + full[:, i00]


def estimate_naive(df) -> float:
    """Estimateur naïf global.

    Parameters
    ----------
    df : pandas.DataFrame
        La population complète.

    Returns
    -------
    float
        L'interaction estimée, ou ``nan`` si un co-traitement est absent.
    """
    result = compute_delta_add(df)
    return result if result is not None else np.nan


def weighted_mean_by_ref(deltas, weights) -> float:
    """Moyenne pondérée robuste aux valeurs manquantes.

    Parameters
    ----------
    deltas : array_like
        Estimations locales, pouvant contenir des ``nan``.
    weights : array_like
        Poids associés, typiquement des effectifs de référence.

    Returns
    -------
    float
        La moyenne pondérée sur les entrées valides et de poids strictement
        positif, ou ``nan`` si aucune ne l'est.

    Examples
    --------
    >>> round(weighted_mean_by_ref([0.1, float("nan"), 0.3], [10, 5, 10]), 4)
    0.2
    """
    deltas = np.asarray(deltas, dtype=float)
    weights = np.asarray(weights, dtype=float)
    ok = ~np.isnan(deltas) & (weights > 0)
    if not ok.any() or weights[ok].sum() <= 0:
        return np.nan
    return float(np.dot(deltas[ok], weights[ok]) / weights[ok].sum())


def uniform_interval_mass(cuts, region_index: int) -> float:
    """Masse uniforme de l'intervalle élémentaire ``region_index``."""
    edges = np.asarray(cuts["X"], dtype=float)
    if region_index < 0 or region_index >= len(edges) - 1:
        return 0.0
    return float(
        max(0.0, min(1.0, edges[region_index + 1]) - max(0.0, edges[region_index]))
    )