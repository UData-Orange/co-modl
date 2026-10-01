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