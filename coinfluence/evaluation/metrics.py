"""Métriques d'évaluation, une par question de recherche.

RMSE globale — répond à « peut-on estimer sous biais ? ». La vérité est
recalculée à chaque réplication, puisque la population de référence dépend du
tirage : la comparaison est faite tirage par tirage et non contre une cible fixe.

Taux de détection — répond à « quelle est l'influence du biais ? ». La même
quantité se lit sous deux vérités : à interaction nulle, toute détection est un
faux positif et le taux devrait rester au niveau nominal ; à interaction non
nulle, la détection est correcte. Les deux panneaux ne s'interprètent
qu'ensemble : un estimateur qui détecte toujours a raison chaque fois que la
vérité est non nulle, ce qui n'est pas un mérite.

Taux d'erreur de signe local — répond à « peut-on localiser ? ». La moyenne est
**uniforme** sur les zones : pondérer par l'effectif ferait dominer la métrique
par les zones les plus peuplées, alors que la question est la fidélité de la
carte partout.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config

__all__ = ["compute_metrics", "global_rmse", "sign_error_rate"]


def global_rmse(estimates, truths) -> float:
    """RMSE entre estimations et vérités appariées.

    Parameters
    ----------
    estimates : array_like
        Estimations ponctuelles, une par réplication.
    truths : array_like
        Vérités correspondantes, une par réplication.

    Returns
    -------
    float
        La racine de l'erreur quadratique moyenne, en ignorant les ``nan``.

    Examples
    --------
    >>> round(global_rmse([0.1, 0.2], [0.0, 0.0]), 6)
    0.158114
    """
    bias = np.asarray(estimates, float) - np.asarray(truths, float)
    return float(np.sqrt(np.nanmean(bias ** 2)))


def sign_error_rate(estimated_signs, true_signs) -> float:
    """Proportion de zones où le signe estimé diffère du signe vrai.

    Parameters
    ----------
    estimated_signs, true_signs : array_like of int
        Signes dans ``{-1, 0, 1}``.

    Returns
    -------
    float
        Le taux de désaccord, pondéré uniformément.

    Examples
    --------
    >>> sign_error_rate([1, -1, 0], [1, 1, 0])
    0.3333333333333333
    """
    est = np.asarray(estimated_signs)
    true = np.asarray(true_signs)
    return float(np.mean(est != true))


def compute_metrics(df) -> pd.DataFrame:
    """Agrège les résultats bruts en métriques par configuration et méthode.

    Parameters
    ----------
    df : pandas.DataFrame
        Sortie de :func:`~coinfluence.pipeline.run_experiment`, une ligne par
        réplication.

    Returns
    -------
    pandas.DataFrame
        Une ligne par configuration et méthode, avec biais moyen et médian,
        RMSE, taux de détection, couverture, RMSE locale et taux d'erreur de
        signe local.
    """
    rows = []
    base_keys = [
        "delta_cible", "lambda_00", "lambda_10", "lambda_01", "lambda_11",
    ]
    if "reference_target" in df.columns:
        base_keys.insert(0, "reference_target")
    keys = (["N_used"] + base_keys) if "N_used" in df.columns else base_keys

    for key_values, group in df.groupby(keys):
        key_dict = dict(zip(keys, key_values))
        lambda_global = np.mean([
            key_dict["lambda_00"], key_dict["lambda_10"],
            key_dict["lambda_01"], key_dict["lambda_11"],
        ])
        ari = (
            float(np.nanmean(group["ari_grouping_comodl"].values.astype(float)))
            if "ari_grouping_comodl" in group.columns else np.nan
        )

        for method in config.METHODS:
            bias = (
                group[method] - group["delta_true_global"]
            ).values.astype(float)
            record = dict(key_dict)
            record.update({
                "lambda_global": lambda_global,
                "methode": method,
                "biais_moy": np.nanmean(bias),
                "biais_med": np.nanmedian(bias),
                "rmse": float(np.sqrt(np.nanmean(bias ** 2))),
                "taux_detection": group[f"detected_{method}"].mean(),
                "coverage": (
                    float(np.nanmean(
                        group[f"cover_{method}"].values.astype(float)
                    ))
                    if f"cover_{method}" in group.columns else np.nan
                ),
                "n": int(np.sum(~np.isnan(bias))),
                "ari_grouping_comodl_moy": ari,
            })
            for prefix, out_name in (
                ("localrmse", "localrmse_moy"),
                ("locsignerr", "locsignerr_moy"),
            ):
                column = f"{prefix}_{method}"
                record[out_name] = (
                    float(np.nanmean(group[column].values.astype(float)))
                    if column in group.columns else np.nan
                )
            rows.append(record)

        for method in config.LOCAL_METHODS:
            if method in config.METHODS:
                continue
            column = f"localrmse_{method}"
            if column not in group.columns:
                continue
            record = dict(key_dict)
            values = group[column].values.astype(float)
            record.update({
                "lambda_global": lambda_global,
                "methode": method,
                "biais_moy": np.nan, "biais_med": np.nan, "rmse": np.nan,
                "taux_detection": np.nan, "coverage": np.nan,
                "ari_grouping_comodl_moy": ari,
                "n": int(np.sum(~np.isnan(values))),
                "localrmse_moy": float(np.nanmean(values)),
            })
            sign_column = f"locsignerr_{method}"
            record["locsignerr_moy"] = (
                float(np.nanmean(group[sign_column].values.astype(float)))
                if sign_column in group.columns else np.nan
            )
            rows.append(record)

    return pd.DataFrame(rows)