"""Estimateur doublement robuste vers une population de référence.

La méthode combine deux modèles : un modèle de réponse qui prédit la surface
:math:`p_{ab}(x)`, et un modèle de propension qui prédit à quel co-traitement un
individu appartient. La propriété qui donne son nom à la méthode est que si l'un
des deux se trompe, l'autre suffit à corriger.

Deux points la distinguent d'une pondération inverse standard.

D'abord, la repondération vise la distribution de **référence** et non la
marginale : le poids est le rapport de propensions
:math:`\\hat{e}_{\\mathrm{ref}}(x) / \\hat{e}_{ab}(x)`, qui par la règle de Bayes
est proportionnel au rapport de densités de profils.

Ensuite, le terme de modèle de réponse est moyenné sur les **seuls individus du
co-traitement de référence**. Une moyenne sur l'échantillon complet ciblerait
une quantité intermédiaire entre référence et marginale, et non l'estimande
visé.

.. warning::

   Les modèles sont ajustés **globalement**. La variante locale
   :func:`dr_delta_by_region` les restreint ensuite à une région sans
   réestimation. C'est ce qui explique que le doublement robuste soit le
   meilleur estimateur global et le moins bon des estimateurs locaux : le
   lissage qui stabilise l'agrégat supprime les contrastes de signe locaux.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .. import config

__all__ = [
    "compute_dr_weights_and_mu",
    "compute_dr_individual",
    "estimate_dr",
    "dr_delta_by_region",
]

_CELL_INDEX = {"00": 0, "10": 1, "01": 2, "11": 3}


def compute_dr_weights_and_mu(df, n_splits=2):
    """Ajuste les modèles de propension et de réponse par validation croisée.

    Le croisement est essentiel : sans lui, les prédictions seraient évaluées
    sur les données ayant servi à les ajuster, et le terme de correction serait
    systématiquement sous-estimé.

    Parameters
    ----------
    df : pandas.DataFrame
        Colonnes ``X``, ``cell``, ``Y``.
    n_splits : int, optional
        Nombre de blocs de validation croisée.

    Returns
    -------
    e_mat : ndarray of shape (n, 4)
        Propensions estimées, bornées inférieurement pour éviter les divisions
        par des valeurs nulles.
    mu_hat : dict of str to ndarray
        Réponse prédite par co-traitement, pour tous les individus.

    Notes
    -----
    Lorsqu'un co-traitement compte moins de dix individus dans un bloc
    d'entraînement, la moyenne empirique remplace le modèle : ajuster un modèle
    sur si peu d'observations produirait des prédictions instables.
    """
    from xgboost import XGBClassifier

    cells = config.CO_TREATMENTS
    c = df["cell"].map(_CELL_INDEX).values
    x = df[["X"]].values
    y = df["Y"].values
    n = len(df)

    e_mat = np.zeros((n, 4))
    mu_hat = {ab: np.zeros(n) for ab in cells}

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=None)
    for train_idx, val_idx in kf.split(x):
        propensity = XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            objective="multi:softprob", num_class=4,
            eval_metric="mlogloss", verbosity=0, n_jobs=1,
        )
        propensity.fit(x[train_idx], c[train_idx])
        e_mat[val_idx] = propensity.predict_proba(x[val_idx])

        for ab in cells:
            mask_train = df["cell"].values[train_idx] == ab
            if mask_train.sum() < 10:
                fallback = (
                    y[train_idx][mask_train].mean()
                    if mask_train.sum() > 0 else y[train_idx].mean()
                )
                mu_hat[ab][val_idx] = fallback
                continue
            outcome = XGBClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.1,
                objective="binary:logistic", eval_metric="logloss",
                verbosity=0, n_jobs=1,
            )
            outcome.fit(x[train_idx][mask_train], y[train_idx][mask_train])
            mu_hat[ab][val_idx] = outcome.predict_proba(x[val_idx])[:, 1]

    return np.clip(e_mat, 1e-8, 1.0), mu_hat


def compute_dr_individual(df, e_mat, mu_hat, lambda_switch=None, ref=None):
    """Taux doublement robustes par co-traitement, et contributions individuelles.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    e_mat : ndarray
        Propensions estimées.
    mu_hat : dict of str to ndarray
        Réponses prédites.
    lambda_switch : float, optional
        Seuil de commutation : les individus de propension inférieure voient
        leur correction désactivée, l'estimation retombant sur le seul modèle
        de réponse. Sans ce garde-fou, leurs poids feraient exploser la
        variance.
    ref : str, optional
        Co-traitement de référence.

    Returns
    -------
    p_dr : dict of str to float
        Taux estimés par co-traitement.
    p_dr_ind : dict of str to ndarray
        Contribution individuelle, pour diagnostic.

    Raises
    ------
    ValueError
        Si le co-traitement de référence est vide.
    """
    lambda_switch = (
        config.LAMBDA_SWITCH if lambda_switch is None else lambda_switch
    )
    cells = config.CO_TREATMENTS
    uniform_target = ref is None and config.ESTIMAND_REFERENCE == "uniform_x"
    ref = config.REF_CELL if ref is None else ref
    ref_col = None if uniform_target else _CELL_INDEX[ref]

    c = df["cell"].values
    y = df["Y"].values
    mask_ref = np.ones(len(df), dtype=bool) if uniform_target else c == ref
    if mask_ref.sum() == 0:
        raise ValueError("Co-traitement de référence vide.")

    cidx = pd.Series(c).map(_CELL_INDEX).values
    e_obs = e_mat[np.arange(len(df)), cidx]
    e_ref = None if uniform_target else e_mat[:, ref_col]
    zeta = (e_obs > lambda_switch).astype(float)

    p_dr, p_dr_ind = {}, {}
    for ab in cells:
        mask = c == ab
        mu_ab = mu_hat[ab]
        p_outcome = mu_ab[mask_ref].mean()
        w = (
            1.0 / e_obs[mask] * zeta[mask]
            if uniform_target
            else e_ref[mask] / e_obs[mask] * zeta[mask]
        )
        resid = y[mask] - mu_ab[mask]
        correction = np.zeros(len(df))
        if w.sum() > 0:
            correction[np.where(mask)[0]] = w * resid / w.sum()
            p_dr[ab] = p_outcome + np.dot(w, resid) / w.sum()
        else:
            p_dr[ab] = p_outcome
        p_dr_ind[ab] = mu_ab + correction

    return p_dr, p_dr_ind


def estimate_dr(df, e_mat, mu_hat, lambda_switch=None) -> float:
    """Estimateur doublement robuste global.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    e_mat : ndarray
        Propensions estimées.
    mu_hat : dict of str to ndarray
        Réponses prédites.
    lambda_switch : float, optional
        Seuil de commutation.

    Returns
    -------
    float
        L'interaction estimée, ou ``nan`` en cas d'échec.
    """
    try:
        p_dr, _ = compute_dr_individual(df, e_mat, mu_hat, lambda_switch)
        return p_dr["11"] - p_dr["10"] - p_dr["01"] + p_dr["00"]
    except (ValueError, KeyError) as exc:
        import logging
        logging.getLogger(__name__).debug("estimate_dr a échoué : %s", exc)
        return np.nan


def dr_delta_by_region(
    df, labels, e_mat, mu_hat, lambda_switch=None, ref=None,
):
    """Contraste doublement robuste réévalué région par région.

    Les modèles de propension et de réponse ne sont **pas** réajustés : la même
    formule que pour l'estimateur global est simplement restreinte à chaque
    région. Cette économie a un coût, documenté dans le rapport — les modèles
    étant optimisés pour l'ajustement agrégé, le lissage qu'ils opèrent supprime
    précisément les contrastes de signe locaux que l'évaluation locale mesure.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    labels : ndarray of int
        Étiquette de région pour chaque individu ; ``-1`` pour les exclus.
    e_mat : ndarray
        Propensions estimées.
    mu_hat : dict of str to ndarray
        Réponses prédites.
    lambda_switch : float, optional
        Seuil de commutation.
    ref : str, optional
        Co-traitement de référence.

    Returns
    -------
    dict of int to float
        Interaction estimée par région, ``nan`` là où un co-traitement est
        absent.
    """
    lambda_switch = (
        config.LAMBDA_SWITCH if lambda_switch is None else lambda_switch
    )
    cells = config.CO_TREATMENTS
    uniform_target = ref is None and config.ESTIMAND_REFERENCE == "uniform_x"
    ref = config.REF_CELL if ref is None else ref
    ref_col = None if uniform_target else _CELL_INDEX[ref]

    c = df["cell"].values
    y = df["Y"].values
    cidx = pd.Series(c).map(_CELL_INDEX).values
    e_obs = e_mat[np.arange(len(df)), cidx]
    e_ref = None if uniform_target else e_mat[:, ref_col]
    zeta = (e_obs > lambda_switch).astype(float)

    out = {}
    for region in np.unique(labels):
        if region < 0:
            continue
        in_region = labels == region
        ref_in_region = in_region if uniform_target else in_region & (c == ref)
        if ref_in_region.sum() == 0:
            out[region] = np.nan
            continue

        p, ok = {}, True
        for ab in cells:
            outcome_term = mu_hat[ab][ref_in_region].mean()
            selected = in_region & (c == ab)
            if selected.sum() == 0:
                ok = False
                break
            w = (
                1.0 / e_obs[selected] * zeta[selected]
                if uniform_target
                else e_ref[selected] / e_obs[selected] * zeta[selected]
            )
            resid = y[selected] - mu_hat[ab][selected]
            correction = (np.dot(w, resid) / w.sum()) if w.sum() > 0 else 0.0
            p[ab] = outcome_term + correction

        out[region] = (
            p["11"] - p["10"] - p["01"] + p["00"] if ok else np.nan
        )
    return out