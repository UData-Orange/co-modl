"""Évaluation locale : cartes d'interaction et erreurs par zone.

Les estimateurs par partition produisent une carte de l'interaction le long de
X, en plus de l'agrégat global. Ce module la projette sur la grille fixe des
zones génératrices — seule façon de comparer des méthodes dont les partitions
diffèrent — et calcule les erreurs correspondantes.

Deux références encadrent la lecture. La référence sans partition (``naif``)
attribue le contraste global à chaque zone : elle ne porte aucune information
locale par construction et fixe le niveau au-dessus duquel un estimateur ne peut
être dit localiser. Le doublement robuste local réévalue la formule globale
région par région, sans réajuster les modèles.
"""

from __future__ import annotations

import logging

import numpy as np

from .. import config
from ..criterion.cost import best_partition, delta_pooled
from ..criterion.partitions import FULL_PARTITION
from ..dgp.surfaces import eval_func
from ..estimators.discretization import (
    counts_from_subframe, iter_regions, labels_from_cuts, true_zone_cuts,
)
from ..estimators.doubly_robust import dr_delta_by_region
from ..estimators.naive import compute_delta_add
from ..estimators.comodl import fit_grouping_comodl, project_grouping_comodl

logger = logging.getLogger(__name__)


def _uniform_truth_mean(truth, lo, hi, n_grid=256):
    """Moyenne de la vérité sous X uniforme dans un intervalle."""
    if hi <= lo:
        return np.nan
    points = lo + (np.arange(n_grid) + 0.5) * (hi - lo) / n_grid
    return float(np.mean(eval_func(truth, "delta", points)))

__all__ = [
    "local_rmse_all", "local_proj_all", "evaluate_on_true_zones",
    "project_to_fixed_grid",
]


def project_to_fixed_grid(labels, zone_index, delta_by_region, I):
    """Ramène une estimation par région sur la grille fixe des zones.

    Parameters
    ----------
    labels : ndarray of int
        Région de chaque individu.
    zone_index : ndarray of int
        Zone génératrice de chaque individu.
    delta_by_region : dict of int to float
        Estimation par région.
    I : int
        Nombre de zones.

    Returns
    -------
    ndarray of shape (I,)
        Moyenne des contributions individuelles par zone.
    """
    individual = np.array(
        [delta_by_region.get(int(l), np.nan) for l in labels], float
    )
    sums = np.bincount(zone_index, weights=np.nan_to_num(individual),
                       minlength=I)
    counts = np.bincount(
        zone_index, weights=(~np.isnan(individual)).astype(float), minlength=I
    )
    out = np.full(I, np.nan)
    ok = counts > 0
    out[ok] = sums[ok] / counts[ok]
    return out


def local_rmse_all(df, cuts, truth, min_n=1, shared=None, dr=None):
    """RMSE locale de chaque estimateur, sur les régions de la partition.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    cuts : dict
        Coupures de discrétisation.
    truth : dict
        Table de vérité.
    min_n : int, optional
        Effectif minimal par région.
    shared : dict, optional
        Cache d'ajustements partagés entre appels, pour éviter de refaire
        l'agglomération.
    dr : tuple, optional
        ``(e_mat, mu_hat)`` déjà ajustés, pour le doublement robuste local.

    Returns
    -------
    dict of str to float
        RMSE locale par méthode.
    """
    out = {m: np.nan for m in config.LOCAL_METHODS}

    regions = []
    edges = np.asarray(cuts["X"], dtype=float)
    for region_index, region in enumerate(iter_regions(df, cuts)):
        if len(region) < min_n:
            continue
        counts = counts_from_subframe(region)
        d_true = (
            _uniform_truth_mean(truth, edges[region_index], edges[region_index + 1])
            if config.ESTIMAND_REFERENCE == "uniform_x"
            else eval_func(truth, "delta", region["X"].values).mean()
        )
        regions.append((counts, float(d_true)))

    n_regions = len(regions)
    if n_regions == 0:
        return out

    d_true_arr = np.array([r[1] for r in regions], float)

    d_naive = compute_delta_add(df)
    if d_naive is not None and np.isfinite(d_naive):
        ok = ~np.isnan(d_true_arr)
        if ok.any():
            out["naif"] = float(
                np.sqrt(np.mean((d_naive - d_true_arr[ok]) ** 2))
            )

    contrib = {
        m: np.full(n_regions, np.nan)
        for m in ("simple_comodl", "grouping_comodl")
    }

    for z, (counts, _) in enumerate(regions):
        delta = delta_pooled(counts, FULL_PARTITION)
        if delta is not None and not np.isnan(delta):
            contrib["simple_comodl"][z] = delta

    fit = None if shared is None else shared.get("grouping_comodl")
    if fit is None:
        fit = fit_grouping_comodl(df, cuts, min_n=min_n)
        if shared is not None:
            shared["grouping_comodl"] = fit
    if fit is not None:
        for group, members in zip(fit["groups"], fit["members"]):
            delta = delta_pooled(group, best_partition(group))
            if delta is None or np.isnan(delta):
                continue
            for k in members:
                contrib["grouping_comodl"][k] = delta

    for method, arr in contrib.items():
        ok = ~np.isnan(arr) & ~np.isnan(d_true_arr)
        out[method] = (
            float(np.sqrt(np.mean((arr[ok] - d_true_arr[ok]) ** 2)))
            if ok.any() else np.nan
        )

    if dr is not None:
        try:
            e_mat, mu_hat = dr
            labels = labels_from_cuts(df, cuts)
            by_region = dr_delta_by_region(df, labels, e_mat, mu_hat)
            num = den = 0.0
            for region_id in sorted(set(labels[labels >= 0])):
                value = by_region.get(region_id)
                if value is None or np.isnan(value):
                    continue
                sub = df[labels == region_id]
                d_true = (
                    _uniform_truth_mean(
                        truth, edges[region_id], edges[region_id + 1]
                    )
                    if config.ESTIMAND_REFERENCE == "uniform_x"
                    else eval_func(truth, "delta", sub["X"].values).mean()
                )
                num += (value - d_true) ** 2
                den += 1.0
            out["dr_local"] = float(np.sqrt(num / den)) if den > 0 else np.nan
        except (ValueError, KeyError) as exc:
            logger.debug("dr_local a échoué : %s", exc)

    return out


def local_proj_all(df, cuts, I, rng=None, shared=None, dr=None):
    """Carte d'interaction de chaque estimateur, projetée sur les zones.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    cuts : dict
        Coupures de discrétisation.
    I : int
        Nombre de zones.
    rng : numpy.random.Generator, optional
        Générateur aléatoire.
    shared : dict, optional
        Cache d'ajustements.
    dr : tuple, optional
        ``(e_mat, mu_hat)``.

    Returns
    -------
    dict of str to ndarray
        Une carte de longueur ``I`` par méthode.
    """
    out = {}
    if rng is None:
        rng = np.random.default_rng()
    if cuts is None:
        return out

    x = df["X"].values
    zone_index = np.clip((x * I).astype(int), 0, I - 1)
    fit = None if shared is None else shared.get("grouping_comodl")

    d_naive = compute_delta_add(df)
    out["naif"] = np.full(I, d_naive if d_naive is not None else np.nan, float)

    out["grouping_comodl"] = project_grouping_comodl(
        df, cuts, I, rng=rng, fit=fit
    )

    edges = np.asarray(cuts["X"], float)
    labels = np.clip(
        np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2
    )
    by_region = {}
    for label in np.unique(labels):
        counts = counts_from_subframe(df[labels == label])
        delta = delta_pooled(counts, FULL_PARTITION)
        if delta is not None and not np.isnan(delta):
            by_region[int(label)] = delta
    out["simple_comodl"] = project_to_fixed_grid(
        labels, zone_index, by_region, I
    )

    if dr is not None:
        try:
            e_mat, mu_hat = dr
            labels_full = labels_from_cuts(df, cuts)
            values = dr_delta_by_region(df, labels_full, e_mat, mu_hat)
            out["dr_local"] = project_to_fixed_grid(
                labels_full, zone_index, values, I
            )
        except (ValueError, KeyError) as exc:
            logger.debug("projection dr_local a échoué : %s", exc)
            out["dr_local"] = np.full(I, np.nan)

    return out


def evaluate_on_true_zones(df, truth, I, dr=None, shared=None):
    """Évaluation locale sur les vraies zones plutôt que sur les parties apprises.

    Répond à la question « et si la discrétisation était parfaite ? », ce qui
    sépare l'erreur due au découpage de l'erreur due à l'estimation.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    truth : dict
        Table de vérité.
    I : int
        Nombre de zones.
    dr : tuple, optional
        ``(e_mat, mu_hat)``.
    shared : dict, optional
        Cache d'ajustements. Un dictionnaire distinct de celui utilisé pour les
        coupures apprises est nécessaire, les ajustements n'étant pas
        interchangeables.

    Returns
    -------
    rmse : dict of str to float
    projections : dict of str to ndarray
    cuts : dict
    """
    if shared is None:
        shared = {}
    cuts = true_zone_cuts(I)
    rmse = local_rmse_all(df, cuts, truth, shared=shared, dr=dr)
    projections = local_proj_all(df, cuts, I, shared=shared, dr=dr)
    return rmse, projections, cuts