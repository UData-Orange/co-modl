"""Tirage de la population synthétique.

L'ordre de tirage est essentiel et ne doit pas être modifié : la zone est tirée
en premier, **uniformément et indépendamment de tout co-traitement**, puis la
valeur de X à l'intérieur de la zone, et seulement ensuite le co-traitement
selon la composition locale ``pi``.

Cet ordre garantit que la distribution marginale de X est uniforme et que tout
le décalage observé entre co-traitements provient bien de ``pi``, c'est-à-dire
du mécanisme de biais contrôlé — et non d'un artefact du tirage.

Exemples
--------
>>> import numpy as np
>>> from coinfluence.dgp import make_scenario
>>> rng = np.random.default_rng(0)
>>> truth, pi, rho, df = make_scenario(
...     0.1, {c: 0.5 for c in ["00", "10", "01", "11"]}, rng, n=5000, I=10)
>>> sorted(df["cell"].unique().tolist())
['00', '01', '10', '11']
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .. import config
from .surfaces import (
    make_truth_table,
    recalibrate_truth_to_rho_ref,
    get_p_ab_vec,
)
from .densities import make_q_ref, make_q_cells, make_pi_cells, make_rho_ref

__all__ = ["simulate_population", "make_scenario", "draw_truth"]


def simulate_population(N, truth, pi_cells, I, rng, x_categorical=None):
    """Tire une population d'individus avec leur co-traitement et leur réponse.

    Parameters
    ----------
    N : int
        Nombre d'individus.
    truth : dict
        Table de vérité définissant les surfaces de réponse.
    pi_cells : dict of str to ndarray
        Composition en co-traitements par zone.
    I : int
        Nombre de zones.
    rng : numpy.random.Generator
        Générateur aléatoire.
    x_categorical : bool, optional
        Si vrai, X vaut le centre de sa zone plutôt qu'un tirage uniforme à
        l'intérieur. Utile pour vérifier qu'aucune méthode n'exploite la
        position intra-zone.

    Returns
    -------
    pandas.DataFrame
        Colonnes ``X``, ``zi`` (indice de zone), ``cell`` (co-traitement),
        ``TA``, ``TB`` (traitements reçus), ``Y`` (réponse), ``p_true``
        (probabilité vraie ayant servi au tirage).

    Warns
    -----
    UserWarning
        Si des probabilités sortent de [0, 1], auquel cas l'interaction vraie
        n'est plus exacte. Cela ne devrait pas arriver après calibration.
    """
    x_categorical = (
        config.X_CATEGORICAL if x_categorical is None else x_categorical
    )
    cells = config.CO_TREATMENTS

    q_ref = make_q_ref(I)
    zone_idx = rng.choice(I, size=N, p=q_ref, replace=True)
    if x_categorical:
        x_pop = (zone_idx + 0.5) / I
    else:
        x_pop = (zone_idx + rng.uniform(size=N)) / I

    pi_mat = np.stack([pi_cells[ab] for ab in cells], axis=1)
    cell_idx = np.empty(N, dtype=int)
    for z in range(I):
        sel = np.where(zone_idx == z)[0]
        if len(sel) == 0:
            continue
        p = pi_mat[z]
        p = p / p.sum()
        cell_idx[sel] = rng.choice(4, size=len(sel), p=p)
    cell = np.array(cells)[cell_idx]

    p_ind = get_p_ab_vec(truth, cell, x_pop)
    if p_ind.min() < -1e-9 or p_ind.max() > 1 + 1e-9:
        n_bad = int(((p_ind < 0) | (p_ind > 1)).sum())
        warnings.warn(
            f"{n_bad} probabilités hors [0,1] — delta vrai n'est plus exact."
        )
    p_ind = np.clip(p_ind, 0.0, 1.0)
    y = rng.binomial(1, p_ind)

    return pd.DataFrame({
        "X": x_pop,
        "zi": zone_idx,
        "cell": cell,
        "TA": np.isin(cell, ["10", "11"]).astype(int),
        "TB": np.isin(cell, ["01", "11"]).astype(int),
        "Y": y,
        "p_true": p_ind,
    })


def draw_truth(delta_cible, seed, I=None, tries=12):
    """Table de vérité déterministe pour une graine, calibrée sur l'uniforme.

    Permet de partager la même vérité entre plusieurs scénarios (voir
    ``truth0`` de :func:`make_scenario`). Même règle de reprise que
    :func:`make_scenario` : le masque de zéros est désactivé à la dernière
    tentative.
    """
    I = config.I if I is None else I
    rng = np.random.default_rng(seed)
    for attempt in range(tries):
        try:
            return make_truth_table(
                delta_cible, make_q_ref(I), I, rng,
                pi_zero=None if attempt < tries - 1 else 0.0,
            )
        except ValueError:
            continue
    raise RuntimeError(
        f"vérité impossible pour delta_cible={delta_cible} après {tries} tentatives."
    )


def make_scenario(delta_cible, lambdas, rng, tries=12, n=None, I=None,
                  truth0=None):
    """Génère un scénario complet : vérité, densités, référence, population.

    La calibration peut échouer lorsque les surfaces sortent de [0, 1] ; on
    réessaie alors avec un nouveau tirage, et à la dernière tentative on
    désactive le masque de zones nulles, qui est la contrainte la plus forte.

    Parameters
    ----------
    delta_cible : float
        Interaction globale visée sur la population de référence.
    lambdas : dict of str to float
        Intensité de biais par co-traitement.
    rng : numpy.random.Generator
        Générateur aléatoire.
    tries : int, optional
        Nombre maximal de tentatives.
    n : int, optional
        Taille de population. Par défaut :data:`coinfluence.config.N`.
    I : int, optional
        Nombre de zones. Par défaut :data:`coinfluence.config.I`.
    truth0 : dict, optional
        Table de vérité imposée (voir :func:`draw_truth`) : elle n'est plus
        tirée, ce qui donne la même vérité à plusieurs vecteurs de lambdas.

    Returns
    -------
    truth : dict
    pi_cells : dict of str to ndarray
    rho_ref : ndarray
    df : pandas.DataFrame

    Raises
    ------
    RuntimeError
        Si aucune tentative n'aboutit.

    Notes
    -----
    La double calibration n'est pas redondante : la table de vérité doit exister
    avant les densités, puisque celles-ci sont orientées par les surfaces de
    réponse ; mais la distribution de référence n'est connue qu'après. On
    calibre donc sur l'uniforme, puis on recalibre sur la référence obtenue.
    """
    n = config.N if n is None else n
    I = config.I if I is None else I
    rho_unif = make_q_ref(I)

    for attempt in range(tries):
        pi_zero = None if attempt < tries - 1 else 0.0
        try:
            t0 = truth0 if truth0 is not None else make_truth_table(
                delta_cible, rho_unif, I, rng, pi_zero=pi_zero
            )
            q_cells = make_q_cells(config.ALPHA, lambdas, I, rng, t0)
            pi_cells = make_pi_cells(q_cells, I)
            rho_ref = make_rho_ref(pi_cells, I)
            truth = recalibrate_truth_to_rho_ref(
                t0, delta_cible, rho_ref, I
            )
            df = simulate_population(n, truth, pi_cells, I, rng)
            return truth, pi_cells, rho_ref, df
        except ValueError:
            continue

    raise RuntimeError(
        "génération de scénario impossible : les surfaces sortent de [0,1] "
        f"après {tries} tentatives. Réduire delta_cible ou pi_zero."
    )