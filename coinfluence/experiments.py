"""Combien de parties élémentaires la discrétisation retrouve-t-elle selon N ?

Cette expérience mesure la discrétisation et non un estimateur. Elle n'a de sens
que si la structure vraie est une partition : on utilise donc les profils
constants par zone de :mod:`coinfluence.dgp.shapes`.

Le biais est nul par défaut — l'expérience isole la discrétisation.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config
from .dgp.densities import make_pi_cells, make_q_cells
from .dgp.sampling import simulate_population
from .dgp.shapes import make_shaped_truth
from .estimators.discretization import modl_cuts, modl_target

logger = logging.getLogger(__name__)

__all__ = ["N_LIST", "run_recovery", "sweep"]

N_LIST = [100, 1_000, 5_000, 10_000, 50_000,
          100_000, 200_000, 500_000, 1_000_000]


def run_recovery(shape="square", n_list=None, n_replications=5, I=None,
                 amplitude=0.15, delta_cible=None, lambdas=None, seed=None,
                 verbose=True, **shape_kwargs):
    """Balaie les tailles d'échantillon et compte les parties élémentaires.

    Parameters
    ----------
    shape : str or callable, optional
        Forme du profil. Voir :data:`coinfluence.dgp.shapes.SHAPES`.
    n_list : list of int, optional
        Tailles de population.
    n_replications : int, optional
        Réplications par taille.
    I : int, optional
        Nombre de zones vraies.
    amplitude : float, optional
        Échelle du profil. Plus elle est faible, plus le seuil est tardif.
    delta_cible : float, optional
        Interaction globale visée.
    lambdas : dict, optional
        Intensité de biais par co-traitement. Aucun biais par défaut.
    seed : int, optional
        Graine.
    verbose : bool, optional
        Afficher l'en-tête.
    **shape_kwargs
        Paramètres propres à la forme.

    Returns
    -------
    pandas.DataFrame
        Colonnes ``shape``, ``N``, ``rep``, ``R``, ``I``, ``amplitude``,
        ``n_frontieres``.
    """
    n_list = N_LIST if n_list is None else n_list
    I = config.I if I is None else I
    if lambdas is None:
        lambdas = {ab: 0.0 for ab in config.CO_TREATMENTS}

    rng = np.random.default_rng(seed)
    truth = make_shaped_truth(shape, I=I, amplitude=amplitude,
                              delta_cible=delta_cible, rng=rng, **shape_kwargs)

    if verbose:
        detail = f", {shape_kwargs}" if shape_kwargs else ""
        print(f"forme « {truth['shape']} »{detail} | {I} zones | "
              f"{truth['n_frontieres']} frontières vraies | "
              f"amplitude {amplitude} | biais {sorted(set(lambdas.values()))}")

    lignes = []
    for n in n_list:
        for rep in range(n_replications):
            q_cells = make_q_cells(config.ALPHA, lambdas, I, rng, truth)
            pi_cells = make_pi_cells(q_cells, I)
            df = simulate_population(n, truth, pi_cells, I, rng)

            try:
                cuts = modl_cuts(df, modl_target(df))
                R = len(cuts["X"]) - 1
            except Exception as exc:
                logger.warning("discrétisation échouée à N=%s : %s", n, exc)
                R = np.nan

            lignes.append({"shape": truth["shape"], "N": n, "rep": rep, "R": R,
                           "I": I, "amplitude": amplitude,
                           "n_frontieres": truth["n_frontieres"]})

    return pd.DataFrame(lignes)


def sweep(parametre, valeurs, shape="square", n_list=None, n_replications=3,
          I=None, verbose=False, **fixes):
    """Répète :func:`run_recovery` en faisant varier un paramètre.

    Parameters
    ----------
    parametre : str
        ``'shape'``, ``'lambda'``, ``'amplitude'``, ou tout paramètre de forme.
    valeurs : sequence
        Valeurs successives.
    shape : str, optional
        Forme, si ``parametre`` n'est pas ``'shape'``.
    n_list : list of int, optional
        Tailles de population.
    n_replications : int, optional
        Réplications par point.
    I : int, optional
        Nombre de zones.
    verbose : bool, optional
        Transmis à :func:`run_recovery`.
    **fixes
        Paramètres maintenus constants.

    Returns
    -------
    pandas.DataFrame
        Résultats concaténés, avec une colonne du nom du paramètre balayé.
    """
    n_list = [1_000, 10_000, 100_000] if n_list is None else n_list
    morceaux = []

    for valeur in valeurs:
        arguments = dict(fixes)
        if parametre == "shape":
            arguments["shape"] = valeur
        elif parametre == "lambda":
            arguments["shape"] = shape
            arguments["lambdas"] = {c: float(valeur)
                                    for c in config.CO_TREATMENTS}
        else:
            arguments["shape"] = shape
            arguments[parametre] = valeur

        res = run_recovery(n_list=n_list, n_replications=n_replications, I=I,
                           verbose=verbose, **arguments)
        res[parametre] = valeur
        morceaux.append(res)

    return pd.concat(morceaux, ignore_index=True)