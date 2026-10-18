"""Densités de covariable par co-traitement : le mécanisme de biais.

Ce module produit le décalage de covariable que les estimateurs doivent
corriger. Chaque co-traitement reçoit sa propre densité sur les zones, mélange
entre une référence uniforme et un tirage biaisé :

.. math:: q_{ab}(z) = (1-\\lambda_{ab})\\, q^{\\mathrm{unif}}(z)
                      + \\lambda_{ab}\\, q^{\\mathrm{biais}}_{ab}(z)

Le paramètre :math:`\\lambda_{ab} \\in [0, 1]` contrôle l'intensité du biais du
co-traitement ``ab`` : nul, la densité est uniforme et il n'y a aucun décalage ;
égal à un, le biais est maximal. C'est ce paramètre qui rend l'étude possible,
en permettant de faire varier continûment l'intensité et donc de tracer toutes
les courbes de résultats en fonction de lui.

Le paramètre ``eta`` de :mod:`coinfluence.config` oriente le biais vers les
zones de forte réponse. À ``eta = 0``, le biais est aléatoire et non dirigé, et
le biais du contraste naïf n'est plus systématiquement signé — il devient du
bruit plutôt qu'une erreur reproductible. À ``eta > 0``, le biais est dirigé et
croît avec lambda, ce qui est le régime réaliste : les règles de ciblage
sélectionnent les clients selon leur propension à répondre.

Exemples
--------
>>> import numpy as np
>>> from coinfluence.dgp.densities import make_q_ref, make_pi_cells
>>> q = make_q_ref(4)
>>> float(q.sum())
1.0
"""

from __future__ import annotations

import numpy as np

from .. import config
from .surfaces import eval_func

__all__ = [
    "make_q_ref",
    "make_q_cells",
    "make_pi_cells",
    "make_rho_ref",
    "zone_surface_from_truth",
]


def make_q_ref(I: int) -> np.ndarray:
    """Densité uniforme sur les ``I`` zones.

    Parameters
    ----------
    I : int
        Nombre de zones.

    Returns
    -------
    ndarray
        Vecteur constant de somme 1.

    Examples
    --------
    >>> import numpy as np
    >>> bool(np.allclose(make_q_ref(5), 0.2))
    True
    """
    return np.full(I, 1.0 / I)


def zone_surface_from_truth(truth: dict, fname: str, I: int) -> np.ndarray:
    """Valeur d'une surface au centre de chaque zone.

    Parameters
    ----------
    truth : dict
        Table de vérité.
    fname : str
        Nom de la surface.
    I : int
        Nombre de zones.

    Returns
    -------
    ndarray
        Les valeurs aux centres de zone.
    """
    x = (np.arange(I) + 0.5) / I
    return eval_func(truth, fname, x)


def make_q_cells(alpha, lambdas, I, rng, truth, eta=None, q_min_rel=None):
    """Densités de covariable par co-traitement, biaisées et orientées.

    L'orientation suit une logique de ciblage réaliste : le co-traitement
    témoin ``C00`` est enrichi là où la réponse de base est forte, les
    co-traitements traités seuls là où leur réponse est faible, et ``C11`` là où
    la réponse conjointe est forte. Cela produit un biais dirigé, dont l'effet
    sur le contraste naïf est systématique et non pas aléatoire.

    Parameters
    ----------
    alpha : float
        Concentration de la loi de Dirichlet. Une valeur faible produit des
        densités très irrégulières.
    lambdas : dict of str to float
        Intensité de biais par co-traitement, dans [0, 1].
    I : int
        Nombre de zones.
    rng : numpy.random.Generator
        Générateur aléatoire.
    truth : dict
        Table de vérité, utilisée pour orienter le biais.
    eta : float, optional
        Exposant d'orientation. Par défaut :data:`coinfluence.config.ETA`.
    q_min_rel : float, optional
        Plancher relatif : chaque ``q_ab(z)`` est garanti supérieur ou égal à
        ``q_min_rel / I`` (densité uniforme = 1 / I). Par défaut
        :data:`coinfluence.config.Q_MIN_REL`. Sans plancher, le tirage de
        Dirichlet donne des ``q_ab(z)`` quasi nuls et des cellules vides.

    Returns
    -------
    dict of str to ndarray
        Une densité par co-traitement, chacune de somme 1.

    Examples
    --------
    >>> import numpy as np
    >>> from coinfluence.dgp.surfaces import make_truth_table
    >>> rng = np.random.default_rng(3)
    >>> t = make_truth_table(0.0, make_q_ref(6), I=6, rng=rng, pi_zero=0.0)
    >>> q = make_q_cells(0.2, {c: 0.0 for c in ["00", "10", "01", "11"]},
    ...                  6, rng, t)
    >>> bool(np.allclose(q["00"], 1 / 6))   # lambda nul : densité uniforme
    True
    """
    eta = config.ETA if eta is None else eta
    q_min_rel = config.Q_MIN_REL if q_min_rel is None else q_min_rel
    q_ref = make_q_ref(I)
    p00 = zone_surface_from_truth(truth, "p00", I)
    p10 = zone_surface_from_truth(truth, "p10", I)
    p01 = zone_surface_from_truth(truth, "p01", I)
    p11 = zone_surface_from_truth(truth, "p11", I)
    weights = {
        "00": np.clip(p00, 1e-9, None) ** eta,
        "10": np.clip(1.0 - p10, 1e-9, None) ** eta,
        "01": np.clip(1.0 - p01, 1e-9, None) ** eta,
        "11": np.clip(p11, 1e-9, None) ** eta,
    }
    q_cells = {}
    for ab in config.CO_TREATMENTS:
        w = weights[ab] / weights[ab].mean()
        q_bias = rng.dirichlet(alpha * w)
        q = (1.0 - lambdas[ab]) * q_ref + lambdas[ab] * q_bias
        # Mélange avec l'uniforme : plancher exact et somme conservée.
        q_cells[ab] = (1.0 - q_min_rel) * q + q_min_rel * q_ref
    return q_cells


def make_pi_cells(q_cells, I, margins=None):
    """Composition en co-traitements de chaque zone.

    Convertit les quatre densités spatiales en une distribution catégorielle sur
    les co-traitements, zone par zone. ``pi_ab(z)`` est la probabilité qu'un
    individu situé dans la zone ``z`` appartienne au co-traitement ``ab``.

    Parameters
    ----------
    q_cells : dict of str to ndarray
        Densités par co-traitement.
    I : int
        Nombre de zones.
    margins : dict of str to float, optional
        Tailles relatives globales des co-traitements.

    Returns
    -------
    dict of str to ndarray
        Les compositions, sommant à 1 dans chaque zone.

    Examples
    --------
    >>> import numpy as np
    >>> q = {c: make_q_ref(5) for c in ["00", "10", "01", "11"]}
    >>> pi = make_pi_cells(q, 5)
    >>> bool(np.allclose(sum(pi[c] for c in pi), 1.0))
    True
    """
    if margins is None:
        margins = config.MARGINS
    total = sum(margins[ab] * q_cells[ab] for ab in config.CO_TREATMENTS)
    total = np.clip(total, 1e-12, None)
    pi = {
        ab: margins[ab] * q_cells[ab] / total for ab in config.CO_TREATMENTS
    }
    s = np.clip(sum(pi[ab] for ab in config.CO_TREATMENTS), 1e-12, None)
    return {ab: pi[ab] / s for ab in config.CO_TREATMENTS}


def make_rho_ref(pi_cells, I, ref=None):
    """Distribution de référence : la densité du co-traitement de référence.

    C'est elle qui définit l'estimande. Changer de co-traitement de référence
    change la valeur cible, et les résultats obtenus sous deux références
    différentes ne sont pas comparables : chacun est la réponse correcte à sa
    propre question.

    Parameters
    ----------
    pi_cells : dict of str to ndarray
        Compositions par zone.
    I : int
        Nombre de zones.
    ref : str, optional
        Co-traitement explicite. S'il est fourni, il prend priorité sur
        ``ESTIMAND_REFERENCE`` ; sinon le mode uniforme retourne une masse
        égale sur les zones et le mode historique utilise ``REF_CELL``.

    Returns
    -------
    ndarray
        Distribution normalisée sur les zones.

    Examples
    --------
    >>> import numpy as np
    >>> q = {c: make_q_ref(5) for c in ["00", "10", "01", "11"]}
    >>> r = make_rho_ref(make_pi_cells(q, 5), 5)
    >>> float(np.round(r.sum(), 12))
    1.0
    """
    if ref is None and config.ESTIMAND_REFERENCE == "uniform_x":
        return make_q_ref(I)
    if ref is None:
        ref = config.REF_CELL
    r = pi_cells[ref].astype(float).copy()
    return r / r.sum()