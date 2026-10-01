"""Surfaces de réponse vraies et table de vérité.

Ce module construit les quatre surfaces :math:`p_{ab}(X)` qui définissent
l'effet causal, et calibre leurs niveaux pour que l'interaction globale sur la
population de référence vaille exactement une valeur choisie.

La séparation est importante et structure tout le dispositif : les surfaces
:math:`p` portent l'effet causal, les densités :math:`q` (module
:mod:`~coinfluence.dgp.densities`) portent le biais de sélection. Le delta vrai
est fixé par :math:`p` seul ; :math:`q` ne fait que corrompre son estimation.

Chaque surface est un polynôme de Legendre décalé de bas degré :

.. math:: p_{ab}(X) = \\mu_{ab} + c \\, \\tilde{P}_k(X)

Le choix de Legendre n'est pas cosmétique : ces polynômes sont de moyenne nulle
sur [0, 1] pour :math:`k \\ge 1`, donc le niveau :math:`\\mu_{ab}` contrôle la
moyenne de la surface indépendamment de sa forme. C'est exactement ce qui rend
la calibration possible sans déformer les surfaces.

Exemples
--------
>>> import numpy as np
>>> from coinfluence.dgp.surfaces import make_truth_table, eval_func
>>> rng = np.random.default_rng(0)
>>> rho = np.full(10, 0.1)
>>> truth = make_truth_table(0.1, rho, I=10, rng=rng, pi_zero=0.0)
>>> float(np.round(np.dot(rho, true_delta_zone_means(truth, 10)), 6))
0.1
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.polynomial.legendre import legval

from .. import config

__all__ = [
    "shifted_legendre",
    "legendre_function",
    "make_truth_table",
    "recalibrate_truth_to_rho_ref",
    "eval_func",
    "true_delta_zone_means",
    "true_sign_segments",
    "true_global_delta",
    "get_p_ab_vec",
    "surface_zone_means",
    "delta_zone_means_raw",
]

_FINE_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
_BCHECK_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
_BCHECK_FINE = 200
_BCHECK_MARGIN = 1e-6

_SURFACE_NAMES = ["p00", "p10", "p01", "p11"]


def shifted_legendre(x, degree: int) -> np.ndarray:
    """Polynôme de Legendre de degré ``degree``, décalé sur [0, 1].

    Parameters
    ----------
    x : array_like
        Points d'évaluation dans [0, 1].
    degree : int
        Degré du polynôme.

    Returns
    -------
    ndarray
        Les valeurs du polynôme.

    Examples
    --------
    >>> import numpy as np
    >>> float(np.round(np.mean(shifted_legendre(np.linspace(0, 1, 10001), 3)), 6))
    0.0
    """
    x_scaled = 2 * np.asarray(x) - 1
    coeffs = np.zeros(degree + 1)
    coeffs[degree] = 1.0
    return legval(x_scaled, coeffs)


def legendre_function(x, mu: float, coeff: float, k: int) -> np.ndarray:
    """Surface de réponse : niveau plus polynôme de Legendre.

    Parameters
    ----------
    x : array_like
        Points d'évaluation.
    mu : float
        Niveau moyen de la surface.
    coeff : float
        Amplitude de la variation.
    k : int
        Degré du polynôme.

    Returns
    -------
    ndarray
        Les probabilités de réponse.
    """
    return mu + coeff * shifted_legendre(x, k)


def _fine_points(n_zones: int, fine: int | None = None):
    """Grille fine et indices de zone associés, mise en cache."""
    if fine is None:
        fine = config.FINE_GRID
    key = (n_zones, fine)
    if key in _FINE_CACHE:
        return _FINE_CACHE[key]
    pts = (np.arange(fine) + 0.5) / fine / n_zones
    x_list, z_list = [], []
    for zi in range(n_zones):
        x_list.append(zi / n_zones + pts)
        z_list.append(np.full(fine, zi))
    out = (np.concatenate(x_list), np.concatenate(z_list))
    _FINE_CACHE[key] = out
    return out


def surface_zone_means(func: dict, n_zones: int) -> np.ndarray:
    """Moyenne d'une surface sur chaque zone, par quadrature sur grille fine.

    Parameters
    ----------
    func : dict
        Description de la surface : clés ``mu``, ``coeff``, ``k``.
    n_zones : int
        Nombre de zones.

    Returns
    -------
    ndarray
        Vecteur de longueur ``n_zones``.
    """
    x, z = _fine_points(n_zones)
    vals = legendre_function(x, func["mu"], func["coeff"], func["k"])
    return np.bincount(z, weights=vals, minlength=n_zones) / np.bincount(
        z, minlength=n_zones
    )


def delta_zone_means_raw(funcs: dict, n_zones: int) -> np.ndarray:
    """Interaction moyenne par zone, avant application du masque de zéros.

    Parameters
    ----------
    funcs : dict
        Les quatre surfaces, indexées par ``'p00'``, ``'p10'``, ``'p01'``,
        ``'p11'``.
    n_zones : int
        Nombre de zones.

    Returns
    -------
    ndarray
        La double différence des moyennes de zone.
    """
    return (
        surface_zone_means(funcs["p11"], n_zones)
        - surface_zone_means(funcs["p10"], n_zones)
        - surface_zone_means(funcs["p01"], n_zones)
        + surface_zone_means(funcs["p00"], n_zones)
    )


def _surfaces_in_bounds(funcs: dict, n_zones: int, tol: float = 1e-9) -> bool:
    """Vérifie que les quatre surfaces restent dans [0, 1]."""
    x, _ = _fine_points(n_zones)
    for name in _SURFACE_NAMES:
        f = funcs[name]
        v = legendre_function(x, f["mu"], f["coeff"], f["k"])
        if v.min() < -tol or v.max() > 1 + tol:
            return False
    return True


def _rescale_if_needed(funcs: dict) -> bool:
    """Réduit l'amplitude des surfaces sorties de [0, 1]. Retourne True si modifié."""
    changed = False
    for name in _SURFACE_NAMES:
        f = funcs[name]
        eps = min(f["mu"], 1 - f["mu"])
        amplitude = abs(f["coeff"])
        if amplitude > eps and amplitude > 0:
            f["coeff"] = f["coeff"] * (eps / amplitude)
            changed = True
    return changed


def _apply_shift(funcs: dict, s: float) -> None:
    """Décalage symétrique des niveaux : delta est translaté de ``4 s``.

    Les surfaces ``p00`` et ``p11`` montent de ``s``, ``p10`` et ``p01``
    descendent de ``s``. La double différence gagne donc ``4 s`` sans qu'aucune
    forme ne soit déformée.
    """
    funcs["p00"]["mu"] += s
    funcs["p11"]["mu"] += s
    funcs["p10"]["mu"] -= s
    funcs["p01"]["mu"] -= s


def _bcheck_points(n_zones: int, fine: int = _BCHECK_FINE):
    key = (n_zones, fine)
    if key in _BCHECK_CACHE:
        return _BCHECK_CACHE[key]
    x_list, z_list = [], []
    for zi in range(n_zones):
        u = np.linspace(zi / n_zones, (zi + 1) / n_zones, fine)
        x_list.append(u)
        z_list.append(np.full(fine, zi))
    out = (np.concatenate(x_list), np.concatenate(z_list))
    _BCHECK_CACHE[key] = out
    return out


def _p11_eff_in_bounds(
    funcs: dict, mask_flat: np.ndarray, n_zones: int,
    tol: float = _BCHECK_MARGIN,
) -> bool:
    """Vérifie que la surface p11 *effective* reste dans [0, 1].

    Sur les zones masquées, p11 est remplacée par la valeur additive
    ``p10 + p01 - p00``, ce qui peut sortir des bornes même si p11 brute y reste.
    """
    x, z = _bcheck_points(n_zones)

    def ev(name: str) -> np.ndarray:
        f = funcs[name]
        return legendre_function(x, f["mu"], f["coeff"], f["k"])

    additive = ev("p10") + ev("p01") - ev("p00")
    p11_raw = ev("p11")
    m = mask_flat[z.astype(int)]
    p11_eff = additive + m * (p11_raw - additive)
    return not (p11_eff.min() < tol or p11_eff.max() > 1 - tol)


def _calibrate_to(
    funcs: dict, delta_cible: float, rho_ref_flat: np.ndarray,
    n_zones: int, mask_flat: np.ndarray | None = None, max_iter: int = 8,
) -> float:
    """Ajuste les niveaux pour atteindre exactement ``delta_cible``.

    Procède par itérations parce que le rééchelonnage des amplitudes, déclenché
    quand une surface sort de [0, 1], modifie légèrement les moyennes de zone et
    donc le décalage requis.

    Raises
    ------
    ValueError
        Si les surfaces sortent de [0, 1] après calage. Le scénario est alors
        régénéré par :func:`~coinfluence.dgp.sampling.make_scenario`.
    """
    if mask_flat is None:
        mask_flat = np.ones(n_zones, dtype=float)
    mask_sum = float(np.dot(rho_ref_flat, mask_flat))
    total_shift = 0.0
    for _ in range(max_iter):
        raw = delta_zone_means_raw(funcs, n_zones)
        d_ref = float(np.dot(rho_ref_flat, mask_flat * raw))
        if mask_sum <= 0:
            break
        s = (delta_cible - d_ref) / (4.0 * mask_sum)
        _apply_shift(funcs, s)
        total_shift += s
        if not _rescale_if_needed(funcs):
            break
    if not _surfaces_in_bounds(funcs, n_zones) or not _p11_eff_in_bounds(
        funcs, mask_flat, n_zones
    ):
        raise ValueError(
            "Surfaces hors [0,1] après calage : ajuster mu, delta ou pi_zero."
        )
    return total_shift


def _perm_view(rho_flat, mask_flat, zone_perm):
    """Vue permutée des poids de référence, pour le mode ``zone_scramble``."""
    if zone_perm is None:
        return rho_flat, mask_flat
    inv = np.argsort(np.asarray(zone_perm))
    return rho_flat[inv], mask_flat


def make_truth_table(
    delta_cible: float,
    rho_ref,
    I: int,
    rng: np.random.Generator,
    mu_00: float | None = None,
    mu_10: float | None = None,
    mu_01: float | None = None,
    mu_11: float | None = None,
    d: int | None = None,
    pi_zero: float | None = None,
    zone_scramble: bool | None = None,
) -> dict:
    """Construit une table de vérité calibrée sur une interaction cible.

    Tire quatre surfaces de réponse aléatoires, applique éventuellement un
    masque de zones à interaction nulle, puis décale les niveaux pour que
    l'interaction moyenne sur ``rho_ref`` vaille exactement ``delta_cible``.

    Parameters
    ----------
    delta_cible : float
        Valeur exacte souhaitée pour l'interaction globale.
    rho_ref : array_like
        Distribution de référence sur les zones, de somme 1.
    I : int
        Nombre de zones.
    rng : numpy.random.Generator
        Générateur aléatoire.
    mu_00, mu_10, mu_01, mu_11 : float, optional
        Niveaux initiaux. Par défaut ceux de :mod:`coinfluence.config`.
    d : int, optional
        Degré maximal des polynômes.
    pi_zero : float, optional
        Proportion de zones où l'interaction est forcée à zéro. Ce mécanisme
        crée des zones purement additives, ce qui rend le problème de
        localisation non trivial.
    zone_scramble : bool, optional
        Mode diagnostic à zones permutées.

    Returns
    -------
    dict
        La table de vérité, avec les clés ``funcs``, ``delta_cible``,
        ``shift``, ``mask``, ``I``, ``zone_perm`` et les niveaux calibrés.

    Raises
    ------
    ValueError
        Si aucune calibration valide n'est atteignable.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(1)
    >>> rho = np.full(10, 0.1)
    >>> t = make_truth_table(0.05, rho, I=10, rng=rng, pi_zero=0.0)
    >>> abs(true_global_delta(t, rho, 10) - 0.05) < 1e-9
    True
    """
    mu_00 = config.MU_00 if mu_00 is None else mu_00
    mu_10 = config.MU_10 if mu_10 is None else mu_10
    mu_01 = config.MU_01 if mu_01 is None else mu_01
    mu_11 = config.MU_11 if mu_11 is None else mu_11
    d = config.POLY_DEGREE if d is None else d
    pi_zero = config.PI_ZERO if pi_zero is None else pi_zero
    zone_scramble = (
        config.ZONE_SCRAMBLE if zone_scramble is None else zone_scramble
    )

    mus0 = {"p00": mu_00, "p10": mu_10, "p01": mu_01, "p11": mu_11}
    funcs = {}
    for name in _SURFACE_NAMES:
        k = int(rng.integers(1, d + 1))
        eps = min(mus0[name], 1 - mus0[name])
        coeff = float(rng.uniform(-eps, eps))
        funcs[name] = {"coeff": coeff, "k": k, "mu": mus0[name]}

    if pi_zero > 0:
        mask = (rng.random(I) >= pi_zero).astype(float)
    else:
        mask = np.ones(I, dtype=float)

    zone_perm = rng.permutation(I) if zone_scramble else None
    rho_flat = np.asarray(rho_ref).ravel()
    rho_cal, mask_cal = _perm_view(rho_flat, mask, zone_perm)
    shift = _calibrate_to(funcs, delta_cible, rho_cal, I, mask_cal)

    return {
        "funcs": funcs,
        "delta_cible": delta_cible,
        "shift": shift,
        "mask": mask,
        "I": I,
        "zone_perm": zone_perm,
        "mu_00": funcs["p00"]["mu"],
        "mu_10": funcs["p10"]["mu"],
        "mu_01": funcs["p01"]["mu"],
        "mu_11": funcs["p11"]["mu"],
    }


def recalibrate_truth_to_rho_ref(
    truth: dict, delta_cible: float, rho_ref, I: int
) -> dict:
    """Recalibre une table de vérité sur une nouvelle distribution de référence.

    Nécessaire parce que la distribution de référence n'est connue qu'après
    tirage des densités par co-traitement, alors que la table de vérité doit
    être construite avant pour orienter le biais (paramètre ``eta``). On calibre
    donc une première fois sur l'uniforme, puis on recalibre.

    Parameters
    ----------
    truth : dict
        La table de vérité initiale.
    delta_cible : float
        Interaction globale visée.
    rho_ref : array_like
        Nouvelle distribution de référence.
    I : int
        Nombre de zones.

    Returns
    -------
    dict
        Une nouvelle table, l'originale n'étant pas modifiée.
    """
    funcs = {
        name: {
            "coeff": truth["funcs"][name]["coeff"],
            "k": truth["funcs"][name]["k"],
            "mu": truth["funcs"][name]["mu"],
        }
        for name in _SURFACE_NAMES
    }
    mask = np.asarray(truth.get("mask", np.ones(I))).astype(float)
    zone_perm = truth.get("zone_perm")
    rho_flat = np.asarray(rho_ref).ravel()
    rho_cal, mask_cal = _perm_view(rho_flat, mask, zone_perm)
    shift = _calibrate_to(funcs, delta_cible, rho_cal, I, mask_cal)

    return {
        "funcs": funcs,
        "delta_cible": delta_cible,
        "shift": truth.get("shift", 0.0) + shift,
        "mask": mask,
        "I": I,
        "zone_perm": zone_perm,
        "mu_00": funcs["p00"]["mu"],
        "mu_10": funcs["p10"]["mu"],
        "mu_01": funcs["p01"]["mu"],
        "mu_11": funcs["p11"]["mu"],
    }


def _scramble_x(x, n_zones: int, perm):
    """Applique la permutation de zones à des valeurs de X."""
    if perm is None:
        return x
    x_arr = np.asarray(x, dtype=float)
    zi = np.clip((x_arr * n_zones).astype(int), 0, n_zones - 1)
    frac = x_arr * n_zones - zi
    zi_src = np.asarray(perm)[zi]
    return (zi_src + frac) / n_zones


def eval_func(truth: dict, fname: str, X, _scrambled: bool = False):
    """Évalue une surface de vérité, ou l'interaction, en des points donnés.

    Parameters
    ----------
    truth : dict
        La table de vérité.
    fname : {'p00', 'p10', 'p01', 'p11', 'delta'}
        La quantité à évaluer.
    X : array_like
        Points d'évaluation dans [0, 1].
    _scrambled : bool, optional
        Usage interne : indique que la permutation a déjà été appliquée.

    Returns
    -------
    ndarray
        Les valeurs demandées.

    Notes
    -----
    Sur les zones masquées, ``p11`` est remplacée par sa valeur additive
    ``p10 + p01 - p00``, ce qui annule l'interaction locale exactement.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(2)
    >>> t = make_truth_table(0.0, np.full(4, 0.25), I=4, rng=rng, pi_zero=1.0)
    >>> bool(np.allclose(eval_func(t, "delta", np.linspace(0, 1, 50)), 0.0))
    True
    """
    perm = truth.get("zone_perm")
    if perm is not None and not _scrambled:
        X = _scramble_x(X, truth["I"], perm)
        _scrambled = True

    if fname == "delta":
        return (
            eval_func(truth, "p11", X, _scrambled)
            - eval_func(truth, "p10", X, _scrambled)
            - eval_func(truth, "p01", X, _scrambled)
            + eval_func(truth, "p00", X, _scrambled)
        )

    if fname == "p11":
        f = truth["funcs"]["p11"]
        p11_raw = legendre_function(X, f["mu"], f["coeff"], f["k"])
        mask = truth.get("mask")
        if mask is None:
            return p11_raw
        n_zones = truth["I"]
        x_arr = np.asarray(X, dtype=float)
        zi = np.clip((x_arr * n_zones).astype(int), 0, n_zones - 1)
        m = np.asarray(mask)[zi]
        additive = (
            eval_func(truth, "p10", X, _scrambled)
            + eval_func(truth, "p01", X, _scrambled)
            - eval_func(truth, "p00", X, _scrambled)
        )
        return additive + m * (p11_raw - additive)

    f = truth["funcs"][fname]
    return legendre_function(X, f["mu"], f["coeff"], f["k"])


def true_delta_zone_means(truth: dict, I: int) -> np.ndarray:
    """Interaction vraie moyenne par zone, masque et permutation appliqués.

    C'est la cible de l'évaluation locale : le vecteur auquel les cartes
    estimées sont comparées.

    Parameters
    ----------
    truth : dict
        La table de vérité.
    I : int
        Nombre de zones.

    Returns
    -------
    ndarray
        Vecteur de longueur ``I``.
    """
    raw = delta_zone_means_raw(truth["funcs"], I)
    mask = np.asarray(truth.get("mask", np.ones(I)))
    vals = mask * raw
    perm = truth.get("zone_perm")
    if perm is not None:
        vals = vals[np.asarray(perm)]
    return vals


def true_sign_segments(
    truth: dict, n_grid: int = 4000, tol: float = 1e-9
) -> list[tuple[float, float, int]]:
    """Segments de X sur lesquels le signe de l'interaction est constant.

    Sert à visualiser les vraies frontières de signe, à comparer avec le
    groupement retrouvé par CO-MODL.

    Parameters
    ----------
    truth : dict
        La table de vérité.
    n_grid : int, optional
        Finesse de la grille de balayage.
    tol : float, optional
        Seuil en deçà duquel l'interaction est considérée nulle.

    Returns
    -------
    list of tuple
        Triplets ``(borne_inf, borne_sup, signe)`` avec un signe dans
        ``{-1, 0, 1}``.
    """
    x = np.linspace(0.0, 1.0, n_grid)
    d = eval_func(truth, "delta", x)
    sign = np.where(d > tol, 1, np.where(d < -tol, -1, 0))
    segments = []
    lo, current = x[0], sign[0]
    for i in range(1, n_grid):
        if sign[i] != current:
            segments.append((lo, x[i], int(current)))
            lo, current = x[i], sign[i]
    segments.append((lo, x[-1], int(current)))
    return segments


def get_p_ab_vec(truth: dict, cell_arr, X) -> np.ndarray:
    """Probabilité de réponse individuelle, selon le co-traitement de chacun.

    Parameters
    ----------
    truth : dict
        La table de vérité.
    cell_arr : array_like of str
        Le co-traitement de chaque individu.
    X : array_like
        La covariable de chaque individu.

    Returns
    -------
    ndarray
        Les probabilités, à passer à une loi de Bernoulli.
    """
    p00 = eval_func(truth, "p00", X)
    p10 = eval_func(truth, "p10", X)
    p01 = eval_func(truth, "p01", X)
    p11 = eval_func(truth, "p11", X)
    return np.where(
        cell_arr == "00", p00,
        np.where(cell_arr == "10", p10, np.where(cell_arr == "01", p01, p11)),
    )


def true_global_delta(truth: dict, rho_ref, I: int) -> float:
    """Interaction globale vraie sur la population de référence.

    C'est la quantité contre laquelle la RMSE est calculée. Elle est recalculée
    à chaque réplication, puisque la distribution de référence dépend du tirage.

    Parameters
    ----------
    truth : dict
        La table de vérité.
    rho_ref : array_like
        Distribution de référence sur les zones.
    I : int
        Nombre de zones.

    Returns
    -------
    float
        L'interaction globale.
    """
    return float(
        np.dot(np.asarray(rho_ref).ravel(), true_delta_zone_means(truth, I))
    )