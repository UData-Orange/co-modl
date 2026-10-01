"""Formes d'interaction par zone, pour les questions de recouvrement de structure.

Alternative aux surfaces de Legendre de :mod:`coinfluence.dgp.surfaces`. Là où
celles-ci produisent une interaction lisse, ce module produit une interaction
**constante par zone**, dont le profil est choisi.

Pourquoi
--------
La question « la discrétisation retrouve-t-elle la structure vraie » n'a de sens
que si cette structure **est** une partition. Avec un signal lisse, il n'existe
pas de nombre vrai d'intervalles : seulement une fonction à approcher, plus ou
moins finement, sans qu'aucun découpage soit *le* bon.

Avec un profil constant par morceaux, la structure vraie compte un nombre entier
de segments aux frontières nettes, et la question devient bien posée.

Comment
-------
Aucune modification de :func:`~coinfluence.dgp.surfaces.eval_func` n'est
nécessaire. Celle-ci calcule

.. code-block:: text

    p11 = additif + masque[zone] × (p11_brut − additif)

sans imposer que le masque vaille 0 ou 1 : c'est un **multiplicateur par zone**
quelconque. En rendant ``p00``, ``p10`` et ``p01`` constantes — donc ``additif``
constant — et ``p11_brut = additif + échelle``, l'interaction locale vaut
exactement ``masque[zone] × échelle``.

N'importe quel profil est donc réalisable en posant ``masque = profil / échelle``.
Le masque n'est plus un indicateur d'annulation mais le profil lui-même,
normalisé.

Formes disponibles
------------------
=================  ========================================================
``square``         créneau alterné, ``±amplitude``
``staircase``      escalier montant de ``−amplitude`` à ``+amplitude``
``step``           une seule marche, à une position choisie
``sine``           sinusoïde échantillonnée par zone
``ramp``           rampe linéaire
``spike``          nul partout sauf sur quelques zones
``blocks``         motif fourni explicitement
``random``         constant par morceaux, blocs tirés au hasard
=================  ========================================================

Ajouter une forme demande une fonction retournant un vecteur de longueur ``I`` et
une entrée dans :data:`SHAPES`.

Exemples
--------
>>> import numpy as np
>>> square(6, amplitude=0.1).round(3).tolist()
[0.1, -0.1, 0.1, -0.1, 0.1, -0.1]
>>> step(6, amplitude=0.1, at=0.5).round(3).tolist()
[-0.1, -0.1, -0.1, 0.1, 0.1, 0.1]
>>> n_boundaries(square(6, 0.1))
5
>>> n_boundaries(step(6, 0.1))
1
"""

from __future__ import annotations

import numpy as np

from .. import config

__all__ = [
    "SHAPES",
    "square",
    "staircase",
    "step",
    "sine",
    "ramp",
    "spike",
    "blocks",
    "random_blocks",
    "n_boundaries",
    "make_shaped_truth",
]


# ---------------------------------------------------------------------------
# Profils
# ---------------------------------------------------------------------------

def square(I: int, amplitude: float = 0.15, period: int = 1, **_) -> np.ndarray:
    """Créneau alterné entre ``+amplitude`` et ``−amplitude``.

    Parameters
    ----------
    I : int
        Nombre de zones.
    amplitude : float, optional
        Valeur absolue de chaque palier.
    period : int, optional
        Zones consécutives de même signe. À ``1``, le signe change à chaque
        zone : c'est le cas le plus exigeant, qui demande ``I − 1`` frontières.

    Returns
    -------
    ndarray of shape (I,)

    Examples
    --------
    >>> square(6, 0.1, period=2).round(3).tolist()
    [0.1, 0.1, -0.1, -0.1, 0.1, 0.1]
    """
    signes = np.array([1.0 if (z // period) % 2 == 0 else -1.0
                       for z in range(I)])
    return signes * amplitude


def staircase(I: int, amplitude: float = 0.15, n_steps: int | None = None,
              **_) -> np.ndarray:
    """Escalier montant régulièrement de ``−amplitude`` à ``+amplitude``.

    Contrairement au créneau, les paliers successifs sont proches : chaque
    frontière est donc plus difficile à détecter, alors que leur nombre est le
    même. Utile pour séparer l'effet du *nombre* de frontières de celui de leur
    *contraste*.

    Parameters
    ----------
    I : int
        Nombre de zones.
    amplitude : float, optional
        Demi-amplitude totale de l'escalier.
    n_steps : int, optional
        Nombre de marches. Par défaut ``I``, soit une marche par zone.

    Returns
    -------
    ndarray of shape (I,)

    Examples
    --------
    >>> staircase(5, 0.2).round(3).tolist()
    [-0.2, -0.1, 0.0, 0.1, 0.2]
    """
    n_steps = I if n_steps is None else n_steps
    niveaux = np.linspace(-amplitude, amplitude, n_steps)
    indices = np.minimum((np.arange(I) * n_steps) // I, n_steps - 1)
    return niveaux[indices]


def step(I: int, amplitude: float = 0.15, at: float = 0.5, **_) -> np.ndarray:
    """Une seule marche : ``−amplitude`` puis ``+amplitude``.

    Le cas le plus simple possible — une frontière unique. Sert de plancher de
    difficulté : si la discrétisation ne retrouve pas celle-là, rien ne
    fonctionne.

    Parameters
    ----------
    I : int
        Nombre de zones.
    amplitude : float, optional
        Valeur absolue des deux paliers.
    at : float, optional
        Position de la marche dans [0, 1].

    Returns
    -------
    ndarray of shape (I,)

    Examples
    --------
    >>> step(4, 0.1, at=0.5).round(3).tolist()
    [-0.1, -0.1, 0.1, 0.1]
    """
    seuil = int(round(at * I))
    return np.where(np.arange(I) < seuil, -amplitude, amplitude).astype(float)


def sine(I: int, amplitude: float = 0.15, n_periods: float = 1.0,
         **_) -> np.ndarray:
    """Sinusoïde échantillonnée au centre de chaque zone.

    Cas intermédiaire entre le créneau et le signal lisse : le profil reste
    constant par zone — la structure est donc une partition — mais les paliers
    voisins sont proches près des extrema et éloignés aux passages par zéro. La
    difficulté de détection varie donc selon la frontière.

    Parameters
    ----------
    I : int
        Nombre de zones.
    amplitude : float, optional
        Amplitude de la sinusoïde.
    n_periods : float, optional
        Nombre de périodes sur le domaine.

    Returns
    -------
    ndarray of shape (I,)
    """
    centres = (np.arange(I) + 0.5) / I
    return amplitude * np.sin(2 * np.pi * n_periods * centres)


def ramp(I: int, amplitude: float = 0.15, **_) -> np.ndarray:
    """Rampe linéaire de ``−amplitude`` à ``+amplitude``.

    Équivalent de :func:`staircase` à ``n_steps = I``, exposé séparément pour la
    lisibilité des appels.

    Parameters
    ----------
    I : int
        Nombre de zones.
    amplitude : float, optional
        Demi-amplitude.

    Returns
    -------
    ndarray of shape (I,)
    """
    return np.linspace(-amplitude, amplitude, I)


def spike(I: int, amplitude: float = 0.15, zones=None, **_) -> np.ndarray:
    """Nul partout, sauf sur quelques zones désignées.

    Le cas d'une interaction **localisée** : elle n'existe que sur une petite
    partie du domaine. C'est la situation la plus proche de l'usage métier visé,
    où l'on cherche à savoir si une synergie existe pour un segment de clients
    particulier.

    Parameters
    ----------
    I : int
        Nombre de zones.
    amplitude : float, optional
        Valeur sur les zones actives.
    zones : sequence of int, optional
        Indices des zones actives. Par défaut la zone médiane seule.

    Returns
    -------
    ndarray of shape (I,)

    Examples
    --------
    >>> spike(6, 0.1, zones=[2, 3]).round(3).tolist()
    [0.0, 0.0, 0.1, 0.1, 0.0, 0.0]
    """
    zones = [I // 2] if zones is None else list(zones)
    profil = np.zeros(I)
    profil[zones] = amplitude
    return profil


def blocks(I: int, amplitude: float = 0.15, pattern=None, **_) -> np.ndarray:
    """Motif fourni explicitement, mis à l'échelle par ``amplitude``.

    Parameters
    ----------
    I : int
        Nombre de zones.
    amplitude : float, optional
        Facteur d'échelle appliqué au motif.
    pattern : sequence of float
        Motif par zone, de longueur ``I``. Les valeurs sont typiquement dans
        [−1, 1].

    Returns
    -------
    ndarray of shape (I,)

    Raises
    ------
    ValueError
        Si ``pattern`` est absent ou de longueur incorrecte.

    Examples
    --------
    >>> blocks(4, 0.1, pattern=[0, 1, 1, -1]).round(3).tolist()
    [0.0, 0.1, 0.1, -0.1]
    """
    if pattern is None:
        raise ValueError("blocks requiert un argument `pattern`")
    motif = np.asarray(pattern, dtype=float)
    if len(motif) != I:
        raise ValueError(
            f"pattern de longueur {len(motif)}, attendu {I}"
        )
    return motif * amplitude


def random_blocks(I: int, amplitude: float = 0.15, n_blocks: int = 4,
                  rng=None, **_) -> np.ndarray:
    """Constant par morceaux, avec des blocs et des niveaux tirés au hasard.

    Utile pour vérifier qu'un résultat ne tient pas à la régularité du motif :
    créneau et escalier ont des frontières équiréparties, ce qui pourrait
    avantager une discrétisation.

    Parameters
    ----------
    I : int
        Nombre de zones.
    amplitude : float, optional
        Les niveaux sont tirés uniformément dans ``[−amplitude, amplitude]``.
    n_blocks : int, optional
        Nombre de blocs contigus.
    rng : numpy.random.Generator, optional
        Générateur aléatoire.

    Returns
    -------
    ndarray of shape (I,)
    """
    rng = np.random.default_rng() if rng is None else rng
    n_blocks = max(1, min(n_blocks, I))
    coupures = np.sort(rng.choice(np.arange(1, I), size=n_blocks - 1,
                                  replace=False)) if n_blocks > 1 else []
    bornes = [0, *coupures, I]
    niveaux = rng.uniform(-amplitude, amplitude, size=n_blocks)
    profil = np.zeros(I)
    for b, (lo, hi) in enumerate(zip(bornes[:-1], bornes[1:])):
        profil[lo:hi] = niveaux[b]
    return profil


#: Registre des formes. Ajouter une entrée suffit à la rendre disponible dans
#: :func:`make_shaped_truth` et dans les expériences.
SHAPES = {
    "square": square,
    "staircase": staircase,
    "step": step,
    "sine": sine,
    "ramp": ramp,
    "spike": spike,
    "blocks": blocks,
    "random": random_blocks,
}


# ---------------------------------------------------------------------------
# Caractérisation d'un profil
# ---------------------------------------------------------------------------

def n_boundaries(profil, tol: float = 1e-12) -> int:
    """Nombre de frontières vraies : les changements de valeur entre zones voisines.

    C'est le nombre à retrouver par la discrétisation. Compter les changements de
    **signe** serait insuffisant : un escalier monotone n'en a aucun alors qu'il
    a ``I − 1`` frontières bien réelles.

    Parameters
    ----------
    profil : array_like
        Interaction par zone.
    tol : float, optional
        Écart en deçà duquel deux zones voisines sont considérées identiques.

    Returns
    -------
    int

    Examples
    --------
    >>> n_boundaries([0.1, -0.1, 0.1])
    2
    >>> n_boundaries([0.1, 0.1, 0.2])
    1
    >>> n_boundaries([0.1, 0.1, 0.1])
    0
    """
    profil = np.asarray(profil, dtype=float)
    return int((np.abs(np.diff(profil)) > tol).sum())


# ---------------------------------------------------------------------------
# Construction de la table de vérité
# ---------------------------------------------------------------------------

def make_shaped_truth(
    shape="square",
    I: int | None = None,
    amplitude: float = 0.15,
    delta_cible: float | None = None,
    rng=None,
    **kwargs,
) -> dict:
    """Table de vérité à interaction constante par zone, de profil choisi.

    Parameters
    ----------
    shape : str or callable, optional
        Nom d'une forme de :data:`SHAPES`, ou fonction
        ``(I, amplitude, **kwargs) -> ndarray(I)``.
    I : int, optional
        Nombre de zones. Par défaut :data:`coinfluence.config.I`.
    amplitude : float, optional
        Échelle du profil.
    delta_cible : float, optional
        Interaction globale visée sur la distribution uniforme. Le profil est
        décalé d'une constante pour l'atteindre exactement. Par défaut ``None``,
        c'est-à-dire aucun recalage.
    rng : numpy.random.Generator, optional
        Transmis aux formes aléatoires.
    **kwargs
        Paramètres propres à la forme : ``period``, ``n_steps``, ``at``,
        ``n_periods``, ``zones``, ``pattern``, ``n_blocks``.

    Returns
    -------
    dict
        Table de vérité utilisable partout où le paquet en attend une :
        ``eval_func``, ``simulate_population``, les fonctions de tracé. Clés
        additionnelles : ``profil``, ``n_frontieres``, ``shape``, ``amplitude``.

    Raises
    ------
    ValueError
        Si la forme est inconnue, ou si ``p11`` sortirait de [0, 1].

    Examples
    --------
    >>> t = make_shaped_truth("square", I=10, amplitude=0.15)
    >>> t["n_frontieres"]
    9
    >>> t = make_shaped_truth("step", I=10, amplitude=0.1)
    >>> t["n_frontieres"]
    1
    >>> t = make_shaped_truth("spike", I=10, amplitude=0.2, zones=[4, 5])
    >>> t["n_frontieres"]
    2
    """
    I = config.I if I is None else I

    if callable(shape):
        fonction, nom = shape, getattr(shape, "__name__", "custom")
    elif shape in SHAPES:
        fonction, nom = SHAPES[shape], shape
    else:
        raise ValueError(
            f"forme inconnue : {shape!r}. Disponibles : "
            f"{sorted(SHAPES)}, ou une fonction."
        )

    profil = np.asarray(
        fonction(I, amplitude=amplitude, rng=rng, **kwargs), dtype=float
    )
    if profil.shape != (I,):
        raise ValueError(
            f"la forme a retourné un vecteur de forme {profil.shape}, "
            f"attendu ({I},)"
        )

    if delta_cible is not None:
        profil = profil + (delta_cible - profil.mean())

    additif = config.MU_10 + config.MU_01 - config.MU_00

    # p11 effective, zone par zone
    p11_eff = additif + profil
    if p11_eff.min() < 0.0 or p11_eff.max() > 1.0:
        raise ValueError(
            f"p11 sortirait de [0,1] : intervalle "
            f"[{p11_eff.min():.3f}, {p11_eff.max():.3f}] "
            f"avec un niveau additif de {additif:.3f}. "
            f"Réduire l'amplitude ou ajuster les niveaux."
        )

    # Le masque est le profil normalisé. L'échelle est choisie pour que
    # p11_brut = additif + echelle reste elle aussi dans [0,1] : eval_func
    # l'évalue avant de la pondérer.
    echelle = float(np.abs(profil).max())
    if echelle == 0.0:
        echelle, masque = 1.0, np.zeros(I)
    else:
        echelle = min(echelle, 1.0 - additif, additif) or echelle
        masque = profil / echelle

    funcs = {
        nom_surface: {"mu": mu, "coeff": 0.0, "k": 1}
        for nom_surface, mu in [("p00", config.MU_00),
                                ("p10", config.MU_10),
                                ("p01", config.MU_01)]
    }
    funcs["p11"] = {"mu": additif + echelle, "coeff": 0.0, "k": 1}

    return {
        "funcs": funcs,
        "mask": masque,
        "I": I,
        "zone_perm": None,
        "delta_cible": (
            float(profil.mean()) if delta_cible is None else delta_cible
        ),
        "shift": 0.0,
        "profil": profil,
        "n_frontieres": n_boundaries(profil),
        "shape": nom,
        "amplitude": amplitude,
        "shape_kwargs": dict(kwargs),
        "mu_00": config.MU_00, "mu_10": config.MU_10,
        "mu_01": config.MU_01, "mu_11": additif + echelle,
    }